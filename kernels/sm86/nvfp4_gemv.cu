//! sm_86 Phase 1-2: Muse 디코드/검증용 NVFP4 GEMV/GEMM 커널.
//!
//! - `nvfp4_gemv_m1_lut_kernel`: `M=1` (`spec0`) 디코드용 GEMV.
//!   - 워프당 출력 채널 1행을 담당한다(블록당 4워프 = 128스레드,
//!     `grid.x = ceil(N / 4)`). 공유 메모리와 `__syncthreads()`를 쓰지 않고
//!     워프 `__shfl_down_sync`만으로 환원한다.
//!   - NVFP4(E2M1 4-bit 가중치 + 16원소 UE4M3 블록 스케일)를 분기 없는
//!     레지스터 비트 연산으로 디코드한다.
//!   - 가중치 packed 행은 128-bit `uint4`(32원소 = 2그룹), BF16 활성도
//!     128-bit `uint4`(8원소)로 coalesced 벡터 로드한다.
//!   - FP32 누산 후 텐서 스케일을 누산 종료 시 1회 적용하고 FP32로 출력한다.
//! - `nvfp4_verify_m17_lut_kernel`: `M=1..17` (DFlash2 `spec16` 검증)용 GEMM.
//!   - 블록이 출력 채널 `n` 하나를 담당하며, 가중치 128-bit 청크를 **1회만
//!     디코드**해 `M`개 토큰 누산기에 공유한다(중복 디퀀트 0).
//!   - `M=1`부터 `M=17`까지 동일 커널로 처리한다.
//!
//! 레이아웃:
//! - `packed`: `[N, K/2]` E2M1 니블(짝수 k는 하위 4bit, 홀수 k는 상위 4bit).
//! - `scales`: `[N, K/16]` UE4M3 바이트(16원소 블록당 1개, sign bit 무시).
//! - `x`: `[M, K]` BF16 활성. `K`는 32의 배수여야 한다(uint4 16B 정렬).
//! - `out`: `[M, N]` FP32.
//! - `tensor_scale`: 텐서 스케일(누산 후 1회 적용).
//!
//! 컴파일: nvcc -O3 -arch=sm_86 -cubin nvfp4_gemv.cu -o nvfp4_gemv.cubin

#include <cuda_bf16.h>
#include <stdint.h>

#define NVFP4_GEMV_MAX_ROWS 17
#define NVFP4_GEMV_BLOCK_THREADS 256
#define NVFP4_GEMV_WARPS (NVFP4_GEMV_BLOCK_THREADS / 32)
// M=1 GEMV는 워프당 1행, 블록당 4워프(128스레드)로 공유 메모리/장벽을 제거한다.
#define NVFP4_GEMV_M1_WARPS_PER_BLOCK 4
#define NVFP4_GEMV_M1_BLOCK_THREADS (NVFP4_GEMV_M1_WARPS_PER_BLOCK * 32)

// E4M3 바이트를 분기 없는 비트 연산으로 IEEE f32 비트로 디코드한다.
// OCP E4M3(FN): 1 sign + 4 exp(bias 7) + 3 mantissa, exp=15/man=7만 NaN.
__device__ __forceinline__ float e4m3_decode_f32_branchless(uint32_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0x0Fu;
    const uint32_t m = b & 0x07u;

    // 노멀: (8 + m) * 2^(e - 10) -> f32 exp field = e + 120, mantissa = m << 20.
    const uint32_t normal_bits = ((e + 120u) << 23) | (m << 20);

    // 서브노멀(e=0): m * 2^-9. m의 최상위 비트 위치로 정규화한다.
    const uint32_t m_safe = m | 1u;
    const uint32_t msb = 31u - static_cast<uint32_t>(__clz(static_cast<int>(m_safe)));
    const uint32_t nz_mask = 0u - static_cast<uint32_t>(m != 0u);
    const uint32_t sub_bits =
        (((118u + msb) << 23) | ((m << (23u - msb)) & 0x7FFFFFu)) & nz_mask;

    const uint32_t sub_mask = 0u - static_cast<uint32_t>(e == 0u);
    uint32_t mag = (normal_bits & ~sub_mask) | (sub_bits & sub_mask);

    // exp=15/man=7은 canonical qNaN으로 치환(분기 없음).
    const uint32_t nan_mask = 0u - static_cast<uint32_t>((e == 15u) && (m == 7u));
    mag = (mag & ~nan_mask) | (0x7FC00000u & nan_mask);

    return __uint_as_float((sign << 31) | mag);
}

// E2M1(sign 1 + exp 2 bias 1 + man 1) 4-bit 코드를 분기 없는 비트 연산으로 디코드한다.
// 양수 값: 0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0.
__device__ __forceinline__ float e2m1_decode_f32_branchless(uint32_t code) {
    const uint32_t sign = (code >> 3) & 1u;
    const uint32_t e = (code >> 1) & 0x03u;
    const uint32_t m = code & 0x01u;

    // 노멀(e>=1): 1.m * 2^(e - 1) -> f32 exp field = 126 + e, mantissa = m << 22.
    const uint32_t normal_bits = ((126u + e) << 23) | (m << 22);
    // 서브노멀(e=0): m * 0.5 (m=1일 때 0x3F000000, m=0일 때 0).
    const uint32_t sub_bits = 0x3F000000u & (0u - m);
    const uint32_t sub_mask = 0u - static_cast<uint32_t>(e == 0u);
    const uint32_t mag = (normal_bits & ~sub_mask) | (sub_bits & sub_mask);

    return __uint_as_float((sign << 31) | mag);
}

// 블록 시작 시 256-entry Shared E4M3 LUT을 분기 없이 초기화한다.
__device__ __forceinline__ void init_e4m3_lut(float* lut) {
    for (uint32_t i = threadIdx.x; i < 256u; i += blockDim.x) {
        lut[i] = e4m3_decode_f32_branchless(i);
    }
    __syncthreads();
}

// packed uint32 한 워드(8원소)와 BF16 x 8원소(uint4)를 FMA 누산한다.
__device__ __forceinline__ float dot_word8_m1_vec(
    uint32_t word,
    uint4 x,
    float scale
) {
    const uint32_t xw[4] = {x.x, x.y, x.z, x.w};
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t code = (word >> static_cast<uint32_t>(i * 4)) & 0x0Fu;
        const float w = e2m1_decode_f32_branchless(code) * scale;
        const uint32_t pair = xw[i >> 1];
        const unsigned short bits = (i & 1) == 0
            ? static_cast<unsigned short>(pair & 0xFFFFu)
            : static_cast<unsigned short>(pair >> 16);
        sum = fmaf(w, __bfloat162float(__ushort_as_bfloat16(bits)), sum);
    }
    return sum;
}

// M=1 (spec0) NVFP4 GEMV: `M=1` BF16 입력 [K] → FP32 출력 [N].
// 그리드: `grid.x = ceil(N / 4)`, 블록: 128스레드(워프당 1행).
extern "C" __global__ void nvfp4_gemv_m1_lut_kernel(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int k,
    float tensor_scale
) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int n =
        static_cast<int>(blockIdx.x) * NVFP4_GEMV_M1_WARPS_PER_BLOCK + warp;
    if (n >= n_rows) {
        return;
    }

    const uint32_t uk = static_cast<uint32_t>(k);
    const uint32_t packed_row = uk >> 1;
    const uint32_t scale_row = uk >> 4;
    const uint8_t* wrow = packed + static_cast<size_t>(n) * static_cast<size_t>(packed_row);
    const uint8_t* srow = scales + static_cast<size_t>(n) * static_cast<size_t>(scale_row);

    float acc = 0.0f;
    const uint32_t stride = 32u * 32u;
    for (uint32_t k_off = static_cast<uint32_t>(lane) * 32u; k_off < uk; k_off += stride) {
        // 128-bit 벡터 로드: 16B = 32 E2M1 니블 = 16원소 블록 2개.
        const uint4 v = *reinterpret_cast<const uint4*>(wrow + (k_off >> 1));
        const uint32_t group = k_off >> 4;
        // k가 32의 배수이므로 group은 짝수이고 2바이트 정렬이 보장된다.
        const uint16_t s2 = *reinterpret_cast<const uint16_t*>(srow + group);
        const float s0 =
            e4m3_decode_f32_branchless(static_cast<uint32_t>(s2) & 0x7Fu);
        const float s1 =
            e4m3_decode_f32_branchless((static_cast<uint32_t>(s2) >> 8) & 0x7Fu);

        const uint4 x0 = *reinterpret_cast<const uint4*>(x + k_off + 0);
        const uint4 x1 = *reinterpret_cast<const uint4*>(x + k_off + 8);
        const uint4 x2 = *reinterpret_cast<const uint4*>(x + k_off + 16);
        const uint4 x3 = *reinterpret_cast<const uint4*>(x + k_off + 24);
        acc += dot_word8_m1_vec(v.x, x0, s0);
        acc += dot_word8_m1_vec(v.y, x1, s0);
        acc += dot_word8_m1_vec(v.z, x2, s1);
        acc += dot_word8_m1_vec(v.w, x3, s1);
    }

    // 워프 내부 합산만 수행한다(공유 메모리/블록 장벽 없음).
    float sum = acc;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
    }
    if (lane == 0) {
        // 텐서 스케일은 누산 종료 후 1회만 적용한다.
        float total = sum;
        total *= tensor_scale;
        out[n] = total;
    }
}

// 가중치 워드 1개(8원소)를 1회 디코드해 M개 토큰 누산기에 공유 적용한다.
__device__ __forceinline__ void accumulate_word8_multi(
    uint32_t word,
    float scale,
    const __nv_bfloat16* __restrict__ x,
    int k_off,
    int k,
    int m_count,
    float acc[NVFP4_GEMV_MAX_ROWS]
) {
    float d[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t code = (word >> static_cast<uint32_t>(i * 4)) & 0x0Fu;
        d[i] = e2m1_decode_f32_branchless(code) * scale;
    }
#pragma unroll
    for (int m = 0; m < NVFP4_GEMV_MAX_ROWS; ++m) {
        if (m < m_count) {
            const __nv_bfloat16* xm =
                x + static_cast<size_t>(m) * static_cast<size_t>(k) + k_off;
            float s = acc[m];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s = fmaf(d[i], __bfloat162float(xm[i]), s);
            }
            acc[m] = s;
        }
    }
}

// M=1..17 (DFlash2 spec16 검증) NVFP4 GEMM: BF16 입력 [M, K] → FP32 출력 [M, N].
// 그리드: `blockIdx.x = n` (출력 채널 1개/블록). 가중치 타일은 1회만 디코드한다.
extern "C" __global__ void nvfp4_verify_m17_lut_kernel(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out,
    int m_rows,
    int n_rows,
    int k,
    float tensor_scale
) {
    __shared__ float e4m3_lut[256];
    __shared__ float reduce_buf[NVFP4_GEMV_MAX_ROWS][NVFP4_GEMV_WARPS];

    init_e4m3_lut(e4m3_lut);

    const int n = static_cast<int>(blockIdx.x);
    if (n >= n_rows) {
        return;
    }
    const int m_count = m_rows < NVFP4_GEMV_MAX_ROWS ? m_rows : NVFP4_GEMV_MAX_ROWS;

    const uint32_t uk = static_cast<uint32_t>(k);
    const uint32_t packed_row = uk >> 1;
    const uint32_t scale_row = uk >> 4;
    const uint8_t* wrow = packed + static_cast<size_t>(n) * static_cast<size_t>(packed_row);
    const uint8_t* srow = scales + static_cast<size_t>(n) * static_cast<size_t>(scale_row);

    float acc[NVFP4_GEMV_MAX_ROWS];
#pragma unroll
    for (int m = 0; m < NVFP4_GEMV_MAX_ROWS; ++m) {
        acc[m] = 0.0f;
    }

    const uint32_t stride = static_cast<uint32_t>(blockDim.x) * 32u;
    for (uint32_t k_off = static_cast<uint32_t>(threadIdx.x) * 32u; k_off < uk; k_off += stride) {
        // 가중치 128-bit 로드 + 디코드는 토큰 수 M과 무관하게 1회만 수행한다.
        const uint4 v = *reinterpret_cast<const uint4*>(wrow + (k_off >> 1));
        const uint32_t group = k_off >> 4;
        const float s0 = e4m3_lut[static_cast<uint32_t>(srow[group]) & 0x7Fu];
        const float s1 = e4m3_lut[static_cast<uint32_t>(srow[group + 1u]) & 0x7Fu];

        const int kk = static_cast<int>(k_off);
        accumulate_word8_multi(v.x, s0, x, kk + 0, k, m_count, acc);
        accumulate_word8_multi(v.y, s0, x, kk + 8, k, m_count, acc);
        accumulate_word8_multi(v.z, s1, x, kk + 16, k, m_count, acc);
        accumulate_word8_multi(v.w, s1, x, kk + 24, k, m_count, acc);
    }

    // 각 토큰 행별로 워프 합산 후 shared에 기록.
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int m = 0; m < NVFP4_GEMV_MAX_ROWS; ++m) {
        if (m < m_count) {
            float sum = acc[m];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
            }
            if (lane == 0) {
                reduce_buf[m][warp] = sum;
            }
        }
    }
    __syncthreads();

    // 스레드 m이 토큰 행 m의 블록 합산 + 텐서 스케일 1회 적용 + FP32 출력을 담당.
    if (threadIdx.x < static_cast<uint32_t>(m_count)) {
        const int m = static_cast<int>(threadIdx.x);
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < NVFP4_GEMV_WARPS; ++w) {
            total += reduce_buf[m][w];
        }
        total *= tensor_scale;
        out[static_cast<size_t>(m) * static_cast<size_t>(n_rows) + static_cast<size_t>(n)] =
            total;
    }
}
