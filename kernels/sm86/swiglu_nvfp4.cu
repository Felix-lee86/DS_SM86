//! sm_86 Phase 0-9: W8A8 Fused SwiGLU 역양자화 + NVFP4 → INT8 LUT 변환 커널.
//!
//! - `swiglu_i8_dequant_kernel`: W8A8 INT32 Gate/Up 출력을 2D grid로 순회하며
//!   FP32 역양자화(`s_a * s_w`) 후 SiLU(gate) * up을 계산해 BF16으로 출력한다.
//!   인덱스 계산은 `blockIdx.x/y` + 곱셈/덧셈만 사용하며 64-bit div/mod가 없다.
//! - `nvfp4_to_i8_lut_kernel`: NVFP4(E2M1 + 16원소 UE4M3 스케일) 가중치를
//!   256-entry Shared E4M3 LUT에서 분기 없는 비트 연산으로 디코드하고,
//!   출력 채널별 INT8로 변환한다.
//!
//! 컴파일: nvcc -O3 -arch=sm_86 -cubin swiglu_nvfp4.cu -o swiglu_nvfp4.cubin

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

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
    const uint32_t msb = 31u - static_cast<uint32_t>(__clz(static_cast<int>(m_safe))); // m=0일 때도 shift 안전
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

// NVFP4 GEMV(BF16) Gate/Up → FP32 SiLU(gate) * up → BF16.
// 그리드: 1D flat, 블록 256스레드(원소 n개를 grid-stride 없이 1대1 처리).
extern "C" __global__ void swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int32_t n
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(n)) {
        return;
    }
    const float g = __bfloat162float(gate[idx]);
    const float u = __bfloat162float(up[idx]);
    const float silu = g / (1.0f + expf(-g));
    out[idx] = __float2bfloat16_rn(silu * u);
}

// Muse gated attention 출력 게이트: out = attn * sigmoid(gate).
// 그리드: 1D flat, 블록 256스레드. `out == attn` 제자리 연산도 안전하다.
extern "C" __global__ void attn_gate_bf16_kernel(
    const __nv_bfloat16* __restrict__ attn,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int32_t n
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(n)) {
        return;
    }
    const float a = __bfloat162float(attn[idx]);
    const float g = __bfloat162float(gate[idx]);
    const float sig = 1.0f / (1.0f + expf(-g));
    out[idx] = __float2bfloat16_rn(a * sig);
}

// W8A8 INT32 Gate/Up → FP32 역양자화 → SiLU(gate) * up → BF16.
// 2D grid: x축은 열(intermediate), y축은 행(token). div/mod 연산 없음.
extern "C" __global__ void swiglu_i8_dequant_kernel(
    const int32_t* __restrict__ gate,
    const int32_t* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int cols,
    float s_a,
    float s_w
) {
    const int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int row = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (row >= rows || col >= cols) {
        return;
    }

    const size_t idx =
        static_cast<size_t>(row) * static_cast<size_t>(cols) + static_cast<size_t>(col);
    const float deq = s_a * s_w;
    const float g = __int2float_rn(gate[idx]) * deq;
    const float u = __int2float_rn(up[idx]) * deq;
    const float silu = g / (1.0f + expf(-g));
    out[idx] = __float2bfloat16_rn(silu * u);
}

// NVFP4 가중치 → 출력 채널별 INT8 변환.
// - packed: [n_rows, k/2] E2M1 니블(짝수 k는 하위 4bit, 홀수 k는 상위 4bit)
// - scales: [n_rows, k/16] UE4M3 바이트(16원소 그룹당 1개, sign bit 0)
// - out: [n_rows, k] INT8
// - out_inv_scale: [n_rows] 출력 채널별 `127 / row_max_abs` (0이면 전부 0)
// 2D grid: x축은 k, y축은 출력 채널(n_rows).
extern "C" __global__ void nvfp4_to_i8_lut_kernel(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    int8_t* __restrict__ out,
    int n_rows,
    int k,
    const float* __restrict__ out_inv_scale
) {
    __shared__ float e4m3_lut[256];
    for (uint32_t i = threadIdx.x; i < 256u; i += blockDim.x) {
        e4m3_lut[i] = e4m3_decode_f32_branchless(i);
    }
    __syncthreads();

    const int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int row = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (row >= n_rows || col >= k) {
        return;
    }

    const uint32_t ucol = static_cast<uint32_t>(col);
    const uint32_t urow = static_cast<uint32_t>(row);
    const uint32_t ucols = static_cast<uint32_t>(k);
    const uint32_t urows = static_cast<uint32_t>(n_rows);

    // packed[row, col/2]
    const size_t packed_idx =
        static_cast<size_t>(urow) * static_cast<size_t>(ucols >> 1) +
        static_cast<size_t>(ucol >> 1);
    const uint32_t shift = (ucol & 1u) << 2; // 0 또는 4
    const uint32_t code = (static_cast<uint32_t>(packed[packed_idx]) >> shift) & 0x0Fu;

    // scales[row, col/16] (UE4M3: sign bit을 무시한 양수 E4M3)
    const size_t scale_idx =
        static_cast<size_t>(urow) * static_cast<size_t>(ucols >> 4) +
        static_cast<size_t>(ucol >> 4);
    const uint32_t scale_byte = static_cast<uint32_t>(scales[scale_idx]) & 0x7Fu;

    const float deq = e2m1_decode_f32_branchless(code) * e4m3_lut[scale_byte];
    const float scaled = deq * out_inv_scale[urow];
    const int32_t q = __float2int_rn(scaled);
    const int32_t clamped = q > 127 ? 127 : (q < -127 ? -127 : q);

    const size_t out_idx =
        static_cast<size_t>(urow) * static_cast<size_t>(ucols) + static_cast<size_t>(ucol);
    out[out_idx] = static_cast<int8_t>(clamped);
    (void)urows;
}
