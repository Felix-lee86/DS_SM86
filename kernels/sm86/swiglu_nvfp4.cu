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

// NVFP4 GEMV(FP32) Gate/Up → FP32 SiLU(gate) * up → BF16.
// 그리드: 1D flat, 블록 256스레드(원소 n개를 grid-stride 없이 1대1 처리).
extern "C" __global__ void swiglu_bf16_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int32_t n
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(n)) {
        return;
    }
    const float g = gate[idx];
    const float u = up[idx];
    const float silu = g / (1.0f + expf(-g));
    out[idx] = __float2bfloat16_rn(silu * u);
}

// Muse gated attention 출력 게이트: out = attn * sigmoid(gate).
// FP32 어텐션과 BF16 게이트 출력은 서로 다른 버퍼를 쓴다.
extern "C" __global__ void attn_gate_bf16_kernel(
    const float* __restrict__ attn,
    const float* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int32_t n
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(n)) {
        return;
    }
    const float a = attn[idx];
    const float g = gate[idx];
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

// NVFP4 가중치 타일을 행별 동적 스케일로 INT8 변환한다(L2 타일용 융합 커널).
// 한 블록이 출력 채널 1행을 담당해 row_max_abs를 구하고, 같은 행을
// 재해석해 `q = clamp(rint(deq * 127 / row_max_abs), -127, 127)`을 기록한다.
// - `*_scale[row] = row_max_abs / 127` (0이면 0)
// 그리드: `blockIdx.x = row`, 블록 256스레드. `packed/scales/out/out_scale`은
// 호출자가 타일 시작 행 오프셋을 이미 적용해 넘긴다.
extern "C" __global__ void nvfp4_to_i8_lut_rowwise_kernel(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    int8_t* __restrict__ out,
    float* __restrict__ out_scale,
    int n_rows,
    int k
) {
    __shared__ float e4m3_lut[256];
    __shared__ float e2m1_lut[16];
    __shared__ float warp_max[8];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows || k <= 0 || (k & 15) != 0) {
        return;
    }
    for (uint32_t i = threadIdx.x; i < 256u; i += blockDim.x) {
        e4m3_lut[i] = e4m3_decode_f32_branchless(i);
    }
    if (threadIdx.x < 16u) {
        e2m1_lut[threadIdx.x] = e2m1_decode_f32_branchless(threadIdx.x);
    }
    __syncthreads();

    const uint32_t urow = static_cast<uint32_t>(row);
    const uint32_t ucols = static_cast<uint32_t>(k);
    const uint8_t* prow =
        packed + static_cast<size_t>(urow) * static_cast<size_t>(ucols >> 1);
    const uint8_t* srow =
        scales + static_cast<size_t>(urow) * static_cast<size_t>(ucols >> 4);
    int8_t* orow = out + static_cast<size_t>(urow) * static_cast<size_t>(ucols);

    // E2M1은 부호를 제외하면 크기순이다. 8개 코드 중 가장 큰 크기만 복원한다.
    const uint32_t* packed8 = reinterpret_cast<const uint32_t*>(prow);
    float local_max = 0.0f;
    for (int i = threadIdx.x; i < k / 8; i += blockDim.x) {
        const uint32_t x = packed8[i];
        const uint32_t m = __vmaxu4(x & 0x07070707u, (x >> 4) & 0x07070707u);
        const uint32_t peak = max(max(m & 7u, (m >> 8) & 7u), max((m >> 16) & 7u, m >> 24));
        local_max = fmaxf(local_max, e2m1_lut[peak] * e4m3_lut[srow[i >> 1] & 127u]);
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, offset));
    }
    if (lane == 0) {
        warp_max[warp] = local_max;
    }
    __syncthreads();
    float row_max = lane < 8 ? warp_max[lane] : 0.0f;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, offset));
    }
    row_max = __shfl_sync(0xffffffffu, row_max, 0);
    if (threadIdx.x == 0) out_scale[row] = row_max / 127.0f;
    const float inv_scale = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    // 스케일별로 양수 8개를 미리 양자화한다. 각 니블의 하위 3비트로
    // 크기를 조회하고 4번째 비트로 부호 마스크를 만들어 바이트별로 부호를 복원한다.
    __shared__ uint32_t lut[2][128];
    const uint32_t index = threadIdx.x & 127u;
    const uint32_t bank = threadIdx.x >> 7;
    uint32_t quant = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v = e2m1_lut[bank * 4 + j] * e4m3_lut[index];
        const uint32_t q = min(127, max(0, __float2int_rn(v * inv_scale)));
        quant |= q << (8 * j);
    }
    lut[bank][index] = quant;
    __syncthreads();
    for (int i = threadIdx.x; i < k / 8; i += blockDim.x) {
        const uint32_t x = packed8[i];
        const uint32_t scale = srow[i >> 1] & 127u;
        const uint32_t lo = lut[0][scale], hi = lut[1][scale];
        uint2 codes;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t nib = x >> (16 * j);
            const uint32_t mag = __byte_perm(lo, hi, nib);
            const uint32_t sign = __byte_perm(0, 0xffffffffu, nib >> 1);
            const uint32_t val = __vsub4(mag ^ sign, sign);
            if (j == 0) codes.x = val;
            else codes.y = val;
        }
        reinterpret_cast<uint2*>(orow)[i] = codes;
    }
}

// W8A8 INT32 GEMM 결과(열 우선 MxN)를 FP32 스케일 복원해 행 우선 [rows, cols]로 쓴다.
// 32x32 공유메모리 타일로 열 우선 읽기·행 우선 쓰기를 모두 코얼레스드로 수행한다.
// 그리드: x=행 타일, y=열 타일. `padded_rows`는 GEMM M 패딩 차원이다.
extern "C" __global__ void w8a8_dequant_f32_kernel(
    const int32_t* __restrict__ c,
    const float* __restrict__ a_scale,
    const float* __restrict__ w_scale,
    float* __restrict__ out,
    int rows,
    int cols,
    int padded_rows,
    float tensor_scale,
    int residual_offset
) {
    __shared__ float tile[32][33];
    const int tx = static_cast<int>(threadIdx.x) & 31;
    const int ty = static_cast<int>(threadIdx.x) >> 5;
    const int r0 = static_cast<int>(blockIdx.x) * 32;
    const int c0 = static_cast<int>(blockIdx.y) * 32;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col_local = ty + j * 8;
        const int col = c0 + col_local;
        const int row = r0 + tx;
        float v = 0.0f;
        if (row < rows && col < cols) {
            const int idx = row + col * padded_rows;
            float raw = static_cast<float>(c[idx]);
            // 보정 시 같은 열의 뒤쪽 M_pad개 행에 254배로 양자화한 잔차가 있다.
            if (residual_offset) {
                raw += static_cast<float>(c[idx + residual_offset]) / 254.0f;
            }
            v = raw * a_scale[row] * w_scale[col] * tensor_scale;
        }
        tile[col_local][tx] = v;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int row_local = ty + j * 8;
        const int row = r0 + row_local;
        const int col = c0 + tx;
        if (row < rows && col < cols) {
            out[static_cast<size_t>(row) * static_cast<size_t>(cols) +
                static_cast<size_t>(col)] = tile[tx][row_local];
        }
    }
}

// 융합 attn_qgkv [Q | gate | K | V] INT32 GEMM 결과를 4개 FP32 대상으로 분배 복원한다.
// 32x32 타일 전치로 열 우선 GEMM 출력을 코얼레스드로 읽고 행 우선으로 쓴다.
extern "C" __global__ void w8a8_dequant_qgkv_kernel(
    const int32_t* __restrict__ c,
    const float* __restrict__ a_scale,
    const float* __restrict__ w_scale,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int rows,
    int padded_rows,
    int q_dim,
    int kv_dim,
    float tensor_scale
) {
    __shared__ float tile[32][33];
    const int tx = static_cast<int>(threadIdx.x) & 31;
    const int ty = static_cast<int>(threadIdx.x) >> 5;
    const int r0 = static_cast<int>(blockIdx.x) * 32;
    const int c0 = static_cast<int>(blockIdx.y) * 32;
    const int q2 = q_dim * 2;
    const int total_cols = q2 + kv_dim * 2;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col_local = ty + j * 8;
        const int col = c0 + col_local;
        const int row = r0 + tx;
        float v = 0.0f;
        if (row < rows && col < total_cols) {
            const int32_t raw = c[row + col * padded_rows];
            v = static_cast<float>(raw) * a_scale[row] * w_scale[col] * tensor_scale;
        }
        tile[col_local][tx] = v;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int row_local = ty + j * 8;
        const int row = r0 + row_local;
        const int col = c0 + tx;
        if (row >= rows || col >= total_cols) {
            continue;
        }
        const float v = tile[tx][row_local];
        if (col < q_dim) {
            q_out[static_cast<size_t>(row) * static_cast<size_t>(q_dim) + col] = v;
        } else if (col < q2) {
            gate_out[static_cast<size_t>(row) * static_cast<size_t>(q_dim) + (col - q_dim)] = v;
        } else if (col < q2 + kv_dim) {
            k_out[static_cast<size_t>(row) * static_cast<size_t>(kv_dim) + (col - q2)] = v;
        } else {
            v_out[static_cast<size_t>(row) * static_cast<size_t>(kv_dim) + (col - q2 - kv_dim)] = v;
        }
    }
}

// W8A8 Rowwise Gate/Up INT32 → FP32 스케일 복원 → SiLU(gate) * up → BF16.
// gate/up은 열 우선 `[padded_rows, cols]`, 출력은 행 우선 BF16이다.
// 32x32 타일 전치로 읽기/쓰기 모두 코얼레스드로 수행한다.
extern "C" __global__ void swiglu_i8_dequant_rowwise_kernel(
    const int32_t* __restrict__ gate,
    const int32_t* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ a_scale,
    const float* __restrict__ gate_w_scale,
    const float* __restrict__ up_w_scale,
    int rows,
    int cols,
    int padded_rows,
    float gate_tensor_scale,
    float up_tensor_scale
) {
    __shared__ __nv_bfloat16 tile[32][33];
    const int tx = static_cast<int>(threadIdx.x) & 31;
    const int ty = static_cast<int>(threadIdx.x) >> 5;
    const int r0 = static_cast<int>(blockIdx.x) * 32;
    const int c0 = static_cast<int>(blockIdx.y) * 32;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col_local = ty + j * 8;
        const int col = c0 + col_local;
        const int row = r0 + tx;
        __nv_bfloat16 out_val = __float2bfloat16_rn(0.0f);
        if (row < rows && col < cols) {
            const int idx = row + col * padded_rows;
            const float a = a_scale[row];
            const float g =
                static_cast<float>(gate[idx]) * a * gate_w_scale[col] * gate_tensor_scale;
            const float u =
                static_cast<float>(up[idx]) * a * up_w_scale[col] * up_tensor_scale;
            const float silu = g / (1.0f + expf(-g));
            out_val = __float2bfloat16_rn(silu * u);
        }
        tile[col_local][tx] = out_val;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int row_local = ty + j * 8;
        const int row = r0 + row_local;
        const int col = c0 + tx;
        if (row < rows && col < cols) {
            out[static_cast<size_t>(row) * static_cast<size_t>(cols) +
                static_cast<size_t>(col)] = tile[tx][row_local];
        }
    }
}
