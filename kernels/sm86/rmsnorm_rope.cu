//! sm_86 Phase 0 상태 팩: RMSNorm(+동적 INT8 양자화 융합) 및 NeoX RoPE 커널.
//!
//! - `rmsnorm_bf16_kernel`: BF16 입력/가중치, FP32 누산 RMSNorm → BF16 출력.
//!   워프 셔플(`__shfl_xor_sync`) 축소로 행당 1블록 처리.
//! - `rmsnorm_to_i8_kernel`: RMSNorm + 토큰별 동적 대칭 INT8 양자화
//!   (`scale = absmax / 127.0f`) 단일 패스 융합 커널(W8A8 프리필 입력용).
//! - `neox_rope_f16_kernel`: NeoX 절반 분할 RoPE(BF16 입출력, 레거시 심볼명). 토큰별
//!   절대 위치 배열 + `pos_offset` 오프셋을 더해 Muse SWA 39층·레고 KV
//!   꼬리 위치 재회전을 지원한다.
//!
//! 컴파일: nvcc -O3 -arch=sm_86 -cubin rmsnorm_rope.cu -o rmsnorm_rope.cubin

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

// 행당 1블록(권장 256스레드) BF16 RMSNorm. `eps`는 평균 제곱에 더한다.
extern "C" __global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t cols,
    float eps
) {
    __shared__ float scratch[32];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows || cols <= 0) {
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t wid = tid >> 5;
    const int32_t nwarps = (static_cast<int32_t>(blockDim.x) + 31) >> 5;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * cols;

    float sum = 0.0f;
    for (int32_t i = tid; i < cols; i += static_cast<int32_t>(blockDim.x)) {
        const float v = __bfloat162float(xr[i]);
        sum = fmaf(v, v, sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        scratch[wid] = sum;
    }
    __syncthreads();
    if (wid == 0) {
        float block_sum = (lane < nwarps) ? scratch[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            scratch[0] = block_sum;
        }
    }
    __syncthreads();

    const float inv_rms = rsqrtf(scratch[0] / static_cast<float>(cols) + eps);
    __nv_bfloat16* orow = out + static_cast<int64_t>(row) * cols;
    for (int32_t i = tid; i < cols; i += static_cast<int32_t>(blockDim.x)) {
        const float v = __bfloat162float(xr[i]);
        const float w = __bfloat162float(weight[i]);
        orow[i] = __float2bfloat16_rn(v * inv_rms * w);
    }
}

// Muse 폭은 256스레드 × 26개로 나뉜다. 고정 횟수로 펼쳐 L1 재읽기와
// 반복 분기를 없애고, 합산 순서는 범용 경로와 동일하게 유지한다.
template<bool Residual>
__device__ __forceinline__ void muse_norm(
    const float* x, const __nv_bfloat16* weight, float* residual,
    __nv_bfloat16* out, float eps, int centered
) {
    __shared__ float sums[8];
    const int tid = threadIdx.x, base = blockIdx.x * 6656 + tid;
    float v[26], sum = 0.f;
#pragma unroll
    for (int i = 0; i < 26; ++i) {
        v[i] = x[base + 256*i];
        sum = fmaf(v[i], v[i], sum);
    }
    sum = warp_reduce_sum(sum);
    if (!(tid & 31)) sums[tid >> 5] = sum;
    __syncthreads();
    const float total = warp_reduce_sum((tid & 31) < 8 ? sums[tid & 31] : 0.f);
    const float inv = 1.f / sqrtf(total / 6656.f + eps);
#pragma unroll
    for (int i = 0; i < 26; ++i) {
        const int j = base + 256*i;
        const float w = float(centered) + __bfloat162float(weight[tid + 256*i]);
        if (Residual) residual[j] = fmaf(v[i] * inv, w, residual[j]);
        else out[j] = __float2bfloat16_rn(v[i] * inv * w);
    }
}

// Muse sandwich-norm용 중심화 BF16 RMSNorm: `weight`는 저장된 w이며
// 층 내부는 1+w, 최종 출력은 w를 적용한다. 잔차는 FP32로 유지한다.
extern "C" __global__ void rmsnorm_bf16_centered_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t cols,
    float eps,
    int32_t centered
) {
    __shared__ float scratch[32];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows || cols <= 0) {
        return;
    }

    if (cols == 6656 && blockDim.x == 256) {
        muse_norm<false>(x, weight, nullptr, out, eps, centered);
        return;
    }
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t wid = tid >> 5;
    const int32_t nwarps = (static_cast<int32_t>(blockDim.x) + 31) >> 5;
    const float* xr = x + static_cast<int64_t>(row) * cols;

    float sum = 0.0f;
    for (int32_t i = tid; i < cols; i += static_cast<int32_t>(blockDim.x)) {
        const float v = xr[i];
        sum = fmaf(v, v, sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        scratch[wid] = sum;
    }
    __syncthreads();
    if (wid == 0) {
        float block_sum = (lane < nwarps) ? scratch[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            scratch[0] = block_sum;
        }
    }
    __syncthreads();

    const float inv_rms = 1.0f / sqrtf(scratch[0] / static_cast<float>(cols) + eps);
    __nv_bfloat16* orow = out + static_cast<int64_t>(row) * cols;
    for (int32_t i = tid; i < cols; i += static_cast<int32_t>(blockDim.x)) {
        const float v = xr[i];
        const float w = float(centered) + __bfloat162float(weight[i]);
        orow[i] = __float2bfloat16_rn(v * inv_rms * w);
    }
}

// Muse post-norm + residual add: residual += RMSNorm(branch, 1+w, eps).
// `residual`는 제자리 갱신되고, `branch`/`weight`와 겹치지 않아야 한다.
extern "C" __global__ void residual_add_rmsnorm_centered_bf16_kernel(
    float* __restrict__ residual,
    const float* __restrict__ branch,
    const __nv_bfloat16* __restrict__ weight,
    int32_t rows,
    int32_t cols,
    float eps
) {
    __shared__ float scratch[32];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows || cols <= 0) {
        return;
    }

    if (cols == 6656 && blockDim.x == 256) {
        muse_norm<true>(branch, weight, residual, nullptr, eps, 1);
        return;
    }
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t wid = tid >> 5;
    const int32_t nwarps = (static_cast<int32_t>(blockDim.x) + 31) >> 5;
    const float* br = branch + static_cast<int64_t>(row) * cols;
    float* rr = residual + static_cast<int64_t>(row) * cols;

    float sum = 0.0f;
    for (int32_t i = tid; i < cols; i += static_cast<int32_t>(blockDim.x)) {
        const float v = br[i];
        sum = fmaf(v, v, sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        scratch[wid] = sum;
    }
    __syncthreads();
    if (wid == 0) {
        float block_sum = (lane < nwarps) ? scratch[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            scratch[0] = block_sum;
        }
    }
    __syncthreads();

    const float inv_rms = 1.0f / sqrtf(scratch[0] / static_cast<float>(cols) + eps);
    for (int32_t i = tid; i < cols; i += static_cast<int32_t>(blockDim.x)) {
        const float v = br[i];
        const float w = 1.0f + __bfloat162float(weight[i]);
        rr[i] = fmaf(v * inv_rms, w, rr[i]);
    }
}

// RMSNorm + 토큰별 동적 대칭 INT8 양자화 융합(행당 1블록).
// `scale[row] = absmax / 127.0f`, `q = clamp(rint(y / scale), -127, 127)`.
extern "C" __global__ void rmsnorm_to_i8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    int8_t* __restrict__ out_q,
    float* __restrict__ out_scale,
    int32_t rows,
    int32_t cols,
    float eps
) {
    __shared__ float scratch[32];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows || cols <= 0) {
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t wid = tid >> 5;
    const int32_t nwarps = (static_cast<int32_t>(blockDim.x) + 31) >> 5;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * cols;

    float sum = 0.0f;
    for (int32_t i = tid; i < cols; i += static_cast<int32_t>(blockDim.x)) {
        const float v = __bfloat162float(xr[i]);
        sum = fmaf(v, v, sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        scratch[wid] = sum;
    }
    __syncthreads();
    if (wid == 0) {
        float block_sum = (lane < nwarps) ? scratch[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            scratch[0] = block_sum;
        }
    }
    __syncthreads();
    const float inv_rms = rsqrtf(scratch[0] / static_cast<float>(cols) + eps);

    // 2패스: 정규화 값의 행별 absmax 계산(가중치 포함).
    float local_max = 0.0f;
    for (int32_t i = tid; i < cols; i += static_cast<int32_t>(blockDim.x)) {
        const float v = __bfloat162float(xr[i]);
        const float w = __bfloat162float(weight[i]);
        const float y = v * inv_rms * w;
        local_max = fmaxf(local_max, fabsf(y));
    }
    local_max = warp_reduce_max(local_max);
    __syncthreads();
    if (lane == 0) {
        scratch[wid] = local_max;
    }
    __syncthreads();
    if (wid == 0) {
        float block_max = (lane < nwarps) ? scratch[lane] : 0.0f;
        block_max = warp_reduce_max(block_max);
        if (lane == 0) {
            scratch[0] = block_max;
        }
    }
    __syncthreads();

    const float absmax = scratch[0];
    const float scale = absmax / 127.0f;
    if (tid == 0) {
        out_scale[row] = scale;
    }
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    int8_t* qrow = out_q + static_cast<int64_t>(row) * cols;
    for (int32_t i = tid; i < cols; i += static_cast<int32_t>(blockDim.x)) {
        const float v = __bfloat162float(xr[i]);
        const float w = __bfloat162float(weight[i]);
        const float y = v * inv_rms * w;
        int32_t q = __float2int_rn(y * inv_scale);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        qrow[i] = static_cast<int8_t>(q);
    }
}

// Muse centered RMSNorm(FP32 잔차 입력, BF16 가중치) + 토큰별 동적 INT8 양자화.
// `centered != 0`이면 내부 가중치를 `1 + weight`로 적용한다.
extern "C" __global__ void rmsnorm_to_i8_centered_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    int8_t* __restrict__ out_q,
    float* __restrict__ out_scale,
    int32_t rows,
    int32_t cols,
    float eps,
    int32_t centered
) {
    __shared__ float scratch[32];
    __shared__ float red[8];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows || cols <= 0) {
        return;
    }
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t wid = tid >> 5;
    const int32_t nwarps = (static_cast<int32_t>(blockDim.x) + 31) >> 5;
    const float* xr = x + static_cast<int64_t>(row) * cols;
    int8_t* qrow = out_q + static_cast<int64_t>(row) * cols;

    if (cols == 6656 && blockDim.x == 256) {
        const int32_t base = row * 6656 + tid;
        float v[26];
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 26; ++i) {
            v[i] = x[base + 256 * i];
            sum = fmaf(v[i], v[i], sum);
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            red[wid] = sum;
        }
        __syncthreads();
        const float total = warp_reduce_sum(lane < 8 ? red[lane] : 0.0f);
        const float inv_rms = rsqrtf(total / 6656.0f + eps);

        float local_max = 0.0f;
#pragma unroll
        for (int i = 0; i < 26; ++i) {
            const float w =
                static_cast<float>(centered) + __bfloat162float(weight[tid + 256 * i]);
            const float y = v[i] * inv_rms * w;
            local_max = fmaxf(local_max, fabsf(y));
        }
        local_max = warp_reduce_max(local_max);
        __syncthreads();
        if (lane == 0) {
            red[wid] = local_max;
        }
        __syncthreads();
        const float absmax = warp_reduce_max(lane < 8 ? red[lane] : 0.0f);
        const float scale = absmax / 127.0f;
        if (tid == 0) {
            out_scale[row] = scale;
        }
        const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
#pragma unroll
        for (int i = 0; i < 26; ++i) {
            const float w =
                static_cast<float>(centered) + __bfloat162float(weight[tid + 256 * i]);
            const float y = v[i] * inv_rms * w;
            int32_t q = __float2int_rn(y * inv_scale);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            qrow[tid + 256 * i] = static_cast<int8_t>(q);
        }
        return;
    }

    float sum = 0.0f;
    for (int32_t i = tid; i < cols; i += static_cast<int32_t>(blockDim.x)) {
        const float v = xr[i];
        sum = fmaf(v, v, sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        scratch[wid] = sum;
    }
    __syncthreads();
    if (wid == 0) {
        float block_sum = (lane < nwarps) ? scratch[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            scratch[0] = block_sum;
        }
    }
    __syncthreads();
    const float inv_rms = rsqrtf(scratch[0] / static_cast<float>(cols) + eps);

    float local_max = 0.0f;
    for (int32_t i = tid; i < cols; i += static_cast<int32_t>(blockDim.x)) {
        const float w =
            static_cast<float>(centered) + __bfloat162float(weight[i]);
        const float y = xr[i] * inv_rms * w;
        local_max = fmaxf(local_max, fabsf(y));
    }
    local_max = warp_reduce_max(local_max);
    __syncthreads();
    if (lane == 0) {
        scratch[wid] = local_max;
    }
    __syncthreads();
    if (wid == 0) {
        float block_max = (lane < nwarps) ? scratch[lane] : 0.0f;
        block_max = warp_reduce_max(block_max);
        if (lane == 0) {
            scratch[0] = block_max;
        }
    }
    __syncthreads();
    const float absmax = scratch[0];
    const float scale = absmax / 127.0f;
    if (tid == 0) {
        out_scale[row] = scale;
    }
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    for (int32_t i = tid; i < cols; i += static_cast<int32_t>(blockDim.x)) {
        const float w =
            static_cast<float>(centered) + __bfloat162float(weight[i]);
        const float y = xr[i] * inv_rms * w;
        int32_t q = __float2int_rn(y * inv_scale);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        qrow[i] = static_cast<int8_t>(q);
    }
}

// BF16 활성 행렬을 토큰별 동적 대칭 INT8로 양자화한다.
// 보정 대상인 O와 SWA Down에서는 반올림 잔차 [-0.5, 0.5]도 254배로 확대해 별도 INT8 행으로 저장한다.
// `out_scale[row] = absmax / 127.0f`, `q = clamp(rint(x / scale), -127, 127)`.
extern "C" __global__ void quant_bf16_to_i8_kernel(
    const __nv_bfloat16* __restrict__ x,
    int8_t* __restrict__ out_q,
    float* __restrict__ out_scale,
    int32_t rows,
    int32_t cols,
    int8_t* __restrict__ residual
) {
    __shared__ float scratch[32];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows || cols <= 0) {
        return;
    }
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t wid = tid >> 5;
    const int32_t nwarps = (static_cast<int32_t>(blockDim.x) + 31) >> 5;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * cols;

    float local_max = 0.0f;
    for (int32_t i = tid; i < cols; i += static_cast<int32_t>(blockDim.x)) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(xr[i])));
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) {
        scratch[wid] = local_max;
    }
    __syncthreads();
    if (wid == 0) {
        float block_max = (lane < nwarps) ? scratch[lane] : 0.0f;
        block_max = warp_reduce_max(block_max);
        if (lane == 0) {
            scratch[0] = block_max;
        }
    }
    __syncthreads();
    const float absmax = scratch[0];
    const float scale = absmax / 127.0f;
    if (tid == 0) {
        out_scale[row] = scale;
    }
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    int8_t* qrow = out_q + static_cast<int64_t>(row) * cols;
    for (int32_t i = tid; i < cols; i += static_cast<int32_t>(blockDim.x)) {
        const float v = __bfloat162float(xr[i]);
        int32_t q = __float2int_rn(v * inv_scale);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        qrow[i] = static_cast<int8_t>(q);
        if (residual) {
            const float rem = (v * inv_scale - float(q)) * 254.0f;
            const int32_t qr = max(-127, min(127, __float2int_rn(rem)));
            residual[static_cast<int64_t>(row) * cols + i] = static_cast<int8_t>(qr);
        }
    }
}

// NeoX 절반 분할 RoPE(BF16). 각 (token, head, pair i)에 대해
//   out[i]        = x[i] * cos - x[i + half] * sin
//   out[i + half] = x[i + half] * cos + x[i] * sin
// 위치는 `(positions ? positions[token] : token) + pos_offset`이다.
// 입력/출력은 NVFP4 GEMV의 BF16 출력과 동일한 2바이트 BF16이다.
extern "C" __global__ void neox_rope_f16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ positions,
    int32_t num_tokens,
    int32_t num_heads,
    int32_t head_dim,
    float theta,
    int32_t pos_offset
) {
    if (num_tokens <= 0 || num_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) {
        return;
    }
    const int32_t half_dim = head_dim >> 1;
    const int64_t pairs_per_token = static_cast<int64_t>(num_heads) * half_dim;
    const int64_t total_pairs = static_cast<int64_t>(num_tokens) * pairs_per_token;
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + static_cast<int64_t>(threadIdx.x);
    if (idx >= total_pairs) {
        return;
    }

    const int64_t token = idx / pairs_per_token;
    const int64_t rem = idx - token * pairs_per_token;
    const int32_t head = static_cast<int32_t>(rem / half_dim);
    const int32_t i = static_cast<int32_t>(rem - static_cast<int64_t>(head) * half_dim);

    const int32_t rel_pos = positions ? positions[token] : static_cast<int32_t>(token);
    const int32_t pos = rel_pos + pos_offset;
    const float freq = powf(theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
    const float angle = static_cast<float>(pos) * freq;
    float s = 0.0f;
    float c = 1.0f;
    sincosf(angle, &s, &c);

    const int64_t base = (token * num_heads + head) * head_dim;
    const float x0 = __bfloat162float(x[base + i]);
    const float x1 = __bfloat162float(x[base + i + half_dim]);
    out[base + i] = __float2bfloat16_rn(x0 * c - x1 * s);
    out[base + i + half_dim] = __float2bfloat16_rn(x1 * c + x0 * s);
}

// 39개 SWA 층의 모든 Q/K 헤드가 토큰별 회전표 한 벌을 공유한다.
extern "C" __global__ void muse_rope_table_kernel(
    const int32_t* positions, float2* table, float theta
) {
    const int pos = positions[blockIdx.x], d = threadIdx.x;
    const double freq = pow(double(theta), -2.0 * d / 128);
    double sl, cl, sh, ch;
    sincos((pos & 255) * freq, &sl, &cl);
    sincos((pos & ~255) * freq, &sh, &ch);
    table[blockIdx.x * 64 + d] = make_float2(
        float(ch)*float(cl) - float(sh)*float(sl),
        float(sh)*float(cl) + float(ch)*float(sl));
}

// Muse 전용 Q/K 전처리. 한 워프가 128차원 헤드 하나를 정규화한다.
// SWA는 64쌍 전체를 회전하고 Global은 theta=0으로 회전만 생략한다.
extern "C" __global__ void muse_qk_prep_kernel(
    const float* __restrict__ x, float* __restrict__ out,
    const float2* __restrict__ table, int rows, int heads, int dim,
    float theta, float scale
) {
    const int h = blockIdx.x;
    if (h >= rows * heads || dim != 128) return;
    const int i = threadIdx.x * 4;
    const int base = h * dim + i;
    const float4 v = *reinterpret_cast<const float4*>(x + base);
    const float ss = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    const float f = scale / sqrtf(warp_reduce_sum(ss) / dim + 1.e-5f);
    const float vals[] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = vals[j] * f;
        float y = a;
        if (theta > 0.f) {
            const float b = __shfl_xor_sync(0xffffffffu, a, 16);
            const int d = (i + j) & 63;
            const float2 rotation = table[(h / heads)*64 + d];
            const float c = rotation.x, s = rotation.y;
            y = a * c + (i < 64 ? -b : b) * s;
        }
        out[base + j] = y;
    }
}

// FITQ 임베딩(BF16 exact) → FP32 잔차 변환 헬퍼.
extern "C" __global__ void bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ x, float* __restrict__ out, int32_t n
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<int64_t>(n)) {
        out[i] = __bfloat162float(x[i]);
    }
}

// FITQ LM-head 로짓 후처리: `out = cap * tanh(x * scale / cap)` (cap<=0이면 scale만).
extern "C" __global__ void fitq_logit_scale_softcap_kernel(
    float* __restrict__ x, int32_t n, float scale, float cap
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<int64_t>(n)) return;
    const float y = x[i] * scale;
    x[i] = (cap > 0.0f) ? cap * tanhf(y / cap) : y;
}

// FITQ BF16 임베딩 테이블에서 토큰 행을 FP32로 룩업한다(무정규화, DFlash 블록 임베딩용).
extern "C" __global__ void fitq_bf16_lookup_rows_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ table,
    float* __restrict__ out,
    int32_t rows, int32_t vocab, int32_t hidden
) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows || hidden <= 0) return;
    const int32_t tok = token_ids[row];
    float* dst = out + static_cast<int64_t>(row) * hidden;
    if (tok < 0 || tok >= vocab) {
        for (int32_t i = threadIdx.x; i < hidden; i += blockDim.x) dst[i] = 0.0f;
        return;
    }
    const __nv_bfloat16* src = table + static_cast<int64_t>(tok) * hidden;
    for (int32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        dst[i] = __bfloat162float(src[i]);
    }
}

// FP32 평면 [rows, cols]를 BF16 목적 행렬의 지정 열 오프셋에 행 간격(dst_stride)으로 기록.
extern "C" __global__ void fitq_f32_plane_to_bf16_strided_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int32_t rows, int32_t cols, int32_t dst_stride, int32_t dst_col_off
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * cols;
    if (idx >= total) return;
    const int32_t r = static_cast<int32_t>(idx / cols);
    const int32_t c = static_cast<int32_t>(idx - static_cast<int64_t>(r) * cols);
    dst[static_cast<int64_t>(r) * dst_stride + dst_col_off + c] =
        __float2bfloat16_rn(src[idx]);
}
