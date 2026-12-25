//! sm_86 DFlash2 5층 드래프터 순전파 보조 커널.
//!
//! 실제 `dflash.*` 가중치(가중치 NVFP4는 기존 `nvfp4_prefill_m64_kernel` 재사용)를
//! 대상으로 다음 연산을 제공한다.
//!
//! - `dflash_embed_rows_kernel`: 모델 NVFP4 임베딩 행을 정규화 없이 FP32로 복원
//! - `dflash_rmsnorm_kernel`: BF16 가중치 RMSNorm(FP32/BF16 동시 출력)
//! - `dflash_f32_to_bf16_kernel`, `dflash_add_f32_kernel`
//! - `dflash_dyn_conv2_kernel`: 2-tap 그룹 동적 컨볼루션(`[prepare/finish][tap][H]`)
//! - `dflash_q_prepare_kernel`, `dflash_kv_prepare_kernel`: 헤드 RMSNorm + NeoX RoPE,
//!   FP16 드래프터 KV 링 저장
//! - `dflash_attn_kernel`: 비인과(non-causal) 블록 슬라이딩 윈도우 GQA 어텐션
//! - `dflash_selector_topk_kernel`, `dflash_selector_path_kernel`: LM-head top-k
//!   로그확률 + 저랭크 selector pred/succ 점수 탐욕 경로
//! - `dflash_bf16_gemm_rows_kernel`: selector.hidden·conv 투영 BF16 GEMM(가중치 행 1회 로드)
//!
//! 컴파일: nvcc -O3 -arch=sm_86 -cubin dflash2.cu -o dflash2.cubin

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

// FITQ t4 디코더(fitq_sm86.cu와 동일 상수·수식). dflash2.cubin은 별도 컴파일 단위다.
static __device__ __constant__ uint32_t FITQ_K0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static __device__ __constant__ uint32_t FITQ_K1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

__device__ __forceinline__ uint32_t fitq_dec_t4_chunk(uint32_t x, uint32_t wf, int c) {
    const uint32_t A = x * FITQ_K0[c];
    const uint32_t B = x * FITQ_K1[c];
    const uint32_t coarse =
        (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
    const uint32_t fine = (wf >> (2 * c)) & 0x03030303u;
    return coarse + (fine << 2);
}

__device__ __forceinline__ float dflash_warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float dflash_block_sum(float v, float* red, int tid) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    v = dflash_warp_sum(v);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float total = 0.0f;
    for (int w = 0; w < nwarps; ++w) total += red[w];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float dflash_bf16_at(const __nv_bfloat16* p, int64_t i) {
    return __bfloat162float(p[i]);
}

// ------------------------------------------------------------------ 원소 연산

extern "C" __global__ void dflash_f32_to_bf16_kernel(
    const float* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int32_t n
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<int64_t>(n)) {
        out[i] = __float2bfloat16_rn(x[i]);
    }
}

extern "C" __global__ void dflash_add_f32_kernel(
    float* __restrict__ acc,
    const float* __restrict__ src,
    int32_t n
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < static_cast<int64_t>(n)) {
        acc[i] += src[i];
    }
}

// ------------------------------------------------------------------ RMSNorm

extern "C" __global__ void dflash_rmsnorm_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t rows,
    int32_t cols,
    float eps
) {
    __shared__ float red[32];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows || cols <= 0) return;
    const float* xr = x + static_cast<int64_t>(row) * cols;
    float ss = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < cols; i += static_cast<int>(blockDim.x)) {
        const float v = xr[i];
        ss = fmaf(v, v, ss);
    }
    ss = dflash_block_sum(ss, red, static_cast<int>(threadIdx.x));
    const float inv = rsqrtf(ss / static_cast<float>(cols) + eps);
    for (int i = static_cast<int>(threadIdx.x); i < cols; i += static_cast<int>(blockDim.x)) {
        const float y = xr[i] * inv * __bfloat162float(weight[i]);
        if (out_f32 != nullptr) {
            out_f32[static_cast<int64_t>(row) * cols + i] = y;
        }
        if (out_bf16 != nullptr) {
            out_bf16[static_cast<int64_t>(row) * cols + i] = __float2bfloat16_rn(y);
        }
    }
}

// ------------------------------------------------------------------ 2-tap 동적 컨볼루션

extern "C" __global__ void dflash_dyn_conv2_kernel(
    const float* __restrict__ x,
    const float* __restrict__ dyn,
    int32_t ld_dyn,
    const __nv_bfloat16* __restrict__ base,
    float* __restrict__ out,
    int32_t rows,
    int32_t hidden,
    int32_t conv_group,
    int32_t mode,
    __nv_bfloat16* __restrict__ out_bf16
) {
    const int64_t total = static_cast<int64_t>(rows) * hidden;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total || hidden <= 0 || conv_group <= 0) return;
    const int64_t t = idx / hidden;
    const int32_t c = static_cast<int32_t>(idx % hidden);
    const int32_t groups = hidden / conv_group;
    const float* dr = dyn + t * ld_dyn;
    const int32_t g = c / conv_group;
    float acc = (__bfloat162float(base[c]) + dr[g]) * x[idx];
    if (t > 0) {
        acc += (__bfloat162float(base[hidden + c]) + dr[groups + g]) * x[idx - hidden];
    }
    float y = acc;
    if (mode == 0) {
        out[idx] = acc;
    } else {
        y = __fadd_rn(out[idx], acc);  // 기존 별도 잔차 덧셈과 같은 반올림
        out[idx] = y;
    }
    // dflash_f32_to_bf16_kernel 융합(같은 반올림, out_bf16이 있을 때만).
    if (out_bf16 != nullptr) out_bf16[idx] = __float2bfloat16_rn(y);
}

// ------------------------------------------------------------------ Q/K/V 준비

extern "C" __global__ void dflash_q_prepare_kernel(
    const float* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ q_norm,
    float* __restrict__ q_out,
    const int32_t* __restrict__ positions,
    int32_t rows,
    int32_t n_head,
    int32_t head_dim,
    float eps,
    float theta
) {
    __shared__ float red[32];
    __shared__ float xs[256];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (row >= rows || head >= n_head || d >= head_dim || head_dim > 256 || head_dim <= 0) return;
    const int64_t base = (static_cast<int64_t>(row) * n_head + head) * head_dim;
    const float x = q_in[base + d];
    float ss = dflash_block_sum(x * x, red, d);
    const float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
    const float y = x * inv * __bfloat162float(q_norm[d]);
    xs[d] = y;
    __syncthreads();
    const int half = head_dim >> 1;
    const int i = (d < half) ? d : (d - half);
    float out = y;
    if (d < head_dim && head_dim >= 2) {
        const float inv_freq = powf(theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
        const float ang = static_cast<float>(positions[row]) * inv_freq;
        float sn = 0.0f, cs = 1.0f;
        sincosf(ang, &sn, &cs);
        if (d < half) {
            out = y * cs - xs[d + half] * sn;
        } else {
            out = y * cs + xs[d - half] * sn;
        }
    }
    q_out[base + d] = out;
}

extern "C" __global__ void dflash_kv_prepare_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ k_norm,
    __half* __restrict__ k_ring,
    __half* __restrict__ v_ring,
    const int32_t* __restrict__ positions,
    int32_t rows,
    int32_t n_kv,
    int32_t head_dim,
    int32_t cells,
    float eps,
    float theta
) {
    __shared__ float red[32];
    __shared__ float xs[256];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (row >= rows || head >= n_kv || d >= head_dim || head_dim > 256 || head_dim <= 0 || cells <= 0) return;
    const int64_t src_base = (static_cast<int64_t>(row) * n_kv + head) * head_dim;
    const float x = k_in[src_base + d];
    float ss = dflash_block_sum(x * x, red, d);
    const float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
    const float y = x * inv * __bfloat162float(k_norm[d]);
    xs[d] = y;
    __syncthreads();
    const int half = head_dim >> 1;
    const int i = (d < half) ? d : (d - half);
    float out = y;
    if (d < head_dim && head_dim >= 2) {
        const float inv_freq = powf(theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
        const float ang = static_cast<float>(positions[row]) * inv_freq;
        float sn = 0.0f, cs = 1.0f;
        sincosf(ang, &sn, &cs);
        if (d < half) {
            out = y * cs - xs[d + half] * sn;
        } else {
            out = y * cs + xs[d - half] * sn;
        }
    }
    int32_t pos = positions[row];
    if (pos < 0) pos = ((pos % cells) + cells) % cells;
    const int64_t cell = pos % cells;
    const int64_t dst = (cell * n_kv + head) * head_dim + d;
    k_ring[dst] = __float2half_rn(out);
    v_ring[dst] = __float2half_rn(v_in[src_base + d]);
}

// ------------------------------------------------------------------ 비인과 블록 어텐션

extern "C" __global__ void dflash_attn_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k_ring,
    const __half* __restrict__ v_ring,
    float* __restrict__ out,
    int32_t rows,
    int32_t n_head,
    int32_t n_kv,
    int32_t head_dim,
    int32_t cells,
    int32_t window,
    const int32_t* __restrict__ params,
    int32_t block_rows
) {
    // 4워프(128스레드) GQA 협력 SMEM 타일링 경로:
    // 같은 kv_head를 공유하는 4개 Q헤드가 TILE_K=16 키의 K/V를 uint4로 1회 협력 로드하고
    // 16키당 온라인 max/rescale을 1회만 수행한다(K/V 읽기 4배·expf 16배 감소).
    // blockDim.x==32로 호출되면 기존 1워프 폴백을 유지한다.
    if (blockDim.x == 128 && head_dim == 128 && cells > 0 && n_kv > 0 && params != nullptr) {
        __shared__ __align__(16) __half sk[16 * 128];
        __shared__ __align__(16) __half sv[16 * 128];
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int32_t t = static_cast<int32_t>(blockIdx.x);
        const int32_t q_head = static_cast<int32_t>(blockIdx.y) * 4 + warp;
        if (t >= rows || q_head >= n_head) return;
        const int32_t block_pos0 = params[0];
        const int32_t min_pos = params[1];
        const int group = n_head / n_kv;
        const int kv_head = q_head / group;
        const int d0 = lane * 4;
        const int64_t qbase = (static_cast<int64_t>(t) * n_head + q_head) * 128 + d0;
        const float4 qf = *reinterpret_cast<const float4*>(q + qbase);
        const float scale = 0.08838834764831845f; // 1/sqrt(128)
        const float q0 = qf.x * scale, q1 = qf.y * scale, q2 = qf.z * scale, q3 = qf.w * scale;
        const int64_t row_pos = static_cast<int64_t>(block_pos0) + t;
        int64_t lo = static_cast<int64_t>(min_pos);
        if (window > 0) {
            const int64_t wlo = row_pos - static_cast<int64_t>(window) + 1;
            if (wlo > lo) lo = wlo;
        }
        if (lo < 0) lo = 0;
        const int64_t hi = static_cast<int64_t>(block_pos0) + block_rows;
        float m = -INFINITY;
        float l = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        const int load_row_sub = tid >> 4;   // 0..7 (8키)
        const int load_col_vec = tid & 15;   // 0..15 (각 uint4 = 8 half, 16*8=128)
        for (int64_t pos0 = lo; pos0 < hi; pos0 += 16) {
            const int tc = (hi - pos0 < 16) ? static_cast<int>(hi - pos0) : 16;
#pragma unroll
            for (int half_t = 0; half_t < 2; ++half_t) {
                const int kr = half_t * 8 + load_row_sub;
                if (kr < tc) {
                    const int cell = static_cast<int>((pos0 + kr) % cells);
                    const int64_t off = (static_cast<int64_t>(cell) * n_kv + kv_head) * 128 + load_col_vec * 8;
                    *reinterpret_cast<uint4*>(sk + kr * 128 + load_col_vec * 8) =
                        *reinterpret_cast<const uint4*>(k_ring + off);
                    *reinterpret_cast<uint4*>(sv + kr * 128 + load_col_vec * 8) =
                        *reinterpret_cast<const uint4*>(v_ring + off);
                }
            }
            __syncthreads();
            float scores[16];
            float tmax = -INFINITY;
            for (int j = 0; j < tc; ++j) {
                const __half2* kp = reinterpret_cast<const __half2*>(sk + j * 128 + d0);
                const float2 kf0 = __half22float2(kp[0]);
                const float2 kf1 = __half22float2(kp[1]);
                float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    dot += __shfl_xor_sync(0xffffffffu, dot, off);
                scores[j] = dot;
                tmax = fmaxf(tmax, dot);
            }
            const float next = fmaxf(m, tmax);
            const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - next);
            l *= alpha;
            a0 *= alpha; a1 *= alpha; a2 *= alpha; a3 *= alpha;
            for (int j = 0; j < tc; ++j) {
                const float pw = __expf(scores[j] - next);
                l += pw;
                const __half2* vp = reinterpret_cast<const __half2*>(sv + j * 128 + d0);
                const float2 vf0 = __half22float2(vp[0]);
                const float2 vf1 = __half22float2(vp[1]);
                a0 = fmaf(pw, vf0.x, a0);
                a1 = fmaf(pw, vf0.y, a1);
                a2 = fmaf(pw, vf1.x, a2);
                a3 = fmaf(pw, vf1.y, a3);
            }
            m = next;
            __syncthreads();
        }
        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const int64_t obase = (static_cast<int64_t>(t) * n_head + q_head) * 128 + d0;
        *reinterpret_cast<float4*>(out + obase) = make_float4(a0 * inv, a1 * inv, a2 * inv, a3 * inv);
        return;
    }
    // 기존 1워프 폴백 (blockDim.x == 32).
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const int32_t q_head = static_cast<int32_t>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (t >= rows || q_head >= n_head || head_dim != 128 || cells <= 0 || n_kv <= 0 || params == nullptr) return;
    const int32_t block_pos0 = params[0];
    const int32_t min_pos = params[1];
    const int d0 = lane * 4;
    const int group = n_head / n_kv;
    const int kv_head = q_head / group;
    const int64_t qbase = (static_cast<int64_t>(t) * n_head + q_head) * head_dim + d0;
    float qv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = q[qbase + i];
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const int64_t row_pos = static_cast<int64_t>(block_pos0) + t;
    int64_t lo = static_cast<int64_t>(min_pos);
    if (window > 0) {
        const int64_t wlo = row_pos - static_cast<int64_t>(window) + 1;
        if (wlo > lo) lo = wlo;
    }
    if (lo < 0) lo = 0;
    const int64_t hi = static_cast<int64_t>(block_pos0) + block_rows;
    float m = -INFINITY;
    float l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto consume = [&](int cell) {
        const int64_t off = (static_cast<int64_t>(cell) * n_kv + kv_head) * head_dim + d0;
        float k0, k1, k2, k3, v0, v1, v2, v3;
        const __half2 kh0 = *reinterpret_cast<const __half2*>(k_ring + off);
        const __half2 kh1 = *reinterpret_cast<const __half2*>(k_ring + off + 2);
        const __half2 vh0 = *reinterpret_cast<const __half2*>(v_ring + off);
        const __half2 vh1 = *reinterpret_cast<const __half2*>(v_ring + off + 2);
        const float2 kf0 = __half22float2(kh0), kf1 = __half22float2(kh1);
        const float2 vf0 = __half22float2(vh0), vf1 = __half22float2(vh1);
        k0 = kf0.x; k1 = kf0.y; k2 = kf1.x; k3 = kf1.y;
        v0 = vf0.x; v1 = vf0.y; v2 = vf1.x; v3 = vf1.y;
        float dot = qv[0]*k0 + qv[1]*k1 + qv[2]*k2 + qv[3]*k3;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, offset);
        }
        const float score = dot * scale;
        const float next = fmaxf(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - next);
        const float pweight = expf(score - next);
        l = l * alpha + pweight;
        acc[0] = acc[0] * alpha + pweight * v0;
        acc[1] = acc[1] * alpha + pweight * v1;
        acc[2] = acc[2] * alpha + pweight * v2;
        acc[3] = acc[3] * alpha + pweight * v3;
        m = next;
    };
    int cell = static_cast<int>(lo % cells);
    while (lo < hi) {
        const int count = static_cast<int>(min(hi - lo, static_cast<int64_t>(cells - cell)));
        const int end = cell + count;
        for (; cell + 7 < end; cell += 8) {
#pragma unroll
            for (int i = 0; i < 8; ++i) consume(cell + i);
        }
        for (; cell < end; ++cell) consume(cell);
        lo += count;
        cell = 0;
    }
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const int64_t obase = (static_cast<int64_t>(t) * n_head + q_head) * head_dim + d0;
#pragma unroll
    for (int i = 0; i < 4; ++i) out[obase + i] = acc[i] * inv;
}

// ------------------------------------------------------------------ BF16 GEMM

// 블록 1개가 출력 채널 n 2개를 담당한다(512스레드 = 16워프, 워프당 한 m행).
// 두 가중치 행 [n][k]을 공유 메모리에 1회씩 적재해 x를 한 번 소비로 두 출력을
// 누산하고, 워프 내 shuffle로 축소한다(중복 가중치·x 읽기 최소화). k <= 8192.
extern "C" __global__ void dflash_bf16_gemm_rows_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out,
    int32_t m_rows,
    int32_t n_rows,
    int32_t k
) {
    __shared__ __nv_bfloat16 wsh0[8192];
    __shared__ __nv_bfloat16 wsh1[8192];
    const int32_t n0 = static_cast<int32_t>(blockIdx.x) * 2;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    if (n0 >= n_rows || k <= 0 || k > 8192 || m_rows <= 0) return;
    const bool has1 = (n0 + 1) < n_rows;
    const __nv_bfloat16* wr0 = w + static_cast<int64_t>(n0) * k;
    const __nv_bfloat16* wr1 = has1 ? (wr0 + k) : wr0;
    for (int i = tid; i < k; i += static_cast<int>(blockDim.x)) {
        wsh0[i] = wr0[i];
        wsh1[i] = wr1[i];
    }
    __syncthreads();
    for (int32_t m = warp; m < m_rows; m += nwarps) {
        const __nv_bfloat16* xr = x + static_cast<int64_t>(m) * k;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        for (int i = lane; i < k; i += 32) {
            const float xv = __bfloat162float(xr[i]);
            sum0 = fmaf(xv, __bfloat162float(wsh0[i]), sum0);
            sum1 = fmaf(xv, __bfloat162float(wsh1[i]), sum1);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum0 += __shfl_down_sync(0xffffffffu, sum0, offset);
            sum1 += __shfl_down_sync(0xffffffffu, sum1, offset);
        }
        if (lane == 0) {
            const int64_t base = static_cast<int64_t>(m) * n_rows + n0;
            out[base] = sum0;
            if (has1) out[base + 1] = sum1;
        }
    }
}

// ------------------------------------------------------------------ 셀렉터 top-k / 경로

__device__ __forceinline__ bool dflash_better(float v, int32_t id, float bv, int32_t bi) {
    return v > bv || (v == bv && id < bi);
}

__device__ __forceinline__ void dflash_block_best(
    float& bv, int32_t& bi, float* red_v, int32_t* red_i, int tid
) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (dflash_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        red_v[warp] = bv;
        red_i[warp] = bi;
    }
    __syncthreads();
    bv = red_v[0];
    bi = red_i[0];
    for (int w = 1; w < nwarps; ++w) {
        if (dflash_better(red_v[w], red_i[w], bv, bi)) {
            bv = red_v[w];
            bi = red_i[w];
        }
    }
    __syncthreads();
}

extern "C" __global__ void dflash_selector_topk_kernel(
    const float* __restrict__ logits,
    int32_t rows,
    int32_t ld,
    int32_t vocab,
    int32_t top_k,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_lp
) {
    __shared__ float red_v[32];
    __shared__ int32_t red_i[32];
    __shared__ float cand_v[4096];
    __shared__ int32_t cand_i[4096];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int tid = static_cast<int32_t>(threadIdx.x);
    if (row >= rows || vocab <= 0 || top_k <= 0) return;
    // 모델 계약(top_k=16)에 맞춰 스레드당 로컬 top-16을 1패스로 유지한다.
    if (top_k > 16) top_k = 16;
    const float* src = logits + static_cast<int64_t>(row) * ld;
    const float neg_inf = -INFINITY;
    const int tstride = static_cast<int>(blockDim.x);
    const int ncand = tstride * 16;
    if (ncand > 4096) return;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        cand_v[k * tstride + tid] = neg_inf;
        cand_i[k * tstride + tid] = 0x7fffffff;
    }
#define DF_TOP_INSERT(VV, II) do { \
        if (dflash_better((VV), (II), cand_v[15 * tstride + tid], cand_i[15 * tstride + tid])) { \
            int p_ = 15; \
            while (p_ > 0 && dflash_better((VV), (II), cand_v[(p_ - 1) * tstride + tid], cand_i[(p_ - 1) * tstride + tid])) { \
                cand_v[p_ * tstride + tid] = cand_v[(p_ - 1) * tstride + tid]; \
                cand_i[p_ * tstride + tid] = cand_i[(p_ - 1) * tstride + tid]; \
                --p_; \
            } \
            cand_v[p_ * tstride + tid] = (VV); \
            cand_i[p_ * tstride + tid] = (II); \
        } } while (0)
    const int n4 = vocab & ~3;
    const int stride4 = tstride * 4;
    if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
        for (int i = tid * 4; i < n4; i += stride4) {
            const float4 v4 = *reinterpret_cast<const float4*>(src + i);
            const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float vv = (vals[q] != vals[q]) ? neg_inf : vals[q];
                DF_TOP_INSERT(vv, i + q);
            }
        }
        for (int i = n4 + tid; i < vocab; i += tstride) {
            const float vv = (src[i] != src[i]) ? neg_inf : src[i];
            DF_TOP_INSERT(vv, i);
        }
    } else {
        for (int i = tid; i < vocab; i += tstride) {
            const float vv = (src[i] != src[i]) ? neg_inf : src[i];
            DF_TOP_INSERT(vv, i);
        }
    }
#undef DF_TOP_INSERT
    __syncthreads();
    float bv = neg_inf;
    int32_t bi = 0x7fffffff;
    for (int idx = tid; idx < ncand; idx += static_cast<int>(blockDim.x)) {
        const float vv = cand_v[idx];
        const int32_t ii = cand_i[idx];
        if (ii != 0x7fffffff && vv > neg_inf && dflash_better(vv, ii, bv, bi)) {
            bv = vv;
            bi = ii;
        }
    }
    dflash_block_best(bv, bi, red_v, red_i, tid);
    const float mx = bv;
    float sum = 0.0f;
    if (isfinite(mx)) {
        const int n4 = vocab & ~3;
        const int stride4 = static_cast<int>(blockDim.x) * 4;
        if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
            for (int i = tid * 4; i < n4; i += stride4) {
                const float4 v4 = *reinterpret_cast<const float4*>(src + i);
                const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if (isfinite(vals[q])) sum += expf(vals[q] - mx);
                }
            }
            for (int i = n4 + tid; i < vocab; i += static_cast<int>(blockDim.x)) {
                const float v = src[i];
                if (isfinite(v)) sum += expf(v - mx);
            }
        } else {
            for (int i = tid; i < vocab; i += static_cast<int>(blockDim.x)) {
                const float v = src[i];
                const float vv = (v != v) ? neg_inf : v;
                if (isfinite(vv)) sum += expf(vv - mx);
            }
        }
        sum = dflash_block_sum(sum, red_v, tid);
    } else if (mx > 0.0f) {
        for (int i = tid; i < vocab; i += static_cast<int>(blockDim.x)) {
            if (src[i] == mx) sum += 1.0f;
        }
        sum = dflash_block_sum(sum, red_v, tid);
    }
    const float inf_lp = (mx > 0.0f && sum > 0.0f) ? (sum > 1.0f ? -logf(sum) : 0.0f) : neg_inf;
    float prev_v = INFINITY;
    int32_t prev_id = -1;
    for (int j = 0; j < top_k; ++j) {
        bv = neg_inf;
        bi = 0x7fffffff;
        for (int idx = tid; idx < ncand; idx += static_cast<int>(blockDim.x)) {
            const float vv = cand_v[idx];
            const int32_t ii = cand_i[idx];
            if (ii == 0x7fffffff || vv <= neg_inf) continue;
            const bool after = vv < prev_v || (vv == prev_v && ii > prev_id);
            if (after && dflash_better(vv, ii, bv, bi)) {
                bv = vv;
                bi = ii;
            }
        }
        dflash_block_best(bv, bi, red_v, red_i, tid);
        if (tid == 0) {
            const bool real = bi < vocab && bi >= 0 && bi != 0x7fffffff;
            out_ids[static_cast<int64_t>(row) * top_k + j] = real ? bi : -1;
            float lp = neg_inf;
            if (real) {
                if (isfinite(mx)) {
                    lp = bv - (mx + logf(sum));
                } else if (mx > 0.0f) {
                    lp = (bv == mx) ? inf_lp : neg_inf;
                }
            }
            out_lp[static_cast<int64_t>(row) * top_k + j] = lp;
        }
        prev_v = bv;
        prev_id = bi;
        __syncthreads();
    }
}

// ------------------------------------------------------------------ 셀렉터 top-k 분할(2커널)
// dflash_selector_topk_kernel(행당 1블록, 15블록)을 (행 × 청크) 부분 top-16 + 행별 병합으로
// 나눈다. 후보 ID·순서는 dflash_better 동점 규칙으로 원 커널과 같고, 로그확률의
// log-sum-exp는 청크별 (max, sum) 병합이라 부동소수 반올림 수준만 다르다(드래프터 전용).
// partial 레이아웃(float/int32 공용 32비트 슬롯): [row][chunk][16 v | 16 id | max | sum].
static constexpr int DF_TOPK_PART_STRIDE = 34;

extern "C" __global__ void dflash_selector_topk_partial_kernel(
    const float* __restrict__ logits,
    int32_t rows,
    int32_t ld,
    int32_t vocab,
    float* __restrict__ partial
) {
    __shared__ float red_v[32];
    __shared__ int32_t red_i[32];
    __shared__ float cand_v[16 * 256];
    __shared__ int32_t cand_i[16 * 256];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t chunk = static_cast<int32_t>(blockIdx.y);
    const int32_t nchunk = static_cast<int32_t>(gridDim.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int ts = static_cast<int>(blockDim.x);
    if (row >= rows || vocab <= 0 || ts > 256) return;
    const float neg_inf = -INFINITY;
    // 청크 경계는 4의 배수(float4 정렬 유지).
    const int32_t per = ((vocab + nchunk - 1) / nchunk + 3) & ~3;
    const int32_t c0 = min(vocab, chunk * per);
    const int32_t c1 = min(vocab, c0 + per);
    const float* src = logits + static_cast<int64_t>(row) * ld;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        cand_v[k * ts + tid] = neg_inf;
        cand_i[k * ts + tid] = 0x7fffffff;
    }
#define DF_TOP_INSERT2(VV, II) do { \
        if (dflash_better((VV), (II), cand_v[15 * ts + tid], cand_i[15 * ts + tid])) { \
            int p_ = 15; \
            while (p_ > 0 && dflash_better((VV), (II), cand_v[(p_ - 1) * ts + tid], cand_i[(p_ - 1) * ts + tid])) { \
                cand_v[p_ * ts + tid] = cand_v[(p_ - 1) * ts + tid]; \
                cand_i[p_ * ts + tid] = cand_i[(p_ - 1) * ts + tid]; \
                --p_; \
            } \
            cand_v[p_ * ts + tid] = (VV); \
            cand_i[p_ * ts + tid] = (II); \
        } } while (0)
    float lmax = neg_inf;
    const bool vec = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u);
    const int32_t v1 = vec ? (c0 + ((c1 - c0) & ~3)) : c0;
    for (int32_t i = c0 + tid * 4; i < v1; i += ts * 4) {
        const float4 v4 = *reinterpret_cast<const float4*>(src + i);
        const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float vv = (vals[q] != vals[q]) ? neg_inf : vals[q];
            lmax = fmaxf(lmax, vv);
            DF_TOP_INSERT2(vv, i + q);
        }
    }
    for (int32_t i = v1 + tid; i < c1; i += ts) {
        const float vv = (src[i] != src[i]) ? neg_inf : src[i];
        lmax = fmaxf(lmax, vv);
        DF_TOP_INSERT2(vv, i);
    }
#undef DF_TOP_INSERT2
    // 청크 max 및 (유한이면) Σexp(v - max), (+inf이면) +inf 개수.
    float bv = lmax;
    int32_t bi = 0;
    dflash_block_best(bv, bi, red_v, red_i, tid);
    const float cmax = bv;
    float sum = 0.0f;
    if (isfinite(cmax)) {
        for (int32_t i = c0 + tid; i < c1; i += ts) {
            const float v = src[i];
            if (isfinite(v)) sum += expf(v - cmax);
        }
    } else if (cmax > 0.0f) {
        for (int32_t i = c0 + tid; i < c1; i += ts) {
            if (src[i] == cmax) sum += 1.0f;
        }
    }
    sum = dflash_block_sum(sum, red_v, tid);
    // 스레드별 정렬 목록의 헤드 포인터 병합으로 청크 top-16 추출.
    float* out = partial + (static_cast<int64_t>(row) * nchunk + chunk) * DF_TOPK_PART_STRIDE;
    int32_t* out_i = reinterpret_cast<int32_t*>(out);
    int h = 0;
    for (int j = 0; j < 16; ++j) {
        float hv = neg_inf;
        int32_t hi = 0x7fffffff;
        if (h < 16) {
            hv = cand_v[h * ts + tid];
            hi = cand_i[h * ts + tid];
            if (hi == 0x7fffffff || !(hv > neg_inf)) { hv = neg_inf; hi = 0x7fffffff; }
        }
        float wv = hv;
        int32_t wi = hi;
        dflash_block_best(wv, wi, red_v, red_i, tid);
        if (wi != 0x7fffffff && hi == wi) ++h;
        if (tid == 0) {
            out[j] = wv;
            out_i[16 + j] = wi;
        }
    }
    if (tid == 0) {
        out[32] = cmax;
        out[33] = sum;
    }
}

// 행별 병합: 청크(≤32)마다 정렬된 top-16을 워프 1개가 헤드 포인터로 병합하고,
// 청크 (max, sum)을 log-sum-exp로 합쳐 dflash_selector_topk_kernel과 같은 출력을 쓴다.
extern "C" __global__ void dflash_selector_topk_merge_kernel(
    const float* __restrict__ partial,
    int32_t rows,
    int32_t nchunk,
    int32_t vocab,
    int32_t top_k,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_lp
) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (row >= rows || top_k <= 0 || nchunk <= 0 || nchunk > 32 || lane >= 32) return;
    if (top_k > 16) top_k = 16;
    const float neg_inf = -INFINITY;
    const float* base = partial + static_cast<int64_t>(row) * nchunk * DF_TOPK_PART_STRIDE;
    const bool own = lane < nchunk;
    const float* mine = base + lane * DF_TOPK_PART_STRIDE;
    const int32_t* mine_i = reinterpret_cast<const int32_t*>(mine);
    const float cmax = own ? mine[32] : neg_inf;
    const float csum = own ? mine[33] : 0.0f;
    float mx = cmax;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float s = 0.0f;
    if (own) {
        if (isfinite(mx)) {
            if (isfinite(cmax)) s = csum * expf(cmax - mx);
        } else if (mx > 0.0f) {
            if (cmax == mx) s = csum;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float sum = s;
    const float inf_lp = (mx > 0.0f && sum > 0.0f) ? (sum > 1.0f ? -logf(sum) : 0.0f) : neg_inf;
    int h = 0;
    for (int j = 0; j < top_k; ++j) {
        float hv = neg_inf;
        int32_t hi = 0x7fffffff;
        if (own && h < 16) {
            hv = mine[h];
            hi = mine_i[16 + h];
            if (hi == 0x7fffffff || !(hv > neg_inf)) { hv = neg_inf; hi = 0x7fffffff; }
        }
        float bv = hv;
        int32_t bi = hi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (dflash_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (bi != 0x7fffffff && hi == bi) ++h;
        if (lane == 0) {
            const bool real = bi < vocab && bi >= 0 && bi != 0x7fffffff;
            out_ids[static_cast<int64_t>(row) * top_k + j] = real ? bi : -1;
            float lp = neg_inf;
            if (real) {
                if (isfinite(mx)) {
                    lp = bv - (mx + logf(sum));
                } else if (mx > 0.0f) {
                    lp = (bv == mx) ? inf_lp : neg_inf;
                }
            }
            out_lp[static_cast<int64_t>(row) * top_k + j] = lp;
        }
    }
}

// DFlash2 깊이별 Top-K 후보 간 pairwise selector 호환성 점수 행렬.
// `out_compat[((d * (top_k + 1) + p) * top_k) + c]`에
// `sum_r pred[parent(p)][r] * sel[d][r] * succ[child(d,c)][r]`를 기록한다.
// d==0에서 p==top_k(또는 모든 p)는 anchor 토큰을 부모로 사용하고,
// d>0에서 p<top_k는 직전 깊이 Top-K 후보 `top_ids[d-1][p]`를 부모로 사용한다.
// 그리드: dim3(rows), 블록: 256스레드.
extern "C" __global__ void dflash_selector_compat_kernel(
    const float* __restrict__ sel,
    const __nv_bfloat16* __restrict__ pred,
    const __nv_bfloat16* __restrict__ succ,
    int32_t rank,
    const int32_t* __restrict__ top_ids,
    int32_t rows,
    int32_t top_k,
    const int32_t* __restrict__ params,
    float* __restrict__ out_compat
) {
    const int32_t d = static_cast<int32_t>(blockIdx.x);
    if (d < 0 || d >= rows || rank <= 0 || top_k <= 0 || top_k > 64 || params == nullptr) {
        return;
    }
    const int32_t anchor = params[2];
    const int32_t parent_stride = top_k + 1;
    // 2D 고속 경로: grid=[rows, top_k+1], block=256 (8워프).
    // 블록 (d, p)가 pred[parent]*sel[d]를 SMEM에 1회만 적재하고, 8워프가 자식 succ를 코얼레싱 내적한다.
    if (gridDim.y > 1 && rank <= 512) {
        __shared__ float sh_ph[512];
        const int32_t p = static_cast<int32_t>(blockIdx.y);
        if (p >= parent_stride) return;
        const int32_t parent = (d == 0 || p >= top_k)
            ? anchor
            : top_ids[static_cast<int64_t>(d - 1) * top_k + p];
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5, lane = tid & 31;
        const int nwarps = static_cast<int>(blockDim.x) >> 5;
        if (parent >= 0) {
            const __nv_bfloat16* pr = pred + static_cast<int64_t>(parent) * rank;
            const float* hr = sel + static_cast<int64_t>(d) * rank;
            for (int r = tid; r < rank; r += static_cast<int>(blockDim.x)) {
                sh_ph[r] = __fmul_rn(__bfloat162float(pr[r]), hr[r]);
            }
        }
        __syncthreads();
        for (int32_t c = warp; c < top_k; c += nwarps) {
            const int32_t child = top_ids[static_cast<int64_t>(d) * top_k + c];
            float v = 0.0f;
            if (child >= 0 && parent >= 0) {
                const __nv_bfloat16* sr = succ + static_cast<int64_t>(child) * rank;
                for (int r = lane; r < rank; r += 32) {
                    v = __fmaf_rn(sh_ph[r], __bfloat162float(sr[r]), v);
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            }
            if (lane == 0) {
                out_compat[(static_cast<int64_t>(d) * parent_stride + p) * top_k + c] = v;
            }
        }
        return;
    }
    const int32_t total = parent_stride * top_k;
    for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < total;
         idx += static_cast<int32_t>(blockDim.x)) {
        const int32_t p = idx / top_k;
        const int32_t c = idx - p * top_k;
        const int32_t child = top_ids[static_cast<int64_t>(d) * top_k + c];
        const int32_t parent = (d == 0 || p >= top_k)
            ? anchor
            : top_ids[static_cast<int64_t>(d - 1) * top_k + p];
        float v = 0.0f;
        if (child >= 0 && parent >= 0) {
            const __nv_bfloat16* pr = pred + static_cast<int64_t>(parent) * rank;
            const __nv_bfloat16* sr = succ + static_cast<int64_t>(child) * rank;
            const float* hr = sel + static_cast<int64_t>(d) * rank;
            for (int32_t r = 0; r < rank; ++r) {
                const float ph = __fmul_rn(__bfloat162float(pr[r]), hr[r]);
                v = __fmaf_rn(ph, __bfloat162float(sr[r]), v);
            }
        }
        out_compat[(static_cast<int64_t>(d) * parent_stride + p) * top_k + c] = v;
    }
}

// compat 행렬을 그대로 재사용하는 초경량 1워프 경로 선택 커널(pred/succ 내적 중복 제거, 64us->2us).
extern "C" __global__ void __launch_bounds__(32) dflash_selector_path_from_compat_kernel(
    const float* __restrict__ compat,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_lp,
    int32_t rows,
    int32_t top_k,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_conf
) {
    const int lane = static_cast<int>(threadIdx.x);
    if (rows <= 0 || top_k <= 0 || top_k > 32 || lane >= 32) return;
    const int32_t parent_stride = top_k + 1;
    int32_t prev_k = top_k;
    for (int32_t p = 0; p < rows; ++p) {
        const bool ok = lane < top_k;
        const int32_t cand = ok ? top_ids[static_cast<int64_t>(p) * top_k + lane] : -1;
        const float raw_s = (ok && cand >= 0 && cand < 0x7fffffff)
            ? (top_lp[static_cast<int64_t>(p) * top_k + lane] +
               compat[(static_cast<int64_t>(p) * parent_stride + prev_k) * top_k + lane])
            : -INFINITY;
        const float s = (raw_s == raw_s) ? raw_s : -INFINITY;
        float bv = s;
        int32_t bk = (s > -INFINITY) ? lane : 0x7fffffff;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int32_t ok_idx = __shfl_xor_sync(0xffffffffu, bk, o);
            if (ov > bv || (ov == bv && ok_idx < bk)) { bv = ov; bk = ok_idx; }
        }
        const float best_s = __shfl_sync(0xffffffffu, bv, 0);
        const int32_t best_k = __shfl_sync(0xffffffffu, bk, 0);
        float ez = (best_k != 0x7fffffff && isfinite(best_s) && s > -INFINITY) ? expf(s - best_s) : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ez += __shfl_xor_sync(0xffffffffu, ez, o);
        if (lane == 0) {
            const float z = (best_k != 0x7fffffff && isfinite(best_s)) ? ez : 1.0f;
            out_ids[p] = (best_k != 0x7fffffff) ? top_ids[static_cast<int64_t>(p) * top_k + best_k] : 0;
            out_conf[p] = (z > 0.0f) ? (1.0f / z) : 0.0f;
        }
        prev_k = (best_k != 0x7fffffff) ? best_k : 0;
    }
}

extern "C" __global__ void dflash_selector_path_kernel(
    const float* __restrict__ sel,
    const __nv_bfloat16* __restrict__ pred,
    const __nv_bfloat16* __restrict__ succ,
    int32_t rank,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_lp,
    int32_t rows,
    int32_t top_k,
    const int32_t* __restrict__ params,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_conf
) {
    __shared__ float scores[64];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = (static_cast<int>(blockDim.x) + 31) >> 5;
    if (rows <= 0 || rank <= 0 || top_k <= 0 || top_k > 64 || params == nullptr) return;
    // `params[2]=anchor`는 CUDA Graph 재캡처 없이 디바이스에서 읽는다.
    const int32_t anchor = params[2];
    for (int p = 0; p < rows; ++p) {
        const int32_t prev = (p == 0) ? anchor : out_ids[p - 1];
        for (int k = warp; k < top_k; k += nwarps) {
            const int32_t cand = top_ids[static_cast<int64_t>(p) * top_k + k];
            float v = 0.0f;
            if (cand >= 0 && cand < 0x7fffffff && prev >= 0) {
                const __nv_bfloat16* pr = pred + static_cast<int64_t>(prev) * rank;
                const __nv_bfloat16* sr = succ + static_cast<int64_t>(cand) * rank;
                const float* hr = sel + static_cast<int64_t>(p) * rank;
                for (int r = lane; r < rank; r += 32) {
                    const float ph = __fmul_rn(__bfloat162float(pr[r]), hr[r]);
                    v = __fmaf_rn(ph, __bfloat162float(sr[r]), v);
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    v += __shfl_xor_sync(0xffffffffu, v, o);
                }
            }
            if (lane == 0) {
                scores[k] = (cand >= 0) ? top_lp[static_cast<int64_t>(p) * top_k + k] + v : -INFINITY;
            }
        }
        __syncthreads();
        if (tid == 0) {
            int best = -1;
            float best_s = -INFINITY;
            for (int k = 0; k < top_k; ++k) {
                const int32_t cand = top_ids[static_cast<int64_t>(p) * top_k + k];
                const float s = scores[k];
                if (cand < 0 || s != s) continue;
                if (best < 0 || s > best_s) {
                    best = k;
                    best_s = s;
                }
            }
            float z = 0.0f;
            if (best >= 0 && isfinite(best_s)) {
                for (int k = 0; k < top_k; ++k) {
                    if (scores[k] > -INFINITY) z += expf(scores[k] - best_s);
                }
            } else {
                z = 1.0f;
            }
            out_ids[p] = (best >= 0) ? top_ids[static_cast<int64_t>(p) * top_k + best] : 0;
            out_conf[p] = (z > 0.0f) ? 1.0f / z : 0.0f;
        }
        __syncthreads();
    }
}

// DDTree 수락 경로의 비연속 노드 행을 GPU D2D로 압축 Gather한다.
// 그리드: `rows`블록(수락 경로 길이), 블록: 256스레드(uint4 16B 병렬 복사).
// `indices[i]`는 원본 탭 버퍼의 노드 행 인덱스다(음수면 복사 생략).
extern "C" __global__ void dflash_tap_gather_rows_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    const int32_t* __restrict__ indices,
    int32_t rows,
    int32_t row_bytes
) {
    if (src == nullptr || dst == nullptr || indices == nullptr ||
        rows <= 0 || row_bytes <= 0 || (row_bytes & 15) != 0) {
        return;
    }
    const int32_t i = static_cast<int32_t>(blockIdx.x);
    if (i < 0 || i >= rows) {
        return;
    }
    const int32_t node = indices[i];
    if (node < 0) {
        return;
    }
    const uint4* s = reinterpret_cast<const uint4*>(
        src + static_cast<int64_t>(node) * static_cast<int64_t>(row_bytes));
    uint4* d = reinterpret_cast<uint4*>(
        dst + static_cast<int64_t>(i) * static_cast<int64_t>(row_bytes));
    const int32_t vecs = row_bytes >> 4;
    for (int32_t v = static_cast<int32_t>(threadIdx.x); v < vecs;
         v += static_cast<int32_t>(blockDim.x)) {
        d[v] = s[v];
    }
}

// ------------------------------------------------------------------ 2-Stage SVD Draft LM-Head

// Stage 0.5: FP32 [rows, K] -> INT8 [rows, K] + amax[rows] + sum_a[rows] (K<=1024, 16배수).
extern "C" __global__ void __launch_bounds__(256) dflash_f32_to_i8_row_kernel(
    const float* __restrict__ src,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ amax_out,
    int32_t* __restrict__ sum_a_out,
    int32_t rows,
    int32_t k
) {
    __shared__ float red_m[8];
    __shared__ int32_t red_s[8];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= rows || k <= 0) return;
    const float* xr = src + static_cast<int64_t>(row) * k;
    float lmax = 0.0f;
    for (int i = tid; i < k; i += 256) {
        lmax = fmaxf(lmax, fabsf(xr[i]));
    }
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    if (lane == 0) red_m[warp] = lmax;
    __syncthreads();
    float amax = (lane < 8) ? red_m[lane] : 0.0f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    amax = __shfl_sync(0xffffffffu, amax, 0);
    amax = fmaxf(amax, 1e-8f);
    if (tid == 0) amax_out[row] = amax;
    const float qscale = 127.0f / amax;
    int32_t isum = 0;
    int8_t* dr = dst_i8 + static_cast<int64_t>(row) * k;
    for (int i = tid; i < k; i += 256) {
        int q = __float2int_rn(xr[i] * qscale);
        q = max(-127, min(127, q));
        dr[i] = static_cast<int8_t>(q);
        isum += q;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) isum += __shfl_xor_sync(0xffffffffu, isum, o);
    if (lane == 0) red_s[warp] = isum;
    __syncthreads();
    if (warp == 0) {
        int32_t tot = (lane < 8) ? red_s[lane] : 0;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (lane == 0 && sum_a_out) sum_a_out[row] = tot;
    }
}

// Stage 1.5: no-expf 초경량 1패스 인터리브 스크리너 — float4 단위 청크 인터리브로
// 토큰 ID 편향(앞쪽 ASCII/숫자 밀집)을 제거하고 (row, chunk)당 Top-16 후보 ID 추출.
// 그리드: [rows, nchunk, 1], 블록: 256. 출력 cand_ids: [rows, nchunk * 16].
extern "C" __global__ void __launch_bounds__(256) dflash_shortlist_screen_kernel(
    const float* __restrict__ approx_logits,
    int32_t rows,
    int32_t ld,
    int32_t vocab,
    int32_t id_offset,
    int32_t* __restrict__ cand_ids
) {
    __shared__ float red_v[8];
    __shared__ int32_t red_i[8];
    __shared__ float bv_arr[256];
    __shared__ int32_t bi_arr[256];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t chunk = static_cast<int32_t>(blockIdx.y);
    const int32_t nchunk = static_cast<int32_t>(gridDim.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= rows || vocab <= 0) return;
    const float* src = approx_logits + static_cast<int64_t>(row) * ld;
    const float neg_inf = -INFINITY;
    // 스레드당 레지스터 Top-2 유지 + float4(4토큰) 단위 청크 인터리브로 100% 코얼레싱 및 편향 제거.
    float v0 = neg_inf, v1 = neg_inf;
    int32_t i0 = 0x7fffffff, i1 = 0x7fffffff;
    const int32_t n4 = vocab >> 2;
    const int32_t step4 = nchunk * 256;
    const int32_t warp_id = tid >> 5, lane_id = tid & 31;
    // 워프 단위(128토큰) 청크 인터리브: 100% 코얼레싱 + ID 0..8191을 64청크에 균등 분산.
    for (int32_t g4 = (warp_id * nchunk + chunk) * 32 + lane_id; g4 < n4; g4 += step4) {
        const int32_t base = g4 << 2;
        const float4 f = *reinterpret_cast<const float4*>(src + base);
        const float vals[4] = {f.x, f.y, f.z, f.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float vv = (vals[q] != vals[q]) ? neg_inf : vals[q];
            const int32_t ii = base + q;
            if (dflash_better(vv, ii, v0, i0)) {
                v1 = v0; i1 = i0; v0 = vv; i0 = ii;
            } else if (dflash_better(vv, ii, v1, i1)) {
                v1 = vv; i1 = ii;
            }
        }
    }
    if (chunk == 0) {
        for (int32_t i = (n4 << 2) + tid; i < vocab; i += 256) {
            const float vv = (src[i] != src[i]) ? neg_inf : src[i];
            if (dflash_better(vv, i, v0, i0)) {
                v1 = v0; i1 = i0; v0 = vv; i0 = i;
            } else if (dflash_better(vv, i, v1, i1)) {
                v1 = vv; i1 = i;
            }
        }
    }
    bv_arr[tid] = v0;
    bi_arr[tid] = i0;
    __syncthreads();
    int32_t* out = cand_ids + (static_cast<int64_t>(row) * nchunk + chunk) * 16;
    const int lane = tid & 31, warp = tid >> 5;
    for (int j = 0; j < 16; ++j) {
        float bv = bv_arr[tid];
        int32_t bi = bi_arr[tid];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (dflash_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { red_v[warp] = bv; red_i[warp] = bi; }
        __syncthreads();
        float wbv = (lane < 8) ? red_v[lane] : neg_inf;
        int32_t wbi = (lane < 8) ? red_i[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wbv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, wbi, o);
            if (dflash_better(ov, oi, wbv, wbi)) { wbv = ov; wbi = oi; }
        }
        wbi = __shfl_sync(0xffffffffu, wbi, 0);
        if (tid == 0) out[j] = (wbi < vocab) ? (wbi + id_offset) : -1;
        if (bi_arr[tid] == wbi && wbi != 0x7fffffff) {
            // 뽑힌 스레드는 자신의 2위 후보를 승격한다.
            if (i1 != 0x7fffffff) {
                bv_arr[tid] = v1; bi_arr[tid] = i1;
                v1 = neg_inf; i1 = 0x7fffffff;
            } else {
                bv_arr[tid] = neg_inf; bi_arr[tid] = 0x7fffffff;
            }
        }
        __syncthreads();
    }
}

// Stage 2A: 후보 토큰만 원본 plain8 lm_head와 __dp4a 정확 내적.
// 그리드: [rows, n_cand / 8, 1], 블록: 256 (8워프, 워프당 후보 1개).
// s_a(6656B)를 블록 공유메모리에 1회 코얼레싱 로드 후 8워프가 재사용한다.
extern "C" __global__ void __launch_bounds__(256) dflash_shortlist_lmhead_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ amax,
    const uint8_t* __restrict__ lm_u8,
    const uint16_t* __restrict__ lm_srow,
    const int32_t* __restrict__ cand_ids,
    float* __restrict__ cand_logits,
    int32_t rows,
    int32_t k,
    int32_t vocab,
    int32_t n_cand
) {
    __shared__ uint4 s_a[416];  // 416 * 16 = 6656 B
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int32_t cidx = static_cast<int32_t>(blockIdx.y) * 8 + warp;
    if (row >= rows || k != 6656) return;
    const uint4* a4 = reinterpret_cast<const uint4*>(a_i8 + static_cast<int64_t>(row) * 6656);
    for (int i = tid; i < 416; i += 256) s_a[i] = a4[i];
    __syncthreads();
    if (cidx >= n_cand) return;
    const int32_t tok = cand_ids[static_cast<int64_t>(row) * n_cand + cidx];
    if (tok < 0 || tok >= vocab) {
        if (lane == 0) cand_logits[static_cast<int64_t>(row) * n_cand + cidx] = -INFINITY;
        return;
    }
    const uint4* w4 = reinterpret_cast<const uint4*>(lm_u8 + static_cast<int64_t>(tok) * 6656);
    int32_t acc = 0;
#pragma unroll
    for (int i = lane; i < 416; i += 32) {
        const uint4 av = s_a[i];
        const uint4 wv = __ldg(w4 + i);
        acc = __dp4a(static_cast<int>(av.x), static_cast<int>(wv.x ^ 0x80808080u), acc);
        acc = __dp4a(static_cast<int>(av.y), static_cast<int>(wv.y ^ 0x80808080u), acc);
        acc = __dp4a(static_cast<int>(av.z), static_cast<int>(wv.z ^ 0x80808080u), acc);
        acc = __dp4a(static_cast<int>(av.w), static_cast<int>(wv.w ^ 0x80808080u), acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) {
        const float sr = __half2float(__ushort_as_half(lm_srow[tok]));
        const float logit = (amax[row] / 127.0f) * sr * static_cast<float>(acc);
        cand_logits[static_cast<int64_t>(row) * n_cand + cidx] = logit;
    }
}

// Stage 2A-T4: 후보 토큰만 원본 t4 lm_head([N/16, K/16, 32 u32] 타일)와 __dp4a 정확 내적.
// 그리드: [rows, n_cand / 8, 1], 블록: 256 (8워프, 워프당 후보 1개).
// t4 에필로그와 동일하게 (256*acc - 7296*sum_a)*scale*s_row를 적용한다.
extern "C" __global__ void __launch_bounds__(256) dflash_shortlist_lmhead_t4_kernel(
    const int8_t* __restrict__ a_i8,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row,
    const int32_t* __restrict__ cand_ids,
    float* __restrict__ cand_logits,
    int32_t rows,
    int32_t k,
    int32_t vocab,
    int32_t n_cand,
    float unit
) {
    __shared__ uint4 s_a[416];  // 416 * 16 = 6656 B
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int32_t cidx = static_cast<int32_t>(blockIdx.y) * 8 + warp;
    if (row >= rows || k != 6656) return;
    const uint4* a4 = reinterpret_cast<const uint4*>(a_i8 + static_cast<int64_t>(row) * 6656);
    for (int i = tid; i < 416; i += 256) s_a[i] = a4[i];
    __syncthreads();
    if (cidx >= n_cand) return;
    const int32_t tok = cand_ids[static_cast<int64_t>(row) * n_cand + cidx];
    if (tok < 0 || tok >= vocab) {
        if (lane == 0) cand_logits[static_cast<int64_t>(row) * n_cand + cidx] = -INFINITY;
        return;
    }
    const int nb = tok >> 4;
    const int r = tok & 15;
    const int r_prev = (r + 15) & 15;
    const int Ktiles = k >> 4;
    const uint32_t* base = streams + static_cast<size_t>(nb) * Ktiles * 32;
    int32_t acc = 0;
    for (int kb = lane; kb < Ktiles; kb += 32) {
        const uint32_t* tile = base + static_cast<size_t>(kb) * 32;
        const uint32_t wcur = __ldg(tile + r);
        const uint32_t wprev = __ldg(tile + r_prev);
        const uint32_t wf = __ldg(tile + 16 + r);
        const uint32_t x0 = (wprev << 8) | (wcur >> 24);
        const uint32_t x1 = (wprev << 16) | (wcur >> 16);
        const uint32_t x2 = (wprev << 24) | (wcur >> 8);
        uint4 wv;
        wv.x = fitq_dec_t4_chunk(x0, wf, 0);
        wv.y = fitq_dec_t4_chunk(x1, wf, 1);
        wv.z = fitq_dec_t4_chunk(x2, wf, 2);
        wv.w = fitq_dec_t4_chunk(wcur, wf, 3);
        const uint4 av = s_a[kb];
        acc = __dp4a(static_cast<int>(av.x), static_cast<int>(wv.x), acc);
        acc = __dp4a(static_cast<int>(av.y), static_cast<int>(wv.y), acc);
        acc = __dp4a(static_cast<int>(av.z), static_cast<int>(wv.z), acc);
        acc = __dp4a(static_cast<int>(av.w), static_cast<int>(wv.w), acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) {
        const float sr = __half2float(__ushort_as_half(s_row[tok]));
        // fitq_packed_t4_mma_lmhead_kernel 에필로그와 동일한 연산 순서·상수.
        const float sc = (amax[row] / 127.0f) * unit / 256.0f;
        const float logit =
            (256.0f * static_cast<float>(acc) - 7296.0f * static_cast<float>(sum_a[row])) *
            sc * sr;
        cand_logits[static_cast<int64_t>(row) * n_cand + cidx] = logit;
    }
}

// Stage 2A-Spec: 특수 제어 토큰 구간(id_offset..id_offset+spec_len) 정확 로짓에서
// 행당 1청크 Top-16 + (cmax, csum)을 추출한다. partial 레이아웃: [row][34].
// 그리드: [rows, 1, 1], 블록: 256.
extern "C" __global__ void __launch_bounds__(256) dflash_spec_topk_partial_kernel(
    const float* __restrict__ logits,
    int32_t rows,
    int32_t ld,
    int32_t spec_len,
    int32_t id_offset,
    float* __restrict__ out_partial
) {
    __shared__ float red_v[32];
    __shared__ int32_t red_i[32];
    __shared__ float cand_v[16 * 256];
    __shared__ int32_t cand_i[16 * 256];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int ts = 256;
    if (row >= rows || spec_len <= 0) return;
    const float neg_inf = -INFINITY;
    const float* src = logits + static_cast<int64_t>(row) * ld;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        cand_v[k * ts + tid] = neg_inf;
        cand_i[k * ts + tid] = 0x7fffffff;
    }
    float lmax = neg_inf;
    for (int32_t i = tid; i < spec_len; i += ts) {
        const float vv = (src[i] != src[i]) ? neg_inf : src[i];
        const int32_t ii = i + id_offset;
        lmax = fmaxf(lmax, vv);
        if (dflash_better(vv, ii, cand_v[15 * ts + tid], cand_i[15 * ts + tid])) {
            int p_ = 15;
            while (p_ > 0 && dflash_better(vv, ii, cand_v[(p_ - 1) * ts + tid], cand_i[(p_ - 1) * ts + tid])) {
                cand_v[p_ * ts + tid] = cand_v[(p_ - 1) * ts + tid];
                cand_i[p_ * ts + tid] = cand_i[(p_ - 1) * ts + tid];
                --p_;
            }
            cand_v[p_ * ts + tid] = vv;
            cand_i[p_ * ts + tid] = ii;
        }
    }
    float bv = lmax;
    int32_t bi = 0;
    dflash_block_best(bv, bi, red_v, red_i, tid);
    const float cmax = bv;
    float sum = 0.0f;
    if (isfinite(cmax)) {
        for (int32_t i = tid; i < spec_len; i += ts) {
            const float v = src[i];
            if (isfinite(v)) sum += expf(v - cmax);
        }
    } else if (cmax > 0.0f) {
        for (int32_t i = tid; i < spec_len; i += ts) {
            if (src[i] == cmax) sum += 1.0f;
        }
    }
    sum = dflash_block_sum(sum, red_v, tid);
    float* out = out_partial + static_cast<int64_t>(row) * DF_TOPK_PART_STRIDE;
    int32_t* out_i = reinterpret_cast<int32_t*>(out);
    int h = 0;
    for (int j = 0; j < 16; ++j) {
        float hv = neg_inf;
        int32_t hi = 0x7fffffff;
        if (h < 16) {
            hv = cand_v[h * ts + tid];
            hi = cand_i[h * ts + tid];
            if (hi == 0x7fffffff || !(hv > neg_inf)) { hv = neg_inf; hi = 0x7fffffff; }
        }
        float wv = hv;
        int32_t wi = hi;
        dflash_block_best(wv, wi, red_v, red_i, tid);
        if (wi != 0x7fffffff && hi == wi) ++h;
        if (tid == 0) {
            out[j] = wv;
            out_i[16 + j] = wi;
        }
    }
    if (tid == 0) {
        out[32] = cmax;
        out[33] = sum;
    }
}

// Stage 2B: Core(정확 partial, core_chunks×16) + Special(정확 partial, 16) + Tail 후보(n_cand)에서
// 최종 Top-K(≤16) 및 정확한 log_softmax 추출. (core_chunks*16 + spec_cand + n_cand ≤ 1024).
// 그리드: [rows, 1, 1], 블록: 256.
extern "C" __global__ void __launch_bounds__(256) dflash_shortlist_topk_kernel(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_logits,
    const float* __restrict__ core_partial,
    int32_t core_chunks,
    const float* __restrict__ spec_partial,
    int32_t rows,
    int32_t n_cand,
    int32_t vocab,
    int32_t top_k,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_lp
) {
    __shared__ float sv[1024];
    __shared__ int32_t si[1024];
    __shared__ float red_v[8];
    __shared__ int32_t red_i[8];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;
    const int32_t n_core_cand = (core_partial != nullptr && core_chunks > 0) ? (core_chunks * 16) : 0;
    const int32_t n_spec_cand = (spec_partial != nullptr) ? 16 : 0;
    const int32_t n_exact_cand = n_core_cand + n_spec_cand;
    const int32_t total = n_exact_cand + n_cand;
    if (row >= rows || n_cand <= 0 || total > 1024 || top_k <= 0) return;
    if (top_k > 16) top_k = 16;
    const float neg_inf = -INFINITY;
    const int32_t* rids = cand_ids + static_cast<int64_t>(row) * n_cand;
    const float* rlog = cand_logits + static_cast<int64_t>(row) * n_cand;
    const float* cp_base = (n_core_cand > 0)
        ? (core_partial + static_cast<int64_t>(row) * core_chunks * DF_TOPK_PART_STRIDE)
        : nullptr;
    const float* sp_base = (n_spec_cand > 0)
        ? (spec_partial + static_cast<int64_t>(row) * DF_TOPK_PART_STRIDE)
        : nullptr;
    float lmax = neg_inf;
    if (cp_base != nullptr && tid < core_chunks) {
        const float cm = cp_base[tid * DF_TOPK_PART_STRIDE + 32];
        if (cm == cm) lmax = fmaxf(lmax, cm);
    }
    if (sp_base != nullptr && tid == 0) {
        const float sm = sp_base[32];
        if (sm == sm) lmax = fmaxf(lmax, sm);
    }
    for (int i = tid; i < 1024; i += 256) {
        if (i < n_core_cand) {
            const int c = i >> 4;
            const int j = i & 15;
            const float* mp = cp_base + c * DF_TOPK_PART_STRIDE;
            const int32_t* mi = reinterpret_cast<const int32_t*>(mp);
            const int32_t id = mi[16 + j];
            const float lg = (id >= 0 && id < vocab && mp[j] == mp[j]) ? mp[j] : neg_inf;
            sv[i] = lg;
            si[i] = (lg > neg_inf) ? id : 0x7fffffff;
            lmax = fmaxf(lmax, lg);
        } else if (i < n_exact_cand) {
            const int j = i - n_core_cand;
            const int32_t* mi = reinterpret_cast<const int32_t*>(sp_base);
            const int32_t id = mi[16 + j];
            const float lg = (id >= 0 && id < vocab && sp_base[j] == sp_base[j]) ? sp_base[j] : neg_inf;
            sv[i] = lg;
            si[i] = (lg > neg_inf) ? id : 0x7fffffff;
            lmax = fmaxf(lmax, lg);
        } else if (i < total) {
            const int t_idx = i - n_exact_cand;
            const int32_t id = rids[t_idx];
            const float lg = (id >= 0 && id < vocab && rlog[t_idx] == rlog[t_idx]) ? rlog[t_idx] : neg_inf;
            sv[i] = lg;
            si[i] = (lg > neg_inf) ? id : 0x7fffffff;
            lmax = fmaxf(lmax, lg);
        } else {
            sv[i] = neg_inf;
            si[i] = 0x7fffffff;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    if (lane == 0) red_v[warp] = lmax;
    __syncthreads();
    float mx = (lane < 8) ? red_v[lane] : neg_inf;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    mx = __shfl_sync(0xffffffffu, mx, 0);
    __syncthreads();
    float lsum = 0.0f;
    if (isfinite(mx)) {
        // Core + Special 전체 정확 sum_exp + Tail 후보 sum_exp (Core ∩ Spec ∩ Tail = ∅).
        if (cp_base != nullptr && tid < core_chunks) {
            const float cm = cp_base[tid * DF_TOPK_PART_STRIDE + 32];
            const float cs = cp_base[tid * DF_TOPK_PART_STRIDE + 33];
            if (isfinite(cm) && isfinite(cs)) lsum += cs * expf(cm - mx);
        }
        if (sp_base != nullptr && tid == 0) {
            const float sm = sp_base[32];
            const float ss = sp_base[33];
            if (isfinite(sm) && isfinite(ss)) lsum += ss * expf(sm - mx);
        }
        for (int i = tid; i < n_cand; i += 256) {
            const float v = sv[n_exact_cand + i];
            if (isfinite(v)) lsum += expf(v - mx);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
    if (lane == 0) red_v[warp] = lsum;
    __syncthreads();
    float sum = (lane < 8) ? red_v[lane] : 0.0f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    sum = __shfl_sync(0xffffffffu, sum, 0);
    __syncthreads();
    const float lse = isfinite(mx) && sum > 0.0f ? (mx + logf(sum)) : mx;
    for (int j = 0; j < top_k; ++j) {
        float bv = neg_inf;
        int32_t bi = 0x7fffffff;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = tid + k * 256;
            if (dflash_better(sv[idx], si[idx], bv, bi)) { bv = sv[idx]; bi = si[idx]; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (dflash_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { red_v[warp] = bv; red_i[warp] = bi; }
        __syncthreads();
        float wbv = (lane < 8) ? red_v[lane] : neg_inf;
        int32_t wbi = (lane < 8) ? red_i[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wbv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, wbi, o);
            if (dflash_better(ov, oi, wbv, wbi)) { wbv = ov; wbi = oi; }
        }
        wbv = __shfl_sync(0xffffffffu, wbv, 0);
        wbi = __shfl_sync(0xffffffffu, wbi, 0);
        if (tid == 0) {
            const bool real = wbi >= 0 && wbi < vocab && wbi != 0x7fffffff && isfinite(wbv);
            out_ids[static_cast<int64_t>(row) * top_k + j] = real ? wbi : -1;
            out_lp[static_cast<int64_t>(row) * top_k + j] = real ? (wbv - lse) : neg_inf;
        }
        // 같은 토큰 ID 중복 후보가 있어도 전부 마스킹해 중복 선택 방지.
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = tid + k * 256;
            if (si[idx] == wbi && wbi != 0x7fffffff) { sv[idx] = neg_inf; si[idx] = 0x7fffffff; }
        }
        __syncthreads();
    }
}
