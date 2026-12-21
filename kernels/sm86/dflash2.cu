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
//! - `dflash_bf16_gemm_rows_kernel`: selector.hidden·conv 투영 BF16 MMA
//!
//! 컴파일: nvcc -O3 -arch=sm_86 -cubin dflash2.cu -o dflash2.cubin

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#include "nvfp4_dot.cuh"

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

// ------------------------------------------------------------------ 임베딩(무정규화)

extern "C" __global__ void dflash_embed_rows_kernel(
    const int32_t* __restrict__ token_ids,
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    float* __restrict__ out,
    int32_t rows,
    int32_t vocab,
    int32_t hidden,
    float tensor_scale
) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows || hidden <= 0 || (hidden & 15) != 0) return;
    float* dst = out + static_cast<int64_t>(row) * hidden;
    const int32_t token = token_ids[row];
    if (token < 0 || token >= vocab) {
        for (int i = static_cast<int>(threadIdx.x); i < hidden; i += static_cast<int>(blockDim.x)) {
            dst[i] = 0.0f;
        }
        return;
    }
    const int32_t groups = hidden >> 4;
    const uint8_t* wrow = packed + static_cast<int64_t>(token) * (hidden >> 1);
    const uint8_t* srow = scales + static_cast<int64_t>(token) * groups;
    for (int32_t g = static_cast<int32_t>(threadIdx.x); g < groups;
         g += static_cast<int32_t>(blockDim.x)) {
        const float scale = e4m3_decode_f32_branchless(static_cast<uint32_t>(srow[g]) & 0x7Fu) * tensor_scale;
        const uint2 v = *reinterpret_cast<const uint2*>(wrow + (static_cast<int64_t>(g) << 3));
        float* base = dst + (static_cast<int64_t>(g) << 4);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t code = (v.x >> static_cast<uint32_t>(i * 4)) & 0x0Fu;
            base[i] = e2m1_decode_f32_branchless(code) * scale;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t code = (v.y >> static_cast<uint32_t>(i * 4)) & 0x0Fu;
            base[8 + i] = e2m1_decode_f32_branchless(code) * scale;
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
    int32_t mode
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
    if (mode == 0) {
        out[idx] = acc;
    } else {
        out[idx] += acc;
    }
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
    // 워프 1개가 (행, 쿼리헤드)의 128차원 전체를 담당한다(레인당 4차원).
    // 위치별 블록 배리어 없이 warp shuffle만으로 dot/softmax를 계산한다.
    // `params[0]=block_pos0`, `params[1]=min_pos`는 CUDA Graph 재캡처 없이
    // 매 창 갱신되는 선할당 디바이스 버퍼에서 읽는다.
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
    // 링 경계에서만 구간을 나누고 연속 구간의 독립적인 KV 로드를 겹친다.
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

// 16개 출력 채널 × 최대 16개 토큰. 8개 워프가 K축을 나눠
// 투영 가중치와 입력을 16바이트씩 읽고 마지막에 부분합만 병합한다.
extern "C" __global__ void dflash_bf16_gemm_rows_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out,
    int32_t m_rows,
    int32_t n_rows,
    int32_t k
) {
    const int first = blockIdx.x * 16;
    if (m_rows < 1 || m_rows > 16 || first >= n_rows || k <= 0 || (k & 31)) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r = lane >> 2, c = lane & 3;
    const int stride = k / 8;
    const uint4* weights = reinterpret_cast<const uint4*>(w);
    const uint4* input = reinterpret_cast<const uint4*>(x);
    float acc[2][4] = {};
#pragma unroll 2
    for (int j = warp * 4 + c; j < stride; j += 32) {
        const uint4 a = first + r < n_rows ? weights[(first + r) * stride + j] : make_uint4(0, 0, 0, 0);
        const uint4 b = first + r + 8 < n_rows ? weights[(first + r + 8) * stride + j] : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int row = r + t * 8;
            const uint4 u = row < m_rows ? input[row * stride + j] : make_uint4(0, 0, 0, 0);
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[t][0]), "+f"(acc[t][1]), "+f"(acc[t][2]), "+f"(acc[t][3])
                : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(u.x), "r"(u.y));
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[t][0]), "+f"(acc[t][1]), "+f"(acc[t][2]), "+f"(acc[t][3])
                : "r"(a.z), "r"(b.z), "r"(a.w), "r"(b.w), "r"(u.z), "r"(u.w));
        }
    }
    __shared__ float partial[8][8][32];
#pragma unroll
    for (int i = 0; i < 8; ++i) partial[warp][i][lane] = acc[i / 4][i % 4];
    __syncthreads();
    const int row = (warp / 4) * 8 + 2 * c + (warp & 1);
    const int col = first + r + (warp & 2) * 4;
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += partial[i][warp][lane];
    if (row < m_rows && col < n_rows) out[row * n_rows + col] = sum;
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
