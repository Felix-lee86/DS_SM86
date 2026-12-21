//! sm_86 Phase 3: Muse 30B 실추론 입구/출구 단계 커널.
//!
//! - `token_embd_lookup_bf16_kernel`: `token_ids[rows]` → BF16 임베딩 테이블
//!   `[vocab, hidden]`에서 해당 행을 복사해 `hidden_out[rows, hidden]`(BF16)을
//!   만든다. 행당 1블록이며, 범위를 벗어난 토큰 ID는 0으로 채운다.
//! - `lm_head_gemv_bf16_kernel`: `hidden[K]`(BF16) ×
//!   `output_weight[N, K]`(BF16) → `logits[N]`(FP32). 출력 채널당 1블록,
//!   256스레드가 128-bit 벡터(8 BF16)로 가중치/활성을 읽고 워프 합산한다.
//! - `argmax_f32_kernel`: `logits[rows, vocab]`(FP32) → 행별 최대 토큰 ID.
//!   그리드 `blockIdx.x = row`, 블록당 256스레드가 행을 스트라이드 스캔 후
//!   워프/블록 축소하며, NaN은 -inf로 취급하고 동점은 CPU greedy 계약과 동일하게
//!   낮은 토큰 ID를 우선한다. `rows == 1`이면 기존 단일 행 argmax와 동일하다.
//!
//! 계약:
//! - `hidden_dim`(K)은 8의 배수여야 한다(uint4 16B 정렬).
//! - `embed_table`/`output_weight`는 행 우선(row-major) BF16.
//!
//! 컴파일: nvcc -O3 -arch=sm_86 -cubin embed_lmhead.cu -o embed_lmhead.cubin

#include <cuda_bf16.h>
#include <stdint.h>

#define EMBED_LMHEAD_BLOCK_THREADS 256
#define EMBED_LMHEAD_WARPS (EMBED_LMHEAD_BLOCK_THREADS / 32)
#include "nvfp4_dot.cuh"

// 토큰 임베딩 행 복사: 그리드 `blockIdx.x = row`, 블록당 hidden 열을 순회한다.
extern "C" __global__ void token_embd_lookup_bf16_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed_table,
    __nv_bfloat16* __restrict__ hidden_out,
    int32_t rows,
    int32_t vocab,
    int32_t hidden
) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows || hidden <= 0) {
        return;
    }

    __nv_bfloat16* dst = hidden_out + static_cast<int64_t>(row) * hidden;
    const int32_t token = token_ids[row];
    if (token < 0 || token >= vocab) {
        const __nv_bfloat16 zero = __float2bfloat16_rn(0.0f);
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < hidden;
             i += static_cast<int32_t>(blockDim.x)) {
            dst[i] = zero;
        }
        return;
    }

    const __nv_bfloat16* src = embed_table + static_cast<int64_t>(token) * hidden;
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < hidden;
         i += static_cast<int32_t>(blockDim.x)) {
        dst[i] = src[i];
    }
}

__device__ __forceinline__ float bf16_word_lo(uint32_t word) {
    return __bfloat162float(
        __ushort_as_bfloat16(static_cast<unsigned short>(word & 0xFFFFu)));
}

__device__ __forceinline__ float bf16_word_hi(uint32_t word) {
    return __bfloat162float(
        __ushort_as_bfloat16(static_cast<unsigned short>(word >> 16)));
}

// 128-bit 벡터(8 BF16) 한 쌍의 점곱(FP32 누산).
__device__ __forceinline__ float dot8_bf16(uint4 w, uint4 h) {
    float sum = 0.0f;
    sum = fmaf(bf16_word_lo(w.x), bf16_word_lo(h.x), sum);
    sum = fmaf(bf16_word_hi(w.x), bf16_word_hi(h.x), sum);
    sum = fmaf(bf16_word_lo(w.y), bf16_word_lo(h.y), sum);
    sum = fmaf(bf16_word_hi(w.y), bf16_word_hi(h.y), sum);
    sum = fmaf(bf16_word_lo(w.z), bf16_word_lo(h.z), sum);
    sum = fmaf(bf16_word_hi(w.z), bf16_word_hi(h.z), sum);
    sum = fmaf(bf16_word_lo(w.w), bf16_word_lo(h.w), sum);
    sum = fmaf(bf16_word_hi(w.w), bf16_word_hi(h.w), sum);
    return sum;
}

// LM-Head GEMV: 그리드 `blockIdx.x = n`, 워프 합산 후 FP32 logits[n] 기록.
extern "C" __global__ void lm_head_gemv_bf16_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ output_weight,
    float* __restrict__ logits,
    int32_t vocab,
    int32_t hidden_dim
) {
    __shared__ float warp_sums[EMBED_LMHEAD_WARPS];

    const int32_t n = static_cast<int32_t>(blockIdx.x);
    if (n >= vocab || hidden_dim <= 0) {
        return;
    }

    const __nv_bfloat16* wrow =
        output_weight + static_cast<int64_t>(n) * static_cast<int64_t>(hidden_dim);
    const uint32_t k = static_cast<uint32_t>(hidden_dim);
    const uint32_t stride = static_cast<uint32_t>(blockDim.x) * 8u;

    float acc = 0.0f;
    for (uint32_t k_off = static_cast<uint32_t>(threadIdx.x) * 8u; k_off < k;
         k_off += stride) {
        // 128-bit 로드: BF16 8원소 = 16B.
        const uint4 w = *reinterpret_cast<const uint4*>(wrow + k_off);
        const uint4 h = *reinterpret_cast<const uint4*>(hidden + k_off);
        acc += dot8_bf16(w, h);
    }

    float sum = acc;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
    }

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) {
        warp_sums[warp] = sum;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float total = 0.0f;
#pragma unroll
        for (int i = 0; i < EMBED_LMHEAD_WARPS; ++i) {
            total += warp_sums[i];
        }
        logits[n] = total;
    }
}

__device__ __forceinline__ void embed_store_word8_nvfp4(
    uint32_t word,
    float scale,
    float* __restrict__ dst
) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t code = (word >> static_cast<uint32_t>(i * 4)) & 0x0Fu;
        dst[i] = e2m1_decode_f32_branchless(code) * scale;
    }
}

// NVFP4 임베딩 룩업: `token_ids[rows]` → `hidden_out[rows, hidden]`(FP32).
// 테이블은 `[vocab, hidden/2]` packed + `[vocab, hidden/16]` UE4M3 scales이고
// 실제 가중치는 `E2M1 * block_scale * tensor_scale`로 복원한다.
// `.basalt` v2의 128행×4그룹 scale 타일은 VRAM 적재 시 1회 row-major로
// 선형화되므로(`muse_weights.rs`) 커널은 선형 `[vocab, hidden/16]`을 읽는다.
// 그리드: `blockIdx.x = row`, 블록 256스레드(16원소 그룹당 1스레드).
extern "C" __global__ void token_embd_lookup_nvfp4_kernel(
    const int32_t* __restrict__ token_ids,
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    float* __restrict__ hidden_out,
    int32_t rows,
    int32_t vocab,
    int32_t hidden,
    float tensor_scale
) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows || hidden <= 0 || (hidden & 15) != 0) {
        return;
    }
    float* dst = hidden_out + static_cast<int64_t>(row) * hidden;
    const int32_t token = token_ids[row];
    if (token < 0 || token >= vocab) {
        const float zero = 0.0f;
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < hidden;
             i += static_cast<int32_t>(blockDim.x)) {
            dst[i] = zero;
        }
        return;
    }

    const int32_t groups = hidden >> 4;
    const int64_t packed_row = static_cast<int64_t>(hidden) >> 1;
    const uint8_t* wrow = packed + static_cast<int64_t>(token) * packed_row;
    const uint8_t* srow = scales + static_cast<int64_t>(token) * groups;
    for (int32_t g = static_cast<int32_t>(threadIdx.x); g < groups;
         g += static_cast<int32_t>(blockDim.x)) {
        const float scale =
            e4m3_decode_f32_branchless(static_cast<uint32_t>(srow[g]) & 0x7Fu) * tensor_scale;
        const uint2 v = *reinterpret_cast<const uint2*>(wrow + (static_cast<int64_t>(g) << 3));
        float* base = dst + (static_cast<int64_t>(g) << 4);
        embed_store_word8_nvfp4(v.x, scale, base);
        embed_store_word8_nvfp4(v.y, scale, base + 8);
    }
    // 임베딩은 스칼라 배율 대신 가중치 없는 RMSNorm을 거친다.
    __syncthreads();
    __shared__ float sums[EMBED_LMHEAD_WARPS];
    float ss = 0.f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        ss = fmaf(dst[i], dst[i], ss);
    for (int d = 16; d; d >>= 1)
        ss += __shfl_xor_sync(0xffffffffu, ss, d);
    if (!(threadIdx.x & 31)) sums[threadIdx.x >> 5] = ss;
    __syncthreads();
    float total = 0.f;
    for (int w = 0; w < blockDim.x / 32; ++w) total += sums[w];
    const float inv = 1.f / sqrtf(total / hidden + 1.e-5f);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) dst[i] *= inv;
}

extern "C" __global__ void lm_head_gemv_nvfp4_f32_kernel(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ hidden,
    float* __restrict__ logits,
    int32_t vocab,
    int32_t hidden_dim,
    float tensor_scale
) {
    nvfp4_dot<true>(packed, scales, hidden, logits, vocab, hidden_dim, tensor_scale);
}

// FP32 로짓 행렬 `logits[rows, vocab]`의 행별 argmax 토큰 ID를 `out_ids[row]`에
// 기록한다. 그리드 `blockIdx.x = row`, 1블록 256스레드가 행을 스트라이드 스캔한
// 뒤 워프/블록 축소로 정확히 1개 ID를 선택한다. CPU greedy와 동일하게 NaN은
// -inf로 취급하고, 동점은 더 작은 토큰 ID를 유지한다. 로짓이 모두 -inf/NaN이거나
// vocab==0이면 해당 행에 0을 기록한다.
extern "C" __global__ void argmax_f32_kernel(
    const float* __restrict__ logits,
    uint32_t vocab,
    uint32_t* __restrict__ out_ids,
    int32_t rows
) {
    __shared__ float warp_vals[EMBED_LMHEAD_WARPS];
    __shared__ uint32_t warp_idxs[EMBED_LMHEAD_WARPS];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row < 0 || row >= rows) {
        return;
    }
    const uint32_t tid = threadIdx.x;
    if (vocab == 0u) {
        if (tid == 0u) {
            out_ids[row] = 0u;
        }
        return;
    }

    const float* row_logits = logits + static_cast<int64_t>(row) * static_cast<int64_t>(vocab);
    const float neg_inf = __int_as_float(0xff800000);
    float best_val = neg_inf;
    uint32_t best_idx = 0xFFFFFFFFu;
    const uint32_t stride = blockDim.x;
    for (uint64_t i = tid; i < static_cast<uint64_t>(vocab); i += stride) {
        const float raw = row_logits[i];
        const float val = (raw != raw) ? neg_inf : raw;
        if (val > best_val) {
            best_val = val;
            best_idx = static_cast<uint32_t>(i);
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_val = __shfl_down_sync(0xffffffffu, best_val, offset);
        const uint32_t other_idx = __shfl_down_sync(0xffffffffu, best_idx, offset);
        if (other_val > best_val || (other_val == best_val && other_idx < best_idx)) {
            best_val = other_val;
            best_idx = other_idx;
        }
    }

    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    if (lane == 0u) {
        warp_vals[warp] = best_val;
        warp_idxs[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0u) {
        const uint32_t warps = (blockDim.x + 31u) >> 5;
        float block_val = (lane < warps) ? warp_vals[lane] : neg_inf;
        uint32_t block_idx = (lane < warps) ? warp_idxs[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_val = __shfl_down_sync(0xffffffffu, block_val, offset);
            const uint32_t other_idx = __shfl_down_sync(0xffffffffu, block_idx, offset);
            if (other_val > block_val
                || (other_val == block_val && other_idx < block_idx)) {
                block_val = other_val;
                block_idx = other_idx;
            }
        }
        if (lane == 0u) {
            out_ids[row] = (block_idx == 0xFFFFFFFFu) ? 0u : block_idx;
        }
    }
}
