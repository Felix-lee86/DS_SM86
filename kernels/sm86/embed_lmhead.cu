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

// ============================================================================
// GPU Top-K/Top-P 샘플링 + 거절 샘플링(DFlash2 투기적 검증창용)
// ============================================================================
//
// `lm_head_sample_topkp_f32_kernel`:
//   - 입력: `logits[rows, vocab]`(FP32), `draft_ids[rows-1]`(제안 토큰 ID),
//     RNG 파라미터(16B: seed u64 + step u32 + reserve u32),
//     샘플링 설정(16B: top_k u32 + temperature f32 비트 + top_p f32 비트 + reserve).
//   - 각 블록(grid.x = row, block = 256)은 그리드 행을 독립적으로 처리한다.
//     1) temperature 스케일 → NaN은 -inf.
//     2) 스레드별 후보 캐시 + 선택 비트셋으로 정확한 Top-K(1..=64)를 고른다.
//     3) Top-K 후보에 Softmax → Top-P(nucleus) 절단/정규화.
//     4) SplitMix64(seed ^ step ^ row) RNG로 결정론적 균등 난수를 만든다.
//     5) 드래프터 초안은 점질량(point-mass) 제안이므로 p(draft_id) 확률로
//        수락하고, 거절 시 `norm(max(0, p-q)) = p \ {draft}`에서 재샘플링한다.
//        마지막 행(보너스 행)은 항상 타깃 분포에서 샘플링한다.
//   - 출력: `out_tokens[row]`에 토큰 ID(+수락 비트 31)를 쓰고, 마지막 슬롯
//     `out_tokens[count_slot]`에는 `lm_head_topkp_finalize_kernel`이 접두 수락
//     개수를 기록한다(총 17 u32 = 68B Pinned D2H).
//   - 동적 공유 메모리: 선택 비트셋 `ceil(vocab/32) * 4` 바이트.
//     (Muse vocab 202,112 기준 25,264 B로 sm_86 48KB 한도 내.)
//   - 호스트는 매 스텝 seed/step과 top_k/temperature/top_p 버퍼만 H2D로
//     갱신하므로 `verify_graph` 재캡처 없이 재생할 수 있다.

#define SAMPLE_TOPK_MAX_K 64u
#define SAMPLE_TOPK_MAX_ROWS 32u
#define SAMPLE_ACCEPTED_COUNT_SLOT 32u

__device__ __forceinline__ uint64_t sample_splitmix64_next(uint64_t* state) {
    *state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = *state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ uint64_t sample_row_rng_init(
    uint64_t seed,
    uint32_t step,
    uint32_t row
) {
    uint64_t state = seed;
    state ^= static_cast<uint64_t>(step) * 0x9E3779B97F4A7C15ULL;
    state ^= static_cast<uint64_t>(row) * 0xD1B54A32D192ED03ULL;
    if (state == 0ULL) {
        state = 0x9E3779B97F4A7C15ULL;
    }
    return state;
}

__device__ __forceinline__ float sample_next_f32(uint64_t* state) {
    const uint64_t r = sample_splitmix64_next(state);
    return static_cast<float>(static_cast<uint32_t>(r >> 40)) *
        (1.0f / 16777216.0f);
}

__device__ __forceinline__ uint64_t sample_draft_row_rng_init(
    uint64_t seed,
    uint32_t step,
    uint32_t row
) {
    return sample_row_rng_init(seed, step, row + 0x10000u);
}

__device__ __forceinline__ bool sample_is_finite(float v) {
    const float pos_inf = __int_as_float(0x7f800000);
    const float neg_inf = __int_as_float(0xff800000);
    return (v == v) && v != pos_inf && v != neg_inf;
}

__device__ __forceinline__ void sample_take_better(
    float* best_val,
    uint32_t* best_idx,
    float other_val,
    uint32_t other_idx
) {
    if (other_val > *best_val ||
        (other_val == *best_val && other_idx < *best_idx)) {
        *best_val = other_val;
        *best_idx = other_idx;
    }
}

__device__ __forceinline__ uint32_t sample_from_kept(
    const float* probs,
    const uint32_t* ids,
    uint32_t keep,
    uint32_t exclude_pos,
    float total_scale,
    float u
) {
    const float threshold = u * total_scale;
    float cum = 0.0f;
    uint32_t fallback = 0u;
    bool has_fallback = false;
    for (uint32_t j = 0u; j < keep; ++j) {
        if (static_cast<int32_t>(j) == static_cast<int32_t>(exclude_pos)) {
            continue;
        }
        const float p = probs[j];
        if (p <= 0.0f) {
            continue;
        }
        fallback = ids[j];
        has_fallback = true;
        cum += p;
        if (threshold < cum) {
            return ids[j];
        }
    }
    return has_fallback ? fallback : 0u;
}

__device__ __forceinline__ float sample_q_lookup(
    const uint2* __restrict__ q_row,
    uint32_t token
) {
    for (uint32_t j = 0u; j < SAMPLE_TOPK_MAX_K; ++j) {
        const uint2 pair = q_row[j];
        if (pair.x == token) {
            const float prob = __uint_as_float(pair.y);
            return (prob > 0.0f && sample_is_finite(prob)) ? prob : 0.0f;
        }
    }
    return 0.0f;
}

// 각 스레드의 상위 4개를 레지스터에 보관하고 매번 최댓값만 블록에서 비교한다.
// 같은 스레드가 네 번 이기면 해당 스레드만 미선택 점수를 다시 읽는다.
// 순회가 ID 오름차순이므로 동점은 앞선 후보 우선(빈 슬롯은 -inf도 허용).
__device__ __forceinline__ void sample_select_topk(
    const float* row_logits, uint32_t vocab, uint32_t k, float inv_temp,
    uint32_t* sel_bits, float* sel_val, uint32_t* sel_id
) {
    __shared__ float warp_val[EMBED_LMHEAD_WARPS];
    __shared__ uint32_t warp_idx[EMBED_LMHEAD_WARPS];
    const uint32_t tid = threadIdx.x;
    const float neg_inf = __int_as_float(0xff800000);
    const uint32_t bit_words = (static_cast<uint32_t>(vocab) + 31u) >> 5;
    for (uint32_t w = tid; w < bit_words; w += blockDim.x) {
        sel_bits[w] = 0u;
    }
    __syncthreads();

    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t warps = (blockDim.x + 31u) >> 5;

    constexpr int slots = 4;
    float val[slots];
    uint32_t id[slots];
    bool refill = true;
    for (uint32_t t = 0u; t < k; ++t) {
        if (refill) {
#pragma unroll
            for (int j = 0; j < slots; ++j) {
                val[j] = neg_inf;
                id[j] = 0xffffffffu;
            }
            for (uint32_t i = tid; i < vocab; i += blockDim.x) {
                if (t && (sel_bits[i >> 5] & (1u << (i & 31u)))) continue;
                float score = row_logits[i] * inv_temp;
                if (isnan(score)) score = neg_inf;
                uint32_t idx = i;
                if (score <= val[slots - 1] && id[slots - 1] != 0xffffffffu) continue;
#pragma unroll
                for (int j = 0; j < slots; ++j) {
                    if (score > val[j] || (score == val[j] && idx < id[j])) {
                        const float v = val[j];
                        const uint32_t x = id[j];
                        val[j] = score;
                        id[j] = idx;
                        score = v;
                        idx = x;
                    }
                }
            }
            refill = false;
        }
        float best_val = val[0];
        uint32_t best_idx = id[0];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_val = __shfl_down_sync(0xffffffffu, best_val, offset);
            const uint32_t other_idx = __shfl_down_sync(0xffffffffu, best_idx, offset);
            sample_take_better(&best_val, &best_idx, other_val, other_idx);
        }
        if (lane == 0u) {
            warp_val[warp] = best_val;
            warp_idx[warp] = best_idx;
        }
        __syncthreads();
        if (warp == 0u) {
            float block_val = (lane < warps) ? warp_val[lane] : neg_inf;
            uint32_t block_idx = (lane < warps) ? warp_idx[lane] : 0xFFFFFFFFu;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float other_val =
                    __shfl_down_sync(0xffffffffu, block_val, offset);
                const uint32_t other_idx =
                    __shfl_down_sync(0xffffffffu, block_idx, offset);
                sample_take_better(&block_val, &block_idx, other_val, other_idx);
            }
            if (lane == 0u) {
                sel_val[t] = block_val;
                sel_id[t] = block_idx;
                if (block_idx != 0xFFFFFFFFu) {
                    sel_bits[block_idx >> 5] |= (1u << (block_idx & 31u));
                }
            }
        }
        __syncthreads();
        if (sel_id[t] == id[0]) {
#pragma unroll
            for (int j = 1; j < slots; ++j) {
                val[j - 1] = val[j];
                id[j - 1] = id[j];
            }
            val[slots - 1] = neg_inf;
            id[slots - 1] = 0xffffffffu;
            refill = id[0] == 0xffffffffu;
        }
    }
}

extern "C" __global__ void lm_head_sample_topkp_f32_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ draft_ids,
    const uint2* __restrict__ draft_q_pairs,
    uint32_t* __restrict__ out_tokens,
    const uint64_t* __restrict__ rng_params,
    const uint32_t* __restrict__ sample_cfg,
    int32_t rows,
    int32_t vocab
) {
    extern __shared__ uint32_t sel_bits[];
    __shared__ float sel_val[SAMPLE_TOPK_MAX_K];
    __shared__ uint32_t sel_id[SAMPLE_TOPK_MAX_K];
    __shared__ float probs[SAMPLE_TOPK_MAX_K];
    __shared__ float residual[SAMPLE_TOPK_MAX_K];
    __shared__ uint32_t keep_count;

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const uint32_t tid = threadIdx.x;
    if (row < 0 || row >= rows || vocab <= 0) {
        return;
    }
    if (tid == 0u) {
        keep_count = 0u;
    }

    const uint64_t seed = rng_params[0];
    const uint32_t step = static_cast<uint32_t>(rng_params[1]);
    const uint32_t top_k_cfg = sample_cfg[0];
    const float temperature_raw = __uint_as_float(sample_cfg[1]);
    const float top_p = __uint_as_float(sample_cfg[2]);
    const float temperature =
        (temperature_raw > 0.0f && sample_is_finite(temperature_raw))
            ? temperature_raw
            : 1.0f;
    const float inv_temp = 1.0f / temperature;

    const float* row_logits =
        logits + static_cast<int64_t>(row) * static_cast<int64_t>(vocab);
    const float neg_inf = __int_as_float(0xff800000);
    const float pos_inf = __int_as_float(0x7f800000);

    uint32_t k = top_k_cfg;
    if (k < 1u) {
        k = 1u;
    }
    if (k > SAMPLE_TOPK_MAX_K) {
        k = SAMPLE_TOPK_MAX_K;
    }
    if (k > static_cast<uint32_t>(vocab)) {
        k = static_cast<uint32_t>(vocab);
    }

    sample_select_topk(row_logits, vocab, k, inv_temp, sel_bits, sel_val, sel_id);

    if (tid == 0u) {
        uint32_t keep = 0u;
        const float max_score = sel_val[0];
        if (max_score != neg_inf) {
            float total = 0.0f;
            for (uint32_t j = 0u; j < k; ++j) {
                const float sc = sel_val[j];
                float w;
                if (max_score == pos_inf) {
                    w = (sc == pos_inf) ? 1.0f : 0.0f;
                } else {
                    w = expf(sc - max_score);
                }
                probs[j] = w;
                total += w;
            }
            if (total > 0.0f && sample_is_finite(total)) {
                keep = k;
                if (top_p > 0.0f && top_p < 1.0f) {
                    float cum = 0.0f;
                    for (uint32_t j = 0u; j < k; ++j) {
                        cum += probs[j];
                        if (cum / total >= top_p) {
                            keep = j + 1u;
                            break;
                        }
                    }
                }
                float included = 0.0f;
                for (uint32_t j = 0u; j < keep; ++j) {
                    included += probs[j];
                }
                if (included > 0.0f && sample_is_finite(included)) {
                    for (uint32_t j = 0u; j < keep; ++j) {
                        probs[j] /= included;
                    }
                } else {
                    keep = 0u;
                }
            }
        }
        keep_count = keep;
    }
    __syncthreads();

    if (tid == 0u) {
        const uint32_t keep = keep_count;
        const uint32_t q_valid = sample_cfg[3];
        uint64_t rng_state = sample_row_rng_init(seed, step, static_cast<uint32_t>(row));
        uint32_t out_token = 0u;
        bool accepted = false;
        if (keep > 0u) {
            if (row + 1 < rows) {
                const int32_t draft_raw = draft_ids[row];
                const uint32_t draft = (draft_raw >= 0)
                    ? static_cast<uint32_t>(draft_raw)
                    : 0xFFFFFFFFu;
                float p_draft = 0.0f;
                int32_t draft_pos = -1;
                for (uint32_t j = 0u; j < keep; ++j) {
                    if (sel_id[j] == draft) {
                        p_draft = probs[j];
                        draft_pos = static_cast<int32_t>(j);
                        break;
                    }
                }
                const uint2* q_row = (q_valid != 0u && draft_q_pairs != nullptr)
                    ? (draft_q_pairs + static_cast<int64_t>(row) * SAMPLE_TOPK_MAX_K)
                    : nullptr;
                const float q_draft = (q_row != nullptr)
                    ? sample_q_lookup(q_row, draft)
                    : 0.0f;
                const bool use_pq = (q_row != nullptr) && (q_draft > 0.0f);
                const float u_accept = sample_next_f32(&rng_state);
                if (use_pq) {
                    const float ratio = p_draft / q_draft;
                    const float accept_prob = (ratio >= 1.0f) ? 1.0f : ratio;
                    if (accept_prob >= 1.0f ||
                        (accept_prob > 0.0f && u_accept < accept_prob)) {
                        accepted = true;
                        out_token = draft;
                    }
                } else if (p_draft >= 1.0f ||
                           (p_draft > 0.0f && u_accept < p_draft)) {
                    accepted = true;
                    out_token = draft;
                }
                if (!accepted) {
                    const float u_sample = sample_next_f32(&rng_state);
                    if (use_pq) {
                        float total_residual = 0.0f;
                        for (uint32_t j = 0u; j < keep; ++j) {
                            const float q_val = sample_q_lookup(q_row, sel_id[j]);
                            float diff = probs[j] - q_val;
                            if (diff < 0.0f || !sample_is_finite(diff)) {
                                diff = 0.0f;
                            }
                            residual[j] = diff;
                            total_residual += diff;
                        }
                        if (total_residual > 0.0f && sample_is_finite(total_residual)) {
                            out_token = sample_from_kept(
                                residual,
                                sel_id,
                                keep,
                                0xFFFFFFFFu,
                                total_residual,
                                u_sample
                            );
                        } else {
                            out_token = sample_from_kept(
                                probs, sel_id, keep, 0xFFFFFFFFu, 1.0f, u_sample
                            );
                        }
                    } else {
                        float total_excl = 0.0f;
                        for (uint32_t j = 0u; j < keep; ++j) {
                            if (static_cast<int32_t>(j) != draft_pos) {
                                total_excl += probs[j];
                            }
                        }
                        if (total_excl > 0.0f && sample_is_finite(total_excl)) {
                            out_token = sample_from_kept(
                                probs,
                                sel_id,
                                keep,
                                static_cast<uint32_t>(draft_pos < 0 ? 0xFFFFFFFFu : draft_pos),
                                total_excl,
                                u_sample
                            );
                        } else {
                            out_token = sample_from_kept(
                                probs, sel_id, keep, 0xFFFFFFFFu, 1.0f, u_sample
                            );
                        }
                    }
                }
            } else {
                const float u_sample = sample_next_f32(&rng_state);
                out_token = sample_from_kept(
                    probs, sel_id, keep, 0xFFFFFFFFu, 1.0f, u_sample
                );
            }
        }
        out_tokens[row] = out_token | (accepted ? 0x80000000u : 0u);
    }
}

// DFlash2 드래프터 분포 q(x) Top-K/Top-P 샘플링.
// 그리드 blockIdx.x = 초안 행(0..rows-1), 블록 256스레드.
// 각 행의 logits[ld]에서 Top-K(k<=64)+Softmax+Top-P로 q(x)를 만들고
// out_q_pairs[row][0..63]에 (token_id, prob) 쌍을 기록한 뒤 x ~ q(x)를
// out_ids[row]에 쓴다. 사용하지 않는 슬롯은 (0xFFFFFFFF, 0.0f)다.
extern "C" __global__ void draft_sample_topkp_f32_kernel(
    const float* __restrict__ logits,
    int32_t rows,
    int32_t ld,
    int32_t vocab,
    uint32_t* __restrict__ out_ids,
    uint2* __restrict__ out_q_pairs,
    const uint64_t* __restrict__ rng_params,
    const uint32_t* __restrict__ sample_cfg
) {
    extern __shared__ uint32_t sel_bits[];
    __shared__ float sel_val[SAMPLE_TOPK_MAX_K];
    __shared__ uint32_t sel_id[SAMPLE_TOPK_MAX_K];
    __shared__ float probs[SAMPLE_TOPK_MAX_K];
    __shared__ uint32_t keep_count;

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const uint32_t tid = threadIdx.x;
    if (row < 0 || row >= rows || vocab <= 0 || ld < vocab) {
        return;
    }
    if (tid == 0u) {
        keep_count = 0u;
    }

    const uint64_t seed = rng_params[0];
    const uint32_t step = static_cast<uint32_t>(rng_params[1]);
    const uint32_t top_k_cfg = sample_cfg[0];
    const float temperature_raw = __uint_as_float(sample_cfg[1]);
    const float top_p = __uint_as_float(sample_cfg[2]);
    const float temperature =
        (temperature_raw > 0.0f && sample_is_finite(temperature_raw))
            ? temperature_raw
            : 1.0f;
    const float inv_temp = 1.0f / temperature;

    const float* row_logits =
        logits + static_cast<int64_t>(row) * static_cast<int64_t>(ld);
    const float neg_inf = __int_as_float(0xff800000);
    const float pos_inf = __int_as_float(0x7f800000);

    uint32_t k = top_k_cfg;
    if (k < 1u) {
        k = 1u;
    }
    if (k > SAMPLE_TOPK_MAX_K) {
        k = SAMPLE_TOPK_MAX_K;
    }
    if (k > static_cast<uint32_t>(vocab)) {
        k = static_cast<uint32_t>(vocab);
    }

    sample_select_topk(row_logits, vocab, k, inv_temp, sel_bits, sel_val, sel_id);

    if (tid == 0u) {
        uint32_t keep = 0u;
        const float max_score = sel_val[0];
        if (max_score != neg_inf) {
            float total = 0.0f;
            for (uint32_t j = 0u; j < k; ++j) {
                const float sc = sel_val[j];
                float w;
                if (max_score == pos_inf) {
                    w = (sc == pos_inf) ? 1.0f : 0.0f;
                } else {
                    w = expf(sc - max_score);
                }
                probs[j] = w;
                total += w;
            }
            if (total > 0.0f && sample_is_finite(total)) {
                keep = k;
                if (top_p > 0.0f && top_p < 1.0f) {
                    float cum = 0.0f;
                    for (uint32_t j = 0u; j < k; ++j) {
                        cum += probs[j];
                        if (cum / total >= top_p) {
                            keep = j + 1u;
                            break;
                        }
                    }
                }
                float included = 0.0f;
                for (uint32_t j = 0u; j < keep; ++j) {
                    included += probs[j];
                }
                if (included > 0.0f && sample_is_finite(included)) {
                    for (uint32_t j = 0u; j < keep; ++j) {
                        probs[j] /= included;
                    }
                } else {
                    keep = 0u;
                }
            }
        }
        keep_count = keep;
    }
    __syncthreads();

    if (tid == 0u) {
        uint2* q_row = out_q_pairs +
            static_cast<int64_t>(row) * static_cast<int64_t>(SAMPLE_TOPK_MAX_K);
        for (uint32_t j = 0u; j < SAMPLE_TOPK_MAX_K; ++j) {
            q_row[j] = make_uint2(0xFFFFFFFFu, 0u);
        }
        const uint32_t keep = keep_count;
        uint32_t out_token = 0u;
        if (keep > 0u) {
            for (uint32_t j = 0u; j < keep; ++j) {
                q_row[j] = make_uint2(sel_id[j], __float_as_uint(probs[j]));
            }
            uint64_t rng_state = sample_draft_row_rng_init(
                seed, step, static_cast<uint32_t>(row));
            const float u_sample = sample_next_f32(&rng_state);
            out_token = sample_from_kept(
                probs, sel_id, keep, 0xFFFFFFFFu, 1.0f, u_sample
            );
        }
        out_ids[row] = out_token;
    }
}

// 각 행의 수락 비트를 지우고 접두 수락 개수를 `out_tokens[count_slot]`에 기록한다.
extern "C" __global__ void lm_head_topkp_finalize_kernel(
    uint32_t* __restrict__ out_tokens,
    int32_t rows,
    uint32_t count_slot
) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) {
        return;
    }
    if (rows <= 0) {
        out_tokens[count_slot] = 0u;
        return;
    }
    const int32_t draft_rows = rows - 1;
    uint32_t accepted = 0u;
    bool prefix = true;
    for (int32_t i = 0; i < draft_rows; ++i) {
        const uint32_t v = out_tokens[i];
        const bool acc = (v >> 31) != 0u;
        out_tokens[i] = v & 0x7FFFFFFFu;
        if (acc && prefix) {
            accepted = static_cast<uint32_t>(i) + 1u;
        } else {
            prefix = false;
        }
    }
    out_tokens[rows - 1] &= 0x7FFFFFFFu;
    out_tokens[count_slot] = accepted;
}

// ============================================================================
// DDTree M=32 GPU 트리 검증: 노드별 Top-K + GPU 거절 샘플링(로짓 D2H 0 B)
// ============================================================================
//
// `lm_head_tree_topk_f32_kernel`:
//   - 입력: `logits[rows, vocab]`, `sample_cfg`(top_k/temperature/top_p).
//   - 그리드 `rows`블록이 각 노드 행의 Top-K(<=64)를 계산해
//     `out_pairs[row * 64 + j] = (token_id, prob)`(8B/쌍, 최대 32*64*8=16KB)로
//     VRAM 스크래치에 기록한다. 사용하지 않는 슬롯은 `(0xFFFFFFFF, 0.0f)`다.
//   - 확률은 temperature 스케일 + Top-K + Top-P 절단/정규화된 타깃 p다.
#define TREE_TOPK_MAX_K 64u
#define TREE_TOPK_MAX_ROWS 32u

extern "C" __global__ void lm_head_tree_topk_f32_kernel(
    const float* __restrict__ logits,
    uint2* __restrict__ out_pairs,
    const uint32_t* __restrict__ sample_cfg,
    int32_t rows,
    int32_t vocab
) {
    extern __shared__ uint32_t sel_bits[];
    __shared__ float sel_val[SAMPLE_TOPK_MAX_K];
    __shared__ uint32_t sel_id[SAMPLE_TOPK_MAX_K];
    __shared__ float probs[SAMPLE_TOPK_MAX_K];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const uint32_t tid = threadIdx.x;
    if (row < 0 || row >= rows || vocab <= 0 || sample_cfg == nullptr) {
        return;
    }
    const uint32_t top_k_cfg = sample_cfg[0];
    const float temperature_raw = __uint_as_float(sample_cfg[1]);
    const float top_p = __uint_as_float(sample_cfg[2]);
    const float temperature =
        (temperature_raw > 0.0f && sample_is_finite(temperature_raw))
            ? temperature_raw
            : 1.0f;
    const float inv_temp = 1.0f / temperature;

    uint32_t k = top_k_cfg;
    if (k < 1u) k = 1u;
    if (k > TREE_TOPK_MAX_K) k = TREE_TOPK_MAX_K;
    if (k > static_cast<uint32_t>(vocab)) k = static_cast<uint32_t>(vocab);

    const float* row_logits =
        logits + static_cast<int64_t>(row) * static_cast<int64_t>(vocab);
    sample_select_topk(row_logits, static_cast<uint32_t>(vocab), k, inv_temp,
                       sel_bits, sel_val, sel_id);

    if (tid == 0u) {
        uint32_t keep = 0u;
        const float neg_inf = __int_as_float(0xff800000);
        const float pos_inf = __int_as_float(0x7f800000);
        const float max_score = sel_val[0];
        if (max_score != neg_inf) {
            float total = 0.0f;
            for (uint32_t j = 0u; j < k; ++j) {
                const float sc = sel_val[j];
                float w;
                if (max_score == pos_inf) {
                    w = (sc == pos_inf) ? 1.0f : 0.0f;
                } else {
                    w = expf(sc - max_score);
                }
                probs[j] = w;
                total += w;
            }
            if (total > 0.0f && sample_is_finite(total)) {
                keep = k;
                if (top_p > 0.0f && top_p < 1.0f) {
                    float cum = 0.0f;
                    for (uint32_t j = 0u; j < k; ++j) {
                        cum += probs[j];
                        if (cum / total >= top_p) {
                            keep = j + 1u;
                            break;
                        }
                    }
                }
                float included = 0.0f;
                for (uint32_t j = 0u; j < keep; ++j) {
                    included += probs[j];
                }
                if (included > 0.0f && sample_is_finite(included)) {
                    for (uint32_t j = 0u; j < keep; ++j) {
                        probs[j] /= included;
                    }
                } else {
                    keep = 0u;
                }
            }
        }
        uint2* row_out =
            out_pairs + static_cast<int64_t>(row) * static_cast<int64_t>(TREE_TOPK_MAX_K);
        for (uint32_t j = 0u; j < keep; ++j) {
            row_out[j] = make_uint2(sel_id[j], __float_as_uint(probs[j]));
        }
        for (uint32_t j = keep; j < TREE_TOPK_MAX_K; ++j) {
            row_out[j] = make_uint2(0xFFFFFFFFu, 0u);
        }
    }
}

// `tree_verify_sample_kernel`: 1블록 GPU 트리 거절 샘플링(로짓 D2H 0 B).
// - `node_topk`: `[rows][64]` (token_id, prob) — `lm_head_tree_topk_f32_kernel` 출력.
// - `meta`: u32 워드 레이아웃(656B):
//     [0]=valid_rows, [1]=root_pos,
//     [2..34]=pos[32], [34..66]=depths[32], [66..98]=tokens[32],
//     [98..130]=ancestor_mask[32], [130..162]=node_q f32 bits[32].
// - `rng_params`: [seed u64, step u32, reserve u32].
// - `out_result`: 34 u32 = 136B:
//     [0]=accepted_len, [1]=bonus_token,
//     [2..18]=accepted_node_idx[16](int32, 경로는 루트 0 포함),
//     [18..34]=accepted_tokens[16](u32, 루트 제외 수락 초안 토큰).
#define TREE_META_TOKENS_WORD 66u
#define TREE_META_MASK_WORD 98u
#define TREE_META_NODE_Q_WORD 130u
#define TREE_RESULT_PATH_WORD 2u
#define TREE_RESULT_TOKENS_WORD 18u
#define TREE_MAX_ACCEPTED 15

__device__ __forceinline__ float tree_next_f32(uint64_t* state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    const uint64_t out = x * 0x2545F4914F6CDD1DULL;
    return static_cast<float>(out >> 40) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ uint64_t tree_rng_init(uint64_t seed) {
    uint64_t sm_state = seed;
    sm_state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = sm_state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    const uint64_t state = z ^ (z >> 31);
    return state == 0ULL ? 0x9E3779B97F4A7C15ULL : state;
}

__device__ __forceinline__ int tree_parent_of(const uint32_t* meta, int idx) {
    if (idx <= 0) return 0;
    const uint32_t mask = meta[TREE_META_MASK_WORD + idx];
    const uint32_t below = mask & ((1u << idx) - 1u);
    if (below == 0u) return 0;
    return 31 - __clz(static_cast<int>(below));
}

__device__ __forceinline__ float tree_lookup_prob(
    const uint2* row_pairs, uint32_t token
) {
    for (uint32_t j = 0u; j < TREE_TOPK_MAX_K; ++j) {
        const uint2 pair = row_pairs[j];
        if (pair.x == token) {
            const float p = __uint_as_float(pair.y);
            return (p > 0.0f && sample_is_finite(p)) ? p : 0.0f;
        }
    }
    return 0.0f;
}

__device__ __forceinline__ float tree_child_q_norm(
    const uint32_t* meta, int child, float qsum, int nchild, bool uniform
) {
    if (uniform) {
        return 1.0f / static_cast<float>(nchild);
    }
    const float q = __uint_as_float(meta[TREE_META_NODE_Q_WORD + child]);
    return (q > 0.0f && sample_is_finite(q)) ? q / qsum : 0.0f;
}

__device__ __forceinline__ float tree_residual_prob(
    const uint2* row_pairs,
    const uint32_t* meta,
    int current,
    int rows,
    uint32_t token,
    float qsum,
    int nchild,
    bool uniform
) {
    if (token == 0xFFFFFFFFu) return 0.0f;
    const float p = tree_lookup_prob(row_pairs, token);
    if (p <= 0.0f) return 0.0f;
    float q_val = 0.0f;
    for (int i = 1; i < rows; ++i) {
        if (tree_parent_of(meta, i) != current) continue;
        if (meta[TREE_META_TOKENS_WORD + i] != token) continue;
        q_val += tree_child_q_norm(meta, i, qsum, nchild, uniform);
    }
    const float diff = p - q_val;
    return (diff > 0.0f && sample_is_finite(diff)) ? diff : 0.0f;
}

__device__ __forceinline__ uint32_t tree_sample_p_dist(
    const uint2* row_pairs, uint64_t* rng
) {
    float total = 0.0f;
    uint32_t last = 0u;
    for (uint32_t j = 0u; j < TREE_TOPK_MAX_K; ++j) {
        const uint2 pair = row_pairs[j];
        if (pair.x == 0xFFFFFFFFu) continue;
        const float p = __uint_as_float(pair.y);
        if (p > 0.0f && sample_is_finite(p)) {
            total += p;
            last = pair.x;
        }
    }
    if (!(total > 0.0f)) return 0u;
    const float target = tree_next_f32(rng) * total;
    float cum = 0.0f;
    uint32_t fallback = 0u;
    bool has = false;
    for (uint32_t j = 0u; j < TREE_TOPK_MAX_K; ++j) {
        const uint2 pair = row_pairs[j];
        if (pair.x == 0xFFFFFFFFu) continue;
        const float p = __uint_as_float(pair.y);
        if (!(p > 0.0f && sample_is_finite(p))) continue;
        fallback = pair.x;
        has = true;
        cum += p;
        if (target < cum) return pair.x;
    }
    return has ? fallback : last;
}

extern "C" __global__ void tree_verify_sample_kernel(
    const uint2* __restrict__ node_topk,
    const uint32_t* __restrict__ meta,
    const uint64_t* __restrict__ rng_params,
    uint32_t* __restrict__ out_result,
    int32_t rows_arg
) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) {
        return;
    }
    if (node_topk == nullptr || meta == nullptr || rng_params == nullptr ||
        out_result == nullptr) {
        return;
    }
    int rows = static_cast<int>(meta[0]);
    if (rows_arg > 0 && rows_arg < rows) rows = rows_arg;
    if (rows < 1) rows = 1;
    if (rows > static_cast<int>(TREE_TOPK_MAX_ROWS)) rows = static_cast<int>(TREE_TOPK_MAX_ROWS);

    for (int i = 0; i < 16; ++i) {
        out_result[TREE_RESULT_PATH_WORD + i] = 0xFFFFFFFFu;
        out_result[TREE_RESULT_TOKENS_WORD + i] = 0u;
    }
    out_result[TREE_RESULT_PATH_WORD] = 0u;

    const uint64_t seed = rng_params[0] ^
        (static_cast<uint64_t>(rng_params[1]) * 0x9E3779B97F4A7C15ULL);
    uint64_t rng = tree_rng_init(seed);

    int current = 0;
    int accepted = 0;
    uint32_t bonus = 0u;
    bool done = false;
    while (!done) {
        float qsum = 0.0f;
        int nchild = 0;
        for (int i = 1; i < rows; ++i) {
            if (tree_parent_of(meta, i) != current) continue;
            ++nchild;
            const float q = __uint_as_float(meta[TREE_META_NODE_Q_WORD + i]);
            if (q > 0.0f && sample_is_finite(q)) qsum += q;
        }
        const uint2* current_row =
            node_topk + static_cast<int64_t>(current) * TREE_TOPK_MAX_K;
        if (nchild == 0) {
            bonus = tree_sample_p_dist(current_row, &rng);
            done = true;
            break;
        }
        const bool uniform = !(qsum > 0.0f && sample_is_finite(qsum));
        const float u_prop = tree_next_f32(&rng);
        float cum = 0.0f;
        int picked = -1;
        int last_child = 0;
        for (int i = 1; i < rows; ++i) {
            if (tree_parent_of(meta, i) != current) continue;
            last_child = i;
            cum += tree_child_q_norm(meta, i, qsum, nchild, uniform);
            if (u_prop < cum) {
                picked = i;
                break;
            }
        }
        if (picked < 0) picked = last_child;
        const uint32_t child_token = meta[TREE_META_TOKENS_WORD + picked];
        const float p_child = tree_lookup_prob(current_row, child_token);
        float q_child = tree_child_q_norm(meta, picked, qsum, nchild, uniform);
        if (!(q_child > 0.0f)) q_child = 1e-30f;
        const float accept_prob = (p_child / q_child < 1.0f) ? (p_child / q_child) : 1.0f;
        const float u_acc = tree_next_f32(&rng);
        if (u_acc < accept_prob) {
            if (accepted >= TREE_MAX_ACCEPTED) {
                bonus = tree_sample_p_dist(current_row, &rng);
                done = true;
                break;
            }
            out_result[TREE_RESULT_PATH_WORD + accepted + 1] =
                static_cast<uint32_t>(picked);
            out_result[TREE_RESULT_TOKENS_WORD + accepted] = child_token;
            ++accepted;
            current = picked;
            continue;
        }
        // 거절: 잔여 분포 norm(max(0, p - q))에서 보너스 토큰을 샘플링한다.
        float total = 0.0f;
        uint32_t last_token = 0u;
        bool has_last = false;
        for (uint32_t j = 0u; j < TREE_TOPK_MAX_K; ++j) {
            const uint2 pair = current_row[j];
            if (pair.x == 0xFFFFFFFFu) continue;
            const float r = tree_residual_prob(current_row, meta, current, rows,
                                               pair.x, qsum, nchild, uniform);
            if (r > 0.0f) {
                total += r;
                last_token = pair.x;
                has_last = true;
            }
        }
        if (total > 0.0f && sample_is_finite(total)) {
            const float target = tree_next_f32(&rng) * total;
            float c = 0.0f;
            uint32_t chosen = has_last ? last_token : 0u;
            for (uint32_t j = 0u; j < TREE_TOPK_MAX_K; ++j) {
                const uint2 pair = current_row[j];
                if (pair.x == 0xFFFFFFFFu) continue;
                const float r = tree_residual_prob(current_row, meta, current, rows,
                                                   pair.x, qsum, nchild, uniform);
                if (r <= 0.0f) continue;
                c += r;
                if (target < c) {
                    chosen = pair.x;
                    break;
                }
            }
            bonus = chosen;
        } else {
            bonus = tree_sample_p_dist(current_row, &rng);
        }
        done = true;
    }
    out_result[0] = static_cast<uint32_t>(accepted);
    out_result[1] = bonus;
}
