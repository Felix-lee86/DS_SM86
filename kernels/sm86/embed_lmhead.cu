//! sm_86 Phase 3: Muse 30B 실추론 입구/출구 단계 커널.
//!
//! - `token_embd_lookup_bf16_kernel`: `token_ids[rows]` → BF16 임베딩 테이블
//!   `[vocab, hidden]`에서 해당 행을 복사해 `hidden_out[rows, hidden]`(BF16)을
//!   만든다. 행당 1블록이며, 범위를 벗어난 토큰 ID는 0으로 채운다.
//! - `lm_head_gemv_bf16_kernel`: `hidden[K]`(BF16) ×
//!   `output_weight[N, K]`(BF16) → `logits[N]`(FP32). 출력 채널당 1블록,
//!   256스레드가 128-bit 벡터(8 BF16)로 가중치/활성을 읽고 워프 합산한다.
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
