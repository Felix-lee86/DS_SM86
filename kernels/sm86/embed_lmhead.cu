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
// NVFP4 LM-Head GEMV는 워프당 1행, 블록당 4워프(128스레드)로 동작한다.
#define LM_HEAD_NVFP4_WARPS_PER_BLOCK 4
#define LM_HEAD_NVFP4_BLOCK_THREADS (LM_HEAD_NVFP4_WARPS_PER_BLOCK * 32)
// NVFP4 LM-Head GEMV가 블록당 1회 협력 로드해 공유메모리에 캐시하는 x 타일.
#define LM_HEAD_NVFP4_X_TILE_ELEMS 4096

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

// NVFP4(UE4M3 block scale + E2M1 4-bit weight) 디코더. 외부 cubin 심볼과
// 분리되도록 파일 내부 전용 이름을 사용한다.
__device__ __forceinline__ float embed_e4m3_decode_f32(uint32_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0x0Fu;
    const uint32_t m = b & 0x07u;
    const uint32_t normal_bits = ((e + 120u) << 23) | (m << 20);
    const uint32_t m_safe = m | 1u;
    const uint32_t msb = 31u - static_cast<uint32_t>(__clz(static_cast<int>(m_safe)));
    const uint32_t nz_mask = 0u - static_cast<uint32_t>(m != 0u);
    const uint32_t sub_bits =
        (((118u + msb) << 23) | ((m << (23u - msb)) & 0x7FFFFFu)) & nz_mask;
    const uint32_t sub_mask = 0u - static_cast<uint32_t>(e == 0u);
    uint32_t mag = (normal_bits & ~sub_mask) | (sub_bits & sub_mask);
    const uint32_t nan_mask = 0u - static_cast<uint32_t>((e == 15u) && (m == 7u));
    mag = (mag & ~nan_mask) | (0x7FC00000u & nan_mask);
    return __uint_as_float((sign << 31) | mag);
}

__device__ __forceinline__ float embed_e2m1_decode_f32(uint32_t code) {
    const uint32_t sign = (code >> 3) & 1u;
    const uint32_t e = (code >> 1) & 0x03u;
    const uint32_t m = code & 0x01u;
    const uint32_t normal_bits = ((126u + e) << 23) | (m << 22);
    const uint32_t sub_bits = 0x3F000000u & (0u - m);
    const uint32_t sub_mask = 0u - static_cast<uint32_t>(e == 0u);
    const uint32_t mag = (normal_bits & ~sub_mask) | (sub_bits & sub_mask);
    return __uint_as_float((sign << 31) | mag);
}

__device__ __forceinline__ void embed_store_word8_nvfp4(
    uint32_t word,
    float scale,
    float* __restrict__ dst
) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t code = (word >> static_cast<uint32_t>(i * 4)) & 0x0Fu;
        dst[i] = embed_e2m1_decode_f32(code) * scale;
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
            embed_e4m3_decode_f32(static_cast<uint32_t>(srow[g]) & 0x7Fu) * tensor_scale;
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



// 16B(8 BF16) 청크 인덱스 XOR 스위즐(LDS.128 뱅크 그룹 충돌 제거).
__device__ __forceinline__ uint32_t lm_x_swizzle(uint32_t chunk) {
    return chunk ^ ((chunk >> 2) & 7u);
}

__device__ __forceinline__ float embed_dot_word8_nvfp4(
    uint32_t word,
    uint4 x,
    float scale,
    const float* __restrict__ e2m1_lut
) {
    const uint32_t xw[4] = {x.x, x.y, x.z, x.w};
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t code = (word >> static_cast<uint32_t>(i * 4)) & 0x0Fu;
        const float w = e2m1_lut[code] * scale;
        const uint32_t pair = xw[i >> 1];
        const float xf = (i & 1) == 0
            ? __uint_as_float(pair << 16)
            : __uint_as_float(pair & 0xFFFF0000u);
        sum = fmaf(w, xf, sum);
    }
    return sum;
}

// LM-Head NVFP4 GEMV 한 청크(가중치 32원소)를 누산한다.
__device__ __forceinline__ void lm_accumulate_nvfp4_chunk(
    const uint8_t* __restrict__ wrow,
    const uint8_t* __restrict__ srow,
    const uint4* __restrict__ sh_x,
    uint32_t global_k,
    uint32_t local_k,
    const float* __restrict__ e2m1_lut,
    float& acc
) {
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(wrow + (global_k >> 1)));
    const uint32_t group = global_k >> 4;
    const uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(srow + group));
    const float s0 =
        embed_e4m3_decode_f32(static_cast<uint32_t>(s2) & 0x7Fu);
    const float s1 =
        embed_e4m3_decode_f32((static_cast<uint32_t>(s2) >> 8) & 0x7Fu);
    const uint32_t c = local_k >> 3;
    const uint4 x0 = sh_x[lm_x_swizzle(c + 0u)];
    const uint4 x1 = sh_x[lm_x_swizzle(c + 1u)];
    const uint4 x2 = sh_x[lm_x_swizzle(c + 2u)];
    const uint4 x3 = sh_x[lm_x_swizzle(c + 3u)];
    acc += embed_dot_word8_nvfp4(v.x, x0, s0, e2m1_lut);
    acc += embed_dot_word8_nvfp4(v.y, x1, s0, e2m1_lut);
    acc += embed_dot_word8_nvfp4(v.z, x2, s1, e2m1_lut);
    acc += embed_dot_word8_nvfp4(v.w, x3, s1, e2m1_lut);
}

// NVFP4 LM-Head GEMV: BF16 hidden[K] × NVFP4 output_weight[N, K] → FP32 logits[N].
// 텐서 스케일 적용 후 출력 배율과 소프트캡을 적용한다.
// 그리드: `grid.x = ceil(vocab / 4)`, 블록: 128스레드(워프당 1행).
// hidden은 블록이 4096원소 타일 단위로 협력 로드해 공유메모리에서 재사용하고,
// 가중치는 각 워프가 `__ldg` uint4로 2x 언롤 스트리밍한다.
extern "C" __global__ void lm_head_gemv_nvfp4_f32_kernel(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ hidden,
    float* __restrict__ logits,
    int32_t vocab,
    int32_t hidden_dim,
    float tensor_scale
) {
    if (hidden_dim <= 0 || (hidden_dim & 31) != 0) {
        return;
    }
    __shared__ float lm_e2m1_lut[16];
    extern __shared__ uint4 sh_xv[];
    if (threadIdx.x < 16u) {
        lm_e2m1_lut[threadIdx.x] = embed_e2m1_decode_f32(threadIdx.x);
    }

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int32_t n =
        static_cast<int32_t>(blockIdx.x) * LM_HEAD_NVFP4_WARPS_PER_BLOCK + warp;
    const bool valid = n < vocab;

    const uint32_t uk = static_cast<uint32_t>(hidden_dim);
    const uint32_t packed_row = uk >> 1;
    const uint32_t scale_row = uk >> 4;
    const uint8_t* wrow = valid
        ? packed + static_cast<size_t>(n) * static_cast<size_t>(packed_row)
        : packed;
    const uint8_t* srow = valid
        ? scales + static_cast<size_t>(n) * static_cast<size_t>(scale_row)
        : scales;

    float acc = 0.0f;
    for (uint32_t tile_base = 0; tile_base < uk;
         tile_base += LM_HEAD_NVFP4_X_TILE_ELEMS) {
        uint32_t tile_len = uk - tile_base;
        if (tile_len > LM_HEAD_NVFP4_X_TILE_ELEMS) {
            tile_len = LM_HEAD_NVFP4_X_TILE_ELEMS;
        }
        const uint32_t tile_chunks = tile_len >> 3;
        for (uint32_t c = static_cast<uint32_t>(threadIdx.x);
             c < tile_chunks;
             c += static_cast<uint32_t>(blockDim.x)) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                hidden + tile_base + (c << 3)));
            sh_xv[lm_x_swizzle(c)] = xv;
        }
        __syncthreads();

        if (valid) {
            uint32_t k_off = static_cast<uint32_t>(lane) * 32u;
            for (; k_off + 1024u < tile_len; k_off += 2048u) {
                const uint32_t gA = tile_base + k_off;
                const uint32_t gB = gA + 1024u;
                const uint4 vA = __ldg(reinterpret_cast<const uint4*>(
                    wrow + (gA >> 1)));
                const uint16_t s2A = __ldg(reinterpret_cast<const uint16_t*>(
                    srow + (gA >> 4)));
                const uint4 vB = __ldg(reinterpret_cast<const uint4*>(
                    wrow + (gB >> 1)));
                const uint16_t s2B = __ldg(reinterpret_cast<const uint16_t*>(
                    srow + (gB >> 4)));

                const float s0A =
                    embed_e4m3_decode_f32(static_cast<uint32_t>(s2A) & 0x7Fu);
                const float s1A =
                    embed_e4m3_decode_f32((static_cast<uint32_t>(s2A) >> 8) & 0x7Fu);
                const uint32_t cA = k_off >> 3;
                const uint4 xA0 = sh_xv[lm_x_swizzle(cA + 0u)];
                const uint4 xA1 = sh_xv[lm_x_swizzle(cA + 1u)];
                const uint4 xA2 = sh_xv[lm_x_swizzle(cA + 2u)];
                const uint4 xA3 = sh_xv[lm_x_swizzle(cA + 3u)];
                acc += embed_dot_word8_nvfp4(vA.x, xA0, s0A, lm_e2m1_lut);
                acc += embed_dot_word8_nvfp4(vA.y, xA1, s0A, lm_e2m1_lut);
                acc += embed_dot_word8_nvfp4(vA.z, xA2, s1A, lm_e2m1_lut);
                acc += embed_dot_word8_nvfp4(vA.w, xA3, s1A, lm_e2m1_lut);

                const float s0B =
                    embed_e4m3_decode_f32(static_cast<uint32_t>(s2B) & 0x7Fu);
                const float s1B =
                    embed_e4m3_decode_f32((static_cast<uint32_t>(s2B) >> 8) & 0x7Fu);
                const uint32_t cB = (k_off + 1024u) >> 3;
                const uint4 xB0 = sh_xv[lm_x_swizzle(cB + 0u)];
                const uint4 xB1 = sh_xv[lm_x_swizzle(cB + 1u)];
                const uint4 xB2 = sh_xv[lm_x_swizzle(cB + 2u)];
                const uint4 xB3 = sh_xv[lm_x_swizzle(cB + 3u)];
                acc += embed_dot_word8_nvfp4(vB.x, xB0, s0B, lm_e2m1_lut);
                acc += embed_dot_word8_nvfp4(vB.y, xB1, s0B, lm_e2m1_lut);
                acc += embed_dot_word8_nvfp4(vB.z, xB2, s1B, lm_e2m1_lut);
                acc += embed_dot_word8_nvfp4(vB.w, xB3, s1B, lm_e2m1_lut);
            }
            if (k_off < tile_len) {
                lm_accumulate_nvfp4_chunk(
                    wrow,
                    srow,
                    sh_xv,
                    tile_base + k_off,
                    k_off,
                    lm_e2m1_lut,
                    acc);
            }
        }
        __syncthreads();
    }

    if (valid) {
        // 워프 내부 합산만 수행한다(공유 메모리/블록 장벽에 의한 워프 간 동기 없음).
        float sum = acc;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
        }
        if (lane == 0) {
            float total = sum;
            total *= tensor_scale;
            // Muse 1.5 팩의 output_multiplier와 final_logit_softcapping.
            logits[n] = 20.f * tanhf(total * 0.1961161345243454f * 0.05f);
        }
    }
}
