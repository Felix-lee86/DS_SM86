//! sm_86 Phase 1-2: Muse 디코드/검증용 NVFP4 GEMV/GEMM 커널.
//!
//! - `nvfp4_gemv_m1_lut_kernel`: `M=1` (`spec0`) 디코드용 GEMV.
//!   - LM-head와 같은 워프별 FP32 내적을 쓴다.
//! - `nvfp4_prefill_m64_kernel`: 순차 프리필 전용 BF16 Tensor Core 투영.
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
#include "nvfp4_dot.cuh"

// 블록 시작 시 256-entry Shared E4M3 LUT을 분기 없이 초기화한다.
__device__ __forceinline__ void init_e4m3_lut(float* lut) {
    for (uint32_t i = threadIdx.x; i < 256u; i += blockDim.x) {
        lut[i] = e4m3_decode_f32_branchless(i);
    }
    __syncthreads();
}

extern "C" __global__ void nvfp4_gemv_m1_lut_kernel(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int k,
    float tensor_scale
) {
    nvfp4_dot<false>(packed, scales, x, out, n_rows, k, tensor_scale);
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

// 순차 프리필 M<=64. 워프당 W 16행 × X 8*NB행을 FP32 누산한다.
// 실제 M에 맞는 NB 타일만 컴파일 타임 언롤로 실행한다(나머지 MMA 생략).
// 각 4레인이 K 32개를 8개씩 읽고 양쪽 피연산자의 K 순서를 똑같이
// 바꿔 두 번의 MMA로 소비한다. 마지막 청크의 빈 행은 읽거나 쓰지 않는다.
// `Softcap=true`이면 LM-head용으로 출력에 소프트캡을 적용한다.
struct PrefillShared {
    __nv_bfloat162 pairs[256];
    __nv_bfloat162 scale[128];
    float partial[8][8][4][32];
};

template <int NB, bool Softcap>
__device__ __forceinline__ void prefill_m_tiled_impl(
    PrefillShared* sh,
    const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x, float* __restrict__ out,
    int m, int n, int k, float tensor_scale
) {
    static_assert(NB >= 1 && NB <= 8, "NB range");
    init_pairs(sh->pairs, sh->scale);
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 16;
    const int warp = threadIdx.x >> 5;
    constexpr int warps = 8;
    if (row >= n) return;
    const int r = lane >> 2;
    const int c = lane & 3;
    float acc[NB][4] = {};
    for (int j = 4*warp + c; j < k / 8; j += 4*warps) {
        unsigned a[2][4];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = (row + r + i*8) * (k / 8) + j;
            const unsigned w = __ldg(reinterpret_cast<const unsigned*>(packed) + idx);
            const __nv_bfloat162 sc = sh->scale[__ldg(scales + (idx >> 1)) & 127];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const __nv_bfloat162 v = __hmul2(sh->pairs[(w >> (8*t)) & 255], sc);
                a[i][t] = __bfloat16_as_ushort(v.x) | (unsigned(__bfloat16_as_ushort(v.y)) << 16);
            }
        }
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int token = b*8 + r;
            const uint4 x4 = token < m
                ? __ldg(reinterpret_cast<const uint4*>(x) + token * (k / 8) + j)
                : make_uint4(0, 0, 0, 0);
            const unsigned u[] = {x4.x, x4.y, x4.z, x4.w};
#pragma unroll
            for (int t = 0; t < 4; t += 2) {
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(acc[b][0]), "+f"(acc[b][1]), "+f"(acc[b][2]), "+f"(acc[b][3])
                    : "r"(a[0][t]), "r"(a[1][t]), "r"(a[0][t+1]), "r"(a[1][t+1]),
                      "r"(u[t]), "r"(u[t+1]));
            }
        }
    }
    // K를 8분할해 N이 작은 Down/K/V 투영도 병렬화한다.
    // 워프가 쓴 32개 레인 값을 연속해서 읽어 별도 축소 커널을 피한다.
    float (*partial)[8][4][32] = sh->partial;
#pragma unroll
    for (int b = 0; b < NB; ++b) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            partial[warp][b][i][lane] = acc[b][i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int token = warp*8 + 2*c + (i & 1);
        if (token >= m) continue;
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < warps; ++w) sum += partial[w][warp][i][lane];
        const float y = sum * tensor_scale;
        out[token*n + row + r + (i >> 1)*8] =
            Softcap ? lm_head_softcap(y) : y;
    }
}

template <bool Softcap>
__device__ __forceinline__ void prefill_m64_impl(
    PrefillShared* sh,
    const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x, float* __restrict__ out,
    int m, int n, int k, float tensor_scale
) {
    if (m < 1 || m > 64 || (k & 31) || (n & 15)) return;
    if (m <= 8) prefill_m_tiled_impl<1, Softcap>(sh, packed, scales, x, out, m, n, k, tensor_scale);
    else if (m <= 16) prefill_m_tiled_impl<2, Softcap>(sh, packed, scales, x, out, m, n, k, tensor_scale);
    else if (m <= 24) prefill_m_tiled_impl<3, Softcap>(sh, packed, scales, x, out, m, n, k, tensor_scale);
    else if (m <= 32) prefill_m_tiled_impl<4, Softcap>(sh, packed, scales, x, out, m, n, k, tensor_scale);
    else if (m <= 40) prefill_m_tiled_impl<5, Softcap>(sh, packed, scales, x, out, m, n, k, tensor_scale);
    else if (m <= 48) prefill_m_tiled_impl<6, Softcap>(sh, packed, scales, x, out, m, n, k, tensor_scale);
    else if (m <= 56) prefill_m_tiled_impl<7, Softcap>(sh, packed, scales, x, out, m, n, k, tensor_scale);
    else prefill_m_tiled_impl<8, Softcap>(sh, packed, scales, x, out, m, n, k, tensor_scale);
}

extern "C" __global__ void nvfp4_prefill_m64_kernel(
    const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x, float* __restrict__ out,
    int m, int n, int k, float tensor_scale
) {
    __shared__ PrefillShared sh;
    prefill_m64_impl<false>(&sh, packed, scales, x, out, m, n, k, tensor_scale);
}

// M17 배치 LM-head 전용 m64 경로(그리드 `vocab/16`). 동일 ABI에 소프트캡 적용.
extern "C" __global__ void nvfp4_lm_head_m64_softcap_kernel(
    const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x, float* __restrict__ out,
    int m, int n, int k, float tensor_scale
) {
    __shared__ PrefillShared sh;
    prefill_m64_impl<true>(&sh, packed, scales, x, out, m, n, k, tensor_scale);
}

// ------------------------------------------------------------------ N32 타일(출력 32행/블록)
// 기존 N16 타일은 활성 x를 출력 16행마다 다시 읽어 L2 트래픽이 컸다. 블록이
// 출력 32행을 동시에 계산해 x를 한 번만 소비한다(학습 M<=24 검증·드래프터용).
template <int NB>
struct PrefillSharedN32 {
    __nv_bfloat162 pairs[256];
    __nv_bfloat162 scale[128];
    float partial[2][8][NB][4][32];
};

template <int NB, bool Softcap>
__device__ __forceinline__ void prefill_n32_impl(
    PrefillSharedN32<NB>* sh,
    const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x, float* __restrict__ out,
    int m, int n, int k, float tensor_scale
) {
    init_pairs(sh->pairs, sh->scale);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r = lane >> 2;
    const int c = lane & 3;
    const int rowA = blockIdx.x * 32;
    const int rowB = rowA + 16;
    float accA[NB][4] = {};
    float accB[NB][4] = {};
#pragma unroll 2
    for (int j = 4 * warp + c; j < k / 8; j += 32) {
        unsigned aA[2][4], aB[2][4];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idxA = (rowA + r + i * 8) * (k / 8) + j;
            const int idxB = (rowB + r + i * 8) * (k / 8) + j;
            const unsigned wA = __ldg(reinterpret_cast<const unsigned*>(packed) + idxA);
            const unsigned wB = __ldg(reinterpret_cast<const unsigned*>(packed) + idxB);
            const __nv_bfloat162 scA = sh->scale[__ldg(scales + (idxA >> 1)) & 127];
            const __nv_bfloat162 scB = sh->scale[__ldg(scales + (idxB >> 1)) & 127];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const __nv_bfloat162 vA = __hmul2(sh->pairs[(wA >> (8 * t)) & 255], scA);
                const __nv_bfloat162 vB = __hmul2(sh->pairs[(wB >> (8 * t)) & 255], scB);
                aA[i][t] = __bfloat16_as_ushort(vA.x) | (unsigned(__bfloat16_as_ushort(vA.y)) << 16);
                aB[i][t] = __bfloat16_as_ushort(vB.x) | (unsigned(__bfloat16_as_ushort(vB.y)) << 16);
            }
        }
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int token = b * 8 + r;
            const uint4 x4 = token < m
                ? __ldg(reinterpret_cast<const uint4*>(x) + token * (k / 8) + j)
                : make_uint4(0, 0, 0, 0);
            const unsigned u[] = {x4.x, x4.y, x4.z, x4.w};
#pragma unroll
            for (int t = 0; t < 4; t += 2) {
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(accA[b][0]), "+f"(accA[b][1]), "+f"(accA[b][2]), "+f"(accA[b][3])
                    : "r"(aA[0][t]), "r"(aA[1][t]), "r"(aA[0][t + 1]), "r"(aA[1][t + 1]),
                      "r"(u[t]), "r"(u[t + 1]));
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(accB[b][0]), "+f"(accB[b][1]), "+f"(accB[b][2]), "+f"(accB[b][3])
                    : "r"(aB[0][t]), "r"(aB[1][t]), "r"(aB[0][t + 1]), "r"(aB[1][t + 1]),
                      "r"(u[t]), "r"(u[t + 1]));
            }
        }
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sh->partial[0][warp][b][i][lane] = accA[b][i];
            sh->partial[1][warp][b][i][lane] = accB[b][i];
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int token = warp * 8 + 2 * c + (i & 1);
        if (token >= m) continue;
        float sumA = 0.0f, sumB = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            sumA += sh->partial[0][w][warp][i][lane];
            sumB += sh->partial[1][w][warp][i][lane];
        }
        const int64_t o = static_cast<int64_t>(token) * n + r + (i >> 1) * 8;
        const float yA = sumA * tensor_scale;
        const float yB = sumB * tensor_scale;
        out[o + rowA] = Softcap ? lm_head_softcap(yA) : yA;
        out[o + rowB] = Softcap ? lm_head_softcap(yB) : yB;
    }
}

extern "C" __global__ void nvfp4_prefill_m16_n32_kernel(
    const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x, float* __restrict__ out,
    int m, int n, int k, float tensor_scale
) {
    if (m < 1 || m > 16 || (k & 31) || (n & 31)) return;
    __shared__ PrefillSharedN32<2> sh;
    prefill_n32_impl<2, false>(&sh, packed, scales, x, out, m, n, k, tensor_scale);
}

extern "C" __global__ void nvfp4_lm_head_m16_n32_softcap_kernel(
    const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x, float* __restrict__ out,
    int m, int n, int k, float tensor_scale
) {
    if (m < 1 || m > 16 || (k & 31) || (n & 31)) return;
    __shared__ PrefillSharedN32<2> sh;
    prefill_n32_impl<2, true>(&sh, packed, scales, x, out, m, n, k, tensor_scale);
}

// M=1..32 소형 배치(DFlash2 M=17 검증창 포함) 전용 W4A16 MMA 커널.
// - 가중치 16출력행 × 16토큰 타일(m16n8k16)을 8워프가 K축으로 분담한다.
// - 토큰 블록은 8행 단위이며 M<=32이면 최대 4블록만 계산한다(m64의 8블록 낭비 제거).
// - 가중치는 K 루프에서 1회만 로드·디코드하고 모든 토큰 블록에 재사용한다.
#define NVFP4_MMA_M16_MAX_ROWS 32
#define NVFP4_MMA_M16_TOKEN_BLOCKS 4

template <bool Softcap, int TB>
__device__ __forceinline__ void mma_m16_bf16_impl(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out,
    int m,
    int n,
    int k,
    float tensor_scale,
    __nv_bfloat162* pairs,
    __nv_bfloat162* scale,
    float (*partial)[NVFP4_MMA_M16_TOKEN_BLOCKS][4][32],
    int lane,
    int row,
    int warp,
    int r,
    int c
) {
    constexpr int warps = NVFP4_GEMV_WARPS;
    const int k_words = k >> 3;
    const uint32_t* packed32 = reinterpret_cast<const uint32_t*>(packed);
    const uint4* x4_all = reinterpret_cast<const uint4*>(x);

    float acc[TB][4] = {};
    for (int j = 4 * warp + c; j < k_words; j += 4 * warps) {
        unsigned a[2][4];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = (row + r + i * 8) * k_words + j;
            const unsigned w = __ldg(packed32 + idx);
            const __nv_bfloat162 sc = scale[__ldg(scales + (idx >> 1)) & 127];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const __nv_bfloat162 v = __hmul2(pairs[(w >> (8 * t)) & 255], sc);
                a[i][t] = static_cast<unsigned>(__bfloat16_as_ushort(v.x)) |
                          (static_cast<unsigned>(__bfloat16_as_ushort(v.y)) << 16);
            }
        }
        unsigned u[TB][4];
#pragma unroll
        for (int b = 0; b < TB; ++b) {
            const int token = b * 8 + r;
            const uint4 x4 = token < m
                ? __ldg(x4_all + token * k_words + j)
                : make_uint4(0, 0, 0, 0);
            u[b][0] = x4.x;
            u[b][1] = x4.y;
            u[b][2] = x4.z;
            u[b][3] = x4.w;
        }
#pragma unroll
        for (int t = 0; t < 4; t += 2) {
#pragma unroll
            for (int b = 0; b < TB; ++b) {
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(acc[b][0]), "+f"(acc[b][1]),
                      "+f"(acc[b][2]), "+f"(acc[b][3])
                    : "r"(a[0][t]), "r"(a[1][t]),
                      "r"(a[0][t + 1]), "r"(a[1][t + 1]),
                      "r"(u[b][t]), "r"(u[b][t + 1]));
            }
        }
    }

#pragma unroll
    for (int b = 0; b < TB; ++b) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            partial[warp][b][i][lane] = acc[b][i];
        }
    }
    __syncthreads();

    // 출력 워프 `warp`가 토큰 블록 `warp`의 16×8 조각을 합산·기록한다.
    if (warp < TB) {
        const int b = warp;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int token = b * 8 + 2 * c + (i & 1);
            if (token >= m) {
                continue;
            }
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < warps; ++w) {
                sum += partial[w][b][i][lane];
            }
            const float y = sum * tensor_scale;
            out[static_cast<size_t>(token) * static_cast<size_t>(n) +
                static_cast<size_t>(row + r + (i >> 1) * 8)] =
                Softcap ? lm_head_softcap(y) : y;
        }
    }
}

template <bool Softcap>
__device__ __forceinline__ void mma_m16_bf16_dispatch(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out,
    int m,
    int n,
    int k,
    float tensor_scale
) {
    if (m < 1 || m > NVFP4_MMA_M16_MAX_ROWS || (k & 31) || (n & 15)) {
        return;
    }
    __shared__ __nv_bfloat162 pairs[256], scale[128];
    __shared__ float partial[NVFP4_GEMV_WARPS][NVFP4_MMA_M16_TOKEN_BLOCKS][4][32];
    init_pairs(pairs, scale);

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 16;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (row >= n) {
        return;
    }
    const int r = lane >> 2;
    const int c = lane & 3;
    const int num_tb = (m + 7) >> 3;
    if (num_tb == 1) {
        mma_m16_bf16_impl<Softcap, 1>(packed, scales, x, out, m, n, k,
            tensor_scale, pairs, scale, partial, lane, row, warp, r, c);
    } else if (num_tb == 2) {
        mma_m16_bf16_impl<Softcap, 2>(packed, scales, x, out, m, n, k,
            tensor_scale, pairs, scale, partial, lane, row, warp, r, c);
    } else if (num_tb == 3) {
        mma_m16_bf16_impl<Softcap, 3>(packed, scales, x, out, m, n, k,
            tensor_scale, pairs, scale, partial, lane, row, warp, r, c);
    } else {
        mma_m16_bf16_impl<Softcap, 4>(packed, scales, x, out, m, n, k,
            tensor_scale, pairs, scale, partial, lane, row, warp, r, c);
    }
}

extern "C" __global__ void nvfp4_mma_m16_bf16_kernel(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out,
    int m_rows,
    int n_rows,
    int k,
    float tensor_scale
) {
    mma_m16_bf16_dispatch<false>(packed, scales, x, out, m_rows, n_rows, k, tensor_scale);
}

extern "C" __global__ void nvfp4_mma_m16_bf16_softcap_kernel(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out,
    int m_rows,
    int n_rows,
    int k,
    float tensor_scale
) {
    mma_m16_bf16_dispatch<true>(packed, scales, x, out, m_rows, n_rows, k, tensor_scale);
}

// ------------------------------------------------------------------ N64/K256 cp.async 더블버퍼 커널
// - 블록이 출력 64행(N_tile) × M<=16 토큰을 담당한다.
// - warp_n=warp>>1 (0..3, 16행 전담), warp_k=warp&1 (0..1, K_tile 256을 128씩 분담).
// - packed/scales/x를 2-stage cp.async로 SMEM에 적재하고 prmt 레지스터 디코드로
//   소비해 LUT 뱅크 충돌과 전역 x 재읽기를 최소화한다.
__device__ __forceinline__ void cp_async_cg_16(void* smem, const void* gmem) {
    const unsigned smem_addr =
        static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem));
}

__device__ __forceinline__ void cp_async_ca_16(void* smem, const void* gmem) {
    const unsigned smem_addr =
        static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem));
}

__device__ __forceinline__ void cp_async_ca_8(void* smem, const void* gmem) {
    const unsigned smem_addr =
        static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
                 :: "r"(smem_addr), "l"(gmem));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}

__device__ __forceinline__ void cp_async_wait_one() {
    asm volatile("cp.async.wait_group 1;\n" ::);
}

struct N64Shared {
    // 행 보폭 32워드(128B) + 청크 XOR 스위즐로 LDS.128 뱅크 충돌 제거.
    // scales는 단일 버퍼(1KB)로 두고 compute 직전 레지스터로 복사해 33KB/3블록을 달성.
    uint32_t s_packed[2][64][32];
    uint8_t s_scales[2][64][16];
    uint4 s_x[2][16][32];
};

__device__ __forceinline__ int n64_swz_col(int j, int token) {
    // 5bit(j)를 rotate-right 2해 q를 하위 3bit로 옮기고, 토큰 홀짝으로 bit2 XOR.
    const int base = ((j & 3) << 3) | (j >> 2);
    return base ^ ((token & 1) << 2);
}

__device__ __forceinline__ int n64_swz_packed_chunk(int q, int row_local) {
    return q ^ ((row_local & 1) << 2);
}

__device__ __forceinline__ void n64_issue_load(
    N64Shared* sh,
    int stage,
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    int block_row0,
    int tile,
    int m,
    int k
) {
    const int tid = static_cast<int>(threadIdx.x);
    const size_t packed_row = static_cast<size_t>(k >> 1);
    const size_t scale_row = static_cast<size_t>(k >> 4);
    const size_t x_row = static_cast<size_t>(k) * 2u;
    const size_t packed_tile = static_cast<size_t>(tile) * 128u;
    const size_t scale_tile = static_cast<size_t>(tile) * 16u;
    const size_t x_tile = static_cast<size_t>(tile) * 512u;

    for (int idx = tid; idx < 64 * 8; idx += 256) {
        const int row = idx >> 3;
        const int chunk = idx & 7;
        const uint8_t* src = packed +
            static_cast<size_t>(block_row0 + row) * packed_row + packed_tile +
            static_cast<size_t>(chunk) * 16u;
        const int swz = n64_swz_packed_chunk(chunk, row);
        uint32_t* dst = &sh->s_packed[stage][row][swz * 4];
        cp_async_cg_16(dst, src);
    }
    if (tid < 64) {
        const int row = tid;
        const uint8_t* src = scales +
            static_cast<size_t>(block_row0 + row) * scale_row + scale_tile;
        cp_async_ca_16(&sh->s_scales[stage][row][0], src);
    }
    const int x_chunks = m * 32;
    for (int idx = tid; idx < x_chunks; idx += 256) {
        const int token = idx >> 5;
        const int chunk = idx & 31;
        const uint8_t* src =
            reinterpret_cast<const uint8_t*>(x) +
            static_cast<size_t>(token) * x_row + x_tile +
            static_cast<size_t>(chunk) * 16u;
        const int swz = n64_swz_col(chunk, token);
        uint4* dst = &sh->s_x[stage][token][swz];
        cp_async_ca_16(dst, src);
    }
}

template <bool Softcap, int TB>
__device__ __forceinline__ void n64_compute_stage(
    N64Shared* sh,
    int stage,
    float acc[TB][4],
    int warp_n,
    int warp_k,
    int r,
    int c,
    int m
) {
    const int q = warp_k * 4 + c;
    const int scale_off = q * 2;

    uint4 wv[2];
    uint32_t scv[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int row_local = warp_n * 16 + r + i * 8;
        const int swz_chunk = n64_swz_packed_chunk(q, row_local);
        wv[i] = *reinterpret_cast<const uint4*>(
            &sh->s_packed[stage][row_local][swz_chunk * 4]);
        const uint8_t* srow = &sh->s_scales[stage][row_local][scale_off];
        scv[i][0] = decode_e4m3_bf16x2_bits(static_cast<uint32_t>(srow[0]));
        scv[i][1] = decode_e4m3_bf16x2_bits(static_cast<uint32_t>(srow[1]));
    }

    const uint4* xrow[TB];
    int xcol[TB];
    bool xvalid[TB];
#pragma unroll
    for (int b = 0; b < TB; ++b) {
        const int token = b * 8 + r;
        xvalid[b] = token < m;
        xrow[b] = &sh->s_x[stage][token][0];
        xcol[b] = q ^ ((token & 1) << 2);
    }

#pragma unroll
    for (int t = 0; t < 4; ++t) {
        unsigned u[TB][4];
#pragma unroll
        for (int b = 0; b < TB; ++b) {
            if (xvalid[b]) {
                const uint4 x4 = xrow[b][xcol[b] + (t << 3)];
                u[b][0] = x4.x;
                u[b][1] = x4.y;
                u[b][2] = x4.z;
                u[b][3] = x4.w;
            } else {
                u[b][0] = 0;
                u[b][1] = 0;
                u[b][2] = 0;
                u[b][3] = 0;
            }
        }

        uint32_t a[2][4];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t w = (t == 0) ? wv[i].x :
                               (t == 1) ? wv[i].y :
                               (t == 2) ? wv[i].z : wv[i].w;
            uint32_t p01, p23, p45, p67;
            dequant_e2m1x4_bf16x2(w, p01, p23);
            dequant_e2m1x4_bf16x2(w >> 16, p45, p67);
            const uint32_t sc = scv[i][t >> 1];
            a[i][0] = bf16x2_mul_bits(p01, sc);
            a[i][1] = bf16x2_mul_bits(p23, sc);
            a[i][2] = bf16x2_mul_bits(p45, sc);
            a[i][3] = bf16x2_mul_bits(p67, sc);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int b = 0; b < TB; ++b) {
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(acc[b][0]), "+f"(acc[b][1]),
                      "+f"(acc[b][2]), "+f"(acc[b][3])
                    : "r"(a[0][2 * h]), "r"(a[1][2 * h]),
                      "r"(a[0][2 * h + 1]), "r"(a[1][2 * h + 1]),
                      "r"(u[b][2 * h]), "r"(u[b][2 * h + 1]));
            }
        }
    }
}

template <bool Softcap, int TB>
__device__ __forceinline__ void nvfp4_mma_m16_n64_impl(
    N64Shared* shp,
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out,
    int m,
    int n,
    int k,
    float tensor_scale
) {
    if (m < 1 || m > 16 || (n & 63) || (k & 255)) {
        return;
    }
    N64Shared& sh = *shp;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int warp_n = warp >> 1;
    const int warp_k = warp & 1;
    const int r = lane >> 2;
    const int c = lane & 3;

    const int block_row0 = static_cast<int>(blockIdx.x) * 64;
    const int split_k = static_cast<int>(gridDim.y);
    const int num_tiles = k >> 8;
    const int slice = static_cast<int>(blockIdx.y);
    const int tile_start = (num_tiles * slice) / split_k;
    const int tile_end = (num_tiles * (slice + 1)) / split_k;
    if (tile_start >= tile_end) {
        return;
    }

    float acc[TB][4] = {};

    n64_issue_load(&sh, 0, packed, scales, x, block_row0, tile_start, m, k);
    cp_async_commit();
    int stage = 0;
    for (int tile = tile_start; tile < tile_end; ++tile) {
        if (tile + 1 < tile_end) {
            n64_issue_load(&sh, stage ^ 1, packed, scales, x,
                           block_row0, tile + 1, m, k);
            cp_async_commit();
            cp_async_wait_one();
        } else {
            cp_async_wait_all();
        }
        __syncthreads();
        n64_compute_stage<Softcap, TB>(&sh, stage, acc,
            warp_n, warp_k, r, c, m);
        __syncthreads();
        stage ^= 1;
    }

    float* part = reinterpret_cast<float*>(&sh.s_packed[0][0][0]);
    if (warp_k == 1) {
#pragma unroll
        for (int b = 0; b < TB; ++b) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                part[((warp_n * 32 + lane) * TB + b) * 4 + i] = acc[b][i];
            }
        }
    }
    __syncthreads();

    if (warp_k == 0) {
        const bool direct = (split_k == 1);
#pragma unroll
        for (int b = 0; b < TB; ++b) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int token = b * 8 + 2 * c + (i & 1);
                if (token >= m) {
                    continue;
                }
                const int row =
                    block_row0 + warp_n * 16 + r + (i >> 1) * 8;
                const float sum = acc[b][i] +
                    part[((warp_n * 32 + lane) * TB + b) * 4 + i];
                float y = sum * tensor_scale;
                if (Softcap) {
                    y = lm_head_softcap(y);
                }
                const size_t off =
                    static_cast<size_t>(token) * static_cast<size_t>(n) +
                    static_cast<size_t>(row);
                if (direct) {
                    out[off] = y;
                } else {
                    atomicAdd(&out[off], y);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void nvfp4_mma_m16_n64_bf16_kernel(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out,
    int m_rows,
    int n_rows,
    int k,
    float tensor_scale
) {
    __shared__ N64Shared sh;
    const int num_tb = (m_rows + 7) >> 3;
    if (num_tb <= 1) {
        nvfp4_mma_m16_n64_impl<false, 1>(
            &sh, packed, scales, x, out, m_rows, n_rows, k, tensor_scale);
    } else {
        nvfp4_mma_m16_n64_impl<false, 2>(
            &sh, packed, scales, x, out, m_rows, n_rows, k, tensor_scale);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void nvfp4_mma_m16_n64_bf16_softcap_kernel(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out,
    int m_rows,
    int n_rows,
    int k,
    float tensor_scale
) {
    __shared__ N64Shared sh;
    const int num_tb = (m_rows + 7) >> 3;
    if (num_tb <= 1) {
        nvfp4_mma_m16_n64_impl<true, 1>(
            &sh, packed, scales, x, out, m_rows, n_rows, k, tensor_scale);
    } else {
        nvfp4_mma_m16_n64_impl<true, 2>(
            &sh, packed, scales, x, out, m_rows, n_rows, k, tensor_scale);
    }
}

// ------------------------------------------------------------------ M=32 전용 Fused N64/K128 커널
// - 블록이 출력 64행(N_tile) × M<=32 토큰을 담당한다(2 blocks/SM, 27 KB SMEM).
// - K_TILE=128: 64B packed(16 words + 4 padding = 20 words) + 8 scales +
//   16 uint4 x(XOR swizzle)을 2-stage cp.async 더블버퍼로 적재한다.
// - warp_n=warp>>1 (0..3, 출력 16행 담당), warp_k=warp&1 (K_TILE 128을 64씩 분담).
// - 각 레인은 2 words(16 weights)를 담당하고, b=0..3 토큰 블록 루프 안에서
//   x uint4(`u[4]`)를 1개씩만 로드해 레지스터 압력을 낮춘다(ptxas spill 0 B).
#define NVFP4_M32_K_TILE 128
#define NVFP4_M32_TOKEN_BLOCKS 4

struct M32N64Shared {
    // 행 보폭 20워드(16 데이터 + 4 패딩): 64*20*4=5120B/stage(2-stage 10 KB).
    uint32_t s_packed[2][64][20];
    // 16원소 그룹당 1바이트 스케일: 64*8=512B/stage(2-stage 1 KB).
    uint8_t s_scales[2][64][8];
    // 토큰 32행 × K_TILE/8=16 uint4 청크: 32*16*16=8192B/stage(2-stage 16 KB).
    uint4 s_x[2][32][16];
};
static_assert(sizeof(M32N64Shared) == 27648, "M32 N64 2-stage SMEM must be 27 KB");
static_assert(sizeof(M32N64Shared) <= 48 * 1024, "M32 N64 SMEM must fit 48 KB");

__device__ __forceinline__ int m32_swz_x_chunk(int chunk, int token) {
    // 16개 청크(4bit)를 토큰별 XOR 스위즐해 LDS.128 뱅크 충돌을 완화한다.
    return chunk ^ (token & 15);
}

__device__ __forceinline__ void m32_issue_load(
    M32N64Shared* sh,
    int stage,
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    int block_row0,
    int tile,
    int m,
    int k
) {
    const int tid = static_cast<int>(threadIdx.x);
    const size_t packed_row = static_cast<size_t>(k >> 1);
    const size_t scale_row = static_cast<size_t>(k >> 4);
    const size_t x_row = static_cast<size_t>(k) * 2u;
    const size_t packed_tile = static_cast<size_t>(tile) * 64u;
    const size_t scale_tile = static_cast<size_t>(tile) * 8u;
    const size_t x_tile = static_cast<size_t>(tile) * 256u;

    // packed 64행 × 4청크(16B) = 256개 → 256스레드가 정확히 1개씩 적재.
    {
        const int row = tid >> 2;
        const int chunk = tid & 3;
        const uint8_t* src = packed +
            static_cast<size_t>(block_row0 + row) * packed_row + packed_tile +
            static_cast<size_t>(chunk) * 16u;
        cp_async_cg_16(&sh->s_packed[stage][row][chunk * 4], src);
    }
    // scales 64행 × 8B = 512B.
    if (tid < 64) {
        const int row = tid;
        const uint8_t* src = scales +
            static_cast<size_t>(block_row0 + row) * scale_row + scale_tile;
        cp_async_ca_8(&sh->s_scales[stage][row][0], src);
    }
    // x m<=32행 × 16청크(16B) = 최대 512개.
    const int x_chunks = m * 16;
    for (int idx = tid; idx < x_chunks; idx += 256) {
        const int token = idx >> 4;
        const int chunk = idx & 15;
        const uint8_t* src =
            reinterpret_cast<const uint8_t*>(x) +
            static_cast<size_t>(token) * x_row + x_tile +
            static_cast<size_t>(chunk) * 16u;
        const int swz = m32_swz_x_chunk(chunk, token);
        cp_async_ca_16(&sh->s_x[stage][token][swz], src);
    }
}

template <bool Softcap>
__device__ __forceinline__ void m32_compute_stage(
    M32N64Shared* sh,
    int stage,
    float acc[NVFP4_M32_TOKEN_BLOCKS][4],
    int warp_n,
    int warp_k,
    int r,
    int c,
    int m
) {
    const int row0 = warp_n * 16 + r;
    const int row1 = row0 + 8;
    const int word_base = warp_k * 8 + c * 2;

#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int word_idx = word_base + t;
        const int scale_idx = word_idx >> 1;
        const uint32_t sc0 =
            decode_e4m3_bf16x2_bits(static_cast<uint32_t>(sh->s_scales[stage][row0][scale_idx]));
        const uint32_t sc1 =
            decode_e4m3_bf16x2_bits(static_cast<uint32_t>(sh->s_scales[stage][row1][scale_idx]));
        const uint32_t w0 = sh->s_packed[stage][row0][word_idx];
        const uint32_t w1 = sh->s_packed[stage][row1][word_idx];

        uint32_t a[2][4];
        uint32_t p01, p23, p45, p67;
        dequant_e2m1x4_bf16x2(w0, p01, p23);
        dequant_e2m1x4_bf16x2(w0 >> 16, p45, p67);
        a[0][0] = bf16x2_mul_bits(p01, sc0);
        a[0][1] = bf16x2_mul_bits(p23, sc0);
        a[0][2] = bf16x2_mul_bits(p45, sc0);
        a[0][3] = bf16x2_mul_bits(p67, sc0);
        dequant_e2m1x4_bf16x2(w1, p01, p23);
        dequant_e2m1x4_bf16x2(w1 >> 16, p45, p67);
        a[1][0] = bf16x2_mul_bits(p01, sc1);
        a[1][1] = bf16x2_mul_bits(p23, sc1);
        a[1][2] = bf16x2_mul_bits(p45, sc1);
        a[1][3] = bf16x2_mul_bits(p67, sc1);

#pragma unroll
        for (int b = 0; b < NVFP4_M32_TOKEN_BLOCKS; ++b) {
            const int token = b * 8 + r;
            // b 루프 안에서 u[4]를 1개씩만 유지해 레지스터 사용을 줄인다.
            unsigned u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
            if (token < m) {
                const int swz = m32_swz_x_chunk(word_idx, token);
                const uint4 x4 = sh->s_x[stage][token][swz];
                u0 = x4.x;
                u1 = x4.y;
                u2 = x4.z;
                u3 = x4.w;
            }
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[b][0]), "+f"(acc[b][1]),
                  "+f"(acc[b][2]), "+f"(acc[b][3])
                : "r"(a[0][0]), "r"(a[1][0]),
                  "r"(a[0][1]), "r"(a[1][1]),
                  "r"(u0), "r"(u1));
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[b][0]), "+f"(acc[b][1]),
                  "+f"(acc[b][2]), "+f"(acc[b][3])
                : "r"(a[0][2]), "r"(a[1][2]),
                  "r"(a[0][3]), "r"(a[1][3]),
                  "r"(u2), "r"(u3));
        }
    }
    (void)Softcap;
}

template <bool Softcap>
__device__ __forceinline__ void nvfp4_mma_m32_n64_impl(
    M32N64Shared* shp,
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out,
    int m,
    int n,
    int k,
    float tensor_scale
) {
    if (m < 1 || m > 32 || (n & 63) || (k & 127)) {
        return;
    }
    M32N64Shared& sh = *shp;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int warp_n = warp >> 1;
    const int warp_k = warp & 1;
    const int r = lane >> 2;
    const int c = lane & 3;

    const int block_row0 = static_cast<int>(blockIdx.x) * 64;
    const int split_k = static_cast<int>(gridDim.y);
    const int num_tiles = k / NVFP4_M32_K_TILE;
    const int slice = static_cast<int>(blockIdx.y);
    const int tile_start = (num_tiles * slice) / split_k;
    const int tile_end = (num_tiles * (slice + 1)) / split_k;
    if (tile_start >= tile_end) {
        return;
    }

    float acc[NVFP4_M32_TOKEN_BLOCKS][4] = {};

    m32_issue_load(&sh, 0, packed, scales, x, block_row0, tile_start, m, k);
    cp_async_commit();
    int stage = 0;
    for (int tile = tile_start; tile < tile_end; ++tile) {
        if (tile + 1 < tile_end) {
            m32_issue_load(&sh, stage ^ 1, packed, scales, x,
                           block_row0, tile + 1, m, k);
            cp_async_commit();
            cp_async_wait_one();
        } else {
            cp_async_wait_all();
        }
        __syncthreads();
        m32_compute_stage<Softcap>(&sh, stage, acc, warp_n, warp_k, r, c, m);
        __syncthreads();
        stage ^= 1;
    }

    // warp_k=1의 누산을 s_packed 영역(10 KB)에 기록해 warp_k=0이 합산한다.
    float* part = reinterpret_cast<float*>(&sh.s_packed[0][0][0]);
    if (warp_k == 1) {
#pragma unroll
        for (int b = 0; b < NVFP4_M32_TOKEN_BLOCKS; ++b) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                part[((warp_n * 32 + lane) * NVFP4_M32_TOKEN_BLOCKS + b) * 4 + i] =
                    acc[b][i];
            }
        }
    }
    __syncthreads();

    if (warp_k == 0) {
        const bool direct = (split_k == 1);
#pragma unroll
        for (int b = 0; b < NVFP4_M32_TOKEN_BLOCKS; ++b) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int token = b * 8 + 2 * c + (i & 1);
                if (token >= m) {
                    continue;
                }
                const int row = block_row0 + warp_n * 16 + r + (i >> 1) * 8;
                if (row >= n) {
                    continue;
                }
                const float sum = acc[b][i] +
                    part[((warp_n * 32 + lane) * NVFP4_M32_TOKEN_BLOCKS + b) * 4 + i];
                float y = sum * tensor_scale;
                if (Softcap) {
                    y = lm_head_softcap(y);
                }
                const size_t off =
                    static_cast<size_t>(token) * static_cast<size_t>(n) +
                    static_cast<size_t>(row);
                if (direct) {
                    out[off] = y;
                } else {
                    atomicAdd(&out[off], y);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void nvfp4_mma_m32_n64_bf16_kernel(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out,
    int m_rows,
    int n_rows,
    int k,
    float tensor_scale
) {
    __shared__ M32N64Shared sh;
    nvfp4_mma_m32_n64_impl<false>(
        &sh, packed, scales, x, out, m_rows, n_rows, k, tensor_scale);
}

extern "C" __global__ __launch_bounds__(256, 2) void nvfp4_mma_m32_n64_bf16_softcap_kernel(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out,
    int m_rows,
    int n_rows,
    int k,
    float tensor_scale
) {
    __shared__ M32N64Shared sh;
    nvfp4_mma_m32_n64_impl<true>(
        &sh, packed, scales, x, out, m_rows, n_rows, k, tensor_scale);
}

// split_k>1 N64 커널의 atomicAdd 전 출력 버퍼를 0으로 초기화한다.

// ------------------------------------------------------------------ M<=16 이중 타일 융합 커널
// 한 블록이 동일 x를 공유하는 두 개의 N64 타일을 처리한다.
// - same_matrix=0: 서로 다른 가중치 행렬 A/B의 같은 64행 타일(Gate+Up 융합).
// - same_matrix=1: 한 행렬의 전반/후반 64행 타일(N=8704 QGKV, N=6656 O/Down).
// - QGKV=1: packed/scales는 [Q|gate|K|V] 연속 스택이며 행 범위별 출력 버퍼/행폭을 선택한다.
__device__ __forceinline__ void n64_dual_issue_w(
    N64Shared* sh, int wslot,
    const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
    int row0, int tile, int k)
{
    const int tid = static_cast<int>(threadIdx.x);
    const size_t packed_row = static_cast<size_t>(k >> 1);
    const size_t scale_row = static_cast<size_t>(k >> 4);
    const size_t packed_tile = static_cast<size_t>(tile) * 128u;
    const size_t scale_tile = static_cast<size_t>(tile) * 16u;
    for (int idx = tid; idx < 64 * 8; idx += 256) {
        const int row = idx >> 3;
        const int chunk = idx & 7;
        const uint8_t* src = packed +
            static_cast<size_t>(row0 + row) * packed_row + packed_tile +
            static_cast<size_t>(chunk) * 16u;
        const int swz = n64_swz_packed_chunk(chunk, row);
        cp_async_cg_16(&sh->s_packed[wslot][row][swz * 4], src);
    }
    if (tid < 64) {
        const int row = tid;
        const uint8_t* src = scales +
            static_cast<size_t>(row0 + row) * scale_row + scale_tile;
        cp_async_ca_16(&sh->s_scales[wslot][row][0], src);
    }
}

__device__ __forceinline__ void n64_dual_issue_x(
    N64Shared* sh, int xslot,
    const __nv_bfloat16* __restrict__ x, int tile, int m, int k)
{
    const int tid = static_cast<int>(threadIdx.x);
    const size_t x_row = static_cast<size_t>(k) * 2u;
    const size_t x_tile = static_cast<size_t>(tile) * 512u;
    const int x_chunks = m * 32;
    for (int idx = tid; idx < x_chunks; idx += 256) {
        const int token = idx >> 5;
        const int chunk = idx & 31;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(x) +
            static_cast<size_t>(token) * x_row + x_tile +
            static_cast<size_t>(chunk) * 16u;
        const int swz = n64_swz_col(chunk, token);
        cp_async_ca_16(&sh->s_x[xslot][token][swz], src);
    }
}

template <int TB>
__device__ __forceinline__ void n64_dual_compute_wx(
    N64Shared* sh, int wslot, int xslot,
    float acc[TB][4], int warp_n, int warp_k, int r, int c, int m)
{
    const int q = warp_k * 4 + c;
    const int scale_off = q * 2;
    uint4 wv[2];
    uint32_t scv[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int row_local = warp_n * 16 + r + i * 8;
        const int swz_chunk = n64_swz_packed_chunk(q, row_local);
        wv[i] = *reinterpret_cast<const uint4*>(
            &sh->s_packed[wslot][row_local][swz_chunk * 4]);
        const uint8_t* srow = &sh->s_scales[wslot][row_local][scale_off];
        scv[i][0] = decode_e4m3_bf16x2_bits(static_cast<uint32_t>(srow[0]));
        scv[i][1] = decode_e4m3_bf16x2_bits(static_cast<uint32_t>(srow[1]));
    }
    const uint4* xrow[TB];
    int xcol[TB];
    bool xvalid[TB];
#pragma unroll
    for (int b = 0; b < TB; ++b) {
        const int token = b * 8 + r;
        xvalid[b] = token < m;
        xrow[b] = &sh->s_x[xslot][token][0];
        xcol[b] = q ^ ((token & 1) << 2);
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        unsigned u[TB][4];
#pragma unroll
        for (int b = 0; b < TB; ++b) {
            if (xvalid[b]) {
                const uint4 x4 = xrow[b][xcol[b] + (t << 3)];
                u[b][0] = x4.x; u[b][1] = x4.y; u[b][2] = x4.z; u[b][3] = x4.w;
            } else {
                u[b][0] = 0; u[b][1] = 0; u[b][2] = 0; u[b][3] = 0;
            }
        }
        uint32_t a[2][4];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t w = (t == 0) ? wv[i].x :
                               (t == 1) ? wv[i].y :
                               (t == 2) ? wv[i].z : wv[i].w;
            uint32_t p01, p23, p45, p67;
            dequant_e2m1x4_bf16x2(w, p01, p23);
            dequant_e2m1x4_bf16x2(w >> 16, p45, p67);
            const uint32_t sc = scv[i][t >> 1];
            a[i][0] = bf16x2_mul_bits(p01, sc);
            a[i][1] = bf16x2_mul_bits(p23, sc);
            a[i][2] = bf16x2_mul_bits(p45, sc);
            a[i][3] = bf16x2_mul_bits(p67, sc);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int b = 0; b < TB; ++b) {
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(acc[b][0]), "+f"(acc[b][1]),
                      "+f"(acc[b][2]), "+f"(acc[b][3])
                    : "r"(a[0][2 * h]), "r"(a[1][2 * h]),
                      "r"(a[0][2 * h + 1]), "r"(a[1][2 * h + 1]),
                      "r"(u[b][2 * h]), "r"(u[b][2 * h + 1]));
            }
        }
    }
}

template <int TB, int QGKV>
__device__ __forceinline__ void n64_dual_impl(
    N64Shared* shp,
    const uint8_t* __restrict__ packedA, const uint8_t* __restrict__ scalesA,
    const uint8_t* __restrict__ packedB, const uint8_t* __restrict__ scalesB,
    const __nv_bfloat16* __restrict__ x,
    float* outA, float* outB, float* outC, float* outD,
    int m, int n_total, int k, float scaleA, float scaleB,
    int same_matrix, int q_dim, int kv_dim)
{
    N64Shared& sh = *shp;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int warp_n = warp >> 1;
    const int warp_k = warp & 1;
    const int r = lane >> 2;
    const int c = lane & 3;
    const int g = static_cast<int>(blockIdx.x);
    const int rowA = g * 64;
    const int rowB = same_matrix ? rowA + (n_total >> 1) : rowA;
    const int split_k = static_cast<int>(gridDim.y);
    const int num_tiles = k >> 8;
    const int slice = static_cast<int>(blockIdx.y);
    const int tile_start = (num_tiles * slice) / split_k;
    const int tile_end = (num_tiles * (slice + 1)) / split_k;
    if (tile_start >= tile_end) {
        return;
    }
    const size_t packed_row = static_cast<size_t>(k >> 1);
    const size_t scale_row = static_cast<size_t>(k >> 4);
    const uint8_t* pA = packedA + static_cast<size_t>(rowA) * packed_row;
    const uint8_t* sA = scalesA + static_cast<size_t>(rowA) * scale_row;
    const uint8_t* pB = packedB + static_cast<size_t>(rowB) * packed_row;
    const uint8_t* sB = scalesB + static_cast<size_t>(rowB) * scale_row;

    float accA[TB][4] = {};
    float accB[TB][4] = {};

    n64_dual_issue_w(&sh, 0, pA, sA, 0, tile_start, k);
    n64_dual_issue_x(&sh, 0, x, tile_start, m, k);
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();
    int xe = 0;
    for (int tile = tile_start; tile < tile_end; ++tile) {
        n64_dual_issue_w(&sh, 1, pB, sB, 0, tile, k);
        cp_async_commit();
        n64_dual_compute_wx<TB>(&sh, 0, xe, accA, warp_n, warp_k, r, c, m);
        __syncthreads();
        cp_async_wait_all();
        __syncthreads();
        if (tile + 1 < tile_end) {
            n64_dual_issue_w(&sh, 0, pA, sA, 0, tile + 1, k);
            n64_dual_issue_x(&sh, xe ^ 1, x, tile + 1, m, k);
            cp_async_commit();
        }
        n64_dual_compute_wx<TB>(&sh, 1, xe, accB, warp_n, warp_k, r, c, m);
        __syncthreads();
        if (tile + 1 < tile_end) {
            cp_async_wait_all();
            __syncthreads();
            xe ^= 1;
        }
    }

    float* part = reinterpret_cast<float*>(&sh.s_packed[0][0][0]);
    if (warp_k == 1) {
#pragma unroll
        for (int b = 0; b < TB; ++b) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = ((warp_n * 32 + lane) * TB + b) * 4 + i;
                part[idx] = accA[b][i];
                part[1024 + idx] = accB[b][i];
            }
        }
    }
    __syncthreads();

    if (warp_k == 0) {
        const bool direct = (split_k == 1);
        const int roffA = rowA + warp_n * 16 + r;
        const int roffB = rowB + warp_n * 16 + r;
        float* ptrA = outA;
        float* ptrB = outB;
        int ldA = n_total;
        int ldB = n_total;
        int baseA = roffA;
        int baseB = roffB;
        if (QGKV) {
            if (rowA < q_dim) {
                ptrA = outA; ldA = q_dim; baseA = roffA;
            } else if (rowA < 2 * q_dim) {
                ptrA = outB; ldA = q_dim; baseA = roffA - q_dim;
            } else if (rowA < 2 * q_dim + kv_dim) {
                ptrA = outC; ldA = kv_dim; baseA = roffA - 2 * q_dim;
            } else {
                ptrA = outD; ldA = kv_dim; baseA = roffA - 2 * q_dim - kv_dim;
            }
            if (rowB < q_dim) {
                ptrB = outA; ldB = q_dim; baseB = roffB;
            } else if (rowB < 2 * q_dim) {
                ptrB = outB; ldB = q_dim; baseB = roffB - q_dim;
            } else if (rowB < 2 * q_dim + kv_dim) {
                ptrB = outC; ldB = kv_dim; baseB = roffB - 2 * q_dim;
            } else {
                ptrB = outD; ldB = kv_dim; baseB = roffB - 2 * q_dim - kv_dim;
            }
        }
#pragma unroll
        for (int b = 0; b < TB; ++b) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int token = b * 8 + 2 * c + (i & 1);
                if (token >= m) {
                    continue;
                }
                const int idx = ((warp_n * 32 + lane) * TB + b) * 4 + i;
                const int row_add = (i >> 1) * 8;
                const float sumA = accA[b][i] + part[idx];
                const float sumB = accB[b][i] + part[1024 + idx];
                const size_t offA =
                    static_cast<size_t>(token) * static_cast<size_t>(ldA) +
                    static_cast<size_t>(baseA + row_add);
                const size_t offB =
                    static_cast<size_t>(token) * static_cast<size_t>(ldB) +
                    static_cast<size_t>(baseB + row_add);
                const float yA = sumA * scaleA;
                const float yB = sumB * scaleB;
                if (direct) {
                    ptrA[offA] = yA;
                    ptrB[offB] = yB;
                } else {
                    atomicAdd(&ptrA[offA], yA);
                    atomicAdd(&ptrB[offB], yB);
                }
            }
        }
    }
    (void)outC;
    (void)outD;
}

extern "C" __global__ __launch_bounds__(256, 2) void nvfp4_mma_m16_n64_dual_bf16_kernel(
    const uint8_t* __restrict__ packedA,
    const uint8_t* __restrict__ scalesA,
    const uint8_t* __restrict__ packedB,
    const uint8_t* __restrict__ scalesB,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ outA,
    float* __restrict__ outB,
    int m_rows,
    int n_total,
    int k,
    float scaleA,
    float scaleB,
    int same_matrix,
    int q_dim,
    int kv_dim
) {
    __shared__ N64Shared sh;
    const int num_tb = (m_rows + 7) >> 3;
    if (num_tb <= 1) {
        n64_dual_impl<1, 0>(&sh, packedA, scalesA, packedB, scalesB, x,
            outA, outB, outA, outA, m_rows, n_total, k, scaleA, scaleB,
            same_matrix, q_dim, kv_dim);
    } else {
        n64_dual_impl<2, 0>(&sh, packedA, scalesA, packedB, scalesB, x,
            outA, outB, outA, outA, m_rows, n_total, k, scaleA, scaleB,
            same_matrix, q_dim, kv_dim);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void nvfp4_mma_m16_n64_qgkv_bf16_kernel(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ outQ,
    float* __restrict__ outG,
    float* __restrict__ outK,
    float* __restrict__ outV,
    int m_rows,
    int k,
    float scale,
    int q_dim,
    int kv_dim
) {
    __shared__ N64Shared sh;
    const int num_tb = (m_rows + 7) >> 3;
    const int n_total = 2 * q_dim + 2 * kv_dim;
    if (num_tb <= 1) {
        n64_dual_impl<1, 1>(&sh, packed, scales, packed, scales, x,
            outQ, outG, outK, outV, m_rows, n_total, k, scale, scale,
            1, q_dim, kv_dim);
    } else {
        n64_dual_impl<2, 1>(&sh, packed, scales, packed, scales, x,
            outQ, outG, outK, outV, m_rows, n_total, k, scale, scale,
            1, q_dim, kv_dim);
    }
}

extern "C" __global__ void nvfp4_zero_f32_kernel(float* __restrict__ out, int count) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) {
        out[i] = 0.0f;
    }
}
