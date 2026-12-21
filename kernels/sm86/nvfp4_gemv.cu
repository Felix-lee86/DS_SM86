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
