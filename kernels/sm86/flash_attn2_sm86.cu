//! sm_86 Phase 6-2: SRAM 기반 FlashAttention-2 프리필 커널 (BF16 Tensor Core).
//!
//! - 헤드 차원 128, GQA 그룹(16:1)을 4워프 블록이 공유 KV 타일로 처리한다.
//! - 각 워프는 쿼리 16행 × Q 헤드 1개를 담당하고, 키 타일 32개를 SRAM에
//!   INT8 KV 셀에서 BF16으로 역양자화해 적재한 뒤
//!   `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`로 QK/PV를 계산한다.
//! - 온라인 소프트맥스(running max `m`, `l`, `exp(m_old - m_new)` 재스케일)로
//!   키 타일을 순회하며, SWA 레이어는 쿼리 타일의 유효 창
//!   `[min_pos + 1 - window, max_pos]`와 겹치는 키 타일만 로드한다.
//! - 인과 마스크·SWA 창 경계·미확정 미래 키는 타일 내에서 -INF로 마스킹한다.
//!
//! KV 셀 레이아웃(kv_stage.cu / attn_sm86.cu와 동일):
//!   `[k_scale: half2 * num_kv_heads][v_scale: half2 * num_kv_heads]`
//!   `[k_q: i8 * num_kv_heads * 128][v_q: i8 * num_kv_heads * 128]`
//!   (앞 8*num_kv_heads 바이트는 스케일, 이후 코드, 셀은 16바이트 정렬)
//!
//! 그리드: `dim3(ceil(rows / 16), num_kv_heads, ceil(group / 4))`
//! 블록: 128스레드(4워프, 워프당 Q 헤드 1개 × 쿼리 16행)
//! 인자:
//!   q(fp32 [rows, q_heads, 128]), out(fp32 동일), hist0(링/근거리 KV),
//!   far(원거리 스테이지 KV), scratch(현재 청크 KV), rows, q_heads, kv_heads,
//!   start_pos, committed, ring_cells, near_cells, is_swa, swa_window, cell_bytes.
//!
//! 컴파일: nvcc -O3 -arch=sm_86 -cubin flash_attn2_sm86.cu -o flash_attn2_sm86.cubin

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#define FA2_HEAD_DIM 128
#define FA2_BR 16
#define FA2_BC 32
#define FA2_WARPS 4
#define FA2_Q_STRIDE 136
#define FA2_K_STRIDE 136
#define FA2_V_STRIDE 34
#define FA2_P_STRIDE 34

#ifdef FA2_MICROTEST
__device__ unsigned long long g_fa2_tile_loads = 0ULL;
#endif

// KV 셀 포인터 선택(확정 이력 링/근거리/원거리 + 현재 청크 스크래치).
__device__ __forceinline__ const uint8_t* fa2_cell_ptr(
    const uint8_t* __restrict__ hist0,
    const uint8_t* __restrict__ far,
    const uint8_t* __restrict__ scratch,
    int32_t abs_k,
    int32_t committed,
    int32_t rows,
    int32_t is_swa,
    int32_t ring_cells,
    int32_t near_cells,
    int32_t cell_bytes
) {
    if (abs_k < 0) return nullptr;
    if (abs_k >= committed) {
        const int32_t rel = abs_k - committed;
        if (scratch == nullptr || rel >= rows) return nullptr;
        return scratch + static_cast<int64_t>(rel) * cell_bytes;
    }
    if (is_swa != 0) {
        if (hist0 == nullptr || ring_cells <= 0) return nullptr;
        const int32_t slot = abs_k % ring_cells;
        return hist0 + static_cast<int64_t>(slot) * cell_bytes;
    }
    if (abs_k < near_cells) {
        if (hist0 == nullptr) return nullptr;
        return hist0 + static_cast<int64_t>(abs_k) * cell_bytes;
    }
    if (far == nullptr) return nullptr;
    return far + static_cast<int64_t>(abs_k - near_cells) * cell_bytes;
}

// 셀에서 KV 헤드 1개의 K/V 한 원소를 BF16으로 디코드한다.
__device__ __forceinline__ void fa2_decode_kv_cell(
    const uint8_t* __restrict__ cell,
    int32_t kv_head,
    int32_t num_kv_heads,
    int32_t d,
    __nv_bfloat16& k_out,
    __nv_bfloat16& v_out
) {
    const __half* scales = reinterpret_cast<const __half*>(cell);
    const int32_t group = d >> 6;
    const float ks = __half2float(scales[kv_head * 2 + group]);
    const float vs =
        __half2float(scales[2 * num_kv_heads + kv_head * 2 + group]);
    const int8_t* kq = reinterpret_cast<const int8_t*>(
        cell + 8 * num_kv_heads) + kv_head * FA2_HEAD_DIM + d;
    const int8_t* vq = kq + num_kv_heads * FA2_HEAD_DIM;
    k_out = __float2bfloat16_rn(static_cast<float>(*kq) * ks);
    v_out = __float2bfloat16_rn(static_cast<float>(*vq) * vs);
}

// 워프 1개가 담당하는 Q 16행 × 128차원을 SRAM에 BF16으로 적재한다.
__device__ __forceinline__ void fa2_load_q_warp(
    const float* __restrict__ q,
    __nv_bfloat16* __restrict__ sQw,
    int32_t q_row_base,
    int32_t rows,
    int32_t q_head,
    int32_t num_q_heads
) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    for (int32_t i = lane; i < FA2_BR * FA2_HEAD_DIM; i += 32) {
        const int32_t m = i >> 7;
        const int32_t d = i & (FA2_HEAD_DIM - 1);
        const int32_t gr = q_row_base + m;
        float val = 0.0f;
        if (gr < rows) {
            const int64_t idx =
                (static_cast<int64_t>(gr) * num_q_heads + q_head) *
                    FA2_HEAD_DIM +
                d;
            val = q[idx];
        }
        sQw[m * FA2_Q_STRIDE + d] = __float2bfloat16_rn(val);
    }
}

// 블록 4워프가 키 타일 32개를 협력 적재한다(워프당 8키, 레인당 4차원).
// K는 `sK[n][d]`, V는 PV B 프래그먼트 연속 접근을 위해 `sV[d][n]` 전치 저장.
__device__ __forceinline__ void fa2_load_kv_tile(
    const uint8_t* __restrict__ hist0,
    const uint8_t* __restrict__ far,
    const uint8_t* __restrict__ scratch,
    int32_t tile_start,
    int32_t kv_head,
    int32_t num_kv_heads,
    int32_t committed,
    int32_t rows,
    int32_t is_swa,
    int32_t ring_cells,
    int32_t near_cells,
    int32_t cell_bytes,
    __nv_bfloat16* __restrict__ sK,
    __nv_bfloat16* __restrict__ sV
) {
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t d0 = lane * 4;
    const int32_t group = d0 >> 6;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        const int32_t n = warp * 8 + i;
        const int32_t abs_k = tile_start + n;
        const uint8_t* cell = fa2_cell_ptr(
            hist0, far, scratch, abs_k, committed, rows, is_swa, ring_cells,
            near_cells, cell_bytes);
        if (cell != nullptr) {
            const __half* scales = reinterpret_cast<const __half*>(cell);
            const float ks =
                __half2float(scales[kv_head * 2 + group]);
            const float vs =
                __half2float(scales[2 * num_kv_heads + kv_head * 2 + group]);
            const int8_t* kq = reinterpret_cast<const int8_t*>(
                cell + 8 * num_kv_heads) + kv_head * FA2_HEAD_DIM + d0;
            const int8_t* vq = kq + num_kv_heads * FA2_HEAD_DIM;
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                sK[n * FA2_K_STRIDE + d0 + j] =
                    __float2bfloat16_rn(static_cast<float>(kq[j]) * ks);
                sV[(d0 + j) * FA2_V_STRIDE + n] =
                    __float2bfloat16_rn(static_cast<float>(vq[j]) * vs);
            }
        } else {
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) {
                sK[n * FA2_K_STRIDE + d0 + j] = __float2bfloat16_rn(0.0f);
                sV[(d0 + j) * FA2_V_STRIDE + n] = __float2bfloat16_rn(0.0f);
            }
        }
    }
}

__device__ __forceinline__ void fa2_mma_m16n8k16(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t fa2_ld_bf16x2(const __nv_bfloat16* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

// QK: Q[16x128] × K^T[128x8] 한 n-타일 결과를 16x8 C 프래그먼트로 반환.
__device__ __forceinline__ void fa2_mma_qk_nt(
    const __nv_bfloat16* __restrict__ sQw,
    const __nv_bfloat16* __restrict__ sK,
    int32_t n0,
    float* __restrict__ out
) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t g = lane >> 2;
    const int32_t t = lane & 3;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const __nv_bfloat16* krow = sK + (n0 + g) * FA2_K_STRIDE;
#pragma unroll
    for (int32_t kk = 0; kk < 8; ++kk) {
        const int32_t k = kk * 16 + 2 * t;
        const uint32_t a0 =
            fa2_ld_bf16x2(sQw + g * FA2_Q_STRIDE + k);
        const uint32_t a1 =
            fa2_ld_bf16x2(sQw + (g + 8) * FA2_Q_STRIDE + k);
        const uint32_t a2 =
            fa2_ld_bf16x2(sQw + g * FA2_Q_STRIDE + k + 8);
        const uint32_t a3 =
            fa2_ld_bf16x2(sQw + (g + 8) * FA2_Q_STRIDE + k + 8);
        const uint32_t b0 = fa2_ld_bf16x2(krow + k);
        const uint32_t b1 = fa2_ld_bf16x2(krow + k + 8);
        fa2_mma_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    out[0] = d0;
    out[1] = d1;
    out[2] = d2;
    out[3] = d3;
}

// PV: P[16x32] × V[32x128] 한 n-타일(dim 8개)·한 k-청크(키 16개) 누적.
__device__ __forceinline__ void fa2_mma_pv_kchunk(
    const __nv_bfloat16* __restrict__ sPw,
    const __nv_bfloat16* __restrict__ sV,
    int32_t n0,
    int32_t kk,
    float& o0,
    float& o1,
    float& o2,
    float& o3
) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t g = lane >> 2;
    const int32_t t = lane & 3;
    const int32_t kbase = kk * 16 + 2 * t;
    const uint32_t a0 = fa2_ld_bf16x2(sPw + g * FA2_P_STRIDE + kbase);
    const uint32_t a1 =
        fa2_ld_bf16x2(sPw + (g + 8) * FA2_P_STRIDE + kbase);
    const uint32_t a2 =
        fa2_ld_bf16x2(sPw + g * FA2_P_STRIDE + kbase + 8);
    const uint32_t a3 =
        fa2_ld_bf16x2(sPw + (g + 8) * FA2_P_STRIDE + kbase + 8);
    const __nv_bfloat16* vrow = sV + (n0 + g) * FA2_V_STRIDE;
    const uint32_t b0 = fa2_ld_bf16x2(vrow + kbase);
    const uint32_t b1 = fa2_ld_bf16x2(vrow + kbase + 8);
    fa2_mma_m16n8k16(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
}

__device__ __forceinline__ float fa2_mask_score(
    float sv,
    int32_t qpos,
    int32_t abs_k,
    int32_t avail_end,
    int32_t is_swa,
    int32_t swa_window,
    bool row_valid
) {
    if (!row_valid || abs_k < 0 || abs_k >= avail_end || abs_k > qpos) {
        return -INFINITY;
    }
    if (is_swa != 0 && abs_k < qpos + 1 - swa_window) {
        return -INFINITY;
    }
    return sv;
}

extern "C" __global__ __launch_bounds__(128, 2) void
flash_attn2_prefill_bf16_kernel(
    const float* __restrict__ q,
    float* __restrict__ out,
    const uint8_t* __restrict__ hist0,
    const uint8_t* __restrict__ far,
    const uint8_t* __restrict__ scratch,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t start_pos,
    int32_t committed,
    int32_t ring_cells,
    int32_t near_cells,
    int32_t is_swa,
    int32_t swa_window,
    int32_t cell_bytes
) {
    __shared__ __nv_bfloat16 sQ[FA2_WARPS][FA2_BR][FA2_Q_STRIDE];
    __shared__ __nv_bfloat16 sK[FA2_BC][FA2_K_STRIDE];
    __shared__ __nv_bfloat16 sV[FA2_HEAD_DIM][FA2_V_STRIDE];
    __shared__ __nv_bfloat16 sP[FA2_WARPS][FA2_BR][FA2_P_STRIDE];

    if (rows <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        num_q_heads < num_kv_heads || (num_q_heads % num_kv_heads) != 0 ||
        cell_bytes <= 0 || (cell_bytes & 3) != 0 ||
        (is_swa != 0 && swa_window <= 0)) {
        return;
    }
    const int32_t group = num_q_heads / num_kv_heads;
    const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
    const int32_t z = static_cast<int32_t>(blockIdx.z);
    if (kv_head < 0 || kv_head >= num_kv_heads) return;
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t g = lane >> 2;
    const int32_t t = lane & 3;
    const int32_t q_head = kv_head * group + z * FA2_WARPS + warp;
    const bool active =
        q_head < (kv_head + 1) * group && q_head < num_q_heads;
    const int32_t q_row_base = static_cast<int32_t>(blockIdx.x) * FA2_BR;
    if (q_row_base >= rows) return;

    __nv_bfloat16* sQw = &sQ[warp][0][0];
    __nv_bfloat16* sPw = &sP[warp][0][0];
    if (active) {
        fa2_load_q_warp(q, sQw, q_row_base, rows, q_head, num_q_heads);
    }

    // 쿼리 타일 16행의 유효 키 타일 범위: SWA 창/인과 경계 밖 타일은 로드하지 않는다.
    const int32_t last_row_in_tile =
        (q_row_base + FA2_BR - 1 < rows) ? (q_row_base + FA2_BR - 1)
                                         : (rows - 1);
    const int32_t min_qpos = start_pos + q_row_base;
    const int32_t max_qpos = start_pos + last_row_in_tile;
    const int32_t avail_end = committed + rows;
    int32_t key_hi = max_qpos;
    if (key_hi >= avail_end) key_hi = avail_end - 1;
    int32_t key_lo = 0;
    if (is_swa != 0) {
        key_lo = min_qpos + 1 - swa_window;
        if (key_lo < 0) key_lo = 0;
    }
    if (key_lo <= key_hi) {
        const int32_t first_tile = key_lo / FA2_BC;
        const int32_t last_tile = key_hi / FA2_BC;
        const int32_t qrow0 = q_row_base + g;
        const int32_t qrow1 = q_row_base + g + 8;
        const int32_t pos0 = start_pos + qrow0;
        const int32_t pos1 = start_pos + qrow1;
        const bool row0_valid = qrow0 < rows;
        const bool row1_valid = qrow1 < rows;

        float m0 = -INFINITY, l0 = 0.0f;
        float m1 = -INFINITY, l1 = 0.0f;
        float o[16][4];
#pragma unroll
        for (int32_t i = 0; i < 16; ++i) {
            o[i][0] = 0.0f;
            o[i][1] = 0.0f;
            o[i][2] = 0.0f;
            o[i][3] = 0.0f;
        }

        for (int32_t tile = first_tile; tile <= last_tile; ++tile) {
            const int32_t tile_start = tile * FA2_BC;
            fa2_load_kv_tile(
                hist0, far, scratch, tile_start, kv_head, num_kv_heads,
                committed, rows, is_swa, ring_cells, near_cells, cell_bytes,
                &sK[0][0], &sV[0][0]);
#ifdef FA2_MICROTEST
            if (threadIdx.x == 0) {
                atomicAdd(&g_fa2_tile_loads, 1ULL);
            }
#endif
            __syncthreads();
            if (active) {
                float s[4][4];
#pragma unroll
                for (int32_t nt = 0; nt < 4; ++nt) {
                    float tmp[4];
                    fa2_mma_qk_nt(sQw, &sK[0][0], nt * 8, tmp);
                    s[nt][0] = tmp[0];
                    s[nt][1] = tmp[1];
                    s[nt][2] = tmp[2];
                    s[nt][3] = tmp[3];
                }
                // 마스크 적용 + 행별 로컬 최대.
                float local_max0 = -INFINITY;
                float local_max1 = -INFINITY;
#pragma unroll
                for (int32_t nt = 0; nt < 4; ++nt) {
                    const int32_t key0 = tile_start + nt * 8 + 2 * t;
                    const int32_t key1 = key0 + 1;
                    s[nt][0] = fa2_mask_score(
                        s[nt][0], pos0, key0, avail_end, is_swa, swa_window,
                        row0_valid);
                    s[nt][1] = fa2_mask_score(
                        s[nt][1], pos0, key1, avail_end, is_swa, swa_window,
                        row0_valid);
                    s[nt][2] = fa2_mask_score(
                        s[nt][2], pos1, key0, avail_end, is_swa, swa_window,
                        row1_valid);
                    s[nt][3] = fa2_mask_score(
                        s[nt][3], pos1, key1, avail_end, is_swa, swa_window,
                        row1_valid);
                    local_max0 = fmaxf(local_max0, fmaxf(s[nt][0], s[nt][1]));
                    local_max1 = fmaxf(local_max1, fmaxf(s[nt][2], s[nt][3]));
                }
                local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 1));
                local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 2));
                local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 1));
                local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 2));

                const float new_m0 = fmaxf(m0, local_max0);
                const float new_m1 = fmaxf(m1, local_max1);
                const float alpha0 =
                    (m0 == -INFINITY) ? 0.0f : __expf(m0 - new_m0);
                const float alpha1 =
                    (m1 == -INFINITY) ? 0.0f : __expf(m1 - new_m1);

#pragma unroll
                for (int32_t i = 0; i < 16; ++i) {
                    o[i][0] *= alpha0;
                    o[i][1] *= alpha0;
                    o[i][2] *= alpha1;
                    o[i][3] *= alpha1;
                }

                float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
                for (int32_t nt = 0; nt < 4; ++nt) {
                    const int32_t key = nt * 8 + 2 * t;
                    const float p00 = (s[nt][0] == -INFINITY)
                                          ? 0.0f
                                          : __expf(s[nt][0] - new_m0);
                    const float p01 = (s[nt][1] == -INFINITY)
                                          ? 0.0f
                                          : __expf(s[nt][1] - new_m0);
                    const float p10 = (s[nt][2] == -INFINITY)
                                          ? 0.0f
                                          : __expf(s[nt][2] - new_m1);
                    const float p11 = (s[nt][3] == -INFINITY)
                                          ? 0.0f
                                          : __expf(s[nt][3] - new_m1);
                    sPw[g * FA2_P_STRIDE + key] = __float2bfloat16_rn(p00);
                    sPw[g * FA2_P_STRIDE + key + 1] = __float2bfloat16_rn(p01);
                    sPw[(g + 8) * FA2_P_STRIDE + key] =
                        __float2bfloat16_rn(p10);
                    sPw[(g + 8) * FA2_P_STRIDE + key + 1] =
                        __float2bfloat16_rn(p11);
                    sum0 += p00 + p01;
                    sum1 += p10 + p11;
                }
                sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
                sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
                sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
                sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);

                l0 = l0 * alpha0 + sum0;
                l1 = l1 * alpha1 + sum1;
                m0 = new_m0;
                m1 = new_m1;

                __syncwarp();
#pragma unroll
                for (int32_t nt = 0; nt < 16; ++nt) {
                    fa2_mma_pv_kchunk(
                        sPw, &sV[0][0], nt * 8, 0, o[nt][0], o[nt][1],
                        o[nt][2], o[nt][3]);
                    fa2_mma_pv_kchunk(
                        sPw, &sV[0][0], nt * 8, 1, o[nt][0], o[nt][1],
                        o[nt][2], o[nt][3]);
                }
            }
            __syncthreads();
        }

        if (active) {
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            const int64_t base0 =
                (static_cast<int64_t>(qrow0) * num_q_heads + q_head) *
                FA2_HEAD_DIM;
            const int64_t base1 =
                (static_cast<int64_t>(qrow1) * num_q_heads + q_head) *
                FA2_HEAD_DIM;
#pragma unroll
            for (int32_t nt = 0; nt < 16; ++nt) {
                const int32_t d = nt * 8 + 2 * t;
                if (row0_valid) {
                    out[base0 + d] = o[nt][0] * inv0;
                    out[base0 + d + 1] = o[nt][1] * inv0;
                }
                if (row1_valid) {
                    out[base1 + d] = o[nt][2] * inv1;
                    out[base1 + d + 1] = o[nt][3] * inv1;
                }
            }
        }
    } else if (active) {
        // 유효 키가 없는 행(발생하지 않아야 함)은 0 출력.
        const int32_t qrow0 = q_row_base + g;
        const int32_t qrow1 = q_row_base + g + 8;
        const int64_t base0 =
            (static_cast<int64_t>(qrow0) * num_q_heads + q_head) *
            FA2_HEAD_DIM;
        const int64_t base1 =
            (static_cast<int64_t>(qrow1) * num_q_heads + q_head) *
            FA2_HEAD_DIM;
#pragma unroll
        for (int32_t nt = 0; nt < 16; ++nt) {
            const int32_t d = nt * 8 + 2 * t;
            if (qrow0 < rows) {
                out[base0 + d] = 0.0f;
                out[base0 + d + 1] = 0.0f;
            }
            if (qrow1 < rows) {
                out[base1 + d] = 0.0f;
                out[base1 + d + 1] = 0.0f;
            }
        }
    }
}

// ============================================================================
// Phase P3-v2: 고속 FlashAttention-2 프리필 커널
// - SM86 2배율 Tensor Core: mma.sync.m16n8k16.f16.f16.f16.f16 (142 TFLOPS vs BF16->FP32 71 TFLOPS).
// - QKᵀ 및 32키 타일 부분 PV는 FP16 MMA로 2배속 계산하고, online softmax와 누적기 O는 100% FP32 유지.
// - 8워프(256스레드) GQA 8헤드 협력으로 KV 로드·디코드 1/2 절감, 완전 내부 타일 마스크 분기 제거.
// - SMEM = sK[64][136] + sV[128][66] = 33.5 KiB (< 48 KiB).
// ============================================================================
#define FA2_V2_WARPS 8
#define FA2_V2_BC 64
#define FA2_V2_V_STRIDE 66
#define FA2_LOG2E 1.4426950408889634f

__device__ __forceinline__ uint32_t fa2_pack_f16x2(float a, float b) {
    const __half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t fa2_ld_f16x2(const __half* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ void fa2_mma_m16n8k16_f16(
    uint32_t& d0,
    uint32_t& d1,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void fa2_load_kv_tile_v2(
    const uint8_t* __restrict__ hist0,
    const uint8_t* __restrict__ far,
    const uint8_t* __restrict__ scratch,
    int32_t tile_start,
    int32_t kv_head,
    int32_t num_kv_heads,
    int32_t committed,
    int32_t rows,
    int32_t is_swa,
    int32_t ring_cells,
    int32_t near_cells,
    int32_t cell_bytes,
    __half* __restrict__ sK,
    __half* __restrict__ sV
) {
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t d0 = lane * 4;
    const int32_t group = d0 >> 6;
    const int32_t k_off = 8 * num_kv_heads + kv_head * FA2_HEAD_DIM + d0;
    const int32_t v_off = k_off + num_kv_heads * FA2_HEAD_DIM;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        const int32_t n = warp * 8 + i;
        const int32_t abs_k = tile_start + n;
        const uint8_t* cell = fa2_cell_ptr(
            hist0, far, scratch, abs_k, committed, rows, is_swa, ring_cells,
            near_cells, cell_bytes);
        if (cell != nullptr) {
            const __half* scales = reinterpret_cast<const __half*>(cell);
            const float ks = __half2float(__ldg(scales + kv_head * 2 + group));
            const float vs = __half2float(__ldg(scales + 2 * num_kv_heads + kv_head * 2 + group));
            const uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(cell + k_off));
            const uint32_t v4 = __ldg(reinterpret_cast<const uint32_t*>(cell + v_off));
            const float k0 = static_cast<float>(static_cast<int8_t>(k4 & 0xFFu)) * ks;
            const float k1 = static_cast<float>(static_cast<int8_t>((k4 >> 8) & 0xFFu)) * ks;
            const float k2 = static_cast<float>(static_cast<int8_t>((k4 >> 16) & 0xFFu)) * ks;
            const float k3 = static_cast<float>(static_cast<int8_t>((k4 >> 24) & 0xFFu)) * ks;
            *reinterpret_cast<uint32_t*>(&sK[n * FA2_K_STRIDE + d0]) = fa2_pack_f16x2(k0, k1);
            *reinterpret_cast<uint32_t*>(&sK[n * FA2_K_STRIDE + d0 + 2]) = fa2_pack_f16x2(k2, k3);
            sV[(d0 + 0) * FA2_V2_V_STRIDE + n] = __float2half_rn(static_cast<float>(static_cast<int8_t>(v4 & 0xFFu)) * vs);
            sV[(d0 + 1) * FA2_V2_V_STRIDE + n] = __float2half_rn(static_cast<float>(static_cast<int8_t>((v4 >> 8) & 0xFFu)) * vs);
            sV[(d0 + 2) * FA2_V2_V_STRIDE + n] = __float2half_rn(static_cast<float>(static_cast<int8_t>((v4 >> 16) & 0xFFu)) * vs);
            sV[(d0 + 3) * FA2_V2_V_STRIDE + n] = __float2half_rn(static_cast<float>(static_cast<int8_t>((v4 >> 24) & 0xFFu)) * vs);
        } else {
            *reinterpret_cast<uint32_t*>(&sK[n * FA2_K_STRIDE + d0]) = 0u;
            *reinterpret_cast<uint32_t*>(&sK[n * FA2_K_STRIDE + d0 + 2]) = 0u;
            const __half zero = __float2half_rn(0.0f);
            sV[(d0 + 0) * FA2_V2_V_STRIDE + n] = zero;
            sV[(d0 + 1) * FA2_V2_V_STRIDE + n] = zero;
            sV[(d0 + 2) * FA2_V2_V_STRIDE + n] = zero;
            sV[(d0 + 3) * FA2_V2_V_STRIDE + n] = zero;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void
flash_attn2_prefill_bf16_v2_kernel(
    const float* __restrict__ q,
    float* __restrict__ out,
    const uint8_t* __restrict__ hist0,
    const uint8_t* __restrict__ far,
    const uint8_t* __restrict__ scratch,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t start_pos,
    int32_t committed,
    int32_t ring_cells,
    int32_t near_cells,
    int32_t is_swa,
    int32_t swa_window,
    int32_t cell_bytes
) {
    __shared__ __half sK[FA2_V2_BC][FA2_K_STRIDE];
    __shared__ __half sV[FA2_HEAD_DIM][FA2_V2_V_STRIDE];

    if (rows <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        num_q_heads < num_kv_heads || (num_q_heads % num_kv_heads) != 0 ||
        cell_bytes <= 0 || (cell_bytes & 3) != 0 ||
        (is_swa != 0 && swa_window <= 0)) {
        return;
    }
    const int32_t group = num_q_heads / num_kv_heads;
    const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
    const int32_t z = static_cast<int32_t>(blockIdx.z);
    if (kv_head < 0 || kv_head >= num_kv_heads) return;
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t g = lane >> 2;
    const int32_t t = lane & 3;
    const int32_t q_head = kv_head * group + z * FA2_V2_WARPS + warp;
    const bool active = q_head < (kv_head + 1) * group && q_head < num_q_heads;
    const int32_t q_row_base = static_cast<int32_t>(blockIdx.x) * FA2_BR;
    if (q_row_base >= rows) return;

    const int32_t qrow0 = q_row_base + g;
    const int32_t qrow1 = q_row_base + g + 8;
    const bool row0_valid = qrow0 < rows;
    const bool row1_valid = qrow1 < rows;

    // Q[16x128]을 FP16x2 레지스터 qreg[8][4]에 1회 적재(SMEM Q 0B).
    uint32_t qreg[8][4];
    const int64_t qbase0 = (static_cast<int64_t>(qrow0) * num_q_heads + q_head) * FA2_HEAD_DIM;
    const int64_t qbase1 = (static_cast<int64_t>(qrow1) * num_q_heads + q_head) * FA2_HEAD_DIM;
#pragma unroll
    for (int32_t kk = 0; kk < 8; ++kk) {
        const int32_t k = kk * 16 + 2 * t;
        if (active && row0_valid) {
            const float2 f0 = *reinterpret_cast<const float2*>(q + qbase0 + k);
            const float2 f2 = *reinterpret_cast<const float2*>(q + qbase0 + k + 8);
            qreg[kk][0] = fa2_pack_f16x2(f0.x, f0.y);
            qreg[kk][2] = fa2_pack_f16x2(f2.x, f2.y);
        } else {
            qreg[kk][0] = 0u;
            qreg[kk][2] = 0u;
        }
        if (active && row1_valid) {
            const float2 f1 = *reinterpret_cast<const float2*>(q + qbase1 + k);
            const float2 f3 = *reinterpret_cast<const float2*>(q + qbase1 + k + 8);
            qreg[kk][1] = fa2_pack_f16x2(f1.x, f1.y);
            qreg[kk][3] = fa2_pack_f16x2(f3.x, f3.y);
        } else {
            qreg[kk][1] = 0u;
            qreg[kk][3] = 0u;
        }
    }

    const int32_t last_row_in_tile =
        (q_row_base + FA2_BR - 1 < rows) ? (q_row_base + FA2_BR - 1) : (rows - 1);
    const int32_t min_qpos = start_pos + q_row_base;
    const int32_t max_qpos = start_pos + last_row_in_tile;
    const int32_t avail_end = committed + rows;
    int32_t key_hi = max_qpos;
    if (key_hi >= avail_end) key_hi = avail_end - 1;
    int32_t key_lo = 0;
    if (is_swa != 0) {
        key_lo = min_qpos + 1 - swa_window;
        if (key_lo < 0) key_lo = 0;
    }

    float o[16][4];
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) {
        o[i][0] = 0.0f; o[i][1] = 0.0f; o[i][2] = 0.0f; o[i][3] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    if (key_lo <= key_hi) {
        const int32_t first_tile = key_lo / FA2_V2_BC;
        const int32_t last_tile = key_hi / FA2_V2_BC;
        const int32_t pos0 = start_pos + qrow0;
        const int32_t pos1 = start_pos + qrow1;
        const bool tile_rows_full = (q_row_base + FA2_BR <= rows);

        for (int32_t tile = first_tile; tile <= last_tile; ++tile) {
            const int32_t tile_start = tile * FA2_V2_BC;
            fa2_load_kv_tile_v2(
                hist0, far, scratch, tile_start, kv_head, num_kv_heads,
                committed, rows, is_swa, ring_cells, near_cells, cell_bytes,
                &sK[0][0], &sV[0][0]);
            __syncthreads();

            if (active) {
#pragma unroll
                for (int32_t half = 0; half < 2; ++half) {
                    const int32_t h_off = half * 32;
                    const int32_t h_start = tile_start + h_off;
                    if (h_start > max_qpos) break;
                    float s[4][4];
#pragma unroll
                    for (int32_t nt = 0; nt < 4; ++nt) {
                        uint32_t d0 = 0u, d1 = 0u;
                        const __half* krow = &sK[h_off + nt * 8 + g][0];
#pragma unroll
                        for (int32_t kk = 0; kk < 8; ++kk) {
                            const int32_t k = kk * 16 + 2 * t;
                            const uint32_t b0 = fa2_ld_f16x2(krow + k);
                            const uint32_t b1 = fa2_ld_f16x2(krow + k + 8);
                            fa2_mma_m16n8k16_f16(
                                d0, d1,
                                qreg[kk][0], qreg[kk][1], qreg[kk][2], qreg[kk][3],
                                b0, b1);
                        }
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d0));
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d1));
                        s[nt][0] = f0.x; s[nt][1] = f0.y;
                        s[nt][2] = f1.x; s[nt][3] = f1.y;
                    }

                    const bool full_unmasked = tile_rows_full
                        && (h_start >= key_lo)
                        && (h_start + 31 <= min_qpos)
                        && (h_start + 31 < avail_end)
                        && (is_swa == 0 || (max_qpos - h_start) < swa_window);

                    float local_max0 = -INFINITY;
                    float local_max1 = -INFINITY;
                    if (full_unmasked) {
#pragma unroll
                        for (int32_t nt = 0; nt < 4; ++nt) {
                            local_max0 = fmaxf(local_max0, fmaxf(s[nt][0], s[nt][1]));
                            local_max1 = fmaxf(local_max1, fmaxf(s[nt][2], s[nt][3]));
                        }
                    } else {
#pragma unroll
                        for (int32_t nt = 0; nt < 4; ++nt) {
                            const int32_t key0 = h_start + nt * 8 + 2 * t;
                            const int32_t key1 = key0 + 1;
                            s[nt][0] = fa2_mask_score(s[nt][0], pos0, key0, avail_end, is_swa, swa_window, row0_valid);
                            s[nt][1] = fa2_mask_score(s[nt][1], pos0, key1, avail_end, is_swa, swa_window, row0_valid);
                            s[nt][2] = fa2_mask_score(s[nt][2], pos1, key0, avail_end, is_swa, swa_window, row1_valid);
                            s[nt][3] = fa2_mask_score(s[nt][3], pos1, key1, avail_end, is_swa, swa_window, row1_valid);
                            local_max0 = fmaxf(local_max0, fmaxf(s[nt][0], s[nt][1]));
                            local_max1 = fmaxf(local_max1, fmaxf(s[nt][2], s[nt][3]));
                        }
                    }
                    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 1));
                    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 2));
                    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 1));
                    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 2));

                    const float new_m0 = fmaxf(m0, local_max0);
                    const float new_m1 = fmaxf(m1, local_max1);
                    const float alpha0 = (m0 == -INFINITY) ? 0.0f : exp2f((m0 - new_m0) * FA2_LOG2E);
                    const float alpha1 = (m1 == -INFINITY) ? 0.0f : exp2f((m1 - new_m1) * FA2_LOG2E);

                    uint32_t pa[2][4];
                    float sum0 = 0.0f, sum1 = 0.0f;
                    const float nm0_l2 = new_m0 * FA2_LOG2E;
                    const float nm1_l2 = new_m1 * FA2_LOG2E;
                    if (full_unmasked) {
#pragma unroll
                        for (int32_t kk = 0; kk < 2; ++kk) {
                            const int32_t nt0 = kk * 2;
                            const int32_t nt1 = kk * 2 + 1;
                            const float p00 = exp2f(s[nt0][0] * FA2_LOG2E - nm0_l2);
                            const float p01 = exp2f(s[nt0][1] * FA2_LOG2E - nm0_l2);
                            const float p10 = exp2f(s[nt0][2] * FA2_LOG2E - nm1_l2);
                            const float p11 = exp2f(s[nt0][3] * FA2_LOG2E - nm1_l2);
                            const float q00 = exp2f(s[nt1][0] * FA2_LOG2E - nm0_l2);
                            const float q01 = exp2f(s[nt1][1] * FA2_LOG2E - nm0_l2);
                            const float q10 = exp2f(s[nt1][2] * FA2_LOG2E - nm1_l2);
                            const float q11 = exp2f(s[nt1][3] * FA2_LOG2E - nm1_l2);
                            pa[kk][0] = fa2_pack_f16x2(p00, p01);
                            pa[kk][1] = fa2_pack_f16x2(p10, p11);
                            pa[kk][2] = fa2_pack_f16x2(q00, q01);
                            pa[kk][3] = fa2_pack_f16x2(q10, q11);
                            sum0 += (p00 + p01) + (q00 + q01);
                            sum1 += (p10 + p11) + (q10 + q11);
                        }
                    } else {
#pragma unroll
                        for (int32_t kk = 0; kk < 2; ++kk) {
                            const int32_t nt0 = kk * 2;
                            const int32_t nt1 = kk * 2 + 1;
                            const float p00 = (s[nt0][0] == -INFINITY) ? 0.0f : exp2f((s[nt0][0] - new_m0) * FA2_LOG2E);
                            const float p01 = (s[nt0][1] == -INFINITY) ? 0.0f : exp2f((s[nt0][1] - new_m0) * FA2_LOG2E);
                            const float p10 = (s[nt0][2] == -INFINITY) ? 0.0f : exp2f((s[nt0][2] - new_m1) * FA2_LOG2E);
                            const float p11 = (s[nt0][3] == -INFINITY) ? 0.0f : exp2f((s[nt0][3] - new_m1) * FA2_LOG2E);
                            const float q00 = (s[nt1][0] == -INFINITY) ? 0.0f : exp2f((s[nt1][0] - new_m0) * FA2_LOG2E);
                            const float q01 = (s[nt1][1] == -INFINITY) ? 0.0f : exp2f((s[nt1][1] - new_m0) * FA2_LOG2E);
                            const float q10 = (s[nt1][2] == -INFINITY) ? 0.0f : exp2f((s[nt1][2] - new_m1) * FA2_LOG2E);
                            const float q11 = (s[nt1][3] == -INFINITY) ? 0.0f : exp2f((s[nt1][3] - new_m1) * FA2_LOG2E);
                            pa[kk][0] = fa2_pack_f16x2(p00, p01);
                            pa[kk][1] = fa2_pack_f16x2(p10, p11);
                            pa[kk][2] = fa2_pack_f16x2(q00, q01);
                            pa[kk][3] = fa2_pack_f16x2(q10, q11);
                            sum0 += (p00 + p01) + (q00 + q01);
                            sum1 += (p10 + p11) + (q10 + q11);
                        }
                    }
                    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
                    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
                    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
                    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);

                    l0 = l0 * alpha0 + sum0;
                    l1 = l1 * alpha1 + sum1;
                    m0 = new_m0;
                    m1 = new_m1;

                    // 32키 부분 PV는 SM86 2배율 mma.f16.f16으로 계산 후 FP32 O에 FMA 누적!
                    const int32_t kb0 = h_off + 2 * t;
                    const int32_t kb1 = h_off + 16 + 2 * t;
#pragma unroll
                    for (int32_t nt = 0; nt < 16; ++nt) {
                        uint32_t pv0 = 0u, pv1 = 0u;
                        const __half* vrow = &sV[nt * 8 + g][0];
                        const uint32_t b00 = fa2_ld_f16x2(vrow + kb0);
                        const uint32_t b01 = fa2_ld_f16x2(vrow + kb0 + 8);
                        fa2_mma_m16n8k16_f16(
                            pv0, pv1,
                            pa[0][0], pa[0][1], pa[0][2], pa[0][3], b00, b01);
                        const uint32_t b10 = fa2_ld_f16x2(vrow + kb1);
                        const uint32_t b11 = fa2_ld_f16x2(vrow + kb1 + 8);
                        fa2_mma_m16n8k16_f16(
                            pv0, pv1,
                            pa[1][0], pa[1][1], pa[1][2], pa[1][3], b10, b11);
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&pv0));
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&pv1));
                        o[nt][0] = fmaf(o[nt][0], alpha0, f0.x);
                        o[nt][1] = fmaf(o[nt][1], alpha0, f0.y);
                        o[nt][2] = fmaf(o[nt][2], alpha1, f1.x);
                        o[nt][3] = fmaf(o[nt][3], alpha1, f1.y);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (active) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#pragma unroll
        for (int32_t nt = 0; nt < 16; ++nt) {
            const int32_t d = nt * 8 + 2 * t;
            if (row0_valid) {
                *reinterpret_cast<float2*>(out + qbase0 + d) = make_float2(o[nt][0] * inv0, o[nt][1] * inv0);
            }
            if (row1_valid) {
                *reinterpret_cast<float2*>(out + qbase1 + d) = make_float2(o[nt][2] * inv1, o[nt][3] * inv1);
            }
        }
    }
}

// ============================================================================
// Phase P3-v3: Full-INT8 4배속 FlashAttention-2 프리필 커널 (SM86 284 TOPS)
// - KV 캐시의 INT8 원본을 역양자화 없이 SMEM에 직접 적재(FA2_I8_BC=64, 총 34.75 KiB <= 48 KiB).
// - 8워프(256스레드, GQA 8헤드 협력으로 KV 로드 1/2) × 2 CTA/SM(16워프/SM, 69.5 KiB <= SM86 100 KiB).
// - Q[16x128] INT8 전체를 sQ(16 KiB)에 배치해 128 regs/thread 이내 spill 0 B 달성.
// - QKᵀ 및 PV 모두 mma.sync.m16n8k32.row.col.s32.s8.s8.s32 (284 TOPS, 4배속) 사용.
// ============================================================================
#define FA2_I8_WARPS 8
#define FA2_I8_BC 64
#define FA2_I8_K_STRIDE 132
#define FA2_I8_V_STRIDE 68

__device__ __forceinline__ void fa2_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t fa2_pack_s8x4(float a, float b, float c, float d, float inv) {
    int32_t q0 = __float2int_rn(a * inv);
    int32_t q1 = __float2int_rn(b * inv);
    int32_t q2 = __float2int_rn(c * inv);
    int32_t q3 = __float2int_rn(d * inv);
    q0 = max(-127, min(127, q0));
    q1 = max(-127, min(127, q1));
    q2 = max(-127, min(127, q2));
    q3 = max(-127, min(127, q3));
    return (static_cast<uint32_t>(q0 & 0xFF))
        | (static_cast<uint32_t>(q1 & 0xFF) << 8)
        | (static_cast<uint32_t>(q2 & 0xFF) << 16)
        | (static_cast<uint32_t>(q3 & 0xFF) << 24);
}

__device__ __forceinline__ uint32_t fa2_pack_u7x2(float a, float b, float inv) {
    int32_t q0 = __float2int_rn(a * inv);
    int32_t q1 = __float2int_rn(b * inv);
    q0 = max(0, min(127, q0));
    q1 = max(0, min(127, q1));
    return (static_cast<uint32_t>(q0) & 0xFFu) | ((static_cast<uint32_t>(q1) & 0xFFu) << 8);
}

__device__ __forceinline__ void fa2_load_kv_tile_i8(
    const uint8_t* __restrict__ hist0,
    const uint8_t* __restrict__ far,
    const uint8_t* __restrict__ scratch,
    int32_t tile_start,
    int32_t kv_head,
    int32_t num_kv_heads,
    int32_t committed,
    int32_t rows,
    int32_t is_swa,
    int32_t ring_cells,
    int32_t near_cells,
    int32_t cell_bytes,
    int8_t* __restrict__ sK,
    int8_t* __restrict__ sV,
    float* __restrict__ sKsc,
    float* __restrict__ sVsc
) {
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t d0 = lane * 4;
    const int32_t k_off = 8 * num_kv_heads + kv_head * FA2_HEAD_DIM + d0;
    const int32_t v_off = k_off + num_kv_heads * FA2_HEAD_DIM;
#pragma unroll 1
    for (int32_t j = 0; j < 2; ++j) {
        const int32_t n0 = warp * 8 + j * 4;
        uint32_t vcol[4];
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t n = n0 + i;
            const int32_t abs_k = tile_start + n;
            const uint8_t* cell = fa2_cell_ptr(
                hist0, far, scratch, abs_k, committed, rows, is_swa, ring_cells,
                near_cells, cell_bytes);
            if (cell != nullptr) {
                if (lane < 2) {
                    const __half* scales = reinterpret_cast<const __half*>(cell);
                    sKsc[n * 2 + lane] = __half2float(__ldg(scales + kv_head * 2 + lane));
                    sVsc[n * 2 + lane] = __half2float(__ldg(scales + 2 * num_kv_heads + kv_head * 2 + lane));
                }
                *reinterpret_cast<uint32_t*>(&sK[n * FA2_I8_K_STRIDE + d0]) =
                    __ldg(reinterpret_cast<const uint32_t*>(cell + k_off));
                vcol[i] = __ldg(reinterpret_cast<const uint32_t*>(cell + v_off));
            } else {
                if (lane < 2) {
                    sKsc[n * 2 + lane] = 0.0f;
                    sVsc[n * 2 + lane] = 0.0f;
                }
                *reinterpret_cast<uint32_t*>(&sK[n * FA2_I8_K_STRIDE + d0]) = 0u;
                vcol[i] = 0u;
            }
        }
        const uint32_t t0 = __byte_perm(vcol[0], vcol[1], 0x5140);
        const uint32_t t1 = __byte_perm(vcol[2], vcol[3], 0x5140);
        const uint32_t t2 = __byte_perm(vcol[0], vcol[1], 0x7362);
        const uint32_t t3 = __byte_perm(vcol[2], vcol[3], 0x7362);
        *reinterpret_cast<uint32_t*>(&sV[(d0 + 0) * FA2_I8_V_STRIDE + n0]) = __byte_perm(t0, t1, 0x5410);
        *reinterpret_cast<uint32_t*>(&sV[(d0 + 1) * FA2_I8_V_STRIDE + n0]) = __byte_perm(t0, t1, 0x7632);
        *reinterpret_cast<uint32_t*>(&sV[(d0 + 2) * FA2_I8_V_STRIDE + n0]) = __byte_perm(t2, t3, 0x5410);
        *reinterpret_cast<uint32_t*>(&sV[(d0 + 3) * FA2_I8_V_STRIDE + n0]) = __byte_perm(t2, t3, 0x7632);
    }
}

__device__ __forceinline__ void fa2_pack_p_half_i8(
    const float p[4][4],
    const float* __restrict__ sVsc,
    int32_t h_off,
    int32_t g_v,
    int32_t g,
    int32_t t,
    uint32_t& pa0, uint32_t& pa1, uint32_t& pa2, uint32_t& pa3,
    float& sp0, float& sp1
) {
    const int32_t s0 = (g << 2) | ((t & 1) << 1);
    const int32_t s1 = s0 | 1;
    const uint32_t sel = (t < 2) ? 0x5410u : 0x7632u;
    const float* vbase = sVsc + (h_off + 2 * t) * 2 + g_v;
    // Row 0 / Row 1 각각 pw 배열 없이 스칼라 직접 계산해 피크 레지스터 8개 절감 -> spill 0 B!
    {
        float mx = 0.0f;
#pragma unroll
        for (int32_t nt = 0; nt < 4; ++nt) {
            const float v0 = vbase[nt * 16];
            const float v1 = vbase[nt * 16 + 2];
            mx = fmaxf(mx, fmaxf(p[nt][0] * v0, p[nt][1] * v1));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        sp0 = mx * (1.0f / 127.0f);
        const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        const uint32_t u01 = fa2_pack_u7x2(p[0][0] * vbase[0], p[0][1] * vbase[2], inv)
                           | (fa2_pack_u7x2(p[1][0] * vbase[16], p[1][1] * vbase[18], inv) << 16);
        const uint32_t u23 = fa2_pack_u7x2(p[2][0] * vbase[32], p[2][1] * vbase[34], inv)
                           | (fa2_pack_u7x2(p[3][0] * vbase[48], p[3][1] * vbase[50], inv) << 16);
        pa0 = __byte_perm(__shfl_sync(0xffffffffu, u01, s0), __shfl_sync(0xffffffffu, u01, s1), sel);
        pa2 = __byte_perm(__shfl_sync(0xffffffffu, u23, s0), __shfl_sync(0xffffffffu, u23, s1), sel);
    }
    {
        float mx = 0.0f;
#pragma unroll
        for (int32_t nt = 0; nt < 4; ++nt) {
            const float v0 = vbase[nt * 16];
            const float v1 = vbase[nt * 16 + 2];
            mx = fmaxf(mx, fmaxf(p[nt][2] * v0, p[nt][3] * v1));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        sp1 = mx * (1.0f / 127.0f);
        const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        const uint32_t u01 = fa2_pack_u7x2(p[0][2] * vbase[0], p[0][3] * vbase[2], inv)
                           | (fa2_pack_u7x2(p[1][2] * vbase[16], p[1][3] * vbase[18], inv) << 16);
        const uint32_t u23 = fa2_pack_u7x2(p[2][2] * vbase[32], p[2][3] * vbase[34], inv)
                           | (fa2_pack_u7x2(p[3][2] * vbase[48], p[3][3] * vbase[50], inv) << 16);
        pa1 = __byte_perm(__shfl_sync(0xffffffffu, u01, s0), __shfl_sync(0xffffffffu, u01, s1), sel);
        pa3 = __byte_perm(__shfl_sync(0xffffffffu, u23, s0), __shfl_sync(0xffffffffu, u23, s1), sel);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void
flash_attn2_prefill_i8_kernel(
    const float* __restrict__ q,
    float* __restrict__ out,
    const uint8_t* __restrict__ hist0,
    const uint8_t* __restrict__ far,
    const uint8_t* __restrict__ scratch,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t start_pos,
    int32_t committed,
    int32_t ring_cells,
    int32_t near_cells,
    int32_t is_swa,
    int32_t swa_window,
    int32_t cell_bytes
) {
    __shared__ int8_t sK[FA2_I8_BC][FA2_I8_K_STRIDE];        // 8448 B
    __shared__ int8_t sV[FA2_HEAD_DIM][FA2_I8_V_STRIDE];     // 8704 B
    __shared__ uint4 sQ[FA2_I8_WARPS][4][32];                // 16384 B (qreg 전체 16 regs 절감)
    __shared__ float sQsc[FA2_I8_WARPS][16][2];              // 1024 B (qsc 4 regs 절감)
    __shared__ float sML[FA2_I8_WARPS][8][4];                // 1024 B (m0,l0,m1,l1 4 regs 절감)
    __shared__ float sKsc[FA2_I8_BC * 2];                    //  512 B
    __shared__ float sVsc[FA2_I8_BC * 2];                    //  512 B
    __shared__ float sO_tail[FA2_I8_WARPS][3][32][4];        // 12288 B (o[13..15] 12 regs 강제 해방 -> 0 spill!)
    __shared__ int32_t sMeta[6];                             //    24 B (총 48920 B <= 48 KiB, 2블록 97.8 KiB <= 100 KiB)

    if (rows <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        num_q_heads < num_kv_heads || (num_q_heads % num_kv_heads) != 0 ||
        cell_bytes <= 0 || (cell_bytes & 3) != 0 ||
        (is_swa != 0 && swa_window <= 0)) {
        return;
    }
    const int32_t group = num_q_heads / num_kv_heads;
    const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
    if (kv_head < 0 || kv_head >= num_kv_heads) return;
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t g = lane >> 2;
    const int32_t t = lane & 3;
    const int32_t q_head = kv_head * group + static_cast<int32_t>(blockIdx.z) * FA2_I8_WARPS + warp;
    const bool active = q_head < (kv_head + 1) * group && q_head < num_q_heads;
    const int32_t q_row_base = static_cast<int32_t>(blockIdx.x) * FA2_BR;
    if (q_row_base >= rows) return;

    // Q[16x128] 적재: INT8 전체를 sQ(16 KiB)에, 스케일을 sQsc(1 KiB)에 저장해 타일 루프 레지스터 20개 절감!
    {
        const int32_t qr0 = q_row_base + g;
        const int32_t qr1 = qr0 + 8;
        const int64_t qb0 = (static_cast<int64_t>(qr0) * num_q_heads + q_head) * FA2_HEAD_DIM;
        const int64_t qb1 = (static_cast<int64_t>(qr1) * num_q_heads + q_head) * FA2_HEAD_DIM;
        auto f4max = [](float4 v) {
            return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        };
#pragma unroll
        for (int32_t grp = 0; grp < 2; ++grp) {
            const int32_t d_base = grp * 64;
            uint32_t qa0, qa1, qa2, qa3, qb0_p, qb1_p, qb2_p, qb3_p;
            {
                float4 ra = make_float4(0, 0, 0, 0), rb = make_float4(0, 0, 0, 0);
                float4 rc = make_float4(0, 0, 0, 0), rd = make_float4(0, 0, 0, 0);
                if (active && qr0 < rows) {
                    ra = *reinterpret_cast<const float4*>(q + qb0 + d_base + 4 * t);
                    rb = *reinterpret_cast<const float4*>(q + qb0 + d_base + 16 + 4 * t);
                    rc = *reinterpret_cast<const float4*>(q + qb0 + d_base + 32 + 4 * t);
                    rd = *reinterpret_cast<const float4*>(q + qb0 + d_base + 48 + 4 * t);
                }
                float am = fmaxf(fmaxf(f4max(ra), f4max(rb)), fmaxf(f4max(rc), f4max(rd)));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                if (t == 0) sQsc[warp][g][grp] = am * (1.0f / 127.0f);
                qa0 = fa2_pack_s8x4(ra.x, ra.y, ra.z, ra.w, inv);
                qa2 = fa2_pack_s8x4(rb.x, rb.y, rb.z, rb.w, inv);
                qb0_p = fa2_pack_s8x4(rc.x, rc.y, rc.z, rc.w, inv);
                qb2_p = fa2_pack_s8x4(rd.x, rd.y, rd.z, rd.w, inv);
            }
            {
                float4 ra = make_float4(0, 0, 0, 0), rb = make_float4(0, 0, 0, 0);
                float4 rc = make_float4(0, 0, 0, 0), rd = make_float4(0, 0, 0, 0);
                if (active && qr1 < rows) {
                    ra = *reinterpret_cast<const float4*>(q + qb1 + d_base + 4 * t);
                    rb = *reinterpret_cast<const float4*>(q + qb1 + d_base + 16 + 4 * t);
                    rc = *reinterpret_cast<const float4*>(q + qb1 + d_base + 32 + 4 * t);
                    rd = *reinterpret_cast<const float4*>(q + qb1 + d_base + 48 + 4 * t);
                }
                float am = fmaxf(fmaxf(f4max(ra), f4max(rb)), fmaxf(f4max(rc), f4max(rd)));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                if (t == 0) sQsc[warp][g + 8][grp] = am * (1.0f / 127.0f);
                qa1 = fa2_pack_s8x4(ra.x, ra.y, ra.z, ra.w, inv);
                qa3 = fa2_pack_s8x4(rb.x, rb.y, rb.z, rb.w, inv);
                qb1_p = fa2_pack_s8x4(rc.x, rc.y, rc.z, rc.w, inv);
                qb3_p = fa2_pack_s8x4(rd.x, rd.y, rd.z, rd.w, inv);
            }
            sQ[warp][grp * 2 + 0][lane] = make_uint4(qa0, qa1, qa2, qa3);
            sQ[warp][grp * 2 + 1][lane] = make_uint4(qb0_p, qb1_p, qb2_p, qb3_p);
        }
    }

    if (threadIdx.x == 0) {
        const int32_t last_row = (q_row_base + FA2_BR - 1 < rows) ? (q_row_base + FA2_BR - 1) : (rows - 1);
        const int32_t min_qp = start_pos + q_row_base;
        const int32_t max_qp = start_pos + last_row;
        const int32_t avail = committed + rows;
        int32_t khi = (max_qp >= avail) ? (avail - 1) : max_qp;
        int32_t klo = (is_swa != 0) ? max(0, min_qp + 1 - swa_window) : 0;
        sMeta[0] = min_qp;
        sMeta[1] = max_qp;
        sMeta[2] = avail;
        sMeta[3] = klo;
        sMeta[4] = (klo <= khi) ? (klo / FA2_I8_BC) : 0;
        sMeta[5] = (klo <= khi) ? (khi / FA2_I8_BC) : -1;
    }

    float o[13][4];
#pragma unroll
    for (int32_t i = 0; i < 13; ++i) {
        o[i][0] = 0.0f; o[i][1] = 0.0f; o[i][2] = 0.0f; o[i][3] = 0.0f;
    }
    *reinterpret_cast<float4*>(&sO_tail[warp][0][lane][0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    *reinterpret_cast<float4*>(&sO_tail[warp][1][lane][0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    *reinterpret_cast<float4*>(&sO_tail[warp][2][lane][0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t == 0) {
        sML[warp][g][0] = -INFINITY;
        sML[warp][g][1] = 0.0f;
        sML[warp][g][2] = -INFINITY;
        sML[warp][g][3] = 0.0f;
    }
    __syncthreads();

    for (int32_t tile = sMeta[4]; tile <= sMeta[5]; ++tile) {
        const int32_t tile_start = tile * FA2_I8_BC;
        fa2_load_kv_tile_i8(
            hist0, far, scratch, tile_start, kv_head, num_kv_heads,
            committed, rows, is_swa, ring_cells, near_cells, cell_bytes,
            &sK[0][0], &sV[0][0], sKsc, sVsc);
        __syncthreads();

        if (active) {
#pragma unroll 1
            for (int32_t half = 0; half < 2; ++half) {
                const int32_t h_off = half * 32;
                const int32_t h_start = tile_start + h_off;
                if (h_start > sMeta[1]) break;
                float s[4][4];
#pragma unroll
                for (int32_t nt = 0; nt < 4; ++nt) {
                    const int8_t* krow = &sK[h_off + nt * 8 + g][0];
                    int32_t c00 = 0, c01 = 0, c02 = 0, c03 = 0;
                    int32_t c10 = 0, c11 = 0, c12 = 0, c13 = 0;
                    {
                        const uint4 q0 = sQ[warp][0][lane];
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + 4 * t);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + 16 + 4 * t);
                        fa2_mma_m16n8k32_s8(c00, c01, c02, c03, q0.x, q0.y, q0.z, q0.w, b0, b1);
                    }
                    {
                        const uint4 q1 = sQ[warp][1][lane];
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + 32 + 4 * t);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + 48 + 4 * t);
                        fa2_mma_m16n8k32_s8(c00, c01, c02, c03, q1.x, q1.y, q1.z, q1.w, b0, b1);
                    }
                    {
                        const uint4 q2 = sQ[warp][2][lane];
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + 64 + 4 * t);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + 80 + 4 * t);
                        fa2_mma_m16n8k32_s8(c10, c11, c12, c13, q2.x, q2.y, q2.z, q2.w, b0, b1);
                    }
                    {
                        const uint4 q3 = sQ[warp][3][lane];
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + 96 + 4 * t);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + 112 + 4 * t);
                        fa2_mma_m16n8k32_s8(c10, c11, c12, c13, q3.x, q3.y, q3.z, q3.w, b0, b1);
                    }
                    const int32_t kn0 = h_off + nt * 8 + 2 * t;
                    const float ks00 = sKsc[kn0 * 2 + 0], ks01 = sKsc[kn0 * 2 + 1];
                    const float ks10 = sKsc[(kn0 + 1) * 2 + 0], ks11 = sKsc[(kn0 + 1) * 2 + 1];
                    s[nt][0] = static_cast<float>(c00) * (sQsc[warp][g][0] * ks00) + static_cast<float>(c10) * (sQsc[warp][g][1] * ks01);
                    s[nt][1] = static_cast<float>(c01) * (sQsc[warp][g][0] * ks10) + static_cast<float>(c11) * (sQsc[warp][g][1] * ks11);
                    s[nt][2] = static_cast<float>(c02) * (sQsc[warp][g + 8][0] * ks00) + static_cast<float>(c12) * (sQsc[warp][g + 8][1] * ks01);
                    s[nt][3] = static_cast<float>(c03) * (sQsc[warp][g + 8][0] * ks10) + static_cast<float>(c13) * (sQsc[warp][g + 8][1] * ks11);
                }

                const bool full_unmasked = (q_row_base + FA2_BR <= rows)
                    && (h_start >= sMeta[3])
                    && (h_start + 31 <= sMeta[0])
                    && (h_start + 31 < sMeta[2])
                    && (is_swa == 0 || (sMeta[1] - h_start) < swa_window);

                float local_max0 = -INFINITY;
                float local_max1 = -INFINITY;
                if (full_unmasked) {
#pragma unroll
                    for (int32_t nt = 0; nt < 4; ++nt) {
                        local_max0 = fmaxf(local_max0, fmaxf(s[nt][0], s[nt][1]));
                        local_max1 = fmaxf(local_max1, fmaxf(s[nt][2], s[nt][3]));
                    }
                } else {
                    const int32_t pos0 = sMeta[0] + g;
                    const int32_t pos1 = pos0 + 8;
                    const int32_t avail_end = sMeta[2];
                    const bool r0v = (q_row_base + g) < rows;
                    const bool r1v = (q_row_base + g + 8) < rows;
#pragma unroll
                    for (int32_t nt = 0; nt < 4; ++nt) {
                        const int32_t key0 = h_start + nt * 8 + 2 * t;
                        const int32_t key1 = key0 + 1;
                        s[nt][0] = fa2_mask_score(s[nt][0], pos0, key0, avail_end, is_swa, swa_window, r0v);
                        s[nt][1] = fa2_mask_score(s[nt][1], pos0, key1, avail_end, is_swa, swa_window, r0v);
                        s[nt][2] = fa2_mask_score(s[nt][2], pos1, key0, avail_end, is_swa, swa_window, r1v);
                        s[nt][3] = fa2_mask_score(s[nt][3], pos1, key1, avail_end, is_swa, swa_window, r1v);
                        local_max0 = fmaxf(local_max0, fmaxf(s[nt][0], s[nt][1]));
                        local_max1 = fmaxf(local_max1, fmaxf(s[nt][2], s[nt][3]));
                    }
                }
                local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 1));
                local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 2));
                local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 1));
                local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 2));

                const float prev_m0 = sML[warp][g][0];
                const float prev_m1 = sML[warp][g][2];
                const float new_m0 = fmaxf(prev_m0, local_max0);
                const float new_m1 = fmaxf(prev_m1, local_max1);
                const float alpha0 = (prev_m0 == -INFINITY) ? 0.0f : exp2f((prev_m0 - new_m0) * FA2_LOG2E);
                const float alpha1 = (prev_m1 == -INFINITY) ? 0.0f : exp2f((prev_m1 - new_m1) * FA2_LOG2E);

                float sum0 = 0.0f, sum1 = 0.0f;
                const float nm0_l2 = new_m0 * FA2_LOG2E;
                const float nm1_l2 = new_m1 * FA2_LOG2E;
                if (full_unmasked) {
#pragma unroll
                    for (int32_t nt = 0; nt < 4; ++nt) {
                        s[nt][0] = exp2f(s[nt][0] * FA2_LOG2E - nm0_l2);
                        s[nt][1] = exp2f(s[nt][1] * FA2_LOG2E - nm0_l2);
                        s[nt][2] = exp2f(s[nt][2] * FA2_LOG2E - nm1_l2);
                        s[nt][3] = exp2f(s[nt][3] * FA2_LOG2E - nm1_l2);
                        sum0 += s[nt][0] + s[nt][1];
                        sum1 += s[nt][2] + s[nt][3];
                    }
                } else {
#pragma unroll
                    for (int32_t nt = 0; nt < 4; ++nt) {
                        s[nt][0] = (s[nt][0] == -INFINITY) ? 0.0f : exp2f((s[nt][0] - new_m0) * FA2_LOG2E);
                        s[nt][1] = (s[nt][1] == -INFINITY) ? 0.0f : exp2f((s[nt][1] - new_m0) * FA2_LOG2E);
                        s[nt][2] = (s[nt][2] == -INFINITY) ? 0.0f : exp2f((s[nt][2] - new_m1) * FA2_LOG2E);
                        s[nt][3] = (s[nt][3] == -INFINITY) ? 0.0f : exp2f((s[nt][3] - new_m1) * FA2_LOG2E);
                        sum0 += s[nt][0] + s[nt][1];
                        sum1 += s[nt][2] + s[nt][3];
                    }
                }
                sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
                sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
                sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
                sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);

                if (t == 0) {
                    sML[warp][g][1] = sML[warp][g][1] * alpha0 + sum0;
                    sML[warp][g][3] = sML[warp][g][3] * alpha1 + sum1;
                    sML[warp][g][0] = new_m0;
                    sML[warp][g][2] = new_m1;
                }
                __syncwarp();

                const int32_t vk0 = h_off + 4 * t;
#pragma unroll
                for (int32_t i = 0; i < 13; ++i) {
                    o[i][0] *= alpha0; o[i][1] *= alpha0;
                    o[i][2] *= alpha1; o[i][3] *= alpha1;
                }
#pragma unroll
                for (int32_t gv = 0; gv < 2; ++gv) {
                    uint32_t pa0, pa1, pa2, pa3;
                    float sp0, sp1;
                    fa2_pack_p_half_i8(s, sVsc, h_off, gv, g, t, pa0, pa1, pa2, pa3, sp0, sp1);
#pragma unroll
                    for (int32_t j = 0; j < 8; ++j) {
                        const int32_t nt = gv * 8 + j;
                        const int8_t* vrow = &sV[nt * 8 + g][0];
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(vrow + vk0);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(vrow + vk0 + 16);
                        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                        fa2_mma_m16n8k32_s8(d0, d1, d2, d3, pa0, pa1, pa2, pa3, b0, b1);
                        if (nt < 13) {
                            o[nt][0] = fmaf(static_cast<float>(d0), sp0, o[nt][0]);
                            o[nt][1] = fmaf(static_cast<float>(d1), sp0, o[nt][1]);
                            o[nt][2] = fmaf(static_cast<float>(d2), sp1, o[nt][2]);
                            o[nt][3] = fmaf(static_cast<float>(d3), sp1, o[nt][3]);
                        } else {
                            float4 cur = *reinterpret_cast<const float4*>(&sO_tail[warp][nt - 13][lane][0]);
                            cur.x = fmaf(cur.x, alpha0, static_cast<float>(d0) * sp0);
                            cur.y = fmaf(cur.y, alpha0, static_cast<float>(d1) * sp0);
                            cur.z = fmaf(cur.z, alpha1, static_cast<float>(d2) * sp1);
                            cur.w = fmaf(cur.w, alpha1, static_cast<float>(d3) * sp1);
                            *reinterpret_cast<float4*>(&sO_tail[warp][nt - 13][lane][0]) = cur;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (active) {
        const float l0 = sML[warp][g][1];
        const float l1 = sML[warp][g][3];
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const int32_t qr0 = q_row_base + g;
        const int32_t qr1 = qr0 + 8;
        const int64_t ob0 = (static_cast<int64_t>(qr0) * num_q_heads + q_head) * FA2_HEAD_DIM;
        const int64_t ob1 = (static_cast<int64_t>(qr1) * num_q_heads + q_head) * FA2_HEAD_DIM;
#pragma unroll
        for (int32_t nt = 0; nt < 13; ++nt) {
            const int32_t d = nt * 8 + 2 * t;
            if (qr0 < rows) {
                *reinterpret_cast<float2*>(out + ob0 + d) = make_float2(o[nt][0] * inv0, o[nt][1] * inv0);
            }
            if (qr1 < rows) {
                *reinterpret_cast<float2*>(out + ob1 + d) = make_float2(o[nt][2] * inv1, o[nt][3] * inv1);
            }
        }
#pragma unroll
        for (int32_t nt = 13; nt < 16; ++nt) {
            const int32_t d = nt * 8 + 2 * t;
            const float4 cur = *reinterpret_cast<const float4*>(&sO_tail[warp][nt - 13][lane][0]);
            if (qr0 < rows) {
                *reinterpret_cast<float2*>(out + ob0 + d) = make_float2(cur.x * inv0, cur.y * inv0);
            }
            if (qr1 < rows) {
                *reinterpret_cast<float2*>(out + ob1 + d) = make_float2(cur.z * inv1, cur.w * inv1);
            }
        }
    }
}
