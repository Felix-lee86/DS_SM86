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
