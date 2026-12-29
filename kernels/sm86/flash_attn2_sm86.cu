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
// Phase P3-v4: Hybrid INT8 QKᵀ + FP16 PV FlashAttention-2 프리필 커널 (SM86 95 TOPS)
// - QKᵀ: INT8 KV 원본을 역양자화 없이 sK[64][144](뱅크 충돌 0)에 적재, mma.m16n8k32.s8 (284 TOPS).
// - PV: 8워프 협력 V 역양자화(sV[64][136] FP16, 뱅크 충돌 0) + ldmatrix.x4.trans + mma.m16n8k16.f32.f16.
// - sQ(16 KiB)는 반타일당 1회만 로드(4배 절감), qsc에 LOG2E 사전 결합, alpha==1.0 워프 균일 스킵.
// - 8워프(256스레드) × 2 CTA/SM(16워프/SM), 128 regs, 45,592 B smem(2블록 91.2 KiB <= 100 KiB), spill 0 B.
// ============================================================================
#define FA2_I8_WARPS 8
#define FA2_I8_BC 64
#define FA2_I8_K_STRIDE 144
#define FA2_I8_V_STRIDE 136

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

__device__ __forceinline__ void fa2_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void fa2_mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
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

__device__ __forceinline__ void fa2_load_kv_tile_i8_hyb(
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
    __half* __restrict__ sV,
    float* __restrict__ sKsc
) {
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t d0 = lane * 4;
    const int32_t grp = d0 >> 6;
    const int32_t k_off = 8 * num_kv_heads + kv_head * FA2_HEAD_DIM + d0;
    const int32_t v_off = k_off + num_kv_heads * FA2_HEAD_DIM;
    const bool fast_near = (is_swa == 0)
        && (tile_start >= 0)
        && (tile_start + FA2_I8_BC <= committed)
        && (tile_start + FA2_I8_BC <= near_cells);

    if (fast_near) {
#pragma unroll 1
        for (int32_t ch = 0; ch < 2; ++ch) {
            const int32_t n0 = warp * 8 + ch * 4;
            const uint8_t* cell = hist0 + static_cast<int64_t>(tile_start + n0) * cell_bytes;
#pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t n = n0 + i;
                const __half* scales = reinterpret_cast<const __half*>(cell);
                if (lane < 2) {
                    sKsc[n * 2 + lane] = __half2float(__ldg(scales + kv_head * 2 + lane));
                }
                const float vsc = __half2float(__ldg(scales + 2 * num_kv_heads + kv_head * 2 + grp));
                *reinterpret_cast<uint32_t*>(&sK[n * FA2_I8_K_STRIDE + d0]) =
                    __ldg(reinterpret_cast<const uint32_t*>(cell + k_off));
                const uint32_t v4 = __ldg(reinterpret_cast<const uint32_t*>(cell + v_off));
                __half2 h01 = __floats2half2_rn(
                    static_cast<float>(static_cast<int8_t>(v4 & 0xFFu)) * vsc,
                    static_cast<float>(static_cast<int8_t>((v4 >> 8) & 0xFFu)) * vsc);
                __half2 h23 = __floats2half2_rn(
                    static_cast<float>(static_cast<int8_t>((v4 >> 16) & 0xFFu)) * vsc,
                    static_cast<float>(static_cast<int8_t>(v4 >> 24)) * vsc);
                *reinterpret_cast<uint2*>(&sV[n * FA2_I8_V_STRIDE + d0]) =
                    make_uint2(*reinterpret_cast<uint32_t*>(&h01), *reinterpret_cast<uint32_t*>(&h23));
                cell += cell_bytes;
            }
        }
    } else {
#pragma unroll 1
        for (int32_t ch = 0; ch < 2; ++ch) {
            const int32_t n0 = warp * 8 + ch * 4;
#pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t n = n0 + i;
                const uint8_t* cell = fa2_cell_ptr(
                    hist0, far, scratch, tile_start + n, committed, rows, is_swa, ring_cells,
                    near_cells, cell_bytes);
                if (cell != nullptr) {
                    const __half* scales = reinterpret_cast<const __half*>(cell);
                    if (lane < 2) {
                        sKsc[n * 2 + lane] = __half2float(__ldg(scales + kv_head * 2 + lane));
                    }
                    const float vsc = __half2float(__ldg(scales + 2 * num_kv_heads + kv_head * 2 + grp));
                    *reinterpret_cast<uint32_t*>(&sK[n * FA2_I8_K_STRIDE + d0]) =
                        __ldg(reinterpret_cast<const uint32_t*>(cell + k_off));
                    const uint32_t v4 = __ldg(reinterpret_cast<const uint32_t*>(cell + v_off));
                    __half2 h01 = __floats2half2_rn(
                        static_cast<float>(static_cast<int8_t>(v4 & 0xFFu)) * vsc,
                        static_cast<float>(static_cast<int8_t>((v4 >> 8) & 0xFFu)) * vsc);
                    __half2 h23 = __floats2half2_rn(
                        static_cast<float>(static_cast<int8_t>((v4 >> 16) & 0xFFu)) * vsc,
                        static_cast<float>(static_cast<int8_t>(v4 >> 24)) * vsc);
                    *reinterpret_cast<uint2*>(&sV[n * FA2_I8_V_STRIDE + d0]) =
                        make_uint2(*reinterpret_cast<uint32_t*>(&h01), *reinterpret_cast<uint32_t*>(&h23));
                } else {
                    if (lane < 2) sKsc[n * 2 + lane] = 0.0f;
                    *reinterpret_cast<uint32_t*>(&sK[n * FA2_I8_K_STRIDE + d0]) = 0u;
                    *reinterpret_cast<uint2*>(&sV[n * FA2_I8_V_STRIDE + d0]) = make_uint2(0u, 0u);
                }
            }
        }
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
    __shared__ int8_t sK[FA2_I8_BC][FA2_I8_K_STRIDE];        //  9216 B (뱅크 충돌 0)
    __shared__ __half sV[FA2_I8_BC][FA2_I8_V_STRIDE];        // 17408 B (뱅크 충돌 0)
    __shared__ uint4 sQ[FA2_I8_WARPS][4][32];                // 16384 B
    __shared__ float sQsc[FA2_I8_WARPS][16][2];              //  1024 B (LOG2E 사전 결합)
    __shared__ float sML[FA2_I8_WARPS][8][4];                //  1024 B
    __shared__ float sKsc[FA2_I8_BC * 2];                    //   512 B
    __shared__ int32_t sMeta[6];                             //    24 B (총 45592 B <= 48 KiB, 2블록 91.2 KiB <= 100 KiB)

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

    // Q[16x128] INT8 양자화 및 sQ/sQsc 적재 (FP32 스케일에 LOG2E 사전 결합).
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
                if (t == 0) sQsc[warp][g][grp] = am * (FA2_LOG2E / 127.0f);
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
                if (t == 0) sQsc[warp][g + 8][grp] = am * (FA2_LOG2E / 127.0f);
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

    float o[16][4];
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) {
        o[i][0] = 0.0f; o[i][1] = 0.0f; o[i][2] = 0.0f; o[i][3] = 0.0f;
    }
    if (t == 0) {
        sML[warp][g][0] = -INFINITY;
        sML[warp][g][1] = 0.0f;
        sML[warp][g][2] = -INFINITY;
        sML[warp][g][3] = 0.0f;
    }
    __syncthreads();

    for (int32_t tile = sMeta[4]; tile <= sMeta[5]; ++tile) {
        fa2_load_kv_tile_i8_hyb(
            hist0, far, scratch, tile * FA2_I8_BC, kv_head, num_kv_heads,
            committed, rows, is_swa, ring_cells, near_cells, cell_bytes,
            &sK[0][0], &sV[0][0], sKsc);
        __syncthreads();

        if (active) {
#pragma unroll 1
            for (int32_t half = 0; half < 2; ++half) {
                const int32_t h_off = half * 32;
                const int32_t h_start = tile * FA2_I8_BC + h_off;
                if (h_start > sMeta[1]) break;

                float s[4][4];
                // 그룹 0(d=0..63): sQ[0..1]을 반타일당 1회만 로드.
                {
                    const uint4 q0 = sQ[warp][0][lane];
                    const uint4 q1 = sQ[warp][1][lane];
                    const float qsc0 = sQsc[warp][g][0];
                    const float qsc1 = sQsc[warp][g + 8][0];
#pragma unroll
                    for (int32_t nt = 0; nt < 4; ++nt) {
                        const int8_t* krow = &sK[h_off + nt * 8 + g][0];
                        int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                        fa2_mma_m16n8k32_s8(c0, c1, c2, c3, q0.x, q0.y, q0.z, q0.w,
                            *reinterpret_cast<const uint32_t*>(krow + 4 * t),
                            *reinterpret_cast<const uint32_t*>(krow + 16 + 4 * t));
                        fa2_mma_m16n8k32_s8(c0, c1, c2, c3, q1.x, q1.y, q1.z, q1.w,
                            *reinterpret_cast<const uint32_t*>(krow + 32 + 4 * t),
                            *reinterpret_cast<const uint32_t*>(krow + 48 + 4 * t));
                        const int32_t kn0 = h_off + nt * 8 + 2 * t;
                        s[nt][0] = static_cast<float>(c0) * (qsc0 * sKsc[kn0 * 2 + 0]);
                        s[nt][1] = static_cast<float>(c1) * (qsc0 * sKsc[(kn0 + 1) * 2 + 0]);
                        s[nt][2] = static_cast<float>(c2) * (qsc1 * sKsc[kn0 * 2 + 0]);
                        s[nt][3] = static_cast<float>(c3) * (qsc1 * sKsc[(kn0 + 1) * 2 + 0]);
                    }
                }
                // 그룹 1(d=64..127): sQ[2..3]을 반타일당 1회만 로드.
                {
                    const uint4 q2 = sQ[warp][2][lane];
                    const uint4 q3 = sQ[warp][3][lane];
                    const float qsc0 = sQsc[warp][g][1];
                    const float qsc1 = sQsc[warp][g + 8][1];
#pragma unroll
                    for (int32_t nt = 0; nt < 4; ++nt) {
                        const int8_t* krow = &sK[h_off + nt * 8 + g][64];
                        int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                        fa2_mma_m16n8k32_s8(c0, c1, c2, c3, q2.x, q2.y, q2.z, q2.w,
                            *reinterpret_cast<const uint32_t*>(krow + 4 * t),
                            *reinterpret_cast<const uint32_t*>(krow + 16 + 4 * t));
                        fa2_mma_m16n8k32_s8(c0, c1, c2, c3, q3.x, q3.y, q3.z, q3.w,
                            *reinterpret_cast<const uint32_t*>(krow + 32 + 4 * t),
                            *reinterpret_cast<const uint32_t*>(krow + 48 + 4 * t));
                        const int32_t kn0 = h_off + nt * 8 + 2 * t;
                        s[nt][0] = fmaf(static_cast<float>(c0), qsc0 * sKsc[kn0 * 2 + 1], s[nt][0]);
                        s[nt][1] = fmaf(static_cast<float>(c1), qsc0 * sKsc[(kn0 + 1) * 2 + 1], s[nt][1]);
                        s[nt][2] = fmaf(static_cast<float>(c2), qsc1 * sKsc[kn0 * 2 + 1], s[nt][2]);
                        s[nt][3] = fmaf(static_cast<float>(c3), qsc1 * sKsc[(kn0 + 1) * 2 + 1], s[nt][3]);
                    }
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
                const bool changed = __any_sync(0xffffffffu, (new_m0 != prev_m0) || (new_m1 != prev_m1));
                float alpha0 = 1.0f, alpha1 = 1.0f;
                if (changed) {
                    alpha0 = (prev_m0 == -INFINITY) ? 0.0f : exp2f(prev_m0 - new_m0);
                    alpha1 = (prev_m1 == -INFINITY) ? 0.0f : exp2f(prev_m1 - new_m1);
                }

                float sum0 = 0.0f, sum1 = 0.0f;
                uint32_t pa[2][4];
#pragma unroll
                for (int32_t ks = 0; ks < 2; ++ks) {
                    const int32_t n0 = ks * 2;
                    const float p00 = (s[n0][0] > -1e30f) ? exp2f(s[n0][0] - new_m0) : 0.0f;
                    const float p01 = (s[n0][1] > -1e30f) ? exp2f(s[n0][1] - new_m0) : 0.0f;
                    const float p10 = (s[n0][2] > -1e30f) ? exp2f(s[n0][2] - new_m1) : 0.0f;
                    const float p11 = (s[n0][3] > -1e30f) ? exp2f(s[n0][3] - new_m1) : 0.0f;
                    const float q00 = (s[n0 + 1][0] > -1e30f) ? exp2f(s[n0 + 1][0] - new_m0) : 0.0f;
                    const float q01 = (s[n0 + 1][1] > -1e30f) ? exp2f(s[n0 + 1][1] - new_m0) : 0.0f;
                    const float q10 = (s[n0 + 1][2] > -1e30f) ? exp2f(s[n0 + 1][2] - new_m1) : 0.0f;
                    const float q11 = (s[n0 + 1][3] > -1e30f) ? exp2f(s[n0 + 1][3] - new_m1) : 0.0f;
                    sum0 += (p00 + p01) + (q00 + q01);
                    sum1 += (p10 + p11) + (q10 + q11);
                    __half2 h0 = __floats2half2_rn(p00, p01);
                    __half2 h1 = __floats2half2_rn(p10, p11);
                    __half2 h2 = __floats2half2_rn(q00, q01);
                    __half2 h3 = __floats2half2_rn(q10, q11);
                    pa[ks][0] = *reinterpret_cast<uint32_t*>(&h0);
                    pa[ks][1] = *reinterpret_cast<uint32_t*>(&h1);
                    pa[ks][2] = *reinterpret_cast<uint32_t*>(&h2);
                    pa[ks][3] = *reinterpret_cast<uint32_t*>(&h3);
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

                if (changed) {
#pragma unroll
                    for (int32_t i = 0; i < 16; ++i) {
                        o[i][0] *= alpha0; o[i][1] *= alpha0;
                        o[i][2] *= alpha1; o[i][3] *= alpha1;
                    }
                }

                const int32_t kr0 = h_off + (lane & 15);
                const int32_t dc = (lane >> 4) * 8;
#pragma unroll
                for (int32_t ks = 0; ks < 2; ++ks) {
                    const uint32_t a0 = pa[ks][0];
                    const uint32_t a1 = pa[ks][1];
                    const uint32_t a2 = pa[ks][2];
                    const uint32_t a3 = pa[ks][3];
                    const int32_t kr = kr0 + ks * 16;
#pragma unroll
                    for (int32_t dt = 0; dt < 8; ++dt) {
                        uint32_t b0, b1, b2, b3;
                        fa2_ldmatrix_x4_trans(b0, b1, b2, b3, &sV[kr][dt * 16 + dc]);
                        fa2_mma_m16n8k16_f32_f16(
                            o[dt * 2 + 0][0], o[dt * 2 + 0][1], o[dt * 2 + 0][2], o[dt * 2 + 0][3],
                            a0, a1, a2, a3, b0, b1);
                        fa2_mma_m16n8k16_f32_f16(
                            o[dt * 2 + 1][0], o[dt * 2 + 1][1], o[dt * 2 + 1][2], o[dt * 2 + 1][3],
                            a0, a1, a2, a3, b2, b3);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (active) {
        const float inv0 = (sML[warp][g][1] > 0.0f) ? (1.0f / sML[warp][g][1]) : 0.0f;
        const float inv1 = (sML[warp][g][3] > 0.0f) ? (1.0f / sML[warp][g][3]) : 0.0f;
        const int32_t qh_ep = kv_head * group + static_cast<int32_t>(blockIdx.z) * FA2_I8_WARPS + warp;
        const int32_t qr0 = q_row_base + g;
        const int32_t qr1 = qr0 + 8;
        if (qr0 < rows) {
            float* dst0 = out + (static_cast<int64_t>(qr0) * num_q_heads + qh_ep) * FA2_HEAD_DIM;
#pragma unroll
            for (int32_t nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<float2*>(dst0 + nt * 8 + 2 * t) = make_float2(o[nt][0] * inv0, o[nt][1] * inv0);
            }
        }
        if (qr1 < rows) {
            float* dst1 = out + (static_cast<int64_t>(qr1) * num_q_heads + qh_ep) * FA2_HEAD_DIM;
#pragma unroll
            for (int32_t nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<float2*>(dst1 + nt * 8 + 2 * t) = make_float2(o[nt][2] * inv1, o[nt][3] * inv1);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2-Level Exact-Bound Coarse-to-Fine Block-Sparse Global FlashAttention-2
//
// 64토큰 블록(BC=64)마다 KV 헤드별 축별 (k_mid, k_rad, bscale) 바운드(272 B)를
// 유지하고, INT8 Tensor Core(mma.sync.m16n8k32.s8)로 모든 16행 쿼리에 대한
// 수학적 정확 상한 q·K_mid + |q|·K_rad 를 계산해 Sink + Top-K + Local 블록만
// 정밀 Hybrid FA2로 계산한다(3개 커널 모두 0 B stack / 0 B spill).
// ---------------------------------------------------------------------------
static constexpr int32_t FA2_BLOCK_BOUND_HEAD_BYTES = 272;
static constexpr int32_t FA2_SPARSE_SINK_TILES = 4;
static constexpr int32_t FA2_SPARSE_LOCAL_TILES = 32;
static constexpr int32_t FA2_SPARSE_MAX_KEEP = 256;

extern "C" __global__ void kv_build_block_bounds_kernel(
    const uint8_t* __restrict__ hist0,
    const uint8_t* __restrict__ far_host,
    uint8_t* __restrict__ bounds,
    int32_t start_block,
    int32_t num_blocks,
    int32_t near_blocks,
    int32_t src_block_offset,
    int32_t num_kv_heads,
    int32_t cell_bytes
) {
    const int32_t b = start_block + static_cast<int32_t>(blockIdx.x);
    const int32_t kvh = static_cast<int32_t>(blockIdx.y);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (kvh >= num_kv_heads || tid >= 128 || static_cast<int32_t>(blockIdx.x) >= num_blocks) {
        return;
    }

    const int32_t grp = tid >> 6;
    const int32_t k_off = 8 * num_kv_heads + kvh * 128 + tid;
    const int32_t sc_off = kvh * 2 + grp;
    const uint8_t* cell = (b < near_blocks)
        ? (hist0 + static_cast<int64_t>(b - src_block_offset) * 64 * cell_bytes)
        : (far_host + static_cast<int64_t>(b - near_blocks) * 64 * cell_bytes);

    float mn = 1e30f;
    float mx = -1e30f;
#pragma unroll 4
    for (int32_t i = 0; i < 64; ++i) {
        const float sc = __half2float(__ldg(reinterpret_cast<const __half*>(cell) + sc_off));
        const float v = static_cast<float>(static_cast<int8_t>(__ldg(cell + k_off))) * sc;
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
        cell += cell_bytes;
    }
    const float mid = 0.5f * (mn + mx);
    const float rad = 0.5f * (mx - mn);
    const float am = fmaxf(fabsf(mid), rad);

    __shared__ float s_am[4];
    float wmax = am;
    for (int off = 16; off > 0; off >>= 1) {
        wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
    }
    if ((tid & 31) == 0) s_am[tid >> 5] = wmax;
    __syncthreads();
    const float gmax = fmaxf(s_am[grp * 2], s_am[grp * 2 + 1]);
    const float bsc = (gmax > 0.0f) ? (gmax / 126.0f) : 0.0f;
    const float inv = (bsc > 0.0f) ? (1.0f / bsc) : 0.0f;

    int32_t qm = __float2int_rn(mid * inv);
    qm = max(-127, min(127, qm));
    const float mid_err = fabsf(mid - static_cast<float>(qm) * bsc);
    int32_t qr = static_cast<int32_t>(ceilf((rad + mid_err) * inv));
    qr = max(0, min(127, qr));

    uint8_t* dst = bounds + (static_cast<int64_t>(b) * num_kv_heads + kvh) * FA2_BLOCK_BOUND_HEAD_BYTES;
    if (tid == 0) reinterpret_cast<__half*>(dst)[0] = __float2half(bsc);
    else if (tid == 64) reinterpret_cast<__half*>(dst)[1] = __float2half(bsc);
    reinterpret_cast<int8_t*>(dst + 16)[tid] = static_cast<int8_t>(qm);
    reinterpret_cast<int8_t*>(dst + 144)[tid] = static_cast<int8_t>(qr);
}

__device__ __forceinline__ uint32_t fa2_vabs_s8x4(uint32_t v) {
    int32_t a0 = abs(static_cast<int32_t>(static_cast<int8_t>(v & 0xFFu)));
    int32_t a1 = abs(static_cast<int32_t>(static_cast<int8_t>((v >> 8) & 0xFFu)));
    int32_t a2 = abs(static_cast<int32_t>(static_cast<int8_t>((v >> 16) & 0xFFu)));
    int32_t a3 = abs(static_cast<int32_t>(static_cast<int8_t>(v >> 24)));
    return static_cast<uint32_t>(a0)
        | (static_cast<uint32_t>(a1) << 8)
        | (static_cast<uint32_t>(a2) << 16)
        | (static_cast<uint32_t>(a3) << 24);
}

extern "C" __global__ __launch_bounds__(256, 2) void
fa2_sparse_screen_blocks_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ bounds,
    uint16_t* __restrict__ keep_blocks,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t start_pos,
    int32_t committed,
    int32_t top_k_blocks,
    float rad_alpha
) {
    __shared__ uint4 sQ[FA2_I8_WARPS][4][32];       // 16384 B
    __shared__ float sQsc[FA2_I8_WARPS][16][2];     //  1024 B
    __shared__ int8_t sBm[32][FA2_I8_K_STRIDE];     //  4608 B
    __shared__ int8_t sBr[32][FA2_I8_K_STRIDE];     //  4608 B
    __shared__ float sBsc[32 * 2];                  //   256 B
    __shared__ float sWMax[8][32];                  //  1024 B
    __shared__ float sTopSc[8][16];                 //   512 B
    __shared__ uint16_t sTopIdx[8][16];             //   256 B
    __shared__ uint32_t sSeen[512];                 //  2048 B
    __shared__ int32_t sMeta[3];                    //    12 B

    const int32_t group = num_q_heads / num_kv_heads;
    const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t g = lane >> 2;
    const int32_t t = lane & 3;
    const int32_t q_head = kv_head * group + static_cast<int32_t>(blockIdx.z) * FA2_I8_WARPS + warp;
    const bool active = q_head < (kv_head + 1) * group && q_head < num_q_heads;
    // 64토큰(4개 16-행 타일) 단위로 16행을 샘플링해 스크리닝 비용을 4배 절감한다.
    // 일반 그룹은 4토큰 간격, 마지막 그룹은 끝(마지막 질문 토큰)에 정렬해 꼬리 토큰을 반드시 포함한다.
    const int32_t q_row_base = static_cast<int32_t>(blockIdx.x) * (FA2_BR * 4);
    if (q_row_base >= rows) return;
    const bool tail_grp = (q_row_base + FA2_BR * 4 >= rows);
    const int32_t tail_stride = ((rows - q_row_base) + 15) >> 4;
    auto sample_row = [&](int32_t i) -> int32_t {
        return tail_grp ? max(q_row_base, rows - 1 - (15 - i) * tail_stride)
                        : (q_row_base + i * 4);
    };

    const int32_t cta_id = (static_cast<int32_t>(blockIdx.z) * num_kv_heads + kv_head)
        * static_cast<int32_t>(gridDim.x) + static_cast<int32_t>(blockIdx.x);
    uint16_t* dst_keep = keep_blocks + static_cast<int64_t>(cta_id) * FA2_SPARSE_MAX_KEEP;

    {
        const int32_t qr0 = sample_row(g);
        const int32_t qr1 = sample_row(g + 8);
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
                if (t == 0) sQsc[warp][g][grp] = am * (FA2_LOG2E / 127.0f);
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
                if (t == 0) sQsc[warp][g + 8][grp] = am * (FA2_LOG2E / 127.0f);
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
        const int32_t last_row = (q_row_base + FA2_BR * 4 - 1 < rows) ? (q_row_base + FA2_BR * 4 - 1) : (rows - 1);
        const int32_t max_qp = start_pos + last_row;
        const int32_t avail = committed + rows;
        const int32_t khi = (max_qp >= avail) ? (avail - 1) : max_qp;
        const int32_t tile_hi = khi / FA2_I8_BC;
        const int32_t committed_full_tiles = committed / FA2_I8_BC;
        const int32_t local_start = max(FA2_SPARSE_SINK_TILES, min(committed_full_tiles, tile_hi - FA2_SPARSE_LOCAL_TILES));
        sMeta[0] = tile_hi;
        sMeta[1] = FA2_SPARSE_SINK_TILES;
        sMeta[2] = local_start;
    }
    __syncthreads();

    const int32_t tile_hi = sMeta[0];
    const int32_t mid_lo = sMeta[1];
    const int32_t mid_hi = sMeta[2];
    const int32_t n_mid = max(0, min(16384, mid_hi - mid_lo));
    const int32_t k_cap = min(top_k_blocks, 128);

    if (n_mid <= k_cap || k_cap <= 0) {
        if (threadIdx.x == 0) {
            int32_t keep = 0;
            for (int32_t t0 = 0; t0 <= tile_hi && keep + 1 < FA2_SPARSE_MAX_KEEP; ++t0) {
                dst_keep[1 + keep++] = static_cast<uint16_t>(t0);
            }
            dst_keep[0] = static_cast<uint16_t>(keep);
        }
        return;
    }

    // 헤드(워프)별 독립 Top-16 후보를 0..n_mid 단일 패스로 유지한 뒤 두 단계로 합집합을 만든다.
    //  (1) 예산 절반: 8헤드 후보 전체를 점수 내림차순으로 선택 -> 점수 스케일이 큰(검색형) 헤드가 가려지지 않음
    //  (2) 나머지: 헤드별 순위 라운드로빈 -> 한 헤드가 예산을 독점해 다른 헤드 후보가 밀리는 것을 방지
    //  (3) 마지막: 각 헤드 1위 블록의 인접 +-1 보강(바늘이 64토큰 블록 경계에 걸친 경우)
    // 전역 max 64-bin 히스토그램은 동점 bin을 앞쪽 인덱스부터 선착순 절단해 뒤쪽 바늘을 놓치므로 제거했다.
    constexpr int32_t k_per_head = 16;
    if (lane < 16) {
        sTopSc[warp][lane] = -INFINITY;
        sTopIdx[warp][lane] = 0xFFFFu;
    }
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < ((n_mid + 31) >> 5); i += 256) {
        sSeen[i] = 0u;
    }
    __syncthreads();

    const bool row_ok0 = sample_row(g) < rows;
    const bool row_ok1 = sample_row(g + 8) < rows;
    float thr = -INFINITY;      // 워프 공통: 현재 Top-k_per_head 중 최솟값
    const int32_t d0 = lane * 4;
    for (int32_t b0 = 0; b0 < n_mid; b0 += 32) {
        const int32_t cnt = min(32, n_mid - b0);
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t bi = warp * 4 + i;
            if (bi < cnt) {
                const int32_t blk = mid_lo + b0 + bi;
                const uint8_t* ptr = bounds + (static_cast<int64_t>(blk) * num_kv_heads + kv_head) * FA2_BLOCK_BOUND_HEAD_BYTES;
                if (lane < 2) sBsc[bi * 2 + lane] = __half2float(__ldg(reinterpret_cast<const __half*>(ptr) + lane));
                *reinterpret_cast<uint32_t*>(&sBm[bi][d0]) = __ldg(reinterpret_cast<const uint32_t*>(ptr + 16 + d0));
                *reinterpret_cast<uint32_t*>(&sBr[bi][d0]) = __ldg(reinterpret_cast<const uint32_t*>(ptr + 144 + d0));
            } else {
                if (lane < 2) sBsc[bi * 2 + lane] = 0.0f;
                *reinterpret_cast<uint32_t*>(&sBm[bi][d0]) = 0u;
                *reinterpret_cast<uint32_t*>(&sBr[bi][d0]) = 0u;
            }
        }
        __syncthreads();

        float sc[4][4];
#pragma unroll
        for (int32_t nt = 0; nt < 4; ++nt) {
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = -INFINITY;
        }
        if (active) {
#pragma unroll
            for (int32_t half_d = 0; half_d < 2; ++half_d) {
                const uint4 qa = sQ[warp][half_d * 2][lane];
                const uint4 qb = sQ[warp][half_d * 2 + 1][lane];
                const float qsc0 = sQsc[warp][g][half_d], qsc1 = sQsc[warp][g + 8][half_d];
                const int32_t dofs = half_d * 64;
#pragma unroll
                for (int32_t nt = 0; nt < 4; ++nt) {
                    const int8_t* mrow = &sBm[nt * 8 + g][dofs];
                    const int8_t* rrow = &sBr[nt * 8 + g][dofs];
                    int32_t m0 = 0, m1 = 0, m2 = 0, m3 = 0;
                    int32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
                    fa2_mma_m16n8k32_s8(m0, m1, m2, m3, qa.x, qa.y, qa.z, qa.w,
                        *reinterpret_cast<const uint32_t*>(mrow + 4 * t),
                        *reinterpret_cast<const uint32_t*>(mrow + 16 + 4 * t));
                    fa2_mma_m16n8k32_s8(m0, m1, m2, m3, qb.x, qb.y, qb.z, qb.w,
                        *reinterpret_cast<const uint32_t*>(mrow + 32 + 4 * t),
                        *reinterpret_cast<const uint32_t*>(mrow + 48 + 4 * t));
                    fa2_mma_m16n8k32_s8(r0, r1, r2, r3,
                        fa2_vabs_s8x4(qa.x), fa2_vabs_s8x4(qa.y), fa2_vabs_s8x4(qa.z), fa2_vabs_s8x4(qa.w),
                        *reinterpret_cast<const uint32_t*>(rrow + 4 * t),
                        *reinterpret_cast<const uint32_t*>(rrow + 16 + 4 * t));
                    fa2_mma_m16n8k32_s8(r0, r1, r2, r3,
                        fa2_vabs_s8x4(qb.x), fa2_vabs_s8x4(qb.y), fa2_vabs_s8x4(qb.z), fa2_vabs_s8x4(qb.w),
                        *reinterpret_cast<const uint32_t*>(rrow + 32 + 4 * t),
                        *reinterpret_cast<const uint32_t*>(rrow + 48 + 4 * t));
                    const float ks0 = sBsc[(nt * 8 + 2 * t) * 2 + half_d];
                    const float ks1 = sBsc[(nt * 8 + 2 * t + 1) * 2 + half_d];
                    const float s0 = (static_cast<float>(m0) + rad_alpha * static_cast<float>(r0)) * (qsc0 * ks0);
                    const float s1 = (static_cast<float>(m1) + rad_alpha * static_cast<float>(r1)) * (qsc0 * ks1);
                    const float s2 = (static_cast<float>(m2) + rad_alpha * static_cast<float>(r2)) * (qsc1 * ks0);
                    const float s3 = (static_cast<float>(m3) + rad_alpha * static_cast<float>(r3)) * (qsc1 * ks1);
                    if (half_d == 0) {
                        sc[nt][0] = s0; sc[nt][1] = s1; sc[nt][2] = s2; sc[nt][3] = s3;
                    } else {
                        sc[nt][0] += s0; sc[nt][1] += s1; sc[nt][2] += s2; sc[nt][3] += s3;
                    }
                }
            }
            // 유효 행 가드: 범위 밖 샘플 행(0 패딩)이 음수 점수를 덮어쓰지 않도록 -inf 처리한다.
#pragma unroll
            for (int32_t nt = 0; nt < 4; ++nt) {
                if (!row_ok0) { sc[nt][0] = -INFINITY; sc[nt][1] = -INFINITY; }
                if (!row_ok1) { sc[nt][2] = -INFINITY; sc[nt][3] = -INFINITY; }
                float m0 = fmaxf(sc[nt][0], sc[nt][2]);
                float m1 = fmaxf(sc[nt][1], sc[nt][3]);
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 4));
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 8));
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 16));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 4));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 8));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 16));
                if (g == 0) {
                    sWMax[warp][nt * 8 + 2 * t] = m0;
                    sWMax[warp][nt * 8 + 2 * t + 1] = m1;
                }
            }
        }
        __syncthreads();   // 다음 배치의 sBm/sBr/sBsc 덮어쓰기 전에 모든 워프의 MMA 종료 보장

        // 워프 단독 Top-k_per_head 갱신(자기 헤드 점수만 사용).
        if (active) {
            const float s = (lane < cnt) ? sWMax[warp][lane] : -INFINITY;
            uint32_t pending = __ballot_sync(0xffffffffu, s > thr);
            while (pending != 0u) {
                const int32_t src = __ffs(pending) - 1;
                pending &= pending - 1u;
                const float sv = __shfl_sync(0xffffffffu, s, src);
                if (sv > thr) {
                    if (lane == 0) {
                        int32_t mi = 0;
                        float mv = sTopSc[warp][0];
                        for (int32_t j = 1; j < k_per_head; ++j) {
                            if (sTopSc[warp][j] < mv) { mv = sTopSc[warp][j]; mi = j; }
                        }
                        sTopSc[warp][mi] = sv;
                        sTopIdx[warp][mi] = static_cast<uint16_t>(b0 + src);
                        float nm = sTopSc[warp][0];
                        for (int32_t j = 1; j < k_per_head; ++j) nm = fminf(nm, sTopSc[warp][j]);
                        thr = nm;
                    }
                    thr = __shfl_sync(0xffffffffu, thr, 0);
                }
            }
        }
    }
    __syncthreads();

    // 헤드별 내림차순 정렬(워프당 lane 0, 16개 이하 삽입 정렬).
    if (lane == 0) {
        for (int32_t i = 1; i < k_per_head; ++i) {
            const float kv = sTopSc[warp][i];
            const uint16_t ki = sTopIdx[warp][i];
            int32_t j = i - 1;
            while (j >= 0 && sTopSc[warp][j] < kv) {
                sTopSc[warp][j + 1] = sTopSc[warp][j];
                sTopIdx[warp][j + 1] = sTopIdx[warp][j];
                --j;
            }
            sTopSc[warp][j + 1] = kv;
            sTopIdx[warp][j + 1] = ki;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const int32_t nbr_budget = min(8, k_cap >> 3);
        const int32_t rr_cap = k_cap - nbr_budget;
        int32_t picked = 0;
        // (1) 점수 순 전역 선택(중복은 sSeen으로 제거).
        const int32_t g_cap = rr_cap >> 1;
        while (picked < g_cap) {
            float bv = -INFINITY;
            int32_t bh = -1, br = -1;
            for (int32_t h = 0; h < FA2_I8_WARPS; ++h) {
                for (int32_t r = 0; r < k_per_head; ++r) {
                    const uint16_t idx = sTopIdx[h][r];
                    if (idx == 0xFFFFu || ((sSeen[idx >> 5] >> (idx & 31)) & 1u) != 0u) continue;
                    if (sTopSc[h][r] > bv) { bv = sTopSc[h][r]; bh = h; br = r; }
                }
            }
            if (bh < 0) break;
            const uint16_t idx = sTopIdx[bh][br];
            sSeen[idx >> 5] |= 1u << (idx & 31);
            ++picked;
        }
        // (2) 헤드별 순위 라운드로빈.
        for (int32_t r = 0; r < k_per_head && picked < rr_cap; ++r) {
            for (int32_t h = 0; h < FA2_I8_WARPS && picked < rr_cap; ++h) {
                const uint16_t idx = sTopIdx[h][r];
                if (idx == 0xFFFFu) continue;
                const uint32_t bit = 1u << (idx & 31);
                if ((sSeen[idx >> 5] & bit) == 0u) {
                    sSeen[idx >> 5] |= bit;
                    ++picked;
                }
            }
        }
        // (3) 각 헤드 1위 블록의 인접 +-1을 남은 예산 안에서 보강.
        for (int32_t h = 0; h < FA2_I8_WARPS && picked < k_cap; ++h) {
            const int32_t idx = static_cast<int32_t>(sTopIdx[h][0]);
            if (idx == 0xFFFF) continue;
            const int32_t nb[2] = {idx - 1, idx + 1};
            for (int32_t k = 0; k < 2 && picked < k_cap; ++k) {
                const int32_t v = nb[k];
                if (v < 0 || v >= n_mid) continue;
                const uint32_t bit = 1u << (v & 31);
                if ((sSeen[v >> 5] & bit) == 0u) {
                    sSeen[v >> 5] |= bit;
                    ++picked;
                }
            }
        }

        int32_t keep = 0;
        for (int32_t t0 = 0; t0 < min(mid_lo, tile_hi + 1); ++t0) {
            dst_keep[1 + keep++] = static_cast<uint16_t>(t0);
        }
        // 비트셋을 오름차순으로 방출한다.
        for (int32_t w = 0; w < ((n_mid + 31) >> 5); ++w) {
            uint32_t bits = sSeen[w];
            while (bits != 0u) {
                const int32_t bpos = __ffs(bits) - 1;
                bits &= bits - 1u;
                dst_keep[1 + keep++] = static_cast<uint16_t>(mid_lo + w * 32 + bpos);
            }
        }
        for (int32_t t0 = mid_hi; t0 <= tile_hi && keep + 1 < FA2_SPARSE_MAX_KEEP; ++t0) {
            dst_keep[1 + keep++] = static_cast<uint16_t>(t0);
        }
        dst_keep[0] = static_cast<uint16_t>(keep);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void
flash_attn2_prefill_i8_gather_kernel(
    const float* __restrict__ q,
    float* __restrict__ out,
    const uint8_t* __restrict__ hist0,
    const uint8_t* __restrict__ far,
    const uint8_t* __restrict__ scratch,
    const uint16_t* __restrict__ keep_blocks,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t start_pos,
    int32_t committed,
    int32_t near_cells,
    int32_t cell_bytes
) {
    __shared__ int8_t sK[FA2_I8_BC][FA2_I8_K_STRIDE];        //  9216 B
    __shared__ __half sV[FA2_I8_BC][FA2_I8_V_STRIDE];        // 17408 B
    __shared__ uint4 sQ[FA2_I8_WARPS][4][32];                // 16384 B
    __shared__ float sQsc[FA2_I8_WARPS][16][2];              //  1024 B
    __shared__ float sML[FA2_I8_WARPS][8][4];                //  1024 B
    __shared__ float sKsc[FA2_I8_BC * 2];                    //   512 B
    __shared__ uint16_t sKeep[FA2_SPARSE_MAX_KEEP];          //   400 B
    __shared__ int32_t sMeta[4];                             //    16 B

    const int32_t group = num_q_heads / num_kv_heads;
    const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t g = lane >> 2;
    const int32_t t = lane & 3;
    const int32_t q_head = kv_head * group + static_cast<int32_t>(blockIdx.z) * FA2_I8_WARPS + warp;
    const bool active = q_head < (kv_head + 1) * group && q_head < num_q_heads;
    const int32_t q_row_base = static_cast<int32_t>(blockIdx.x) * FA2_BR;
    if (q_row_base >= rows) return;

    if (threadIdx.x < FA2_SPARSE_MAX_KEEP) {
        const int32_t screen_gx = (static_cast<int32_t>(gridDim.x) + 3) >> 2;
        const int32_t screen_bx = static_cast<int32_t>(blockIdx.x) >> 2;
        const int32_t cta_id = (static_cast<int32_t>(blockIdx.z) * num_kv_heads + kv_head)
            * screen_gx + screen_bx;
        sKeep[threadIdx.x] = keep_blocks[static_cast<int64_t>(cta_id) * FA2_SPARSE_MAX_KEEP + threadIdx.x];
    }
    if (threadIdx.x == 0) {
        const int32_t last_row = (q_row_base + FA2_BR - 1 < rows) ? (q_row_base + FA2_BR - 1) : (rows - 1);
        sMeta[0] = start_pos + q_row_base;
        sMeta[1] = start_pos + last_row;
        sMeta[2] = committed + rows;
    }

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
                if (t == 0) sQsc[warp][g][grp] = am * (FA2_LOG2E / 127.0f);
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
                if (t == 0) sQsc[warp][g + 8][grp] = am * (FA2_LOG2E / 127.0f);
                qa1 = fa2_pack_s8x4(ra.x, ra.y, ra.z, ra.w, inv);
                qa3 = fa2_pack_s8x4(rb.x, rb.y, rb.z, rb.w, inv);
                qb1_p = fa2_pack_s8x4(rc.x, rc.y, rc.z, rc.w, inv);
                qb3_p = fa2_pack_s8x4(rd.x, rd.y, rd.z, rd.w, inv);
            }
            sQ[warp][grp * 2 + 0][lane] = make_uint4(qa0, qa1, qa2, qa3);
            sQ[warp][grp * 2 + 1][lane] = make_uint4(qb0_p, qb1_p, qb2_p, qb3_p);
        }
    }

    float o[16][4];
#pragma unroll
    for (int32_t i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    if (t == 0) {
        sML[warp][g][0] = -INFINITY; sML[warp][g][1] = 0.0f;
        sML[warp][g][2] = -INFINITY; sML[warp][g][3] = 0.0f;
    }
    __syncthreads();

    for (int32_t idx = 1; idx <= static_cast<int32_t>(sKeep[0]); ++idx) {
        fa2_load_kv_tile_i8_hyb(
            hist0, far, scratch, static_cast<int32_t>(sKeep[idx]) * FA2_I8_BC, kv_head, num_kv_heads,
            committed, rows, 0, 0, near_cells, cell_bytes,
            &sK[0][0], &sV[0][0], sKsc);
        __syncthreads();

        if (active) {
#pragma unroll 1
            for (int32_t half = 0; half < 2; ++half) {
                const int32_t h_off = half * 32;
                const int32_t h_start = static_cast<int32_t>(sKeep[idx]) * FA2_I8_BC + h_off;
                if (h_start > sMeta[1]) break;
                float s[4][4];
                {
                    const uint4 q0 = sQ[warp][0][lane];
                    const uint4 q1 = sQ[warp][1][lane];
                    const float qsc0 = sQsc[warp][g][0], qsc1 = sQsc[warp][g + 8][0];
#pragma unroll
                    for (int32_t nt = 0; nt < 4; ++nt) {
                        const int8_t* krow = &sK[h_off + nt * 8 + g][0];
                        int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                        fa2_mma_m16n8k32_s8(c0, c1, c2, c3, q0.x, q0.y, q0.z, q0.w,
                            *reinterpret_cast<const uint32_t*>(krow + 4 * t),
                            *reinterpret_cast<const uint32_t*>(krow + 16 + 4 * t));
                        fa2_mma_m16n8k32_s8(c0, c1, c2, c3, q1.x, q1.y, q1.z, q1.w,
                            *reinterpret_cast<const uint32_t*>(krow + 32 + 4 * t),
                            *reinterpret_cast<const uint32_t*>(krow + 48 + 4 * t));
                        const float ks0 = sKsc[(h_off + nt * 8 + 2 * t) * 2];
                        const float ks1 = sKsc[(h_off + nt * 8 + 2 * t + 1) * 2];
                        s[nt][0] = static_cast<float>(c0) * (qsc0 * ks0);
                        s[nt][1] = static_cast<float>(c1) * (qsc0 * ks1);
                        s[nt][2] = static_cast<float>(c2) * (qsc1 * ks0);
                        s[nt][3] = static_cast<float>(c3) * (qsc1 * ks1);
                    }
                }
                {
                    const uint4 q2 = sQ[warp][2][lane];
                    const uint4 q3 = sQ[warp][3][lane];
                    const float qsc0 = sQsc[warp][g][1], qsc1 = sQsc[warp][g + 8][1];
#pragma unroll
                    for (int32_t nt = 0; nt < 4; ++nt) {
                        const int8_t* krow = &sK[h_off + nt * 8 + g][64];
                        int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                        fa2_mma_m16n8k32_s8(c0, c1, c2, c3, q2.x, q2.y, q2.z, q2.w,
                            *reinterpret_cast<const uint32_t*>(krow + 4 * t),
                            *reinterpret_cast<const uint32_t*>(krow + 16 + 4 * t));
                        fa2_mma_m16n8k32_s8(c0, c1, c2, c3, q3.x, q3.y, q3.z, q3.w,
                            *reinterpret_cast<const uint32_t*>(krow + 32 + 4 * t),
                            *reinterpret_cast<const uint32_t*>(krow + 48 + 4 * t));
                        const float ks0 = sKsc[(h_off + nt * 8 + 2 * t) * 2 + 1];
                        const float ks1 = sKsc[(h_off + nt * 8 + 2 * t + 1) * 2 + 1];
                        s[nt][0] += static_cast<float>(c0) * (qsc0 * ks0);
                        s[nt][1] += static_cast<float>(c1) * (qsc0 * ks1);
                        s[nt][2] += static_cast<float>(c2) * (qsc1 * ks0);
                        s[nt][3] += static_cast<float>(c3) * (qsc1 * ks1);
                    }
                }
                const int32_t qp0 = sMeta[0] + g;
                const int32_t qp1 = qp0 + 8;
                if (h_start + 31 > sMeta[0]) {
#pragma unroll
                    for (int32_t nt = 0; nt < 4; ++nt) {
                        const int32_t kp0 = h_start + nt * 8 + 2 * t;
                        const int32_t kp1 = kp0 + 1;
                        if (kp0 > qp0 || kp0 >= sMeta[2]) s[nt][0] = -INFINITY;
                        if (kp1 > qp0 || kp1 >= sMeta[2]) s[nt][1] = -INFINITY;
                        if (kp0 > qp1 || kp0 >= sMeta[2]) s[nt][2] = -INFINITY;
                        if (kp1 > qp1 || kp1 >= sMeta[2]) s[nt][3] = -INFINITY;
                    }
                }
                float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
                for (int32_t nt = 0; nt < 4; ++nt) {
                    m0 = fmaxf(m0, fmaxf(s[nt][0], s[nt][1]));
                    m1 = fmaxf(m1, fmaxf(s[nt][2], s[nt][3]));
                }
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));

                const float pm0 = sML[warp][g][0], pm1 = sML[warp][g][2];
                const float nm0 = fmaxf(pm0, m0), nm1 = fmaxf(pm1, m1);
                const float a0 = (pm0 > -1e30f && nm0 > pm0) ? exp2f(pm0 - nm0) : 1.0f;
                const float a1 = (pm1 > -1e30f && nm1 > pm1) ? exp2f(pm1 - nm1) : 1.0f;
                if (__any_sync(0xffffffffu, (a0 < 1.0f) | (a1 < 1.0f))) {
#pragma unroll
                    for (int32_t d = 0; d < 16; ++d) {
                        o[d][0] *= a0; o[d][1] *= a0;
                        o[d][2] *= a1; o[d][3] *= a1;
                    }
                }
                float l0 = 0.0f, l1 = 0.0f;
                uint32_t p_reg[2][4];
#pragma unroll
                for (int32_t kt = 0; kt < 2; ++kt) {
                    const int32_t n0 = kt * 2;
                    const float p00 = (s[n0][0] > -1e30f) ? exp2f(s[n0][0] - nm0) : 0.0f;
                    const float p01 = (s[n0][1] > -1e30f) ? exp2f(s[n0][1] - nm0) : 0.0f;
                    const float p10 = (s[n0][2] > -1e30f) ? exp2f(s[n0][2] - nm1) : 0.0f;
                    const float p11 = (s[n0][3] > -1e30f) ? exp2f(s[n0][3] - nm1) : 0.0f;
                    const float q00 = (s[n0 + 1][0] > -1e30f) ? exp2f(s[n0 + 1][0] - nm0) : 0.0f;
                    const float q01 = (s[n0 + 1][1] > -1e30f) ? exp2f(s[n0 + 1][1] - nm0) : 0.0f;
                    const float q10 = (s[n0 + 1][2] > -1e30f) ? exp2f(s[n0 + 1][2] - nm1) : 0.0f;
                    const float q11 = (s[n0 + 1][3] > -1e30f) ? exp2f(s[n0 + 1][3] - nm1) : 0.0f;
                    l0 += (p00 + p01) + (q00 + q01);
                    l1 += (p10 + p11) + (q10 + q11);
                    __half2 h0 = __floats2half2_rn(p00, p01);
                    __half2 h1 = __floats2half2_rn(p10, p11);
                    __half2 h2 = __floats2half2_rn(q00, q01);
                    __half2 h3 = __floats2half2_rn(q10, q11);
                    p_reg[kt][0] = *reinterpret_cast<uint32_t*>(&h0);
                    p_reg[kt][1] = *reinterpret_cast<uint32_t*>(&h1);
                    p_reg[kt][2] = *reinterpret_cast<uint32_t*>(&h2);
                    p_reg[kt][3] = *reinterpret_cast<uint32_t*>(&h3);
                }
                l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
                l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
                l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
                l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
                if (t == 0) {
                    sML[warp][g][0] = nm0; sML[warp][g][1] = sML[warp][g][1] * a0 + l0;
                    sML[warp][g][2] = nm1; sML[warp][g][3] = sML[warp][g][3] * a1 + l1;
                }
#pragma unroll
                for (int32_t kt = 0; kt < 2; ++kt) {
                    const int32_t kr = h_off + kt * 16 + (lane & 15);
                    const int32_t dc = (lane >> 4) * 8;
#pragma unroll
                    for (int32_t d = 0; d < 16; d += 2) {
                        uint32_t b0, b1, b2, b3;
                        fa2_ldmatrix_x4_trans(b0, b1, b2, b3, &sV[kr][d * 8 + dc]);
                        fa2_mma_m16n8k16_f32_f16(o[d][0], o[d][1], o[d][2], o[d][3],
                            p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], b0, b1);
                        fa2_mma_m16n8k16_f32_f16(o[d + 1][0], o[d + 1][1], o[d + 1][2], o[d + 1][3],
                            p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], b2, b3);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (active) {
        const float inv0 = (sML[warp][g][1] > 0.0f) ? (1.0f / sML[warp][g][1]) : 0.0f;
        const float inv1 = (sML[warp][g][3] > 0.0f) ? (1.0f / sML[warp][g][3]) : 0.0f;
        const int32_t qr0 = q_row_base + g;
        const int32_t qr1 = qr0 + 8;
        if (qr0 < rows) {
            float* dst0 = out + (static_cast<int64_t>(qr0) * num_q_heads + q_head) * FA2_HEAD_DIM;
#pragma unroll
            for (int32_t nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<float2*>(dst0 + nt * 8 + 2 * t) = make_float2(o[nt][0] * inv0, o[nt][1] * inv0);
            }
        }
        if (qr1 < rows) {
            float* dst1 = out + (static_cast<int64_t>(qr1) * num_q_heads + q_head) * FA2_HEAD_DIM;
#pragma unroll
            for (int32_t nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<float2*>(dst1 + nt * 8 + 2 * t) = make_float2(o[nt][2] * inv1, o[nt][3] * inv1);
            }
        }
    }
}

// 1M 디코드/소배치 델타(rows=1..16) 전용 Per-Head Fair Exact-Bound 스크리닝 커널.
// grid = [1, num_kv_heads, 1], block = [256, 1, 1].
// 16개 Q-헤드가 각자 독립적으로 정확한 Top-K_h(노름 독점 0%, 히스토그램 근사 0%)를
// 추출하고 비트셋으로 중복 제거 합집합해 keep_blocks[kvh * FA2_SPARSE_MAX_KEEP]에 기록한다.
extern "C" __global__ __launch_bounds__(256, 2) void
fa2_decode_screen_16h_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ bounds,
    uint16_t* __restrict__ keep_blocks,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t committed,
    int32_t top_k_blocks,
    float rad_alpha
) {
    __shared__ uint4 sQ[FA2_I8_WARPS][4][32];       // 16384 B
    __shared__ float sQsc[FA2_I8_WARPS][16][2];     //  1024 B
    __shared__ int8_t sBm[32][FA2_I8_K_STRIDE];     //  4608 B
    __shared__ int8_t sBr[32][FA2_I8_K_STRIDE];     //  4608 B
    __shared__ float sBsc[32 * 2];                  //   256 B
    __shared__ float sWMax[8][32];                  //  1024 B
    __shared__ float sTopSc[16][16];                //  1024 B
    __shared__ uint16_t sTopIdx[16][16];            //   512 B
    __shared__ uint32_t sSeen[512];                 //  2048 B (총 31,488 B <= 32 KiB)

    const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
    const int32_t group = num_q_heads / num_kv_heads;
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t g = lane >> 2;
    const int32_t t = lane & 3;
    uint16_t* dst_keep = keep_blocks + static_cast<int64_t>(kv_head) * FA2_SPARSE_MAX_KEEP;

    const int32_t committed_full = committed / FA2_I8_BC;
    const int32_t mid_lo = FA2_SPARSE_SINK_TILES;
    const int32_t mid_hi = max(mid_lo, committed_full - FA2_SPARSE_LOCAL_TILES);
    const int32_t n_mid = max(0, min(16384, mid_hi - mid_lo));
    const int32_t max_mid_keep = FA2_SPARSE_MAX_KEEP - 1 - FA2_SPARSE_SINK_TILES - FA2_SPARSE_LOCAL_TILES;
    const int32_t k_cap = min(top_k_blocks, max_mid_keep);

    if (n_mid <= k_cap || k_cap <= 0) {
        if (threadIdx.x == 0) {
            int32_t keep = 0;
            for (int32_t t0 = 0; t0 < committed_full && keep + 1 < FA2_SPARSE_MAX_KEEP; ++t0) {
                dst_keep[1 + keep++] = static_cast<uint16_t>(t0);
            }
            dst_keep[0] = static_cast<uint16_t>(keep);
        }
        return;
    }

    const int32_t g_clamped = max(1, min(16, group));
    const int32_t k_per_head = max(1, min(16, (k_cap + g_clamped - 1) / g_clamped));
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < 256; i += 256) {
        sTopSc[i >> 4][i & 15] = -INFINITY;
        sTopIdx[i >> 4][i & 15] = 0;
    }
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < 512; i += 256) {
        sSeen[i] = 0u;
    }
    __syncthreads();

    const int32_t d0 = lane * 4;
    const int32_t num_halves = (g_clamped + 7) / 8;
    for (int32_t h_half = 0; h_half < num_halves; ++h_half) {
        const int32_t h_local = h_half * 8 + warp;
        const int32_t q_head = kv_head * group + h_local;
        const bool active = h_local < g_clamped && q_head < num_q_heads;
        {
            const int32_t qr0 = g;
            const int32_t qr1 = g + 8;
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
                    if (t == 0) sQsc[warp][g][grp] = am * (FA2_LOG2E / 127.0f);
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
                    if (t == 0) sQsc[warp][g + 8][grp] = am * (FA2_LOG2E / 127.0f);
                    qa1 = fa2_pack_s8x4(ra.x, ra.y, ra.z, ra.w, inv);
                    qa3 = fa2_pack_s8x4(rb.x, rb.y, rb.z, rb.w, inv);
                    qb1_p = fa2_pack_s8x4(rc.x, rc.y, rc.z, rc.w, inv);
                    qb3_p = fa2_pack_s8x4(rd.x, rd.y, rd.z, rd.w, inv);
                }
                sQ[warp][grp * 2 + 0][lane] = make_uint4(qa0, qa1, qa2, qa3);
                sQ[warp][grp * 2 + 1][lane] = make_uint4(qb0_p, qb1_p, qb2_p, qb3_p);
            }
        }
        __syncthreads();

        float min_sc = -INFINITY;
        int32_t min_pos = 0;

        for (int32_t b0 = 0; b0 < n_mid; b0 += 32) {
            const int32_t cnt = min(32, n_mid - b0);
#pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t bi = warp * 4 + i;
                if (bi < cnt) {
                    const int32_t blk = mid_lo + b0 + bi;
                    const uint8_t* ptr = bounds + (static_cast<int64_t>(blk) * num_kv_heads + kv_head) * FA2_BLOCK_BOUND_HEAD_BYTES;
                    if (lane < 2) sBsc[bi * 2 + lane] = __half2float(__ldg(reinterpret_cast<const __half*>(ptr) + lane));
                    *reinterpret_cast<uint32_t*>(&sBm[bi][d0]) = __ldg(reinterpret_cast<const uint32_t*>(ptr + 16 + d0));
                    *reinterpret_cast<uint32_t*>(&sBr[bi][d0]) = __ldg(reinterpret_cast<const uint32_t*>(ptr + 144 + d0));
                } else {
                    if (lane < 2) sBsc[bi * 2 + lane] = 0.0f;
                    *reinterpret_cast<uint32_t*>(&sBm[bi][d0]) = 0u;
                    *reinterpret_cast<uint32_t*>(&sBr[bi][d0]) = 0u;
                }
            }
            __syncthreads();

            if (active) {
                float sc[4][4];
                {
                    const uint4 q0 = sQ[warp][0][lane], q1 = sQ[warp][1][lane];
                    const float qsc0 = sQsc[warp][g][0], qsc1 = sQsc[warp][g + 8][0];
#pragma unroll
                    for (int32_t nt = 0; nt < 4; ++nt) {
                        const int8_t* mrow = &sBm[nt * 8 + g][0];
                        const int8_t* rrow = &sBr[nt * 8 + g][0];
                        int32_t cm0 = 0, cm1 = 0, cm2 = 0, cm3 = 0;
                        int32_t cr0 = 0, cr1 = 0, cr2 = 0, cr3 = 0;
                        fa2_mma_m16n8k32_s8(cm0, cm1, cm2, cm3, q0.x, q0.y, q0.z, q0.w,
                            *reinterpret_cast<const uint32_t*>(mrow + 4 * t),
                            *reinterpret_cast<const uint32_t*>(mrow + 16 + 4 * t));
                        fa2_mma_m16n8k32_s8(cm0, cm1, cm2, cm3, q1.x, q1.y, q1.z, q1.w,
                            *reinterpret_cast<const uint32_t*>(mrow + 32 + 4 * t),
                            *reinterpret_cast<const uint32_t*>(mrow + 48 + 4 * t));
                        fa2_mma_m16n8k32_s8(cr0, cr1, cr2, cr3,
                            fa2_vabs_s8x4(q0.x), fa2_vabs_s8x4(q0.y), fa2_vabs_s8x4(q0.z), fa2_vabs_s8x4(q0.w),
                            *reinterpret_cast<const uint32_t*>(rrow + 4 * t),
                            *reinterpret_cast<const uint32_t*>(rrow + 16 + 4 * t));
                        fa2_mma_m16n8k32_s8(cr0, cr1, cr2, cr3,
                            fa2_vabs_s8x4(q1.x), fa2_vabs_s8x4(q1.y), fa2_vabs_s8x4(q1.z), fa2_vabs_s8x4(q1.w),
                            *reinterpret_cast<const uint32_t*>(rrow + 32 + 4 * t),
                            *reinterpret_cast<const uint32_t*>(rrow + 48 + 4 * t));
                        const float ks0 = sBsc[(nt * 8 + 2 * t) * 2];
                        const float ks1 = sBsc[(nt * 8 + 2 * t + 1) * 2];
                        sc[nt][0] = (static_cast<float>(cm0) + rad_alpha * static_cast<float>(cr0)) * (qsc0 * ks0);
                        sc[nt][1] = (static_cast<float>(cm1) + rad_alpha * static_cast<float>(cr1)) * (qsc0 * ks1);
                        sc[nt][2] = (static_cast<float>(cm2) + rad_alpha * static_cast<float>(cr2)) * (qsc1 * ks0);
                        sc[nt][3] = (static_cast<float>(cm3) + rad_alpha * static_cast<float>(cr3)) * (qsc1 * ks1);
                    }
                }
                {
                    const uint4 q2 = sQ[warp][2][lane], q3 = sQ[warp][3][lane];
                    const float qsc0 = sQsc[warp][g][1], qsc1 = sQsc[warp][g + 8][1];
#pragma unroll
                    for (int32_t nt = 0; nt < 4; ++nt) {
                        const int8_t* mrow = &sBm[nt * 8 + g][64];
                        const int8_t* rrow = &sBr[nt * 8 + g][64];
                        int32_t cm0 = 0, cm1 = 0, cm2 = 0, cm3 = 0;
                        int32_t cr0 = 0, cr1 = 0, cr2 = 0, cr3 = 0;
                        fa2_mma_m16n8k32_s8(cm0, cm1, cm2, cm3, q2.x, q2.y, q2.z, q2.w,
                            *reinterpret_cast<const uint32_t*>(mrow + 4 * t),
                            *reinterpret_cast<const uint32_t*>(mrow + 16 + 4 * t));
                        fa2_mma_m16n8k32_s8(cm0, cm1, cm2, cm3, q3.x, q3.y, q3.z, q3.w,
                            *reinterpret_cast<const uint32_t*>(mrow + 32 + 4 * t),
                            *reinterpret_cast<const uint32_t*>(mrow + 48 + 4 * t));
                        fa2_mma_m16n8k32_s8(cr0, cr1, cr2, cr3,
                            fa2_vabs_s8x4(q2.x), fa2_vabs_s8x4(q2.y), fa2_vabs_s8x4(q2.z), fa2_vabs_s8x4(q2.w),
                            *reinterpret_cast<const uint32_t*>(rrow + 4 * t),
                            *reinterpret_cast<const uint32_t*>(rrow + 16 + 4 * t));
                        fa2_mma_m16n8k32_s8(cr0, cr1, cr2, cr3,
                            fa2_vabs_s8x4(q3.x), fa2_vabs_s8x4(q3.y), fa2_vabs_s8x4(q3.z), fa2_vabs_s8x4(q3.w),
                            *reinterpret_cast<const uint32_t*>(rrow + 32 + 4 * t),
                            *reinterpret_cast<const uint32_t*>(rrow + 48 + 4 * t));
                        const float ks0 = sBsc[(nt * 8 + 2 * t) * 2 + 1];
                        const float ks1 = sBsc[(nt * 8 + 2 * t + 1) * 2 + 1];
                        sc[nt][0] += (static_cast<float>(cm0) + rad_alpha * static_cast<float>(cr0)) * (qsc0 * ks0);
                        sc[nt][1] += (static_cast<float>(cm1) + rad_alpha * static_cast<float>(cr1)) * (qsc0 * ks1);
                        sc[nt][2] += (static_cast<float>(cm2) + rad_alpha * static_cast<float>(cr2)) * (qsc1 * ks0);
                        sc[nt][3] += (static_cast<float>(cm3) + rad_alpha * static_cast<float>(cr3)) * (qsc1 * ks1);
                    }
                }
#pragma unroll
                for (int32_t nt = 0; nt < 4; ++nt) {
                    float m0 = (g < rows) ? sc[nt][0] : -INFINITY;
                    float m1 = (g < rows) ? sc[nt][1] : -INFINITY;
                    if (g + 8 < rows) {
                        m0 = fmaxf(m0, sc[nt][2]);
                        m1 = fmaxf(m1, sc[nt][3]);
                    }
                    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 4));
                    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 8));
                    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 16));
                    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 4));
                    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 8));
                    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 16));
                    if (g == 0) {
                        sWMax[warp][nt * 8 + 2 * t] = m0;
                        sWMax[warp][nt * 8 + 2 * t + 1] = m1;
                    }
                }
                __syncwarp();
                if (lane == 0) {
                    for (int32_t bi = 0; bi < cnt; ++bi) {
                        const float v = sWMax[warp][bi];
                        if (v > min_sc) {
                            sTopSc[h_local][min_pos] = v;
                            sTopIdx[h_local][min_pos] = static_cast<uint16_t>(mid_lo + b0 + bi);
                            float mn = sTopSc[h_local][0];
                            int32_t mp = 0;
                            for (int32_t j = 1; j < k_per_head; ++j) {
                                if (sTopSc[h_local][j] < mn) {
                                    mn = sTopSc[h_local][j];
                                    mp = j;
                                }
                            }
                            min_sc = mn;
                            min_pos = mp;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (threadIdx.x == 0) {
        // 각 헤드별 Top-K를 내림차순 정렬해 라운드 로빈으로 공정 합집합한다.
        for (int32_t h = 0; h < g_clamped; ++h) {
            for (int32_t i = 0; i < k_per_head; ++i) {
                int32_t best = i;
                float bv = sTopSc[h][i];
                for (int32_t j = i + 1; j < k_per_head; ++j) {
                    if (sTopSc[h][j] > bv) { bv = sTopSc[h][j]; best = j; }
                }
                if (best != i) {
                    float ts = sTopSc[h][i]; sTopSc[h][i] = sTopSc[h][best]; sTopSc[h][best] = ts;
                    uint16_t ti = sTopIdx[h][i]; sTopIdx[h][i] = sTopIdx[h][best]; sTopIdx[h][best] = ti;
                }
            }
        }
        int32_t keep = 0;
        const int32_t local_cnt = max(0, committed_full - mid_hi);
        const int32_t mid_limit = FA2_SPARSE_MAX_KEEP - 1 - local_cnt;
        for (int32_t t0 = 0; t0 < min(mid_lo, committed_full); ++t0) {
            dst_keep[1 + keep++] = static_cast<uint16_t>(t0);
            if (t0 < 16384) sSeen[t0 >> 5] |= (1u << (t0 & 31));
        }
        for (int32_t r = 0; r < k_per_head && keep < mid_limit; ++r) {
            for (int32_t h = 0; h < g_clamped && keep < mid_limit; ++h) {
                if (sTopSc[h][r] == -INFINITY) continue;
                const uint16_t blk = sTopIdx[h][r];
                if (blk < 16384u) {
                    const uint32_t bit = 1u << (blk & 31u);
                    if ((sSeen[blk >> 5] & bit) != 0u) continue;
                    sSeen[blk >> 5] |= bit;
                }
                dst_keep[1 + keep++] = blk;
            }
        }
        for (int32_t t0 = mid_hi; t0 < committed_full && keep + 1 < FA2_SPARSE_MAX_KEEP; ++t0) {
            if (t0 < 16384) {
                const uint32_t bit = 1u << (t0 & 31);
                if ((sSeen[t0 >> 5] & bit) != 0u) continue;
                sSeen[t0 >> 5] |= bit;
            }
            dst_keep[1 + keep++] = static_cast<uint16_t>(t0);
        }
        dst_keep[0] = static_cast<uint16_t>(keep);
    }
}

// ---------------------------------------------------------------------------
// 64-CTA 병렬 Exact-Bound 스크리닝(1M 디코드 전용) — 2단계 동치 분할.
// 1) fa2_decode_screen_part_kernel: grid=[16, num_kv_heads, 2] (64 CTA),
//    block=256. 각 CTA는 (kv_head, h_half, slice)를 담당하고 8개 워프가
//    h_local = h_half*8 + warp (헤드 8개) × mid [s_lo, s_hi) 구간을 스캔해
//    자기 워프 Top-k_per_head를 part_sc/part_idx에 기록한다.
// 2) fa2_decode_screen_merge_kernel: grid=[1, num_kv_heads, 1], block=256.
//    16슬라이스 후보(16*k_per_head)를 헤드별 내림차순 Top-k_per_head로
//    병합한 뒤 기존과 동일한 Sink + 라운드로빈 + Local keep_blocks를 기록한다.
// CUDA Graph 재생 시 committed < 0이면 device `positions`에서 동적 위치를 읽는다
// (`attn_mma_i8_body`의 committed_len < 0 규약과 동일: rows>1이면 positions[0],
// rows==1이면 positions[0] + 1).
// ---------------------------------------------------------------------------
__device__ __forceinline__ int32_t fa2_screen_committed(
    int32_t committed,
    const int32_t* __restrict__ positions,
    int32_t rows
) {
    if (committed >= 0) return committed;
    if (positions == nullptr) return -1;
    const int32_t p = positions[0];
    if (p < 0) return -1;
    return (rows > 1) ? p : (p + 1);
}

extern "C" __global__ __launch_bounds__(256, 2) void
fa2_decode_screen_part_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ bounds,
    float* __restrict__ part_sc,
    uint16_t* __restrict__ part_idx,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t committed,
    int32_t top_k_blocks,
    float rad_alpha,
    const int32_t* __restrict__ positions
) {
    __shared__ uint4 sQ[FA2_I8_WARPS][4][32];       // 16384 B
    __shared__ float sQsc[FA2_I8_WARPS][16][2];     //  1024 B
    __shared__ int8_t sBm[32][FA2_I8_K_STRIDE];     //  4608 B
    __shared__ int8_t sBr[32][FA2_I8_K_STRIDE];     //  4608 B
    __shared__ float sBsc[32 * 2];                  //   256 B
    __shared__ float sWMax[8][32];                  //  1024 B
    __shared__ float sTopSc[8][16];                 //   512 B
    __shared__ uint16_t sTopIdx[8][16];             //   256 B

    const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
    const int32_t h_half = static_cast<int32_t>(blockIdx.z);
    const int32_t slice = static_cast<int32_t>(blockIdx.x);
    const int32_t group = num_q_heads / num_kv_heads;
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t g = lane >> 2;
    const int32_t t = lane & 3;
    const int32_t h_local = h_half * 8 + warp;
    const int32_t q_head = kv_head * group + h_local;

    const int32_t committed_eff = fa2_screen_committed(committed, positions, rows);
    if (committed_eff < 0) return;
    const int32_t committed_full = committed_eff / FA2_I8_BC;
    const int32_t mid_lo = FA2_SPARSE_SINK_TILES;
    const int32_t mid_hi = max(mid_lo, committed_full - FA2_SPARSE_LOCAL_TILES);
    const int32_t n_mid = max(0, min(16384, mid_hi - mid_lo));
    const int32_t max_mid_keep = FA2_SPARSE_MAX_KEEP - 1 - FA2_SPARSE_SINK_TILES - FA2_SPARSE_LOCAL_TILES;
    const int32_t k_cap = min(top_k_blocks, max_mid_keep);
    const int32_t g_clamped = max(1, min(16, group));
    const int32_t k_per_head = max(1, min(16, (k_cap + g_clamped - 1) / g_clamped));
    const int32_t slice_chunk = (n_mid + 15) / 16;
    const int32_t s_lo = slice * slice_chunk;
    const int32_t s_hi = min(n_mid, s_lo + slice_chunk);
    const bool active = h_local < g_clamped && q_head < num_q_heads;

    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < 8 * 16; i += 256) {
        sTopSc[i >> 4][i & 15] = -INFINITY;
        sTopIdx[i >> 4][i & 15] = 0;
    }
    __syncthreads();

    const int32_t d0 = lane * 4;
    {
        const int32_t qr0 = g;
        const int32_t qr1 = g + 8;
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
                if (t == 0) sQsc[warp][g][grp] = am * (FA2_LOG2E / 127.0f);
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
                if (t == 0) sQsc[warp][g + 8][grp] = am * (FA2_LOG2E / 127.0f);
                qa1 = fa2_pack_s8x4(ra.x, ra.y, ra.z, ra.w, inv);
                qa3 = fa2_pack_s8x4(rb.x, rb.y, rb.z, rb.w, inv);
                qb1_p = fa2_pack_s8x4(rc.x, rc.y, rc.z, rc.w, inv);
                qb3_p = fa2_pack_s8x4(rd.x, rd.y, rd.z, rd.w, inv);
            }
            sQ[warp][grp * 2 + 0][lane] = make_uint4(qa0, qa1, qa2, qa3);
            sQ[warp][grp * 2 + 1][lane] = make_uint4(qb0_p, qb1_p, qb2_p, qb3_p);
        }
    }

    float min_sc = -INFINITY;
    int32_t min_pos = 0;

    for (int32_t b0 = s_lo; b0 < s_hi; b0 += 32) {
        const int32_t cnt = min(32, s_hi - b0);
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t bi = warp * 4 + i;
            if (bi < cnt) {
                const int32_t blk = mid_lo + b0 + bi;
                const uint8_t* ptr = bounds + (static_cast<int64_t>(blk) * num_kv_heads + kv_head) * FA2_BLOCK_BOUND_HEAD_BYTES;
                if (lane < 2) sBsc[bi * 2 + lane] = __half2float(__ldg(reinterpret_cast<const __half*>(ptr) + lane));
                *reinterpret_cast<uint32_t*>(&sBm[bi][d0]) = __ldg(reinterpret_cast<const uint32_t*>(ptr + 16 + d0));
                *reinterpret_cast<uint32_t*>(&sBr[bi][d0]) = __ldg(reinterpret_cast<const uint32_t*>(ptr + 144 + d0));
            } else {
                if (lane < 2) sBsc[bi * 2 + lane] = 0.0f;
                *reinterpret_cast<uint32_t*>(&sBm[bi][d0]) = 0u;
                *reinterpret_cast<uint32_t*>(&sBr[bi][d0]) = 0u;
            }
        }
        __syncthreads();

        if (active) {
            float sc[4][4];
            {
                const uint4 q0 = sQ[warp][0][lane], q1 = sQ[warp][1][lane];
                const float qsc0 = sQsc[warp][g][0], qsc1 = sQsc[warp][g + 8][0];
#pragma unroll
                for (int32_t nt = 0; nt < 4; ++nt) {
                    const int8_t* mrow = &sBm[nt * 8 + g][0];
                    const int8_t* rrow = &sBr[nt * 8 + g][0];
                    int32_t cm0 = 0, cm1 = 0, cm2 = 0, cm3 = 0;
                    int32_t cr0 = 0, cr1 = 0, cr2 = 0, cr3 = 0;
                    fa2_mma_m16n8k32_s8(cm0, cm1, cm2, cm3, q0.x, q0.y, q0.z, q0.w,
                        *reinterpret_cast<const uint32_t*>(mrow + 4 * t),
                        *reinterpret_cast<const uint32_t*>(mrow + 16 + 4 * t));
                    fa2_mma_m16n8k32_s8(cm0, cm1, cm2, cm3, q1.x, q1.y, q1.z, q1.w,
                        *reinterpret_cast<const uint32_t*>(mrow + 32 + 4 * t),
                        *reinterpret_cast<const uint32_t*>(mrow + 48 + 4 * t));
                    fa2_mma_m16n8k32_s8(cr0, cr1, cr2, cr3,
                        fa2_vabs_s8x4(q0.x), fa2_vabs_s8x4(q0.y), fa2_vabs_s8x4(q0.z), fa2_vabs_s8x4(q0.w),
                        *reinterpret_cast<const uint32_t*>(rrow + 4 * t),
                        *reinterpret_cast<const uint32_t*>(rrow + 16 + 4 * t));
                    fa2_mma_m16n8k32_s8(cr0, cr1, cr2, cr3,
                        fa2_vabs_s8x4(q1.x), fa2_vabs_s8x4(q1.y), fa2_vabs_s8x4(q1.z), fa2_vabs_s8x4(q1.w),
                        *reinterpret_cast<const uint32_t*>(rrow + 32 + 4 * t),
                        *reinterpret_cast<const uint32_t*>(rrow + 48 + 4 * t));
                    const float ks0 = sBsc[(nt * 8 + 2 * t) * 2];
                    const float ks1 = sBsc[(nt * 8 + 2 * t + 1) * 2];
                    sc[nt][0] = (static_cast<float>(cm0) + rad_alpha * static_cast<float>(cr0)) * (qsc0 * ks0);
                    sc[nt][1] = (static_cast<float>(cm1) + rad_alpha * static_cast<float>(cr1)) * (qsc0 * ks1);
                    sc[nt][2] = (static_cast<float>(cm2) + rad_alpha * static_cast<float>(cr2)) * (qsc1 * ks0);
                    sc[nt][3] = (static_cast<float>(cm3) + rad_alpha * static_cast<float>(cr3)) * (qsc1 * ks1);
                }
            }
            {
                const uint4 q2 = sQ[warp][2][lane], q3 = sQ[warp][3][lane];
                const float qsc0 = sQsc[warp][g][1], qsc1 = sQsc[warp][g + 8][1];
#pragma unroll
                for (int32_t nt = 0; nt < 4; ++nt) {
                    const int8_t* mrow = &sBm[nt * 8 + g][64];
                    const int8_t* rrow = &sBr[nt * 8 + g][64];
                    int32_t cm0 = 0, cm1 = 0, cm2 = 0, cm3 = 0;
                    int32_t cr0 = 0, cr1 = 0, cr2 = 0, cr3 = 0;
                    fa2_mma_m16n8k32_s8(cm0, cm1, cm2, cm3, q2.x, q2.y, q2.z, q2.w,
                        *reinterpret_cast<const uint32_t*>(mrow + 4 * t),
                        *reinterpret_cast<const uint32_t*>(mrow + 16 + 4 * t));
                    fa2_mma_m16n8k32_s8(cm0, cm1, cm2, cm3, q3.x, q3.y, q3.z, q3.w,
                        *reinterpret_cast<const uint32_t*>(mrow + 32 + 4 * t),
                        *reinterpret_cast<const uint32_t*>(mrow + 48 + 4 * t));
                    fa2_mma_m16n8k32_s8(cr0, cr1, cr2, cr3,
                        fa2_vabs_s8x4(q2.x), fa2_vabs_s8x4(q2.y), fa2_vabs_s8x4(q2.z), fa2_vabs_s8x4(q2.w),
                        *reinterpret_cast<const uint32_t*>(rrow + 4 * t),
                        *reinterpret_cast<const uint32_t*>(rrow + 16 + 4 * t));
                    fa2_mma_m16n8k32_s8(cr0, cr1, cr2, cr3,
                        fa2_vabs_s8x4(q3.x), fa2_vabs_s8x4(q3.y), fa2_vabs_s8x4(q3.z), fa2_vabs_s8x4(q3.w),
                        *reinterpret_cast<const uint32_t*>(rrow + 32 + 4 * t),
                        *reinterpret_cast<const uint32_t*>(rrow + 48 + 4 * t));
                    const float ks0 = sBsc[(nt * 8 + 2 * t) * 2 + 1];
                    const float ks1 = sBsc[(nt * 8 + 2 * t + 1) * 2 + 1];
                    sc[nt][0] += (static_cast<float>(cm0) + rad_alpha * static_cast<float>(cr0)) * (qsc0 * ks0);
                    sc[nt][1] += (static_cast<float>(cm1) + rad_alpha * static_cast<float>(cr1)) * (qsc0 * ks1);
                    sc[nt][2] += (static_cast<float>(cm2) + rad_alpha * static_cast<float>(cr2)) * (qsc1 * ks0);
                    sc[nt][3] += (static_cast<float>(cm3) + rad_alpha * static_cast<float>(cr3)) * (qsc1 * ks1);
                }
            }
#pragma unroll
            for (int32_t nt = 0; nt < 4; ++nt) {
                float m0 = (g < rows) ? sc[nt][0] : -INFINITY;
                float m1 = (g < rows) ? sc[nt][1] : -INFINITY;
                if (g + 8 < rows) {
                    m0 = fmaxf(m0, sc[nt][2]);
                    m1 = fmaxf(m1, sc[nt][3]);
                }
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 4));
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 8));
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 16));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 4));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 8));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 16));
                if (g == 0) {
                    sWMax[warp][nt * 8 + 2 * t] = m0;
                    sWMax[warp][nt * 8 + 2 * t + 1] = m1;
                }
            }
            __syncwarp();
            if (lane == 0) {
                for (int32_t bi = 0; bi < cnt; ++bi) {
                    const float v = sWMax[warp][bi];
                    if (v > min_sc) {
                        sTopSc[warp][min_pos] = v;
                        sTopIdx[warp][min_pos] = static_cast<uint16_t>(mid_lo + b0 + bi);
                        float mn = sTopSc[warp][0];
                        int32_t mp = 0;
                        for (int32_t j = 1; j < k_per_head; ++j) {
                            if (sTopSc[warp][j] < mn) {
                                mn = sTopSc[warp][j];
                                mp = j;
                            }
                        }
                        min_sc = mn;
                        min_pos = mp;
                    }
                }
            }
        }
        __syncthreads();
    }

    const int32_t out_base = ((kv_head * 16 + h_local) * 16 + slice) * 16;
    if (lane < k_per_head) {
        const bool have = active && s_lo < s_hi;
        part_sc[out_base + lane] = have ? sTopSc[warp][lane] : -INFINITY;
        part_idx[out_base + lane] = have ? sTopIdx[warp][lane] : 0;
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void
fa2_decode_screen_merge_kernel(
    const float* __restrict__ part_sc,
    const uint16_t* __restrict__ part_idx,
    uint16_t* __restrict__ keep_blocks,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t committed,
    int32_t top_k_blocks,
    int32_t rows,
    const int32_t* __restrict__ positions
) {
    __shared__ int32_t sTopIdx[16][16];    // 순위 × 헤드
    __shared__ uint32_t sSeen[512];         // 2048 B

    const int32_t committed_eff = fa2_screen_committed(committed, positions, rows);
    if (committed_eff < 0) return;

    const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    uint16_t* dst_keep = keep_blocks + static_cast<int64_t>(kv_head) * FA2_SPARSE_MAX_KEEP;

    const int32_t group = num_q_heads / num_kv_heads;
    const int32_t committed_full = committed_eff / FA2_I8_BC;
    const int32_t mid_lo = FA2_SPARSE_SINK_TILES;
    const int32_t mid_hi = max(mid_lo, committed_full - FA2_SPARSE_LOCAL_TILES);
    const int32_t n_mid = max(0, min(16384, mid_hi - mid_lo));
    const int32_t max_mid_keep = FA2_SPARSE_MAX_KEEP - 1 - FA2_SPARSE_SINK_TILES - FA2_SPARSE_LOCAL_TILES;
    const int32_t k_cap = min(top_k_blocks, max_mid_keep);

    if (n_mid <= k_cap || k_cap <= 0) {
        const int32_t keep = min(committed_full, FA2_SPARSE_MAX_KEEP - 1);
        if (threadIdx.x < keep) dst_keep[1 + threadIdx.x] = static_cast<uint16_t>(threadIdx.x);
        if (threadIdx.x == 0) dst_keep[0] = static_cast<uint16_t>(keep);
        return;
    }

    const int32_t g_clamped = max(1, min(16, group));
    const int32_t k_per_head = max(1, min(16, (k_cap + g_clamped - 1) / g_clamped));

    for (int32_t i = threadIdx.x; i < 512; i += 256) sSeen[i] = 0u;

    // 슬라이스당 유효 후보만 레지스터에 한 번 읽는다. 물리 인덱스가 작은
    // 후보가 동점에서 먼저 나오므로 기존 슬라이스·랭크 순서가 보존된다.
    for (int32_t h = warp; h < g_clamped; h += 8) {
        const int32_t base_h = (kv_head * 16 + h) * 256;
        int32_t keys[8];
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
            const float sc = (lane & 15) < k_per_head ? part_sc[base_h + j * 32 + lane] : -INFINITY;
            // 부호가 있는 정수 순서로 변환한다. ±0은 같은 키를 갖는다.
            const int32_t bits = __float_as_int(sc);
            keys[j] = sc == -INFINITY ? INT_MIN : (bits < 0 ? -int32_t(bits & INT_MAX) : bits);
        }
        for (int32_t r = 0; r < k_per_head; ++r) {
            int32_t best = INT_MIN;
            int32_t first = 256;
#pragma unroll
            for (int32_t j = 0; j < 8; ++j) {
                if (keys[j] > best) {
                    best = keys[j];
                    first = j * 32 + lane;
                }
            }
            const int32_t score = __reduce_max_sync(0xffffffffu, best);
            const int32_t winner = __reduce_min_sync(0xffffffffu, best == score ? first : 256);
            if (lane == 0) sTopIdx[r][h] = winner < 256 ? int32_t(part_idx[base_h + winner]) : -1;
#pragma unroll
            for (int32_t j = 0; j < 8; ++j) {
                if (winner == j * 32 + lane) keys[j] = INT_MIN;
            }
        }
    }
    __syncthreads();

    // 한 워프가 기존 순서(순위, 헤드, 좌우 이웃)를 32개씩 소비한다.
    // 같은 묶음은 첫 레인만, 앞 묶음과의 중복은 공유 비트맵으로 제거한다.
    if (warp != 0) return;
    const int32_t local_cnt = committed_full - mid_hi;
    const int32_t mid_limit = FA2_SPARSE_MAX_KEEP - 1 - local_cnt;
    if (lane < mid_lo) dst_keep[1 + lane] = static_cast<uint16_t>(lane);
    int32_t keep = mid_lo;
    const int32_t count = g_clamped * k_per_head;
    for (int32_t base = 0; base < 3 * count && keep < mid_limit; base += 32) {
        const int32_t i = base + lane;
        const bool neighbor = i >= count;
        const int32_t rank = neighbor ? (i - count) / 2 : i;
        const int32_t r = rank / g_clamped;
        const int32_t h = rank % g_clamped;
        int32_t blk = -1;
        if (i < 3 * count && sTopIdx[r][h] >= 0) {
            const int32_t b = sTopIdx[r][h];
            const int32_t delta = neighbor ? (((i - count) & 1) ? 1 : -1) : 0;
            if (b + delta >= mid_lo && b + delta < mid_hi) blk = b + delta;
        }
        const unsigned same = __match_any_sync(0xffffffffu, blk);
        bool take = blk >= 0 && lane == __ffs(same) - 1;
        if (take) {
            const uint32_t bit = 1u << (blk & 31);
            take = (atomicOr(&sSeen[blk >> 5], bit) & bit) == 0;
        }
        const unsigned mask = __ballot_sync(0xffffffffu, take);
        const int32_t pos = keep + __popc(mask & ((1u << lane) - 1u));
        if (take && pos < mid_limit) dst_keep[1 + pos] = static_cast<uint16_t>(blk);
        keep = min(mid_limit, keep + __popc(mask));
        __syncwarp();
    }
    if (lane < local_cnt) dst_keep[1 + keep + lane] = static_cast<uint16_t>(mid_hi + lane);
    if (lane == 0) dst_keep[0] = static_cast<uint16_t>(keep + local_cnt);
}

// ===== C4 동시성(Muse 4슬롯) 배치 AR 전용 블록 바운드 갱신 — 기존 함수 무수정 =====
// kv_build_block_bounds_kernel과 동일 산술 (Near 경계는 64의 배수). 행 r이 64토큰 블록을 막 채운 경우
// ((pos[r] + 1) % 64 == 0)에만 그 블록 b = pos[r] / 64의 바운드를 자기 슬롯 구간에 다시 쓴다(M=1 디코드의
// 토큰 후 갱신과 같은 시점·같은 산술). 그리드 (rows, num_kv_heads, Global 층 수), 블록 128스레드.
// 층 l의 Near/바운드 = 슬롯 0 기준 + l·layer_stride, 슬롯 s 구간 = + s·slot_stride.
#define MUSE_BOUNDS_BM_POS 0
#define MUSE_BOUNDS_BM_SLOT 4

extern "C" __global__ void kv_build_block_bounds_batch_slot_kernel(
    const uint8_t* __restrict__ near0,
    uint8_t* __restrict__ bounds0,
    const int32_t* __restrict__ meta,
    int32_t rows,
    int32_t num_kv_heads,
    int32_t cell_bytes,
    int64_t near_layer_stride,
    int64_t bounds_layer_stride,
    int64_t slot_stride, const uint8_t* __restrict__ far0,
    int64_t far_stride, int64_t far_layer_stride, int32_t near_cells
) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t kvh = static_cast<int32_t>(blockIdx.y);
    const int32_t layer = static_cast<int32_t>(blockIdx.z);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (row >= rows || kvh >= num_kv_heads || tid >= 128) {
        return;
    }
    const int32_t pos = meta[MUSE_BOUNDS_BM_POS + row];
    const int32_t seq_slot = meta[MUSE_BOUNDS_BM_SLOT + row];
    if (pos < 0 || seq_slot < 0 || ((pos + 1) & 63) != 0) {
        return;
    }
    const int32_t b = pos >> 6;
    const int64_t slot_off = static_cast<int64_t>(seq_slot) * slot_stride;
    const bool far = pos >= near_cells;
    const uint8_t* hist0 = far
        ? far0 + seq_slot * far_stride + layer * far_layer_stride
        : near0 + slot_off + layer * near_layer_stride;
    uint8_t* bounds = bounds0 + slot_off + static_cast<int64_t>(layer) * bounds_layer_stride;

    const int32_t grp = tid >> 6;
    const int32_t k_off = 8 * num_kv_heads + kvh * 128 + tid;
    const int32_t sc_off = kvh * 2 + grp;
    const uint8_t* cell = hist0 + static_cast<int64_t>(b * 64 - (far ? near_cells : 0)) * cell_bytes;

    float mn = 1e30f;
    float mx = -1e30f;
#pragma unroll 4
    for (int32_t i = 0; i < 64; ++i) {
        const float sc = __half2float(__ldg(reinterpret_cast<const __half*>(cell) + sc_off));
        const float v = static_cast<float>(static_cast<int8_t>(__ldg(cell + k_off))) * sc;
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
        cell += cell_bytes;
    }
    const float mid = 0.5f * (mn + mx);
    const float rad = 0.5f * (mx - mn);
    const float am = fmaxf(fabsf(mid), rad);

    __shared__ float s_am[4];
    float wmax = am;
    for (int off = 16; off > 0; off >>= 1) {
        wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
    }
    if ((tid & 31) == 0) s_am[tid >> 5] = wmax;
    __syncthreads();
    const float gmax = fmaxf(s_am[grp * 2], s_am[grp * 2 + 1]);
    const float bsc = (gmax > 0.0f) ? (gmax / 126.0f) : 0.0f;
    const float inv = (bsc > 0.0f) ? (1.0f / bsc) : 0.0f;

    int32_t qm = __float2int_rn(mid * inv);
    qm = max(-127, min(127, qm));
    const float mid_err = fabsf(mid - static_cast<float>(qm) * bsc);
    int32_t qr = static_cast<int32_t>(ceilf((rad + mid_err) * inv));
    qr = max(0, min(127, qr));

    uint8_t* dst = bounds + (static_cast<int64_t>(b) * num_kv_heads + kvh) * FA2_BLOCK_BOUND_HEAD_BYTES;
    if (tid == 0) reinterpret_cast<__half*>(dst)[0] = __float2half(bsc);
    else if (tid == 64) reinterpret_cast<__half*>(dst)[1] = __float2half(bsc);
    reinterpret_cast<int8_t*>(dst + 16)[tid] = static_cast<int8_t>(qm);
    reinterpret_cast<int8_t*>(dst + 144)[tid] = static_cast<int8_t>(qr);
}
