//! sm_86 Phase 1-1: Muse 어텐션 커널 (SWA 2,048 링버퍼 + Global NoPE).
//!
//! - `attn_swa_decode_i8_kernel`: Muse SWA 39층용 INT8 KV 링버퍼 디코드/검증
//!   (`M=1..17`, 최대 32행) 어텐션. GQA 지원, FP32 온라인 소프트맥스.
//!   링버퍼는 커밋된 히스토리 `[0, committed_len)`을 `slot = pos % ring_cells`에
//!   저장하며, 창 안의 확정 키와 WindowKvScratch(조상 비트마스크로 필터링)의
//!   신규 키를 합산해 인과(window) 마스크를 적용한다. 레이어당 1회 런치
//!   (`blockIdx.x = row`, `blockIdx.y = query head`).
//! - `attn_global_nope_i8_kernel`: Muse Global 13층용 NoPE INT8 KV 어텐션.
//!   `near` VRAM(`[0, near_cells)`) + `far_staged` VRAM(`[near_cells, ...)`)을
//!   하나의 인과 시퀀스로 통합 스캔한다. NoPE이므로 Q/K에 회전을 적용하지
//!   않는다. 지역 배열/동적 인덱스 없이 스레드당 1차원 레지스터(q, acc)와
//!   공유메모리 워프 축소 버퍼(`red[32]`)만 사용하는 STACK 0 지향 설계다.
//!
//! INT8 KV 셀 AoS 레이아웃(`cell_bytes`는 16바이트 배수):
//!   `[k_scale: half2 * num_kv_heads][v_scale: half2 * num_kv_heads]`
//!   `[k_q: i8 * num_kv_heads * head_dim][v_q: i8 * num_kv_heads * head_dim]`
//!   `score = dot(q, k_q * k_scale)`, `v = v_q * v_scale`.
//!
//! 런치 규약: `blockDim.x = align_up(head_dim, 32)` (head_dim 이상, 최대 1024).
//! 각 스레드 `tid < head_dim`이 차원 1개를 레지스터로 소유한다.
//!
//! 컴파일: nvcc -O3 -arch=sm_86 -cubin attn_sm86.cu -o attn_sm86.cubin

#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#define ATTN_MAX_WARPS 32

__device__ __forceinline__ float attn_warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

// 블록 전체 합 축소(모든 스레드가 동일한 결과를 받는다).
// 공유메모리 `red`는 워프 수만큼 사용하며, 두 번의 __syncthreads()로
// 다음 키 처리 전에 안전하게 재사용된다.
__device__ __forceinline__ float attn_block_reduce_sum(
    float v,
    float* __restrict__ red,
    int lane,
    int wid,
    int nwarps
) {
    v = attn_warp_reduce_sum(v);
    if (lane == 0) {
        red[wid] = v;
    }
    __syncthreads();
    float total = 0.0f;
    for (int w = 0; w < nwarps; ++w) {
        total += red[w];
    }
    __syncthreads();
    return total;
}

// 키 셀 1개를 온라인 소프트맥스 상태(m, l, acc)에 반영한다.
// dim_valid는 `tid < head_dim`, q_val은 해당 스레드 차원의 Q 값이다.
__device__ __forceinline__ void attn_consume_cell_i8(
    const uint8_t* __restrict__ cell,
    int32_t kv_head,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t dim_valid,
    int32_t tid,
    int32_t lane,
    int32_t wid,
    int32_t nwarps,
    float* __restrict__ red,
    float q_val,
    float& m,
    float& l,
    float& acc
) {
    const int32_t scale_count = num_kv_heads;
    const __half* scales = reinterpret_cast<const __half*>(cell);
    const int group = 2 * kv_head + (dim_valid ? tid / 64 : 0);
    const float k_scale = __half2float(scales[group]);
    const float v_scale = __half2float(scales[2 * scale_count + group]);
    const int8_t* k_q =
        reinterpret_cast<const int8_t*>(cell + 2 * scale_count * static_cast<int32_t>(sizeof(float)));
    const int8_t* v_q = k_q + num_kv_heads * head_dim;

    float partial = 0.0f;
    if (dim_valid != 0) {
        const int32_t idx = kv_head * head_dim + tid;
        partial = q_val * (static_cast<float>(k_q[idx]) * k_scale);
    }

    const float total = attn_block_reduce_sum(partial, red, lane, wid, nwarps);
    const float score = total;
    const float new_m = fmaxf(m, score);
    const float alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
    const float p = expf(score - new_m);

    l = l * alpha + p;
    if (dim_valid != 0) {
        const int32_t idx = kv_head * head_dim + tid;
        const float v_val = static_cast<float>(v_q[idx]) * v_scale;
        acc = acc * alpha + p * v_val;
    }
    m = new_m;
}

// Muse SWA 39층용 2,048 링버퍼 INT8 KV 디코드/검증(`M=1..17`).
// 그리드: dim3(rows, num_q_heads, 1), 블록: align_up(head_dim, 32).
extern "C" __global__ void attn_swa_decode_i8_kernel(
    const float* __restrict__ q,
    float* __restrict__ out,
    const uint8_t* __restrict__ kv_ring,
    const uint8_t* __restrict__ kv_scratch,
    const int32_t* __restrict__ positions,
    const uint32_t* __restrict__ ancestor_mask,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t ring_cells,
    int32_t swa_window,
    int32_t committed_len,
    int32_t cell_bytes
) {
    __shared__ float red[ATTN_MAX_WARPS];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t q_head = static_cast<int32_t>(blockIdx.y);
    if (rows <= 0 || rows > 32 || row >= rows || q_head < 0 || q_head >= num_q_heads) {
        return;
    }
    if (q == nullptr || out == nullptr || positions == nullptr || ancestor_mask == nullptr) {
        return;
    }
    if (num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0) {
        return;
    }
    if (head_dim <= 0 || static_cast<int32_t>(blockDim.x) < head_dim) {
        return;
    }
    if (ring_cells <= 0 || swa_window <= 0 || committed_len < -1 || cell_bytes <= 0 ||
        (cell_bytes & 15) != 0) {
        return;
    }
    if (kv_ring == nullptr) {
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t wid = tid >> 5;
    const int32_t nwarps = static_cast<int32_t>(blockDim.x) >> 5;
    if (nwarps <= 0 || nwarps > ATTN_MAX_WARPS) {
        return;
    }

    const int32_t group = num_q_heads / num_kv_heads;
    const int32_t kv_head = q_head / group;
    if (kv_head >= num_kv_heads) {
        return;
    }

    const int32_t dim_valid = (tid < head_dim) ? 1 : 0;
    const int64_t q_base =
        (static_cast<int64_t>(row) * num_q_heads + q_head) * head_dim;
    const int64_t q_idx = q_base + tid;
    const float q_val = (dim_valid != 0) ? q[q_idx] : 0.0f;
    const int32_t pos = positions[row];
    if (pos < 0) {
        return;
    }
    // committed_len == -1: CUDA Graph 재생용으로 device positions에서 유도한다.
    const int64_t committed =
        (committed_len < 0) ? static_cast<int64_t>(pos) + 1 : static_cast<int64_t>(committed_len);

    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;

    // 1) 커밋된 링버퍼: 창 [pos - swa_window + 1, pos]와 링 잔존 구간의 교집합.
    int64_t lo = static_cast<int64_t>(pos) - swa_window + 1;
    if (lo < 0) {
        lo = 0;
    }
    int64_t ring_lo = committed - ring_cells;
    if (ring_lo < 0) {
        ring_lo = 0;
    }
    if (lo < ring_lo) {
        lo = ring_lo;
    }
    int64_t hi = committed - 1;
    if (hi > static_cast<int64_t>(pos)) {
        hi = static_cast<int64_t>(pos);
    }
    if (lo <= hi) {
        int32_t slot = static_cast<int32_t>(lo % ring_cells);
        for (int64_t p = lo; p <= hi; ++p) {
            const uint8_t* cell =
                kv_ring + static_cast<int64_t>(slot) * static_cast<int64_t>(cell_bytes);
            attn_consume_cell_i8(
                cell, kv_head, num_kv_heads, head_dim, dim_valid, tid, lane, wid, nwarps, red,
                q_val, m, l, acc);
            ++slot;
            if (slot == ring_cells) {
                slot = 0;
            }
        }
    }

    // 2) WindowKvScratch: 조상 비트마스크 + 인과 + 창 마스크.
    const uint32_t mask = ancestor_mask[row];
    const int64_t scratch_lo = static_cast<int64_t>(pos) - swa_window + 1;
    if (kv_scratch != nullptr && mask != 0u) {
        for (int32_t j = 0; j < rows; ++j) {
            if ((mask & (1u << j)) == 0u) {
                continue;
            }
            const int32_t pj = positions[j];
            if (pj < 0 || pj > pos) {
                continue;
            }
            if (static_cast<int64_t>(pj) < scratch_lo) {
                continue;
            }
            const uint8_t* cell =
                kv_scratch + static_cast<int64_t>(j) * static_cast<int64_t>(cell_bytes);
            attn_consume_cell_i8(
                cell, kv_head, num_kv_heads, head_dim, dim_valid, tid, lane, wid, nwarps, red,
                q_val, m, l, acc);
        }
    }

    if (dim_valid != 0) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        out[q_idx] = acc * inv_l;
    }
}

// Muse Global 13층용 NoPE INT8 KV 어텐션(near VRAM + far_staged VRAM 통합 스캔).
// 그리드: dim3(rows, num_q_heads, 1), 블록: align_up(head_dim, 32).
extern "C" __global__ void attn_global_nope_i8_kernel(
    const float* __restrict__ q,
    float* __restrict__ out,
    const uint8_t* __restrict__ kv_near,
    const uint8_t* __restrict__ kv_far_staged,
    const uint8_t* __restrict__ kv_scratch,
    const int32_t* __restrict__ positions,
    const uint32_t* __restrict__ ancestor_mask,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t near_cells,
    int32_t far_stage_cells,
    int32_t committed_len,
    int32_t cell_bytes
) {
    __shared__ float red[ATTN_MAX_WARPS];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t q_head = static_cast<int32_t>(blockIdx.y);
    if (rows <= 0 || rows > 32 || row >= rows || q_head < 0 || q_head >= num_q_heads) {
        return;
    }
    if (q == nullptr || out == nullptr || positions == nullptr || ancestor_mask == nullptr) {
        return;
    }
    if (num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0) {
        return;
    }
    if (head_dim <= 0 || static_cast<int32_t>(blockDim.x) < head_dim) {
        return;
    }
    if (near_cells < 0 || far_stage_cells < 0 || committed_len < -1 || cell_bytes <= 0 ||
        (cell_bytes & 15) != 0) {
        return;
    }
    if (near_cells > 0 && kv_near == nullptr) {
        return;
    }
    if (far_stage_cells > 0 && kv_far_staged == nullptr) {
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t wid = tid >> 5;
    const int32_t nwarps = static_cast<int32_t>(blockDim.x) >> 5;
    if (nwarps <= 0 || nwarps > ATTN_MAX_WARPS) {
        return;
    }

    const int32_t group = num_q_heads / num_kv_heads;
    const int32_t kv_head = q_head / group;
    if (kv_head >= num_kv_heads) {
        return;
    }

    const int32_t dim_valid = (tid < head_dim) ? 1 : 0;
    const int64_t q_base =
        (static_cast<int64_t>(row) * num_q_heads + q_head) * head_dim;
    const int64_t q_idx = q_base + tid;
    const float q_val = (dim_valid != 0) ? q[q_idx] : 0.0f;
    const int32_t pos = positions[row];
    if (pos < 0) {
        return;
    }
    // committed_len == -1: CUDA Graph 재생용으로 device positions에서 유도한다.
    const int64_t committed =
        (committed_len < 0) ? static_cast<int64_t>(pos) + 1 : static_cast<int64_t>(committed_len);

    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;

    // 1) 통합 커밋 시퀀스: min(committed_len, pos+1, near+far_stage)까지.
    int64_t valid_end = committed;
    const int64_t causal_end = static_cast<int64_t>(pos) + 1;
    if (valid_end > causal_end) {
        valid_end = causal_end;
    }
    const int64_t capacity = static_cast<int64_t>(near_cells) + far_stage_cells;
    if (valid_end > capacity) {
        valid_end = capacity;
    }
    if (valid_end > 0) {
        const int64_t near_end =
            (valid_end < static_cast<int64_t>(near_cells)) ? valid_end : static_cast<int64_t>(near_cells);
        for (int64_t p = 0; p < near_end; ++p) {
            const uint8_t* cell =
                kv_near + p * static_cast<int64_t>(cell_bytes);
            attn_consume_cell_i8(
                cell, kv_head, num_kv_heads, head_dim, dim_valid, tid, lane, wid, nwarps, red,
                q_val, m, l, acc);
        }
        const int64_t far_start = static_cast<int64_t>(near_cells);
        if (valid_end > far_start) {
            for (int64_t p = far_start; p < valid_end; ++p) {
                const uint8_t* cell = kv_far_staged +
                    (p - far_start) * static_cast<int64_t>(cell_bytes);
                attn_consume_cell_i8(
                    cell, kv_head, num_kv_heads, head_dim, dim_valid, tid, lane, wid, nwarps, red,
                    q_val, m, l, acc);
            }
        }
    }

    // 2) WindowKvScratch: 조상 비트마스크 + 인과 마스크(전역은 창 제한 없음).
    const uint32_t mask = ancestor_mask[row];
    if (kv_scratch != nullptr && mask != 0u) {
        for (int32_t j = 0; j < rows; ++j) {
            if ((mask & (1u << j)) == 0u) {
                continue;
            }
            const int32_t pj = positions[j];
            if (pj < 0 || pj > pos) {
                continue;
            }
            const uint8_t* cell =
                kv_scratch + static_cast<int64_t>(j) * static_cast<int64_t>(cell_bytes);
            attn_consume_cell_i8(
                cell, kv_head, num_kv_heads, head_dim, dim_valid, tid, lane, wid, nwarps, red,
                q_val, m, l, acc);
        }
    }

    if (dim_valid != 0) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        out[q_idx] = acc * inv_l;
    }
}
