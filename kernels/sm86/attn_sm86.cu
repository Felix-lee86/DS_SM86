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

#include <cuda_bf16.h>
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

// 워프별 부분 softmax (m, l, acc)를 병합해 out[idx]에 기록한다(선형·트리 검증 공용).
__device__ __forceinline__ void attn_merge_warps(float4 v, float m, float l, float* out, int idx) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    __shared__ float4 partial[16][32];
    __shared__ float2 stats[16];
    partial[warp][lane] = v;
    if (!lane) stats[warp] = make_float2(m, l);
    __syncthreads();
    if (warp) return;
    float peak = -INFINITY;
#pragma unroll
    for (int i = 0; i < warps; ++i) peak = fmaxf(peak, stats[i].x);
    float4 result = {};
    float denominator = 0;
#pragma unroll
    for (int i = 0; i < warps; ++i) {
        const float factor = __expf(stats[i].x - peak);
        denominator += stats[i].y * factor;
        const float4 a = partial[i][lane];
        result.x += a.x * factor;
        result.y += a.y * factor;
        result.z += a.z * factor;
        result.w += a.w * factor;
    }
    const float inv = 1.f / denominator;
    reinterpret_cast<float4*>(out)[idx] = make_float4(
        result.x*inv, result.y*inv, result.z*inv, result.w*inv);
}

// 순차 경로는 키를 워프에 나누고 끝에서 한 번만 부분 softmax를 병합한다.
// 128차원 헤드에서 레인당 네 원소를 처리한다. 검증 트리는 기존 마스크를 쓴다.
template<bool Ring>
__device__ __forceinline__ void causal_attention(
    const float* q, float* out, const uint8_t* near, const uint8_t* far,
    const uint8_t* scratch, int pos, int heads, int kv_heads, int capacity,
    int window, int committed, int stride
) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int h = blockIdx.y / (heads / kv_heads);
    const int idx = (blockIdx.x * heads + blockIdx.y) * 32 + lane;
    const float4 query = reinterpret_cast<const float4*>(q)[idx];
    float4 v = {};
    float m = -INFINITY, l = 0;
    const int start = Ring ? max(0, pos + 1 - window) : 0;
    const int group = h*2 + (lane >> 4);
    const int offset = 8*kv_heads + h*128 + 4*lane;
    auto consume = [&](const uint8_t* cell) {
        const __half* scales = reinterpret_cast<const __half*>(cell);
        const float sk = __half2float(scales[group]);
        const float sv = __half2float(scales[2*kv_heads + group]);
        const char4 k = *reinterpret_cast<const char4*>(cell + offset);
        const char4 value = *reinterpret_cast<const char4*>(cell + offset + 128*kv_heads);
        const float score = attn_warp_reduce_sum(
            (query.x*k.x + query.y*k.y + query.z*k.z + query.w*k.w) * sk);
        const float next = fmaxf(m, score);
        const float alpha = __expf(m - next), prob = __expf(score - next);
        l = l*alpha + prob;
        const float beta = prob*sv;
        v.x = v.x*alpha + beta*value.x;
        v.y = v.y*alpha + beta*value.y;
        v.z = v.z*alpha + beta*value.z;
        v.w = v.w*alpha + beta*value.w;
        m = next;
    };
    // 연속된 Near 및 2의 거듭제곱 링은 주소 분기를 타일 바깥으로 옮긴다.
    // 타일 내 KV 로드를 겹치고 워프별 누산 순서는 보존한다.
    int j = start + warp;
    const int stop = min(pos + 1, scratch ? committed : pos + 1);
    const int end = Ring ? stop : min(stop, capacity);
    if (!Ring || (capacity & (capacity - 1)) == 0) {
        for (; j + 7 * warps < end; j += 8 * warps) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int key = j + i * warps;
                const int slot = Ring ? key & (capacity - 1) : key;
                consume(near + slot * stride);
            }
        }
    }
    for (; j <= pos; j += warps) {
        const uint8_t* cell;
        if (scratch && j >= committed) cell = scratch + (j - committed)*stride;
        else if (Ring) cell = near + (j % capacity)*stride;
        else if (j < capacity) cell = near + j*stride;
        else cell = far + (j - capacity)*stride;
        consume(cell);
    }
    attn_merge_warps(v, m, l, out, idx);
}

// 트리 검증(DDTree): causal_attention과 같은 워프 분할 온라인 소프트맥스로 읽되,
// 창 내부 위치는 조상 비트마스크로 고른 노드 셀(WindowKvScratch 행 t)로 치환한다.
// 키당 블록 리덕션(__syncthreads 2회) 경로를 대체해 M=16 선형 검증과 같은 비용을 낸다.
template<bool Ring>
__device__ __forceinline__ void tree_attention(
    const float* q, float* out, const uint8_t* near, const uint8_t* far,
    const uint8_t* scratch, const int32_t* positions, uint32_t mask, int rows,
    int pos, int heads, int kv_heads, int capacity, int window, int committed, int stride
) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int h = blockIdx.y / (heads / kv_heads);
    const int idx = (blockIdx.x * heads + blockIdx.y) * 32 + lane;
    const float4 query = reinterpret_cast<const float4*>(q)[idx];
    float4 v = {};
    float m = -INFINITY, l = 0;
    const int group = h*2 + (lane >> 4);
    const int offset = 8*kv_heads + h*128 + 4*lane;
    auto consume = [&](const uint8_t* cell) {
        const __half* scales = reinterpret_cast<const __half*>(cell);
        const float sk = __half2float(scales[group]);
        const float sv = __half2float(scales[2*kv_heads + group]);
        const char4 k = *reinterpret_cast<const char4*>(cell + offset);
        const char4 value = *reinterpret_cast<const char4*>(cell + offset + 128*kv_heads);
        const float score = attn_warp_reduce_sum(
            (query.x*k.x + query.y*k.y + query.z*k.z + query.w*k.w) * sk);
        const float next = fmaxf(m, score);
        const float alpha = __expf(m - next), prob = __expf(score - next);
        l = l*alpha + prob;
        const float beta = prob*sv;
        v.x = v.x*alpha + beta*value.x;
        v.y = v.y*alpha + beta*value.y;
        v.z = v.z*alpha + beta*value.z;
        v.w = v.w*alpha + beta*value.w;
        m = next;
    };
    // 위치 순서대로 워프 분할해 causal_attention(선형 검증·M=1 디코드)과 같은 순서로
    // 키를 소비한다. 확정 위치는 KV 캐시, 창 위치 j(>= committed)는 위치가 j인 조상
    // 노드의 WindowKvScratch 행을 읽으므로 같은 경로의 선형 창과 비트 단위로 같다.
    int start = 0;
    if (Ring) start = max(max(0, pos + 1 - window), committed - capacity);
    int j = start + warp;
    // 확정 문맥(j < committed)은 causal_attention과 같은 8키 타일로 KV 로드를 겹친다.
    // 워프별 키 순서·누산 순서는 그대로이므로 결과가 비트 단위로 같다.
    const int tile_end = Ring ? min(committed, pos + 1) : min(min(committed, pos + 1), capacity);
    if (!Ring || (capacity & (capacity - 1)) == 0) {
        for (; j + 7 * warps < tile_end; j += 8 * warps) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int key = j + i * warps;
                const int slot = Ring ? key & (capacity - 1) : key;
                consume(near + slot * stride);
            }
        }
    }
    for (; j <= pos; j += warps) {
        const uint8_t* cell = nullptr;
        if (j < committed) {
            if (Ring) cell = near + (j % capacity)*stride;
            else if (j < capacity) cell = near + j*stride;
            else cell = far + (j - capacity)*stride;
        } else {
            for (int t = 0; t < rows; ++t) {
                if ((mask & (1u << t)) != 0u && positions[t] == j) {
                    cell = scratch + t*stride;
                    break;
                }
            }
            if (cell == nullptr) continue;
        }
        consume(cell);
    }
    attn_merge_warps(v, m, l, out, idx);
}

// 프리필 GQA: 한 블록이 (행 1개, KV 헤드 1개)를 맡고, 워프 수 = GQA 그룹 크기.
// 각 워프는 그룹 내 Q 헤드 1개를 담당하며 같은 KV 셀을 모두 같은 순서로 읽는다.
// 16개 워프가 같은 셀 주소를 동시에 읽으므로 L1에서 KV 트래픽이 공유된다.
template<bool Ring>
__device__ __forceinline__ void causal_attention_prefill_gqa(
    const float* q, float* out, const uint8_t* near, const uint8_t* far,
    const uint8_t* scratch, int row, int kv_head, int heads, int kv_heads,
    int capacity, int window, int committed, int stride, int pos
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int group = heads / kv_heads;
    const int q_head = kv_head * group + warp;
    const int idx = (row * heads + q_head) * 32 + lane;
    const float4 query = reinterpret_cast<const float4*>(q)[idx];
    float4 v = {};
    float m = -INFINITY, l = 0.0f;
    const int start = Ring ? max(0, pos + 1 - window) : 0;
    const int sg = kv_head * 2 + (lane >> 4);
    const int offset = 8 * kv_heads + kv_head * 128 + 4 * lane;
    for (int j = start; j <= pos; ++j) {
        const uint8_t* cell;
        if (scratch && j >= committed) cell = scratch + (j - committed) * stride;
        else if (Ring) cell = near + (j % capacity) * stride;
        else if (j < capacity) cell = near + j * stride;
        else cell = far + (j - capacity) * stride;
        const __half* scales = reinterpret_cast<const __half*>(cell);
        const float sk = __half2float(scales[sg]);
        const float sv = __half2float(scales[2 * kv_heads + sg]);
        const char4 k = *reinterpret_cast<const char4*>(cell + offset);
        const char4 value = *reinterpret_cast<const char4*>(cell + offset + 128 * kv_heads);
        const float score = attn_warp_reduce_sum(
            (query.x * k.x + query.y * k.y + query.z * k.z + query.w * k.w) * sk);
        const float next = fmaxf(m, score);
        const float alpha = __expf(m - next);
        const float prob = __expf(score - next);
        l = l * alpha + prob;
        const float beta = prob * sv;
        v.x = v.x * alpha + beta * value.x;
        v.y = v.y * alpha + beta * value.y;
        v.z = v.z * alpha + beta * value.z;
        v.w = v.w * alpha + beta * value.w;
        m = next;
    }
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    reinterpret_cast<float4*>(out)[idx] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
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
    // 순차 프리필(rows > 1, 연속 위치): (행, KV헤드) 블록 + GQA 그룹 워프.
    if (head_dim == 128 && !ancestor_mask && rows > 1 && rows <= 2048 && kv_scratch
        && committed_len >= -1 && q && out && positions && num_kv_heads > 0
        && num_q_heads >= num_kv_heads && (num_q_heads % num_kv_heads) == 0
        && blockDim.x <= 1024
        && static_cast<int32_t>(blockDim.x) == (num_q_heads / num_kv_heads) * 32
        && static_cast<int32_t>(gridDim.y) == num_kv_heads
        && row < rows && kv_ring && ring_cells > 0 && swa_window > 0
        && cell_bytes > 0 && (cell_bytes & 15) == 0) {
        const int32_t pos = positions[row];
        const int32_t committed = (committed_len < 0) ? positions[0] : committed_len;
        if (pos >= 0 && committed >= 0) {
            causal_attention_prefill_gqa<true>(q, out, kv_ring, nullptr, kv_scratch,
                row, q_head, num_q_heads, num_kv_heads, ring_cells, swa_window,
                committed, cell_bytes, pos);
        }
        return;
    }
    // M1과 순차 프리필은 조상 마스크 대신 연속 위치와 committed_len을 사용한다.
    if (head_dim == 128 && !ancestor_mask && row < rows && q_head < num_q_heads
        && blockDim.x <= 512 && num_kv_heads > 0 && num_q_heads >= num_kv_heads
        && (rows == 1 || (rows <= 64 && kv_scratch && committed_len >= -1))) {
        const int32_t pos = positions[row];
        const int32_t committed = (committed_len < 0)
            ? ((rows > 1) ? positions[0] : pos + 1)
            : committed_len;
        if (pos >= 0) {
            causal_attention<true>(q, out, kv_ring, nullptr, kv_scratch, pos,
                num_q_heads, num_kv_heads, ring_cells, swa_window,
                committed, cell_bytes);
        }
        return;
    }
    // DDTree 검증(조상 마스크): 확정 문맥은 워프 분할 고속 루프, 창 노드만 마스크.
    if (head_dim == 128 && ancestor_mask && kv_scratch && kv_ring && q && out && positions
        && rows > 1 && rows <= 32 && row < rows && q_head < num_q_heads
        && blockDim.x >= 32 && blockDim.x <= 512 && (blockDim.x & 31) == 0
        && num_kv_heads > 0 && num_q_heads >= num_kv_heads && (num_q_heads % num_kv_heads) == 0
        && ring_cells > 0 && swa_window > 0 && committed_len >= -1 && cell_bytes > 0
        && (cell_bytes & 15) == 0) {
        const int32_t pos = positions[row];
        const int32_t committed = (committed_len < 0) ? positions[0] : committed_len;
        if (pos >= 0 && committed >= 0) {
            tree_attention<true>(q, out, kv_ring, nullptr, kv_scratch, positions,
                ancestor_mask[row], rows, pos, num_q_heads, num_kv_heads, ring_cells,
                swa_window, committed, cell_bytes);
        }
        return;
    }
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
    // rows>1 검증창은 첫 행 위치(기확정 길이)가 커밋 경계다.
    const int64_t committed = (committed_len < 0)
        ? ((rows > 1) ? static_cast<int64_t>(positions[0])
                      : static_cast<int64_t>(pos) + 1)
        : static_cast<int64_t>(committed_len);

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

// ===== 프리필 BF16 Tensor Core 어텐션 보조 커널 =====
// Q FP32 [rows, heads, 128] → BF16 head-major [heads, m_pad, 128].
extern "C" __global__ void attn_q_to_bf16_kernel(
    const float* __restrict__ q, __nv_bfloat16* __restrict__ out,
    int32_t row_start, int32_t tile_rows, int32_t m_pad, int32_t num_heads
) {
    const int32_t m = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    const int32_t d = static_cast<int32_t>(threadIdx.x);
    if (m >= m_pad || head >= num_heads || d >= 128) return;
    __nv_bfloat16* dst =
        out + (static_cast<size_t>(head) * m_pad + m) * 128 + d;
    if (m < tile_rows) {
        const size_t src =
            (static_cast<size_t>(row_start + m) * num_heads + head) * 128 + d;
        *dst = __float2bfloat16_rn(q[src]);
    } else {
        *dst = __float2bfloat16_rn(0.0f);
    }
}

// INT8 KV 셀 → BF16. K는 [head][ctx_pad][128], V는 [head][128][ctx_pad] 레이아웃.
extern "C" __global__ void attn_kv_dequant_bf16_kernel(
    const uint8_t* __restrict__ hist0, const uint8_t* __restrict__ far,
    const uint8_t* __restrict__ scratch, __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out, int32_t ctx_pad, int32_t eff_ctx,
    int32_t key_start, int32_t committed, int32_t num_kv_heads,
    int32_t ring_cells, int32_t near_cells, int32_t is_swa, int32_t cell_bytes
) {
    const int32_t n = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    const int32_t d = static_cast<int32_t>(threadIdx.x);
    if (n >= ctx_pad || h >= num_kv_heads || d >= 128) return;
    const size_t k_idx = (static_cast<size_t>(h) * ctx_pad + n) * 128 + d;
    const size_t v_idx = (static_cast<size_t>(h) * 128 + d) * ctx_pad + n;
    if (n >= eff_ctx) {
        k_out[k_idx] = __float2bfloat16_rn(0.0f);
        v_out[v_idx] = __float2bfloat16_rn(0.0f);
        return;
    }
    const int64_t abs_j = static_cast<int64_t>(key_start) + n;
    const uint8_t* cell;
    if (abs_j >= committed) {
        cell = scratch + (abs_j - committed) * cell_bytes;
    } else if (is_swa != 0) {
        cell = hist0 + (abs_j % ring_cells) * cell_bytes;
    } else if (abs_j < near_cells) {
        cell = hist0 + abs_j * cell_bytes;
    } else {
        cell = far + (abs_j - near_cells) * cell_bytes;
    }
    const __half* scales = reinterpret_cast<const __half*>(cell);
    const int group = d >> 6;
    const float ks = __half2float(scales[h * 2 + group]);
    const float vs = __half2float(scales[2 * num_kv_heads + h * 2 + group]);
    const int8_t* kq = reinterpret_cast<const int8_t*>(
        cell + 8 * num_kv_heads + h * 128);
    const int8_t* vq = kq + num_kv_heads * 128;
    k_out[k_idx] = __float2bfloat16_rn(static_cast<float>(kq[d]) * ks);
    v_out[v_idx] = __float2bfloat16_rn(static_cast<float>(vq[d]) * vs);
}

// 컬럼메이저 S[head][ctx_pad][m_pad] FP32 → 마스크드 소프트맥스 → P BF16.
// L[head][m_pad]에는 정규화 분모(합)를 기록한다.
extern "C" __global__ void attn_softmax_mask_bf16_kernel(
    const float* __restrict__ s, __nv_bfloat16* __restrict__ p,
    float* __restrict__ l_out, int32_t tile_rows, int32_t m_pad,
    int32_t ctx_pad, int32_t eff_ctx, int32_t num_heads, int32_t row_start,
    int32_t start_pos, int32_t key_start, int32_t swa_window, int32_t is_swa
) {
    __shared__ float red[8][32];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t mx = tid & 31;
    const int32_t ky = tid >> 5;
    const int32_t head = static_cast<int32_t>(blockIdx.x);
    const int32_t m = static_cast<int32_t>(blockIdx.y) * 32 + mx;
    const bool m_ok = m < m_pad && head < num_heads;
    const bool row_valid = m < tile_rows && m_ok;
    const int32_t pos_row = start_pos + row_start + m;
    const size_t base =
        static_cast<size_t>(head) * static_cast<size_t>(ctx_pad) * m_pad + m;
    float local_max = -INFINITY;
    if (m_ok) {
        for (int32_t k = ky; k < ctx_pad; k += 8) {
            float sv = -INFINITY;
            if (row_valid && k < eff_ctx) {
                const int32_t abs_key = key_start + k;
                bool valid = abs_key <= pos_row;
                if (valid && is_swa != 0) {
                    valid = abs_key >= pos_row + 1 - swa_window;
                }
                if (valid) sv = s[base + static_cast<size_t>(k) * m_pad];
            }
            local_max = fmaxf(local_max, sv);
        }
    }
    red[ky][mx] = local_max;
    __syncthreads();
    float row_max = -INFINITY;
    if (m_ok) {
#pragma unroll
        for (int w = 0; w < 8; ++w) row_max = fmaxf(row_max, red[w][mx]);
    }
    __syncthreads();
    float local_sum = 0.0f;
    if (m_ok) {
        for (int32_t k = ky; k < ctx_pad; k += 8) {
            float pv = 0.0f;
            if (row_valid && k < eff_ctx) {
                const int32_t abs_key = key_start + k;
                bool valid = abs_key <= pos_row;
                if (valid && is_swa != 0) {
                    valid = abs_key >= pos_row + 1 - swa_window;
                }
                if (valid) {
                    const float sv = s[base + static_cast<size_t>(k) * m_pad];
                    pv = __expf(sv - row_max);
                }
            }
            p[base + static_cast<size_t>(k) * m_pad] = __float2bfloat16_rn(pv);
            local_sum += pv;
        }
    }
    red[ky][mx] = local_sum;
    __syncthreads();
    if (ky == 0 && m_ok) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += red[w][mx];
        l_out[static_cast<size_t>(head) * m_pad + m] = row_valid ? sum : 0.0f;
    }
}

// PV 결과 O[head][128][m_pad] FP32 + L → 최종 attn_out[rows, heads, 128].
extern "C" __global__ void attn_out_transpose_kernel(
    const float* __restrict__ o, const float* __restrict__ l_in,
    float* __restrict__ out, int32_t tile_rows, int32_t m_pad,
    int32_t num_heads, int32_t row_start
) {
    const int32_t m = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    const int32_t d = static_cast<int32_t>(threadIdx.x);
    if (m >= tile_rows || head >= num_heads || d >= 128) return;
    const float l = l_in[static_cast<size_t>(head) * m_pad + m];
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const float val =
        o[(static_cast<size_t>(head) * 128 + d) * m_pad + m] * inv;
    out[(static_cast<size_t>(row_start + m) * num_heads + head) * 128 + d] = val;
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
    // 순차 프리필(rows > 1, 연속 위치): (행, KV헤드) 블록 + GQA 그룹 워프.
    if (head_dim == 128 && !ancestor_mask && rows > 1 && rows <= 2048 && kv_scratch
        && committed_len >= -1 && q && out && positions
        && num_kv_heads > 0 && num_q_heads >= num_kv_heads
        && (num_q_heads % num_kv_heads) == 0 && blockDim.x <= 1024
        && static_cast<int32_t>(blockDim.x) == (num_q_heads / num_kv_heads) * 32
        && static_cast<int32_t>(gridDim.y) == num_kv_heads
        && row < rows && cell_bytes > 0 && (cell_bytes & 15) == 0
        && near_cells >= 0 && far_stage_cells >= 0
        && (near_cells == 0 || kv_near != nullptr)
        && (far_stage_cells == 0 || kv_far_staged != nullptr)) {
        const int32_t pos = positions[row];
        const int32_t committed = (committed_len < 0) ? positions[0] : committed_len;
        if (pos >= 0 && committed >= 0) {
            causal_attention_prefill_gqa<false>(q, out, kv_near, kv_far_staged, kv_scratch,
                row, q_head, num_q_heads, num_kv_heads, near_cells, 0,
                committed, cell_bytes, pos);
        }
        return;
    }
    // M1과 순차 프리필은 조상 마스크 대신 연속 위치와 committed_len을 사용한다.
    if (head_dim == 128 && !ancestor_mask && row < rows && q_head < num_q_heads
        && blockDim.x <= 512 && num_kv_heads > 0 && num_q_heads >= num_kv_heads
        && (rows == 1 || (rows <= 64 && kv_scratch && committed_len >= -1))) {
        const int32_t pos = positions[row];
        const int32_t committed = (committed_len < 0)
            ? ((rows > 1) ? positions[0] : pos + 1)
            : committed_len;
        if (pos >= 0) {
            causal_attention<false>(q, out, kv_near, kv_far_staged, kv_scratch, pos,
                num_q_heads, num_kv_heads, near_cells, 0, committed, cell_bytes);
        }
        return;
    }
    // DDTree 검증(조상 마스크): 확정 문맥은 워프 분할 고속 루프, 창 노드만 마스크.
    if (head_dim == 128 && ancestor_mask && kv_scratch && q && out && positions
        && rows > 1 && rows <= 32 && row < rows && q_head < num_q_heads
        && blockDim.x >= 32 && blockDim.x <= 512 && (blockDim.x & 31) == 0
        && num_kv_heads > 0 && num_q_heads >= num_kv_heads && (num_q_heads % num_kv_heads) == 0
        && committed_len >= -1 && cell_bytes > 0 && (cell_bytes & 15) == 0
        && near_cells >= 0 && far_stage_cells >= 0
        && (near_cells == 0 || kv_near != nullptr)
        && (far_stage_cells == 0 || kv_far_staged != nullptr)) {
        const int32_t pos = positions[row];
        int32_t committed = (committed_len < 0) ? positions[0] : committed_len;
        if (committed > near_cells + far_stage_cells) committed = near_cells + far_stage_cells;
        if (pos >= 0 && committed >= 0) {
            tree_attention<false>(q, out, kv_near, kv_far_staged, kv_scratch, positions,
                ancestor_mask[row], rows, pos, num_q_heads, num_kv_heads, near_cells,
                0, committed, cell_bytes);
        }
        return;
    }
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
    // rows>1 검증창은 첫 행 위치(기확정 길이)가 커밋 경계다.
    const int64_t committed = (committed_len < 0)
        ? ((rows > 1) ? static_cast<int64_t>(positions[0])
                      : static_cast<int64_t>(pos) + 1)
        : static_cast<int64_t>(committed_len);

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

// ===== Split-KV(FlashDecoding) 검증/디코드 어텐션 =====
// M=1..16, head_dim=128, GQA 그룹(1..32)에서 KV 시퀀스를 16개 split으로
// 나눠 여러 CTA가 부분 (m_i, l_i, o_i)를 계산하고 리덕션 커널이 합산한다.
// 한 CTA가 (row, kv_head, split)을 맡고, GQA 그룹의 Q 헤드마다 워프 1개가
// 같은 KV 셀을 읽어 L1에서 KV 트래픽을 공유한다. 선할당 스크래치 레이아웃은
// Rust `attn_ref.rs`의 상수와 1:1로 맞춘다.

#define ATTN_SPLITKV_MAX_ROWS 16
#define ATTN_SPLITKV_MAX_Q_HEADS 32
#define ATTN_SPLITKV_SPLITS 16
#define ATTN_SPLITKV_MIN_KV_LEN 512
#define ATTN_SPLITKV_HEAD_DIM 128
#define ATTN_SPLITKV_O_FLOATS \
    (ATTN_SPLITKV_MAX_ROWS * ATTN_SPLITKV_MAX_Q_HEADS * ATTN_SPLITKV_SPLITS * ATTN_SPLITKV_HEAD_DIM)
#define ATTN_SPLITKV_STATS_FLOATS \
    (ATTN_SPLITKV_MAX_ROWS * ATTN_SPLITKV_MAX_Q_HEADS * ATTN_SPLITKV_SPLITS)

__device__ __forceinline__ void attn_splitkv_range(
    int64_t kv_len, int32_t split, int64_t& start, int64_t& end
) {
    if (kv_len < ATTN_SPLITKV_MIN_KV_LEN) {
        if (split == 0) {
            start = 0;
            end = kv_len;
        } else {
            start = 0;
            end = 0;
        }
        return;
    }
    const int64_t per =
        (kv_len + static_cast<int64_t>(ATTN_SPLITKV_SPLITS) - 1) /
        static_cast<int64_t>(ATTN_SPLITKV_SPLITS);
    start = static_cast<int64_t>(split) * per;
    if (start > kv_len) {
        start = kv_len;
    }
    end = start + per;
    if (end > kv_len) {
        end = kv_len;
    }
}

template <bool Ring>
__device__ __forceinline__ const uint8_t* attn_splitkv_cell(
    const uint8_t* __restrict__ hist0,
    const uint8_t* __restrict__ far,
    const uint8_t* __restrict__ scratch,
    int32_t rows,
    int32_t committed,
    int64_t valid_end,
    int64_t near_cells,
    int64_t far_stage_cells,
    int64_t ring_cells,
    int64_t j,
    int32_t cell_bytes
) {
    if (Ring) {
        if (scratch != nullptr && j >= static_cast<int64_t>(committed)) {
            const int64_t idx = j - static_cast<int64_t>(committed);
            if (idx < 0 || idx >= static_cast<int64_t>(rows)) {
                return nullptr;
            }
            return scratch + idx * static_cast<int64_t>(cell_bytes);
        }
        if (j < 0 || j >= static_cast<int64_t>(committed)) {
            return nullptr;
        }
        return hist0 + (j % ring_cells) * static_cast<int64_t>(cell_bytes);
    }
    if (j < valid_end) {
        if (j < near_cells) {
            if (hist0 == nullptr) {
                return nullptr;
            }
            return hist0 + j * static_cast<int64_t>(cell_bytes);
        }
        if (j < near_cells + far_stage_cells) {
            if (far == nullptr) {
                return nullptr;
            }
            return far + (j - near_cells) * static_cast<int64_t>(cell_bytes);
        }
        return nullptr;
    }
    if (scratch != nullptr && j >= static_cast<int64_t>(committed)) {
        const int64_t idx = j - static_cast<int64_t>(committed);
        if (idx < 0 || idx >= static_cast<int64_t>(rows)) {
            return nullptr;
        }
        return scratch + idx * static_cast<int64_t>(cell_bytes);
    }
    return nullptr;
}

template <bool Ring>
__device__ __forceinline__ void attn_splitkv_scan(
    const float* __restrict__ q,
    const uint8_t* __restrict__ hist0,
    const uint8_t* __restrict__ far,
    const uint8_t* __restrict__ scratch,
    const int32_t* __restrict__ positions,
    float* __restrict__ partials,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t ring_cells,
    int32_t swa_window,
    int32_t near_cells,
    int32_t far_stage_cells,
    int32_t committed_len,
    int32_t cell_bytes
) {
    const int32_t split = static_cast<int32_t>(blockIdx.x);
    const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
    const int32_t row = static_cast<int32_t>(blockIdx.z);
    if (split >= ATTN_SPLITKV_SPLITS || row >= rows || row >= ATTN_SPLITKV_MAX_ROWS ||
        kv_head < 0 || kv_head >= num_kv_heads || num_q_heads <= 0 ||
        num_q_heads > ATTN_SPLITKV_MAX_Q_HEADS ||
        (num_q_heads % num_kv_heads) != 0 || positions == nullptr || partials == nullptr) {
        return;
    }
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t group = num_q_heads / num_kv_heads;
    if (warp >= group) {
        return;
    }
    const int32_t q_head = kv_head * group + warp;
    if (q_head >= num_q_heads) {
        return;
    }
    const int32_t pos = positions[row];
    if (pos < 0) {
        return;
    }
    // CUDA Graph 호환: committed_len == -1이면 device positions에서 유도한다.
    const int32_t committed = (committed_len < 0)
        ? ((rows > 1) ? positions[0] : pos + 1)
        : committed_len;

    int64_t key_start = 0;
    int64_t key_end = -1;
    if (Ring) {
        int64_t lo = static_cast<int64_t>(pos) - static_cast<int64_t>(swa_window) + 1;
        if (lo < 0) {
            lo = 0;
        }
        int64_t ring_lo =
            static_cast<int64_t>(committed) - static_cast<int64_t>(ring_cells);
        if (ring_lo < 0) {
            ring_lo = 0;
        }
        if (lo < ring_lo) {
            lo = ring_lo;
        }
        key_start = lo;
        key_end = static_cast<int64_t>(pos);
    } else {
        const int64_t capacity =
            static_cast<int64_t>(near_cells) + static_cast<int64_t>(far_stage_cells);
        int64_t valid_end = static_cast<int64_t>(committed);
        const int64_t causal_end = static_cast<int64_t>(pos) + 1;
        if (valid_end > causal_end) {
            valid_end = causal_end;
        }
        if (valid_end > capacity) {
            valid_end = capacity;
        }
        if (valid_end < 0) {
            valid_end = 0;
        }
        key_start = 0;
        if (scratch != nullptr && pos >= committed) {
            key_end = static_cast<int64_t>(pos);
        } else {
            key_end = valid_end - 1;
        }
    }
    const int64_t kv_len = (key_end >= key_start) ? (key_end - key_start + 1) : 0;
    int64_t range_start = 0;
    int64_t range_end = 0;
    attn_splitkv_range(kv_len, split, range_start, range_end);

    const int64_t head_idx =
        (static_cast<int64_t>(row) * num_q_heads + q_head) * ATTN_SPLITKV_SPLITS + split;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m = -INFINITY;
    float l = 0.0f;
    if (range_start < range_end) {
        const int64_t q_vec_idx =
            (static_cast<int64_t>(row) * num_q_heads + q_head) * 32 + lane;
        const float4 query = reinterpret_cast<const float4*>(q)[q_vec_idx];
        const int32_t sg = kv_head * 2 + (lane >> 4);
        const int32_t offset = 8 * num_kv_heads + kv_head * ATTN_SPLITKV_HEAD_DIM + 4 * lane;
        int64_t valid_end = 0;
        if (!Ring) {
            valid_end = static_cast<int64_t>(committed);
            const int64_t causal_end = static_cast<int64_t>(pos) + 1;
            if (valid_end > causal_end) {
                valid_end = causal_end;
            }
            const int64_t capacity =
                static_cast<int64_t>(near_cells) + static_cast<int64_t>(far_stage_cells);
            if (valid_end > capacity) {
                valid_end = capacity;
            }
            if (valid_end < 0) {
                valid_end = 0;
            }
        }
        const int64_t ring_cells_i64 = static_cast<int64_t>(ring_cells);
        const int64_t near_cells_i64 = static_cast<int64_t>(near_cells);
        const int64_t far_stage_i64 = static_cast<int64_t>(far_stage_cells);
        for (int64_t k = range_start; k < range_end; ++k) {
            const int64_t j = key_start + k;
            const uint8_t* cell = attn_splitkv_cell<Ring>(
                hist0, far, scratch, rows, committed, valid_end, near_cells_i64,
                far_stage_i64, ring_cells_i64, j, cell_bytes);
            if (cell == nullptr) {
                continue;
            }
            const __half* scales = reinterpret_cast<const __half*>(cell);
            const float sk = __half2float(scales[sg]);
            const float sv = __half2float(scales[2 * num_kv_heads + sg]);
            const char4 kc = *reinterpret_cast<const char4*>(cell + offset);
            const char4 vc =
                *reinterpret_cast<const char4*>(cell + offset + ATTN_SPLITKV_HEAD_DIM * num_kv_heads);
            const float score = attn_warp_reduce_sum(
                (query.x * kc.x + query.y * kc.y + query.z * kc.z + query.w * kc.w) * sk);
            const float next = fmaxf(m, score);
            const float alpha = __expf(m - next);
            const float prob = __expf(score - next);
            l = l * alpha + prob;
            const float beta = prob * sv;
            v.x = v.x * alpha + beta * static_cast<float>(vc.x);
            v.y = v.y * alpha + beta * static_cast<float>(vc.y);
            v.z = v.z * alpha + beta * static_cast<float>(vc.z);
            v.w = v.w * alpha + beta * static_cast<float>(vc.w);
            m = next;
        }
    }
    float* p_o = partials + head_idx * ATTN_SPLITKV_HEAD_DIM;
    reinterpret_cast<float4*>(p_o)[lane] = v;
    if (lane == 0) {
        float* p_m = partials + ATTN_SPLITKV_O_FLOATS + head_idx;
        float* p_l =
            partials + ATTN_SPLITKV_O_FLOATS + ATTN_SPLITKV_STATS_FLOATS + head_idx;
        *p_m = m;
        *p_l = l;
    }
}

extern "C" __global__ void attn_swa_splitkv_i8_kernel(
    const float* __restrict__ q,
    float* __restrict__ out,
    const uint8_t* __restrict__ kv_ring,
    const uint8_t* __restrict__ kv_scratch,
    const int32_t* __restrict__ positions,
    float* __restrict__ partials,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t ring_cells,
    int32_t swa_window,
    int32_t committed_len,
    int32_t cell_bytes
) {
    if (out == nullptr || kv_ring == nullptr || head_dim != ATTN_SPLITKV_HEAD_DIM ||
        ring_cells <= 0 || swa_window <= 0 || cell_bytes <= 0 || (cell_bytes & 15) != 0) {
        return;
    }
    attn_splitkv_scan<true>(
        q, kv_ring, nullptr, kv_scratch, positions, partials, rows, num_q_heads,
        num_kv_heads, ring_cells, swa_window, 0, 0, committed_len, cell_bytes);
}

extern "C" __global__ void attn_global_splitkv_i8_kernel(
    const float* __restrict__ q,
    float* __restrict__ out,
    const uint8_t* __restrict__ kv_near,
    const uint8_t* __restrict__ kv_far_staged,
    const uint8_t* __restrict__ kv_scratch,
    const int32_t* __restrict__ positions,
    float* __restrict__ partials,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t near_cells,
    int32_t far_stage_cells,
    int32_t committed_len,
    int32_t cell_bytes
) {
    if (out == nullptr || head_dim != ATTN_SPLITKV_HEAD_DIM || near_cells < 0 ||
        far_stage_cells < 0 || cell_bytes <= 0 || (cell_bytes & 15) != 0) {
        return;
    }
    attn_splitkv_scan<false>(
        q, kv_near, kv_far_staged, kv_scratch, positions, partials, rows, num_q_heads,
        num_kv_heads, 0, 0, near_cells, far_stage_cells, committed_len, cell_bytes);
}

extern "C" __global__ void attn_splitkv_reduce_kernel(
    const float* __restrict__ partials,
    float* __restrict__ out,
    int32_t rows,
    int32_t num_q_heads,
    int32_t head_dim
) {
    const int32_t q_head = static_cast<int32_t>(blockIdx.x);
    const int32_t row = static_cast<int32_t>(blockIdx.y);
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    if (partials == nullptr || out == nullptr || row >= rows ||
        row >= ATTN_SPLITKV_MAX_ROWS || q_head >= num_q_heads ||
        num_q_heads <= 0 || num_q_heads > ATTN_SPLITKV_MAX_Q_HEADS ||
        head_dim != ATTN_SPLITKV_HEAD_DIM || lane >= 32) {
        return;
    }
    const int64_t head_base =
        (static_cast<int64_t>(row) * num_q_heads + q_head) * ATTN_SPLITKV_SPLITS;
    const float* pm = partials + ATTN_SPLITKV_O_FLOATS + head_base;
    const float* pl =
        partials + ATTN_SPLITKV_O_FLOATS + ATTN_SPLITKV_STATS_FLOATS + head_base;
    float peak = -INFINITY;
#pragma unroll
    for (int32_t s = 0; s < ATTN_SPLITKV_SPLITS; ++s) {
        if (pl[s] > 0.0f) {
            peak = fmaxf(peak, pm[s]);
        }
    }
    const int64_t out_vec_idx =
        (static_cast<int64_t>(row) * num_q_heads + q_head) * 32 + lane;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (peak == -INFINITY) {
        reinterpret_cast<float4*>(out)[out_vec_idx] = acc;
        return;
    }
    float denom = 0.0f;
#pragma unroll
    for (int32_t s = 0; s < ATTN_SPLITKV_SPLITS; ++s) {
        const float ls = pl[s];
        if (ls <= 0.0f) {
            continue;
        }
        const float w = __expf(pm[s] - peak);
        denom += ls * w;
        const float4 o =
            reinterpret_cast<const float4*>(
                partials + (head_base + s) * ATTN_SPLITKV_HEAD_DIM)[lane];
        acc.x += o.x * w;
        acc.y += o.y * w;
        acc.z += o.z * w;
        acc.w += o.w * w;
    }
    const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    acc.x *= inv;
    acc.y *= inv;
    acc.z *= inv;
    acc.w *= inv;
    reinterpret_cast<float4*>(out)[out_vec_idx] = acc;
}

// ===== 텐서코어(mma.sync f16) 디코드·검증 공용 어텐션 =====
// M=1 디코드와 선형/트리(DDTree) 검증이 같은 커널·같은 정규(canonical) 누산 구조를
// 써서 T=0 출력이 비트 단위로 일치한다. GQA 그룹 16(= mma M 16행)을 전제로 한다.
//
// - A-타일 = (행 row, KV 헤드 h)의 Q 16헤드 × 128차원(FP16), 키 타일 = 절대 위치
//   16키 [16t, 16t+15]. S = Q·K^T와 O += P'·V 모두 m16n8k16(FP32 누산).
// - 청크 = 절대 타일 구간 [c·tpc, (c+1)·tpc). tpc는 행의 (start, pos)만으로 정해지는
//   4 이상의 2의 거듭제곱(청크 수 ≤ 16)이므로 M=1과 검증에서 같다.
// - 블록 = (청크 슬롯, KV 헤드, 행), 4워프. 워프 w는 청크 안의 타일 t ≡ w (mod 4)를
//   위치 순서대로 온라인 소프트맥스로 누산하고, 블록 끝에서 워프 0..3 순서로 병합해
//   청크 부분합 (m, l, O)을 split-KV 스크래치에 기록한다. 이어서
//   `attn_splitkv_reduce_kernel`이 청크 0..15 순서로 최종 병합한다.
// - 키 셀: 확정 위치(< committed)는 링/Near/Far, 창 위치는 조상 비트마스크로 고른
//   WindowKvScratch 행(트리) 또는 `scratch[j - committed]`(선형).
//   K/V INT8 → FP16 변환은 정확(정수)하다.
#define AMMA_WARPS 4
#define AMMA_MAX_CHUNKS 16

__device__ __forceinline__ void amma_m16n8k16(float (&c)[4], const uint32_t (&a)[4],
                                              uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// x(=원본 ^ 0x80808080)의 바이트 쌍을 정확한 half2 정수로 변환한다(sel: 0x4140/0x4342).
__device__ __forceinline__ uint32_t amma_i8x2_to_h2(uint32_t x, uint32_t sel) {
    const uint32_t h = __byte_perm(x, 0x64646464u, sel);
    const __half2 r = __hsub2(*reinterpret_cast<const __half2*>(&h),
                              __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480)));
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ uint32_t amma_pack_h2(float lo, float hi) {
    const __half2 r = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&r);
}

struct AmmaSmem {
    float o[AMMA_WARPS - 1][16][128];
    float m[AMMA_WARPS - 1][16];
    float l[AMMA_WARPS - 1][16];
    const uint8_t* ptr[AMMA_WARPS][16];
};

template <bool SPARSE>
__device__ __forceinline__ void attn_mma_i8_body(
    const float* __restrict__ q,
    const uint8_t* __restrict__ hist0,
    const uint8_t* __restrict__ far,
    const uint8_t* __restrict__ scratch,
    const int32_t* __restrict__ positions,
    const uint32_t* __restrict__ ancestor_mask,
    const uint16_t* __restrict__ keep_blocks,
    float* __restrict__ partials,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t ring_cells,
    int32_t window,
    int32_t near_cells,
    int32_t far_cells,
    int32_t committed_len,
    int32_t cell_bytes,
    const uint8_t* __restrict__ staged_kv
) {
    __shared__ AmmaSmem sm;
    const int slot = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int row = static_cast<int>(blockIdx.z);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    if (row >= rows || rows > ATTN_SPLITKV_MAX_ROWS || num_q_heads != num_kv_heads * 16
        || num_q_heads > ATTN_SPLITKV_MAX_Q_HEADS || kvh >= num_kv_heads) {
        return;
    }
    const bool ring = ring_cells > 0;
    const int pos = positions[row];
    int committed = (committed_len < 0) ? ((rows > 1) ? positions[0] : pos + 1) : committed_len;
    if (!ring && committed > near_cells + far_cells) committed = near_cells + far_cells;
    int start = 0;
    if (ring) start = max(max(0, pos + 1 - window), committed - ring_cells);

    // Sparse 모드(1M Far 오프로딩): keep_blocks[kvh * 256]의 선별 64-토큰 블록 + 꼬리 부분 블록만 순회.
    const uint16_t* kb = SPARSE ? (keep_blocks + static_cast<int64_t>(kvh) * 256) : nullptr;
    const int n_keep_tiles = SPARSE ? (static_cast<int>(kb[0]) * 4) : 0;
    const int tail_lo = SPARSE ? ((committed / 64) * 4) : 0;
    const int t_lo = SPARSE ? 0 : (start >> 4);
    const int t_hi = SPARSE ? (n_keep_tiles + max(0, (pos >> 4) - tail_lo)) : (pos >> 4);
    int tpc = 4;
    while ((t_hi / tpc) - (t_lo / tpc) + 1 > AMMA_MAX_CHUNKS) tpc <<= 1;
    const int c = t_lo / tpc + slot;
    const bool active = pos >= 0 && start <= pos && c <= t_hi / tpc;
    const int qh0 = kvh * 16;
    const int64_t stat_base = static_cast<int64_t>(row) * num_q_heads;
    if (!active) {
        if (threadIdx.x < 16) {
            const int64_t hi = (stat_base + qh0 + threadIdx.x) * ATTN_SPLITKV_SPLITS + slot;
            partials[ATTN_SPLITKV_O_FLOATS + hi] = -INFINITY;
            partials[ATTN_SPLITKV_O_FLOATS + ATTN_SPLITKV_STATS_FLOATS + hi] = 0.0f;
        }
        return;
    }

    // Q A-프래그먼트: k-스텝 s의 레인 t4 원소 (2t4,2t4+1,2t4+8,2t4+9) ↔
    // 차원 64·(s>>2) + 16·t4 + 4·(s&3) + {0,1,2,3}. 행 g/g+8 = 그룹 내 헤드.
    uint32_t qa[8][4];
    {
        const float* q0 = q + (static_cast<int64_t>(row) * num_q_heads + qh0 + g) * 128;
        const float* q1 = q0 + 8 * 128;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int d = 64 * (s >> 2) + 16 * t4 + 4 * (s & 3);
            const float4 x = *reinterpret_cast<const float4*>(q0 + d);
            const float4 y = *reinterpret_cast<const float4*>(q1 + d);
            qa[s][0] = amma_pack_h2(x.x, x.y);
            qa[s][1] = amma_pack_h2(y.x, y.y);
            qa[s][2] = amma_pack_h2(x.z, x.w);
            qa[s][3] = amma_pack_h2(y.z, y.w);
        }
    }
    const int k_off = 8 * num_kv_heads + kvh * 128;
    const int v_off = k_off + 128 * num_kv_heads;
    const int sk_off = 4 * kvh;
    const int sv_off = 4 * num_kv_heads + 4 * kvh;
    const uint32_t tree_mask = (ancestor_mask != nullptr) ? ancestor_mask[row] : 0u;

    float o[16][4];
#pragma unroll
    for (int u = 0; u < 16; ++u) o[u][0] = o[u][1] = o[u][2] = o[u][3] = 0.0f;
    float mrow[2] = {-INFINITY, -INFINITY};
    float lrow[2] = {0.0f, 0.0f};

    const int t_end = min((c + 1) * tpc - 1, t_hi);
    for (int ti = c * tpc + warp; ti <= t_end; ti += AMMA_WARPS) {
        if (ti < t_lo) continue;
        const int t = SPARSE
            ? ((ti < n_keep_tiles)
                ? (static_cast<int>(kb[1 + (ti >> 2)]) * 4 + (ti & 3))
                : (tail_lo + (ti - n_keep_tiles)))
            : ti;
        // 레인 0..15가 키 16t+lane의 셀 주소를 구한다(무효면 nullptr).
        if (lane < 16) {
            const uint8_t* p = nullptr;
            if (SPARSE && ti < n_keep_tiles) {
                p = staged_kv
                    + ((static_cast<int64_t>(kvh) * 256 * 64) + ti * 16 + lane) * cell_bytes;
            } else {
                const int j = t * 16 + lane;
                if (j >= start && j <= pos) {
                    if (j < committed) {
                        if (ring) p = hist0 + static_cast<int64_t>(j % ring_cells) * cell_bytes;
                        else if (j < near_cells) p = hist0 + static_cast<int64_t>(j) * cell_bytes;
                        else p = far + static_cast<int64_t>(j - near_cells) * cell_bytes;
                    } else if (scratch != nullptr) {
                        if (ancestor_mask != nullptr) {
                            for (int n = 0; n < rows; ++n) {
                                if (((tree_mask >> n) & 1u) != 0u && positions[n] == j) {
                                    p = scratch + static_cast<int64_t>(n) * cell_bytes;
                                    break;
                                }
                            }
                        } else if (j - committed < rows) {
                            p = scratch + static_cast<int64_t>(j - committed) * cell_bytes;
                        }
                    }
                }
            }
            sm.ptr[warp][lane] = p;
        }
        __syncwarp();
        // S = Q·K^T (반쪽 차원별 누산: 0..63 / 64..127)
        float sc[2][2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const uint8_t* pk = sm.ptr[warp][nt * 8 + g];
            uint4 kw[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
            if (pk != nullptr) {
                kw[0] = *reinterpret_cast<const uint4*>(pk + k_off + 16 * t4);
                kw[1] = *reinterpret_cast<const uint4*>(pk + k_off + 64 + 16 * t4);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                sc[h][nt][0] = sc[h][nt][1] = sc[h][nt][2] = sc[h][nt][3] = 0.0f;
                const uint32_t w4[4] = {kw[h].x ^ 0x80808080u, kw[h].y ^ 0x80808080u,
                                        kw[h].z ^ 0x80808080u, kw[h].w ^ 0x80808080u};
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    amma_m16n8k16(sc[h][nt], qa[h * 4 + sub],
                                  amma_i8x2_to_h2(w4[sub], 0x4140u),
                                  amma_i8x2_to_h2(w4[sub], 0x4342u));
                }
            }
        }
        // 레인 키 e: 0→2t4, 1→2t4+1, 2→8+2t4, 3→9+2t4
        float sk0[4], sk1[4], sv0[4], sv1[4];
        uint2 vw[4][2];
        bool valid[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint8_t* pv = sm.ptr[warp][(e >> 1) * 8 + 2 * t4 + (e & 1)];
            valid[e] = pv != nullptr;
            if (pv != nullptr) {
                const __half2 ks = *reinterpret_cast<const __half2*>(pv + sk_off);
                const __half2 vs = *reinterpret_cast<const __half2*>(pv + sv_off);
                sk0[e] = __low2float(ks); sk1[e] = __high2float(ks);
                sv0[e] = __low2float(vs); sv1[e] = __high2float(vs);
                vw[e][0] = *reinterpret_cast<const uint2*>(pv + v_off + 8 * g);
                vw[e][1] = *reinterpret_cast<const uint2*>(pv + v_off + 64 + 8 * g);
            } else {
                sk0[e] = sk1[e] = sv0[e] = sv1[e] = 0.0f;
                vw[e][0] = vw[e][1] = make_uint2(0u, 0u);
            }
        }
        // 점수·온라인 소프트맥스(행 r: 0=헤드 g, 1=헤드 g+8)
        float p[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int e = nt * 2 + (i & 1);
                const float s = fmaf(sk1[e], sc[1][nt][i], sk0[e] * sc[0][nt][i]);
                p[nt][i] = valid[e] ? s : -INFINITY;
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float tmax = fmaxf(fmaxf(p[0][2 * r], p[0][2 * r + 1]),
                               fmaxf(p[1][2 * r], p[1][2 * r + 1]));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float mn = fmaxf(mrow[r], tmax);
            float alpha = 1.0f;
            if (mn == -INFINITY) {
                p[0][2 * r] = p[0][2 * r + 1] = p[1][2 * r] = p[1][2 * r + 1] = 0.0f;
            } else {
                alpha = __expf(mrow[r] - mn);
                p[0][2 * r] = __expf(p[0][2 * r] - mn);
                p[0][2 * r + 1] = __expf(p[0][2 * r + 1] - mn);
                p[1][2 * r] = __expf(p[1][2 * r] - mn);
                p[1][2 * r + 1] = __expf(p[1][2 * r + 1] - mn);
            }
            mrow[r] = mn;
            lrow[r] = lrow[r] * alpha
                + ((p[0][2 * r] + p[0][2 * r + 1]) + (p[1][2 * r] + p[1][2 * r + 1]));
#pragma unroll
            for (int u = 0; u < 16; ++u) {
                o[u][2 * r] *= alpha;
                o[u][2 * r + 1] *= alpha;
            }
        }
        // O += P'·V: P'_h = p·sv_h (반쪽 차원 h의 V 스케일), 출력 n-타일 u는
        // 차원 64·(u>>3) + 8·n + (u&7) (B 열 n = g, C 열 n = 2t4/2t4+1).
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float* sv = h ? sv1 : sv0;
            uint32_t pa[4];
            pa[0] = amma_pack_h2(p[0][0] * sv[0], p[0][1] * sv[1]);
            pa[1] = amma_pack_h2(p[0][2] * sv[0], p[0][3] * sv[1]);
            pa[2] = amma_pack_h2(p[1][0] * sv[2], p[1][1] * sv[3]);
            pa[3] = amma_pack_h2(p[1][2] * sv[2], p[1][3] * sv[3]);
            const uint32_t x0[2] = {vw[0][h].x ^ 0x80808080u, vw[0][h].y ^ 0x80808080u};
            const uint32_t x1[2] = {vw[1][h].x ^ 0x80808080u, vw[1][h].y ^ 0x80808080u};
            const uint32_t x2[2] = {vw[2][h].x ^ 0x80808080u, vw[2][h].y ^ 0x80808080u};
            const uint32_t x3[2] = {vw[3][h].x ^ 0x80808080u, vw[3][h].y ^ 0x80808080u};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t sel = static_cast<uint32_t>((j & 3) | ((4 + (j & 3)) << 4));
                const uint32_t b01 = amma_i8x2_to_h2(__byte_perm(x0[j >> 2], x1[j >> 2], sel), 0x4140u);
                const uint32_t b23 = amma_i8x2_to_h2(__byte_perm(x2[j >> 2], x3[j >> 2], sel), 0x4140u);
                amma_m16n8k16(o[h * 8 + j], pa, b01, b23);
            }
        }
        __syncwarp();
    }
    lrow[0] += __shfl_xor_sync(0xffffffffu, lrow[0], 1);
    lrow[0] += __shfl_xor_sync(0xffffffffu, lrow[0], 2);
    lrow[1] += __shfl_xor_sync(0xffffffffu, lrow[1], 1);
    lrow[1] += __shfl_xor_sync(0xffffffffu, lrow[1], 2);

    // 블록 병합(워프 0..3 고정 순서). 레인 차원: 64h + 16t4 + {j, 8+j}.
    if (warp > 0) {
#pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int d = 64 * (u >> 3) + 16 * t4 + (u & 7);
            sm.o[warp - 1][g][d] = o[u][0];
            sm.o[warp - 1][g][d + 8] = o[u][1];
            sm.o[warp - 1][g + 8][d] = o[u][2];
            sm.o[warp - 1][g + 8][d + 8] = o[u][3];
        }
        if (t4 == 0) {
            sm.m[warp - 1][g] = mrow[0];
            sm.m[warp - 1][g + 8] = mrow[1];
            sm.l[warp - 1][g] = lrow[0];
            sm.l[warp - 1][g + 8] = lrow[1];
        }
    }
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int hd = g + 8 * r;
        float peak = mrow[r];
#pragma unroll
        for (int w = 0; w < AMMA_WARPS - 1; ++w) peak = fmaxf(peak, sm.m[w][hd]);
        const int64_t hi = (stat_base + qh0 + hd) * ATTN_SPLITKV_SPLITS + slot;
        float* po = partials + hi * 128;
        if (peak == -INFINITY) {
            if (t4 == 0) {
                partials[ATTN_SPLITKV_O_FLOATS + hi] = -INFINITY;
                partials[ATTN_SPLITKV_O_FLOATS + ATTN_SPLITKV_STATS_FLOATS + hi] = 0.0f;
            }
            continue;
        }
        const float e0 = (mrow[r] == -INFINITY) ? 0.0f : __expf(mrow[r] - peak);
        float ew[AMMA_WARPS - 1];
        float l = lrow[r] * e0;
#pragma unroll
        for (int w = 0; w < AMMA_WARPS - 1; ++w) {
            ew[w] = (sm.m[w][hd] == -INFINITY) ? 0.0f : __expf(sm.m[w][hd] - peak);
            l += sm.l[w][hd] * ew[w];
        }
#pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int d = 64 * (u >> 3) + 16 * t4 + (u & 7);
            float a0 = o[u][2 * r] * e0;
            float a1 = o[u][2 * r + 1] * e0;
#pragma unroll
            for (int w = 0; w < AMMA_WARPS - 1; ++w) {
                a0 += sm.o[w][hd][d] * ew[w];
                a1 += sm.o[w][hd][d + 8] * ew[w];
            }
            po[d] = a0;
            po[d + 8] = a1;
        }
        if (t4 == 0) {
            partials[ATTN_SPLITKV_O_FLOATS + hi] = peak;
            partials[ATTN_SPLITKV_O_FLOATS + ATTN_SPLITKV_STATS_FLOATS + hi] = l;
        }
    }
}

extern "C" __global__ void __launch_bounds__(AMMA_WARPS * 32) attn_mma_i8_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ hist0,
    const uint8_t* __restrict__ far,
    const uint8_t* __restrict__ scratch,
    const int32_t* __restrict__ positions,
    const uint32_t* __restrict__ ancestor_mask,
    float* __restrict__ partials,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t ring_cells,
    int32_t window,
    int32_t near_cells,
    int32_t far_cells,
    int32_t committed_len,
    int32_t cell_bytes
) {
    attn_mma_i8_body<false>(
        q, hist0, far, scratch, positions, ancestor_mask, nullptr, partials,
        rows, num_q_heads, num_kv_heads, ring_cells, window, near_cells, far_cells,
        committed_len, cell_bytes, nullptr);
}

extern "C" __global__ void __launch_bounds__(AMMA_WARPS * 32) attn_mma_i8_sparse_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ hist0,
    const uint8_t* __restrict__ far,
    const uint8_t* __restrict__ scratch,
    const int32_t* __restrict__ positions,
    const uint32_t* __restrict__ ancestor_mask,
    const uint16_t* __restrict__ keep_blocks,
    float* __restrict__ partials,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t ring_cells,
    int32_t window,
    int32_t near_cells,
    int32_t far_cells,
    int32_t committed_len,
    int32_t cell_bytes,
    const uint8_t* __restrict__ staged_kv
) {
    attn_mma_i8_body<true>(
        q, hist0, far, scratch, positions, ancestor_mask, keep_blocks, partials,
        rows, num_q_heads, num_kv_heads, ring_cells, window, near_cells, far_cells,
        committed_len, cell_bytes, staged_kv);
}

// ===== 멀티행 KV 재사용 텐서코어 어텐션 (rows >= 2, 비희소 Near/SWA 경로) =====
// 기존 `attn_mma_i8_kernel`은 (청크 슬롯, KV 헤드, 행) 그리드라 M=16 검증에서 같은 히스토리 KV를
// 16번 중복해 읽는다. 이 커널은 CTA(8워프 = 256스레드)가 최대 8개 행을 맡고, 확정 히스토리 타일
// (모든 j < committed)의 16개 KV 셀을 CTA가 협력해 SMEM에 한 번만 적재한 뒤 8워프가 각자 행의
// Q 프래그먼트로 Q·K^T / P·V를 수행한다(KV 읽기 16× → 2×).
// - 워프 w = 행 r0+w 하나(자기 행의 qa/o/mrow/lrow만 레지스터 보유 → 추가 레지스터 0).
// - 청크 분할(tpc, 슬롯)은 행별로 기존 커널과 동일하게 정한다. CTA는 8행 청크 범위의 합집합을 순회하고
//   워프는 자기 행 범위 밖의 타일에서는 연산만 건너뛴다.
// - 창 타일(j >= committed 포함)은 행마다 트리 마스크/start가 다르므로 SMEM 없이 기존 방식으로
//   전역 포인터를 직접 읽는다. 부분합 레이아웃은 기존과 동일해 reduce/융합 경로와 호환된다.
// - 행 안의 타일 누산 순서는 4워프 병합 대신 순차(워프 1개)라 기존 커널과 부동소수점 반올림만 다르다.
#define AMR_WARPS 8
#define AMR_CELL_STRIDE 272
#define AMR_SK_OFF 256
#define AMR_SV_OFF 260

struct AmrSmem {
    alignas(16) uint8_t cell[2][16 * AMR_CELL_STRIDE];
    const uint8_t* ptr[AMR_WARPS][16];
};

struct AmrRange {
    int pos, start, t_first, t_end;
    bool active;
};

__device__ __forceinline__ AmrRange amr_range(
    int row, int slot, const int32_t* __restrict__ positions, int committed, int ring_cells,
    int window
) {
    AmrRange r;
    r.pos = positions[row];
    r.start = 0;
    if (ring_cells > 0) r.start = max(max(0, r.pos + 1 - window), committed - ring_cells);
    const int t_lo = r.start >> 4;
    const int t_hi = r.pos >> 4;
    int tpc = 4;
    while ((t_hi / tpc) - (t_lo / tpc) + 1 > AMMA_MAX_CHUNKS) tpc <<= 1;
    const int c = t_lo / tpc + slot;
    r.active = r.pos >= 0 && r.start <= r.pos && c <= t_hi / tpc;
    r.t_first = max(c * tpc, t_lo);
    r.t_end = min((c + 1) * tpc - 1, t_hi);
    return r;
}

extern "C" __global__ void __launch_bounds__(AMR_WARPS * 32) attn_mma_i8_multirow_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ hist0,
    const uint8_t* __restrict__ far,
    const uint8_t* __restrict__ scratch,
    const int32_t* __restrict__ positions,
    const uint32_t* __restrict__ ancestor_mask,
    float* __restrict__ partials,
    int32_t rows,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t ring_cells,
    int32_t window,
    int32_t near_cells,
    int32_t far_cells,
    int32_t committed_len,
    int32_t cell_bytes
) {
    __shared__ AmrSmem sm;
    const int slot = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int r0 = static_cast<int>(blockIdx.z) * AMR_WARPS;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    if (r0 >= rows || rows > ATTN_SPLITKV_MAX_ROWS || num_q_heads != num_kv_heads * 16
        || num_q_heads > ATTN_SPLITKV_MAX_Q_HEADS || kvh >= num_kv_heads) {
        return;  // CTA 단위 균일 조건
    }
    const bool ring = ring_cells > 0;
    int committed = (committed_len < 0) ? ((rows > 1) ? positions[0] : positions[r0] + 1)
                                        : committed_len;
    if (!ring && committed > near_cells + far_cells) committed = near_cells + far_cells;

    // CTA 합집합 타일 범위(모든 스레드가 동일하게 계산 → 분기 균일)
    int u_lo = 0x7fffffff, u_hi = -1;
    for (int w = 0; w < AMR_WARPS && r0 + w < rows; ++w) {
        const AmrRange rg = amr_range(r0 + w, slot, positions, committed, ring_cells, window);
        if (rg.active) {
            u_lo = min(u_lo, rg.t_first);
            u_hi = max(u_hi, rg.t_end);
        }
    }
    const int row = r0 + warp;
    const bool row_ok = row < rows;
    AmrRange me;
    me.pos = 0; me.start = 0; me.t_first = 1; me.t_end = 0; me.active = false;
    if (row_ok) me = amr_range(row, slot, positions, committed, ring_cells, window);
    const int qh0 = kvh * 16;
    const int64_t stat_base = static_cast<int64_t>(row) * num_q_heads;
    if (row_ok && !me.active && lane < 16) {
        const int64_t hi = (stat_base + qh0 + lane) * ATTN_SPLITKV_SPLITS + slot;
        partials[ATTN_SPLITKV_O_FLOATS + hi] = -INFINITY;
        partials[ATTN_SPLITKV_O_FLOATS + ATTN_SPLITKV_STATS_FLOATS + hi] = 0.0f;
    }
    if (u_hi < u_lo) return;  // 활성 행 없음(CTA 균일)

    uint32_t qa[8][4];
#pragma unroll
    for (int s = 0; s < 8; ++s) qa[s][0] = qa[s][1] = qa[s][2] = qa[s][3] = 0u;
    if (me.active) {
        const float* q0 = q + (static_cast<int64_t>(row) * num_q_heads + qh0 + g) * 128;
        const float* q1 = q0 + 8 * 128;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int d = 64 * (s >> 2) + 16 * t4 + 4 * (s & 3);
            const float4 x = *reinterpret_cast<const float4*>(q0 + d);
            const float4 y = *reinterpret_cast<const float4*>(q1 + d);
            qa[s][0] = amma_pack_h2(x.x, x.y);
            qa[s][1] = amma_pack_h2(y.x, y.y);
            qa[s][2] = amma_pack_h2(x.z, x.w);
            qa[s][3] = amma_pack_h2(y.z, y.w);
        }
    }
    const int k_off = 8 * num_kv_heads + kvh * 128;
    const int v_off = k_off + 128 * num_kv_heads;
    const int sk_off = 4 * kvh;
    const int sv_off = 4 * num_kv_heads + 4 * kvh;
    const uint32_t tree_mask = (me.active && ancestor_mask != nullptr) ? ancestor_mask[row] : 0u;

    float o[16][4];
#pragma unroll
    for (int u = 0; u < 16; ++u) o[u][0] = o[u][1] = o[u][2] = o[u][3] = 0.0f;
    float mrow[2] = {-INFINITY, -INFINITY};
    float lrow[2] = {0.0f, 0.0f};

    // 협력 적재 레지스터: 스레드당 K/V 16B 1개(256스레드 = 16셀 × 16청크) + 스케일 4B(스레드 0..31).
    uint4 pre_kv = make_uint4(0u, 0u, 0u, 0u);
    uint32_t pre_sc = 0u;
    const int ld_cell = tid >> 4;
    const int ld_ch = tid & 15;
    auto cell_ptr = [&](int j) -> const uint8_t* {
        if (ring) return hist0 + static_cast<int64_t>(j % ring_cells) * cell_bytes;
        if (j < near_cells) return hist0 + static_cast<int64_t>(j) * cell_bytes;
        return far + static_cast<int64_t>(j - near_cells) * cell_bytes;
    };
    auto fetch = [&](int ti) {
        if (ti * 16 + 15 >= committed) return;  // 창 타일은 전역 직접 읽기
        const uint8_t* p = cell_ptr(ti * 16 + ld_cell);
        pre_kv = *reinterpret_cast<const uint4*>(
            ld_ch < 8 ? (p + k_off + 16 * ld_ch) : (p + v_off + 16 * (ld_ch - 8)));
        if (tid < 32) {
            const uint8_t* ps = cell_ptr(ti * 16 + (tid >> 1));
            pre_sc = *reinterpret_cast<const uint32_t*>(ps + ((tid & 1) ? sv_off : sk_off));
        }
    };

    int buf = 0;
    fetch(u_lo);
    for (int ti = u_lo; ti <= u_hi; ++ti) {
        const bool tail = (ti * 16 + 15 >= committed);
        uint8_t* stage = sm.cell[buf];
        if (!tail) {
            *reinterpret_cast<uint4*>(stage + ld_cell * AMR_CELL_STRIDE + ld_ch * 16) = pre_kv;
            if (tid < 32) {
                *reinterpret_cast<uint32_t*>(stage + (tid >> 1) * AMR_CELL_STRIDE
                                             + ((tid & 1) ? AMR_SV_OFF : AMR_SK_OFF)) = pre_sc;
            }
        }
        __syncthreads();
        if (ti + 1 <= u_hi) fetch(ti + 1);
        buf ^= 1;
        if (!me.active || ti < me.t_first || ti > me.t_end) continue;

        if (lane < 16) {
            const uint8_t* p = nullptr;
            const int j = ti * 16 + lane;
            if (j >= me.start && j <= me.pos) {
                if (!tail) {
                    p = stage + lane * AMR_CELL_STRIDE;
                } else if (j < committed) {
                    p = cell_ptr(j);
                } else if (scratch != nullptr) {
                    if (ancestor_mask != nullptr) {
                        for (int n = 0; n < rows; ++n) {
                            if (((tree_mask >> n) & 1u) != 0u && positions[n] == j) {
                                p = scratch + static_cast<int64_t>(n) * cell_bytes;
                                break;
                            }
                        }
                    } else if (j - committed < rows) {
                        p = scratch + static_cast<int64_t>(j - committed) * cell_bytes;
                    }
                }
            }
            sm.ptr[warp][lane] = p;
        }
        __syncwarp();
        const int ko = tail ? k_off : 0;
        const int vo = tail ? v_off : 128;
        const int sko = tail ? sk_off : AMR_SK_OFF;
        const int svo = tail ? sv_off : AMR_SV_OFF;
        float sc[2][2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const uint8_t* pk = sm.ptr[warp][nt * 8 + g];
            uint4 kw[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
            if (pk != nullptr) {
                kw[0] = *reinterpret_cast<const uint4*>(pk + ko + 16 * t4);
                kw[1] = *reinterpret_cast<const uint4*>(pk + ko + 64 + 16 * t4);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                sc[h][nt][0] = sc[h][nt][1] = sc[h][nt][2] = sc[h][nt][3] = 0.0f;
                const uint32_t w4[4] = {kw[h].x ^ 0x80808080u, kw[h].y ^ 0x80808080u,
                                        kw[h].z ^ 0x80808080u, kw[h].w ^ 0x80808080u};
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    amma_m16n8k16(sc[h][nt], qa[h * 4 + sub],
                                  amma_i8x2_to_h2(w4[sub], 0x4140u),
                                  amma_i8x2_to_h2(w4[sub], 0x4342u));
                }
            }
        }
        float sk0[4], sk1[4], sv0[4], sv1[4];
        uint2 vw[4][2];
        bool valid[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint8_t* pv = sm.ptr[warp][(e >> 1) * 8 + 2 * t4 + (e & 1)];
            valid[e] = pv != nullptr;
            if (pv != nullptr) {
                const __half2 ks = *reinterpret_cast<const __half2*>(pv + sko);
                const __half2 vs = *reinterpret_cast<const __half2*>(pv + svo);
                sk0[e] = __low2float(ks); sk1[e] = __high2float(ks);
                sv0[e] = __low2float(vs); sv1[e] = __high2float(vs);
                vw[e][0] = *reinterpret_cast<const uint2*>(pv + vo + 8 * g);
                vw[e][1] = *reinterpret_cast<const uint2*>(pv + vo + 64 + 8 * g);
            } else {
                sk0[e] = sk1[e] = sv0[e] = sv1[e] = 0.0f;
                vw[e][0] = vw[e][1] = make_uint2(0u, 0u);
            }
        }
        float p[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int e = nt * 2 + (i & 1);
                const float s = fmaf(sk1[e], sc[1][nt][i], sk0[e] * sc[0][nt][i]);
                p[nt][i] = valid[e] ? s : -INFINITY;
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float tmax = fmaxf(fmaxf(p[0][2 * r], p[0][2 * r + 1]),
                               fmaxf(p[1][2 * r], p[1][2 * r + 1]));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float mn = fmaxf(mrow[r], tmax);
            float alpha = 1.0f;
            if (mn == -INFINITY) {
                p[0][2 * r] = p[0][2 * r + 1] = p[1][2 * r] = p[1][2 * r + 1] = 0.0f;
            } else {
                alpha = __expf(mrow[r] - mn);
                p[0][2 * r] = __expf(p[0][2 * r] - mn);
                p[0][2 * r + 1] = __expf(p[0][2 * r + 1] - mn);
                p[1][2 * r] = __expf(p[1][2 * r] - mn);
                p[1][2 * r + 1] = __expf(p[1][2 * r + 1] - mn);
            }
            mrow[r] = mn;
            lrow[r] = lrow[r] * alpha
                + ((p[0][2 * r] + p[0][2 * r + 1]) + (p[1][2 * r] + p[1][2 * r + 1]));
#pragma unroll
            for (int u = 0; u < 16; ++u) {
                o[u][2 * r] *= alpha;
                o[u][2 * r + 1] *= alpha;
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float* sv = h ? sv1 : sv0;
            uint32_t pa[4];
            pa[0] = amma_pack_h2(p[0][0] * sv[0], p[0][1] * sv[1]);
            pa[1] = amma_pack_h2(p[0][2] * sv[0], p[0][3] * sv[1]);
            pa[2] = amma_pack_h2(p[1][0] * sv[2], p[1][1] * sv[3]);
            pa[3] = amma_pack_h2(p[1][2] * sv[2], p[1][3] * sv[3]);
            const uint32_t x0[2] = {vw[0][h].x ^ 0x80808080u, vw[0][h].y ^ 0x80808080u};
            const uint32_t x1[2] = {vw[1][h].x ^ 0x80808080u, vw[1][h].y ^ 0x80808080u};
            const uint32_t x2[2] = {vw[2][h].x ^ 0x80808080u, vw[2][h].y ^ 0x80808080u};
            const uint32_t x3[2] = {vw[3][h].x ^ 0x80808080u, vw[3][h].y ^ 0x80808080u};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t sel = static_cast<uint32_t>((j & 3) | ((4 + (j & 3)) << 4));
                const uint32_t b01 = amma_i8x2_to_h2(__byte_perm(x0[j >> 2], x1[j >> 2], sel), 0x4140u);
                const uint32_t b23 = amma_i8x2_to_h2(__byte_perm(x2[j >> 2], x3[j >> 2], sel), 0x4140u);
                amma_m16n8k16(o[h * 8 + j], pa, b01, b23);
            }
        }
        __syncwarp();
    }
    if (!me.active) return;
    lrow[0] += __shfl_xor_sync(0xffffffffu, lrow[0], 1);
    lrow[0] += __shfl_xor_sync(0xffffffffu, lrow[0], 2);
    lrow[1] += __shfl_xor_sync(0xffffffffu, lrow[1], 1);
    lrow[1] += __shfl_xor_sync(0xffffffffu, lrow[1], 2);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int hd = g + 8 * r;
        const float peak = mrow[r];
        const int64_t hi = (stat_base + qh0 + hd) * ATTN_SPLITKV_SPLITS + slot;
        float* po = partials + hi * 128;
        if (peak == -INFINITY) {
            if (t4 == 0) {
                partials[ATTN_SPLITKV_O_FLOATS + hi] = -INFINITY;
                partials[ATTN_SPLITKV_O_FLOATS + ATTN_SPLITKV_STATS_FLOATS + hi] = 0.0f;
            }
            continue;
        }
#pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int d = 64 * (u >> 3) + 16 * t4 + (u & 7);
            po[d] = o[u][2 * r];
            po[d + 8] = o[u][2 * r + 1];
        }
        if (t4 == 0) {
            partials[ATTN_SPLITKV_O_FLOATS + hi] = peak;
            partials[ATTN_SPLITKV_O_FLOATS + ATTN_SPLITKV_STATS_FLOATS + hi] = lrow[r];
        }
    }
}
