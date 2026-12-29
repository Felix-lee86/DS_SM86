//! sm_86 Phase 0-11: KV 스트리밍·레고 KV 커널 팩.
//!
//! - `kv_stage_far_2d_kernel`: Host Pinned Far KV에서 VRAM Stage 버퍼로
//!   실제 사용 셀(`needed_cells = min(max_pos + 1, ctx) - far_at`)만 복사한다.
//!   2D 그리드(`blockIdx.y` = 레이어, `blockIdx.x` = 셀 묶음)와 워프당 1셀
//!   구조로 64비트 나눗셈/나머지를 사용하지 않으며, 셀 내부는 16바이트
//!   `uint4` 벡터 로드/스토어로 복사한다.
//! - `kv_append_int8_kernel`: 새 토큰의 FP32 K/V를 헤드별(`head_dim` 단위)
//!   동적 대칭 INT8(`scale = absmax / 127`)로 양자화해 Near VRAM 또는
//!   Far Pinned 버퍼의 해당 셀에 기록한다.
//! - `lego_swa_tail_rerope_kernel`: 레고 KV SWA 꼬리 행(Pre-RoPE FP16 K)을
//!   새 절대 위치 기준 NeoX RoPE로 재회전하고 헤드별 INT8 양자화하여
//!   링버퍼(`slot = pos % ring_cells`)의 K 영역에 복원한다.
//!
//! KV 셀 AoS 레이아웃(`cell_bytes`는 16바이트 배수로 패딩):
//!   [k_scale: half2 * num_heads][v_scale: half2 * num_heads]
//!   [k_q: i8 * num_heads * head_dim][v_q: i8 * num_heads * head_dim]
//!
//! 컴파일: nvcc -O3 -arch=sm_86 -cubin kv_stage.cu -o kv_stage.cubin

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#define KV_WARPS_PER_BLOCK 8

__device__ __forceinline__ float kv_warp_reduce_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ int8_t kv_quant_i8(float value, float inv_scale) {
    int32_t q = __float2int_rn(value * inv_scale);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    return static_cast<int8_t>(q);
}

// 2D warp-per-cell Far KV 스테이징.
// 그리드: dim3(ceil(bound_cells / warps_per_block), layers)
// 블록: 256스레드(워프 8개). 각 워프가 셀 1개를 16B uint4로 복사한다.
// 스테이지 버퍼는 각 레이어마다 `far_at` 기준 상대 셀 인덱스(0..needed-1)로 쓴다.
extern "C" __global__ void kv_stage_far_2d_kernel(
    const uint4* __restrict__ host_far_vec,
    uint4* __restrict__ vram_stage_vec,
    int32_t layers,
    int32_t ctx,
    int32_t far_at,
    int32_t max_pos,
    int32_t stage_cells,
    int32_t cell_bytes
) {
    if (cell_bytes <= 0 || (cell_bytes & 15) != 0) {
        return;
    }
    if (layers <= 0 || ctx < 0 || far_at < 0 || far_at > ctx || stage_cells <= 0) {
        return;
    }
    int64_t end = static_cast<int64_t>(max_pos) + 1;
    if (end > static_cast<int64_t>(ctx)) {
        end = static_cast<int64_t>(ctx);
    }
    int32_t needed = static_cast<int32_t>(end - static_cast<int64_t>(far_at));
    if (needed <= 0) {
        return;
    }
    if (needed > stage_cells) {
        needed = stage_cells;
    }

    const int32_t layer = static_cast<int32_t>(blockIdx.y);
    if (layer < 0 || layer >= layers) {
        return;
    }
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t warps = static_cast<int32_t>(blockDim.x >> 5);
    const int32_t cell = static_cast<int32_t>(blockIdx.x) * warps + warp;
    if (cell >= needed) {
        return;
    }

    // 16바이트(=uint4 1개) 단위. 64비트 나눗셈/나머지 없이 곱셈만 사용한다.
    const int32_t vec_per_cell = cell_bytes >> 4;
    const int64_t src_base =
        (static_cast<int64_t>(layer) * ctx + far_at + cell) * vec_per_cell;
    const int64_t dst_base =
        (static_cast<int64_t>(layer) * stage_cells + cell) * vec_per_cell;
    for (int32_t v = lane; v < vec_per_cell; v += 32) {
        vram_stage_vec[dst_base + v] = host_far_vec[src_base + v];
    }
}

// 헤드당 FP16 두 개를 기존 4바이트 메타 영역에 저장한다.
__device__ __forceinline__ void kv_store_head(
    const float* src, int8_t* codes, __half* scales, int lane
) {
#pragma unroll
    for (int group = 0; group < 2; ++group) {
        const int i = 64 * group + lane;
        const float a = src[i], b = src[i + 32];
        const float maxval = kv_warp_reduce_max(fmaxf(fabsf(a), fabsf(b)));
        const __half scale = __float2half_rn(maxval / 127.0f);
        if (!lane) scales[group] = scale;
        const float sd = __half2float(scale);
        const float inv = sd > 0.f ? 1.f / sd : 0.f;
        codes[i] = kv_quant_i8(a, inv);
        codes[i + 32] = kv_quant_i8(b, inv);
    }
}

// 새 토큰 K/V 헤드별 INT8 양자화 + Near/Far 기록.
// 그리드: dim3(ceil(num_heads / warps_per_block))
// 블록: 256스레드(워프 8개), 워프 1개가 헤드 1개의 K와 V를 처리한다.
extern "C" __global__ void kv_append_int8_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ near_base,
    uint8_t* __restrict__ far_base,
    int32_t pos,
    int32_t far_at,
    int32_t ctx,
    int32_t near_cells,
    int32_t num_heads,
    int32_t head_dim,
    int32_t cell_bytes,
    const int32_t* __restrict__ positions
) {
    if (num_heads <= 0 || head_dim <= 0 || cell_bytes <= 0) {
        return;
    }
    const int32_t row = static_cast<int32_t>(blockIdx.y);
    uint8_t* dst = nullptr;
    if (pos < 0) {
        // CUDA Graph 재생용: 절대 위치를 고정 디바이스 positions에서 읽는다.
        if (positions == nullptr || near_cells <= 0) {
            return;
        }
        const int32_t abs_pos = positions[row];
        if (abs_pos < 0) {
            return;
        }
        k_in += row * num_heads * head_dim;
        v_in += row * num_heads * head_dim;
        const int32_t slot = abs_pos % near_cells;
        dst = near_base + static_cast<int64_t>(slot) * cell_bytes;
    } else {
        if (pos >= ctx || far_at < 0 || far_at > ctx) {
            return;
        }
        // 검증 창은 행마다 별도 셀에 쓰며 확정 이력과 분리한다.
        const int32_t write_pos = pos + row;
        if (write_pos >= ctx) return;
        k_in += row * num_heads * head_dim;
        v_in += row * num_heads * head_dim;
        if (write_pos < far_at) {
            if (write_pos >= near_cells) {
                return;
            }
            dst = near_base + static_cast<int64_t>(write_pos) * cell_bytes;
        } else {
            dst = far_base + static_cast<int64_t>(write_pos) * cell_bytes;
        }
    }
    if (dst == nullptr) {
        return;
    }

    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t warps = static_cast<int32_t>(blockDim.x >> 5);
    const int32_t head = static_cast<int32_t>(blockIdx.x) * warps + warp;
    if (head >= num_heads) {
        return;
    }

    if (head_dim != 128) return;
    const int base = head * head_dim;
    __half* scales = reinterpret_cast<__half*>(dst);
    int8_t* codes = reinterpret_cast<int8_t*>(scales + 4 * num_heads);
    kv_store_head(k_in + base, codes + base, scales + 2 * head, lane);
    kv_store_head(v_in + base, codes + num_heads * head_dim + base,
                  scales + 2 * (num_heads + head), lane);
}

// 순차 프리필 배치의 WindowKvScratch를 확정 KV 저장소로 커밋한다.
// - SWA(is_swa=1): `slot = pos % ring_cells` 링 슬롯에 쓴다.
// - Global(is_swa=0): `pos < near_cells`면 Near VRAM, 아니면 Far Pinned 호스트에 쓴다.
// 그리드: dim3(rows, 1, 1), 블록: 256스레드(셀당 uint4 병렬 복사).
extern "C" __global__ void kv_commit_batch_kernel(
    const uint8_t* __restrict__ kv_scratch,
    uint8_t* __restrict__ near_dst,
    uint8_t* __restrict__ far_dst,
    int32_t rows,
    int32_t start_pos,
    int32_t near_cells,
    int32_t ring_cells,
    int32_t is_swa,
    int32_t cell_bytes
) {
    if (rows <= 0 || start_pos < 0 || cell_bytes <= 0 || (cell_bytes & 15) != 0) {
        return;
    }
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int32_t pos = start_pos + row;
    const uint8_t* src =
        kv_scratch + static_cast<int64_t>(row) * static_cast<int64_t>(cell_bytes);
    uint4* dst = nullptr;
    if (is_swa != 0) {
        if (near_dst == nullptr || ring_cells <= 0) {
            return;
        }
        const int32_t slot = pos % ring_cells;
        dst = reinterpret_cast<uint4*>(
            near_dst + static_cast<int64_t>(slot) * static_cast<int64_t>(cell_bytes));
    } else if (pos < near_cells) {
        if (near_dst == nullptr) {
            return;
        }
        dst = reinterpret_cast<uint4*>(
            near_dst + static_cast<int64_t>(pos) * static_cast<int64_t>(cell_bytes));
    } else {
        if (far_dst == nullptr) {
            return;
        }
        dst = reinterpret_cast<uint4*>(
            far_dst + static_cast<int64_t>(pos - near_cells) *
                          static_cast<int64_t>(cell_bytes));
    }
    const uint4* src_vec = reinterpret_cast<const uint4*>(src);
    const int32_t vec_per_cell = cell_bytes >> 4;
    for (int32_t v = static_cast<int32_t>(threadIdx.x); v < vec_per_cell;
         v += static_cast<int32_t>(blockDim.x)) {
        dst[v] = src_vec[v];
    }
}

// 동적 DDTree 수락 경로 노드들만 WindowKvScratch에서 확정 KV로 압축 커밋한다.
// `path_nodes[i]`는 WindowKvScratch 행 인덱스, 절대 위치는 `start_pos + i`다.
// 그리드: dim3(path_len, 1, 1), 블록: 256스레드(uint4 병렬 복사).
extern "C" __global__ void kv_commit_tree_path_kernel(
    const uint8_t* __restrict__ kv_scratch,
    uint8_t* __restrict__ near_dst,
    uint8_t* __restrict__ far_dst,
    const int32_t* __restrict__ path_nodes,
    int32_t path_len,
    int32_t start_pos,
    int32_t near_cells,
    int32_t ring_cells,
    int32_t is_swa,
    int32_t cell_bytes
) {
    if (path_len <= 0 || start_pos < 0 || cell_bytes <= 0 || (cell_bytes & 15) != 0 ||
        path_nodes == nullptr) {
        return;
    }
    const int32_t step = static_cast<int32_t>(blockIdx.x);
    if (step >= path_len) {
        return;
    }
    const int32_t node = path_nodes[step];
    if (node < 0) {
        return;
    }
    const int32_t pos = start_pos + step;
    const uint8_t* src =
        kv_scratch + static_cast<int64_t>(node) * static_cast<int64_t>(cell_bytes);
    uint4* dst = nullptr;
    if (is_swa != 0) {
        if (near_dst == nullptr || ring_cells <= 0) {
            return;
        }
        const int32_t slot = pos % ring_cells;
        dst = reinterpret_cast<uint4*>(
            near_dst + static_cast<int64_t>(slot) * static_cast<int64_t>(cell_bytes));
    } else if (pos < near_cells) {
        if (near_dst == nullptr) {
            return;
        }
        dst = reinterpret_cast<uint4*>(
            near_dst + static_cast<int64_t>(pos) * static_cast<int64_t>(cell_bytes));
    } else {
        if (far_dst == nullptr) {
            return;
        }
        dst = reinterpret_cast<uint4*>(
            far_dst + static_cast<int64_t>(pos - near_cells) *
                          static_cast<int64_t>(cell_bytes));
    }
    const uint4* src_vec = reinterpret_cast<const uint4*>(src);
    const int32_t vec_per_cell = cell_bytes >> 4;
    for (int32_t v = static_cast<int32_t>(threadIdx.x); v < vec_per_cell;
         v += static_cast<int32_t>(blockDim.x)) {
        dst[v] = src_vec[v];
    }
}

// 52개 전체 층의 DDTree 수락 경로 KV 커밋을 단 1회 launch로 처리(52회 eager launch 제거).
// 그리드: dim3(path_len, num_layers, 1), 블록: 256스레드.
struct KvCommitLayerDesc {
    const uint8_t* kv_scratch;
    uint8_t* near_dst;
    uint8_t* far_dst;
    int32_t near_cells;
    int32_t ring_cells;
    int32_t is_swa;
    int32_t pad;
};

extern "C" __global__ void kv_commit_tree_path_all_layers_kernel(
    const KvCommitLayerDesc* __restrict__ descs,
    const int32_t* __restrict__ path_nodes,
    int32_t path_len,
    int32_t num_layers,
    int32_t start_pos,
    int32_t cell_bytes
) {
    if (descs == nullptr || path_nodes == nullptr || path_len <= 0 || num_layers <= 0 ||
        start_pos < 0 || cell_bytes <= 0 || (cell_bytes & 15) != 0) {
        return;
    }
    const int32_t step = static_cast<int32_t>(blockIdx.x);
    const int32_t layer = static_cast<int32_t>(blockIdx.y);
    if (step >= path_len || layer >= num_layers) return;
    const int32_t node = path_nodes[step];
    if (node < 0) return;
    const KvCommitLayerDesc d = descs[layer];
    if (d.kv_scratch == nullptr) return;
    const int32_t pos = start_pos + step;
    const uint8_t* src =
        d.kv_scratch + static_cast<int64_t>(node) * static_cast<int64_t>(cell_bytes);
    uint4* dst = nullptr;
    if (d.is_swa != 0) {
        if (d.near_dst == nullptr || d.ring_cells <= 0) return;
        const int32_t slot = pos % d.ring_cells;
        dst = reinterpret_cast<uint4*>(
            d.near_dst + static_cast<int64_t>(slot) * static_cast<int64_t>(cell_bytes));
    } else if (pos < d.near_cells) {
        if (d.near_dst == nullptr) return;
        dst = reinterpret_cast<uint4*>(
            d.near_dst + static_cast<int64_t>(pos) * static_cast<int64_t>(cell_bytes));
    } else {
        if (d.far_dst == nullptr) return;
        dst = reinterpret_cast<uint4*>(
            d.far_dst + static_cast<int64_t>(pos - d.near_cells) *
                            static_cast<int64_t>(cell_bytes));
    }
    const uint4* src_vec = reinterpret_cast<const uint4*>(src);
    const int32_t vec_per_cell = cell_bytes >> 4;
    for (int32_t v = static_cast<int32_t>(threadIdx.x); v < vec_per_cell;
         v += static_cast<int32_t>(blockDim.x)) {
        dst[v] = src_vec[v];
    }
}

// 레고 KV SWA 꼬리 Pre-RoPE FP16 K 재회전 + INT8 양자화 + 링버퍼 복원.
// 그리드: dim3(ceil(num_rows / warps_per_block), num_heads)
// 블록: 256스레드(워프 8개), 동적 공유 메모리 = warps * head_dim * sizeof(float).
// 위치는 `new_base_pos + row`, 링 슬롯은 `pos % ring_cells`이다.
// 셀 레이아웃의 K 영역(k_scale, k_q)만 갱신하고 V 영역은 건드리지 않는다.
extern "C" __global__ void lego_swa_tail_rerope_kernel(
    const __half* __restrict__ k_pre_rope,
    uint8_t* __restrict__ ring_base,
    int32_t num_rows,
    int32_t num_heads,
    int32_t head_dim,
    int32_t ring_cells,
    int32_t new_base_pos,
    int32_t cell_bytes,
    float theta
) {
    if (num_rows <= 0 || num_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) {
        return;
    }
    if (ring_cells <= 0 || new_base_pos < 0 || cell_bytes <= 0 || !(theta > 0.0f)) {
        return;
    }

    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t warps = static_cast<int32_t>(blockDim.x >> 5);
    const int32_t row = static_cast<int32_t>(blockIdx.x) * warps + warp;
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    if (row >= num_rows || head >= num_heads) {
        return;
    }

    const int32_t pos = new_base_pos + row;
    if (pos < 0) {
        return;
    }
    const int32_t slot = pos % ring_cells;

    extern __shared__ float smem[];
    float* warp_buf = smem + warp * head_dim;
    const int32_t half_dim = head_dim >> 1;
    const __half* src =
        k_pre_rope + (static_cast<int64_t>(row) * num_heads + head) * head_dim;

    const float inv_dim = 1.0f / static_cast<float>(head_dim);
    for (int32_t i = lane; i < half_dim; i += 32) {
        const float freq = powf(theta, -2.0f * static_cast<float>(i) * inv_dim);
        const float angle = static_cast<float>(pos) * freq;
        float s = 0.0f;
        float c = 1.0f;
        sincosf(angle, &s, &c);
        const float x0 = __half2float(src[i]);
        const float x1 = __half2float(src[i + half_dim]);
        warp_buf[i] = x0 * c - x1 * s;
        warp_buf[i + half_dim] = x1 * c + x0 * s;
    }
    __syncwarp();

    if (head_dim != 128) return;
    uint8_t* dst = ring_base + static_cast<int64_t>(slot) * cell_bytes;
    __half* scales = reinterpret_cast<__half*>(dst);
    int8_t* codes = reinterpret_cast<int8_t*>(scales + 4 * num_heads);
    kv_store_head(warp_buf, codes + head * head_dim, scales + 2 * head, lane);
}

// Q/K 프렙(헤드별 RMSNorm·스케일·NeoX RoPE) + KV INT8 append 융합(디코드·검증).
// muse_qk_prep_kernel(Q, K 2회)과 kv_append_int8_kernel을 1회 launch로 합친다.
// 블록(32스레드) b: row = b / (hq + hk), hh = b % (hq + hk). hh < hq이면 Q 헤드,
// 아니면 K 헤드(kh = hh - hq)를 프렙해 k_out에 쓰고 같은 워프가 K/V를 셀에 양자화한다.
// 산술·축소 순서가 원 커널과 같아 q_out/k_out/KV 셀이 비트 동일하다.
// `pos < 0`이면 positions[row] % capacity 슬롯(CUDA Graph 동적 위치), 아니면 pos + row.
__device__ __forceinline__ float kv_prep_warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void kv_prep_head(
    const float* __restrict__ x, float* __restrict__ out, const float2* __restrict__ table,
    int row, int base, float theta, float scale
) {
    const int i = static_cast<int>(threadIdx.x) * 4;
    const float4 v = *reinterpret_cast<const float4*>(x + base + i);
    const float ss = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    const float f = scale / sqrtf(kv_prep_warp_sum(ss) / 128 + 1.e-5f);
    const float vals[] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = vals[j] * f;
        float y = a;
        if (theta > 0.f) {
            const float b = __shfl_xor_sync(0xffffffffu, a, 16);
            const int d = (i + j) & 63;
            const float2 rotation = table[row * 64 + d];
            const float c = rotation.x, s = rotation.y;
            y = a * c + (i < 64 ? -b : b) * s;
        }
        out[base + i + j] = y;
    }
}

extern "C" __global__ void __launch_bounds__(32) muse_qkv_prep_append_kernel(
    const float* __restrict__ q_in, float* __restrict__ q_out,
    const float* __restrict__ k_in, float* __restrict__ k_out,
    const float* __restrict__ v_in, const float2* __restrict__ table,
    uint8_t* __restrict__ dst_base, const int32_t* __restrict__ positions,
    int32_t rows, int32_t hq, int32_t hk, float theta, float q_scale,
    int32_t pos, int32_t capacity, int32_t cell_bytes
) {
    const int per_row = hq + hk;
    const int row = static_cast<int>(blockIdx.x) / per_row;
    const int hh = static_cast<int>(blockIdx.x) % per_row;
    if (row >= rows || hq <= 0 || hk <= 0) return;
    if (hh < hq) {
        kv_prep_head(q_in, q_out, table, row, (row * hq + hh) * 128, theta, q_scale);
        return;
    }
    const int kh = hh - hq;
    const int base = (row * hk + kh) * 128;
    kv_prep_head(k_in, k_out, table, row, base, theta, 1.0f);
    __syncwarp();
    uint8_t* dst = nullptr;
    if (pos < 0) {
        if (positions == nullptr || capacity <= 0) return;
        const int abs_pos = positions[row];
        if (abs_pos < 0) return;
        dst = dst_base + static_cast<int64_t>(abs_pos % capacity) * cell_bytes;
    } else {
        const int write_pos = pos + row;
        if (pos >= capacity || write_pos >= capacity) return;
        dst = dst_base + static_cast<int64_t>(write_pos) * cell_bytes;
    }
    const int lane = static_cast<int>(threadIdx.x);
    const int head_base = kh * 128;
    __half* scales = reinterpret_cast<__half*>(dst);
    int8_t* codes = reinterpret_cast<int8_t*>(scales + 4 * hk);
    kv_store_head(k_out + base, codes + head_base, scales + 2 * kh, lane);
    kv_store_head(v_in + base, codes + hk * 128 + head_base, scales + 2 * (hk + kh), lane);
}

// 1-Shot Far+Near KV VRAM 스테이징(1M 디코드 sparse 경로 전용).
// keep_blocks[kvh*256]의 선별 64-토큰 블록을 Near VRAM(hist0) 또는 Far Pinned RAM에서
// VRAM `staged_kv`로 1회만 코얼레싱 복사한다. 이후 attn 커널 16행은 PCIe 요청 없이
// VRAM 연속 배열을 직결 읽는다.
// 그리드: dim3(256, num_kv_heads, 1), 블록: 256스레드.
extern "C" __global__ void kv_gather_sparse_blocks_kernel(
    const uint8_t* __restrict__ hist0,
    const uint8_t* __restrict__ far,
    const uint16_t* __restrict__ keep_blocks,
    uint8_t* __restrict__ staged_kv,
    int32_t near_blocks,
    int32_t cell_bytes
) {
    const int32_t kvh = static_cast<int32_t>(blockIdx.y);
    const int32_t idx = static_cast<int32_t>(blockIdx.x);
    const uint16_t* keep = keep_blocks + static_cast<int64_t>(kvh) * 256;
    if (idx >= static_cast<int32_t>(keep[0])) return;
    if (cell_bytes <= 0) return;
    const int32_t blk = static_cast<int32_t>(keep[1 + idx]);
    const int64_t total_bytes = static_cast<int64_t>(64) * cell_bytes;
    const uint8_t* src = (blk < near_blocks)
        ? (hist0 + static_cast<int64_t>(blk) * 64 * cell_bytes)
        : (far + static_cast<int64_t>(blk - near_blocks) * 64 * cell_bytes);
    uint8_t* dst = staged_kv
        + (static_cast<int64_t>(kvh) * 256 + idx) * 64 * cell_bytes;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if ((cell_bytes & 15) == 0) {
        const int64_t total_u4 = total_bytes >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (int64_t i = tid; i < total_u4; i += 256) {
            d4[i] = s4[i];
        }
    } else {
        const int64_t total_u32 = total_bytes >> 2;
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
        for (int64_t i = tid; i < total_u32; i += 256) {
            d32[i] = s32[i];
        }
    }
}

// ===== C4 동시성(Muse 4슬롯) 배치 AR 전용 커널 — 기존 함수 무수정 =====
// 배치 메타 i32[16]: [0..4) pos[row], [4..8) slot[row], [8..12) pbase, [12] rows (qwen4_slots.rs와 같은 ABI).
// 행 r = 슬롯 slot[r]의 위치 pos[r] 단일 토큰(M=1 디코드와 같은 산술). 슬롯 s의 KV 구간 = dst_base + s·slot_stride.
#define MUSE_BM_POS 0
#define MUSE_BM_SLOT 4

// SWA만 순환한다. Global은 Near 뒤부터 슬롯별 매핑된 Far에 직접 쓴다.
extern "C" __global__ void __launch_bounds__(32) muse_qkv_prep_append_batch_slot_kernel(
    const float* __restrict__ q_in, float* __restrict__ q_out,
    const float* __restrict__ k_in, float* __restrict__ k_out,
    const float* __restrict__ v_in, const float2* __restrict__ table,
    uint8_t* __restrict__ dst_base, const int32_t* __restrict__ meta,
    int32_t rows, int32_t hq, int32_t hk, float theta, float q_scale,
    int32_t ring_cells, int32_t near_cells, int32_t cell_bytes, int64_t slot_stride,
    uint8_t* __restrict__ far_base, int64_t far_stride
) {
    const int per_row = hq + hk;
    const int row = static_cast<int>(blockIdx.x) / per_row;
    const int hh = static_cast<int>(blockIdx.x) % per_row;
    if (row >= rows || hq <= 0 || hk <= 0) return;
    if (hh < hq) {
        kv_prep_head(q_in, q_out, table, row, (row * hq + hh) * 128, theta, q_scale);
        return;
    }
    const int kh = hh - hq;
    const int base = (row * hk + kh) * 128;
    kv_prep_head(k_in, k_out, table, row, base, theta, 1.0f);
    __syncwarp();
    const int abs_pos = meta[MUSE_BM_POS + row];
    const int slot = meta[MUSE_BM_SLOT + row];
    if (abs_pos < 0 || slot < 0) return;
    const bool far = !ring_cells && abs_pos >= near_cells;
    const int cell = ring_cells ? abs_pos % ring_cells : (far ? abs_pos - near_cells : abs_pos);
    uint8_t* dst = (far ? far_base + slot * far_stride : dst_base + slot * slot_stride)
        + static_cast<int64_t>(cell) * cell_bytes;
    const int lane = static_cast<int>(threadIdx.x);
    const int head_base = kh * 128;
    __half* scales = reinterpret_cast<__half*>(dst);
    int8_t* codes = reinterpret_cast<int8_t*>(scales + 4 * hk);
    kv_store_head(k_out + base, codes + head_base, scales + 2 * kh, lane);
    kv_store_head(v_in + base, codes + hk * 128 + head_base, scales + 2 * (hk + kh), lane);
}
