//! sm_86 Phase 1-4: Nano 95B 핵심 커널 팩.
//!
//! - `sdsa_blockmax_topk_kernel`: 64키 타일 block-max 기반 2단계 무손실
//!   Top-2048 선별. 1단계로 타일별 최대값을 계산하고, 타일 최대값의
//!   K번째 값(`tau`)으로 후보 타일만 남긴다. 동점 타일이 과도하게
//!   많아 후보 타일 수가 `4 * K`를 넘으면 전체 키 스캔으로 폴백한다.
//!   최종 동점 처리는 인덱스 오름차순 타이브레이크로 결정적이다.
//! - `relu2_clamped_q8_1_kernel`: `ReLU²(clamp(x, [-clamp, clamp]))`
//!   → Q8_1(32원소 블록) 동적 대칭 INT8 양자화 단일 패스 융합 커널.
//!   워프 1개가 32원소 블록 1개를 처리한다.
//! - `gdp_scan_prompt_sm86_kernel`: 8레인/행 GDP 선형 재귀 스캔
//!   (`state[c] = gate * state[c] + k * v[c]`, `out = state`).
//!   블록당 32행을 처리하며, 스텝 단위 `cp.async` 이중 공유 버퍼로
//!   다음 스텝의 `v` 타일을 현재 스텝 계산과 중첩한다.
//!
//! 컴파일: nvcc -O3 -arch=sm_86 -cubin sdsa_gdp.cu -o sdsa_gdp.cubin

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>

#define SDSA_TILE_KEYS 64
#define SDSA_MAX_TOPK 2048
#define SDSA_CAND_TILE_MULT 4
#define SDSA_TOPK_THREADS 256

#define RELU2_Q8_1_BLOCK 32
#define RELU2_Q8_1_THREADS 256

#define GDP_LANES_PER_ROW 8
#define GDP_ROWS_PER_BLOCK 32
#define GDP_THREADS 256
// 8레인/행 * 24열 = 최대 192폭(이중 버퍼 48 KiB 한도).
#define GDP_MAX_COLS_PER_LANE 24

// ---------------------------------------------------------------------------
// SDSA Block-Max Top-K
// ---------------------------------------------------------------------------

// 점수 내림차순, 동점이면 인덱스 오름차순이 "더 앞"이다.
__device__ __forceinline__ bool topk_better(
    float va,
    int32_t ia,
    float vb,
    int32_t ib
) {
    if (va > vb) {
        return true;
    }
    if (va < vb) {
        return false;
    }
    return ia < ib;
}

// IEEE f32를 큰 값이 큰 부호 없는 정수로 사상한다(radix select용).
__device__ __forceinline__ uint32_t f32_to_ordered(float v) {
    const uint32_t b = __float_as_uint(v);
    const uint32_t mask = ((b >> 31) & 1u) ? 0xFFFFFFFFu : 0x80000000u;
    return b ^ mask;
}

// values[0..count) 중 K번째 큰 값을 ordered u32로 반환한다(1-indexed).
// `prune`이 참이면 tile_max[i/64]의 ordered 값이 tau_ord 미만인 키를 건너뛴다.
// 모든 스레드가 동일 인자로 호출해야 한다(내부 __syncthreads 포함).
__device__ uint32_t block_radix_select_kth(
    const float* __restrict__ values,
    int32_t count,
    int32_t kth,
    const float* __restrict__ tile_max,
    uint32_t tau_ord,
    bool prune,
    uint32_t* __restrict__ hist,
    uint32_t* __restrict__ state
) {
    uint32_t prefix = 0u;
    int32_t remaining = kth;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t nthreads = static_cast<int32_t>(blockDim.x);

    for (int32_t shift = 24; shift >= 0; shift -= 8) {
        for (int32_t i = tid; i < 256; i += nthreads) {
            hist[i] = 0u;
        }
        __syncthreads();

        uint32_t high_mask = 0u;
        if (shift != 24) {
            high_mask = ~((1u << (shift + 8)) - 1u);
        }

        for (int32_t i = tid; i < count; i += nthreads) {
            if (prune && f32_to_ordered(tile_max[i >> 6]) < tau_ord) {
                continue;
            }
            const uint32_t ord = f32_to_ordered(values[i]);
            if ((ord & high_mask) == prefix) {
                const uint32_t bucket = (ord >> shift) & 0xFFu;
                atomicAdd(&hist[bucket], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int32_t chosen = 0;
            int32_t rem = remaining;
            for (int32_t b = 255; b >= 0; --b) {
                const int32_t cnt = static_cast<int32_t>(hist[b]);
                if (rem > cnt) {
                    rem -= cnt;
                } else {
                    chosen = b;
                    break;
                }
            }
            state[0] = static_cast<uint32_t>(chosen);
            state[1] = static_cast<uint32_t>(rem);
        }
        __syncthreads();

        prefix |= (state[0] << shift);
        remaining = static_cast<int32_t>(state[1]);
        __syncthreads();
    }
    return prefix;
}

// 한 행의 64키 타일 block-max Top-K. 블록 1개가 행 1개를 담당한다.
// - scores: [rows, n_keys]
// - out_indices/out_scores: [rows, topk]
// - tile_max_workspace: [rows, ceil(n_keys/64)] 스크래치
extern "C" __global__ __launch_bounds__(SDSA_TOPK_THREADS) void sdsa_blockmax_topk_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_scores,
    float* __restrict__ tile_max_workspace,
    int32_t rows,
    int32_t n_keys,
    int32_t topk
) {
    __shared__ float s_val[SDSA_MAX_TOPK];
    __shared__ int32_t s_idx[SDSA_MAX_TOPK];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_state[2];
    __shared__ int32_t s_gcount[SDSA_TOPK_THREADS];
    __shared__ int32_t s_ecount[SDSA_TOPK_THREADS];

    if (rows <= 0 || n_keys <= 0 || topk <= 0 || topk > SDSA_MAX_TOPK) {
        return;
    }
    if (scores == nullptr || out_indices == nullptr || out_scores == nullptr ||
        tile_max_workspace == nullptr) {
        return;
    }

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t nthreads = static_cast<int32_t>(blockDim.x);
    const int32_t k_eff = (topk < n_keys) ? topk : n_keys;
    const int32_t num_tiles = (n_keys + SDSA_TILE_KEYS - 1) / SDSA_TILE_KEYS;

    const float* row_scores = scores + static_cast<size_t>(row) * n_keys;
    float* row_tile_max =
        tile_max_workspace + static_cast<size_t>(row) * num_tiles;

    // 1단계: 64키 타일별 최대값 계산.
    for (int32_t t = tid; t < num_tiles; t += nthreads) {
        const int32_t start = t * SDSA_TILE_KEYS;
        int32_t end = start + SDSA_TILE_KEYS;
        if (end > n_keys) {
            end = n_keys;
        }
        float m = -INFINITY;
        for (int32_t i = start; i < end; ++i) {
            m = fmaxf(m, row_scores[i]);
        }
        row_tile_max[t] = m;
    }
    __syncthreads();

    // 2단계-a: 타일 최대값의 K번째 값(tau) 이하 타일을 사전 탈락.
    // 후보 타일 수가 4*K를 넘으면 동점 다발로 간주하고 전체 스캔 폴백.
    bool use_prune = false;
    uint32_t tau_ord = 0u;
    if (num_tiles >= k_eff) {
        const uint32_t tau = block_radix_select_kth(
            row_tile_max,
            num_tiles,
            k_eff,
            nullptr,
            0u,
            false,
            s_hist,
            s_state
        );
        if (tid == 0) {
            s_state[0] = 0u;
        }
        __syncthreads();
        uint32_t local_cand = 0u;
        for (int32_t t = tid; t < num_tiles; t += nthreads) {
            if (f32_to_ordered(row_tile_max[t]) >= tau) {
                ++local_cand;
            }
        }
        if (local_cand != 0u) {
            atomicAdd(&s_state[0], local_cand);
        }
        __syncthreads();
        const int32_t cand_tiles = static_cast<int32_t>(s_state[0]);
        const int32_t cand_cap = k_eff * SDSA_CAND_TILE_MULT;
        if (cand_tiles <= cand_cap) {
            use_prune = true;
            tau_ord = tau;
        }
    }

    // 2단계-b: 후보 키(또는 폴백 시 전체 키) 중 K번째 큰 점수를 찾는다.
    const uint32_t thr_ord = block_radix_select_kth(
        row_scores,
        n_keys,
        k_eff,
        row_tile_max,
        tau_ord,
        use_prune,
        s_hist,
        s_state
    );

    int32_t sort_n = 1;
    while (sort_n < topk) {
        sort_n <<= 1;
    }
    for (int32_t i = tid; i < sort_n; i += nthreads) {
        s_val[i] = -INFINITY;
        s_idx[i] = 0x7FFFFFFF;
    }

    // 2단계-c: 인덱스를 연속 청크로 나눠 결정적 순서로 수집한다.
    const int32_t chunk = (n_keys + nthreads - 1) / nthreads;
    int32_t start = tid * chunk;
    if (start > n_keys) {
        start = n_keys;
    }
    int32_t end = start + chunk;
    if (end > n_keys) {
        end = n_keys;
    }

    int32_t gcnt = 0;
    int32_t ecnt = 0;
    for (int32_t i = start; i < end; ++i) {
        if (use_prune && f32_to_ordered(row_tile_max[i >> 6]) < tau_ord) {
            continue;
        }
        const uint32_t ord = f32_to_ordered(row_scores[i]);
        if (ord > thr_ord) {
            ++gcnt;
        } else if (ord == thr_ord) {
            ++ecnt;
        }
    }
    s_gcount[tid] = gcnt;
    s_ecount[tid] = ecnt;
    __syncthreads();

    if (tid == 0) {
        int32_t sg = 0;
        int32_t se = 0;
        for (int32_t t = 0; t < nthreads; ++t) {
            const int32_t g = s_gcount[t];
            const int32_t e = s_ecount[t];
            s_gcount[t] = sg;
            s_ecount[t] = se;
            sg += g;
            se += e;
        }
        s_state[0] = static_cast<uint32_t>(sg);
        s_state[1] = static_cast<uint32_t>(se);
    }
    __syncthreads();

    const int32_t total_g = static_cast<int32_t>(s_state[0]);
    const int32_t base_g = s_gcount[tid];
    const int32_t base_e = s_ecount[tid];
    int32_t need_eq = k_eff - total_g;
    if (need_eq < 0) {
        need_eq = 0;
    }
    int32_t eq_allowed = need_eq - base_e;
    if (eq_allowed < 0) {
        eq_allowed = 0;
    }
    if (eq_allowed > ecnt) {
        eq_allowed = ecnt;
    }

    int32_t local_g = 0;
    int32_t local_e = 0;
    for (int32_t i = start; i < end; ++i) {
        if (use_prune && f32_to_ordered(row_tile_max[i >> 6]) < tau_ord) {
            continue;
        }
        const uint32_t ord = f32_to_ordered(row_scores[i]);
        if (ord > thr_ord) {
            const int32_t pos = base_g + local_g;
            ++local_g;
            s_val[pos] = row_scores[i];
            s_idx[pos] = i;
        } else if (ord == thr_ord) {
            if (local_e < eq_allowed) {
                const int32_t pos = total_g + base_e + local_e;
                s_val[pos] = row_scores[i];
                s_idx[pos] = i;
            }
            ++local_e;
        }
    }
    __syncthreads();

    // 2단계-d: Top-K 버퍼를 점수 내림차순/인덱스 오름차순으로 정렬.
    for (int32_t size = 2; size <= sort_n; size <<= 1) {
        for (int32_t stride = size >> 1; stride > 0; stride >>= 1) {
            for (int32_t i = tid; i < sort_n; i += nthreads) {
                const int32_t j = i ^ stride;
                if (j > i) {
                    const bool better_i = topk_better(
                        s_val[i],
                        s_idx[i],
                        s_val[j],
                        s_idx[j]
                    );
                    const bool dir = ((i & size) == 0);
                    if ((dir && !better_i) || (!dir && better_i)) {
                        const float tv = s_val[i];
                        s_val[i] = s_val[j];
                        s_val[j] = tv;
                        const int32_t ti = s_idx[i];
                        s_idx[i] = s_idx[j];
                        s_idx[j] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }

    const size_t out_base = static_cast<size_t>(row) * topk;
    for (int32_t j = tid; j < topk; j += nthreads) {
        if (j < k_eff) {
            out_indices[out_base + j] = s_idx[j];
            out_scores[out_base + j] = s_val[j];
        } else {
            out_indices[out_base + j] = -1;
            out_scores[out_base + j] = -INFINITY;
        }
    }
}

// ---------------------------------------------------------------------------
// Fused ReLU²(clamp) + Q8_1
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ int32_t warp_reduce_sum_i32(int32_t v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

// 워프 1개가 32원소 Q8_1 블록 1개를 처리한다.
// - x: [rows, cols]
// - out_q: [rows, cols]
// - out_d/out_s: [rows, ceil(cols/32)] (d = absmax/127, s = d * sum(q))
extern "C" __global__ __launch_bounds__(RELU2_Q8_1_THREADS) void relu2_clamped_q8_1_kernel(
    const float* __restrict__ x,
    int8_t* __restrict__ out_q,
    float* __restrict__ out_d,
    float* __restrict__ out_s,
    int32_t rows,
    int32_t cols,
    float clamp
) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (x == nullptr || out_q == nullptr || out_d == nullptr || out_s == nullptr) {
        return;
    }
    if (!(clamp >= 0.0f)) {
        return;
    }

    const int32_t blocks_per_row = (cols + RELU2_Q8_1_BLOCK - 1) / RELU2_Q8_1_BLOCK;
    const int64_t total_blocks =
        static_cast<int64_t>(rows) * static_cast<int64_t>(blocks_per_row);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t warps_per_block =
        static_cast<int32_t>(blockDim.x >> 5);
    if (warps_per_block <= 0) {
        return;
    }
    const int64_t wb64 =
        static_cast<int64_t>(blockIdx.x) * warps_per_block + warp;
    if (wb64 >= total_blocks) {
        return;
    }
    const int32_t wb = static_cast<int32_t>(wb64);
    const int32_t row = wb / blocks_per_row;
    const int32_t block_col = wb - row * blocks_per_row;
    const int32_t col = block_col * RELU2_Q8_1_BLOCK + lane;

    float y = 0.0f;
    if (col < cols) {
        float v = x[static_cast<size_t>(row) * cols + col];
        v = fminf(fmaxf(v, -clamp), clamp);
        v = fmaxf(v, 0.0f);
        y = v * v;
    }

    const float absmax = warp_reduce_max_f32(fabsf(y));
    const float d = absmax / 127.0f;
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int32_t q = __float2int_rn(y * inv_d);
    if (q < -127) {
        q = -127;
    } else if (q > 127) {
        q = 127;
    }
    if (col < cols) {
        out_q[static_cast<size_t>(row) * cols + col] = static_cast<int8_t>(q);
    }

    const int32_t qsum = warp_reduce_sum_i32(q);
    if (lane == 0) {
        const size_t bidx =
            static_cast<size_t>(row) * blocks_per_row + block_col;
        out_d[bidx] = d;
        out_s[bidx] = d * static_cast<float>(qsum);
    }
}

// ---------------------------------------------------------------------------
// GDP prompt scan (8 lanes/row + double-buffered cp.async)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void cp_async_f32(
    float* smem_dst,
    const float* gmem_src
) {
    const uint32_t smem_addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4;\n"
        :
        : "r"(smem_addr), "l"(gmem_src)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_group0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

// GDP 선형 재귀:
//   state[r, c] = gate[r, t] * state[r, c] + k[r, t] * v[r, t, c]
//   out[r, t, c] = state[r, c]
// 8레인/행, 블록당 32행(256스레드), 동적 공유 메모리
// `2 * 32 * width * sizeof(float)` 바이트를 이중 버퍼로 사용한다.
extern "C" __global__ __launch_bounds__(GDP_THREADS) void gdp_scan_prompt_sm86_kernel(
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ gate,
    const float* __restrict__ state_in,
    float* __restrict__ out,
    float* __restrict__ state_out,
    int32_t rows,
    int32_t steps,
    int32_t width
) {
    if (rows <= 0 || steps <= 0 || width <= 0) {
        return;
    }
    if (width > GDP_LANES_PER_ROW * GDP_MAX_COLS_PER_LANE) {
        return;
    }
    if (k == nullptr || v == nullptr || gate == nullptr || state_in == nullptr ||
        out == nullptr || state_out == nullptr) {
        return;
    }

    extern __shared__ float smem[];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t gid = tid >> 3;
    const int32_t lane = tid & 7;
    const int32_t row = static_cast<int32_t>(blockIdx.x) * GDP_ROWS_PER_BLOCK + gid;
    if (row >= rows) {
        return;
    }

    float* vbuf0 = smem;
    float* vbuf1 = smem + GDP_ROWS_PER_BLOCK * width;

    float st[GDP_MAX_COLS_PER_LANE];
    int32_t ncols = 0;
    const size_t state_row = static_cast<size_t>(row) * width;
    for (int32_t c = lane; c < width; c += GDP_LANES_PER_ROW) {
        st[ncols] = state_in[state_row + c];
        ++ncols;
    }

    const size_t seq_base = static_cast<size_t>(row) * steps;

    // t = 0 프리페치.
    {
        const float* vsrc = v + seq_base * width;
        float* vdst = vbuf0 + static_cast<size_t>(gid) * width;
        for (int32_t c = lane; c < width; c += GDP_LANES_PER_ROW) {
            cp_async_f32(vdst + c, vsrc + c);
        }
        cp_async_commit_group();
        cp_async_wait_group0();
    }

    int32_t cur = 0;
    for (int32_t t = 0; t < steps; ++t) {
        if (t + 1 < steps) {
            const float* vsrc =
                v + (seq_base + static_cast<size_t>(t + 1)) * width;
            float* vdst = ((cur == 0) ? vbuf1 : vbuf0) +
                          static_cast<size_t>(gid) * width;
            for (int32_t c = lane; c < width; c += GDP_LANES_PER_ROW) {
                cp_async_f32(vdst + c, vsrc + c);
            }
            cp_async_commit_group();
        }

        const size_t step_idx = seq_base + static_cast<size_t>(t);
        const float gval = gate[step_idx];
        const float kval = k[step_idx];
        const float* vcur = ((cur == 0) ? vbuf0 : vbuf1) +
                            static_cast<size_t>(gid) * width;
        const size_t out_base = step_idx * width;
        int32_t j = 0;
        for (int32_t c = lane; c < width; c += GDP_LANES_PER_ROW) {
            const float val = gval * st[j] + kval * vcur[c];
            st[j] = val;
            out[out_base + c] = val;
            ++j;
        }

        if (t + 1 < steps) {
            cp_async_wait_group0();
            cur ^= 1;
        }
    }

    int32_t j = 0;
    for (int32_t c = lane; c < width; c += GDP_LANES_PER_ROW) {
        state_out[state_row + c] = st[j];
        ++j;
    }
}
