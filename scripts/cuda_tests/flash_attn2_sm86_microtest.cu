// sm_86 FlashAttention-2 프리필 커널 4단계 검증 + 8K/16K 속도 측정.
// 빌드: nvcc -O3 -arch=sm_86 -I kernels/sm86 scripts/cuda_tests/flash_attn2_sm86_microtest.cu -lcublas -o /tmp/fa2_microtest
#define FA2_MICROTEST
#include "flash_attn2_sm86.cu"
#include "attn_sm86.cu"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>

#define CUDA_CHECK(expr) do { \
    cudaError_t _err = (expr); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_err)); \
        exit(2); \
    } \
} while (0)

#define CUBLAS_CHECK(expr) do { \
    cublasStatus_t _st = (expr); \
    if (_st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__, (int)_st); \
        exit(2); \
    } \
} while (0)

struct Cfg {
    int rows;
    int q_heads;
    int kv_heads;
    int head_dim;
    int start_pos;
    int committed;
    int ring_cells;
    int near_cells;
    int is_swa;
    int swa_window;
    int cell_bytes;
};

static uint16_t h_f32_to_bf16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t rounded = bits + 0x7FFFu + lsb;
    return static_cast<uint16_t>(rounded >> 16);
}

static float h_bf16_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static float h_bf16_round(float x) {
    return h_bf16_to_f32(h_f32_to_bf16(x));
}

static float h_half_to_f32(uint16_t h) {
    uint32_t s = (h >> 15) & 1u;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    if (e == 0) {
        if (m == 0) return s ? -0.0f : 0.0f;
        float v = static_cast<float>(m) * ldexpf(1.0f, -24);
        return s ? -v : v;
    }
    if (e == 31) {
        if (m == 0) return s ? -INFINITY : INFINITY;
        return NAN;
    }
    uint32_t bits = (s << 31) | ((e + 112u) << 23) | (m << 13);
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline int8_t code_k(int pos, int kv_head, int d) {
    return static_cast<int8_t>((pos * 13 + kv_head * 57 + d * 7) % 15 - 7);
}
static inline int8_t code_v(int pos, int kv_head, int d) {
    return static_cast<int8_t>((pos * 17 + kv_head * 31 + d * 11 + 5) % 15 - 7);
}

static void fill_cell(uint8_t* cell, int kv_heads, int cell_bytes, int kv_head,
                      int seed_pos, uint16_t ks_half, uint16_t vs_half,
                      bool simple_codes = false) {
    // 호출자가 셀/버퍼를 0으로 초기화하고, KV 헤드별로 반복 호출할 수 있다.
    for (int g = 0; g < 2; ++g) {
        int ko = (kv_head * 2 + g) * 2;
        cell[ko] = static_cast<uint8_t>(ks_half & 0xFF);
        cell[ko + 1] = static_cast<uint8_t>((ks_half >> 8) & 0xFF);
        int vo = (2 * kv_heads + kv_head * 2 + g) * 2;
        cell[vo] = static_cast<uint8_t>(vs_half & 0xFF);
        cell[vo + 1] = static_cast<uint8_t>((vs_half >> 8) & 0xFF);
    }
    int base = 8 * kv_heads;
    for (int d = 0; d < 128; ++d) {
        int8_t kc = simple_codes
            ? static_cast<int8_t>(((seed_pos * 3 + kv_head * 5 + d * 2) % 9) - 4)
            : code_k(seed_pos, kv_head, d);
        int8_t vc = simple_codes
            ? static_cast<int8_t>(((seed_pos * 5 + kv_head * 7 + d * 3) % 9) - 4)
            : code_v(seed_pos, kv_head, d);
        cell[base + kv_head * 128 + d] = static_cast<uint8_t>(kc);
        cell[base + kv_heads * 128 + kv_head * 128 + d] = static_cast<uint8_t>(vc);
    }
}

static void fill_buffer_cells(std::vector<uint8_t>& buf, int count, int kv_heads,
                              int cell_bytes, int seed_base, uint16_t ks = 0x3000,
                              uint16_t vs = 0x3800, bool simple_codes = false) {
    buf.assign(static_cast<size_t>(count) * cell_bytes, 0);
    for (int c = 0; c < count; ++c) {
        uint8_t* cell = buf.data() + static_cast<size_t>(c) * cell_bytes;
        for (int h = 0; h < kv_heads; ++h) {
            fill_cell(cell, kv_heads, cell_bytes, h, seed_base + c, ks, vs, simple_codes);
        }
    }
}

static std::vector<float> make_q(int rows, int q_heads, int seed) {
    size_t n = static_cast<size_t>(rows) * q_heads * 128;
    std::vector<float> q(n);
    for (size_t i = 0; i < n; ++i) {
        int v = (static_cast<int>(i % 100000) * 37 + seed * 11) % 101;
        q[i] = (v - 50) / 100.0f;
    }
    return q;
}

static const uint8_t* locate_cell_host(const Cfg& cfg, const uint8_t* hist,
                                       const uint8_t* far, const uint8_t* scratch,
                                       long kpos) {
    if (kpos < 0) return nullptr;
    if (kpos >= cfg.committed) {
        long rel = kpos - cfg.committed;
        if (rel >= cfg.rows) return nullptr;
        return scratch + rel * cfg.cell_bytes;
    }
    if (cfg.is_swa) {
        if (cfg.ring_cells <= 0) return nullptr;
        int slot = static_cast<int>(kpos % cfg.ring_cells);
        return hist + static_cast<size_t>(slot) * cfg.cell_bytes;
    }
    if (kpos < cfg.near_cells) {
        return hist + static_cast<size_t>(kpos) * cfg.cell_bytes;
    }
    return far + static_cast<size_t>(kpos - cfg.near_cells) * cfg.cell_bytes;
}

static void decode_cell_kv(const uint8_t* cell, int num_kv_heads, int kv_head, int d,
                           float& kf, float& vf) {
    int group = d >> 6;
    int ko = (kv_head * 2 + group) * 2;
    int vo = (2 * num_kv_heads + kv_head * 2 + group) * 2;
    uint16_t kb = static_cast<uint16_t>(cell[ko] | (cell[ko + 1] << 8));
    uint16_t vb = static_cast<uint16_t>(cell[vo] | (cell[vo + 1] << 8));
    float ks = h_half_to_f32(kb);
    float vs = h_half_to_f32(vb);
    int base = 8 * num_kv_heads;
    int8_t kc = static_cast<int8_t>(cell[base + kv_head * 128 + d]);
    int8_t vc = static_cast<int8_t>(cell[base + num_kv_heads * 128 + kv_head * 128 + d]);
    kf = h_bf16_round(static_cast<float>(kc) * ks);
    vf = h_bf16_round(static_cast<float>(vc) * vs);
}

// -------------------- 1단계: Q/K/V SRAM 로드 + m16n8k16 레인 매핑 --------------------

__global__ void fa2_test_qk_kernel(
    const float* q, const uint8_t* hist, const uint8_t* scratch, float* scores,
    int rows, int q_heads, int kv_heads, int q_head, int kv_head,
    int committed, int ring_cells, int near_cells, int is_swa, int cell_bytes,
    int tile_start) {
    __shared__ __nv_bfloat16 sQ[FA2_BR][FA2_Q_STRIDE];
    __shared__ __nv_bfloat16 sK[FA2_BC][FA2_K_STRIDE];
    __shared__ __nv_bfloat16 sV[FA2_HEAD_DIM][FA2_V_STRIDE];
    if (threadIdx.x < 32) {
        fa2_load_q_warp(q, &sQ[0][0], 0, rows, q_head, q_heads);
    }
    fa2_load_kv_tile(hist, nullptr, scratch, tile_start, kv_head, kv_heads,
                     committed, rows, is_swa, ring_cells, near_cells, cell_bytes,
                     &sK[0][0], &sV[0][0]);
    __syncthreads();
    if (threadIdx.x < 32) {
        int lane = threadIdx.x;
        int g = lane >> 2;
        int t = lane & 3;
        for (int nt = 0; nt < 4; ++nt) {
            float tmp[4];
            fa2_mma_qk_nt(&sQ[0][0], &sK[0][0], nt * 8, tmp);
            int key = nt * 8 + 2 * t;
            scores[g * 32 + key] = tmp[0];
            scores[g * 32 + key + 1] = tmp[1];
            scores[(g + 8) * 32 + key] = tmp[2];
            scores[(g + 8) * 32 + key + 1] = tmp[3];
        }
    }
}

__global__ void fa2_test_pv_kernel(
    const uint8_t* hist, const uint8_t* scratch, const uint16_t* p_bf16, float* out,
    int rows, int kv_heads, int kv_head, int committed, int ring_cells,
    int near_cells, int is_swa, int cell_bytes, int tile_start) {
    __shared__ __nv_bfloat16 sK[FA2_BC][FA2_K_STRIDE];
    __shared__ __nv_bfloat16 sV[FA2_HEAD_DIM][FA2_V_STRIDE];
    __shared__ __nv_bfloat16 sP[FA2_BR][FA2_P_STRIDE];
    fa2_load_kv_tile(hist, nullptr, scratch, tile_start, kv_head, kv_heads,
                     committed, rows, is_swa, ring_cells, near_cells, cell_bytes,
                     &sK[0][0], &sV[0][0]);
    __syncthreads();
    for (int idx = threadIdx.x; idx < 16 * 32; idx += blockDim.x) {
        int r = idx / 32;
        int k = idx % 32;
        sP[r][k] = __ushort_as_bfloat16(p_bf16[idx]);
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        int lane = threadIdx.x;
        int g = lane >> 2;
        int t = lane & 3;
        float o[16][4];
        for (int nt = 0; nt < 16; ++nt)
            for (int j = 0; j < 4; ++j) o[nt][j] = 0.0f;
        for (int nt = 0; nt < 16; ++nt) {
            fa2_mma_pv_kchunk(&sP[0][0], &sV[0][0], nt * 8, 0,
                              o[nt][0], o[nt][1], o[nt][2], o[nt][3]);
            fa2_mma_pv_kchunk(&sP[0][0], &sV[0][0], nt * 8, 1,
                              o[nt][0], o[nt][1], o[nt][2], o[nt][3]);
        }
        for (int nt = 0; nt < 16; ++nt) {
            int d = nt * 8 + 2 * t;
            out[g * 128 + d] = o[nt][0];
            out[g * 128 + d + 1] = o[nt][1];
            out[(g + 8) * 128 + d] = o[nt][2];
            out[(g + 8) * 128 + d + 1] = o[nt][3];
        }
    }
}

static void stage1_mma_mapping() {
    printf("[stage1] Q/K/V SRAM load + m16n8k16 lane mapping exact check\n");
    const int rows = 32, q_heads = 32, kv_heads = 2, cell_bytes = 544;
    const int q_head = 17, kv_head = q_head / 16;
    std::vector<uint8_t> scratch;
    fill_buffer_cells(scratch, rows, kv_heads, cell_bytes, 0, 0x3C00, 0x3C00, true);
    std::vector<float> q(static_cast<size_t>(rows) * q_heads * 128);
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = static_cast<float>((static_cast<int>(i % 7)) - 3);
    }
    float* d_q;
    uint8_t* d_scratch;
    float* d_scores;
    CUDA_CHECK(cudaMalloc(&d_q, q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch.size()));
    CUDA_CHECK(cudaMalloc(&d_scores, 16 * 32 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scratch, scratch.data(), scratch.size(), cudaMemcpyHostToDevice));
    fa2_test_qk_kernel<<<1, 128>>>(d_q, nullptr, d_scratch, d_scores,
        rows, q_heads, kv_heads, q_head, kv_head, 0, 0, 0, 0, cell_bytes, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> got_s(16 * 32);
    CUDA_CHECK(cudaMemcpy(got_s.data(), d_scores, got_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_s_err = 0.0f;
    for (int r = 0; r < 16; ++r) {
        for (int k = 0; k < 32; ++k) {
            const uint8_t* cell = d_scratch ? nullptr : nullptr;
            (void)cell;
            const uint8_t* hcell = scratch.data() + static_cast<size_t>(k) * cell_bytes;
            float expect = 0.0f;
            for (int d = 0; d < 128; ++d) {
                float kf, vf;
                decode_cell_kv(hcell, kv_heads, kv_head, d, kf, vf);
                float qv = h_bf16_round(q[(r * q_heads + q_head) * 128 + d]);
                expect += qv * kf;
            }
            float err = fabsf(got_s[r * 32 + k] - expect);
            if (err > max_s_err) max_s_err = err;
        }
    }
    printf("  QK lane mapping max_abs_err = %.9g (expected 0)\n", max_s_err);
    if (max_s_err != 0.0f) { fprintf(stderr, "stage1 QK mismatch\n"); exit(3); }

    std::vector<uint16_t> p(16 * 32, 0);
    for (int r = 0; r < 16; ++r)
        for (int k = 0; k < 32; ++k)
            p[r * 32 + k] = h_f32_to_bf16(static_cast<float>((r * 3 + k * 5) % 4));
    float* d_out_pv;
    uint16_t* d_p;
    CUDA_CHECK(cudaMalloc(&d_out_pv, 16 * 128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_p, p.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemcpy(d_p, p.data(), p.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    fa2_test_pv_kernel<<<1, 128>>>(nullptr, d_scratch, d_p, d_out_pv,
        rows, kv_heads, kv_head, 0, 0, 0, 0, cell_bytes, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> got_o(16 * 128);
    CUDA_CHECK(cudaMemcpy(got_o.data(), d_out_pv, got_o.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_o_err = 0.0f;
    for (int r = 0; r < 16; ++r) {
        for (int d = 0; d < 128; ++d) {
            float expect = 0.0f;
            for (int k = 0; k < 32; ++k) {
                const uint8_t* hcell = scratch.data() + static_cast<size_t>(k) * cell_bytes;
                float kf, vf;
                decode_cell_kv(hcell, kv_heads, kv_head, d, kf, vf);
                float pv = h_bf16_to_f32(p[r * 32 + k]);
                expect += pv * vf;
            }
            float err = fabsf(got_o[r * 128 + d] - expect);
            if (err > max_o_err) max_o_err = err;
        }
    }
    printf("  PV lane mapping max_abs_err = %.9g (expected 0)\n", max_o_err);
    if (max_o_err != 0.0f) { fprintf(stderr, "stage1 PV mismatch\n"); exit(3); }
    cudaFree(d_q); cudaFree(d_scratch); cudaFree(d_scores); cudaFree(d_out_pv); cudaFree(d_p);
}

// -------------------- 2/3단계: CPU 참조 + 커널 출력 비교 --------------------

struct HostKv {
    int key_lo;
    int num_keys;
    int kv_heads;
    std::vector<float> k;  // [num_keys][kv_heads][128]
    std::vector<float> v;
};

static HostKv predecode_kv(const Cfg& cfg, const uint8_t* hist, const uint8_t* far,
                           const uint8_t* scratch) {
    HostKv hk;
    hk.key_lo = cfg.is_swa ? std::max(0, cfg.start_pos + 1 - cfg.swa_window) : 0;
    int key_hi = cfg.committed + cfg.rows - 1;
    hk.num_keys = std::max(0, key_hi - hk.key_lo + 1);
    hk.kv_heads = cfg.kv_heads;
    size_t total = static_cast<size_t>(hk.num_keys) * cfg.kv_heads * 128;
    hk.k.assign(total, 0.0f);
    hk.v.assign(total, 0.0f);
    for (int ki = 0; ki < hk.num_keys; ++ki) {
        long kpos = hk.key_lo + ki;
        const uint8_t* cell = locate_cell_host(cfg, hist, far, scratch, kpos);
        if (!cell) continue;
        for (int h = 0; h < cfg.kv_heads; ++h) {
            size_t base = (static_cast<size_t>(ki) * cfg.kv_heads + h) * 128;
            for (int d = 0; d < 128; ++d) {
                float kf, vf;
                decode_cell_kv(cell, cfg.kv_heads, h, d, kf, vf);
                hk.k[base + d] = kf;
                hk.v[base + d] = vf;
            }
        }
    }
    return hk;
}

static void golden_row_head(const Cfg& cfg, const HostKv& hk,
                            const float* q, int row, int q_head,
                            float* out128) {
    int group = cfg.q_heads / cfg.kv_heads;
    int kv_head = q_head / group;
    long qpos = static_cast<long>(cfg.start_pos) + row;
    long hi_long = std::min<long>(qpos, cfg.committed + cfg.rows - 1);
    long lo_long = hk.key_lo;
    if (cfg.is_swa) lo_long = std::max<long>(lo_long, qpos + 1 - cfg.swa_window);
    float qb[128];
    for (int d = 0; d < 128; ++d) {
        qb[d] = h_bf16_round(q[(static_cast<size_t>(row) * cfg.q_heads + q_head) * 128 + d]);
    }
    if (lo_long > hi_long) {
        for (int d = 0; d < 128; ++d) out128[d] = 0.0f;
        return;
    }
    int nkeys = static_cast<int>(hi_long - lo_long + 1);
    std::vector<float> scores(nkeys);
    float max_s = -INFINITY;
    for (int i = 0; i < nkeys; ++i) {
        int ki = static_cast<int>(lo_long + i - hk.key_lo);
        const float* kvec = &hk.k[(static_cast<size_t>(ki) * hk.kv_heads + kv_head) * 128];
        float dot = 0.0f;
        for (int d = 0; d < 128; ++d) dot += qb[d] * kvec[d];
        scores[i] = dot;
        if (dot > max_s) max_s = dot;
    }
    float sum = 0.0f;
    for (int i = 0; i < nkeys; ++i) sum += expf(scores[i] - max_s);
    float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (int d = 0; d < 128; ++d) out128[d] = 0.0f;
    for (int i = 0; i < nkeys; ++i) {
        int ki = static_cast<int>(lo_long + i - hk.key_lo);
        float pb = h_bf16_round(expf(scores[i] - max_s));
        const float* vvec = &hk.v[(static_cast<size_t>(ki) * hk.kv_heads + kv_head) * 128];
        for (int d = 0; d < 128; ++d) out128[d] += pb * vvec[d] * inv;
    }
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static dim3 fa2_grid(const Cfg& cfg) {
    int group = cfg.q_heads / cfg.kv_heads;
    return dim3((cfg.rows + 15) / 16, cfg.kv_heads, (group + 3) / 4);
}

static void launch_fa2(const float* q, float* out, const uint8_t* hist,
                       const uint8_t* far, const uint8_t* scratch, const Cfg& cfg) {
    flash_attn2_prefill_bf16_kernel<<<fa2_grid(cfg), 128>>>(
        q, out, hist, far, scratch,
        cfg.rows, cfg.q_heads, cfg.kv_heads, cfg.start_pos, cfg.committed,
        cfg.ring_cells, cfg.near_cells, cfg.is_swa, cfg.swa_window, cfg.cell_bytes);
}

static int round16(int v) { return (v + 15) / 16 * 16; }

// 기존 attn_sm86.cu 보조 커널 + cuBLAS BF16 Strided-Batched 참조 경로.
static void gpu_cublas_reference(const float* q, float* out, const uint8_t* hist,
                                 const uint8_t* far, const uint8_t* scratch,
                                 const Cfg& cfg) {
    const int tile_rows = 128;
    long total_end = static_cast<long>(cfg.committed) + cfg.rows;
    long max_span = cfg.is_swa
        ? std::min<long>(total_end, static_cast<long>(cfg.swa_window) + tile_rows + 16)
        : total_end;
    int ctx_pad_max = round16(static_cast<int>(std::max<long>(16, max_span)));
    int m_pad_max = round16(std::min(tile_rows, cfg.rows));
    if (m_pad_max < 16) m_pad_max = 16;
    size_t q_bytes = static_cast<size_t>(cfg.q_heads) * m_pad_max * 128 * 2;
    size_t kv_bytes = static_cast<size_t>(cfg.kv_heads) * ctx_pad_max * 128 * 2;
    size_t s_bytes = static_cast<size_t>(cfg.q_heads) * ctx_pad_max * m_pad_max * 4;
    size_t p_bytes = static_cast<size_t>(cfg.q_heads) * ctx_pad_max * m_pad_max * 2;
    size_t o_bytes = static_cast<size_t>(cfg.q_heads) * 128 * m_pad_max * 4;
    size_t l_bytes = static_cast<size_t>(cfg.q_heads) * m_pad_max * 4;
    uint8_t *q_buf = nullptr, *k_buf = nullptr, *v_buf = nullptr;
    __nv_bfloat16 *p_buf = nullptr;
    float *s_buf = nullptr, *o_buf = nullptr, *l_buf = nullptr;
    CUDA_CHECK(cudaMalloc(&q_buf, q_bytes));
    CUDA_CHECK(cudaMalloc(&k_buf, kv_bytes));
    CUDA_CHECK(cudaMalloc(&v_buf, kv_bytes));
    CUDA_CHECK(cudaMalloc(&s_buf, s_bytes));
    CUDA_CHECK(cudaMalloc(&p_buf, p_bytes));
    CUDA_CHECK(cudaMalloc(&o_buf, o_bytes));
    CUDA_CHECK(cudaMalloc(&l_buf, l_bytes));
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetStream(handle, nullptr));
    int group = cfg.q_heads / cfg.kv_heads;

    for (int sub = 0; sub < cfg.rows; sub += tile_rows) {
        int qtile = std::min(tile_rows, cfg.rows - sub);
        int m_pad = std::max(16, round16(qtile));
        long min_pos = static_cast<long>(cfg.start_pos) + sub;
        long max_pos = min_pos + qtile - 1;
        long key_end = std::min<long>(max_pos, total_end - 1) + 1;
        long key_start = cfg.is_swa
            ? std::max<long>(0, min_pos + 1 - cfg.swa_window)
            : 0;
        long eff_ctx_long = key_end - key_start;
        if (eff_ctx_long < 0) eff_ctx_long = 0;
        int eff_ctx = static_cast<int>(eff_ctx_long);
        int ctx_pad = std::max(16, round16(eff_ctx));
        if (eff_ctx == 0) {
            for (int m = 0; m < qtile; ++m) {
                for (int h = 0; h < cfg.q_heads; ++h) {
                    memset(out + (static_cast<size_t>(sub + m) * cfg.q_heads + h) * 128,
                           0, 128 * sizeof(float));
                }
            }
            continue;
        }
        attn_kv_dequant_bf16_kernel<<<dim3(ctx_pad, cfg.kv_heads), 128>>>(
            hist, far, scratch, reinterpret_cast<__nv_bfloat16*>(k_buf),
            reinterpret_cast<__nv_bfloat16*>(v_buf), ctx_pad, eff_ctx,
            static_cast<int>(key_start), cfg.committed, cfg.kv_heads,
            cfg.ring_cells, cfg.near_cells, cfg.is_swa, cfg.cell_bytes);
        attn_q_to_bf16_kernel<<<dim3(m_pad, cfg.q_heads), 128>>>(
            q, reinterpret_cast<__nv_bfloat16*>(q_buf), sub, qtile, m_pad, cfg.q_heads);
        for (int h = 0; h < cfg.kv_heads; ++h) {
            const uint8_t* a = q_buf + static_cast<size_t>(h) * group * m_pad * 128 * 2;
            const uint8_t* b = k_buf + static_cast<size_t>(h) * ctx_pad * 128 * 2;
            float* c = s_buf + static_cast<size_t>(h) * group * ctx_pad * m_pad;
            float alpha = 1.0f, beta = 0.0f;
            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                handle, CUBLAS_OP_T, CUBLAS_OP_N, m_pad, ctx_pad, 128,
                &alpha, a, CUDA_R_16BF, 128,
                static_cast<long long>(m_pad) * 128,
                b, CUDA_R_16BF, 128, 0,
                &beta, c, CUDA_R_32F, m_pad,
                static_cast<long long>(ctx_pad) * m_pad,
                group, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
        attn_softmax_mask_bf16_kernel<<<dim3(cfg.q_heads, (m_pad + 31) / 32, 1), 256>>>(
            s_buf, p_buf, l_buf, qtile, m_pad, ctx_pad, eff_ctx, cfg.q_heads,
            sub, cfg.start_pos, static_cast<int>(key_start), cfg.swa_window, cfg.is_swa);
        for (int h = 0; h < cfg.kv_heads; ++h) {
            const uint8_t* a = reinterpret_cast<const uint8_t*>(p_buf) +
                static_cast<size_t>(h) * group * ctx_pad * m_pad * 2;
            const uint8_t* b = v_buf + static_cast<size_t>(h) * 128 * ctx_pad * 2;
            float* c = o_buf + static_cast<size_t>(h) * group * 128 * m_pad;
            float alpha = 1.0f, beta = 0.0f;
            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                handle, CUBLAS_OP_N, CUBLAS_OP_N, m_pad, 128, ctx_pad,
                &alpha, a, CUDA_R_16BF, m_pad,
                static_cast<long long>(ctx_pad) * m_pad,
                b, CUDA_R_16BF, ctx_pad, 0,
                &beta, c, CUDA_R_32F, m_pad,
                static_cast<long long>(128) * m_pad,
                group, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
        attn_out_transpose_kernel<<<dim3(m_pad, cfg.q_heads), 128>>>(
            o_buf, l_buf, out, qtile, m_pad, cfg.q_heads, sub);
    }
    CUBLAS_CHECK(cublasDestroy(handle));
    cudaFree(q_buf); cudaFree(k_buf); cudaFree(v_buf);
    cudaFree(s_buf); cudaFree(p_buf); cudaFree(o_buf); cudaFree(l_buf);
}

// -------------------- 2단계: 온라인 소프트맥스 --------------------

static void stage2_online_softmax() {
    printf("[stage2] online softmax (running max/l + rescaling) numeric check\n");
    Cfg cfg{2, 4, 1, 128, 40, 40, 0, 40, 0, 0, 272};
    std::vector<uint8_t> near(static_cast<size_t>(40) * cfg.cell_bytes, 0);
    for (int c = 0; c < 40; ++c) {
        uint8_t* cell = near.data() + static_cast<size_t>(c) * cfg.cell_bytes;
        fill_cell(cell, 1, cfg.cell_bytes, 0, c, 0x3400 /*0.25*/, 0x3800 /*0.5*/);
        // 타일 1(키32..39)에서 점수가 커지도록 K 코드를 양수로 만든다.
        for (int d = 0; d < 128; ++d) {
            int8_t kc = c < 32 ? -1 : (c < 40 ? 5 : 0);
            cell[8 + d] = static_cast<uint8_t>(kc);
            cell[8 + 128 + d] = static_cast<uint8_t>((c * 3 + d * 5) % 9 - 4);
        }
    }
    std::vector<uint8_t> scratch(static_cast<size_t>(2) * cfg.cell_bytes, 0);
    for (int r = 0; r < 2; ++r) {
        fill_cell(scratch.data() + static_cast<size_t>(r) * cfg.cell_bytes,
                  1, cfg.cell_bytes, 0, 900 + r, 0x3400, 0x3800);
    }
    std::vector<float> q(static_cast<size_t>(cfg.rows) * cfg.q_heads * 128, 0.5f);
    float *d_q, *d_out;
    uint8_t *d_near, *d_scratch;
    CUDA_CHECK(cudaMalloc(&d_q, q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_near, near.size()));
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch.size()));
    CUDA_CHECK(cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_near, near.data(), near.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scratch, scratch.data(), scratch.size(), cudaMemcpyHostToDevice));
    launch_fa2(d_q, d_out, d_near, nullptr, d_scratch, cfg);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> got(q.size());
    CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    HostKv hk = predecode_kv(cfg, near.data(), nullptr, scratch.data());
    std::vector<float> want(q.size(), 0.0f);
    float max_cpu = 0.0f;
    for (int r = 0; r < cfg.rows; ++r) {
        for (int h = 0; h < cfg.q_heads; ++h) {
            float out128[128];
            golden_row_head(cfg, hk, q.data(), r, h, out128);
            size_t base = (static_cast<size_t>(r) * cfg.q_heads + h) * 128;
            for (int d = 0; d < 128; ++d) {
                want[base + d] = out128[d];
                float e = fabsf(got[base + d] - out128[d]);
                if (e > max_cpu) max_cpu = e;
            }
        }
    }
    printf("  online softmax max_abs_err(vs CPU) = %.6g\n", max_cpu);
    if (!(max_cpu < 2e-2f)) { fprintf(stderr, "stage2 mismatch\n"); exit(3); }
    cudaFree(d_q); cudaFree(d_out); cudaFree(d_near); cudaFree(d_scratch);
}

// -------------------- 3단계: SWA 창 경계 + 조기 스킵 --------------------

static void stage3_swa_boundary_and_skip() {
    printf("[stage3] SWA 2048 window boundary mask + early tile skip\n");
    Cfg cfg{16, 32, 2, 128, 4096, 4096, 2048, 0, 1, 2048, 544};
    std::vector<uint8_t> hist(static_cast<size_t>(cfg.ring_cells) * cfg.cell_bytes, 0);
    for (int pos = cfg.committed - cfg.ring_cells; pos < cfg.committed; ++pos) {
        int slot = pos % cfg.ring_cells;
        uint8_t* cell = hist.data() + static_cast<size_t>(slot) * cfg.cell_bytes;
        for (int h = 0; h < cfg.kv_heads; ++h) {
            fill_cell(cell, cfg.kv_heads, cfg.cell_bytes, h, pos, 0x3000, 0x3800);
        }
        if (pos == cfg.committed - cfg.ring_cells) {
            // 창 밖 경계 키(2048): 만약 잘못 포함되면 결과가 크게 오염되도록 poison.
            for (int h = 0; h < cfg.kv_heads; ++h) {
                uint8_t* c = cell;
                int base = 8 * cfg.kv_heads;
                for (int d = 0; d < 128; ++d) {
                    c[base + h * 128 + d] = 127;
                    c[base + cfg.kv_heads * 128 + h * 128 + d] = 127;
                }
            }
        }
    }
    std::vector<uint8_t> scratch(static_cast<size_t>(cfg.rows) * cfg.cell_bytes, 0);
    for (int r = 0; r < cfg.rows; ++r) {
        uint8_t* cell = scratch.data() + static_cast<size_t>(r) * cfg.cell_bytes;
        for (int h = 0; h < cfg.kv_heads; ++h) {
            fill_cell(cell, cfg.kv_heads, cfg.cell_bytes, h,
                      cfg.committed + r, 0x3000, 0x3800);
        }
    }
    std::vector<float> q = make_q(cfg.rows, cfg.q_heads, 5);
    float *d_q, *d_out;
    uint8_t *d_hist, *d_scratch;
    CUDA_CHECK(cudaMalloc(&d_q, q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hist, hist.size()));
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch.size()));
    CUDA_CHECK(cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hist, hist.data(), hist.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scratch, scratch.data(), scratch.size(), cudaMemcpyHostToDevice));

    unsigned long long zero = 0;
    CUDA_CHECK(cudaMemcpyToSymbol(g_fa2_tile_loads, &zero, sizeof(zero)));
    launch_fa2(d_q, d_out, d_hist, nullptr, d_scratch, cfg);
    CUDA_CHECK(cudaDeviceSynchronize());
    unsigned long long loads = 0;
    CUDA_CHECK(cudaMemcpyFromSymbol(&loads, g_fa2_tile_loads, sizeof(loads)));
    // 8블록(2 kv × 4 z) × 65타일 = 520. 전체 타일(129)이면 1032회.
    printf("  tile load count = %llu (expected 520, skipped %llu)\n",
           loads, 1032ULL - loads);
    if (loads != 520ULL) { fprintf(stderr, "stage3 early skip mismatch\n"); exit(3); }

    std::vector<float> got(q.size());
    CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    HostKv hk = predecode_kv(cfg, hist.data(), nullptr, scratch.data());
    float max_err = 0.0f;
    for (int r = 0; r < cfg.rows; ++r) {
        for (int h = 0; h < cfg.q_heads; ++h) {
            float want[128];
            golden_row_head(cfg, hk, q.data(), r, h, want);
            size_t base = (static_cast<size_t>(r) * cfg.q_heads + h) * 128;
            for (int d = 0; d < 128; ++d) {
                float e = fabsf(got[base + d] - want[d]);
                if (e > max_err) max_err = e;
            }
        }
    }
    printf("  SWA boundary max_abs_err(vs CPU) = %.6g\n", max_err);
    if (!(max_err < 2e-2f)) { fprintf(stderr, "stage3 boundary mismatch\n"); exit(3); }
    cudaFree(d_q); cudaFree(d_out); cudaFree(d_hist); cudaFree(d_scratch);
}

// -------------------- 4단계: ctx 170/2677/8192 전체 프리필 대조 --------------------

static void stage4_full_ctx(int ctx, bool is_swa) {
    printf("[stage4] full prefill ctx=%d %s vs cuBLAS BF16 TC + CPU sample\n",
           ctx, is_swa ? "SWA(2048)" : "Global");
    Cfg cfg{ctx, 32, 2, 128, 0, 0, is_swa ? 2048 : 0,
            is_swa ? 0 : 32768, is_swa ? 1 : 0, is_swa ? 2048 : 0, 544};
    std::vector<uint8_t> scratch;
    fill_buffer_cells(scratch, ctx, cfg.kv_heads, cfg.cell_bytes, 0, 0x3000, 0x3800);
    std::vector<float> q = make_q(ctx, cfg.q_heads, 17 + ctx);
    float *d_q, *d_out, *d_ref;
    uint8_t* d_scratch;
    size_t q_bytes = q.size() * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_q, q_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, q_bytes));
    CUDA_CHECK(cudaMalloc(&d_ref, q_bytes));
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch.size()));
    CUDA_CHECK(cudaMemcpy(d_q, q.data(), q_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scratch, scratch.data(), scratch.size(), cudaMemcpyHostToDevice));
    launch_fa2(d_q, d_out, nullptr, nullptr, d_scratch, cfg);
    gpu_cublas_reference(d_q, d_ref, nullptr, nullptr, d_scratch, cfg);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> got(q.size()), ref(q.size());
    CUDA_CHECK(cudaMemcpy(got.data(), d_out, q_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref.data(), d_ref, q_bytes, cudaMemcpyDeviceToHost));
    float max_vs_cublas = max_abs_diff(got, ref);
    HostKv hk = predecode_kv(cfg, nullptr, nullptr, scratch.data());
    int rows[3] = {0, ctx / 2, ctx - 1};
    int heads[2] = {0, 31};
    float max_cpu = 0.0f;
    for (int ri = 0; ri < 3; ++ri) {
        int r = rows[ri];
        for (int hi = 0; hi < 2; ++hi) {
            int h = heads[hi];
            float want[128];
            golden_row_head(cfg, hk, q.data(), r, h, want);
            size_t base = (static_cast<size_t>(r) * cfg.q_heads + h) * 128;
            for (int d = 0; d < 128; ++d) {
                float e = fabsf(got[base + d] - want[d]);
                if (e > max_cpu) max_cpu = e;
            }
        }
    }
    printf("  max_abs_err vs cuBLAS BF16 TC = %.6g, vs CPU sample = %.6g\n",
           max_vs_cublas, max_cpu);
    if (!(max_vs_cublas < 2e-2f) || !(max_cpu < 3e-2f)) {
        fprintf(stderr, "stage4 ctx=%d %s mismatch\n", ctx, is_swa ? "SWA" : "Global");
        exit(3);
    }
    cudaFree(d_q); cudaFree(d_out); cudaFree(d_ref); cudaFree(d_scratch);
}

// -------------------- 5단계: 8K/16K 속도 측정 --------------------

static float time_fa2_case(const char* name, int start_pos, int is_swa, int iters) {
    Cfg cfg{2048, 32, 2, 128, start_pos, start_pos,
            is_swa ? 2048 : 0, is_swa ? 0 : 32768, is_swa ? 1 : 0,
            is_swa ? 2048 : 0, 544};
    std::vector<uint8_t> scratch;
    fill_buffer_cells(scratch, cfg.rows, cfg.kv_heads, cfg.cell_bytes, start_pos);
    std::vector<uint8_t> hist;
    if (is_swa) {
        hist.assign(static_cast<size_t>(cfg.ring_cells) * cfg.cell_bytes, 0);
        for (int pos = start_pos - cfg.ring_cells; pos < start_pos; ++pos) {
            int slot = pos % cfg.ring_cells;
            uint8_t* cell = hist.data() + static_cast<size_t>(slot) * cfg.cell_bytes;
            for (int h = 0; h < cfg.kv_heads; ++h) {
                fill_cell(cell, cfg.kv_heads, cfg.cell_bytes, h, pos, 0x3000, 0x3800);
            }
        }
    } else {
        fill_buffer_cells(hist, start_pos, cfg.kv_heads, cfg.cell_bytes, 0);
    }
    std::vector<float> q = make_q(cfg.rows, cfg.q_heads, 23);
    float *d_q, *d_out;
    uint8_t *d_hist = nullptr, *d_scratch;
    size_t q_bytes = q.size() * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_q, q_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, q_bytes));
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch.size()));
    if (!hist.empty()) CUDA_CHECK(cudaMalloc(&d_hist, hist.size()));
    CUDA_CHECK(cudaMemcpy(d_q, q.data(), q_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scratch, scratch.data(), scratch.size(), cudaMemcpyHostToDevice));
    if (!hist.empty()) CUDA_CHECK(cudaMemcpy(d_hist, hist.data(), hist.size(), cudaMemcpyHostToDevice));
    launch_fa2(d_q, d_out, d_hist, nullptr, d_scratch, cfg);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t ev_start, ev_end;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_end));
    CUDA_CHECK(cudaEventRecord(ev_start));
    for (int i = 0; i < iters; ++i) launch_fa2(d_q, d_out, d_hist, nullptr, d_scratch, cfg);
    CUDA_CHECK(cudaEventRecord(ev_end));
    CUDA_CHECK(cudaEventSynchronize(ev_end));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_end));
    ms /= iters;
    double flops = 2.0 * cfg.rows * cfg.q_heads *
        (is_swa ? (double)(cfg.swa_window + 16) : (double)(start_pos + cfg.rows)) * 128.0 * 2.0;
    printf("  %-26s : %.3f ms/launch (%.1f TFLOP/s equiv, iters=%d)\n",
           name, ms, flops / (ms * 1e-3) / 1e12, iters);
    cudaEventDestroy(ev_start); cudaEventDestroy(ev_end);
    cudaFree(d_q); cudaFree(d_out); cudaFree(d_scratch);
    if (d_hist) cudaFree(d_hist);
    return ms;
}

static void stage5_bench() {
    printf("[stage5] 8K/16K chunk(rows=2048/layer) FA2 speed\n");
    time_fa2_case("SWA   ctx=8K  rows=2048", 6144, 1, 5);
    time_fa2_case("SWA   ctx=16K rows=2048", 14336, 1, 5);
    time_fa2_case("Global ctx=8K  rows=2048", 6144, 0, 3);
    time_fa2_case("Global ctx=16K rows=2048", 14336, 0, 3);
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s sm_%d%d\n", prop.name, prop.major, prop.minor);
    stage1_mma_mapping();
    stage2_online_softmax();
    stage3_swa_boundary_and_skip();
    const int ctxs[3] = {170, 2677, 8192};
    for (int i = 0; i < 3; ++i) {
        stage4_full_ctx(ctxs[i], true);
        stage4_full_ctx(ctxs[i], false);
    }
    stage5_bench();
    printf("[microtest] ALL PASS\n");
    return 0;
}
