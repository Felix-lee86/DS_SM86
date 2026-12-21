// sm_86 NVFP4 M=16/32 MMA 커널 4단계 실 GPU 검증 + m64 대비 속도 측정.
// 빌드: nvcc -O3 -arch=sm_86 -I kernels/sm86 nvfp4_mma_m16_microtest.cu -o /tmp/mtest
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>

#include "nvfp4_gemv.cu"

#define CUDA_CHECK(expr) do { \
    cudaError_t _err = (expr); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_err)); \
        exit(2); \
    } \
} while (0)

static uint16_t host_f32_to_bf16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t rounded = bits + 0x7FFFu + lsb;
    return static_cast<uint16_t>(rounded >> 16);
}

static float host_bf16_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static float host_e4m3_f32(uint8_t code) {
    uint32_t b = code & 0x7Fu;
    uint32_t sign = (b >> 7) & 1u;
    uint32_t e = (b >> 3) & 0x0Fu;
    uint32_t m = b & 0x07u;
    float mag;
    if (e == 0) {
        mag = static_cast<float>(m) * ldexpf(1.0f, -9);
    } else if (e == 15 && m == 7) {
        return NAN;
    } else {
        mag = static_cast<float>(8 + m) * ldexpf(1.0f, static_cast<int>(e) - 10);
    }
    return sign ? -mag : mag;
}

static const float E2M1_SPEC[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
static float host_e2m1_f32(uint8_t code) {
    float mag = E2M1_SPEC[code & 7u];
    return (code & 8u) ? -mag : mag;
}

// 1단계: E2M1 16코드 → BF16 비트 디코딩 및 init_pairs 실제 LUT 검증.
__global__ void test_e2m1_bf16_kernel(uint16_t* out_codes) {
    int i = static_cast<int>(threadIdx.x);
    if (i < 16) {
        out_codes[i] = e2m1_decode_bf16_branchless(static_cast<uint32_t>(i));
    }
}

__global__ void test_init_pairs_kernel(uint16_t* pair_lo, uint16_t* pair_hi,
                                       uint16_t* scale_bits) {
    __shared__ __nv_bfloat162 pairs[256], scale[128];
    init_pairs(pairs, scale);
    int i = static_cast<int>(threadIdx.x);
    if (i < 256) {
        pair_lo[i] = __bfloat16_as_ushort(pairs[i].x);
        pair_hi[i] = __bfloat16_as_ushort(pairs[i].y);
    }
    if (i < 128) {
        scale_bits[i] = __bfloat16_as_ushort(scale[i].x);
    }
}

// 2단계: m16n8k16.row.col 레인 프래그먼트 매핑 단위행렬/인덱스 검증.
__global__ void test_mma_lane_kernel(const uint16_t* A, const uint16_t* B, float* C) {
    int lane = static_cast<int>(threadIdx.x);
    int g = lane >> 2;
    int t = lane & 3;
    auto pack = [](uint16_t lo, uint16_t hi) {
        return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    };
    uint32_t a0 = pack(A[g * 16 + 2 * t], A[g * 16 + 2 * t + 1]);
    uint32_t a1 = pack(A[(g + 8) * 16 + 2 * t], A[(g + 8) * 16 + 2 * t + 1]);
    uint32_t a2 = pack(A[g * 16 + 2 * t + 8], A[g * 16 + 2 * t + 9]);
    uint32_t a3 = pack(A[(g + 8) * 16 + 2 * t + 8], A[(g + 8) * 16 + 2 * t + 9]);
    uint32_t b0 = pack(B[(2 * t) * 8 + g], B[(2 * t + 1) * 8 + g]);
    uint32_t b1 = pack(B[(2 * t + 8) * 8 + g], B[(2 * t + 9) * 8 + g]);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    C[g * 8 + 2 * t] = d0;
    C[g * 8 + 2 * t + 1] = d1;
    C[(g + 8) * 8 + 2 * t] = d2;
    C[(g + 8) * 8 + 2 * t + 1] = d3;
}

static int run_gemm(bool softcap, int m, int n, int k,
                    const std::vector<uint8_t>& packed,
                    const std::vector<uint8_t>& scales,
                    const std::vector<uint16_t>& x,
                    float tensor_scale,
                    std::vector<float>& out) {
    size_t p_bytes = packed.size();
    size_t s_bytes = scales.size();
    size_t x_bytes = x.size() * sizeof(uint16_t);
    out.assign(static_cast<size_t>(m) * static_cast<size_t>(n), 0.0f);
    uint8_t *d_packed = nullptr, *d_scales = nullptr;
    uint16_t *d_x = nullptr;
    float *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_packed, p_bytes));
    CUDA_CHECK(cudaMalloc(&d_scales, s_bytes));
    CUDA_CHECK(cudaMalloc(&d_x, x_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, out.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_packed, packed.data(), p_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scales, scales.data(), s_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, x.data(), x_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out, 0, out.size() * sizeof(float)));
    dim3 grid(static_cast<unsigned>(n / 16));
    if (softcap) {
        nvfp4_mma_m16_bf16_softcap_kernel<<<grid, 256>>>(
            d_packed, d_scales, reinterpret_cast<const __nv_bfloat16*>(d_x), d_out,
            m, n, k, tensor_scale);
    } else {
        nvfp4_mma_m16_bf16_kernel<<<grid, 256>>>(
            d_packed, d_scales, reinterpret_cast<const __nv_bfloat16*>(d_x), d_out,
            m, n, k, tensor_scale);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_packed));
    CUDA_CHECK(cudaFree(d_scales));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_out));
    return 0;
}

int main() {
    int failures = 0;

    // ---------- 1단계 ----------
    {
        uint16_t* d_codes = nullptr;
        CUDA_CHECK(cudaMalloc(&d_codes, 16 * sizeof(uint16_t)));
        test_e2m1_bf16_kernel<<<1, 32>>>(d_codes);
        CUDA_CHECK(cudaDeviceSynchronize());
        uint16_t got[16];
        CUDA_CHECK(cudaMemcpy(got, d_codes, sizeof(got), cudaMemcpyDeviceToHost));
        int bad = 0;
        for (int c = 0; c < 16; ++c) {
            uint16_t expect = host_f32_to_bf16(host_e2m1_f32(static_cast<uint8_t>(c)));
            if (got[c] != expect) {
                printf("  [stage1] code=%d got=%04x expect=%04x\n", c, got[c], expect);
                ++bad;
            }
        }
        uint16_t *d_plo = nullptr, *d_phi = nullptr, *d_sc = nullptr;
        CUDA_CHECK(cudaMalloc(&d_plo, 256 * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_phi, 256 * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_sc, 128 * sizeof(uint16_t)));
        test_init_pairs_kernel<<<1, 256>>>(d_plo, d_phi, d_sc);
        CUDA_CHECK(cudaDeviceSynchronize());
        uint16_t plo[256], phi[256], sc[128];
        CUDA_CHECK(cudaMemcpy(plo, d_plo, sizeof(plo), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(phi, d_phi, sizeof(phi), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sc, d_sc, sizeof(sc), cudaMemcpyDeviceToHost));
        for (int i = 0; i < 256; ++i) {
            uint16_t elo = host_f32_to_bf16(host_e2m1_f32(static_cast<uint8_t>(i & 15)));
            uint16_t ehi = host_f32_to_bf16(host_e2m1_f32(static_cast<uint8_t>(i >> 4)));
            if (plo[i] != elo || phi[i] != ehi) ++bad;
        }
        for (int i = 0; i < 127; ++i) {
            uint16_t esc = host_f32_to_bf16(host_e4m3_f32(static_cast<uint8_t>(i)));
            if (sc[i] != esc) {
                printf("  [stage1/scale-LUT] code=%d got=%04x expect=%04x\n", i, sc[i], esc);
                ++bad;
            }
        }
        if (bad == 0) printf("[PASS] 1단계 E2M1→BF16 16코드 + init_pairs LUT 비트 일치(오차 0)\n");
        else { printf("[FAIL] 1단계 불일치 %d건\n", bad); ++failures; }
        CUDA_CHECK(cudaFree(d_codes));
        CUDA_CHECK(cudaFree(d_plo));
        CUDA_CHECK(cudaFree(d_phi));
        CUDA_CHECK(cudaFree(d_sc));
    }

    // ---------- 2단계 ----------
    {
        std::vector<uint16_t> A(256), B(128);
        auto test_case = [&](const char* label, const std::vector<uint16_t>& a,
                             const std::vector<uint16_t>& b, bool reversed) {
            uint16_t *dA = nullptr, *dB = nullptr;
            float* dC = nullptr;
            CUDA_CHECK(cudaMalloc(&dA, A.size() * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&dB, B.size() * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&dC, 128 * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dA, a.data(), A.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dB, b.data(), B.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            test_mma_lane_kernel<<<1, 32>>>(dA, dB, dC);
            CUDA_CHECK(cudaDeviceSynchronize());
            float got[128];
            CUDA_CHECK(cudaMemcpy(got, dC, sizeof(got), cudaMemcpyDeviceToHost));
            int bad = 0;
            for (int r = 0; r < 16; ++r) {
                for (int n = 0; n < 8; ++n) {
                    int src_row = reversed ? (15 - r) : r;
                    float expect = host_bf16_to_f32(b[src_row * 8 + n]);
                    if (got[r * 8 + n] != expect) {
                        if (bad < 4) {
                            printf("  [stage2] %s r=%d n=%d got=%g expect=%g\n",
                                   label, r, n, got[r * 8 + n], expect);
                        }
                        ++bad;
                    }
                }
            }
            if (bad != 0) { printf("[FAIL] 2단계 %s 불일치 %d건\n", label, bad); ++failures; }
            CUDA_CHECK(cudaFree(dA));
            CUDA_CHECK(cudaFree(dB));
            CUDA_CHECK(cudaFree(dC));
        };

        for (int i = 0; i < 16; ++i) A[i * 16 + i] = host_f32_to_bf16(1.0f);
        for (int k = 0; k < 16; ++k) for (int n = 0; n < 8; ++n)
            B[k * 8 + n] = host_f32_to_bf16(static_cast<float>(k * 8 + n));
        test_case("identity", A, B, false);

        std::fill(A.begin(), A.end(), 0);
        for (int r = 0; r < 16; ++r) A[r * 16 + (15 - r)] = host_f32_to_bf16(1.0f);
        test_case("reversed", A, B, true);

        std::vector<uint16_t> A2(256), B2(128);
        for (int r = 0; r < 16; ++r) for (int k = 0; k < 16; ++k)
            A2[r * 16 + k] = host_f32_to_bf16(static_cast<float>((r * 3 + k * 5) % 5));
        for (int k = 0; k < 16; ++k) for (int n = 0; n < 8; ++n)
            B2[k * 8 + n] = host_f32_to_bf16(static_cast<float>((k * 2 + n * 3) % 4));
        uint16_t *dA = nullptr, *dB = nullptr; float* dC = nullptr;
        CUDA_CHECK(cudaMalloc(&dA, 256 * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&dB, 128 * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&dC, 128 * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dA, A2.data(), 256 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, B2.data(), 128 * sizeof(uint16_t), cudaMemcpyHostToDevice));
        test_mma_lane_kernel<<<1, 32>>>(dA, dB, dC);
        CUDA_CHECK(cudaDeviceSynchronize());
        float got[128];
        CUDA_CHECK(cudaMemcpy(got, dC, sizeof(got), cudaMemcpyDeviceToHost));
        int bad = 0;
        for (int r = 0; r < 16; ++r) for (int n = 0; n < 8; ++n) {
            float expect = 0.0f;
            for (int k = 0; k < 16; ++k) {
                expect += host_bf16_to_f32(A2[r * 16 + k]) * host_bf16_to_f32(B2[k * 8 + n]);
            }
            if (got[r * 8 + n] != expect) ++bad;
        }
        if (bad != 0) { printf("[FAIL] 2단계 index 불일치 %d건\n", bad); ++failures; }
        CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
        if (failures == 0) printf("[PASS] 2단계 m16n8k16 레인 매핑(그룹 g=행 g/g+8) 단위행렬·인덱스 오차 0\n");
    }

    // ---------- 3단계 ----------
    {
        const int m = 8, n = 16, k = 32;
        std::vector<uint8_t> packed(n * (k / 2), 0x22);
        std::vector<uint8_t> scales(n * (k / 16), 0);
        for (int r = 0; r < n; ++r) { scales[r * 2] = 0x38; scales[r * 2 + 1] = 0x40; }
        std::vector<uint16_t> x_first(m * k, 0), x_second(m * k, 0), x_all(m * k, 0);
        for (int t = 0; t < m; ++t) {
            for (int c = 0; c < 16; ++c) x_first[t * k + c] = host_f32_to_bf16(1.0f);
            for (int c = 16; c < 32; ++c) x_second[t * k + c] = host_f32_to_bf16(1.0f);
            for (int c = 0; c < k; ++c) x_all[t * k + c] = host_f32_to_bf16(1.0f);
        }
        std::vector<float> out;
        int bad = 0;
        run_gemm(false, m, n, k, packed, scales, x_first, 0.5f, out);
        for (float v : out) if (v != 8.0f) ++bad;
        run_gemm(false, m, n, k, packed, scales, x_second, 0.5f, out);
        for (float v : out) if (v != 16.0f) ++bad;
        run_gemm(false, m, n, k, packed, scales, x_all, 1.0f, out);
        for (float v : out) if (v != 48.0f) ++bad;
        run_gemm(false, m, n, k, packed, scales, x_all, 2.0f, out);
        for (float v : out) if (v != 96.0f) ++bad;
        run_gemm(false, m, n, k, packed, scales, x_all, 0.25f, out);
        for (float v : out) if (v != 12.0f) ++bad;
        if (bad == 0) printf("[PASS] 3단계 16원소 UE4M3 경계 + F32 글로벌 스케일 비트 일치(오차 0)\n");
        else { printf("[FAIL] 3단계 불일치 %d건\n", bad); ++failures; }
    }

    // ---------- 4단계 ----------
    {
        const uint8_t scale_bytes[5] = {0x38, 0x3C, 0x40, 0x34, 0x30};
        const int ms[] = {1, 8, 9, 16, 17, 24, 25, 32};
        const int ns[] = {16, 32, 48};
        const int ks[] = {32, 64, 128};
        const float tensor_scale = 0.75f;
        int bad_total = 0, checked = 0, cases = 0;
        double max_abs = 0.0, max_rel = 0.0;
        for (int mi = 0; mi < 8; ++mi) for (int ni = 0; ni < 3; ++ni) for (int ki = 0; ki < 3; ++ki) {
            int m = ms[mi], n = ns[ni], k = ks[ki];
            std::vector<uint8_t> packed(n * (k / 2));
            std::vector<uint8_t> scales(n * (k / 16));
            for (int r = 0; r < n; ++r) {
                for (int c = 0; c < k; ++c) {
                    uint8_t code = static_cast<uint8_t>((r * 5 + c * 3 + 1) % 16);
                    size_t idx = static_cast<size_t>(r) * (k / 2) + (c >> 1);
                    if ((c & 1) == 0) packed[idx] |= code;
                    else packed[idx] |= static_cast<uint8_t>(code << 4);
                }
                for (int g = 0; g < k / 16; ++g) {
                    scales[r * (k / 16) + g] = scale_bytes[(r * 3 + g * 2) % 5];
                }
            }
            std::vector<uint16_t> x(static_cast<size_t>(m) * k);
            for (int t = 0; t < m; ++t) for (int c = 0; c < k; ++c) {
                float v = static_cast<float>(t) * 0.25f - 2.0f
                        + static_cast<float>(c % 7) * 0.375f;
                x[static_cast<size_t>(t) * k + c] = host_f32_to_bf16(v);
            }
            std::vector<float> out;
            run_gemm(false, m, n, k, packed, scales, x, tensor_scale, out);
            ++cases;
            for (int t = 0; t < m; ++t) for (int r = 0; r < n; ++r) {
                // FP32 먼저 완전 역양자화: w = e2m1 * s_block * s_global
                float ref = 0.0f;
                for (int c = 0; c < k; ++c) {
                    uint8_t byte = packed[static_cast<size_t>(r) * (k / 2) + (c >> 1)];
                    uint8_t code = ((c & 1) == 0) ? (byte & 0x0F) : (byte >> 4);
                    float sb = host_e4m3_f32(scales[r * (k / 16) + (c >> 4)]);
                    float w = host_e2m1_f32(code) * sb * tensor_scale;
                    float xv = host_bf16_to_f32(x[static_cast<size_t>(t) * k + c]);
                    ref = fmaf(w, xv, ref);
                }
                float got = out[static_cast<size_t>(t) * n + r];
                double abs_err = fabs(static_cast<double>(got) - static_cast<double>(ref));
                double rel_err = abs_err / (fabs(static_cast<double>(ref)) + 1e-6);
                if (abs_err > max_abs) max_abs = abs_err;
                if (rel_err > max_rel) max_rel = rel_err;
                double tol = fabs(static_cast<double>(ref)) * 1e-4 + 1e-4;
                if (abs_err > tol) {
                    if (bad_total < 4) {
                        printf("  [stage4] m=%d n=%d k=%d t=%d r=%d got=%g ref=%g err=%g\n",
                               m, n, k, t, r, got, ref, abs_err);
                    }
                    ++bad_total;
                }
                ++checked;
            }
        }
        printf("[%s] 4단계 전체 GEMM %d형상/%d원소 FP32 참조 대조: 불일치 %d, max_abs=%.3g max_rel=%.3g\n",
               bad_total == 0 ? "PASS" : "FAIL", cases, checked, bad_total, max_abs, max_rel);
        if (bad_total != 0) ++failures;

        // 소프트캡 변형(LM-head) 검증.
        int m = 17, n = 32, k = 64;
        std::vector<uint8_t> packed(n * (k / 2), 0x31);
        std::vector<uint8_t> scales(n * (k / 16), 0x38);
        std::vector<uint16_t> x(m * k);
        for (int i = 0; i < m * k; ++i) x[i] = host_f32_to_bf16(static_cast<float>((i % 11) - 5) * 0.125f);
        std::vector<float> raw, cap;
        run_gemm(false, m, n, k, packed, scales, x, 0.5f, raw);
        run_gemm(true, m, n, k, packed, scales, x, 0.5f, cap);
        int cap_bad = 0;
        for (size_t i = 0; i < raw.size(); ++i) {
            float expect = 20.0f * tanhf(raw[i] * 0.1961161345f / 20.0f);
            if (fabsf(cap[i] - expect) > 1e-4f * fabsf(expect) + 1e-5f) ++cap_bad;
        }
        if (cap_bad == 0) printf("[PASS] LM-head softcap 변형 17x32x64 일치\n");
        else { printf("[FAIL] softcap 불일치 %d건\n", cap_bad); ++failures; }
    }

    // ---------- 참고: M=17/32 m64 대비 속도 ----------
    {
        const int shapes[][2] = {{6656, 6656}, {19968, 6656}, {4096, 6656}, {151936, 6656}};
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        for (int si = 0; si < 4; ++si) {
            int n = shapes[si][0], k = shapes[si][1];
            for (int m : {17, 32}) {
                uint8_t *d_packed = nullptr, *d_scales = nullptr;
                __nv_bfloat16* d_x = nullptr;
                float* d_out = nullptr;
                CUDA_CHECK(cudaMalloc(&d_packed, static_cast<size_t>(n) * (k / 2)));
                CUDA_CHECK(cudaMalloc(&d_scales, static_cast<size_t>(n) * (k / 16)));
                CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(m) * k * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(m) * n * sizeof(float)));
                CUDA_CHECK(cudaMemset(d_packed, 0x22, static_cast<size_t>(n) * (k / 2)));
                CUDA_CHECK(cudaMemset(d_scales, 0x38, static_cast<size_t>(n) * (k / 16)));
                CUDA_CHECK(cudaMemset(d_x, 0, static_cast<size_t>(m) * k * sizeof(__nv_bfloat16)));
                dim3 grid(static_cast<unsigned>(n / 16));
                auto bench = [&](bool use_mma) {
                    for (int i = 0; i < 3; ++i) {
                        if (use_mma) nvfp4_mma_m16_bf16_kernel<<<grid, 256>>>(d_packed, d_scales, d_x, d_out, m, n, k, 1.0f);
                        else nvfp4_prefill_m64_kernel<<<grid, 256>>>(d_packed, d_scales, d_x, d_out, m, n, k, 1.0f);
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());
                    const int iters = 20;
                    CUDA_CHECK(cudaEventRecord(ev0));
                    for (int i = 0; i < iters; ++i) {
                        if (use_mma) nvfp4_mma_m16_bf16_kernel<<<grid, 256>>>(d_packed, d_scales, d_x, d_out, m, n, k, 1.0f);
                        else nvfp4_prefill_m64_kernel<<<grid, 256>>>(d_packed, d_scales, d_x, d_out, m, n, k, 1.0f);
                    }
                    CUDA_CHECK(cudaEventRecord(ev1));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    return ms / iters;
                };
                float old_ms = bench(false);
                float new_ms = bench(true);
                printf("[INFO] M=%d N=%d K=%d: m64=%.3f ms -> mma_m16=%.3f ms (%.2fx)\n",
                       m, n, k, old_ms, new_ms, old_ms / new_ms);
                CUDA_CHECK(cudaFree(d_packed));
                CUDA_CHECK(cudaFree(d_scales));
                CUDA_CHECK(cudaFree(d_x));
                CUDA_CHECK(cudaFree(d_out));
            }
        }
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    }

    printf("RESULT: %s (failures=%d)\n", failures == 0 ? "ALL PASS" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
