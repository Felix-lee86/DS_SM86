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

// 1b단계: prmt 레지스터 디코드(전수 65536 w16 + 128 scale) 검증.
__global__ void test_prmt_decode_kernel(uint32_t* pair01, uint32_t* pair23) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < 65536) {
        uint32_t p01 = 0, p23 = 0;
        dequant_e2m1x4_bf16x2(static_cast<uint32_t>(i), p01, p23);
        pair01[i] = p01;
        pair23[i] = p23;
    }
}

__global__ void test_scale_decode_kernel(uint32_t* out) {
    int i = static_cast<int>(threadIdx.x);
    if (i < 128) {
        out[i] = decode_e4m3_bf16x2_bits(static_cast<uint32_t>(i));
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

static int split_k_for(int n, int k) {
    int num_tiles = k / 256;
    int grid_x = n / 64;
    int split_k = 1;
    if (grid_x < 164) {
        split_k = (164 + grid_x - 1) / grid_x;
        if (split_k > num_tiles) split_k = num_tiles;
        if (split_k < 1) split_k = 1;
    }
    return split_k;
}

static int run_gemm_n64(bool softcap, int m, int n, int k,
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
    int split_k = split_k_for(n, k);
    dim3 grid(static_cast<unsigned>(n / 64), static_cast<unsigned>(split_k));
    if (softcap) {
        nvfp4_mma_m16_n64_bf16_softcap_kernel<<<grid, 256>>>(
            d_packed, d_scales, reinterpret_cast<const __nv_bfloat16*>(d_x), d_out,
            m, n, k, tensor_scale);
    } else {
        nvfp4_mma_m16_n64_bf16_kernel<<<grid, 256>>>(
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

    // ---------- 1b단계: prmt 레지스터 디코드 비트 일치 ----------
    {
        uint32_t *d_p01 = nullptr, *d_p23 = nullptr, *d_sc = nullptr;
        CUDA_CHECK(cudaMalloc(&d_p01, 65536 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_p23, 65536 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_sc, 128 * sizeof(uint32_t)));
        test_prmt_decode_kernel<<<256, 256>>>(d_p01, d_p23);
        test_scale_decode_kernel<<<1, 128>>>(d_sc);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint32_t> h01(65536), h23(65536), hsc(128);
        CUDA_CHECK(cudaMemcpy(h01.data(), d_p01, h01.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h23.data(), d_p23, h23.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hsc.data(), d_sc, hsc.size() * 4, cudaMemcpyDeviceToHost));
        int bad = 0;
        for (int w = 0; w < 65536; ++w) {
            for (int k = 0; k < 4; ++k) {
                uint8_t code = static_cast<uint8_t>((w >> (4 * k)) & 15);
                uint16_t expect = host_f32_to_bf16(host_e2m1_f32(code));
                uint32_t pair = (k < 2) ? h01[w] : h23[w];
                uint16_t got = static_cast<uint16_t>((pair >> (16 * (k & 1))) & 0xFFFF);
                if (got != expect) {
                    if (bad < 4) printf("  [stage1b] w=%04x k=%d got=%04x expect=%04x\n", w, k, got, expect);
                    ++bad;
                }
            }
        }
        for (int s = 0; s < 128; ++s) {
            uint16_t expect = (s == 127) ? 0x7FC0u
                : host_f32_to_bf16(host_e4m3_f32(static_cast<uint8_t>(s)));
            uint16_t got = static_cast<uint16_t>(hsc[s] & 0xFFFF);
            uint16_t got_hi = static_cast<uint16_t>(hsc[s] >> 16);
            if (got != expect || got_hi != expect) {
                if (bad < 8) printf("  [stage1b/scale] s=%d got=%04x/%04x expect=%04x\n", s, got, got_hi, expect);
                ++bad;
            }
        }
        if (bad == 0) printf("[PASS] 1b단계 prmt E2M1 65536 w16 + E4M3 128 scale 비트 일치(오차 0)\n");
        else { printf("[FAIL] 1b단계 불일치 %d건\n", bad); ++failures; }
        CUDA_CHECK(cudaFree(d_p01));
        CUDA_CHECK(cudaFree(d_p23));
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

    // ---------- 5단계: M1 GEMV prmt 디코드 + 2x 언롤 검증/대역폭 ----------
    {
        const int n = 16, k = 64;
        std::vector<uint8_t> packed(n * (k / 2));
        std::vector<uint8_t> scales(n * (k / 16));
        for (size_t i = 0; i < packed.size(); ++i) packed[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
        for (size_t i = 0; i < scales.size(); ++i) scales[i] = static_cast<uint8_t>(0x30 + (i * 5) % 0x11);
        std::vector<uint16_t> x(k);
        for (int i = 0; i < k; ++i) x[i] = host_f32_to_bf16(static_cast<float>((i % 9) - 4) * 0.25f);
        uint8_t *dp = nullptr, *ds = nullptr; uint16_t* dx = nullptr; float* dout = nullptr;
        CUDA_CHECK(cudaMalloc(&dp, packed.size()));
        CUDA_CHECK(cudaMalloc(&ds, scales.size()));
        CUDA_CHECK(cudaMalloc(&dx, x.size() * 2));
        CUDA_CHECK(cudaMalloc(&dout, n * 4));
        CUDA_CHECK(cudaMemcpy(dp, packed.data(), packed.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds, scales.data(), scales.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
        nvfp4_gemv_m1_lut_kernel<<<(n + 7) / 8, 256, 8192>>>(
            dp, ds, reinterpret_cast<const __nv_bfloat16*>(dx), dout, n, k, 0.5f);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> out(n);
        CUDA_CHECK(cudaMemcpy(out.data(), dout, n * 4, cudaMemcpyDeviceToHost));
        int bad = 0;
        for (int r = 0; r < n; ++r) {
            float ref = 0.0f;
            for (int c = 0; c < k; ++c) {
                uint8_t byte = packed[r * (k / 2) + (c >> 1)];
                uint8_t code = ((c & 1) == 0) ? (byte & 0x0F) : (byte >> 4);
                float sb = host_e4m3_f32(scales[r * (k / 16) + (c >> 4)]);
                float w = host_e2m1_f32(code) * sb * 0.5f;
                ref = fmaf(w, host_bf16_to_f32(x[c]), ref);
            }
            if (fabsf(out[r] - ref) > 1e-4f * fabsf(ref) + 1e-4f) ++bad;
        }
        if (bad == 0) printf("[PASS] 5단계 M1 GEMV prmt 디코드 + 2x 언롤 FP32 참조 일치\n");
        else { printf("[FAIL] 5단계 M1 GEMV 불일치 %d건\n", bad); ++failures; }
        CUDA_CHECK(cudaFree(dp)); CUDA_CHECK(cudaFree(ds));
        CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(dout));

        const int shapes[][2] = {{19968, 6656}, {151936, 6656}};
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        for (int si = 0; si < 2; ++si) {
            int nn = shapes[si][0], kk = shapes[si][1];
            uint8_t *p = nullptr, *s = nullptr; uint16_t* xv = nullptr; float* o = nullptr;
            size_t pb = static_cast<size_t>(nn) * (kk / 2);
            size_t sb = static_cast<size_t>(nn) * (kk / 16);
            CUDA_CHECK(cudaMalloc(&p, pb));
            CUDA_CHECK(cudaMalloc(&s, sb));
            CUDA_CHECK(cudaMalloc(&xv, static_cast<size_t>(kk) * 2));
            CUDA_CHECK(cudaMalloc(&o, static_cast<size_t>(nn) * 4));
            CUDA_CHECK(cudaMemset(p, 0x22, pb));
            CUDA_CHECK(cudaMemset(s, 0x38, sb));
            CUDA_CHECK(cudaMemset(xv, 0, static_cast<size_t>(kk) * 2));
            int g = (nn + 7) / 8;
            for (int i = 0; i < 5; ++i)
                nvfp4_gemv_m1_lut_kernel<<<g, 256, 8192>>>(p, s, reinterpret_cast<const __nv_bfloat16*>(xv), o, nn, kk, 1.0f);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int i = 0; i < 50; ++i)
                nvfp4_gemv_m1_lut_kernel<<<g, 256, 8192>>>(p, s, reinterpret_cast<const __nv_bfloat16*>(xv), o, nn, kk, 1.0f);
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            ms /= 50.0f;
            printf("[INFO] M=1 N=%d K=%d: %.3f ms -> %.1f GB/s\n",
                   nn, kk, ms, (double)(pb + sb) / (ms * 1e6));
            CUDA_CHECK(cudaFree(p)); CUDA_CHECK(cudaFree(s));
            CUDA_CHECK(cudaFree(xv)); CUDA_CHECK(cudaFree(o));
        }
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    }

    // ---------- 4b단계: N64/K256 cp.async 커널 FP32 참조 검증 ----------
    {
        const int ms[] = {1, 8, 9, 16};
        const int ns[] = {64, 128, 192};
        const int ks[] = {256, 512};
        const uint8_t scale_bytes[5] = {0x38, 0x3C, 0x40, 0x34, 0x30};
        const float tensor_scale = 0.75f;
        int bad_total = 0, checked = 0, cases = 0;
        double max_abs = 0.0;
        for (int mi = 0; mi < 4; ++mi) for (int ni = 0; ni < 3; ++ni) for (int ki = 0; ki < 2; ++ki) {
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
            run_gemm_n64(false, m, n, k, packed, scales, x, tensor_scale, out);
            ++cases;
            for (int t = 0; t < m; ++t) for (int r = 0; r < n; ++r) {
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
                if (abs_err > max_abs) max_abs = abs_err;
                double tol = fabs(static_cast<double>(ref)) * 1e-4 + 1e-4;
                if (abs_err > tol) {
                    if (bad_total < 4) {
                        printf("  [stage4b] m=%d n=%d k=%d t=%d r=%d got=%g ref=%g err=%g\n",
                               m, n, k, t, r, got, ref, abs_err);
                    }
                    ++bad_total;
                }
                ++checked;
            }
        }
        {
            int m = 16, n = 64, k = 512;
            std::vector<uint8_t> packed(n * (k / 2), 0x31);
            std::vector<uint8_t> scales(n * (k / 16), 0x38);
            std::vector<uint16_t> x(m * k);
            for (int i = 0; i < m * k; ++i) x[i] = host_f32_to_bf16(static_cast<float>((i % 11) - 5) * 0.125f);
            std::vector<float> raw, cap;
            run_gemm_n64(false, m, n, k, packed, scales, x, 0.5f, raw);
            run_gemm_n64(true, m, n, k, packed, scales, x, 0.5f, cap);
            for (size_t i = 0; i < raw.size(); ++i) {
                float expect = 20.0f * tanhf(raw[i] * 0.1961161345f / 20.0f);
                if (fabsf(cap[i] - expect) > 1e-4f * fabsf(expect) + 1e-5f) ++bad_total;
            }
        }
        printf("[%s] 4b단계 N64/K256 cp.async GEMM %d형상/%d원소 FP32 참조 대조: 불일치 %d, max_abs=%.3g\n",
               bad_total == 0 ? "PASS" : "FAIL", cases, checked, bad_total, max_abs);
        if (bad_total != 0) ++failures;
    }

    // ---------- 참고: M=16/17/32 m64 대비 속도 ----------
    {
        const int shapes[][2] = {
            {6656, 6656}, {19968, 6656}, {6656, 19968},
            {4096, 6656}, {151936, 6656},
        };
        const int nshapes = static_cast<int>(sizeof(shapes) / sizeof(shapes[0]));
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        for (int si = 0; si < nshapes; ++si) {
            int n = shapes[si][0], k = shapes[si][1];
            for (int m : {16, 17, 32}) {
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
                    for (int i = 0; i < 5; ++i) {
                        if (use_mma) nvfp4_mma_m16_bf16_kernel<<<grid, 256>>>(d_packed, d_scales, d_x, d_out, m, n, k, 1.0f);
                        else nvfp4_prefill_m64_kernel<<<grid, 256>>>(d_packed, d_scales, d_x, d_out, m, n, k, 1.0f);
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());
                    const int iters = 50;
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
                float n64_ms = 0.0f;
                if (m == 16 && (k % 256) == 0 && (n % 64) == 0) {
                    int split_k = split_k_for(n, k);
                    dim3 grid64(static_cast<unsigned>(n / 64), static_cast<unsigned>(split_k));
                    auto bench_n64 = [&]() {
                        for (int i = 0; i < 5; ++i) nvfp4_mma_m16_n64_bf16_kernel<<<grid64, 256>>>(d_packed, d_scales, d_x, d_out, m, n, k, 1.0f);
                        CUDA_CHECK(cudaDeviceSynchronize());
                        const int iters = 50;
                        CUDA_CHECK(cudaEventRecord(ev0));
                        for (int i = 0; i < iters; ++i) nvfp4_mma_m16_n64_bf16_kernel<<<grid64, 256>>>(d_packed, d_scales, d_x, d_out, m, n, k, 1.0f);
                        CUDA_CHECK(cudaEventRecord(ev1));
                        CUDA_CHECK(cudaEventSynchronize(ev1));
                        float ms = 0.0f;
                        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                        return ms / iters;
                    };
                    n64_ms = bench_n64();
                    printf("[INFO] M=%d N=%d K=%d: m64=%.3f ms -> mma_m16=%.3f ms -> n64_k256=%.3f ms (%.2fx vs m64, split_k=%d)\n",
                           m, n, k, old_ms, new_ms, n64_ms, old_ms / n64_ms, split_k);
                } else {
                    printf("[INFO] M=%d N=%d K=%d: m64=%.3f ms -> mma_m16=%.3f ms (%.2fx)\n",
                           m, n, k, old_ms, new_ms, old_ms / new_ms);
                }
                if (m == 16 && n == 151936) {
                    auto bench_softcap = [&]() {
                        for (int i = 0; i < 5; ++i) nvfp4_mma_m16_bf16_softcap_kernel<<<grid, 256>>>(d_packed, d_scales, d_x, d_out, m, n, k, 1.0f);
                        CUDA_CHECK(cudaDeviceSynchronize());
                        const int iters = 50;
                        CUDA_CHECK(cudaEventRecord(ev0));
                        for (int i = 0; i < iters; ++i) nvfp4_mma_m16_bf16_softcap_kernel<<<grid, 256>>>(d_packed, d_scales, d_x, d_out, m, n, k, 1.0f);
                        CUDA_CHECK(cudaEventRecord(ev1));
                        CUDA_CHECK(cudaEventSynchronize(ev1));
                        float ms = 0.0f;
                        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                        return ms / iters;
                    };
                    int split_k = split_k_for(n, k);
                    dim3 grid64(static_cast<unsigned>(n / 64), static_cast<unsigned>(split_k));
                    auto bench_n64_softcap = [&]() {
                        for (int i = 0; i < 5; ++i) nvfp4_mma_m16_n64_bf16_softcap_kernel<<<grid64, 256>>>(d_packed, d_scales, d_x, d_out, m, n, k, 1.0f);
                        CUDA_CHECK(cudaDeviceSynchronize());
                        const int iters = 50;
                        CUDA_CHECK(cudaEventRecord(ev0));
                        for (int i = 0; i < iters; ++i) nvfp4_mma_m16_n64_bf16_softcap_kernel<<<grid64, 256>>>(d_packed, d_scales, d_x, d_out, m, n, k, 1.0f);
                        CUDA_CHECK(cudaEventRecord(ev1));
                        CUDA_CHECK(cudaEventSynchronize(ev1));
                        float ms = 0.0f;
                        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                        return ms / iters;
                    };
                    printf("[INFO] M=16 N=%d K=%d softcap(mma_m16)=%.3f ms -> n64_k256=%.3f ms\n",
                           n, k, bench_softcap(), bench_n64_softcap());
                }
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
