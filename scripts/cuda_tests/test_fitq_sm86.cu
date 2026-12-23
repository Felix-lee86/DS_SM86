// sm_86 FITQ 커널 검증 + RTX 3090 마이크로벤치 하네스.
// 빌드: nvcc -O3 -arch=sm_86 -I kernels/sm86 scripts/cuda_tests/test_fitq_sm86.cu -o /tmp/test_fitq_sm86
// 실행: CUDA_VISIBLE_DEVICES=0 /tmp/test_fitq_sm86 [/projects/models/fitq/spec/repo/FORMAT.md]

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <algorithm>

#include "fitq_sm86.cu"
#include "dflash2.cu"

#define CUDA_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA 오류 %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(2); \
    } \
} while (0)

#define REQUIRE(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "검증 실패 %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        exit(1); \
    } \
} while (0)

// ---------------------------------------------------------------------------
// 호스트 유틸 (FORMAT.md 규범 수식)
// ---------------------------------------------------------------------------
static uint16_t host_f32_to_bf16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, 4);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((bits >> 16) | 0x0040u);
    uint32_t lsb = (bits >> 16) & 1u;
    return (uint16_t)((bits + 0x7FFFu + lsb) >> 16);
}
static float host_bf16_to_f32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}
static float host_f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31u, m = h & 1023u, f;
    if (e == 31) f = s | 0x7F800000u | (m << 13);
    else if (e) f = s | ((e + 112) << 23) | (m << 13);
    else if (!m) f = s;
    else { e = 113; while (!(m & 1024u)) { m <<= 1; e--; } f = s | (e << 23) | ((m & 1023u) << 13); }
    float out;
    memcpy(&out, &f, 4);
    return out;
}
static uint16_t host_f32_to_f16(float x) {
    // 테스트용 단순 RNE 변환 (정상 범위 값만 사용).
    uint32_t bits;
    memcpy(&bits, &x, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = (int)((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp > 15) return (uint16_t)(sign | 0x7C00u);
    if (exp < -14) {
        if (exp < -24) return (uint16_t)sign;
        mant |= 0x800000u;
        int shift = -14 - exp + 13;
        uint32_t m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (m & 1u))) m++;
        return (uint16_t)(sign | m);
    }
    uint32_t h_exp = (uint32_t)(exp + 15) << 10;
    uint32_t h_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        h_mant++;
        if (h_mant == 0x400u) { h_mant = 0; h_exp += 0x400u; }
    }
    return (uint16_t)(sign | h_exp | h_mant);
}

// xorshift32 결정적 난수
static uint32_t rng_state = 0x12345678u;
static uint32_t xorshift32() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}
static float frand(float lo, float hi) {
    return lo + (hi - lo) * ((float)(xorshift32() & 0xFFFFFFu) / (float)0x1000000u);
}

// ---------------------------------------------------------------------------
// GPU 일반 FITQ 디코더 (19개 스펙 벡터 검증용: 7개 코드 전부 + ring)
// ---------------------------------------------------------------------------
__device__ uint32_t d_stream_bit(const uint32_t* w, long B, long x) {
    x %= B;
    if (x < 0) x += B;
    return (w[x >> 5] >> (31 - (x & 31))) & 1u;
}
__device__ uint32_t d_window(const uint32_t* w, long B, long e, int L) {
    uint32_t s = 0;
    for (int i = 0; i < L; i++) s = (s << 1) | d_stream_bit(w, B, e - L + i);
    return s;
}
__device__ uint32_t d_syav(uint32_t x, int t) {
    const uint32_t K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    uint32_t r1 = x * K[t & 3];
    return (r1 & 0x87878787u) * 0x11u + r1;
}
__device__ uint32_t d_coarse(uint32_t x, int t, int is_q2) {
    const uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    const uint32_t K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    uint32_t A = x * K0[t & 3];
    uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
    if (!is_q2) {
        uint32_t B = x * K1[t & 3];
        c += (B & 0x0F0F0F0Fu);
    }
    return c;
}
__device__ uint32_t d_fine(const uint32_t* wf, int t, int f_bits) {
    if (f_bits == 2) return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    if (f_bits == 3) {
        int g = t >> 3, s = t & 7;
        switch (s) {
            case 0: return wf[3 * g + 0] & 0x07070707u;
            case 1: return (wf[3 * g + 0] >> 3) & 0x07070707u;
            case 2: return wf[3 * g + 1] & 0x07070707u;
            case 3: return (wf[3 * g + 1] >> 3) & 0x07070707u;
            case 4: return wf[3 * g + 2] & 0x07070707u;
            case 5: return (wf[3 * g + 2] >> 3) & 0x07070707u;
            case 6: return ((wf[3 * g + 0] >> 6) & 0x03030303u) | ((wf[3 * g + 1] >> 4) & 0x04040404u);
            default: return ((wf[3 * g + 1] >> 7) & 0x01010101u) | ((wf[3 * g + 2] >> 5) & 0x06060606u);
        }
    }
    if (f_bits == 4) {
        uint32_t u = wf[t >> 1];
        return (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
    return 0u;
}
__global__ void gpu_spec_decode_kernel(const uint32_t* w, uint8_t* q, int code_id, int nvals) {
    // code_id: 0 t2, 1 t2p5, 2 t3, 3 t3p5, 4 t4, 5 t5, 6 t6
    const int kS[7] = {8, 10, 12, 0, 0, 0, 0};
    const int Ltab[7] = {32, 32, 32, 24, 32, 32, 32};
    const int n_steps = nvals / 4;
    const int syav = code_id <= 2;
    const int kS_c[7] = {0, 0, 0, 6, 8, 8, 8};
    const int f_bits[7] = {0, 0, 0, 2, 2, 3, 4};
    const int is_q2 = (code_id == 3);
    const uint32_t sc[7] = {0, 0, 0, 1, 1, 4, 4};
    const uint32_t delta[7] = {0, 0, 0, 4, 4, 7, 3};
    const int L = Ltab[code_id];
    for (int t = threadIdx.x; t < n_steps; t += blockDim.x) {
        uint32_t r;
        if (syav) {
            long B = (long)n_steps * kS[code_id];
            uint32_t x = d_window(w, B, (long)(t + 1) * kS[code_id], L);
            r = d_syav(x, t);
        } else {
            long Bc = (long)n_steps * kS_c[code_id];
            int Wc = (int)((Bc + 31L) / 32L);
            uint32_t x = d_window(w, Bc, (long)(t + 1) * kS_c[code_id], L);
            uint32_t c = d_coarse(x, t, is_q2);
            uint32_t f = d_fine(w + Wc, t, f_bits[code_id]);
            r = sc[code_id] * c + delta[code_id] * f;
        }
        for (int v = 0; v < 4; ++v) q[4 * t + v] = (uint8_t)(r >> (8 * v));
    }
}

// 실제 생산 커널의 스텝 디코더(t4/t2) 단독 검증용
__global__ void gpu_prod_step_kernel(const uint32_t* tile, uint8_t* q, int mode) {
    int t = threadIdx.x;
    if (t < 64) {
        uint32_t w = (mode == 0) ? fitq_t4_step_s8_word(tile, t) : fitq_t2_step_s8_word(tile, t);
        if (mode == 1) w ^= 0x80808080u;  // t2: signed(i8) → 원래 unsigned q
        for (int v = 0; v < 4; ++v) q[4 * t + v] = (uint8_t)(w >> (8 * v));
    }
}

// ---------------------------------------------------------------------------
// 벡터 파서
// ---------------------------------------------------------------------------
struct SpecVec {
    std::string code;
    int ring = 256;
    uint32_t unit_bits = 0;
    uint16_t srow = 0;
    std::vector<uint32_t> words;
    std::vector<int> qpref;
    long sum = 0;
    uint32_t check = 0;
    bool has_w = false;
    std::vector<uint32_t> w;
};
static int code_id_of(const std::string& c) {
    if (c == "t2") return 0;
    if (c == "t2p5") return 1;
    if (c == "t3") return 2;
    if (c == "t3p5") return 3;
    if (c == "t4") return 4;
    if (c == "t5") return 5;
    if (c == "t6") return 6;
    return -1;
}
static std::vector<SpecVec> parse_vectors(const std::string& path) {
    std::ifstream f(path);
    REQUIRE(f.good());
    std::string line;
    bool in_vec = false;
    std::vector<SpecVec> out;
    while (std::getline(f, line)) {
        if (line.find("vectors:begin") != std::string::npos) { in_vec = true; continue; }
        if (line.find("vectors:end") != std::string::npos) { break; }
        if (!in_vec) continue;
        std::istringstream ss(line);
        std::string tok;
        if (!(ss >> tok)) continue;
        if (tok == "code") {
            SpecVec v;
            ss >> v.code;
            std::string ring_tok;
            if (ss >> ring_tok) {
                if (ring_tok == "ring") ss >> v.ring;
            }
            out.push_back(v);
        } else if (tok == "unit") {
            std::string u;
            ss >> u; // f32:HEX
            auto pos = u.find(':');
            out.back().unit_bits = (uint32_t)std::stoul(u.substr(pos + 1), nullptr, 16);
        } else if (tok == "srow") {
            std::string h;
            ss >> h;
            out.back().srow = (uint16_t)std::stoul(h, nullptr, 16);
        } else if (tok == "words") {
            std::string h;
            while (ss >> h) out.back().words.push_back((uint32_t)std::stoul(h, nullptr, 16));
        } else if (tok == "q[0:64]" || tok == "q[0:32]") {
            int x;
            while (ss >> x) out.back().qpref.push_back(x);
        } else if (tok == "sum") {
            ss >> out.back().sum;
        } else if (tok == "check") {
            std::string h;
            ss >> h;
            out.back().check = (uint32_t)std::stoul(h, nullptr, 16);
        } else if (tok == "w[0:8]") {
            out.back().has_w = true;
            std::string h;
            while (ss >> h) out.back().w.push_back((uint32_t)std::stoul(h, nullptr, 16));
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// CPU 참조: 타일 디코딩 + GEMM 에필로그 + 역회전
// ---------------------------------------------------------------------------
static void cpu_decode_tile(int mode, const uint32_t* tile, int8_t* ws8) {
    // mode 0=t4, 1=t2. ws8는 signed int8 가중치(타일 순서 p=0..255).
    for (int t = 0; t < 64; ++t) {
        uint32_t r;
        if (mode == 0) {
            const uint32_t* w = tile;
            const uint32_t* wf = tile + 16;
            const int s = (t - 3) & 63;
            const int qi = s >> 2, sh = (s & 3) * 8;
            uint32_t a = w[qi], b = w[(qi + 1) & 15];
            uint32_t x = sh ? ((a << sh) | (b >> (32 - sh))) : a;
            static const uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
            static const uint32_t K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
            uint32_t Ax = x * K0[t & 3], Bx = x * K1[t & 3];
            uint32_t c = (Ax & 0x0F0F0F0Fu) + ((Ax >> 4) & 0x0F0F0F0Fu) + (Bx & 0x0F0F0F0Fu);
            uint32_t f = (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
            r = c + 4u * f;
            for (int v = 0; v < 4; ++v) ws8[4 * t + v] = (int8_t)((r >> (8 * v)) & 0xFFu);
        } else if (mode == 3) {
            // FORMAT.md §6.2/§6.6 규범: 12비트/스텝, 창 시작 비트 (12t-20) mod 768, SyAv 디코더(t2와 공용)
            static const uint32_t K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
            const int start = (12 * t - 20 + 768) % 768;
            const int wi = start >> 5, bo = start & 31;
            uint32_t a = tile[wi], b = tile[(wi + 1) % 24];
            uint32_t x = bo ? ((a << bo) | (b >> (32 - bo))) : a;
            uint32_t r1 = x * K[t & 3];
            uint32_t rr = (r1 & 0x87878787u) * 0x11u + r1;
            uint32_t u = rr ^ 0x80808080u;
            for (int v = 0; v < 4; ++v) ws8[4 * t + v] = (int8_t)((u >> (8 * v)) & 0xFFu);
        } else {
            static const uint32_t K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
            const int s = (t - 3) & 63;
            const int qi = s >> 2, sh = (s & 3) * 8;
            uint32_t a = tile[qi], b = tile[(qi + 1) & 15];
            uint32_t x = sh ? ((a << sh) | (b >> (32 - sh))) : a;
            uint32_t r1 = x * K[t & 3];
            uint32_t rr = (r1 & 0x87878787u) * 0x11u + r1;
            uint32_t u = rr ^ 0x80808080u;
            for (int v = 0; v < 4; ++v) ws8[4 * t + v] = (int8_t)((u >> (8 * v)) & 0xFFu);
        }
    }
}

static void cpu_fht(std::vector<float>& buf, int b, float inv) {
    for (int len = 1; len < b; len <<= 1) {
        for (int base = 0; base < b; base += 2 * len) {
            for (int i = 0; i < len; ++i) {
                float u = buf[base + i], v = buf[base + i + len];
                buf[base + i] = u + v;
                buf[base + i + len] = u - v;
            }
        }
    }
    for (int i = 0; i < b; ++i) buf[i] *= inv;
}

static void cpu_gemm_ref(
    int mode, const int8_t* a, const float* amax, const int32_t* sum_a,
    const uint32_t* streams, const uint8_t* u8, const uint16_t* s_row,
    const uint32_t* out_signs, float* out, int M, int N, int K, float unit, int rot_out
) {
    const int W = (mode == 0) ? 32 : ((mode == 3) ? 24 : 16);
    const int Ktiles = K / 16;
    const int c256_eff = (mode == 0) ? 7296 : ((mode == 1 || mode == 3) ? -421 : 0);
    const float eff_unit = (mode == 2) ? 1.0f : unit;
    std::vector<int8_t> ws((size_t)N * K);
    if (mode == 2) {
        for (size_t i = 0; i < (size_t)N * K; ++i) ws[i] = (int8_t)(u8[i] ^ 0x80u);
    } else {
        std::vector<int8_t> tile_q(256);
        for (int i = 0; i < N / 16; ++i) {
            for (int j = 0; j < K / 16; ++j) {
                const uint32_t* tile = streams + ((size_t)i * Ktiles + j) * W;
                cpu_decode_tile(mode, tile, tile_q.data());
                for (int p = 0; p < 256; ++p) {
                    int r = i * 16 + p / 16;
                    int c = j * 16 + p % 16;
                    ws[(size_t)r * K + c] = tile_q[p];
                }
            }
        }
    }
    std::vector<float> srow_f(N);
    for (int n = 0; n < N; ++n) srow_f[n] = host_f16_to_f32(s_row[n]);
    std::vector<float> tmp(N);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            int32_t acc = 0;
            for (int k = 0; k < K; ++k) acc += (int32_t)a[(size_t)m * K + k] * (int32_t)ws[(size_t)n * K + k];
            float sc = (amax[m] / 127.0f) * eff_unit * srow_f[n] / 256.0f;
            float v = (256.0f * (float)acc - (float)c256_eff * (float)sum_a[m]) * sc;
            tmp[n] = v;
        }
        if (rot_out > 1) {
            const float inv = (rot_out == 128) ? 0.08838834764831845f : (float)(1.0 / sqrt((double)rot_out));
            for (int nb = 0; nb < N; nb += rot_out) {
                std::vector<float> blk(tmp.begin() + nb, tmp.begin() + nb + rot_out);
                cpu_fht(blk, rot_out, inv);
                for (int i = 0; i < rot_out; ++i) {
                    float v = blk[i];
                    if (out_signs) {
                        int gn = nb + i;
                        if ((out_signs[gn >> 5] >> (gn & 31)) & 1u) v = -v;
                    }
                    out[(size_t)m * N + nb + i] = v;
                }
            }
        } else {
            for (int n = 0; n < N; ++n) out[(size_t)m * N + n] = tmp[n];
        }
    }
}

// ---------------------------------------------------------------------------
// 실제 K128 MMA를 단위벡터로 실행하여 규격의 t4 전체 타일 256개 값을 복원한다.
template<class T> static T* test_buffer(size_t count) {
    T* ptr;
    CUDA_CHECK(cudaMallocManaged(&ptr, count * sizeof(T)));
    return ptr;
}

static void test_t4_mma_vector(const SpecVec& v, const std::vector<uint8_t>& q) {
    constexpr int M = 16, N = 128, K = 128;
    auto a = test_buffer<int8_t>(M*K);
    auto am = test_buffer<float>(M);
    auto sum = test_buffer<int>(M);
    auto w = test_buffer<uint32_t>(64*32);
    auto sr = test_buffer<uint16_t>(N);
    auto y = test_buffer<float>(M*N);
    std::fill_n(a, M*K, 0);
    std::fill_n(am, M, 127.f);
    std::fill_n(sum, M, 1);
    std::fill_n(sr, N, 0x3c00);
    REQUIRE(v.words.size() == 32);
    for (int i = 0; i < 64; ++i) std::copy(v.words.begin(), v.words.end(), w + i*32);
    for (int i = 0; i < M; ++i) a[i*K+i] = 1;
    fitq_packed_t4_mma_kernel<<<1,256>>>(a, am, sum, w, sr, nullptr, y, M, N, K, 1.f, 1);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) REQUIRE(y[i*N+j] == float(q[(j%16)*16+i]) - 28.5f);
    for (void* ptr : std::vector<void*>{a, am, sum, w, sr, y}) CUDA_CHECK(cudaFree(ptr));
}

// 새 융합 경로를 작은 행 수로 직접 실행한다. 두 종류의 반올림 시점도 대조한다.
static void test_fused_decode() {
    constexpr int K = 19968, H = 6656, M = 16;
    auto x = test_buffer<float>(M*K);
    auto up = test_buffer<float>(M*K);
    auto xn = test_buffer<float>(M*H);
    auto bf = test_buffer<__nv_bfloat16>(M*K);
    auto wt = test_buffer<__nv_bfloat16>(H);
    auto signs = test_buffer<uint32_t>(K/32);
    auto a = test_buffer<int8_t>(M*K);
    auto ref = test_buffer<int8_t>(M*K);
    auto peak = test_buffer<float>(3*M);
    auto rp = test_buffer<float>(M);
    auto sum = test_buffer<int>(3*M);
    auto rs = test_buffer<int>(M);
    for (int i = 0; i < M*K; ++i) {
        x[i] = frand(-2.f, 2.f);
        up[i] = frand(-2.f, 2.f);
        bf[i] = __float2bfloat16_rn(x[i]);
    }
    for (int i = 0; i < K/32; ++i) signs[i] = xorshift32();
    for (int i = 0; i < H; ++i) wt[i] = __float2bfloat16_rn(frand(.5f, 1.f));
    auto check = [&](int k, int slot = 0) {
        CUDA_CHECK(cudaDeviceSynchronize());
        REQUIRE(!memcmp(a + slot*M*k, ref, M*k));
        REQUIRE(!memcmp(peak + slot*M, rp, M*4));
        REQUIRE(!memcmp(sum + slot*M, rs, M*4));
    };
    fitq_fast_draft_o_kernel<<<M,256>>>(x, signs, a, peak, sum, M);
    fitq_fast_fht4096_quant_i8_kernel<<<M,256>>>(bf, signs, ref, rp, rs, M);
    check(4096);
    fitq_fast_multi_quant_kernel<<<dim3(M,3),416>>>(bf, signs, signs+H/32, signs+2*H/32, a, peak, sum);
    for (int j = 0; j < 3; ++j) {
        fitq_fast_quant_i8_kernel<<<M,512>>>(bf, signs+j*H/32, ref, rp, rs, M, H, 512);
        check(H,j);
    }
    // 실제 합성곱을 거친 입력과 융합 경로의 부호별 정수·스케일·합을 전부 대조한다.
    auto base = test_buffer<__nv_bfloat16>(2*H);
    for (int i = 0; i < 2*H; ++i) base[i] = __float2bfloat16_rn(frand(-1.f, 1.f));
    dflash_dyn_conv2_kernel<<<M*H/256,256>>>(x, up, H/4, base, xn, M, H, 16, 0, bf);
    fitq_fast_conv_quant_kernel<<<dim3(M,3),416>>>(x, up, base, signs, signs+H/32,
        signs+2*H/32, a, peak, sum);
    for (int j = 0; j < 3; ++j) {
        fitq_fast_quant_i8_kernel<<<M,512>>>(bf, signs+j*H/32, ref, rp, rs, M, H, 512);
        check(H,j);
    }
    CUDA_CHECK(cudaFree(base));
    fitq_fast_down_quant_kernel<<<M,640>>>(x, up, signs, a, peak, sum, M, K, 0);
    fitq_fast_swiglu_quant_f32in_kernel<<<M,512>>>(x, up, signs, ref, rp, rs, M, K, 512);
    check(K);
    fitq_fast_down_quant_kernel<<<M,640>>>(x, up, signs, a, peak, sum, M, K, 1);
    swiglu_bf16_kernel<<<M*K/256,256>>>(x, up, bf, M*K);
    fitq_fast_quant_i8_kernel<<<M,512>>>(bf, signs, ref, rp, rs, M, K, 512);
    check(K);
    fitq_fast_draft_norm_kernel<<<M,256>>>(x, wt, xn, a, peak, sum, 1.e-5f);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int i = 0; i < M*H; ++i) bf[i] = __float2bfloat16_rn(xn[i]);
    fitq_fast_quant_i8_kernel<<<M,512>>>(bf, nullptr, ref, rp, rs, M, H, 1);
    check(H);
    fitq_postnorm_rmsnorm_quant_kernel<<<M,512>>>(x, up, wt, 1.e-5f, wt, 1.e-5f, signs, a, peak, sum, M, H, 512);
    fitq_fast_rmsnorm_quant_f32in_kernel<<<M,512>>>(x, wt, 1.e-5f, signs, ref, rp, rs, M, H, 512);
    check(H);
    auto part = test_buffer<float>(FITQ_PART_O_FLOATS + 2*FITQ_PART_STATS_FLOATS);
    // 1개 청크에만 기여가 있을 때 병합은 항등 연산이다.
    std::fill_n(part, FITQ_PART_O_FLOATS + 2*FITQ_PART_STATS_FLOATS, 0.f);
    for (int i = 0; i < M*32; ++i) {
        part[FITQ_PART_O_FLOATS + FITQ_PART_STATS_FLOATS + i*16] = 1.f;
        std::copy_n(x+i*128, 128, part+i*16*128);
    }
    fitq_combine_gate_fht4096_quant_i8_kernel<<<M,256>>>(part, up, signs, a, peak, sum, M);
    attn_gate_bf16_kernel<<<M*4096/256,256>>>(x, up, bf, M*4096);
    fitq_fast_fht4096_quant_i8_kernel<<<M,256>>>(bf, signs, ref, rp, rs, M);
    check(4096);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (void* ptr : std::vector<void*>{x, up, xn, bf, wt, signs, a, ref, peak, rp, sum, rs, part})
        CUDA_CHECK(cudaFree(ptr));
    printf("디코드 융합 경로 PASS\n");
}

// 입력 슬롯과 분할 카운터를 함께 검증한다. 13단계를 3분할해 홀수 꼬리도 통과한다.
static void test_draft_groups() {
    constexpr int M = 16, K = 13 * 128, N = 128;
    auto x = test_buffer<int8_t>(3*M*K);
    auto peak = test_buffer<float>(3*M);
    auto sum = test_buffer<int>(3*M);
    auto streams = test_buffer<uint32_t>(3*N*K/8);
    auto sr = test_buffer<uint16_t>(3*N);
    auto out = test_buffer<float>(3*M*N);
    auto ref = test_buffer<float>(3*M*N);
    auto ws = test_buffer<int>(3*3*M*N);
    auto counters = test_buffer<unsigned>(3);
    std::fill_n(counters, 3, 0);
    for (int i = 0; i < 3*M; ++i) {
        peak[i] = frand(.5f, 2.f);
        sum[i] = 0;
        for (int k = 0; k < K; ++k) {
            x[i*K+k] = (int)(xorshift32() % 255) - 127;
            sum[i] += x[i*K+k];
        }
    }
    for (int i = 0; i < 3*N*K/8; ++i) streams[i] = xorshift32();
    for (int i = 0; i < 3*N; ++i) sr[i] = host_f32_to_f16(frand(.05f, .5f));
    for (int mode : {0, 1}) {
        FitqGroupArgs p = {x, peak, sum, ws, counters, M, K, 3, M, {}};
        for (int j = 0; j < 3; ++j) {
            const float unit = mode ? 0.01878815f : 0.12019884f;
            p.d[j] = {streams+j*N*K/8, sr+j*N, nullptr, out+j*M*N, N, j, unit, 1};
            cpu_gemm_ref(mode, x+j*M*K, peak+j*M, sum+j*M, p.d[j].streams, nullptr,
                         sr+j*N, nullptr, ref+j*M*N, M, N, K, unit, 1);
        }
        for (int count : {3, 3, 2}) {
            p.count = count;
            std::fill_n(out, count*M*N, NAN);
            if (count == 3) {
                if (mode) fitq_packed_t2_draft_qkv_kernel<<<dim3(3,1,3),256>>>(p);
                else fitq_packed_t4_draft_qkv_kernel<<<dim3(3,1,3),256>>>(p);
            } else {
                if (mode) fitq_packed_t2_draft_gu_kernel<<<2,256>>>(p);
                else fitq_packed_t4_draft_gu_kernel<<<2,256>>>(p);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            for (int j = 0; j < 3; ++j) REQUIRE(counters[j] == 0);
            for (int i = 0; i < count*M*N; ++i)
                REQUIRE(fabsf(out[i]-ref[i]) <= 1.e-5f + fabsf(ref[i])*1.e-4f);
        }
    }
    for (void* ptr : std::vector<void*>{x, peak, sum, streams, sr, out, ref, ws, counters})
        CUDA_CHECK(cudaFree(ptr));
    printf("드래프터 그룹 GEMM·카운터 재사용 PASS\n");
}

// 스펙 벡터 19개 검증
// ---------------------------------------------------------------------------
static void test_spec_vectors(const std::string& path) {
    auto vecs = parse_vectors(path);
    REQUIRE(vecs.size() == 19);
    printf("[1] FORMAT.md 스펙 벡터 %zu개 GPU 검증\n", vecs.size());
    uint32_t *d_w, *d_w2;
    uint8_t *d_q, *d_q2;
    CUDA_CHECK(cudaMalloc(&d_w, 64 * 4));
    CUDA_CHECK(cudaMalloc(&d_w2, 64 * 4));
    CUDA_CHECK(cudaMalloc(&d_q, 256));
    CUDA_CHECK(cudaMalloc(&d_q2, 256));
    int fail = 0;
    for (const auto& v : vecs) {
        const int n = v.ring;
        const int cid = code_id_of(v.code);
        REQUIRE(cid >= 0);
        const int nw = (int)v.words.size();
        CUDA_CHECK(cudaMemcpy(d_w, v.words.data(), nw * 4, cudaMemcpyHostToDevice));
        gpu_spec_decode_kernel<<<1, 256>>>(d_w, d_q, cid, n);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint8_t> q(n);
        CUDA_CHECK(cudaMemcpy(q.data(), d_q, n, cudaMemcpyDeviceToHost));
        // q prefix
        bool ok = true;
        for (size_t i = 0; i < v.qpref.size(); ++i) if (q[i] != (uint8_t)v.qpref[i]) ok = false;
        long sum = 0;
        uint32_t chk = 0;
        for (int i = 0; i < n; ++i) {
            sum += q[i];
            chk += (uint32_t)(i + 1) * q[i];
        }
        if (sum != v.sum || chk != v.check) ok = false;
        // w[0:8] (packed_weight 규범 수식)
        if (v.has_w) {
            int centre256 = 0;
            if (cid == 0 || cid == 1 || cid == 2) centre256 = 32347;
            else if (cid == 3) centre256 = 5376;
            else if (cid == 4) centre256 = 7296;
            else if (cid == 5) centre256 = 29312;
            else if (cid == 6) centre256 = 28800;
            float unit;
            memcpy(&unit, &v.unit_bits, 4);
            float srow = host_f16_to_f32(v.srow);
            for (int i = 0; i < 8; ++i) {
                float wv = ((float)q[i] - (float)(centre256 / 256.0)) * unit;
                wv *= srow;
                float ref;
                memcpy(&ref, &v.w[i], 4);
                float tol = 1e-6f * fmaxf(1.0f, fabsf(ref));
                if (fabsf(wv - ref) > tol) ok = false;
            }
        }
        // 생산 t4/t2 스텝 디코더 단독 비교 (전체 타일 벡터만)
        if ((v.code == "t4" || v.code == "t2") && v.ring == 256) {
            gpu_prod_step_kernel<<<1, 64>>>(d_w, d_q2, v.code == "t4" ? 0 : 1);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<uint8_t> q2(256);
            CUDA_CHECK(cudaMemcpy(q2.data(), d_q2, 256, cudaMemcpyDeviceToHost));
            for (int i = 0; i < 256; ++i) if (q2[i] != q[i]) ok = false;
        }
        if (v.code == "t4" && n == 256) test_t4_mma_vector(v, q);
        if (!ok) fail++;
        printf("  %-22s %s (sum=%ld check=%08X)\n", (v.code + "/" + std::to_string(v.ring)).c_str(),
               ok ? "PASS" : "FAIL", sum, chk);
    }
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_w2));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_q2));
    REQUIRE(fail == 0);
    printf("  스펙 벡터 19/19 PASS\n");
}

// ---------------------------------------------------------------------------
// FHT 양자화(단독/융합) 검증
// ---------------------------------------------------------------------------
static void test_fht_quant() {
    printf("[2] FHT + 부호 + INT8 양자화 / RMSNorm / SwiGLU 융합 검증\n");
    const int M = 2;
    const int Ks[2] = {512, 4096};
    for (int ki = 0; ki < 2; ++ki) {
        const int K = Ks[ki], rot_in = K;
        const int nw = (K + 31) / 32;
        std::vector<uint16_t> x(M * K), wt(K), gate(M * K), up(M * K);
        std::vector<uint32_t> signs(nw);
        for (int i = 0; i < M * K; ++i) {
            x[i] = host_f32_to_bf16(frand(-2.0f, 2.0f));
            gate[i] = host_f32_to_bf16(frand(-2.0f, 2.0f));
            up[i] = host_f32_to_bf16(frand(-2.0f, 2.0f));
        }
        for (int i = 0; i < K; ++i) wt[i] = host_f32_to_bf16(frand(0.5f, 1.5f));
        for (int i = 0; i < nw; ++i) signs[i] = xorshift32();

        uint16_t *dx, *dwt, *dg, *du;
        uint32_t* dsign;
        int8_t* da;
        float* damax;
        CUDA_CHECK(cudaMalloc(&dx, M * K * 2));
        CUDA_CHECK(cudaMalloc(&dwt, K * 2));
        CUDA_CHECK(cudaMalloc(&dg, M * K * 2));
        CUDA_CHECK(cudaMalloc(&du, M * K * 2));
        CUDA_CHECK(cudaMalloc(&dsign, nw * 4));
        CUDA_CHECK(cudaMalloc(&da, M * K));
        CUDA_CHECK(cudaMalloc(&damax, M * 4));
        CUDA_CHECK(cudaMemcpy(dx, x.data(), M * K * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dwt, wt.data(), K * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dg, gate.data(), M * K * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(du, up.data(), M * K * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dsign, signs.data(), nw * 4, cudaMemcpyHostToDevice));

        const float inv = (rot_in == 512) ? 0.04419417382415922f : 0.015625f;
        auto sign_of = [&](int col) { return ((signs[col >> 5] >> (col & 31)) & 1u) ? -1.0f : 1.0f; };
        auto cpu_quant = [&](const std::vector<float>& vals, std::vector<int8_t>& qout, std::vector<float>& amax_out) {
            // vals: M*K (이미 sign까지 적용된 회전 전 값)
            std::vector<float> rot(M * K);
            amax_out.assign(M, 0.0f);
            for (int m = 0; m < M; ++m) {
                float amax = 0.0f;
                for (int blk = 0; blk < K; blk += rot_in) {
                    std::vector<float> b(rot_in);
                    for (int j = 0; j < rot_in; ++j) b[j] = vals[(size_t)m * K + blk + j];
                    cpu_fht(b, rot_in, inv);
                    for (int j = 0; j < rot_in; ++j) {
                        rot[(size_t)m * K + blk + j] = b[j];
                        amax = fmaxf(amax, fabsf(b[j]));
                    }
                }
                amax = fmaxf(amax, 1e-8f);
                amax_out[m] = amax;
            }
            qout.assign(M * K, 0);
            for (int m = 0; m < M; ++m) {
                float sc = 127.0f / amax_out[m];
                for (int k = 0; k < K; ++k) {
                    int q = (int)nearbyintf(rot[(size_t)m * K + k] * sc);
                    q = std::max(-127, std::min(127, q));
                    qout[(size_t)m * K + k] = (int8_t)q;
                }
            }
        };
        auto compare = [&](const char* tag, const std::vector<int8_t>& ref, const std::vector<float>& ref_amax) {
            std::vector<int8_t> gpu(M * K);
            std::vector<float> gpu_amax(M);
            CUDA_CHECK(cudaMemcpy(gpu.data(), da, M * K, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(gpu_amax.data(), damax, M * 4, cudaMemcpyDeviceToHost));
            int maxd = 0, diffc = 0;
            for (int i = 0; i < M * K; ++i) {
                int d = abs((int)gpu[i] - (int)ref[i]);
                if (d) diffc++;
                maxd = std::max(maxd, d);
            }
            float amax_rel = 0.0f;
            for (int m = 0; m < M; ++m)
                amax_rel = fmaxf(amax_rel, fabsf(gpu_amax[m] - ref_amax[m]) / fmaxf(1e-8f, ref_amax[m]));
            printf("  %-12s K=%4d max|dq|=%d diff=%d/%d amax_rel=%.2e\n",
                   tag, K, maxd, diffc, M * K, amax_rel);
            REQUIRE(maxd <= 1);
            REQUIRE(amax_rel < 2e-4f);
        };

        // (a) FHT+Sign+Quant
        {
            std::vector<float> vals(M * K);
            for (int m = 0; m < M; ++m)
                for (int k = 0; k < K; ++k)
                    vals[(size_t)m * K + k] = host_bf16_to_f32(x[(size_t)m * K + k]) * sign_of(k);
            std::vector<int8_t> ref;
            std::vector<float> ref_amax;
            cpu_quant(vals, ref, ref_amax);
            fitq_fht_quant_i8_kernel<<<M, 256>>>((const __nv_bfloat16*)dx, dsign, da, damax, M, K, rot_in);
            CUDA_CHECK(cudaDeviceSynchronize());
            compare("fht_quant", ref, ref_amax);
        }
        // (b) RMSNorm + FHT + Quant
        {
            std::vector<float> vals(M * K);
            for (int m = 0; m < M; ++m) {
                float ss = 0.0f;
                for (int k = 0; k < K; ++k) {
                    float v = host_bf16_to_f32(x[(size_t)m * K + k]);
                    ss += v * v;
                }
                float inv_rms = 1.0f / sqrtf(ss / (float)K + 1e-5f);
                for (int k = 0; k < K; ++k) {
                    float v = host_bf16_to_f32(x[(size_t)m * K + k]) * inv_rms * host_bf16_to_f32(wt[k]);
                    vals[(size_t)m * K + k] = v * sign_of(k);
                }
            }
            std::vector<int8_t> ref;
            std::vector<float> ref_amax;
            cpu_quant(vals, ref, ref_amax);
            fitq_rmsnorm_fht_quant_i8_kernel<<<M, 256>>>(
                (const __nv_bfloat16*)dx, (const __nv_bfloat16*)dwt, 1e-5f, dsign, da, damax, M, K, rot_in);
            CUDA_CHECK(cudaDeviceSynchronize());
            compare("rmsnorm", ref, ref_amax);
        }
        // (c) SwiGLU + FHT + Quant
        {
            std::vector<float> vals(M * K);
            for (int m = 0; m < M; ++m)
                for (int k = 0; k < K; ++k) {
                    float g = host_bf16_to_f32(gate[(size_t)m * K + k]);
                    float u = host_bf16_to_f32(up[(size_t)m * K + k]);
                    float v = (g / (1.0f + expf(-g))) * u;
                    vals[(size_t)m * K + k] = v * sign_of(k);
                }
            std::vector<int8_t> ref;
            std::vector<float> ref_amax;
            cpu_quant(vals, ref, ref_amax);
            fitq_swiglu_fht_quant_i8_kernel<<<M, 256>>>(
                (const __nv_bfloat16*)dg, (const __nv_bfloat16*)du, dsign, da, damax, M, K, rot_in);
            CUDA_CHECK(cudaDeviceSynchronize());
            compare("swiglu", ref, ref_amax);
        }
        CUDA_CHECK(cudaFree(dx));
        CUDA_CHECK(cudaFree(dwt));
        CUDA_CHECK(cudaFree(dg));
        CUDA_CHECK(cudaFree(du));
        CUDA_CHECK(cudaFree(dsign));
        CUDA_CHECK(cudaFree(da));
        CUDA_CHECK(cudaFree(damax));
    }
    printf("  FHT 양자화 검증 PASS\n");
}

// ---------------------------------------------------------------------------
// GEMM(t4/t2/plain8, M=1/16/32, rot_out=1/128) 검증
// ---------------------------------------------------------------------------
static void test_gemm() {
    printf("[3] FITQ t4/t2/plain8/t3 MMA GEMM + 역-FHT 검증 (M=1/16/32, rot_out=1/128)\n");
    const int Ms[3] = {1, 16, 32};
    const int N = 256, K = 128;
    const float unit_t4 = 0.12019883841276169f;
    uint32_t unit_bits = 0x3C99E99Bu;
    float unit_t2_spec;
    memcpy(&unit_t2_spec, &unit_bits, 4);

    int total_cases = 0, passed = 0;
    for (int mode = 0; mode < 4; ++mode) {
        for (int mi = 0; mi < 3; ++mi) {
            const int M = Ms[mi];
            for (int ro = 0; ro < 2; ++ro) {
                const int rot_out = (ro == 0) ? 1 : 128;
                const int W = (mode == 0) ? 32 : ((mode == 3) ? 24 : 16);
                std::vector<uint32_t> streams;
                std::vector<uint8_t> u8;
                if (mode == 2) {
                    u8.resize((size_t)N * K);
                    for (auto& b : u8) b = (uint8_t)xorshift32();
                } else {
                    streams.resize((size_t)(N / 16) * (K / 16) * W);
                    for (auto& w : streams) w = xorshift32();
                }
                std::vector<uint16_t> srow(N);
                for (int n = 0; n < N; ++n) srow[n] = host_f32_to_f16(frand(0.05f, 0.5f));
                std::vector<uint32_t> out_signs(rot_out > 1 ? (N + 31) / 32 : 0);
                for (auto& s : out_signs) s = xorshift32();
                if (rot_out == 1) out_signs.clear();
                std::vector<int8_t> a((size_t)M * K);
                std::vector<float> amax(M);
                std::vector<int32_t> sum_a(M, 0);
                for (int m = 0; m < M; ++m) {
                    amax[m] = frand(0.5f, 2.0f);
                    int32_t sa = 0;
                    for (int k = 0; k < K; ++k) {
                        int v = (int)(xorshift32() % 255u) - 127;
                        a[(size_t)m * K + k] = (int8_t)v;
                        sa += v;
                    }
                    sum_a[m] = sa;
                }
                std::vector<float> ref((size_t)M * N), gpu((size_t)M * N);
                cpu_gemm_ref(mode, a.data(), amax.data(), sum_a.data(),
                             mode == 2 ? nullptr : streams.data(),
                             mode == 2 ? u8.data() : nullptr,
                             srow.data(), out_signs.empty() ? nullptr : out_signs.data(),
                             ref.data(), M, N, K, (mode == 1 || mode == 3) ? unit_t2_spec : unit_t4, rot_out);

                int8_t* da; float *damax, *dout; int32_t* dsum; uint16_t* dsrow; uint32_t* dsign;
                uint32_t* dstreams = nullptr; uint8_t* du8 = nullptr;
                CUDA_CHECK(cudaMalloc(&da, (size_t)M * K));
                CUDA_CHECK(cudaMalloc(&damax, M * 4));
                CUDA_CHECK(cudaMalloc(&dsum, M * 4));
                CUDA_CHECK(cudaMalloc(&dout, (size_t)M * N * 4));
                CUDA_CHECK(cudaMalloc(&dsrow, N * 2));
                CUDA_CHECK(cudaMalloc(&dsign, (out_signs.empty() ? 1 : out_signs.size()) * 4));
                CUDA_CHECK(cudaMemcpy(da, a.data(), (size_t)M * K, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(damax, amax.data(), M * 4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dsum, sum_a.data(), M * 4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dsrow, srow.data(), N * 2, cudaMemcpyHostToDevice));
                if (!out_signs.empty())
                    CUDA_CHECK(cudaMemcpy(dsign, out_signs.data(), out_signs.size() * 4, cudaMemcpyHostToDevice));
                if (mode == 2) {
                    CUDA_CHECK(cudaMalloc(&du8, (size_t)N * K));
                    CUDA_CHECK(cudaMemcpy(du8, u8.data(), (size_t)N * K, cudaMemcpyHostToDevice));
                } else {
                    CUDA_CHECK(cudaMalloc(&dstreams, streams.size() * 4));
                    CUDA_CHECK(cudaMemcpy(dstreams, streams.data(), streams.size() * 4, cudaMemcpyHostToDevice));
                }
                // row_sum 헬퍼 검증
                int32_t* dsum2;
                CUDA_CHECK(cudaMalloc(&dsum2, M * 4));
                fitq_i8_row_sum_kernel<<<M, 256>>>(da, dsum2, M, K);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<int32_t> hsum(M);
                CUDA_CHECK(cudaMemcpy(hsum.data(), dsum2, M * 4, cudaMemcpyDeviceToHost));
                for (int m = 0; m < M; ++m) REQUIRE(hsum[m] == sum_a[m]);
                CUDA_CHECK(cudaFree(dsum2));

                dim3 grid((N + 127) / 128, (M + 15) / 16);
                if (mode == 0) {
                    fitq_packed_t4_mma_kernel<<<grid, 256>>>(
                        da, damax, dsum, dstreams, dsrow, out_signs.empty() ? nullptr : dsign,
                        dout, M, N, K, unit_t4, rot_out);
                } else if (mode == 1) {
                    fitq_packed_t2_mma_kernel<<<grid, 256>>>(
                        da, damax, dsum, dstreams, dsrow, out_signs.empty() ? nullptr : dsign,
                        dout, M, N, K, unit_t2_spec, rot_out);
                } else if (mode == 3) {
                    fitq_packed_t3_mma_kernel<<<grid, 256>>>(
                        da, damax, dsum, dstreams, dsrow, out_signs.empty() ? nullptr : dsign,
                        dout, M, N, K, unit_t2_spec, rot_out);
                } else {
                    fitq_plain8_mma_kernel<<<grid, 256>>>(
                        da, damax, dsum, du8, dsrow, out_signs.empty() ? nullptr : dsign,
                        dout, M, N, K, rot_out);
                }
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(gpu.data(), dout, (size_t)M * N * 4, cudaMemcpyDeviceToHost));

                float maxabs = 0.0f, maxerr = 0.0f;
                for (int i = 0; i < M * N; ++i) {
                    maxabs = fmaxf(maxabs, fabsf(ref[i]));
                    maxerr = fmaxf(maxerr, fabsf(gpu[i] - ref[i]));
                }
                const float tol = 1e-4f * maxabs + 1e-5f;
                const bool ok = maxerr <= tol;
                total_cases++;
                if (ok) passed++;
                const char* mname = mode == 0 ? "t4" : (mode == 1 ? "t2" : (mode == 3 ? "t3" : "plain8"));
                printf("  %-6s M=%2d rot_out=%3d maxabs=%.4e maxerr=%.3e %s\n",
                       mname, M, rot_out, maxabs, maxerr, ok ? "PASS" : "FAIL");

                CUDA_CHECK(cudaFree(da));
                CUDA_CHECK(cudaFree(damax));
                CUDA_CHECK(cudaFree(dsum));
                CUDA_CHECK(cudaFree(dout));
                CUDA_CHECK(cudaFree(dsrow));
                CUDA_CHECK(cudaFree(dsign));
                if (mode == 2) CUDA_CHECK(cudaFree(du8));
                else CUDA_CHECK(cudaFree(dstreams));
            }
        }
    }
    REQUIRE(passed == total_cases);
    printf("  GEMM %d/%d PASS\n", passed, total_cases);
}

// ---------------------------------------------------------------------------
// 다단계 K(=512, K128x4) GEMM 검증 (t4/t2/plain8, rot_out=1/128)
// ---------------------------------------------------------------------------
static void test_multistage() {
    printf("[3b] FITQ GEMM 다단계 K=512 검증 (t4/t2/plain8, M=16, rot_out=1/128)\n");
    const int M = 16, N = 256, K = 512;
    int total = 0, passed = 0;
    for (int mode = 0; mode < 4; ++mode) {
        const int W = (mode == 0) ? 32 : ((mode == 3) ? 24 : 16);
        for (int ro = 0; ro < 2; ++ro) {
            const int rot_out = (ro == 0) ? 1 : 128;
            std::vector<uint32_t> streams;
            std::vector<uint8_t> u8;
            if (mode == 2) {
                u8.resize((size_t)N * K);
                for (auto& b : u8) b = (uint8_t)xorshift32();
            } else {
                streams.resize((size_t)(N / 16) * (K / 16) * W);
                for (auto& w : streams) w = xorshift32();
            }
            std::vector<uint16_t> srow(N);
            for (int n = 0; n < N; ++n) srow[n] = host_f32_to_f16(frand(0.05f, 0.5f));
            std::vector<uint32_t> out_signs(rot_out > 1 ? (N + 31) / 32 : 0);
            for (auto& sg : out_signs) sg = xorshift32();
            std::vector<int8_t> a((size_t)M * K);
            std::vector<float> amax(M);
            std::vector<int32_t> sum_a(M, 0);
            for (int m = 0; m < M; ++m) {
                amax[m] = frand(0.5f, 2.0f);
                int32_t sa = 0;
                for (int k = 0; k < K; ++k) {
                    int v = (int)(xorshift32() % 255u) - 127;
                    a[(size_t)m * K + k] = (int8_t)v;
                    sa += v;
                }
                sum_a[m] = sa;
            }
            const float unit_t2 = 0.01878814958035946f;
            const float unit = (mode == 1 || mode == 3) ? unit_t2 : 0.12019883841276169f;
            std::vector<float> ref((size_t)M * N), gpu((size_t)M * N);
            cpu_gemm_ref(mode, a.data(), amax.data(), sum_a.data(),
                         mode == 2 ? nullptr : streams.data(),
                         mode == 2 ? u8.data() : nullptr,
                         srow.data(), out_signs.empty() ? nullptr : out_signs.data(),
                         ref.data(), M, N, K, unit, rot_out);
            int8_t* da; float *damax, *dout; int32_t* dsum; uint16_t* dsrow; uint32_t* dsign;
            CUDA_CHECK(cudaMalloc(&da, (size_t)M * K));
            CUDA_CHECK(cudaMalloc(&damax, M * 4));
            CUDA_CHECK(cudaMalloc(&dsum, M * 4));
            CUDA_CHECK(cudaMalloc(&dout, (size_t)M * N * 4));
            CUDA_CHECK(cudaMalloc(&dsrow, N * 2));
            CUDA_CHECK(cudaMalloc(&dsign, (out_signs.empty() ? 1 : out_signs.size()) * 4));
            CUDA_CHECK(cudaMemcpy(da, a.data(), (size_t)M * K, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(damax, amax.data(), M * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dsum, sum_a.data(), M * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dsrow, srow.data(), N * 2, cudaMemcpyHostToDevice));
            if (!out_signs.empty())
                CUDA_CHECK(cudaMemcpy(dsign, out_signs.data(), out_signs.size() * 4, cudaMemcpyHostToDevice));
            dim3 grid((N + 127) / 128, (M + 15) / 16);
            if (mode == 2) {
                uint8_t* du8;
                CUDA_CHECK(cudaMalloc(&du8, (size_t)N * K));
                CUDA_CHECK(cudaMemcpy(du8, u8.data(), (size_t)N * K, cudaMemcpyHostToDevice));
                fitq_plain8_mma_kernel<<<grid, 256>>>(
                    da, damax, dsum, du8, dsrow, out_signs.empty() ? nullptr : dsign,
                    dout, M, N, K, rot_out);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaFree(du8));
            } else {
                uint32_t* dstreams;
                CUDA_CHECK(cudaMalloc(&dstreams, streams.size() * 4));
                CUDA_CHECK(cudaMemcpy(dstreams, streams.data(), streams.size() * 4, cudaMemcpyHostToDevice));
                if (mode == 0)
                    fitq_packed_t4_mma_kernel<<<grid, 256>>>(
                        da, damax, dsum, dstreams, dsrow, out_signs.empty() ? nullptr : dsign,
                        dout, M, N, K, unit, rot_out);
                else if (mode == 3)
                    fitq_packed_t3_mma_kernel<<<grid, 256>>>(
                        da, damax, dsum, dstreams, dsrow, out_signs.empty() ? nullptr : dsign,
                        dout, M, N, K, unit, rot_out);
                else
                    fitq_packed_t2_mma_kernel<<<grid, 256>>>(
                        da, damax, dsum, dstreams, dsrow, out_signs.empty() ? nullptr : dsign,
                        dout, M, N, K, unit, rot_out);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaFree(dstreams));
            }
            CUDA_CHECK(cudaMemcpy(gpu.data(), dout, (size_t)M * N * 4, cudaMemcpyDeviceToHost));
            float maxabs = 0.0f, maxerr = 0.0f;
            for (int i = 0; i < M * N; ++i) {
                maxabs = fmaxf(maxabs, fabsf(ref[i]));
                maxerr = fmaxf(maxerr, fabsf(gpu[i] - ref[i]));
            }
            const float tol = 1e-4f * maxabs + 1e-5f;
            const bool ok = maxerr <= tol;
            total++; if (ok) passed++;
            const char* mname = (mode == 0) ? "t4" : ((mode == 1) ? "t2" : ((mode == 3) ? "t3" : "plain8"));
            printf("  %-6s K=%d rot_out=%3d maxerr=%.3e %s\n", mname, K, rot_out, maxerr, ok ? "PASS" : "FAIL");
            CUDA_CHECK(cudaFree(da));
            CUDA_CHECK(cudaFree(damax));
            CUDA_CHECK(cudaFree(dsum));
            CUDA_CHECK(cudaFree(dout));
            CUDA_CHECK(cudaFree(dsrow));
            CUDA_CHECK(cudaFree(dsign));
        }
    }
    REQUIRE(passed == total);
    printf("  다단계 GEMM %d/%d PASS\n", passed, total);
}

// ---------------------------------------------------------------------------
// t3 본체 그룹 GEMM(2텐서, M=1/17/32, 비분할/분할)이 단일 t3 GEMM과 비트 동일한지 검증
// ---------------------------------------------------------------------------
static void test_t3_group() {
    printf("[3d] FITQ t3 그룹 GEMM(group/group_splitws) = 단일 t3 GEMM 동일성 (M=1/17/32)\n");
    const int N = 256, K = 1024;
    int total = 0, passed = 0;
    for (int M : {1, 17, 32}) {
        for (int splits : {1, 4}) {
            std::vector<uint32_t> st[2];
            std::vector<uint16_t> sr[2];
            for (int j = 0; j < 2; ++j) {
                st[j].resize((size_t)(N / 16) * (K / 16) * 24);
                for (auto& w : st[j]) w = xorshift32();
                sr[j].resize(N);
                for (auto& v : sr[j]) v = host_f32_to_f16(frand(0.05f, 0.5f));
            }
            std::vector<int8_t> a((size_t)M * K);
            std::vector<float> amax(M);
            std::vector<int32_t> sum_a(M, 0);
            for (int m = 0; m < M; ++m) {
                amax[m] = frand(0.5f, 2.0f);
                for (int k = 0; k < K; ++k) {
                    int v = (int)(xorshift32() % 255u) - 127;
                    a[(size_t)m * K + k] = (int8_t)v;
                    sum_a[m] += v;
                }
            }
            int8_t* da; float* damax; int32_t* dsum;
            CUDA_CHECK(cudaMalloc(&da, (size_t)M * K));
            CUDA_CHECK(cudaMalloc(&damax, M * 4));
            CUDA_CHECK(cudaMalloc(&dsum, M * 4));
            CUDA_CHECK(cudaMemcpy(da, a.data(), (size_t)M * K, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(damax, amax.data(), M * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dsum, sum_a.data(), M * 4, cudaMemcpyHostToDevice));
            uint32_t* dst[2]; uint16_t* dsr[2]; float* dref[2]; float* dgrp[2];
            for (int j = 0; j < 2; ++j) {
                CUDA_CHECK(cudaMalloc(&dst[j], st[j].size() * 4));
                CUDA_CHECK(cudaMalloc(&dsr[j], N * 2));
                CUDA_CHECK(cudaMalloc(&dref[j], (size_t)M * N * 4));
                CUDA_CHECK(cudaMalloc(&dgrp[j], (size_t)M * N * 4));
                CUDA_CHECK(cudaMemcpy(dst[j], st[j].data(), st[j].size() * 4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dsr[j], sr[j].data(), N * 2, cudaMemcpyHostToDevice));
                dim3 grid((N + 127) / 128, (M + 15) / 16);
                fitq_packed_t3_mma_kernel<<<grid, 256>>>(da, damax, dsum, dst[j], dsr[j], nullptr,
                                                         dref[j], M, N, K, 0.0187f, 1);
            }
            const int gx = 2 * ((N + 127) / 128), gy = (M + 15) / 16;
            int32_t* dws; uint32_t* dcnt;
            CUDA_CHECK(cudaMalloc(&dws, (size_t)gx * gy * 4 * 2048 * 4));
            CUDA_CHECK(cudaMalloc(&dcnt, (size_t)gx * gy * 4));
            CUDA_CHECK(cudaMemset(dcnt, 0, (size_t)gx * gy * 4));
            FitqGroupArgs ga;
            memset(&ga, 0, sizeof(ga));
            ga.a = da; ga.amax = damax; ga.sum_a = dsum; ga.workspace = dws; ga.counters = dcnt;
            ga.M = M; ga.K = K; ga.count = 2; ga.slot_rows = 0;
            for (int j = 0; j < 2; ++j) {
                ga.d[j].streams = dst[j]; ga.d[j].s_row = dsr[j]; ga.d[j].out_signs = nullptr;
                ga.d[j].out = dgrp[j]; ga.d[j].n = N; ga.d[j].tile_begin = j * 2;
                ga.d[j].unit = 0.0187f; ga.d[j].rot_out = 1;
            }
            if (splits == 1) fitq_packed_t3_group_kernel<<<dim3(gx, gy, 1), 256>>>(ga);
            else fitq_packed_t3_group_splitws_kernel<<<dim3(gx, gy, splits), 256>>>(ga);
            CUDA_CHECK(cudaDeviceSynchronize());
            bool ok = true;
            for (int j = 0; j < 2; ++j) {
                std::vector<float> r((size_t)M * N), g((size_t)M * N);
                CUDA_CHECK(cudaMemcpy(r.data(), dref[j], r.size() * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(g.data(), dgrp[j], g.size() * 4, cudaMemcpyDeviceToHost));
                if (memcmp(r.data(), g.data(), r.size() * 4) != 0) ok = false;
            }
            total++; if (ok) passed++;
            printf("  t3 group M=%2d splits=%d %s\n", M, splits, ok ? "PASS(bit-identical)" : "FAIL");
        }
    }
    REQUIRE(passed == total);
    printf("  t3 그룹 %d/%d PASS\n", passed, total);
}

// ---------------------------------------------------------------------------
// split-K workspace 신규 심볼 검증 (t4/t2, K=512, split=2/3, rot_out=1/128)
// 마지막 블록이 counters를 0으로 복원하므로 재실행도 검증한다.
// ---------------------------------------------------------------------------
static void test_splitws() {
    printf("[3c] FITQ split-K workspace 심볼 검증 (K=512, split=2/3)\n");
    const int M = 16, N = 256, K = 512;
    int total = 0, passed = 0;
    for (int mode : {0, 1, 3}) {
        const int W = (mode == 0) ? 32 : ((mode == 3) ? 24 : 16);
        for (int ro = 0; ro < 2; ++ro) {
            const int rot_out = (ro == 0) ? 1 : 128;
            for (int splits : {2, 3}) {
                std::vector<uint32_t> streams((size_t)(N / 16) * (K / 16) * W);
                for (auto& w : streams) w = xorshift32();
                std::vector<uint16_t> srow(N);
                for (int n = 0; n < N; ++n) srow[n] = host_f32_to_f16(frand(0.05f, 0.5f));
                std::vector<uint32_t> out_signs(rot_out > 1 ? (N + 31) / 32 : 0);
                for (auto& sg : out_signs) sg = xorshift32();
                std::vector<int8_t> a((size_t)M * K);
                std::vector<float> amax(M);
                std::vector<int32_t> sum_a(M, 0);
                for (int m = 0; m < M; ++m) {
                    amax[m] = frand(0.5f, 2.0f);
                    int32_t sa = 0;
                    for (int k = 0; k < K; ++k) {
                        int v = (int)(xorshift32() % 255u) - 127;
                        a[(size_t)m * K + k] = (int8_t)v;
                        sa += v;
                    }
                    sum_a[m] = sa;
                }
                const float unit = (mode == 1 || mode == 3) ? 0.01878814958035946f : 0.12019883841276169f;
                std::vector<float> ref((size_t)M * N), gpu((size_t)M * N);
                cpu_gemm_ref(mode, a.data(), amax.data(), sum_a.data(), streams.data(), nullptr,
                             srow.data(), out_signs.empty() ? nullptr : out_signs.data(),
                             ref.data(), M, N, K, unit, rot_out);
                const int gx = (N + 127) / 128, gy = (M + 15) / 16;
                const int tiles = gx * gy;
                int8_t* da; float *damax, *dout; int32_t* dsum; uint16_t* dsrow;
                uint32_t *dsign, *dstreams, *dcnt; int32_t* dws;
                CUDA_CHECK(cudaMalloc(&da, (size_t)M * K));
                CUDA_CHECK(cudaMalloc(&damax, M * 4));
                CUDA_CHECK(cudaMalloc(&dsum, M * 4));
                CUDA_CHECK(cudaMalloc(&dout, (size_t)M * N * 4));
                CUDA_CHECK(cudaMalloc(&dsrow, N * 2));
                CUDA_CHECK(cudaMalloc(&dsign, (out_signs.empty() ? 1 : out_signs.size()) * 4));
                CUDA_CHECK(cudaMalloc(&dstreams, streams.size() * 4));
                CUDA_CHECK(cudaMalloc(&dws, (size_t)tiles * splits * 2048 * 4));
                CUDA_CHECK(cudaMalloc(&dcnt, (size_t)tiles * 4));
                CUDA_CHECK(cudaMemcpy(da, a.data(), (size_t)M * K, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(damax, amax.data(), M * 4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dsum, sum_a.data(), M * 4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dsrow, srow.data(), N * 2, cudaMemcpyHostToDevice));
                if (!out_signs.empty())
                    CUDA_CHECK(cudaMemcpy(dsign, out_signs.data(), out_signs.size() * 4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dstreams, streams.data(), streams.size() * 4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemset(dcnt, 0, (size_t)tiles * 4));
                dim3 grid(gx, gy, splits);
                for (int rep = 0; rep < 2; ++rep) {
                    if (mode == 0)
                        fitq_packed_t4_mma_splitws_kernel<<<grid, 256>>>(
                            da, damax, dsum, dstreams, dsrow, out_signs.empty() ? nullptr : dsign,
                            dout, M, N, K, unit, rot_out, dws, dcnt);
                    else if (mode == 3)
                        fitq_packed_t3_mma_splitws_kernel<<<grid, 256>>>(
                            da, damax, dsum, dstreams, dsrow, out_signs.empty() ? nullptr : dsign,
                            dout, M, N, K, unit, rot_out, dws, dcnt);
                    else
                        fitq_packed_t2_mma_splitws_kernel<<<grid, 256>>>(
                            da, damax, dsum, dstreams, dsrow, out_signs.empty() ? nullptr : dsign,
                            dout, M, N, K, unit, rot_out, dws, dcnt);
                    CUDA_CHECK(cudaDeviceSynchronize());
                }
                CUDA_CHECK(cudaMemcpy(gpu.data(), dout, (size_t)M * N * 4, cudaMemcpyDeviceToHost));
                float maxabs = 0.0f, maxerr = 0.0f;
                for (int i = 0; i < M * N; ++i) {
                    maxabs = fmaxf(maxabs, fabsf(ref[i]));
                    maxerr = fmaxf(maxerr, fabsf(gpu[i] - ref[i]));
                }
                const float tol = 1e-4f * maxabs + 1e-5f;
                const bool ok = maxerr <= tol;
                total++; if (ok) passed++;
                printf("  %-3s split=%d rot_out=%3d maxerr=%.3e %s\n",
                       mode == 0 ? "t4" : (mode == 3 ? "t3" : "t2"), splits, rot_out, maxerr, ok ? "PASS" : "FAIL");
                CUDA_CHECK(cudaFree(da));
                CUDA_CHECK(cudaFree(damax));
                CUDA_CHECK(cudaFree(dsum));
                CUDA_CHECK(cudaFree(dout));
                CUDA_CHECK(cudaFree(dsrow));
                CUDA_CHECK(cudaFree(dsign));
                CUDA_CHECK(cudaFree(dstreams));
                CUDA_CHECK(cudaFree(dws));
                CUDA_CHECK(cudaFree(dcnt));
            }
        }
    }
    REQUIRE(passed == total);
    printf("  split-K workspace %d/%d PASS\n", passed, total);
}

// ---------------------------------------------------------------------------
// M=32 단일 타일(MT=2, gy=1) 커널 검증 (M=17/24/32)
// - 단일/분할(split-K)/그룹/LM-head: 기존 MT=1 커널(gy=2)과 비트 동일 + 단일은 CPU 참조 일치.
// ---------------------------------------------------------------------------
struct M32Data {
    int M, N, K;
    std::vector<uint32_t> streams;
    std::vector<uint8_t> u8;
    std::vector<uint16_t> srow;
    std::vector<uint32_t> out_signs;
    std::vector<int8_t> a;
    std::vector<float> amax;
    std::vector<int32_t> sum_a;
};
static M32Data m32_make(int mode, int M, int N, int K, int rot_out) {
    M32Data d; d.M = M; d.N = N; d.K = K;
    if (mode == 2) { d.u8.resize((size_t)N * K); for (auto& b : d.u8) b = (uint8_t)xorshift32(); }
    else { d.streams.resize((size_t)(N / 16) * (K / 16) * 32); for (auto& w : d.streams) w = xorshift32(); }
    d.srow.resize(N);
    for (int n = 0; n < N; ++n) d.srow[n] = host_f32_to_f16(frand(0.05f, 0.5f));
    if (rot_out > 1) { d.out_signs.resize((N + 31) / 32); for (auto& sg : d.out_signs) sg = xorshift32(); }
    d.a.resize((size_t)M * K); d.amax.resize(M); d.sum_a.assign(M, 0);
    for (int m = 0; m < M; ++m) {
        d.amax[m] = frand(0.5f, 2.0f);
        for (int k = 0; k < K; ++k) {
            int v = (int)(xorshift32() % 255u) - 127;
            d.a[(size_t)m * K + k] = (int8_t)v; d.sum_a[m] += v;
        }
    }
    return d;
}
template <class T> static T* m32_up(const std::vector<T>& v) {
    T* p; CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(v.size() * sizeof(T), 4)));
    if (!v.empty()) CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
static bool m32_same(const float* x, const float* y, size_t n) {
    std::vector<float> a(n), b(n);
    CUDA_CHECK(cudaMemcpy(a.data(), x, n * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), y, n * 4, cudaMemcpyDeviceToHost));
    return memcmp(a.data(), b.data(), n * 4) == 0;
}

static void test_m32() {
    printf("[3e] FITQ M=32 단일 타일(MT=2, gy=1) 커널 = 기존 gy=2 커널 비트 동일 + CPU 참조 (M=17/24/32)\n");
    int total = 0, passed = 0;
    const float unit_t4 = 0.12019883841276169f;
    for (int M : {17, 24, 32}) {
        // (a) 단일 GEMM (t4/plain8, K=512, N=256, rot_out=1/128)
        for (int mode : {0, 2}) for (int rot_out : {1, 128}) {
            const int N = 256, K = 512;
            M32Data d = m32_make(mode, M, N, K, rot_out);
            std::vector<float> ref((size_t)M * N), gpu((size_t)M * N);
            cpu_gemm_ref(mode, d.a.data(), d.amax.data(), d.sum_a.data(), mode == 2 ? nullptr : d.streams.data(),
                         mode == 2 ? d.u8.data() : nullptr, d.srow.data(),
                         d.out_signs.empty() ? nullptr : d.out_signs.data(), ref.data(), M, N, K, unit_t4, rot_out);
            int8_t* da = m32_up(d.a); float* damax = m32_up(d.amax); int32_t* dsum = m32_up(d.sum_a);
            uint16_t* dsrow = m32_up(d.srow); uint32_t* dsign = m32_up(d.out_signs);
            uint32_t* dst = m32_up(d.streams); uint8_t* du8 = m32_up(d.u8);
            float *dold, *dnew;
            CUDA_CHECK(cudaMalloc(&dold, (size_t)M * N * 4)); CUDA_CHECK(cudaMalloc(&dnew, (size_t)M * N * 4));
            CUDA_CHECK(cudaMemset(dnew, 0xFF, (size_t)M * N * 4));
            const uint32_t* sg = d.out_signs.empty() ? nullptr : dsign;
            if (mode == 0) {
                fitq_packed_t4_mma_kernel<<<dim3(2, (M + 15) / 16), 256>>>(da, damax, dsum, dst, dsrow, sg, dold, M, N, K, unit_t4, rot_out);
                fitq_packed_t4_mma_m32_kernel<<<dim3(2, 1), 256>>>(da, damax, dsum, dst, dsrow, sg, dnew, M, N, K, unit_t4, rot_out);
            } else {
                fitq_plain8_mma_kernel<<<dim3(2, (M + 15) / 16), 256>>>(da, damax, dsum, du8, dsrow, sg, dold, M, N, K, rot_out);
                fitq_plain8_mma_m32_kernel<<<dim3(2, 1), 256>>>(da, damax, dsum, du8, dsrow, sg, dnew, M, N, K, rot_out);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(gpu.data(), dnew, (size_t)M * N * 4, cudaMemcpyDeviceToHost));
            float maxabs = 0, maxerr = 0;
            for (size_t i = 0; i < gpu.size(); ++i) { maxabs = fmaxf(maxabs, fabsf(ref[i])); maxerr = fmaxf(maxerr, fabsf(gpu[i] - ref[i])); }
            const bool ok = m32_same(dold, dnew, (size_t)M * N) && maxerr <= 1e-4f * maxabs + 1e-5f;
            total++; if (ok) passed++;
            printf("  single %-6s M=%2d rot_out=%3d maxerr=%.3e %s\n", mode == 0 ? "t4" : "plain8", M, rot_out, maxerr, ok ? "PASS(bit-identical)" : "FAIL");
            cudaFree(da); cudaFree(damax); cudaFree(dsum); cudaFree(dsrow); cudaFree(dsign); cudaFree(dst); cudaFree(du8); cudaFree(dold); cudaFree(dnew);
        }
        // (b) split-K (t4/plain8, K=1024, split=2/3, 재실행 포함)
        for (int mode : {0, 2}) for (int splits : {2, 3}) {
            const int N = 256, K = 1024;
            M32Data d = m32_make(mode, M, N, K, 1);
            int8_t* da = m32_up(d.a); float* damax = m32_up(d.amax); int32_t* dsum = m32_up(d.sum_a);
            uint16_t* dsrow = m32_up(d.srow); uint32_t* dst = m32_up(d.streams); uint8_t* du8 = m32_up(d.u8);
            float *dold, *dnew; int32_t* dws; uint32_t* dcnt;
            CUDA_CHECK(cudaMalloc(&dold, (size_t)M * N * 4)); CUDA_CHECK(cudaMalloc(&dnew, (size_t)M * N * 4));
            CUDA_CHECK(cudaMalloc(&dws, (size_t)2 * 2 * splits * 2048 * 4)); CUDA_CHECK(cudaMalloc(&dcnt, 16 * 4));
            CUDA_CHECK(cudaMemset(dcnt, 0, 16 * 4));
            if (mode == 0) fitq_packed_t4_mma_kernel<<<dim3(2, (M + 15) / 16), 256>>>(da, damax, dsum, dst, dsrow, nullptr, dold, M, N, K, unit_t4, 1);
            else fitq_plain8_mma_kernel<<<dim3(2, (M + 15) / 16), 256>>>(da, damax, dsum, du8, dsrow, nullptr, dold, M, N, K, 1);
            for (int rep = 0; rep < 2; ++rep) {
                CUDA_CHECK(cudaMemset(dnew, 0xFF, (size_t)M * N * 4));
                if (mode == 0) fitq_packed_t4_mma_splitws_m32_kernel<<<dim3(2, 1, splits), 256>>>(da, damax, dsum, dst, dsrow, nullptr, dnew, M, N, K, unit_t4, 1, dws, dcnt);
                else fitq_plain8_mma_splitws_m32_kernel<<<dim3(2, 1, splits), 256>>>(da, damax, dsum, du8, dsrow, nullptr, dnew, M, N, K, 1, dws, dcnt);
                CUDA_CHECK(cudaDeviceSynchronize());
            }
            const bool ok = m32_same(dold, dnew, (size_t)M * N);
            total++; if (ok) passed++;
            printf("  splitws %-6s M=%2d split=%d %s\n", mode == 0 ? "t4" : "plain8", M, splits, ok ? "PASS(bit-identical)" : "FAIL");
            cudaFree(da); cudaFree(damax); cudaFree(dsum); cudaFree(dsrow); cudaFree(dst); cudaFree(du8); cudaFree(dold); cudaFree(dnew); cudaFree(dws); cudaFree(dcnt);
        }
        // (c) t4 그룹(2텐서, 비분할/분할)
        for (int splits : {1, 2}) {
            const int N = 256, K = 1024;
            M32Data d0 = m32_make(0, M, N, K, 1), d1 = m32_make(0, M, N, K, 1);
            int8_t* da = m32_up(d0.a); float* damax = m32_up(d0.amax); int32_t* dsum = m32_up(d0.sum_a);
            uint32_t* dst[2] = {m32_up(d0.streams), m32_up(d1.streams)};
            uint16_t* dsr[2] = {m32_up(d0.srow), m32_up(d1.srow)};
            float* dout[2][2];  // [old/new][tensor]
            for (int v = 0; v < 2; ++v) for (int j = 0; j < 2; ++j) {
                CUDA_CHECK(cudaMalloc(&dout[v][j], (size_t)M * N * 4)); CUDA_CHECK(cudaMemset(dout[v][j], 0xFF, (size_t)M * N * 4));
            }
            int32_t* dws; uint32_t* dcnt;
            CUDA_CHECK(cudaMalloc(&dws, (size_t)4 * 2 * 2 * 2048 * 4)); CUDA_CHECK(cudaMalloc(&dcnt, 64 * 4));
            CUDA_CHECK(cudaMemset(dcnt, 0, 64 * 4));
            for (int v = 0; v < 2; ++v) {
                FitqGroupArgs ga; memset(&ga, 0, sizeof(ga));
                ga.a = da; ga.amax = damax; ga.sum_a = dsum; ga.workspace = dws; ga.counters = dcnt;
                ga.M = M; ga.K = K; ga.count = 2; ga.slot_rows = 0;
                for (int j = 0; j < 2; ++j) {
                    ga.d[j].streams = dst[j]; ga.d[j].s_row = dsr[j]; ga.d[j].out = dout[v][j]; ga.d[j].n = N;
                    ga.d[j].tile_begin = j * 2; ga.d[j].unit = unit_t4; ga.d[j].rot_out = 1;
                }
                const int gy = v == 0 ? (M + 15) / 16 : 1;
                if (v == 0) {
                    if (splits == 1) fitq_packed_t4_group_kernel<<<dim3(4, gy, 1), 256>>>(ga);
                    else fitq_packed_t4_group_splitws_kernel<<<dim3(4, gy, splits), 256>>>(ga);
                } else {
                    if (splits == 1) fitq_packed_t4_group_m32_kernel<<<dim3(4, gy, 1), 256>>>(ga);
                    else fitq_packed_t4_group_splitws_m32_kernel<<<dim3(4, gy, splits), 256>>>(ga);
                }
                CUDA_CHECK(cudaDeviceSynchronize());
            }
            const bool ok = m32_same(dout[0][0], dout[1][0], (size_t)M * N) && m32_same(dout[0][1], dout[1][1], (size_t)M * N);
            total++; if (ok) passed++;
            printf("  group t4 M=%2d splits=%d %s\n", M, splits, ok ? "PASS(bit-identical)" : "FAIL");
            cudaFree(da); cudaFree(damax); cudaFree(dsum); cudaFree(dws); cudaFree(dcnt);
            for (int j = 0; j < 2; ++j) { cudaFree(dst[j]); cudaFree(dsr[j]); cudaFree(dout[0][j]); cudaFree(dout[1][j]); }
        }
        // (d) LM-head(plain8/t4): vocab < N(부분 블록) 포함, 로짓 + 블록 argmax 비트 동일
        for (int mode : {0, 2}) {
            const int N = 384, K = 512, vocab = 370, nblocks = (N + 127) / 128;
            M32Data d = m32_make(mode, M, N, K, 1);
            int8_t* da = m32_up(d.a); float* damax = m32_up(d.amax); int32_t* dsum = m32_up(d.sum_a);
            uint16_t* dsrow = m32_up(d.srow); uint32_t* dst = m32_up(d.streams); uint8_t* du8 = m32_up(d.u8);
            float* dout[2]; float* dbv[2]; uint32_t* dbi[2];
            for (int v = 0; v < 2; ++v) {
                CUDA_CHECK(cudaMalloc(&dout[v], (size_t)M * N * 4)); CUDA_CHECK(cudaMemset(dout[v], 0xFF, (size_t)M * N * 4));
                CUDA_CHECK(cudaMalloc(&dbv[v], (size_t)M * nblocks * 4)); CUDA_CHECK(cudaMemset(dbv[v], 0xFF, (size_t)M * nblocks * 4));
                CUDA_CHECK(cudaMalloc(&dbi[v], (size_t)M * nblocks * 4)); CUDA_CHECK(cudaMemset(dbi[v], 0xFF, (size_t)M * nblocks * 4));
            }
            if (mode == 0) {
                fitq_packed_t4_mma_lmhead_kernel<<<dim3(nblocks, (M + 15) / 16), 256>>>(da, damax, dsum, dst, dsrow, dout[0], dbv[0], dbi[0], M, N, K, vocab, 0.37f, 30.0f, unit_t4);
                fitq_packed_t4_mma_lmhead_m32_kernel<<<dim3(nblocks, 1), 256>>>(da, damax, dsum, dst, dsrow, dout[1], dbv[1], dbi[1], M, N, K, vocab, 0.37f, 30.0f, unit_t4);
            } else {
                fitq_plain8_mma_lmhead_kernel<<<dim3(nblocks, (M + 15) / 16), 256>>>(da, damax, dsum, du8, dsrow, dout[0], dbv[0], dbi[0], M, N, K, vocab, 0.37f, 30.0f);
                fitq_plain8_mma_lmhead_m32_kernel<<<dim3(nblocks, 1), 256>>>(da, damax, dsum, du8, dsrow, dout[1], dbv[1], dbi[1], M, N, K, vocab, 0.37f, 30.0f);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<uint32_t> i0((size_t)M * nblocks), i1((size_t)M * nblocks);
            CUDA_CHECK(cudaMemcpy(i0.data(), dbi[0], i0.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(i1.data(), dbi[1], i1.size() * 4, cudaMemcpyDeviceToHost));
            const bool ok = m32_same(dout[0], dout[1], (size_t)M * N) && m32_same(dbv[0], dbv[1], (size_t)M * nblocks) && i0 == i1;
            total++; if (ok) passed++;
            printf("  lmhead %-6s M=%2d vocab=%d %s\n", mode == 0 ? "t4" : "plain8", M, vocab, ok ? "PASS(bit-identical)" : "FAIL");
            cudaFree(da); cudaFree(damax); cudaFree(dsum); cudaFree(dsrow); cudaFree(dst); cudaFree(du8);
            for (int v = 0; v < 2; ++v) { cudaFree(dout[v]); cudaFree(dbv[v]); cudaFree(dbi[v]); }
        }
    }
    REQUIRE(passed == total);
    printf("  M=32 단일 타일 %d/%d PASS\n", passed, total);
}

// ---------------------------------------------------------------------------
// RTX 3090 마이크로벤치
// ---------------------------------------------------------------------------
static void bench_one(const char* name, int N, int K, int mode, int M, int rot_out) {
    const int W = (mode == 0) ? 32 : 16;
    size_t stream_words = (mode == 2) ? 0 : (size_t)(N / 16) * (K / 16) * W;
    size_t weight_bytes = (mode == 2) ? (size_t)N * K : stream_words * 4;
    weight_bytes += (size_t)2 * N + (rot_out > 1 ? (size_t)4 * ((N + 31) / 32) : 0);
    int8_t* da; float *damax, *dout; int32_t* dsum; uint16_t* dsrow; uint32_t* dsign;
    uint32_t* dstreams = nullptr; uint8_t* du8 = nullptr;
    CUDA_CHECK(cudaMalloc(&da, (size_t)M * K));
    CUDA_CHECK(cudaMalloc(&damax, M * 4));
    CUDA_CHECK(cudaMalloc(&dsum, M * 4));
    CUDA_CHECK(cudaMalloc(&dout, (size_t)M * N * 4));
    CUDA_CHECK(cudaMalloc(&dsrow, N * 2));
    CUDA_CHECK(cudaMalloc(&dsign, (size_t)4 * ((N + 31) / 32)));
    if (mode == 2) {
        CUDA_CHECK(cudaMalloc(&du8, weight_bytes));
        CUDA_CHECK(cudaMemset(du8, 0, weight_bytes));
    } else {
        CUDA_CHECK(cudaMalloc(&dstreams, stream_words * 4));
        CUDA_CHECK(cudaMemset(dstreams, 0, stream_words * 4));
    }
    CUDA_CHECK(cudaMemset(da, 0, (size_t)M * K));
    CUDA_CHECK(cudaMemset(damax, 0, M * 4));
    CUDA_CHECK(cudaMemset(dsum, 0, M * 4));
    CUDA_CHECK(cudaMemset(dsrow, 0x3C, N * 2));
    CUDA_CHECK(cudaMemset(dsign, 0, (size_t)4 * ((N + 31) / 32)));
    CUDA_CHECK(cudaMemset(dout, 0, (size_t)M * N * 4));
    float unit = (mode == 1) ? 0.01878814958035946f : 0.12019883841276169f;
    dim3 grid((N + 127) / 128, (M + 15) / 16);
    auto launch = [&]() {
        if (mode == 0)
            fitq_packed_t4_mma_kernel<<<grid, 256>>>(
                da, damax, dsum, dstreams, dsrow, rot_out > 1 ? dsign : nullptr,
                dout, M, N, K, unit, rot_out);
        else if (mode == 1)
            fitq_packed_t2_mma_kernel<<<grid, 256>>>(
                da, damax, dsum, dstreams, dsrow, rot_out > 1 ? dsign : nullptr,
                dout, M, N, K, unit, rot_out);
        else
            fitq_plain8_mma_kernel<<<grid, 256>>>(
                da, damax, dsum, du8, dsrow, rot_out > 1 ? dsign : nullptr,
                dout, M, N, K, rot_out);
    };
    for (int i = 3; i > 0; --i) launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    const int iters = 20;
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) launch();
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    ms /= iters;
    double bw = (double)weight_bytes / (ms * 1e-3) / 1e9;
    printf("  %-22s N=%5d K=%5d M=%2d bytes=%7.2fMB time=%7.3fms BW=%7.1f GB/s\n",
           name, N, K, M, weight_bytes / 1e6, ms, bw);
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(da));
    CUDA_CHECK(cudaFree(damax));
    CUDA_CHECK(cudaFree(dsum));
    CUDA_CHECK(cudaFree(dout));
    CUDA_CHECK(cudaFree(dsrow));
    CUDA_CHECK(cudaFree(dsign));
    if (mode == 2) CUDA_CHECK(cudaFree(du8));
    else CUDA_CHECK(cudaFree(dstreams));
}

static void bench_splitws(const char* name, int N, int K, int mode, int M, int rot_out, int splits) {
    const int W = (mode == 0) ? 32 : 16;
    size_t stream_words = (size_t)(N / 16) * (K / 16) * W;
    size_t weight_bytes = stream_words * 4;
    weight_bytes += (size_t)2 * N + (rot_out > 1 ? (size_t)4 * ((N + 31) / 32) : 0);
    const int gx = (N + 127) / 128, gy = (M + 15) / 16, tiles = gx * gy;
    int8_t* da; float *damax, *dout; int32_t* dsum; uint16_t* dsrow;
    uint32_t *dsign, *dstreams, *dcnt; int32_t* dws;
    CUDA_CHECK(cudaMalloc(&da, (size_t)M * K));
    CUDA_CHECK(cudaMalloc(&damax, M * 4));
    CUDA_CHECK(cudaMalloc(&dsum, M * 4));
    CUDA_CHECK(cudaMalloc(&dout, (size_t)M * N * 4));
    CUDA_CHECK(cudaMalloc(&dsrow, N * 2));
    CUDA_CHECK(cudaMalloc(&dsign, (size_t)4 * ((N + 31) / 32)));
    CUDA_CHECK(cudaMalloc(&dstreams, stream_words * 4));
    CUDA_CHECK(cudaMalloc(&dws, (size_t)tiles * splits * 2048 * 4));
    CUDA_CHECK(cudaMalloc(&dcnt, (size_t)tiles * 4));
    CUDA_CHECK(cudaMemset(da, 0, (size_t)M * K));
    CUDA_CHECK(cudaMemset(damax, 0, M * 4));
    CUDA_CHECK(cudaMemset(dsum, 0, M * 4));
    CUDA_CHECK(cudaMemset(dsrow, 0x3C, N * 2));
    CUDA_CHECK(cudaMemset(dsign, 0, (size_t)4 * ((N + 31) / 32)));
    CUDA_CHECK(cudaMemset(dstreams, 0, stream_words * 4));
    CUDA_CHECK(cudaMemset(dout, 0, (size_t)M * N * 4));
    CUDA_CHECK(cudaMemset(dcnt, 0, (size_t)tiles * 4));
    float unit = (mode == 1) ? 0.01878814958035946f : 0.12019883841276169f;
    dim3 grid(gx, gy, splits);
    auto launch = [&]() {
        if (mode == 0)
            fitq_packed_t4_mma_splitws_kernel<<<grid, 256>>>(
                da, damax, dsum, dstreams, dsrow, rot_out > 1 ? dsign : nullptr,
                dout, M, N, K, unit, rot_out, dws, dcnt);
        else
            fitq_packed_t2_mma_splitws_kernel<<<grid, 256>>>(
                da, damax, dsum, dstreams, dsrow, rot_out > 1 ? dsign : nullptr,
                dout, M, N, K, unit, rot_out, dws, dcnt);
    };
    for (int i = 3; i > 0; --i) launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    const int iters = 20;
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) launch();
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    ms /= iters;
    double bw = (double)weight_bytes / (ms * 1e-3) / 1e9;
    printf("  %-22s N=%5d K=%5d M=%2d split=%d bytes=%7.2fMB time=%7.3fms BW=%7.1f GB/s\n",
           name, N, K, M, splits, weight_bytes / 1e6, ms, bw);
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(da));
    CUDA_CHECK(cudaFree(damax));
    CUDA_CHECK(cudaFree(dsum));
    CUDA_CHECK(cudaFree(dout));
    CUDA_CHECK(cudaFree(dsrow));
    CUDA_CHECK(cudaFree(dsign));
    CUDA_CHECK(cudaFree(dstreams));
    CUDA_CHECK(cudaFree(dws));
    CUDA_CHECK(cudaFree(dcnt));
}

static void run_bench() {
    printf("[4] RTX 3090 마이크로벤치 (M=16)\n");
    printf("  -- t4 본체 (rot_out=128) --\n");
    bench_one("t4 q_proj", 4096, 6656, 0, 16, 128);
    bench_one("t4 gate/up", 19968, 6656, 0, 16, 128);
    bench_one("t4 down", 6656, 19968, 0, 16, 128);
    printf("  -- t2 드래프터 (rot_out=1) --\n");
    bench_one("t2 fc", 6656, 33280, 1, 16, 1);
    bench_one("t2 gate/up", 19968, 6656, 1, 16, 1);
    bench_one("t2 down", 6656, 19968, 1, 16, 1);
    bench_one("t2 q_proj", 4096, 6656, 1, 16, 1);
    printf("  -- plain8 lm_head (rot_out=1) --\n");
    bench_one("plain8 lm_head", 202048, 6656, 2, 16, 1);
    printf("  -- split-K workspace 신규 심볼 (counters 자동 복원) --\n");
    bench_splitws("t4 q_proj splitK", 4096, 6656, 0, 16, 128, 4);
    bench_splitws("t4 gate/up splitK", 19968, 6656, 0, 16, 128, 2);
    bench_splitws("t4 down splitK", 6656, 19968, 0, 16, 128, 3);
    bench_splitws("t2 fc splitK", 6656, 33280, 1, 16, 1, 6);
    bench_splitws("t2 gate/up splitK", 19968, 6656, 1, 16, 1, 2);
    bench_splitws("t2 down splitK", 6656, 19968, 1, 16, 1, 6);
    bench_splitws("t2 q_proj splitK", 4096, 6656, 1, 16, 1, 5);
}

int main(int argc, char** argv) {
    CUDA_CHECK(cudaSetDevice(0));
    std::string spec = "/projects/models/fitq/spec/repo/FORMAT.md";
    bool bench = true, fused_only = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--no-bench") == 0) bench = false;
        else if (strcmp(argv[i], "--fused-only") == 0) fused_only = true;
        else spec = argv[i];
    }
    test_spec_vectors(spec);
    test_fused_decode();
    test_draft_groups();
    if (fused_only) return 0;
    test_fht_quant();
    test_gemm();
    test_multistage();
    test_splitws();
    test_t3_group();
    test_m32();
    if (bench) run_bench();
    printf("모든 FITQ sm_86 검증 PASS\n");
    return 0;
}
