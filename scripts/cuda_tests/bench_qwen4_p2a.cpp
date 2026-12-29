// Qwen4 FITQ2 Phase 2A 디코드 Dense 마이크로벤치 + 비트 대조(SM86 실기).
// g++ -O2 -std=c++17 -I/usr/local/cuda/include bench_qwen4_p2a.cpp -lcuda -o bench_qwen4_p2a
// 실행: bench_qwen4_p2a <기준 cubin 디렉터리> <후보 cubin 디렉터리> [시나리오 필터]
// 가중치는 L2(6 MiB)보다 훨씬 큰 사본을 순환해 디코드와 같은 DRAM 스트리밍 조건을 만든다.
#include <cuda.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using u32 = uint32_t;
static void check(CUresult rc, const char* what = "") {
    if (rc == CUDA_SUCCESS) return;
    const char* msg = nullptr;
    cuGetErrorString(rc, &msg);
    throw std::runtime_error(std::string(what) + ": " + (msg ? msg : "CUDA 오류"));
}
static std::mt19937 rng(20261229);

static u32 words(u32 c) { return c < 7 ? 4 + 2 * c : c < 15 ? 4 * (c - 2) : 0; }
static size_t wbytes(u32 n, u32 k, u32 c) {
    return c == 15 ? size_t(n) * k : size_t(k / 16) * (n / 16) * words(c) * 4;
}

struct Buf {
    CUdeviceptr p = 0;
    size_t n = 0;
    explicit Buf(size_t bytes) : n(bytes) {
        check(cuMemAlloc(&p, n), "alloc");
        check(cuMemsetD8(p, 0, n), "memset");
    }
    Buf(const Buf&) = delete;
    ~Buf() { if (p) cuMemFree(p); }
    void put(const void* d) { check(cuMemcpyHtoD(p, d, n), "htod"); }
    std::vector<unsigned char> get() const {
        std::vector<unsigned char> v(n);
        check(cuMemcpyDtoH(v.data(), p, n), "dtoh");
        return v;
    }
    void random_bits() {
        std::vector<u32> v((n + 3) / 4);
        for (auto& x : v) x = rng();
        check(cuMemcpyHtoD(p, v.data(), n), "htod");
    }
};

struct Mod {
    CUmodule mod{};
    std::string name;
    Mod(const std::string& dir, const std::string& stem) : name(stem) {
        check(cuModuleLoad(&mod, (dir + "/" + stem + ".cubin").c_str()), stem.c_str());
    }
    ~Mod() { cuModuleUnload(mod); }
    CUfunction fn(const char* n) {
        CUfunction f;
        check(cuModuleGetFunction(&f, mod, n), n);
        return f;
    }
};

template <class... A>
static void launch(CUfunction f, u32 gx, u32 gy, u32 bx, u32 smem, CUstream st, A... args) {
    void* a[] = {&args...};
    check(cuLaunchKernel(f, gx, gy, 1, bx, 1, 1, smem, st, a, nullptr), "launch");
}

// 한 선형(가중치 사본 여러 개 + 행 스케일/부호).
struct Lin {
    u32 n, k, code, rot;  // rot: 0=지연(rot_out 미적용), 128=인라인 역회전
    float unit = 0.37f;
    size_t bytes;
    int copies;
    std::vector<Buf*> w;
    Buf rows, osign;
    Lin(u32 n_, u32 k_, u32 c, u32 r, size_t budget)
        : n(n_), k(k_), code(c), rot(r), bytes(wbytes(n_, k_, c)),
          copies(int(std::max<size_t>(2, std::min<size_t>(64, budget / bytes + 1)))),
          rows(size_t(n_) * 4), osign(size_t(n_) / 8 + 64) {
        Buf* first = new Buf(bytes);
        first->random_bits();
        w.push_back(first);
        for (int i = 1; i < copies; ++i) {
            Buf* b = new Buf(bytes);
            check(cuMemcpyDtoD(b->p, first->p, bytes), "dtod");
            w.push_back(b);
        }
        std::vector<float> rv(n);
        for (auto& x : rv) x = std::uniform_real_distribution<float>(0.5f, 1.5f)(rng);
        rows.put(rv.data());
        osign.random_bits();
    }
    ~Lin() { for (auto* b : w) delete b; }
};

// A8 입력(M×K) + b128 스케일·합.
struct Act {
    u32 m, k;
    Buf a, sc, sum;
    Act(u32 m_, u32 k_) : m(m_), k(k_), a(size_t(m_) * k_), sc(size_t(m_) * (k_ / 128) * 4), sum(size_t(m_) * (k_ / 128) * 4) {
        std::vector<int8_t> v(size_t(m) * k);
        for (auto& x : v) x = int8_t(int(rng() % 255) - 127);
        std::vector<float> s(size_t(m) * (k / 128));
        std::vector<int> su(s.size());
        for (size_t i = 0; i < s.size(); ++i) {
            s[i] = std::uniform_real_distribution<float>(0.002f, 0.02f)(rng);
            int acc = 0;
            for (u32 j = 0; j < 128; ++j) acc += v[i * 128 + j];
            su[i] = acc;
        }
        a.put(v.data());
        sc.put(s.data());
        sum.put(su.data());
    }
};

struct Env {
    Mod base, cand;
    CUstream s0{}, s1{};
    Buf part, cnt, cnt2, part2;
    CUevent e0{}, e1{}, fork{}, join{};
    Env(const std::string& bd, const std::string& cd, const std::string& cstem)
        : base(bd, "fitq2_sm86"), cand(cd, cstem), part(64u << 20), cnt(1u << 16), cnt2(1u << 16), part2(64u << 20) {
        check(cuStreamCreate(&s0, CU_STREAM_NON_BLOCKING), "stream");
        check(cuStreamCreate(&s1, CU_STREAM_NON_BLOCKING), "stream");
        check(cuEventCreate(&e0, CU_EVENT_DEFAULT), "ev");
        check(cuEventCreate(&e1, CU_EVENT_DEFAULT), "ev");
        check(cuEventCreate(&fork, CU_EVENT_DISABLE_TIMING), "ev");
        check(cuEventCreate(&join, CU_EVENT_DISABLE_TIMING), "ev");
    }
};

// P1 `Batch::dense_a8`(M<=8, 비청크) 디스패치 재현.
static void old_dense(Env& E, Lin& L, Act& A, CUdeviceptr y, int copy, CUstream st) {
    CUdeviceptr w = L.w[copy]->p, rows = L.rows.p, os = L.osign.p;
    u32 n = L.n, k = L.k, m = A.m, id = L.code, rot = L.rot;
    float u = L.unit;
    if (rot == 0 && n >= 4096 && n % 64 == 0) {
        launch(E.base.fn("fitq2_q4_b64_kernel"), n / 64, 1, 512, 0, st, w, rows, A.a.p, A.sc.p, A.sum.p, y, n, k, m, id, u);
        return;
    }
    if (rot == 128 && n >= 2048 && n % 128 == 0 && k <= 512) {
        launch(E.base.fn("fitq2_mma_s8_b128_kernel"), n / 128, 1, 256, 0, st, w, rows, os, A.a.p, A.sc.p, A.sum.p, y, n, k, m, id, u, rot);
        return;
    }
    u32 warps = std::min<u32>(k / 128, 8);
    launch(E.base.fn("fitq2_q4_small_kernel"), n / 16, 1, warps * 32, (k / 128) * 512, st, w, rows, A.a.p, A.sc.p, A.sum.p, y, n, k, m, id, u);
    if (rot == 128) launch(E.base.fn("fitq2_q4_inverse_kernel"), n / 128, m, 32, 0, st, y, os, n);
}

struct GDesc {
    CUdeviceptr streams, rows, out_signs, y;
    u32 n, tile_begin, code_id;
    float unit;
    u32 rot_out, pad;
};
struct GArgs {
    CUdeviceptr a, scales, sums, part, counters;
    u32 k, m, count, s;
    GDesc d[4];
};
static_assert(sizeof(GDesc) == 56, "GDesc ABI");
static_assert(sizeof(GArgs) == 280, "GArgs ABI");

// 후보 커널: 그룹(1~4 투영, 같은 A8 입력) 1런치.
static void cand_group(Env& E, const char* sym, std::vector<Lin*> ls, Act& A, std::vector<CUdeviceptr> ys, int copy,
                       u32 S, CUstream st, Buf& part, Buf& cnt, u32 block) {
    GArgs g{};
    g.a = A.a.p; g.scales = A.sc.p; g.sums = A.sum.p; g.part = part.p; g.counters = cnt.p;
    g.k = ls[0]->k; g.m = A.m; g.count = u32(ls.size()); g.s = S;
    u32 tiles = 0;
    for (size_t i = 0; i < ls.size(); ++i) {
        Lin& L = *ls[i];
        g.d[i] = GDesc{L.w[copy % L.copies]->p, L.rows.p, L.osign.p, ys[i], L.n, tiles, L.code, L.unit, L.rot, 0};
        tiles += L.n / 128;
    }
    launch(E.cand.fn(sym), tiles, S, block, 0, st, g);
}

struct QDesc {
    CUdeviceptr w, rows, osign, y;
    u32 n, cta_begin, rot, nsl;
    float unit;
    u32 pad;
};
struct QArgs {
    CUdeviceptr a, scales, sums;
    u32 k, m, count, pad;
    QDesc d[4];
};
static_assert(sizeof(QDesc) == 56, "QDesc ABI");
static_assert(sizeof(QArgs) == 264, "QArgs ABI");

// P1 누산 순서: b64(rot=0, N>=4096) = 4슬라이스, 나머지(small·mma_s8) = 순차.
static u32 p1_nsl(const Lin& L) { return L.rot == 0 && L.n >= 4096 && L.n % 64 == 0 ? 4 : 1; }

// Phase 2A 후보: 같은 코드·K 투영 1~4개를 q4d 1런치로. rot=128이 있으면 128행 CTA(stream),
// 전부 rot=0·순차(nsl=1)·B%8==0이면 K 분할(split), 아니면 32행 CTA(stream2).
static void cand_q4d(Env& E, std::vector<Lin*> ls, Act& A, std::vector<CUdeviceptr> ys, int copy, CUstream st) {
    u32 k = ls[0]->k, B = k / 128, code = ls[0]->code;
    bool split = B % 8 == 0 && B <= 32, rot = false;
    for (auto* L : ls) {
        split = split && L->rot == 0 && p1_nsl(*L) == 1;
        rot = rot || L->rot == 128;
    }
    const char* kind = rot ? "stream" : split ? "split" : "stream2";
    u32 rows_per_cta = rot ? 128 : split ? 16 : 32, block = rot || split ? 256 : 64;
    QArgs q{};
    q.a = A.a.p; q.scales = A.sc.p; q.sums = A.sum.p; q.k = k; q.m = A.m; q.count = u32(ls.size());
    u32 ctas = 0;
    for (size_t i = 0; i < ls.size(); ++i) {
        Lin& L = *ls[i];
        q.d[i] = QDesc{L.w[copy % L.copies]->p, L.rows.p, L.osign.p, ys[i], L.n, ctas, L.rot, p1_nsl(L), L.unit, 0};
        ctas += L.n / rows_per_cta;
    }
    std::string sym = std::string("fitq2_q4d_") + kind + "_c" + std::to_string(code) + "_kernel";
    launch(E.cand.fn(sym.c_str()), ctas, 1, block, 0, st, q);
}

static double compare(const char* tag, const Buf& a, const Buf& b, size_t bytes) {
    auto x = a.get(), y = b.get();
    const float* fa = reinterpret_cast<const float*>(x.data());
    const float* fb = reinterpret_cast<const float*>(y.data());
    size_t nf = bytes / 4, diff = 0;
    double maxrel = 0;
    for (size_t i = 0; i < nf; ++i) {
        if (std::memcmp(fa + i, fb + i, 4) == 0) continue;
        ++diff;
        double d = std::fabs(double(fa[i]) - fb[i]), s = std::max(std::fabs(double(fa[i])), 1e-30);
        maxrel = std::max(maxrel, d / s);
    }
    printf("    %-22s %s (%zu/%zu 다름, 최대 상대오차 %.3g)\n", tag, diff ? "비트 다름" : "비트 동일", diff, nf, maxrel);
    return double(diff);
}

static float time_it(Env& E, int iters, const std::function<void(int)>& f) {
    for (int i = 0; i < 10; ++i) f(i);
    check(cuStreamSynchronize(E.s0), "sync");
    check(cuStreamSynchronize(E.s1), "sync");
    check(cuEventRecord(E.e0, E.s0), "rec");
    for (int i = 0; i < iters; ++i) f(i);
    check(cuEventRecord(E.e1, E.s0), "rec");
    check(cuEventSynchronize(E.e1), "sync");
    float ms = 0;
    check(cuEventElapsedTime(&ms, E.e0, E.e1), "elapsed");
    return ms * 1000.f / iters;
}

// 두 스트림 병렬(P1의 main ∥ side 재현): f0은 s0, f1은 s1, 마지막에 s0이 s1을 기다린다.
static void fork_join(Env& E, const std::function<void()>& f0, const std::function<void()>& f1) {
    check(cuEventRecord(E.fork, E.s0), "rec");
    check(cuStreamWaitEvent(E.s1, E.fork, 0), "wait");
    f1();
    check(cuEventRecord(E.join, E.s1), "rec");
    f0();
    check(cuStreamWaitEvent(E.s0, E.join, 0), "wait");
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <base_dir> <cand_dir> [filter]\n", argv[0]);
        return 2;
    }
    std::string filter = argc > 3 ? argv[3] : "";
    std::string cstem = getenv("CAND_STEM") ? getenv("CAND_STEM") : "fitq2_sm86";
    const char* gsym = getenv("CAND_GROUP") ? getenv("CAND_GROUP") : "fitq2_mma_m16_fused_group_kernel";
    u32 block = getenv("CAND_BLOCK") ? u32(atoi(getenv("CAND_BLOCK"))) : 256;
    int iters = getenv("ITERS") ? atoi(getenv("ITERS")) : 300;
    const bool use_m16 = getenv("CAND") && std::string(getenv("CAND")) == "m16";
    const bool sides_split = !getenv("Q_FUSED");  // 기본: q(main) ∥ k+v+idx(side), Q_FUSED=1이면 1런치
    check(cuInit(0), "init");
    CUcontext ctx;
    check(cuDevicePrimaryCtxRetain(&ctx, 0), "ctx");
    check(cuCtxSetCurrent(ctx), "ctx");
    try {
        Env E(argv[1], argv[2], cstem);
        const size_t budget = 96u << 20;
        if (filter == "kg") {
            // KO-Gate 융합 헤드(H14) 정확성: KG 커널 출력 == fmaf(vh[m], U[r], 기준 lm_head 출력) (비트 동일).
            for (u32 code : {14u, 10u}) {
                Lin L(248320, 2048, code, 1, 0);
                Buf U(size_t(L.n) * 4), y0(size_t(8) * L.n * 4), y1(size_t(8) * L.n * 4), vh(64);
                std::vector<float> uh(L.n), vhh(8);
                for (auto& x : uh) x = std::uniform_real_distribution<float>(-0.5f, 0.5f)(rng);
                for (auto& x : vhh) x = std::uniform_real_distribution<float>(-3.f, 3.f)(rng);
                check(cuMemcpyHtoD(U.p, uh.data(), U.n), "htod");
                check(cuMemcpyHtoD(vh.p, vhh.data(), 32), "htod");
                for (u32 m : {1u, 7u}) {
                    Act A(m, L.k);
                    CUdeviceptr w = L.w[0]->p, rows = L.rows.p, os = L.osign.p;
                    u32 n = L.n, k = L.k, rot = 1;
                    float u = L.unit;
                    launch(E.base.fn("fitq2_mma_s8_b128_kernel"), n / 16, 1, 256, 0, E.s0, w, rows, os, A.a.p, A.sc.p, A.sum.p, y0.p, n, k, m, code, u, rot);
                    std::string sym = "fitq2_mma_s8_b128_kg_c" + std::to_string(code) + "_kernel";
                    launch(E.cand.fn(sym.c_str()), n / 16, 1, 256, 0, E.s0, w, rows, os, A.a.p, A.sc.p, A.sum.p, y1.p, n, k, m, u, vh.p, U.p);
                    check(cuCtxSynchronize(), "sync");
                    auto b0 = y0.get(), b1 = y1.get();
                    const float* f0 = reinterpret_cast<const float*>(b0.data());
                    const float* f1 = reinterpret_cast<const float*>(b1.data());
                    size_t bad = 0, changed = 0;
                    for (u32 t = 0; t < m; ++t)
                        for (u32 r = 0; r < n; ++r) {
                            float want = std::fma(vhh[t], uh[r], f0[size_t(t) * n + r]);
                            float got = f1[size_t(t) * n + r];
                            bad += std::memcmp(&want, &got, 4) != 0;
                            changed += std::memcmp(&got, &f0[size_t(t) * n + r], 4) != 0;
                        }
                    printf("KG c%u M=%u: fmaf 기대값과 다름 %zu / %u, 기준 로짓 대비 변경 %zu\n", code, m, bad, m * n, changed);
                }
                delete L.w[0];
                L.w.clear();
            }
            return 0;
        }
        // 시나리오: 이름, 투영 목록(N,K,code,rot), 기준 스트림 배치(0=main,1=side)
        struct P { u32 n, k, code, rot; int side; };
        struct Sc { std::string name; std::vector<P> p; std::vector<u32> S; };
        std::vector<Sc> scs;
        auto codes375 = std::vector<u32>{13, 14, 15};
        for (u32 c : {13u, 14u, 12u, 11u, 9u, 10u, 8u})
            scs.push_back({"qkv+z c" + std::to_string(c), {{8192, 2048, c, 0, 0}, {4096, 2048, c, 0, 1}}, {1, 2, 3, 4}});
        for (u32 c : {14u, 13u, 15u, 9u})
            scs.push_back({"q+k+v+idx c" + std::to_string(c), {{8192, 2048, c, 0, 0}, {512, 2048, c, 128, 1}, {512, 2048, c, 128, 1}, {640, 2048, c, 128, 1}}, {1, 2, 3, 4}});
        for (u32 c : {14u, 15u, 13u, 12u, 10u})
            scs.push_back({"out_proj c" + std::to_string(c), {{2048, 4096, c, 0, 0}}, {1, 2, 4, 8, 16}});
        for (u32 c : {14u, 13u, 15u, 10u})
            scs.push_back({"gate+up c" + std::to_string(c), {{512, 2048, c, 0, 1}, {512, 2048, c, 0, 1}}, {1, 2, 4, 8, 16}});
        for (u32 c : {14u, 15u, 13u, 10u})
            scs.push_back({"sh_down c" + std::to_string(c), {{2048, 512, c, 128, 1}}, {1, 2, 4}});
        scs.push_back({"ple k+v c15", {{8192, 2048, 15, 0, 0}, {2048, 2048, 15, 0, 0}}, {1, 2, 4}});
        (void)codes375;
        for (auto& sc : scs) {
            if (!filter.empty() && sc.name.find(filter) == std::string::npos) continue;
            std::vector<Lin*> ls;
            size_t total = 0;
            for (auto& p : sc.p) {
                ls.push_back(new Lin(p.n, p.k, p.code, p.rot, budget));
                total += ls.back()->bytes;
            }
            printf("== %s  (가중치 %.2f MB, 사본 %d)\n", sc.name.c_str(), total / 1e6, ls[0]->copies);
            for (u32 m : {1u, 8u}) {
                Act A(m, ls[0]->k);
                std::vector<Buf*> yo, yn;
                std::vector<CUdeviceptr> yop, ynp;
                for (auto* L : ls) {
                    yo.push_back(new Buf(size_t(m) * L->n * 4));
                    yn.push_back(new Buf(size_t(m) * L->n * 4));
                    yop.push_back(yo.back()->p);
                    ynp.push_back(yn.back()->p);
                }
                // 기준(P1): main/side 두 스트림 배치 그대로.
                auto run_old = [&](int it) {
                    std::vector<int> mains, sides;
                    for (size_t i = 0; i < ls.size(); ++i) (sc.p[i].side ? sides : mains).push_back(int(i));
                    auto f0 = [&] { for (int i : mains) old_dense(E, *ls[i], A, yop[i], it % ls[i]->copies, E.s0); };
                    auto f1 = [&] { for (int i : sides) old_dense(E, *ls[i], A, yop[i], it % ls[i]->copies, E.s1); };
                    if (mains.empty()) {
                        check(cuEventRecord(E.fork, E.s0), "rec");
                        check(cuStreamWaitEvent(E.s1, E.fork, 0), "wait");
                        f1();
                        check(cuEventRecord(E.join, E.s1), "rec");
                        check(cuStreamWaitEvent(E.s0, E.join, 0), "wait");
                    } else if (sides.empty()) {
                        f0();
                    } else {
                        fork_join(E, f0, f1);
                    }
                };
                float t_old = time_it(E, iters, run_old);
                printf("  M=%u 기준(P1) %8.2f us  %6.1f GB/s\n", m, t_old, total / (t_old * 1e3));
                run_old(0);
                check(cuCtxSynchronize(), "sync");
                if (!use_m16) {
                    for (auto* b : yn) check(cuMemsetD8(b->p, 0xff, b->n), "memset");
                    std::vector<int> mi, si;
                    for (size_t i = 0; i < ls.size(); ++i) (sc.p[i].rot == 128 && sides_split ? si : mi).push_back(int(i));
                    auto pick = [&](const std::vector<int>& ix, std::vector<Lin*>& l2, std::vector<CUdeviceptr>& y2) {
                        for (int i : ix) { l2.push_back(ls[i]); y2.push_back(ynp[i]); }
                    };
                    std::vector<Lin*> lm, lsd; std::vector<CUdeviceptr> ym, ysd;
                    pick(mi, lm, ym); pick(si, lsd, ysd);
                    auto run_new = [&](int it) {
                        if (lsd.empty()) { cand_q4d(E, lm, A, ym, it, E.s0); return; }
                        if (lm.empty()) { cand_q4d(E, lsd, A, ysd, it, E.s0); return; }
                        fork_join(E, [&] { cand_q4d(E, lm, A, ym, it, E.s0); }, [&] { cand_q4d(E, lsd, A, ysd, it, E.s1); });
                    };
                    float t = time_it(E, iters, run_new);
                    printf("  M=%u q4d      %8.2f us  %6.1f GB/s  (%.2fx)\n", m, t, total / (t * 1e3), t_old / t);
                    run_new(0);
                    check(cuCtxSynchronize(), "sync");
                    for (size_t i = 0; i < ls.size(); ++i)
                        compare(("    y" + std::to_string(i)).c_str(), *yo[i], *yn[i], size_t(m) * ls[i]->n * 4);
                }
                for (u32 S : use_m16 ? sc.S : std::vector<u32>{}) {
                    if (S > ls[0]->k / 128) continue;
                    auto run_new = [&](int it) { cand_group(E, gsym, ls, A, ynp, it, S, E.s0, E.part, E.cnt, block); };
                    float t = time_it(E, iters, run_new);
                    printf("  M=%u 후보 S=%-2u %8.2f us  %6.1f GB/s  (%.2fx)\n", m, S, t, total / (t * 1e3), t_old / t);
                    run_new(0);
                    check(cuCtxSynchronize(), "sync");
                    for (size_t i = 0; i < ls.size(); ++i)
                        compare(("    y" + std::to_string(i)).c_str(), *yo[i], *yn[i], size_t(m) * ls[i]->n * 4);
                }
                for (auto* b : yo) delete b;
                for (auto* b : yn) delete b;
            }
            for (auto* L : ls) delete L;
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "오류: %s\n", e.what());
        return 1;
    }
    check(cuDevicePrimaryCtxRelease(0), "release");
    return 0;
}
