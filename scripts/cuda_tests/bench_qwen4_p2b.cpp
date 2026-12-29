// Qwen4 FITQ2 Phase 2B 마이크로벤치(SM86 실기): 디코드 MoE(M=1/8) 기존 fitq2_q4_moe_b128 vs 후보, 비트 대조 + 시간.
// g++ -O2 -std=c++17 -I/usr/local/cuda/include bench_qwen4_p2b.cpp -lcuda -o bench_qwen4_p2b
// 실행: bench_qwen4_p2b <기준 cubin 디렉터리> <후보 cubin 디렉터리> <375|175> [풀 크기...]
// 전문가 256개(코드는 실제 매니페스트 분포 표본) 가중치를 모두 올리고, 라우팅 세트를 순환해 L2 재사용을 막는다.
#include <cuda.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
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
    Mod(const std::string& dir, const std::string& stem) {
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
static void launch(CUfunction f, u32 gx, u32 gy, u32 bx, CUstream st, A... args) {
    void* a[] = {&args...};
    check(cuLaunchKernel(f, gx, gy, 1, bx, 1, 1, 0, st, a, nullptr), "launch");
}

// 전문가 256개 한 세트(gate_up 또는 down). 테이블 배치는 ExpertSet::table과 같다.
struct Experts {
    u32 n, k, rot, route;
    std::vector<Buf*> w;
    std::vector<u32> codes;
    std::vector<size_t> bytes;
    Buf rows, osign, table;
    Experts(u32 n_, u32 k_, u32 rot_, u32 route_, const std::map<u32, double>& dist)
        : n(n_), k(k_), rot(rot_), route(route_), rows(size_t(256) * n_ * 4), osign(size_t(256) * n_ / 8 + 64),
          table(40 * 256) {
        std::vector<u32> cs;
        std::vector<double> ws;
        for (auto& kv : dist) { cs.push_back(kv.first); ws.push_back(kv.second); }
        std::discrete_distribution<int> pick(ws.begin(), ws.end());
        std::vector<uint64_t> tb(4 * 256);
        std::vector<u32> cd(256);
        std::vector<float> un(256);
        for (int e = 0; e < 256; ++e) {
            u32 c = cs[pick(rng)];
            size_t b = size_t(k / 16) * (n / 16) * words(c) * 4;
            Buf* buf = new Buf(b);
            buf->random_bits();
            w.push_back(buf);
            codes.push_back(c);
            bytes.push_back(b);
            tb[e] = buf->p;
            tb[256 + e] = rows.p + size_t(e) * n * 4;
            tb[512 + e] = osign.p + size_t(e) * n / 8;
            tb[768 + e] = 0;
            cd[e] = c;
            un[e] = std::uniform_real_distribution<float>(0.2f, 0.6f)(rng);
        }
        std::vector<unsigned char> raw(40 * 256);
        std::memcpy(raw.data(), tb.data(), 32 * 256);
        std::memcpy(raw.data() + 32 * 256, cd.data(), 4 * 256);
        std::memcpy(raw.data() + 36 * 256, un.data(), 4 * 256);
        table.put(raw.data());
        std::vector<float> rv(size_t(256) * n);
        for (auto& x : rv) x = std::uniform_real_distribution<float>(0.5f, 1.5f)(rng);
        rows.put(rv.data());
        osign.random_bits();
    }
    ~Experts() { for (auto* b : w) delete b; }
};

// 라우팅 세트 R개(토큰마다 풀 P개 중 서로 다른 8개). uids는 라우터처럼 전문가 번호 오름차순.
struct Routing {
    u32 m, R;
    Buf ids, uids, umask, nuniq;
    std::vector<u32> nu;
    std::vector<std::vector<u32>> uid_host;
    Routing(u32 m_, u32 R_, u32 pool, const std::vector<u32>* code_of = nullptr) : m(m_), R(R_), ids(size_t(R_) * 64 * 4), uids(size_t(R_) * 64 * 4),
                                         umask(size_t(R_) * 64 * 4), nuniq(size_t(R_) * 4) {
        std::vector<u32> hid(size_t(R) * 64, 0), hu(size_t(R) * 64, 256), hm(size_t(R) * 64, 0), hn(R);
        for (u32 r = 0; r < R; ++r) {
            std::vector<u32> all(256);
            for (u32 i = 0; i < 256; ++i) all[i] = i;
            std::shuffle(all.begin(), all.end(), rng);
            std::vector<u32> pl(all.begin(), all.begin() + pool);
            std::map<u32, u32> mask;
            for (u32 t = 0; t < m; ++t) {
                std::vector<u32> c = pl;
                std::shuffle(c.begin(), c.end(), rng);
                for (u32 kk = 0; kk < 8; ++kk) {
                    hid[r * 64 + t * 8 + kk] = c[kk];
                    mask[c[kk]] |= 1u << t;
                }
            }
            u32 i = 0;
            std::vector<u32> us;
            std::vector<std::pair<u32, u32>> order(mask.begin(), mask.end());
            if (code_of) std::stable_sort(order.begin(), order.end(), [&](auto& x, auto& y) { return (*code_of)[x.first] < (*code_of)[y.first]; });
            for (auto& kv : order) { hu[r * 64 + i] = kv.first; hm[r * 64 + i] = kv.second; us.push_back(kv.first); ++i; }
            hn[r] = i;
            nu.push_back(i);
            uid_host.push_back(us);
        }
        ids.put(hid.data()); uids.put(hu.data()); umask.put(hm.data()); nuniq.put(hn.data());
    }
};

struct Act {
    Buf a, sc, sum;
    Act(u32 rows, u32 k) : a(size_t(rows) * k), sc(size_t(rows) * (k / 128) * 4), sum(size_t(rows) * (k / 128) * 4) {
        std::vector<int8_t> v(size_t(rows) * k);
        for (auto& x : v) x = int8_t(int(rng() % 255) - 127);
        std::vector<float> s(size_t(rows) * (k / 128));
        std::vector<int> su(s.size());
        for (size_t i = 0; i < s.size(); ++i) {
            s[i] = std::uniform_real_distribution<float>(0.002f, 0.02f)(rng);
            int acc = 0;
            for (u32 j = 0; j < 128; ++j) acc += v[i * 128 + j];
            su[i] = acc;
        }
        a.put(v.data()); sc.put(s.data()); sum.put(su.data());
    }
};

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <base_dir> <cand_dir> <375|175> [pool...]\n", argv[0]);
        return 2;
    }
    std::string model = argv[3];
    std::vector<u32> pools;
    for (int i = 4; i < argc; ++i) pools.push_back(u32(atoi(argv[i])));
    if (pools.empty()) pools = {256, 64, 40};
    const int iters = getenv("ITERS") ? atoi(getenv("ITERS")) : 200;
    check(cuInit(0), "init");
    CUcontext ctx;
    check(cuDevicePrimaryCtxRetain(&ctx, 0), "ctx");
    check(cuCtxSetCurrent(ctx), "ctx");
    try {
        Mod base(argv[1], "fitq2_sm86"), cand(argv[2], "fitq2_sm86");
        CUstream st;
        check(cuStreamCreate(&st, CU_STREAM_NON_BLOCKING), "stream");
        CUevent e0, e1;
        check(cuEventCreate(&e0, 0), "ev");
        check(cuEventCreate(&e1, 0), "ev");
        // 실제 매니페스트 전문가 코드 분포(층 전체 합).
        std::map<u32, double> gu375 = {{9, 4316}, {10, 3576}, {8, 1632}, {7, 442}, {11, 264}, {14, 256}};
        std::map<u32, double> dn375 = {{9, 4081}, {10, 4025}, {8, 1448}, {11, 563}, {14, 256}, {7, 107}};
        std::map<u32, double> gu175 = {{4, 2812}, {5, 2590}, {3, 1889}, {6, 1800}, {2, 534}, {1, 443}, {14, 256}};
        std::map<u32, double> dn175 = {{4, 2682}, {6, 2274}, {5, 2264}, {3, 2210}, {7, 390}, {14, 256}};
        if (model == "h10") {
            // H10: 청크 프리필 그룹 MoE(c512) 기존 fitq2_pf_grouped_kernel vs 후보(CAND_PF 심볼, 없으면 기준만).
            Mod pfb(argv[1], "fitq2_prefill_sm86"), pfc(argv[2], "fitq2_prefill_sm86");
            std::map<u32, double> gu175 = {{4, 2812}, {5, 2590}, {3, 1889}, {6, 1800}, {2, 534}, {1, 443}, {14, 256}};
            std::map<u32, double> dn175 = {{4, 2682}, {6, 2274}, {5, 2264}, {3, 2210}, {7, 390}, {14, 256}};
            const u32 m = getenv("PF_M") ? u32(atoi(getenv("PF_M"))) : 512, ns = 8 * m;
            // 라우팅: 토큰마다 서로 다른 전문가 8개(균등). 정렬·작업 목록은 pf_moe_plan/scatter와 같은 규칙.
            std::vector<u32> ids(ns);
            for (u32 t = 0; t < m; ++t) {
                std::vector<u32> all(256);
                for (u32 i = 0; i < 256; ++i) all[i] = i;
                std::shuffle(all.begin(), all.end(), rng);
                for (u32 k = 0; k < 8; ++k) ids[t * 8 + k] = all[k];
            }
            std::vector<u32> cnt(256, 0), off(256, 0), sorted(ns);
            for (u32 x : ids) cnt[x]++;
            for (u32 e = 1; e < 256; ++e) off[e] = off[e - 1] + cnt[e - 1];
            std::vector<u32> cur(256, 0);
            for (u32 sl = 0; sl < ns; ++sl) sorted[off[ids[sl]] + cur[ids[sl]]++] = sl;
            std::vector<int32_t> wl;
            u32 items = 0;
            for (u32 e = 0; e < 256; ++e)
                for (u32 k = 0; k * 64 < cnt[e]; ++k) {
                    wl.insert(wl.end(), {int32_t(e), int32_t(off[e] + k * 64), int32_t(std::min(64u, cnt[e] - k * 64)), 0});
                    ++items;
                }
            Buf d_ids(ns * 4), d_sorted(ns * 4), d_off(256 * 4), d_wl(wl.size() * 4 + 16), d_cnt(16), d_exp(ns * 4);
            d_ids.put(ids.data()); d_sorted.put(sorted.data()); d_off.put(off.data()); d_wl.put(wl.data());
            check(cuMemcpyHtoD(d_cnt.p, &items, 4), "htod");
            for (int which = 0; which < 2; ++which) {
                const u32 route = which, n = route ? 2048 : 1024, k = route ? 512 : 2048, B = k / 128;
                Experts X(n, k, route ? 0 : 128, route, route ? dn175 : gu175);
                Act A(route ? ns : m, k);
                Buf meta(size_t(B) * ns * 8), y0(size_t(ns) * n * 4), y1(size_t(ns) * n * 4);
                const u32 shift = route ? 0 : 3, stride = ns;
                launch(pfb.fn("fitq2_pf_meta_kernel"), (ns + 255) / 256, B, 256, st, X.table.p, d_ids.p, d_sorted.p, A.sc.p,
                       A.sum.p, meta.p, d_exp.p, stride, shift);
                auto run = [&](Mod& md, const char* sym, u32 block, CUdeviceptr y) {
                    launch(md.fn(sym), n / 128, ns / 64 + 256, block, st, X.table.p, d_wl.p, d_cnt.p, d_sorted.p, d_off.p, A.a.p,
                           meta.p, stride, y, n, k, route);
                };
                auto timeit = [&](const std::function<void()>& f) {
                    for (int i = 0; i < 3; ++i) f();
                    check(cuStreamSynchronize(st), "sync");
                    check(cuEventRecord(e0, st), "rec");
                    for (int i = 0; i < 20; ++i) f();
                    check(cuEventRecord(e1, st), "rec");
                    check(cuEventSynchronize(e1), "sync");
                    float ms = 0;
                    check(cuEventElapsedTime(&ms, e0, e1), "el");
                    return ms * 1000.f / 20;
                };
                float tb = timeit([&] { run(pfb, "fitq2_pf_grouped_kernel", 512, y0.p); });
                const char* cs = getenv("CAND_PF");
                if (cs) {
                    const u32 cb = getenv("CAND_PF_BLOCK") ? u32(atoi(getenv("CAND_PF_BLOCK"))) : 256;
                    float tc = timeit([&] { run(pfc, cs, cb, y1.p); });
                    check(cuMemsetD8(y0.p, 0, y0.n), "ms"); check(cuMemsetD8(y1.p, 0, y1.n), "ms");
                    run(pfb, "fitq2_pf_grouped_kernel", 512, y0.p);
                    run(pfc, cs, cb, y1.p);
                    check(cuCtxSynchronize(), "sync");
                    bool same = y0.get() == y1.get();
                    printf("%s c%u 항목 %u: 기준 %8.1f us | 후보 %8.1f us (%.2fx) %s\n", route ? "down" : "gate_up", m, items, tb, tc, tb / tc,
                           same ? "비트 동일" : "비트 다름");
                } else {
                    printf("%s c%u 항목 %u: 기준 %8.1f us\n", route ? "down" : "gate_up", m, items, tb);
                }
            }
            return 0;
        }
        if (model == "hc") {
            // HC: up_mix(16 CTA) vs up_mix4(스트림 분할) 비트 대조·시간, hc_down 기준 시간. 가중치 2 MB 사본 16개 순환.
            const int NC = 16;
            std::vector<Buf*> wup, wdn;
            for (int i = 0; i < NC; ++i) {
                wup.push_back(new Buf(size_t(8192) * 256)); wup.back()->random_bits();
                wdn.push_back(new Buf(size_t(256) * 8192)); wdn.back()->random_bits();
            }
            auto randf = [&](Buf& b, float lo, float hi) {
                std::vector<float> v(b.n / 4);
                for (auto& x : v) x = std::uniform_real_distribution<float>(lo, hi)(rng);
                b.put(v.data());
            };
            Buf s_up(8192 * 4), up_os(8192 / 8), dn_os(256 / 8 + 16), up_sg(256 / 8 + 16), rot_sg(2048 / 8), rows_dn(256 * 4);
            randf(s_up, 0.5f, 1.5f); randf(rows_dn, 0.5f, 1.5f);
            up_os.random_bits(); dn_os.random_bits(); up_sg.random_bits(); rot_sg.random_bits();
            Buf lo(8 * 256 * 4), xn(8 * 8192 * 4), ws(16 * 4 * 8 * 128 * 4), cnt(64);
            randf(lo, -2.f, 2.f); randf(xn, -1.f, 1.f);
            Act ad(8, 8192);
            CUstream st2 = st;
            for (u32 m : {1u, 8u}) {
                Buf bo0(8 * 2048 * 4), bo1(8 * 2048 * 4), tp0(8 * 10240 * 4), tp1(8 * 10240 * 4), ao0(8 * 2048), ao1(8 * 2048),
                    so0(8 * 16 * 4), so1(8 * 16 * 4), su0(8 * 16 * 4), su1(8 * 16 * 4), yd0(8 * 256 * 4);
                float unit = 0.37f;
                auto um_base = [&](int it, CUdeviceptr bo, CUdeviceptr tp, CUdeviceptr ao, CUdeviceptr so, CUdeviceptr su) {
                    launch(base.fn("fitq2_hc_up_mix_quant_kernel"), 16, 1, 512, st2, wup[it % NC]->p, s_up.p, up_os.p, lo.p, dn_os.p,
                           up_sg.p, xn.p, bo, tp, rot_sg.p, ao, so, su, unit, m);
                };
                auto um_cand = [&](int it, CUdeviceptr bo, CUdeviceptr tp, CUdeviceptr ao, CUdeviceptr so, CUdeviceptr su) {
                    launch(cand.fn("fitq2_hc_up_mix4_kernel"), 16, 4, 256, st2, wup[it % NC]->p, s_up.p, up_os.p, lo.p, dn_os.p,
                           up_sg.p, xn.p, bo, tp, rot_sg.p, ao, so, su, unit, m, ws.p, cnt.p);
                };
                auto timeit = [&](const std::function<void(int)>& f) {
                    for (int i = 0; i < 10; ++i) f(i);
                    check(cuStreamSynchronize(st), "sync");
                    check(cuEventRecord(e0, st), "rec");
                    for (int i = 0; i < iters; ++i) f(i);
                    check(cuEventRecord(e1, st), "rec");
                    check(cuEventSynchronize(e1), "sync");
                    float ms = 0;
                    check(cuEventElapsedTime(&ms, e0, e1), "el");
                    return ms * 1000.f / iters;
                };
                auto same = [&](const Buf& a, const Buf& b) {
                    auto x = a.get(), y = b.get();
                    return x == y;
                };
                float tb = timeit([&](int i) { um_base(i, bo0.p, tp0.p, ao0.p, so0.p, su0.p); });
                float tc = timeit([&](int i) { um_cand(i, bo1.p, tp1.p, ao1.p, so1.p, su1.p); });
                for (Buf* b : {&bo0, &bo1, &tp0, &tp1, &ao0, &ao1, &so0, &so1, &su0, &su1}) check(cuMemsetD8(b->p, 0, b->n), "ms");
                um_base(3, bo0.p, tp0.p, ao0.p, so0.p, su0.p);
                um_cand(3, bo1.p, tp1.p, ao1.p, so1.p, su1.p);
                check(cuCtxSynchronize(), "sync");
                bool ok = same(bo0, bo1) && same(tp0, tp1) && same(ao0, ao1) && same(so0, so1) && same(su0, su1);
                printf("up_mix  M=%u 기준 %7.2f us | 후보(up_mix4) %7.2f us (%.2fx)  %s\n", m, tb, tc, tb / tc, ok ? "비트 동일" : "비트 다름");
                launch(base.fn("fitq2_q4_hc_down_kernel"), 256, 1, 256, st2, wdn[0]->p, rows_dn.p, ad.a.p, ad.sc.p, yd0.p, unit, m);
                float hb = timeit([&](int i) {
                    launch(base.fn("fitq2_q4_hc_down_kernel"), 256, 1, 256, st2, wdn[i % NC]->p, rows_dn.p, ad.a.p, ad.sc.p, yd0.p, unit, m);
                });
                printf("hc_down M=%u 기준 %7.2f us\n", m, hb);
            }
            for (auto* b : wup) delete b;
            for (auto* b : wdn) delete b;
            return 0;
        }
        const bool m375 = model == "375";
        Experts gu(1024, 2048, 128, 0, m375 ? gu375 : gu175), dn(2048, 512, 0, 1, m375 ? dn375 : dn175);
        Act xa(8, 2048), xd(64, 512);
        for (Experts* X : {&gu, &dn}) {
            const char* tag = X->route ? "down" : "gate_up";
            for (u32 m : {1u, 8u}) {
                for (u32 pool : pools) {
                    if (m == 1 && pool != pools[0]) continue;
                    Routing R(m, 48, pool, getenv("SORT") ? &X->codes : nullptr);
                    double nu = 0, mb = 0;
                    for (u32 r = 0; r < R.R; ++r) {
                        nu += R.nu[r];
                        for (u32 e : R.uid_host[r]) mb += X->bytes[e];
                    }
                    nu /= R.R; mb /= R.R;
                    Act& A = X->route ? xd : xa;
                    u32 maxe = std::min<u32>(64, 8 * m), n = X->n, k = X->k, E = 256, ro = X->rot, rt = X->route;
                    Buf y0(size_t(64) * n * 4), y1(size_t(64) * n * 4);
                    auto off = [&](const Buf& b, int r) { return b.p + size_t(r) * 64 * 4; };
                    auto run_base = [&](int it, CUdeviceptr y) {
                        int r = it % R.R;
                        launch(base.fn("fitq2_q4_moe_b128_kernel"), n / 128, maxe, 512, st, X->table.p, off(R.ids, r),
                               off(R.uids, r), off(R.umask, r), R.nuniq.p + size_t(r) * 4, A.a.p, A.sc.p, A.sum.p, y, n, k, E, ro, rt);
                    };
                    std::function<void(int, CUdeviceptr)> run_cand = [&](int it, CUdeviceptr y) {
                        int r = it % R.R;
                        const bool w8 = (ro == 128 && !getenv("GU2")) || getenv("DOWN8");
                        const u32 ro_c = getenv("GU2") ? 0 : ro;  // 시간 실험: gate_up 역회전을 미룬 2워프 판
                        launch(cand.fn(w8 ? "fitq2_q4d_moe8_kernel" : "fitq2_q4d_moe2_kernel"), n / (w8 ? 128 : 32), maxe,
                               w8 ? 256 : 64, st, X->table.p, off(R.ids, r), off(R.uids, r), off(R.umask, r),
                               R.nuniq.p + size_t(r) * 4, A.a.p, A.sc.p, A.sum.p, y, n, k, E, ro_c, rt);
                    };
                    auto timeit = [&](const std::function<void(int, CUdeviceptr)>& f, CUdeviceptr y) {
                        for (int i = 0; i < 10; ++i) f(i, y);
                        check(cuStreamSynchronize(st), "sync");
                        check(cuEventRecord(e0, st), "rec");
                        for (int i = 0; i < iters; ++i) f(i, y);
                        check(cuEventRecord(e1, st), "rec");
                        check(cuEventSynchronize(e1), "sync");
                        float ms = 0;
                        check(cuEventElapsedTime(&ms, e0, e1), "el");
                        return ms * 1000.f / iters;
                    };
                    float tb = timeit(run_base, y0.p), tc = timeit(run_cand, y1.p);
                    // 비트 대조: 같은 라우팅 세트 3개를 두 커널로 한 번씩 실행해 출력 버퍼 전체를 비교한다.
                    size_t diff = 0;
                    for (int r = 0; r < 3; ++r) {
                        check(cuMemsetD8(y0.p, 0, y0.n), "ms");
                        check(cuMemsetD8(y1.p, 0, y1.n), "ms");
                        run_base(r, y0.p);
                        run_cand(r, y1.p);
                        check(cuCtxSynchronize(), "sync");
                        auto a = y0.get(), b = y1.get();
                        for (size_t i = 0; i < a.size(); i += 4) diff += std::memcmp(&a[i], &b[i], 4) != 0;
                    }
                    printf("%-7s M=%u 풀=%3u 고유 %5.1f (%.2f MB)  기준 %7.2f us %6.1f GB/s | 후보 %7.2f us %6.1f GB/s (%.2fx)  %s\n",
                           tag, m, pool, nu, mb / 1e6, tb, mb / (tb * 1e3), tc, mb / (tc * 1e3), tb / tc,
                           diff ? ("비트 다름 " + std::to_string(diff)).c_str() : "비트 동일");
                }
            }
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "오류: %s\n", e.what());
        return 1;
    }
    check(cuDevicePrimaryCtxRelease(0), "release");
    return 0;
}
