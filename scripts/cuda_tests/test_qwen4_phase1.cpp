// SM86 실기 비트 비교. g++ -std=c++17 -I/usr/local/cuda/include test_qwen4_phase1.cpp -lcuda
// 실행 인자: 기준 cubin 디렉터리, 후보 cubin 디렉터리. 외부 GPU 잠금 아래에서 한 번 실행한다.
#include <cuda.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static void check(CUresult rc) {
    if (rc == CUDA_SUCCESS) return;
    const char* msg = nullptr;
    cuGetErrorString(rc, &msg);
    throw std::runtime_error(msg ? msg : "CUDA 오류");
}
static std::mt19937 rng(20261229);
struct Buf {
    CUdeviceptr p;
    size_t n;
    explicit Buf(size_t bytes): n(bytes) {
        check(cuMemAlloc(&p,n));
        check(cuMemsetD8(p,0,n));
    }
    Buf(const Buf&) = delete;
    ~Buf() { cuMemFree(p); }
    void put(const void* data) { check(cuMemcpyHtoD(p,data,n)); }
    void random_bits() {
        std::vector<uint32_t> v((n+3)/4);
        for (auto& x:v) x = rng();
        put(v.data());
    }
    void fill(bool bf16=false) {
        std::vector<float> vals(n/(bf16 ? 2 : 4));
        for (auto& x:vals) x = std::uniform_real_distribution<float>(-1,1)(rng);
        if (!bf16) return put(vals.data());
        std::vector<uint16_t> w(vals.size());
        for (size_t i=0;i<w.size();i++) std::memcpy(&w[i],(char*)&vals[i]+2,2);
        put(w.data());
    }
    void same(const char* name,const Buf& other) const {
        std::vector<unsigned char> a(n),b(n);
        check(cuMemcpyDtoH(a.data(),p,n));
        check(cuMemcpyDtoH(b.data(),other.p,n));
        if (a!=b) throw std::runtime_error(std::string(name)+" 불일치 바이트 위치 "+
            std::to_string(std::mismatch(a.begin(),a.end(),b.begin()).first-a.begin()));
        printf("%s %zu B 동일\n",name,n);
    }
};
struct Mod {
    CUmodule mod;
    Mod(const std::string& dir,const char* stem) {
        check(cuModuleLoad(&mod,(dir+"/"+stem+"_sm86.cubin").c_str()));
    }
    ~Mod() { cuModuleUnload(mod); }
    template<class... Args>
    void run(const char* name,int x,int y,int threads,Args... args) {
        CUfunction f;
        check(cuModuleGetFunction(&f,mod,name));
        void* a[] = {&args...};
        check(cuLaunchKernel(f,x,y,1,threads,1,1,0,nullptr,a,nullptr));
    }
};
static void compare(const char* base,const char* candidate) {
    Mod pf(base,"qwen4_prefill"), old(base,"fitq2"), fused(candidate,"fitq2_prefill");
    Mod lay(base,"qwen4_layers"), rec(candidate,"qwen4_layers");
    for (int m:{1,8}) {
        printf("M=%d\n",m);
        int n=m*4096;
        Buf o(n*4),z(n*4),norm(256),sign(512),g(n*4),a(n),s(n/32),u(n/32),a2(n),s2(n/32),u2(n/32);
        o.fill(); z.fill(); norm.fill(true); sign.random_bits();
        pf.run("pf_gdn_gate",32,m,128,o.p,z.p,norm.p,g.p);
        old.run("fitq2_rht_quant_a8_b128_f32_kernel",32,m,32,g.p,sign.p,a.p,s.p,u.p,4096,128);
        fused.run("fitq2_pf_gdn_gate_quant_kernel",32,m,32,o.p,z.p,norm.p,sign.p,a2.p,s2.p,u2.p);
        a.same("H2 A8",a2); s.same("H2 스케일",s2); u.same("H2 합",u2);
    }
    Buf st(32*16384*4),st2(st.n),cache(32*258*4),meta(12),q(4096*4),o(4096*4),o2(o.n);
    st.fill(); cache.fill(); q.fill();
    check(cuMemcpyDtoD(st2.p,st.p,st.n));
    int values[]={0,1,1};
    meta.put(values);
    lay.run("qwen4_gdn_verify_rec_f32",32,8,32,st.p,q.p,cache.p,o.p,1);
    lay.run("qwen4_gdn_replay_f32",32,1,256,st.p,cache.p,meta.p);
    rec.run("qwen4_gdn_ar_rec_commit_f32",32,8,32,st2.p,q.p,cache.p,o2.p,1);
    st.same("H5 상태",st2); o.same("H5 출력",o2);
}
int main(int argc,char** argv) {
    if (argc!=3) return 2;
    check(cuInit(0));
    CUcontext ctx;
    check(cuDevicePrimaryCtxRetain(&ctx,0));
    check(cuCtxSetCurrent(ctx));
    try { compare(argv[1],argv[2]); }
    catch (const std::exception& e) { fprintf(stderr,"%s\n",e.what()); return 1; }
    check(cuDevicePrimaryCtxRelease(0));
    return 0;
}
