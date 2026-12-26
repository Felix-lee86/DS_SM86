// 실행은 GPU0 잠금 안에서만 수행. 감사한 cubin 자체를 드라이버로 로드한다.
// nvcc -O3 -arch=sm_86 -cubin -Xptxas=-v kernels/sm86/fitq2_sm86.cu -o fitq2_sm86.cubin
// nvcc -O3 -arch=sm_86 scripts/cuda_tests/test_fitq2_sm86.cu -lcuda -o test_fitq2
// flock /tmp/gpu3090.lock env CUDA_VISIBLE_DEVICES=0 ./test_fitq2 [--bench]
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <vector>
#include <random>
#include <numeric>
#include <memory>

// 아래 CPU 참조는 check_spec_20.py의 C99_DECODER 발췌. GPU 구현과 상수·로직을 공유하지 않는다.
// Copyright 2026 Morrowmake
// SPDX-License-Identifier: Apache-2.0
#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const uint32_t K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
static const uint32_t K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

typedef struct {
  const char *name;
  int mode_id; /* 1=Q2, 2=Q3, 3=Q4, 16=U4_V8, 17=V16_TERN, 19=V16_LIN */
  int V;
  int L;
  int kS_c;
  int f_bits;
  int sc;
  int delta;
  int W;
  float centre;
  uint32_t unit_u32;
} fq2_code;

static const fq2_code FQ2_CODES[] = {
  { "fq0p5",  19, 16, 32,  8, 0, 1, 0,  4,   1.5f, 0x3F40BFF2u },
  { "fq0p75", 17, 16, 32, 12, 0, 1, 0,  6,   1.0f, 0x3FA43882u },
  { "fq1",    16,  8, 32,  8, 0, 1, 0,  8,   7.5f, 0x3E56958Au },
  { "fq1p25",  1,  8, 32, 10, 0, 1, 0, 10,  15.0f, 0x3E18AD25u },
  { "fq1p5",   1,  8, 32, 12, 0, 1, 0, 12,  15.0f, 0x3E19EED5u },
  { "fq1p75",  1,  4, 32,  7, 0, 1, 0, 14,  15.0f, 0x3E24ED9Bu },
  { "fq2",     2,  4, 32,  8, 0, 1, 0, 16,  22.5f, 0x3E004030u },
  { "fq2p5",   2,  4, 32, 10, 0, 1, 0, 20,  22.5f, 0x3E05617Au },
  { "fq3",     1,  4, 32,  8, 1, 1, 8, 24,  19.0f, 0x3E18A01Cu },
  { "fq3p5",   1,  4, 24,  6, 2, 1, 4, 28,  21.0f, 0x3E14F4B8u },
  { "fq4",     2,  4, 32,  8, 2, 1, 4, 32,  28.5f, 0x3DF62ACFu },
  { "fq4p5",   2,  4, 32, 10, 2, 1, 4, 36,  28.5f, 0x3DFCE181u },
  { "fq5",     2,  4, 32,  8, 3, 4, 7, 40, 114.5f, 0x3D073D59u },
  { "fq5p5",   2,  4, 24,  6, 4, 3, 4, 44,  97.5f, 0x3D1DDC2Bu },
  { "fq6",     3,  4, 32,  8, 4, 3, 4, 48, 120.0f, 0x3D116618u },
};

static float u32_to_f32(uint32_t b) {
  float f;
  memcpy(&f, &b, 4);
  return f;
}

static uint32_t f32_to_u32(float f) {
  uint32_t b;
  memcpy(&b, &f, 4);
  return b;
}

static void ring_word_counts(const fq2_code *c, int n_steps, int *w_c, int *w_f) {
  *w_c = (n_steps * c->kS_c + 31) / 32;
  if (c->f_bits == 0) *w_f = 0;
  else if (c->f_bits == 1) *w_f = (n_steps + 7) / 8;
  else if (c->f_bits == 2) *w_f = n_steps / 4;
  else if (c->f_bits == 3) *w_f = (3 * n_steps + 7) / 8;
  else *w_f = n_steps / 2;
}

static int get_bit_msb(const uint32_t *w, int bit_pos) {
  return (int)((w[bit_pos >> 5] >> (31 - (bit_pos & 31))) & 1u);
}

static void decode_ring_v2(const fq2_code *c, const uint32_t *w, int ring_vals, uint8_t *out_q) {
  int n_steps = ring_vals / c->V;
  int wc = 0, wf = 0;
  ring_word_counts(c, n_steps, &wc, &wf);
  int B = n_steps * c->kS_c;

  uint32_t fw[64];
  memset(fw, 0, sizeof(fw));
  if (c->f_bits > 0) {
    const uint32_t *pw = w + wc;
    if (c->f_bits == 1) {
      int ng = n_steps / 8, rem = n_steps % 8;
      for (int g = 0; g < ng; g++) {
        uint32_t u = pw[g];
        for (int s = 0; s < 8; s++) fw[8 * g + s] = (u >> s) & 0x01010101u;
      }
      if (rem == 4) {
        uint32_t u = pw[ng];
        for (int s = 0; s < 4; s++) fw[8 * ng + s] = (u >> s) & 0x01010101u;
      }
    } else if (c->f_bits == 2) {
      for (int g = 0; g < n_steps / 4; g++) {
        uint32_t u = pw[g];
        for (int s = 0; s < 4; s++) fw[4 * g + s] = (u >> (2 * s)) & 0x03030303u;
      }
    } else if (c->f_bits == 3) {
      int ng = n_steps / 8, rem = n_steps % 8;
      for (int g = 0; g < ng; g++) {
        uint32_t u0 = pw[3 * g + 0], u1 = pw[3 * g + 1], u2 = pw[3 * g + 2];
        fw[8 * g + 0] = u0 & 0x07070707u;
        fw[8 * g + 1] = (u0 >> 3) & 0x07070707u;
        fw[8 * g + 2] = u1 & 0x07070707u;
        fw[8 * g + 3] = (u1 >> 3) & 0x07070707u;
        fw[8 * g + 4] = u2 & 0x07070707u;
        fw[8 * g + 5] = (u2 >> 3) & 0x07070707u;
        fw[8 * g + 6] = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
        fw[8 * g + 7] = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
      }
      if (rem == 4) {
        uint32_t u0 = pw[3 * ng + 0], u1 = pw[3 * ng + 1];
        fw[8 * ng + 0] = u0 & 0x07070707u;
        fw[8 * ng + 1] = (u0 >> 3) & 0x07070707u;
        fw[8 * ng + 2] = u1 & 0x07070707u;
        fw[8 * ng + 3] = (u1 >> 3) & 0x07070707u;
      }
    } else if (c->f_bits == 4) {
      for (int g = 0; g < n_steps / 2; g++) {
        uint32_t u = pw[g];
        fw[2 * g + 0] = u & 0x0F0F0F0Fu;
        fw[2 * g + 1] = (u >> 4) & 0x0F0F0F0Fu;
      }
    }
  }

  for (int t = 0; t < n_steps; t++) {
    int end_bit = (t + 1) * c->kS_c;
    uint32_t st = 0;
    for (int i = 0; i < c->L; i++) {
      int pos = (end_bit - c->L + i) % B;
      if (pos < 0) pos += B;
      st = (st << 1) | (uint32_t)get_bit_msb(w, pos);
    }
    int ph = t & 3;
    uint32_t A = st * K0[ph];
    uint32_t Bw = st * K1[ph];
    int nq = c->V / 4;
    for (int q = 0; q < nq; q++) {
      uint32_t cw = 0;
      if (c->mode_id == 1) {
        uint32_t X = (q == 0) ? A : Bw;
        cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
      } else if (c->mode_id == 2) {
        cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
      } else if (c->mode_id == 3) {
        cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
      } else if (c->mode_id == 16) {
        cw = (q == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
      } else if (c->mode_id == 17) {
        uint32_t S = A - ((A >> 1) & 0x55555555u);
        cw = (S >> (2 * q)) & 0x03030303u;
      } else if (c->mode_id == 19) {
        cw = (A >> (2 * q)) & 0x03030303u;
      }
      for (int e = 0; e < 4; e++) {
        int v = 4 * q + e;
        uint32_t cv = (cw >> (8 * e)) & 0xFFu;
        uint32_t fv = (c->f_bits > 0 && v < 4) ? ((fw[t] >> (8 * v)) & 0xFFu) : 0u;
        out_q[t * c->V + v] = (uint8_t)((uint32_t)c->sc * cv + (uint32_t)c->delta * fv);
      }
    }
  }
}

static void quantize_a8_block128(const float *x, int n, int8_t *a_out, float *scale_out) {
  fesetround(FE_TONEAREST);
  for (int b0 = 0; b0 < n; b0 += 128) {
    float amax = 0.0f;
    for (int i = 0; i < 128; i++) {
      float v = fabsf(x[b0 + i]);
      if (v > amax) amax = v;
    }
    if (amax < 1e-8f) amax = 1e-8f;
    float s_inv = 127.0f / amax;
    scale_out[b0 / 128] = amax / 127.0f;
    for (int i = 0; i < 128; i++) {
      float r = nearbyintf(x[b0 + i] * s_inv);
      if (r < -127.0f) r = -127.0f;
      if (r > 127.0f) r = 127.0f;
      a_out[b0 + i] = (int8_t)((int)r);
    }
  }
}

using u32 = uint32_t;
using std::vector;
static std::mt19937 rng(20261226);
static CUmodule module;

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "검증 실패 %d행 %s\n", __LINE__, #expr); exit(1); } } while (0)
#define CUDA(expr) do { cudaError_t err = (expr); if (err != cudaSuccess) { \
    fprintf(stderr, "CUDA %d행 %s\n", __LINE__, cudaGetErrorString(err)); exit(1); } } while (0)

template<class T> struct Buffer {
    T* p;
    explicit Buffer(size_t n) { CUDA(cudaMalloc(&p,n*sizeof(T))); }
    explicit Buffer(const vector<T>& v) : Buffer(v.size()) {
        CUDA(cudaMemcpy(p,v.data(),sizeof(T)*v.size(),cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { CUDA(cudaFree(p)); }
    vector<T> get(size_t n) {
        vector<T> v(n);
        CUDA(cudaMemcpy(v.data(),p,sizeof(T)*n,cudaMemcpyDeviceToHost));
        return v;
    }
};

struct Kernel {
    CUfunction fn;
    explicit Kernel(const char* name) { CHECK(cuModuleGetFunction(&fn,module,name)==CUDA_SUCCESS); }
    template<class... T> void operator()(dim3 grid, u32 block, u32 smem, T... args) const {
        void* params[] = {static_cast<void*>(&args)...};
        CHECK(cuLaunchKernel(fn,grid.x,grid.y,grid.z,block,1,1,smem,nullptr,params,nullptr)==CUDA_SUCCESS);
    }
};

template<class T> void hadamard(T* x, int n) {
    for (int d=1; d<n; d*=2)
        for (int i=0; i<n; i+=2*d)
            for (int j=i; j<i+d; ++j) {
                T a=x[j], b=x[j+d];
                x[j]=a+b; x[j+d]=a-b;
            }
    T norm=T(1.0/sqrt(double(n)));
    for (int i=0; i<n; ++i) x[i]*=norm;
}

static void test_quant(int rot, bool bf16, bool with_signs) {
    const int K=rot==1 ? 256 : 2*rot, M=rot==1 ? 1 : 2;
    vector<float> x(M*K);
    vector<u32> bits(K/32);
    for (auto& b:bits) b=rng();
    if (rot==1) {
        const float tie[]={127.f,0.5f,1.5f,2.5f,-0.5f,-1.5f,-2.5f,-127.f};
        std::copy(tie,tie+8,x.begin());
        for (int i=8; i<128; ++i) x[i]=float(sin(i*1.3)*37.25);
    } else {
        for (float& v:x) v=float(int(rng()%20001)-10000)/777.f;
    }
    vector<__nv_bfloat16> xb(x.begin(),x.end());
    if (bf16) for (size_t i=0; i<x.size(); ++i) x[i]=float(xb[i]);
    Buffer<float> dx(x), scale(M*K/128);
    Buffer<__nv_bfloat16> db(xb);
    Buffer<u32> signs(bits);
    Buffer<int8_t> a(M*K);
    Buffer<int> sum(M*K/128);
    Kernel run(bf16 ? "fitq2_rht_quant_a8_b128_bf16_kernel" : "fitq2_rht_quant_a8_b128_f32_kernel");
    run(dim3(K/std::max(rot,128),M),rot<=128 ? 32 : 256,rot<=128 ? 0 : 4*rot,
        bf16 ? (void*)db.p : (void*)dx.p,with_signs ? signs.p : nullptr,a.p,scale.p,sum.p,K,rot);
    if (with_signs) for (int i=0; i<M*K; ++i)
        if ((bits[(i%K)/32]>>(i%32)) & 1) x[i]=-x[i];
    if (rot>1) for (int i=0; i<M*K; i+=rot) hadamard(x.data()+i,rot);
    vector<int8_t> ref(M*K);
    vector<float> s(M*K/128);
    quantize_a8_block128(x.data(),M*K,ref.data(),s.data());
    auto qa=a.get(M*K);
    auto qs=scale.get(s.size());
    auto qsum=sum.get(s.size());
    CHECK(qa==ref);
    for (int b=0; b<M*K/128; ++b) {
        CHECK(f32_to_u32(s[b])==f32_to_u32(qs[b]));
        CHECK(qsum[b]==std::accumulate(ref.begin()+128*b,ref.begin()+128*(b+1),0));
    }
    printf("A8 %s rot=%d 부호=%d 바이트·스케일·합 일치\n",bf16?"BF16":"FP32",rot,int(with_signs));
}

struct Weights {
    int id,N,K;
    float unit;
    vector<u32> data,sign;
    vector<int8_t> q;
    vector<float> row;
    Buffer<u32> streams,signs;
    Buffer<float> rows;
    Weights(int c,int n,int k) : id(c),N(n),K(k),
        unit(c==15 ? 1.f : u32_to_f32(FQ2_CODES[c].unit_u32)),
        data(size_t(n)*k/256*(c==15 ? 64 : FQ2_CODES[c].W)),sign((n+31)/32),q(n*k),row(n),
        streams(data.size()),signs(sign.size()),rows(n) {
        for (auto& v:data) v=rng();
        for (auto& v:sign) v=rng();
        for (float& v:row) v=(0.01f+float(rng()%1000)*0.00001f)/(id==15 ? 64.f : 1.f);
        CUDA(cudaMemcpy(streams.p,data.data(),4*data.size(),cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(signs.p,sign.data(),4*sign.size(),cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(rows.p,row.data(),4*n,cudaMemcpyHostToDevice));
        if (c==15) {
            for (int i=0; i<n*k; ++i) q[i]=int(reinterpret_cast<uint8_t*>(data.data())[i])-128;
        } else {
            for (int kb=0; kb<k/16; ++kb) for (int nb=0; nb<n/16; ++nb) {
                uint8_t tile[256];
                const fq2_code& code=FQ2_CODES[c];
                decode_ring_v2(&code,data.data()+(kb*(n/16)+nb)*code.W,256,tile);
                for (int i=0; i<256; ++i)
                    q[(16*nb+i/16)*k+16*kb+i%16]=int(tile[i])-(c>=12 ? 128 : 0);
            }
        }
    }
    const char* name() const { return id==15 ? "plain8" : FQ2_CODES[id].name; }
};

struct Inputs {
    vector<int8_t> a;
    vector<float> scale;
    vector<int> sum;
    Buffer<int8_t> da;
    Buffer<float> ds;
    Buffer<int> dsum;
    Inputs(int m, int k) : a(m*k),scale(m*k/128),sum(scale.size()),da(a.size()),ds(scale.size()),dsum(sum.size()) {
        vector<float> x(m*k);
        for (int i=0; i<m*k; ++i) x[i]=float(int(rng()%2001)-900)*(1+(i/128)%5)*0.0002f;
        quantize_a8_block128(x.data(),m*k,a.data(),scale.data());
        for (int i=0; i<m*k; ++i) sum[i/128]+=a[i];
        CUDA(cudaMemcpy(da.p,a.data(),a.size(),cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(ds.p,scale.data(),4*scale.size(),cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(dsum.p,sum.data(),4*sum.size(),cudaMemcpyHostToDevice));
    }
};

// 기준 내적은 unsigned q에서 직접 centre를 빼며 GPU의 중심값 보정 공식을 쓰지 않는다.
static void reference(const Weights& w, const Inputs& x, int m, int rot, double* y,
                      int* partial=nullptr, int M=1) {
    int K=w.K,N=w.N;
    double centre=w.id==15 ? 128. : FQ2_CODES[w.id].centre;
    for (int r=0; r<N; ++r) {
        double z=0;
        for (int b=0; b<K/128; ++b) {
            int dot=0;
            double corrected=0;
            for (int k=b*128; k<(b+1)*128; ++k) {
                int a=x.a[m*K+k], q=w.q[r*K+k];
                dot+=a*q;
                corrected+=a*(double(q)+(w.id>=12 ? 128 : 0)-centre);
            }
            if (partial) partial[(b*M+m)*N+r]=dot;
            z+=double(x.scale[m*(K/128)+b])*corrected;
        }
        y[r]=z*w.row[r]*w.unit;
    }
    if (rot>1) {
        for (int i=0; i<N; i+=rot) hadamard(y+i,rot);
        for (int i=0; i<N; ++i) if ((w.sign[i/32]>>(i%32))&1) y[i]=-y[i];
    }
}

struct Error {
    double abs_max=0,rel_max=0;
    void check(const vector<float>& got, const vector<double>& ref) {
        double diff=0,peak=0;
        for (size_t i=0; i<ref.size(); ++i) {
            CHECK(std::isfinite(got[i]));
            diff=std::max(diff,fabs(got[i]-ref[i]));
            peak=std::max(peak,fabs(ref[i]));
        }
        abs_max=std::max(abs_max,diff);
        rel_max=std::max(rel_max,diff/peak); // 무한 노름 상대 오차
        if (diff>=1e-4 || diff>=1e-5*peak)
            fprintf(stderr,"최대 절대 오차 %.9g 상대 오차 %.9g\n",diff,diff/peak);
        CHECK(diff<1e-4 && diff<1e-5*peak);
    }
};

static void test_dense(int id, int N=256, int K=1536) {
    Weights w(id,N,K);
    Inputs x(16,K);
    Buffer<int8_t> q(N*K);
    Kernel unpack("fitq2_unpack_s8_kernel"),gemv("fitq2_gemv_f32_kernel"),
           mma("fitq2_mma_s8_b128_kernel"),epi("fitq2_b128_epilogue_f32_kernel");
    unpack(dim3((N+63)/64,(K+31)/32),128,0,w.streams.p,q.p,N,K,id);
    auto bytes=q.get(N*K);
    if (bytes!=w.q) {
        int i=int(std::mismatch(bytes.begin(),bytes.end(),w.q.begin()).first-bytes.begin());
        fprintf(stderr,"%s 언팩 위치=%d 실제=%d 기대=%d\n",w.name(),i,int(bytes[i]),int(w.q[i]));
        exit(1);
    }
    Error g,h,e;
    for (int M:{1,8,13,16}) for (int rot:{1,128}) {
        if (N%rot) continue;
        Buffer<float> y(M*N);
        vector<double> ref(M*N);
        vector<int> dots(M*N*(K/128));
        for (int m=0; m<M; ++m) reference(w,x,m,rot,ref.data()+m*N,dots.data(),M);
        Buffer<int> partial(dots);
        int span=rot==1 ? 16 : 128;
        u32* signs=rot==1 ? nullptr : w.signs.p;
        CUDA(cudaMemset(y.p,0xff,4*M*N));
        gemv(dim3(N/span,M),rot==1 && M<=8 ? 512 : span*8,0,w.streams.p,w.rows.p,signs,x.da.p,x.ds.p,x.dsum.p,
             y.p,N,K,M,id,w.unit,rot);
        g.check(y.get(M*N),ref);
        CUDA(cudaMemset(y.p,0xff,4*M*N));
        mma(dim3(N/span,(M+7)/8),256,0,w.streams.p,w.rows.p,signs,x.da.p,x.ds.p,x.dsum.p,
            y.p,N,K,M,id,w.unit,rot);
        h.check(y.get(M*N),ref);
        CUDA(cudaMemset(y.p,0xff,4*M*N));
        epi(dim3((N+127)/128,M),128,0,partial.p,w.rows.p,signs,x.ds.p,x.dsum.p,y.p,N,K,M,id,w.unit,rot);
        e.check(y.get(M*N),ref);
    }
    printf("%-7s 언팩 불일치 0/%d  GEMV %.4g/%.4g  MMA %.4g/%.4g  후처리 %.4g/%.4g\n",
           w.name(),N*K,g.abs_max,g.rel_max,h.abs_max,h.rel_max,e.abs_max,e.rel_max);
}

static void test_moe() {
    const int N=256,K=512,E=256,top=8;
    vector<uint64_t> table(5*E);
    vector<std::unique_ptr<Weights>> weights;
    vector<u32> ids(8*top);
    // 서로 이웃하지 않는 전문가 8개. 경로마다 순서를 바꿔 토큰/전문가 축 교환도 검출한다.
    for (int j=0; j<top; ++j) {
        weights.emplace_back(new Weights(j+1,N,K));
        const auto& w=*weights.back();
        int e=255-35*j;
        table[e]=uint64_t(w.streams.p);
        table[E+e]=uint64_t(w.rows.p);
        table[2*E+e]=uint64_t(w.signs.p);
        u32 id=w.id;
        memcpy((char*)table.data()+32*E+4*e,&id,4);
        memcpy((char*)table.data()+36*E+4*e,&w.unit,4);
        for (int m=0; m<8; ++m) ids[m*top+((j+m)%top)]=e;
    }
    Buffer<uint64_t> soa(table);
    Buffer<u32> dids(ids);
    Inputs x(8*top,K);
    Kernel run("fitq2_moe_gemv_f32_kernel");
    for (int M:{1,8}) {
        Error err;
        for (int rot:{1,128}) for (int separate:{0,1}) {
            vector<double> ref(M*top*N);
            for (int i=0; i<M*top; ++i)
                reference(*weights[(255-ids[i])/35],x,separate ? i : i/top,rot,ref.data()+i*N);
            Buffer<float> y(ref.size());
            CUDA(cudaMemset(y.p,0xff,4*ref.size()));
            int span=rot==1 ? 16 : 128;
            run(dim3(N/span,top,M),rot==1 && separate ? 512 : span*8,0,soa.p,dids.p,x.da.p,x.ds.p,x.dsum.p,y.p,
                N,K,M,E,top,rot,separate);
            err.check(y.get(ref.size()),ref);
        }
        printf("MoE E=%d top=%d M=%d 최대 절대/상대 %.5g/%.5g\n",E,top,M,err.abs_max,err.rel_max);
    }
}

// 준비 실행 후 50회씩 5묶음의 중앙값. 전송과 CPU 참조 계산은 이벤트 구간에서 제외.
template<class F> static double measure(F run) {
    cudaEvent_t begin,end;
    CUDA(cudaEventCreate(&begin));
    CUDA(cudaEventCreate(&end));
    for (int i=0;i<10;++i) run();
    double us[5];
    for (double& value:us) {
        CUDA(cudaEventRecord(begin));
        for (int i=0;i<50;++i) run();
        CUDA(cudaEventRecord(end));
        CUDA(cudaEventSynchronize(end));
        float ms;
        CUDA(cudaEventElapsedTime(&ms,begin,end));
        value=ms*1000./50;
    }
    CUDA(cudaEventDestroy(begin));
    CUDA(cudaEventDestroy(end));
    std::sort(us,us+5);
    return us[2];
}

static void bench(int N,int K,int id) {
    Kernel gemv("fitq2_gemv_f32_kernel"),mma("fitq2_mma_s8_b128_kernel"),unpack("fitq2_unpack_s8_kernel");
    const fq2_code& c=FQ2_CODES[id];
    vector<u32> data(size_t(N)*K/256*c.W);
    for (auto& word:data) word=rng();
    Buffer<u32> streams(data);
    Buffer<float> rows(vector<float>(N,0.01f)),y(N*8);
    Buffer<int8_t> q(N*K);
    Inputs x(8,K);
    float unit=u32_to_f32(c.unit_u32);
    const u32* signs=nullptr;
    double g=measure([&]{
        gemv(dim3(N/16,1),512,0,streams.p,rows.p,signs,x.da.p,x.ds.p,x.dsum.p,y.p,N,K,1,id,unit,1);
    });
    double h=measure([&]{
        mma(dim3(N/16,1),256,0,streams.p,rows.p,signs,x.da.p,x.ds.p,x.dsum.p,y.p,N,K,8,id,unit,1);
    });
    double u=measure([&]{ unpack(dim3((N+63)/64,(K+31)/32),128,0,streams.p,q.p,N,K,id); });
    double kb=data.size()*4./1000.;
    printf("%4d %4d %-6s %8.2f %7.2f %8.2f %7.2f %8.2f %7.2f\n",
           N,K,c.name,g,kb/g,h,kb/h,u,(kb+double(N)*K/1000.)/u);
}

int main(int argc,char** argv) {
    CHECK(getenv("CUDA_VISIBLE_DEVICES") && !strcmp(getenv("CUDA_VISIBLE_DEVICES"),"0"));
    CUDA(cudaSetDevice(0));
    CUDA(cudaFree(nullptr));
    CHECK(cuModuleLoad(&module,"fitq2_sm86.cubin")==CUDA_SUCCESS);
    if (argc==2 && !strcmp(argv[1],"--bench")) {
        puts("N K 코드 GEMV(µs GB/s) MMA(µs GB/s) 언팩(µs GB/s), 회전 없음, 가중치 바이트 기준(언팩은 출력 포함)");
        for (int k:{2048,512,6656}) for (int id:{4,6,8,10,14}) bench(k==6656 ? 6656 : 2048,k,id);
    } else {
        for (bool bf:{false,true}) {
            test_quant(1,bf,false);
            for (int rot:{128,256,512,4096}) {
                test_quant(rot,bf,false);
                test_quant(rot,bf,true);
            }
        }
        puts("N=256 K=1536 M=1/8/13/16 rot_out=1/128 최대 절대/상대(무한 노름)");
        for (int id=0; id<16; ++id) test_dense(id);
        puts("경계 검증 N=80 K=128/640 rot_out=1");
        for (int k:{128,640}) for (int id:{1,4,12,15}) test_dense(id,80,k);
        test_moe();
        puts("전 항목 통과");
    }
    CHECK(cuModuleUnload(module)==CUDA_SUCCESS);
    return 0;
}
