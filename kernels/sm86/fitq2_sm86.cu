#include "fitq2_sm86.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>

// 공통 계약: N은 16의 배수, K는 128의 배수(언팩은 16), rot_out=128이면 N도 128의 배수.
// 연속 버퍼의 시작 주소는 16바이트 정렬. 모든 grid/block 설명은 (x,y,z) 순서.
namespace fq2 {
constexpr u32 full = 0xffffffffu;
constexpr float norm128 = 0.08838834764831844f;

FQ2_INLINE void butterfly(float& a, float& b) {
    float x = a;
    a = x + b;
    b = x - b;
}

FQ2_INLINE float step(float x, int d) {
    float y = __shfl_xor_sync(full, x, d);
    return (threadIdx.x & d) ? y - x : x + y;
}

FQ2_INLINE float4 fht128(float4 x) {
    butterfly(x.x,x.y); butterfly(x.z,x.w);
    butterfly(x.x,x.z); butterfly(x.y,x.w);
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        x.x = step(x.x,d); x.y = step(x.y,d);
        x.z = step(x.z,d); x.w = step(x.w,d);
    }
    return x;
}

FQ2_INLINE float4 signs4(float4 x, const u32* bits, u32 i) {
    if (bits) {
        u32 s = bits[i >> 5] >> (i & 31);
        if (s & 1) x.x = -x.x;
        if (s & 2) x.y = -x.y;
        if (s & 4) x.z = -x.z;
        if (s & 8) x.w = -x.w;
    }
    return x;
}

FQ2_INLINE float4 read4(const float* p) { return *reinterpret_cast<const float4*>(p); }
FQ2_INLINE float4 read4(const __nv_bfloat16* p) {
    return make_float4(float(p[0]),float(p[1]),float(p[2]),float(p[3]));
}
FQ2_INLINE int quant(float x, float inv) {
    return max(-127, min(127, __float2int_rn(x * inv)));
}

FQ2_INLINE void quant128(float4 x, float norm, int8_t* a, float* scales, int* sums, size_t i) {
    x.x *= norm; x.y *= norm; x.z *= norm; x.w *= norm;
    float peak = fmaxf(fmaxf(fabsf(x.x),fabsf(x.y)),fmaxf(fabsf(x.z),fabsf(x.w)));
#pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full,peak,d));
    peak = fmaxf(peak, 1e-8f);
    float inv = __fdiv_rn(127.f, peak);
    int p = quant(x.x,inv), q = quant(x.y,inv), r = quant(x.z,inv), s = quant(x.w,inv);
    *reinterpret_cast<char4*>(a+i) = make_char4(p,q,r,s);
    int sum = __reduce_add_sync(full, p+q+r+s);
    if (!(threadIdx.x & 31)) {
        scales[i >> 7] = __fdiv_rn(peak,127.f);
        sums[i >> 7] = sum;
    }
}

template<class T>
FQ2_INLINE void rht(const T* x, const u32* signs, int8_t* a, float* scales, int* sums, u32 K, u32 rot) {
    u32 t = 4*threadIdx.x;
    size_t row = size_t(blockIdx.y)*K;
    if (rot <= 128) {
        u32 i = 128*blockIdx.x + t;
        float4 v = signs4(read4(x+row+i),signs,i);
        if (rot == 128) v = fht128(v);
        quant128(v,rot == 128 ? norm128 : 1.f,a,scales,sums,row+i);
        return;
    }
    extern __shared__ float buf[];
    u32 start = blockIdx.x * rot;
    for (u32 i = t; i < rot; i += 4*blockDim.x) {
        float4 v = signs4(read4(x+row+start+i),signs,start+i);
        *reinterpret_cast<float4*>(buf+i) = fht128(v);
    }
    __syncthreads();
    for (u32 d = 128; d < rot; d *= 2) {
        for (u32 j = threadIdx.x; j < rot/2; j += blockDim.x) {
            u32 i = 2*j - (j & (d-1));
            butterfly(buf[i],buf[i+d]);
        }
        __syncthreads();
    }
    float norm = rot == 256 ? 0.0625f : rot == 512 ? norm128*0.5f : 0.015625f;
    for (u32 i = t; i < rot; i += 4*blockDim.x)
        quant128(read4(buf+i),norm,a,scales,sums,row+start+i);
}

// 한 워프가 연속 128개 출력을 정규화하고 LSB 우선 부호를 복원한다.
FQ2_INLINE void inverse(const float* buf, float* out, const u32* signs, u32 start) {
    u32 i = (threadIdx.x & 31)*4;
    float4 v = signs4(fht128(read4(buf+i)), signs, start+i);
    *reinterpret_cast<float4*>(out+start+i) =
        make_float4(v.x*norm128,v.y*norm128,v.z*norm128,v.w*norm128);
}

FQ2_INLINE float accumulate(float y, int dot, float scale, float centre, int sum) {
    return fmaf(scale, float(dot) - centre*float(sum), y);
}

// 8개 레인이 한 행의 서로 다른 K 타일을 읽고 정수 부분합을 먼저 합친다.
FQ2_INLINE void gemv(const void* streams, const float* rows, const u32* signs,
                     const int8_t* a, const float* scales, const int* sums, float* y,
                     u32 N, u32 K, u32 id, float unit, u32 rot) {
    u32 t = threadIdx.x, start = blockIdx.x*(rot == 1 ? 16 : 128);
    u32 split = rot == 1 ? blockDim.x/128 : 1;
    u32 part = rot == 1 ? t/128 : 0;
    u32 r = start + ((t >> 3) & (rot == 1 ? 15 : 127));
    float centre = fq2_centre_s8(id), v = 0;
    for (u32 b = part; b < K/128; b += split) {
        u32 kb = 8*b + (t & 7);
        uint4 w = load_row(streams,N,K,r,kb,id);
        int4 x = reinterpret_cast<const int4*>(a)[kb];
        int dot = __dp4a(int(w.x),x.x,0);
        dot = __dp4a(int(w.y),x.y,dot);
        dot = __dp4a(int(w.z),x.z,dot);
        dot = __dp4a(int(w.w),x.w,dot);
#pragma unroll
        for (int d = 4; d; d >>= 1) dot += __shfl_down_sync(full,dot,d,8);
        v = accumulate(v,dot,scales[b],centre,sums[b]);
    }
    __shared__ float tile[128];
    if (split == 4) {
        if (!(t & 7)) tile[t >> 3] = v;
        __syncthreads();
        if (t < 16) y[start+t] = (tile[t]+tile[t+16]+tile[t+32]+tile[t+48])*(rows[start+t]*unit);
        return;
    }
    if (!(t & 7)) {
        float z = (rows[r]*unit)*v;
        if (rot != 128) y[r] = z; // 0: 뒤의 융합 커널이 역회전
        else tile[t >> 3] = z;
    }
    if (rot == 128) {
        __syncthreads();
        if (t < 32) inverse(tile,y,signs,start);
    }
}
} // namespace fq2

using fq2::u32;

// rot_in=1/128: grid(K/128,M), block(32), 동적 공유 메모리 0.
// rot_in=256/512/4096: grid(K/rot_in,M), block(256), 동적 공유 메모리 4*rot_in 바이트.
extern "C" __global__ void fitq2_rht_quant_a8_b128_f32_kernel(
    const float* x, const u32* sign_in, int8_t* a, float* scales, int* sums, u32 K, u32 rot_in) {
    fq2::rht(x,sign_in,a,scales,sums,K,rot_in);
}
extern "C" __global__ void fitq2_rht_quant_a8_b128_bf16_kernel(
    const __nv_bfloat16* x, const u32* sign_in, int8_t* a, float* scales, int* sums, u32 K, u32 rot_in) {
    fq2::rht(x,sign_in,a,scales,sums,K,rot_in);
}

// grid(ceil(N/64),ceil(K/32)), block(128). 인접한 두 레인이 32바이트를 함께 쓴다.
extern "C" __global__ void fitq2_unpack_s8_kernel(
    const void* streams, int8_t* q, u32 N, u32 K, u32 code_id) {
    u32 r = blockIdx.x*64 + threadIdx.x/2;
    u32 kb = blockIdx.y*2 + (threadIdx.x & 1);
    if (r < N && kb < K/16) reinterpret_cast<uint4*>(q)[size_t(r)*(K/16)+kb] =
        fq2::load_row(streams,N,K,r,kb,code_id);
}

// rot_out=1: grid(N/16,M), block(128 또는 512로 K 4분할). rot_out=128: grid(N/128,M), block(1024).
extern "C" __global__ void __launch_bounds__(1024) fitq2_gemv_f32_kernel(
    const void* streams, const float* rows, const u32* out_signs, const int8_t* a,
    const float* scales, const int* sums, float* y, u32 N, u32 K, u32 M,
    u32 code_id, float unit, u32 rot_out) {
    size_t m = blockIdx.y;
    if (m >= M) return;
    fq2::gemv(streams,rows,out_signs,a+m*K,scales+m*(K/128),sums+m*(K/128),
              y+m*N,N,K,code_id,unit,rot_out);
}

// GEMV와 같은 x/블록 크기, grid.y=topk, grid.z=M. 출력 [M,topk,N]은 게이트 합산 전이다.
// sign_in은 양자화 때 이미 적용됨. 전문가별 부호가 다르면 a_per_route=1로 [M,topk,K] 전달.
extern "C" __global__ void __launch_bounds__(1024) fitq2_moe_gemv_f32_kernel(
    const uint64_t* table, const u32* ids, const int8_t* a, const float* scales,
    const int* sums, float* y, u32 N, u32 K, u32 M, u32 E, u32 topk, u32 rot_out, u32 a_per_route) {
    if (blockIdx.z >= M) return;
    size_t route = size_t(blockIdx.z)*topk + blockIdx.y;
    u32 e = ids[route];
    if (e >= E) return;
    const u32* codes = reinterpret_cast<const u32*>(table+4*E);
    const float* units = reinterpret_cast<const float*>(codes+E);
    size_t m = a_per_route ? route : blockIdx.z;
    fq2::gemv(reinterpret_cast<const void*>(table[e]), reinterpret_cast<const float*>(table[E+e]),
              reinterpret_cast<const u32*>(table[2*E+e]),a+m*K,scales+m*(K/128),sums+m*(K/128),
              y+route*N,N,K,codes[e],units[e],rot_out);
}

// grid(ceil(N/128),M), block(128). partial은 [K/128,M,N] 순서의 signed INT32.
extern "C" __global__ void fitq2_b128_epilogue_f32_kernel(
    const int* partial, const float* rows, const u32* out_signs, const float* scales,
    const int* sums, float* y, u32 N, u32 K, u32 M, u32 code_id, float unit, u32 rot_out) {
    u32 start = blockIdx.x*128, r = start + threadIdx.x, m = blockIdx.y;
    if (r >= N) return; // rot_out=128이면 꼬리 블록이 없다.
    float v = 0, centre = fq2_centre_s8(code_id);
    for (u32 b = 0; b < K/128; ++b) {
        size_t i = size_t(m)*(K/128)+b;
        v = fq2::accumulate(v,partial[(size_t(b)*M+m)*N+r],scales[i],centre,sums[i]);
    }
    v *= rows[r]*unit;
    y += size_t(m)*N;
    if (rot_out != 128) { y[r] = v; return; }
    __shared__ float tile[128];
    tile[threadIdx.x] = v;
    __syncthreads();
    if (threadIdx.x < 32) fq2::inverse(tile,y,out_signs,start);
}

namespace fq2 {
// 4레인 × 4워드 전치. 두 축의 같은 비트가 다를 때만 이웃과 교환한다.
template<int D>
FQ2_INLINE void exchange(u32& lo, u32& hi) {
    bool upper = threadIdx.x & D;
    u32 other = __shfl_xor_sync(full, upper ? lo : hi, D);
    if (upper) lo = other; else hi = other;
}

FQ2_INLINE int load_a(const int8_t* a, u32 K, u32 m, u32 M, u32 k) {
    return m < M ? *reinterpret_cast<const int*>(a+size_t(m)*K+k) : 0;
}

FQ2_INLINE void mma(int4& d, uint4 w, int a0, int a1) {
    exchange<1>(w.x,w.y); exchange<1>(w.z,w.w);
    exchange<2>(w.x,w.z); exchange<2>(w.y,w.w);
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
        : "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w), "r"(a0), "r"(a1));
}
} // namespace fq2

// W[16,32] × A[8,32]^T. grid(N/(rot_out==1 ? 16 : 128),ceil(M/8)), block(256).
// 회전이 없으면 8워프가 K 블록을 분담하고, 회전 시 8개 인접 N 타일을 한 CTA에 모은다.
FQ2_INLINE void q4_mma_body(
    const void* streams, const float* rows, const u32* out_signs, const int8_t* a,
    const float* scales, const int* sums, float* y, u32 N, u32 K, u32 M,
    u32 code_id, float unit, u32 rot_out, const u32* slots, u32 shift) {
    using namespace fq2;
    u32 warp = threadIdx.x >> 5, g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
    bool rotate = rot_out != 1;
    u32 start = blockIdx.x*(rotate ? 128 : 16);
    u32 r = start + (rotate ? warp*16 : 0) + g;
    u32 m0 = slots ? 0 : blockIdx.y*8, m = m0 + t*2;
    // 프리필은 전문가별로 정렬한 경로에서 읽고 원래 (토큰, 슬롯)에 기록한다.
    u32 xrow = slots ? (g < M ? slots[g] >> shift : 0) : m0+g;
    u32 y0 = slots ? (m < M ? slots[m] : 0) : m;
    u32 y1 = slots ? (m+1 < M ? slots[m+1] : 0) : m+1;
    u32 B = K/128;
    float centre = fq2_centre_s8(code_id);
    float4 v = make_float4(0,0,0,0);
    for (u32 b = rotate ? 0 : warp; b < B; b += rotate ? 1 : 8) {
        int4 d = make_int4(0,0,0,0);
#pragma unroll 1
        for (u32 j = 0; j < 4; ++j) {
            u32 k = b*128 + 32*j;
            uint4 w = load_row(streams,N,K,r + 8*(t & 1),k/16 + (t >> 1),code_id);
            mma(d,w,load_a(a,K,xrow,slots ? ~0u : M,k+4*t),load_a(a,K,xrow,slots ? ~0u : M,k+4*t+16));
        }
        size_t i = size_t(y0 >> shift)*B + b;
        size_t j = size_t(y1 >> shift)*B + b;
        if (m < M) {
            v.x = accumulate(v.x,d.x,scales[i],centre,sums[i]);
            v.z = accumulate(v.z,d.z,scales[i],centre,sums[i]);
        }
        if (m+1 < M) {
            v.y = accumulate(v.y,d.y,scales[j],centre,sums[j]);
            v.w = accumulate(v.w,d.w,scales[j],centre,sums[j]);
        }
    }
    __shared__ float tile[8*128];
    if (rot_out == 0) {
        size_t i = size_t(y0)*N+r, j = size_t(y1)*N+r;
        float s0 = rows[r]*unit, s1 = rows[r+8]*unit;
        if (m < M) { y[i] = v.x*s0; y[i+8] = v.z*s1; }
        if (m+1 < M) { y[j] = v.y*s0; y[j+8] = v.w*s1; }
    } else if (rotate) {
        u32 i = t*256 + warp*16 + g;
        float s0 = rows[r]*unit, s1 = rows[r+8]*unit;
        tile[i] = v.x*s0; tile[i+128] = v.y*s0;
        tile[i+8] = v.z*s1; tile[i+136] = v.w*s1;
        __syncthreads();
        if (m0+warp < M)
            inverse(tile+warp*128,y+size_t(slots ? slots[warp] : m0+warp)*N,out_signs,start);
    } else {
        reinterpret_cast<float4*>(tile)[threadIdx.x] = v;
        __syncthreads();
        if (warp) return;
#pragma unroll
        for (int j = 1; j < 8; ++j) {
            float4 p = read4(tile+128*j+threadIdx.x*4);
            v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
        }
        float s0 = rows[r]*unit, s1 = rows[r+8]*unit;
        size_t i = size_t(m)*N+r;
        if (m < M) { y[i] = v.x*s0; y[i+8] = v.z*s1; }
        if (m+1 < M) { y[i+N] = v.y*s0; y[i+N+8] = v.w*s1; }
    }
}

extern "C" __global__ void __launch_bounds__(256,4) fitq2_mma_s8_b128_kernel(
    const void* streams, const float* rows, const u32* out_signs, const int8_t* a,
    const float* scales, const int* sums, float* y, u32 N, u32 K, u32 M,
    u32 code_id, float unit, u32 rot_out) {
    q4_mma_body(streams,rows,out_signs,a,scales,sums,y,N,K,M,code_id,unit,rot_out,nullptr,0);
}

// 기존 pf_moe_plan의 64슬롯 묶음을 8슬롯 MMA로 병렬 처리한다.
extern "C" __global__ void __launch_bounds__(256) fitq2_q4_grouped_kernel(
    const uint64_t* table, const int4* wl, const int* count, const u32* sorted,
    const int8_t* a, const float* scales, const int* sums, float* y, u32 N, u32 K, u32 route) {
    if (blockIdx.y >= *count) return;
    int4 work = wl[blockIdx.y];
    int first = blockIdx.z*8;
    if (first >= work.z) return;
    u32 e = work.x;
    const u32* codes = reinterpret_cast<const u32*>(table+4*256);
    const float* units = reinterpret_cast<const float*>(codes+256);
    q4_mma_body(reinterpret_cast<const void*>(table[e]),reinterpret_cast<const float*>(table[256+e]),
                reinterpret_cast<const u32*>(table[512+e]),a,scales,sums,y,N,K,min(8,work.z-first),
                codes[e],units[e],route ? 0 : 128,sorted+work.y+first,route ? 0 : 3);
}

// Qwen4: gate/up은 이미 역회전됨. down 부호는 토큰별 전문가 ID로 조회한다.
// 공유 전문가(ids=null)는 별도 gate/up 행렬에서 읽고 FP32로 출력한다.
extern "C" __global__ void fitq2_q4_swiglu_kernel(
    const float* gate, const float* up, const u32* ids, const uint64_t* signs,
    float* hidden, int8_t* a, float* scales, int* sums) {
    using namespace fq2;
    u32 i = 128*blockIdx.x + 4*threadIdx.x;
    size_t p = size_t(blockIdx.y)*512+i;
    auto g = read4(gate+(ids ? size_t(blockIdx.y)*1024+i : p));
    auto u = read4(ids ? gate+size_t(blockIdx.y)*1024+i+512 : up+p);
    float4 v = make_float4(g.x/(1+expf(-g.x))*u.x,g.y/(1+expf(-g.y))*u.y,
                           g.z/(1+expf(-g.z))*u.z,g.w/(1+expf(-g.w))*u.w);
    if (!ids) { *reinterpret_cast<float4*>(hidden+p) = v; return; }
    auto bits = reinterpret_cast<const u32*>(signs[ids[blockIdx.y]]);
    quant128(fht128(signs4(v,bits,i)),norm128,a,scales,sums,p);
}

// 비전: 언팩된 fq6을 원본 기저 FP16으로 복원한다. FC2의 K=4304도 H16으로 손실 없이 처리.
extern "C" __global__ void fitq2_q4_vision_f16_kernel(
    const int8_t* q, const float* rows, const u32* signs, half* out,
    u32 K, u32 rot, float unit) {
    using namespace fq2;
    u32 i = blockIdx.x*128 + 4*threadIdx.x;
    size_t p = size_t(blockIdx.y)*K+i;
    float4 v = make_float4(0,0,0,0);
    if (i < K) v = make_float4(q[p]+8.f,q[p+1]+8.f,q[p+2]+8.f,q[p+3]+8.f);
    if (rot == 128) v = fht128(v);
    else {
        butterfly(v.x,v.y); butterfly(v.z,v.w);
        butterfly(v.x,v.z); butterfly(v.y,v.w);
        for (int d=1; d<=2; d*=2) {
            v.x=step(v.x,d); v.y=step(v.y,d); v.z=step(v.z,d); v.w=step(v.w,d);
        }
    }
    if (i < K) {
        v = signs4(v,signs,i);
        float s = rows[blockIdx.y]*unit*(rot==128 ? norm128 : .25f);
        out[p]=__float2half(v.x*s); out[p+1]=__float2half(v.y*s);
        out[p+2]=__float2half(v.z*s); out[p+3]=__float2half(v.w*s);
    }
}
