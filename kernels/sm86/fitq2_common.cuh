#pragma once
// fitq2_sm86.cu 기능별 모듈 분할 — 아래 모듈 .cu가 공유하는 헤더.
// 커널(`__global__`)은 포함하지 않는다: 공용 매크로·헬퍼·구조체·템플릿만 원래 순서대로 둔다.
// 커널 정의는 {fitq2_mma16_sm86,fitq2_mma32_sm86,fitq2_q4d_sm86,fitq2_moe_sm86,fitq2_misc_sm86}.cu 에 있다.

#include "fitq2_sm86.cuh"

#include <cuda_bf16.h>

#include <cuda_fp16.h>

#ifndef FQ2_UNR

#define FQ2_UNR 2

#endif

#ifndef FQ2_MB_MOE

#define FQ2_MB_MOE 1

#endif

#ifndef FQ2_UNR_MOE

#define FQ2_UNR_MOE 4

#endif

#define FQ2_STR2(x) #x

#define FQ2_STR(x) FQ2_STR2(x)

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

namespace fq2 {
template<int C>
FQ2_INLINE void unpack_s8_body(const void* streams, int8_t* q, u32 N, u32 K) {
    u32 r = blockIdx.x * 64 + threadIdx.x / 2;
    u32 kb = blockIdx.y * 2 + (threadIdx.x & 1);
    if (r < N && kb < K / 16)
        reinterpret_cast<uint4*>(q)[size_t(r) * (K / 16) + kb] = load_row_t<C>(streams, N, K, r, kb);
}

// 고속 언팩(읽기+쓰기 모두 100% 병합): 반워프 16스레드가 16×16 타일 1개를 병합 로드해
// 2.3 KiB 패딩 SMEM sh[16][9]에 전치한 뒤, 행당 128B(8×uint4) 풀-버스트 연속 저장.
// grid(K/128, N/16, 1), block(128, 1, 1), N%16==0, K%128==0.
template<int C>
FQ2_INLINE void unpack_s8_fast_body(const void* streams, int8_t* q, u32 N, u32 K, uint4 (*sh)[9]) {
    u32 tid = threadIdx.x;
    u32 tl = tid >> 4;
    u32 r = tid & 15;
    u32 row = blockIdx.y * 16 + r;
    u32 kb = blockIdx.x * 8 + tl;
    sh[r][tl] = load_row_t<C>(streams, N, K, row, kb);
    __syncthreads();
    u32 wr = tid >> 3;
    u32 wk = tid & 7;
    reinterpret_cast<uint4*>(q)[size_t(blockIdx.y * 16 + wr) * (K >> 4) + blockIdx.x * 8 + wk] = sh[wr][wk];
}
} // namespace fq2

namespace fq2 {
// split-K GEMV 본문(코드 C는 컴파일타임). 한 스레드 = 한 출력 행이 128-K 블록의 8개 kb 타일을 모두 읽는다.
// 워프 32레인 = 연속 32행 = 같은 kb의 인접 input_major 타일 2개(연속 구간)라 로드가 병합된다
// (이전: 8레인이 서로 다른 kb로 N/16 타일 간격 점프 + 루프 내 런타임 코드 switch, POSTMORTEM C1·C2).
// 블록 안 정수 내적은 순서와 무관하게 정확하므로 같은 S에서 이전 커널과 비트 동일하다.
template<int C>
FQ2_INLINE void splitk_body(const void* streams, const int8_t* a, const float* scales, const int* sums,
                            float* part, u32 N, u32 K, u32 S) {
    u32 s = blockIdx.y, m = blockIdx.z;
    u32 r = blockIdx.x*128 + threadIdx.x;
    u32 nb = K/128, per = (nb + S - 1)/S, b0 = s*per, b1 = min(nb, b0 + per);
    a += size_t(m)*K; scales += size_t(m)*nb; sums += size_t(m)*nb;
    const int4* x4 = reinterpret_cast<const int4*>(a);
    constexpr float centre = fq2_centre_s8(C);
    float v = 0;
#pragma unroll 1
    for (u32 b = b0; b < b1; ++b) {
        int dot = 0;
#pragma unroll
        for (u32 j = 0; j < 8; ++j) {
            uint4 w = load_row_t<C>(streams,N,K,r,8*b+j);
            int4 x = x4[8*b+j];
            dot = __dp4a(int(w.x),x.x,dot);
            dot = __dp4a(int(w.y),x.y,dot);
            dot = __dp4a(int(w.z),x.z,dot);
            dot = __dp4a(int(w.w),x.w,dot);
        }
        v = accumulate(v,dot,scales[b],centre,sums[b]);
    }
    part[(size_t(m)*S + s)*N + r] = v;
}
} // namespace fq2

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
FQ2_INLINE void mma_raw(int4& d, uint4 w, int a0, int a1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
        : "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w), "r"(a0), "r"(a1));
}
} // namespace fq2

namespace fq2 {
FQ2_INLINE void cp16_cg(void* dst, const void* src) {
    u32 d = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src));
}
FQ2_INLINE void cp16_ca_z(void* dst, const void* src, u32 src_bytes) {
    u32 d = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(src_bytes));
}
FQ2_INLINE void cp_commit() { asm volatile("cp.async.commit_group;"); }
template<int N> FQ2_INLINE void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }

// m16_splitk 전용 고속 타일 디코드: C=9(fq3p5, S=6)와 C=11(fq4p5, S=10)을 3워드 로드+분기 0으로 가속.
// (3.8bpw 416투영의 60% 차지. q4_grouped 등 다른 커널 레지스터 압력에는 영향 0.)
template<int C>
FQ2_INLINE uint4 tile_row_m16(const u32* w, int r) {
    if constexpr (C == 9) {
        constexpr u32 k00 = FQ2_K0[0], k01 = FQ2_K0[1], k02 = FQ2_K0[2], k03 = FQ2_K0[3];
        constexpr u32 pairs = 0x03030303u, mask24 = 0x00ffffffu;
        int bit_end = 24 * (r + 1);
        int i2 = (bit_end - 1) >> 5;
        int i1 = i2 ? i2 - 1 : 11;
        int i0 = i1 ? i1 - 1 : 11;
        u32 sh = ((bit_end - 1) & 31) + 1;
        u32 w2 = w[i2], w1 = w[i1], w0 = w[i0];
        u32 hi = __funnelshift_lc(w2, w1, sh);
        u32 lo = __funnelshift_lc(w1, w0, sh);
        u32 q0 = fold((__funnelshift_rc(hi, lo, 18) & mask24) * k00);
        u32 q1 = fold((__funnelshift_rc(hi, lo, 12) & mask24) * k01);
        u32 q2 = fold((__funnelshift_rc(hi, lo, 6) & mask24) * k02);
        u32 q3 = fold((hi & mask24) * k03);
        u32 v = w[12 + r];
        return make_uint4(
            q0 + 4u * (v & pairs),
            q1 + 4u * ((v >> 2) & pairs),
            q2 + 4u * ((v >> 4) & pairs),
            q3 + 4u * ((v >> 6) & pairs));
    } else if constexpr (C == 11) {
        constexpr u32 k00 = FQ2_K0[0], k01 = FQ2_K0[1], k02 = FQ2_K0[2], k03 = FQ2_K0[3];
        constexpr u32 k10 = FQ2_K1[0], k11 = FQ2_K1[1], k12 = FQ2_K1[2], k13 = FQ2_K1[3];
        constexpr u32 pairs = 0x03030303u, nib = 0x0f0f0f0fu;
        int bit_end = 40 * (r + 1);
        int i2 = (bit_end - 1) >> 5;
        int i1 = i2 ? i2 - 1 : 19;
        int i0 = i1 ? i1 - 1 : 19;
        u32 sh = ((bit_end - 1) & 31) + 1;
        u32 w2 = w[i2], w1 = w[i1], w0 = w[i0];
        u32 hi = __funnelshift_lc(w2, w1, sh);
        u32 lo = __funnelshift_lc(w1, w0, sh);
        u32 s0 = __funnelshift_rc(hi, lo, 30);
        u32 s1 = __funnelshift_rc(hi, lo, 20);
        u32 s2 = __funnelshift_rc(hi, lo, 10);
        u32 s3 = hi;
        u32 q0 = fold(s0 * k00) + ((s0 * k10) & nib);
        u32 q1 = fold(s1 * k01) + ((s1 * k11) & nib);
        u32 q2 = fold(s2 * k02) + ((s2 * k12) & nib);
        u32 q3 = fold(s3 * k03) + ((s3 * k13) & nib);
        u32 v = w[20 + r];
        return make_uint4(
            q0 + 4u * (v & pairs),
            q1 + 4u * ((v >> 2) & pairs),
            q2 + 4u * ((v >> 4) & pairs),
            q3 + 4u * ((v >> 6) & pairs));
    } else {
        return tile_row<C>(w, r);
    }
}

// A=Act[16×32], B=Weight[8×32] 전치 MMA: __shfl_xor_sync 0회!
FQ2_INLINE void mma_act_w(int4& d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 검증창(M=2..16) split-K MMA 부분합 (POSTMORTEM C1·C9·A1).
// 1) W%4==0 주력 코드(fq2..fq6, 3.8bpw 416투영 100%):
//    - 전치 MMA(A=Act[16×32], B=W[8×32])로 __shfl_xor_sync 16회/b → 0회, A uint4 4회 로드, scales/sums 절반!
//    - kb당 +4 u32 패딩(KB_STRIDE=8*W+4)으로 32-bank conflict 0 + 2-stage cp.async.cg 16B 더블버퍼.
//    - C=9(fq3p5)/C=11(fq4p5) 3워드 무분기 디코드.
// 2) 행·토큰별 부분합은 splitk_body(M=1)와 같은 청크·같은 b 순서·같은 accumulate라 같은 S면 비트 동일(AR==Spec).
template<int C>
FQ2_INLINE void m16_splitk_body(const void* streams, const int8_t* a, const float* scales, const int* sums,
                                float* part, u32 N, u32 K, u32 M, u32 S,
                                int (*sa)[16][36], u32 (*spack)[8 * (8 * 48 + 4)]) {
    u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    u32 s = blockIdx.y, r_tile = blockIdx.x * 8 + warp;
    u32 r = r_tile * 16 + g;
    u32 nb = K / 128, per = (nb + S - 1) / S, b0 = s * per, b1 = min(nb, b0 + per);
    u32 m = t * 2;
    bool hi = M > 8;
    constexpr float centre = fq2_centre_s8(C);
    const int* a_i32 = reinterpret_cast<const int*>(a);
    u32 k_ints = K >> 2;
    float4 v0 = make_float4(0, 0, 0, 0), v1 = make_float4(0, 0, 0, 0);

    if constexpr (C == FQ2_CODE_PLAIN8) {
#pragma unroll 1
        for (u32 b = b0; b < b1; ++b) {
            int (*sa_b)[36] = sa[b & 1];
            const int* ab = a_i32 + size_t(b) * 32 + lane;
            sa_b[warp][lane] = (warp < M) ? ab[size_t(warp) * k_ints] : 0;
            sa_b[warp + 8][lane] = (warp + 8 < M) ? ab[size_t(warp + 8) * k_ints] : 0;
            __syncthreads();
            int4 d0 = make_int4(0, 0, 0, 0), d1 = make_int4(0, 0, 0, 0);
#pragma unroll
            for (u32 j = 0; j < 4; ++j) {
                uint4 w = load_row_t<C>(streams, N, K, r + 8 * (t & 1), b * 8 + j * 2 + (t >> 1));
                int x0 = sa_b[g][8 * j + t], x1 = sa_b[g][8 * j + t + 4];
                exchange<1>(w.x, w.y); exchange<1>(w.z, w.w);
                exchange<2>(w.x, w.z); exchange<2>(w.y, w.w);
                mma_raw(d0, w, x0, x1);
                if (hi) mma_raw(d1, w, sa_b[g + 8][8 * j + t], sa_b[g + 8][8 * j + t + 4]);
            }
            if (m < M) {
                float sc = scales[size_t(m) * nb + b]; int su = sums[size_t(m) * nb + b];
                v0.x = accumulate(v0.x, d0.x, sc, centre, su); v0.z = accumulate(v0.z, d0.z, sc, centre, su);
            }
            if (m + 1 < M) {
                float sc = scales[size_t(m + 1) * nb + b]; int su = sums[size_t(m + 1) * nb + b];
                v0.y = accumulate(v0.y, d0.y, sc, centre, su); v0.w = accumulate(v0.w, d0.w, sc, centre, su);
            }
            if (m + 8 < M) {
                float sc = scales[size_t(m + 8) * nb + b]; int su = sums[size_t(m + 8) * nb + b];
                v1.x = accumulate(v1.x, d1.x, sc, centre, su); v1.z = accumulate(v1.z, d1.z, sc, centre, su);
            }
            if (m + 9 < M) {
                float sc = scales[size_t(m + 9) * nb + b]; int su = sums[size_t(m + 9) * nb + b];
                v1.y = accumulate(v1.y, d1.y, sc, centre, su); v1.w = accumulate(v1.w, d1.w, sc, centre, su);
            }
        }
    } else if constexpr (fq2_words(C) % 4 == 0) {
        constexpr u32 W = fq2_words(C);
        constexpr u32 NQ = 8 * (W / 4);          // kb당 연속 8 r_tile의 16B 워드 수 (32..96)
        constexpr u32 KB_STRIDE = 8 * W + 4;     // +4 u32(16B) 뱅크 패딩 → t=0..3 충돌 0
        const size_t stride_kb = size_t(N >> 4) * W;
        const u32* wbase_cta = static_cast<const u32*>(streams) + size_t(blockIdx.x * 8) * W;
        const u32 arow = tid >> 3, achunk = tid & 7;
        const bool a_valid = (tid < 128) && (arow < M);
        const u32 a_src_bytes = a_valid ? 16u : 0u;

        auto issue_b = [&](u32 b_idx, u32 slot) {
            const uint4* src_kb = reinterpret_cast<const uint4*>(
                wbase_cta + size_t(8 * b_idx + warp) * stride_kb);
            uint4* dst_kb = reinterpret_cast<uint4*>(spack[slot] + size_t(warp) * KB_STRIDE);
#pragma unroll
            for (u32 i = lane; i < NQ; i += 32) {
                cp16_cg(dst_kb + i, src_kb + i);
            }
            if (tid < 128) {
                const void* asrc = a_valid
                    ? static_cast<const void*>(a + size_t(arow) * K + size_t(b_idx) * 128 + achunk * 16)
                    : static_cast<const void*>(a);
                cp16_ca_z(reinterpret_cast<uint4*>(sa[slot][arow]) + achunk, asrc, a_src_bytes);
            }
            cp_commit();
        };

        if (b0 < b1) {
            issue_b(b0, 0);
            cp_wait<0>();
            __syncthreads();
        }
#pragma unroll 1
        for (u32 b = b0; b < b1; ++b) {
            u32 slot = (b - b0) & 1;
            if (b + 1 < b1) issue_b(b + 1, slot ^ 1);
            const uint4* sa_lo = reinterpret_cast<const uint4*>(sa[slot][g]);
            const uint4* sa_hi = reinterpret_cast<const uint4*>(sa[slot][g + 8]);
            const u32* sp_b = spack[slot] + warp * W;
            int4 d0 = make_int4(0, 0, 0, 0), d1 = make_int4(0, 0, 0, 0);
#pragma unroll
            for (u32 h = 0; h < 2; ++h) {
                u32 kb_local = 4 * h + t;
                const uint4 al = sa_lo[kb_local];
                const uint4 ah = sa_hi[kb_local];
                const u32* tw = sp_b + kb_local * KB_STRIDE;
                uint4 w0 = tile_row_m16<C>(tw, int(g));
                mma_act_w(d0, al.x, ah.x, al.y, ah.y, w0.x, w0.y);
                mma_act_w(d0, al.z, ah.z, al.w, ah.w, w0.z, w0.w);
                uint4 w1 = tile_row_m16<C>(tw, int(g + 8));
                mma_act_w(d1, al.x, ah.x, al.y, ah.y, w1.x, w1.y);
                mma_act_w(d1, al.z, ah.z, al.w, ah.w, w1.z, w1.w);
            }
            if (g < M) {
                u32 idx = g * nb + b;
                float sc = scales[idx]; int su = sums[idx];
                v0.x = accumulate(v0.x, d0.x, sc, centre, su);
                v0.y = accumulate(v0.y, d0.y, sc, centre, su);
                v1.x = accumulate(v1.x, d1.x, sc, centre, su);
                v1.y = accumulate(v1.y, d1.y, sc, centre, su);
            }
            if (g + 8 < M) {
                u32 idx = (g + 8) * nb + b;
                float sc = scales[idx]; int su = sums[idx];
                v0.z = accumulate(v0.z, d0.z, sc, centre, su);
                v0.w = accumulate(v0.w, d0.w, sc, centre, su);
                v1.z = accumulate(v1.z, d1.z, sc, centre, su);
                v1.w = accumulate(v1.w, d1.w, sc, centre, su);
            }
            if (b + 1 < b1) {
                cp_wait<0>();
                __syncthreads();
            }
        }
        // 전치 MMA 출력 배치: d0=(토큰 g/g+8, 행 c0/c0+1), d1=(토큰 g/g+8, 행 c0+8/c0+9).
        u32 c0 = r_tile * 16 + 2 * t;
        float* p = part + size_t(s) * N + c0;
        size_t ms = size_t(S) * N;
        if (g < M) {
            p[g * ms] = v0.x;     p[g * ms + 1] = v0.y;
            p[g * ms + 8] = v1.x; p[g * ms + 9] = v1.y;
        }
        if (g + 8 < M) {
            p[(g + 8) * ms] = v0.z;     p[(g + 8) * ms + 1] = v0.w;
            p[(g + 8) * ms + 8] = v1.z; p[(g + 8) * ms + 9] = v1.w;
        }
        return;
    } else {
        // W%4!=0 극저비트(fq0p5..fq1p75) 폴백 경로.
        constexpr u32 W = fq2_words(C);
        const size_t stride_kb = size_t(N >> 4) * W;
        const u32* wbase = static_cast<const u32*>(streams) + size_t(r_tile) * W;
#pragma unroll 1
        for (u32 b = b0; b < b1; ++b) {
            int (*sa_b)[36] = sa[b & 1];
            const int* ab = a_i32 + size_t(b) * 32 + lane;
            sa_b[warp][lane] = (warp < M) ? ab[size_t(warp) * k_ints] : 0;
            sa_b[warp + 8][lane] = (warp + 8 < M) ? ab[size_t(warp + 8) * k_ints] : 0;
            __syncthreads();
            int4 d0 = make_int4(0, 0, 0, 0), d1 = make_int4(0, 0, 0, 0);
            u32* tw0 = spack[0] + warp * 96;
            u32* tw1 = tw0 + 48;
#pragma unroll
            for (u32 j = 0; j < 4; ++j) {
                const u32* g0 = wbase + size_t(b * 8 + 2 * j) * stride_kb;
                const u32* g1 = g0 + stride_kb;
                if (lane < W) { tw0[lane] = __ldg(g0 + lane); tw1[lane] = __ldg(g1 + lane); }
                __syncwarp();
                uint4 w = tile_row<C>((t >> 1) ? tw1 : tw0, int(g + 8 * (t & 1)));
                u32 col = 8 * j + t;
                exchange<1>(w.x, w.y); exchange<1>(w.z, w.w);
                exchange<2>(w.x, w.z); exchange<2>(w.y, w.w);
                mma_raw(d0, w, sa_b[g][col], sa_b[g][col + 4]);
                if (hi) mma_raw(d1, w, sa_b[g + 8][col], sa_b[g + 8][col + 4]);
                __syncwarp();
            }
            if (m < M) {
                u32 idx = m * nb + b;
                float sc = scales[idx]; int su = sums[idx];
                v0.x = accumulate(v0.x, d0.x, sc, centre, su); v0.z = accumulate(v0.z, d0.z, sc, centre, su);
            }
            if (m + 1 < M) {
                u32 idx = (m + 1) * nb + b;
                float sc = scales[idx]; int su = sums[idx];
                v0.y = accumulate(v0.y, d0.y, sc, centre, su); v0.w = accumulate(v0.w, d0.w, sc, centre, su);
            }
            if (m + 8 < M) {
                u32 idx = (m + 8) * nb + b;
                float sc = scales[idx]; int su = sums[idx];
                v1.x = accumulate(v1.x, d1.x, sc, centre, su); v1.z = accumulate(v1.z, d1.z, sc, centre, su);
            }
            if (m + 9 < M) {
                u32 idx = (m + 9) * nb + b;
                float sc = scales[idx]; int su = sums[idx];
                v1.y = accumulate(v1.y, d1.y, sc, centre, su); v1.w = accumulate(v1.w, d1.w, sc, centre, su);
            }
        }
    }
    float* p = part + size_t(s) * N + r;
    size_t ms = size_t(S) * N;
    if (m < M)   { p[m * ms] = v0.x;       p[m * ms + 8] = v0.z; }
    if (m + 1 < M) { p[(m + 1) * ms] = v0.y;   p[(m + 1) * ms + 8] = v0.w; }
    if (m + 8 < M) { p[(m + 8) * ms] = v1.x;   p[(m + 8) * ms + 8] = v1.z; }
    if (m + 9 < M) { p[(m + 9) * ms] = v1.y;   p[(m + 9) * ms + 8] = v1.w; }
}
} // namespace fq2

namespace fq2 {
// 융합 m16 (M=1..16 공용, W%4==0): splitk_finish 416회 런치 제거 + S=1 직결 에필로그 + S>=2 counters 고정순서 합산.
// M=1(AR)과 M=2..16(Spec)이 완전히 동일한 커널·S·합산 순서·에필로그를 타므로 AR==Spec 100% 비트 동일 + AR/Spec 동시 가속!
union M16FusedSmem {
    struct {
        alignas(16) int sa[2][16][36];
        alignas(16) u32 spack[2][8 * (8 * 48 + 4)];
    } p;
    struct {
        alignas(16) float ep[16][128];
        u32 is_last;
    } end;
};

template<int C>
FQ2_INLINE void m16_fused_body(
    const void* streams, const float* rows, const u32* out_signs,
    const int8_t* a, const float* scales, const int* sums,
    float* y, float* part, u32* counters,
    u32 N, u32 K, u32 M, float unit, u32 rot_out, u32 S, u32 local_bx, u32 global_bx, M16FusedSmem& sm) {
    if constexpr (C == FQ2_CODE_PLAIN8 || fq2_words(C) % 4 != 0) {
        return;
    } else {
        u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
        u32 s = blockIdx.y, n0 = local_bx * 128;
        u32 nb = K / 128, per = (nb + S - 1) / S, b0 = s * per, b1 = min(nb, b0 + per);
        constexpr float centre = fq2_centre_s8(C);
        constexpr u32 W = fq2_words(C);
        constexpr u32 NQ = 8 * (W / 4);
        constexpr u32 KB_STRIDE = 8 * W + 4;
        const size_t stride_kb = size_t(N >> 4) * W;
        const u32* wbase_cta = static_cast<const u32*>(streams) + size_t(local_bx * 8) * W;
        const u32 arow = tid >> 3, achunk = tid & 7;
        const bool a_valid = (tid < 128) && (arow < M);
        const u32 a_src_bytes = a_valid ? 16u : 0u;

        auto issue_b = [&](u32 b_idx, u32 slot) {
            const uint4* src_kb = reinterpret_cast<const uint4*>(
                wbase_cta + size_t(8 * b_idx + warp) * stride_kb);
            uint4* dst_kb = reinterpret_cast<uint4*>(sm.p.spack[slot] + size_t(warp) * KB_STRIDE);
#pragma unroll
            for (u32 i = lane; i < NQ; i += 32) {
                cp16_cg(dst_kb + i, src_kb + i);
            }
            if (tid < 128) {
                const void* asrc = a_valid
                    ? static_cast<const void*>(a + size_t(arow) * K + size_t(b_idx) * 128 + achunk * 16)
                    : static_cast<const void*>(a);
                cp16_ca_z(reinterpret_cast<uint4*>(sm.p.sa[slot][arow]) + achunk, asrc, a_src_bytes);
            }
            cp_commit();
        };

        float4 v0 = make_float4(0, 0, 0, 0), v1 = make_float4(0, 0, 0, 0);
        if (b0 < b1) {
            issue_b(b0, 0);
            cp_wait<0>();
            __syncthreads();
        }
#pragma unroll 1
        for (u32 b = b0; b < b1; ++b) {
            u32 slot = (b - b0) & 1;
            if (b + 1 < b1) issue_b(b + 1, slot ^ 1);
            const uint4* sa_lo = reinterpret_cast<const uint4*>(sm.p.sa[slot][g]);
            const uint4* sa_hi = reinterpret_cast<const uint4*>(sm.p.sa[slot][g + 8]);
            const u32* sp_b = sm.p.spack[slot] + warp * W;
            int4 d0 = make_int4(0, 0, 0, 0), d1 = make_int4(0, 0, 0, 0);
#pragma unroll
            for (u32 h = 0; h < 2; ++h) {
                u32 kb_local = 4 * h + t;
                const uint4 al = sa_lo[kb_local];
                const uint4 ah = sa_hi[kb_local];
                const u32* tw = sp_b + kb_local * KB_STRIDE;
                uint4 w0 = tile_row_m16<C>(tw, int(g));
                mma_act_w(d0, al.x, ah.x, al.y, ah.y, w0.x, w0.y);
                mma_act_w(d0, al.z, ah.z, al.w, ah.w, w0.z, w0.w);
                uint4 w1 = tile_row_m16<C>(tw, int(g + 8));
                mma_act_w(d1, al.x, ah.x, al.y, ah.y, w1.x, w1.y);
                mma_act_w(d1, al.z, ah.z, al.w, ah.w, w1.z, w1.w);
            }
            if (g < M) {
                u32 idx = g * nb + b;
                float sc = scales[idx]; int su = sums[idx];
                v0.x = accumulate(v0.x, d0.x, sc, centre, su);
                v0.y = accumulate(v0.y, d0.y, sc, centre, su);
                v1.x = accumulate(v1.x, d1.x, sc, centre, su);
                v1.y = accumulate(v1.y, d1.y, sc, centre, su);
            }
            if (g + 8 < M) {
                u32 idx = (g + 8) * nb + b;
                float sc = scales[idx]; int su = sums[idx];
                v0.z = accumulate(v0.z, d0.z, sc, centre, su);
                v0.w = accumulate(v0.w, d0.w, sc, centre, su);
                v1.z = accumulate(v1.z, d1.z, sc, centre, su);
                v1.w = accumulate(v1.w, d1.w, sc, centre, su);
            }
            if (b + 1 < b1) {
                cp_wait<0>();
                __syncthreads();
            }
        }

        u32 c_local = warp * 16 + 2 * t;
        u32 col = lane * 4;
        float4 sr = read4(rows + n0 + col);
        sr.x *= unit; sr.y *= unit; sr.z *= unit; sr.w *= unit;

        if (S == 1) {
            __syncthreads();
            if (g < M) {
                sm.end.ep[g][c_local] = v0.x;     sm.end.ep[g][c_local + 1] = v0.y;
                sm.end.ep[g][c_local + 8] = v1.x; sm.end.ep[g][c_local + 9] = v1.y;
            }
            if (g + 8 < M) {
                sm.end.ep[g + 8][c_local] = v0.z;     sm.end.ep[g + 8][c_local + 1] = v0.w;
                sm.end.ep[g + 8][c_local + 8] = v1.z; sm.end.ep[g + 8][c_local + 9] = v1.w;
            }
            __syncthreads();
            for (u32 m_row = warp; m_row < M; m_row += 8) {
                float4 acc = read4(sm.end.ep[m_row] + col);
                acc.x *= sr.x; acc.y *= sr.y; acc.z *= sr.z; acc.w *= sr.w;
                if (rot_out == 128) {
                    acc = signs4(fht128(acc), out_signs, n0 + col);
                    acc = make_float4(acc.x * norm128, acc.y * norm128, acc.z * norm128, acc.w * norm128);
                }
                *reinterpret_cast<float4*>(y + size_t(m_row) * N + n0 + col) = acc;
            }
            return;
        }

        // S >= 2: 타일별 연속 [S, M, 128] L2 친화 레이아웃에 기록 후 마지막 도착 블록이 sp=0..S-1 고정순서 합산+에필로그.
        float* ws = part + size_t(global_bx) * S * M * 128;
        if (g < M) {
            float* dst0 = ws + (s * M + g) * 128 + c_local;
            dst0[0] = v0.x; dst0[1] = v0.y; dst0[8] = v1.x; dst0[9] = v1.y;
        }
        if (g + 8 < M) {
            float* dst1 = ws + (s * M + g + 8) * 128 + c_local;
            dst1[0] = v0.z; dst1[1] = v0.w; dst1[8] = v1.z; dst1[9] = v1.w;
        }
        __syncthreads();
        if (tid == 0) {
            u32 old;
            asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                : "=r"(old) : "l"(counters + global_bx), "r"(S - 1) : "memory");
            sm.end.is_last = (old == S - 1) ? 1u : 0u;
        }
        __syncthreads();
        if (!sm.end.is_last) return;

        for (u32 m_row = warp; m_row < M; m_row += 8) {
            float4 acc = make_float4(0, 0, 0, 0);
            for (u32 sp = 0; sp < S; ++sp) {
                float4 p = __ldcg(reinterpret_cast<const float4*>(ws + (sp * M + m_row) * 128 + col));
                acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
            }
            acc.x *= sr.x; acc.y *= sr.y; acc.z *= sr.z; acc.w *= sr.w;
            if (rot_out == 128) {
                acc = signs4(fht128(acc), out_signs, n0 + col);
                acc = make_float4(acc.x * norm128, acc.y * norm128, acc.z * norm128, acc.w * norm128);
            }
            *reinterpret_cast<float4*>(y + size_t(m_row) * N + n0 + col) = acc;
        }
    }
}
struct Fitq2GroupDesc {
    const void* streams;
    const float* rows;
    const u32* out_signs;
    float* y;
    u32 N;
    u32 tile_begin;
    u32 code_id;
    float unit;
    u32 rot_out;
    u32 pad;
};

struct Fitq2GroupArgs {
    const int8_t* a;
    const float* scales;
    const int* sums;
    float* part;
    u32* counters;
    u32 K;
    u32 M;
    u32 count;
    u32 S;
    Fitq2GroupDesc d[4];
};
} // namespace fq2

// ===== [C4-P26-2A] 인터리빙 소청크 프리필(M=17..64) 패킹 직독 — 기존 함수 무수정 =====
// m16_fused_body와 같은 kb 순서·정수 MMA·accumulate 순서를 행마다 그대로 쓰되, 가중치 타일 디코드(tile_row_m16)
// 1회를 MT개의 16행 활성 타일이 공유한다 → 가중치 바이트 읽기·디코드 1/MT. 행 r의 결과는 같은 S의 m16_fused와 비트 동일.
// ptxas 실측(sm_86, (256,2)=128 레지스터 상한): MT=4는 spill 16 B 저장/104 B 적재(그룹) → 기각, MT=2는 0 spill.
// → M=33..64는 MT=2(m32) 커널을 32행씩 2회(가중치 읽기 m16 대비 1/2). smem(MT=2): sa 9,216 + spack 24,832 = 34,048 B.
namespace fq2 {
template<int MT>
union MxFusedSmem {
    struct {
        alignas(16) int sa[2][16 * MT][36];
        alignas(16) u32 spack[2][8 * (8 * 48 + 4)];
    } p;
    struct {
        alignas(16) float ep[16 * MT][128];
        u32 is_last;
    } end;
};

template<int C, int MT>
FQ2_INLINE void mx_fused_body(
    const void* streams, const float* rows, const u32* out_signs,
    const int8_t* a, const float* scales, const int* sums,
    float* y, float* part, u32* counters,
    u32 N, u32 K, u32 M, float unit, u32 rot_out, u32 S, u32 local_bx, u32 global_bx, MxFusedSmem<MT>& sm) {
    if constexpr (C == FQ2_CODE_PLAIN8 || fq2_words(C) % 4 != 0) {
        return;
    } else {
        u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
        u32 s = blockIdx.y, n0 = local_bx * 128;
        u32 nb = K / 128, per = (nb + S - 1) / S, b0 = s * per, b1 = min(nb, b0 + per);
        constexpr float centre = fq2_centre_s8(C);
        constexpr u32 W = fq2_words(C);
        constexpr u32 NQ = 8 * (W / 4);
        constexpr u32 KB_STRIDE = 8 * W + 4;
        const size_t stride_kb = size_t(N >> 4) * W;
        const u32* wbase_cta = static_cast<const u32*>(streams) + size_t(local_bx * 8) * W;

        auto issue_b = [&](u32 b_idx, u32 slot) {
            const uint4* src_kb = reinterpret_cast<const uint4*>(
                wbase_cta + size_t(8 * b_idx + warp) * stride_kb);
            uint4* dst_kb = reinterpret_cast<uint4*>(sm.p.spack[slot] + size_t(warp) * KB_STRIDE);
#pragma unroll
            for (u32 i = lane; i < NQ; i += 32) {
                cp16_cg(dst_kb + i, src_kb + i);
            }
#pragma unroll
            for (u32 i = tid; i < 128u * MT; i += 256) {
                const u32 arow = i >> 3, achunk = i & 7;
                const bool a_valid = arow < M;
                const void* asrc = a_valid
                    ? static_cast<const void*>(a + size_t(arow) * K + size_t(b_idx) * 128 + achunk * 16)
                    : static_cast<const void*>(a);
                cp16_ca_z(reinterpret_cast<uint4*>(sm.p.sa[slot][arow]) + achunk, asrc, a_valid ? 16u : 0u);
            }
            cp_commit();
        };

        float4 v0[MT], v1[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            v0[mt] = make_float4(0, 0, 0, 0);
            v1[mt] = make_float4(0, 0, 0, 0);
        }
        if (b0 < b1) {
            issue_b(b0, 0);
            cp_wait<0>();
            __syncthreads();
        }
#pragma unroll 1
        for (u32 b = b0; b < b1; ++b) {
            u32 slot = (b - b0) & 1;
            if (b + 1 < b1) issue_b(b + 1, slot ^ 1);
            const u32* sp_b = sm.p.spack[slot] + warp * W;
            int4 d0[MT], d1[MT];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                d0[mt] = make_int4(0, 0, 0, 0);
                d1[mt] = make_int4(0, 0, 0, 0);
            }
#pragma unroll
            for (u32 h = 0; h < 2; ++h) {
                u32 kb_local = 4 * h + t;
                const u32* tw = sp_b + kb_local * KB_STRIDE;
                uint4 w0 = tile_row_m16<C>(tw, int(g));
                uint4 w1 = tile_row_m16<C>(tw, int(g + 8));
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const uint4 al = reinterpret_cast<const uint4*>(sm.p.sa[slot][mt * 16 + g])[kb_local];
                    const uint4 ah = reinterpret_cast<const uint4*>(sm.p.sa[slot][mt * 16 + g + 8])[kb_local];
                    mma_act_w(d0[mt], al.x, ah.x, al.y, ah.y, w0.x, w0.y);
                    mma_act_w(d0[mt], al.z, ah.z, al.w, ah.w, w0.z, w0.w);
                    mma_act_w(d1[mt], al.x, ah.x, al.y, ah.y, w1.x, w1.y);
                    mma_act_w(d1[mt], al.z, ah.z, al.w, ah.w, w1.z, w1.w);
                }
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const u32 lo = mt * 16 + g;
                if (lo < M) {
                    u32 idx = lo * nb + b;
                    float sc = scales[idx]; int su = sums[idx];
                    v0[mt].x = accumulate(v0[mt].x, d0[mt].x, sc, centre, su);
                    v0[mt].y = accumulate(v0[mt].y, d0[mt].y, sc, centre, su);
                    v1[mt].x = accumulate(v1[mt].x, d1[mt].x, sc, centre, su);
                    v1[mt].y = accumulate(v1[mt].y, d1[mt].y, sc, centre, su);
                }
                if (lo + 8 < M) {
                    u32 idx = (lo + 8) * nb + b;
                    float sc = scales[idx]; int su = sums[idx];
                    v0[mt].z = accumulate(v0[mt].z, d0[mt].z, sc, centre, su);
                    v0[mt].w = accumulate(v0[mt].w, d0[mt].w, sc, centre, su);
                    v1[mt].z = accumulate(v1[mt].z, d1[mt].z, sc, centre, su);
                    v1[mt].w = accumulate(v1[mt].w, d1[mt].w, sc, centre, su);
                }
            }
            if (b + 1 < b1) {
                cp_wait<0>();
                __syncthreads();
            }
        }

        u32 c_local = warp * 16 + 2 * t;
        u32 col = lane * 4;
        float4 sr = read4(rows + n0 + col);
        sr.x *= unit; sr.y *= unit; sr.z *= unit; sr.w *= unit;

        if (S == 1) {
            __syncthreads();
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const u32 lo = mt * 16 + g;
                if (lo < M) {
                    sm.end.ep[lo][c_local] = v0[mt].x;     sm.end.ep[lo][c_local + 1] = v0[mt].y;
                    sm.end.ep[lo][c_local + 8] = v1[mt].x; sm.end.ep[lo][c_local + 9] = v1[mt].y;
                }
                if (lo + 8 < M) {
                    sm.end.ep[lo + 8][c_local] = v0[mt].z;     sm.end.ep[lo + 8][c_local + 1] = v0[mt].w;
                    sm.end.ep[lo + 8][c_local + 8] = v1[mt].z; sm.end.ep[lo + 8][c_local + 9] = v1[mt].w;
                }
            }
            __syncthreads();
            for (u32 m_row = warp; m_row < M; m_row += 8) {
                float4 acc = read4(sm.end.ep[m_row] + col);
                acc.x *= sr.x; acc.y *= sr.y; acc.z *= sr.z; acc.w *= sr.w;
                if (rot_out == 128) {
                    acc = signs4(fht128(acc), out_signs, n0 + col);
                    acc = make_float4(acc.x * norm128, acc.y * norm128, acc.z * norm128, acc.w * norm128);
                }
                *reinterpret_cast<float4*>(y + size_t(m_row) * N + n0 + col) = acc;
            }
            return;
        }

        // S >= 2: m16_fused와 같은 [S, M, 128] 타일 레이아웃 + 마지막 도착 블록 sp=0..S-1 고정순서 합산.
        float* ws = part + size_t(global_bx) * S * M * 128;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const u32 lo = mt * 16 + g;
            if (lo < M) {
                float* dst0 = ws + (s * M + lo) * 128 + c_local;
                dst0[0] = v0[mt].x; dst0[1] = v0[mt].y; dst0[8] = v1[mt].x; dst0[9] = v1[mt].y;
            }
            if (lo + 8 < M) {
                float* dst1 = ws + (s * M + lo + 8) * 128 + c_local;
                dst1[0] = v0[mt].z; dst1[1] = v0[mt].w; dst1[8] = v1[mt].z; dst1[9] = v1[mt].w;
            }
        }
        __syncthreads();
        if (tid == 0) {
            u32 old;
            asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                : "=r"(old) : "l"(counters + global_bx), "r"(S - 1) : "memory");
            sm.end.is_last = (old == S - 1) ? 1u : 0u;
        }
        __syncthreads();
        if (!sm.end.is_last) return;

        for (u32 m_row = warp; m_row < M; m_row += 8) {
            float4 acc = make_float4(0, 0, 0, 0);
            for (u32 sp = 0; sp < S; ++sp) {
                float4 p = __ldcg(reinterpret_cast<const float4*>(ws + (sp * M + m_row) * 128 + col));
                acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
            }
            acc.x *= sr.x; acc.y *= sr.y; acc.z *= sr.z; acc.w *= sr.w;
            if (rot_out == 128) {
                acc = signs4(fht128(acc), out_signs, n0 + col);
                acc = make_float4(acc.x * norm128, acc.y * norm128, acc.z * norm128, acc.w * norm128);
            }
            *reinterpret_cast<float4*>(y + size_t(m_row) * N + n0 + col) = acc;
        }
    }
}
template<int C> FQ2_INLINE void m32_fused_body(
    const void* st, const float* rw, const u32* os, const int8_t* a, const float* sc, const int* su,
    float* y, float* part, u32* ctr, u32 N, u32 K, u32 M, float unit, u32 rot, u32 S, u32 lbx, u32 gbx,
    MxFusedSmem<2>& sm) {
    mx_fused_body<C, 2>(st, rw, os, a, sc, su, y, part, ctr, N, K, M, unit, rot, S, lbx, gbx, sm);
}
} // namespace fq2

// 16바이트 단위 XOR 배치로 ldmatrix가 읽는 여덟 행의 뱅크를 분산한다.
namespace fq2 {
FQ2_INLINE u32 panel(u32 r, u32 k) { return r*8 + ((r&7)^k); }

FQ2_INLINE uint4 matrix4(const uint4* p, u32 row, u32 col) {
    u32 lane = threadIdx.x & 31;
    u32 addr = __cvta_generic_to_shared(p+panel(row+(lane&15),col+(lane>>4)));
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(addr));
    return v;
}

// 128 출력 × 64 토큰. 전문가 가중치는 64경로에서 한 번만 풀고,
// 일반 선형은 앞서 한 번 풀어 둔 행 우선 INT8을 사용한다.
template<bool Grouped>
FQ2_INLINE void prefill(const void* weights, const float* rows, const u32* signs,
                         const int8_t* a, const float* scales, const int* sums,
                         float* y, u32 N, u32 K, u32 M, u32 code, float unit,
                         u32 rot, const u32* slots, u32 shift) {
    __shared__ uint4 buf[2048];
    __shared__ float scale[64], offset[64];
    u32 tid = threadIdx.x, lane = tid&31, warp = tid/32;
    u32 n0 = blockIdx.x*128, m0 = Grouped ? 0 : blockIdx.y*64;
    u32 nr = (warp%4)*32, mr = (warp/4)*32;
    u32 B = K/128;
    u32 token = tid/8, kb = tid%8;
    u32 x0 = Grouped ? (token<M ? slots[token]>>shift : 0) : min(m0+token,M-1);
    u32 x1 = Grouped ? (token+32<M ? slots[token+32]>>shift : 0) : min(m0+token+32,M-1);
    u32 xs = Grouped ? (tid<M ? slots[tid]>>shift : 0) : min(m0+tid,M-1);
    float4 v[2][4] = {};
    float centre = fq2_centre_s8(code);
    for (u32 b=0; b<B; ++b) {
        if (tid<64) {
            scale[tid] = scales[xs*B+b];
            offset[tid] = centre*float(sums[xs*B+b]);
        }
        const uint4* ax = reinterpret_cast<const uint4*>(a)+8*b+kb;
        buf[1024+panel(token,kb)] = ax[x0*8*B];
        buf[1024+panel(token+32,kb)] = ax[x1*8*B];
#pragma unroll 1
        for (u32 l=0; l<4; ++l) {
            if (Grouped) {
                u32 r = tid%128, k = tid/128+2*l;
                buf[panel(r,k)] = load_row(weights,N,K,n0+r,b*8+k,code);
            } else {
                u32 r = token+32*l;
                buf[panel(r,kb)] = static_cast<const uint4*>(weights)[((n0+r)*B+b)*8+kb];
            }
        }
        __syncthreads();
        int4 d[2][4] = {};
#pragma unroll
        for (int k=0; k<8; k+=2) {
            uint4 w[2] = {matrix4(buf,nr,k),matrix4(buf,nr+16,k)};
#pragma unroll
            for (int j=0; j<4; j+=2) {
                uint4 x = matrix4(buf+1024,mr+8*j,k);
#pragma unroll
                for (int i=0; i<2; ++i) {
                    uint4 p = w[i];
                    int4& h = d[i][j];
                    int4& q = d[i][j+1];
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(h.x),"+r"(h.y),"+r"(h.z),"+r"(h.w)
                        : "r"(p.x),"r"(p.y),"r"(p.z),"r"(p.w),"r"(x.x),"r"(x.z));
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(q.x),"+r"(q.y),"+r"(q.z),"+r"(q.w)
                        : "r"(p.x),"r"(p.y),"r"(p.z),"r"(p.w),"r"(x.y),"r"(x.w));
                }
            }
        }
#pragma unroll
        for (int j=0; j<4; ++j) {
            u32 h = mr+j*8+(lane%4)*2;
#pragma unroll
            for (int i=0; i<2; ++i) {
                int4 p = d[i][j];
                float4& z = v[i][j];
                z.x = fmaf(scale[h],float(p.x)-offset[h],z.x);
                z.y = fmaf(scale[h+1],float(p.y)-offset[h+1],z.y);
                z.z = fmaf(scale[h],float(p.z)-offset[h],z.z);
                z.w = fmaf(scale[h+1],float(p.w)-offset[h+1],z.w);
            }
        }
        __syncthreads();
    }
    float* tile = reinterpret_cast<float*>(buf);
#pragma unroll
    for (int i=0; i<2; ++i) {
        u32 n = nr+i*16+lane/4;
        float s0 = rows[n0+n]*unit, s1 = rows[n0+n+8]*unit;
#pragma unroll
        for (int j=0; j<4; ++j) {
            u32 m = mr+8*j+(lane%4)*2;
            u32 off = panel(m,n/16)*16 + (n&15);
            u32 next = panel(m+1,n/16)*16 + (n&15);
            float4 z = v[i][j];
            tile[off] = z.x*s0; tile[next] = z.y*s0;
            tile[off+8] = z.z*s1; tile[next+8] = z.w*s1;
        }
    }
    __syncthreads();
    for (u32 i=warp; i<64 && m0+i<M; i+=8) {
        u32 out = Grouped ? slots[i] : m0+i;
        u32 col = lane*4;
        float4 z = read4(tile+panel(i,col/16)*16+(col&15));
        if (rot==128) {
            z = signs4(fht128(z),signs,n0+col);
            z = make_float4(z.x*norm128,z.y*norm128,z.z*norm128,z.w*norm128);
        }
        *reinterpret_cast<float4*>(y+size_t(out)*N+n0+col) = z;
    }
}
} // namespace fq2

// ───────────── Qwen4 디코드 Dense(M=1..8) 워프 스트리밍 커널 (Phase 2A) ─────────────
// 행·토큰별 FP 누산 순서를 이전 b64/small/(mma_s8+inverse)와 같게 둬 출력이 비트 동일하다.
//  nsl=4: K를 4개 블록 슬라이스로 나눠 슬라이스 안 순차 누산 후 ((s0+s1)+s2)+s3 (b64),
//  nsl=1: 블록 0..B-1 순차 누산 (small·mma_s8). 블록 안 정수 내적은 순서와 무관하게 정확하다.
// 같은 A8 입력·코드·K를 쓰는 투영 1~4개를 1런치로 묶는다(qkv+z, q+k+v+idx, gate+up, PLE key+value).
// 코드별 커널이라 런타임 코드 분기가 없다. 스트리밍은 kb마다 CTA의 연속 타일 구간을 워프들이 나눠 복사해
// DRAM에 연속 구간으로 보이게 하고(워프별 176 B 조각 대비 행 버퍼 효율), 블록당 배리어는 1회다.
// CTA 크기: rot=128(CTA 안 128행 역회전)은 8워프(stream), 그 밖의 대형 N은 2워프(stream2, SM 부하 균형).
namespace fq2 {
struct Q4dDesc {
    const void* w;
    const float* rows;
    const u32* osign;
    float* y;
    u32 n, cta_begin, rot, nsl;
    float unit;
    u32 pad;
};
struct Q4dArgs {
    const int8_t* a;
    const float* scales;
    const int* sums;
    u32 k, m, count, pad;
    Q4dDesc d[4];
};

template<int C> struct Q4d {
    static constexpr bool P8 = C == FQ2_CODE_PLAIN8;
    static constexpr u32 W = P8 ? 64 : fq2_words(C);      // 16×16 타일 u32 수(plain8: 16행 × 16 B)
    static constexpr u32 STAGE = 8 * W;                    // 워프 16행 × 128 K 블록의 u32 수(분할 커널 단)
    static constexpr u32 CH = P8 || W % 4 == 0 ? 4 : 2;    // cp.async 단위(u32): 16 B, 아니면 8 B
};

// 스트리밍 단 배치: CTA = WPC개 16행 타일. kb 한 줄 = WPC타일 연속(+4 u32 뱅크 패딩), 단 = 128 K 블록.
template<int C, int WPC> struct Q4dS {
    using G = Q4d<C>;
    static constexpr u32 KBS = WPC * G::W + 4;
    static constexpr u32 CSTAGE = G::P8 ? WPC * G::STAGE : 8 * KBS;
    static constexpr u32 NST = 3;                          // 단 수(실측 최적, CTA 48 KiB 이내)
};

FQ2_INLINE void cp8_ca(void* dst, const void* src) {
    u32 d = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(d), "l"(src));
}

// 블록 b(kb 8b..8b+7)의 16행 타일 rt를 워프 전용 단으로 비동기 복사한다.
// plain8은 행 r의 16 B 청크 c를 (r, c ^ 4(r&1))에 둬 LDS.128 읽기 뱅크 충돌을 없앤다.
template<int C>
FQ2_INLINE void q4d_issue(const void* w, u32 n, u32 k, u32 rt, u32 b, u32* dst) {
    using G = Q4d<C>;
    u32 lane = threadIdx.x & 31;
    if constexpr (G::P8) {
        const char* src = static_cast<const char*>(w) + size_t(rt) * 16 * k + size_t(b) * 128;
#pragma unroll
        for (u32 i = lane; i < 128; i += 32) {
            u32 r = i >> 3, c = i & 7;
            cp16_cg(dst + (r * 8 + (c ^ ((r & 1) << 2))) * 4, src + size_t(r) * k + c * 16);
        }
    } else {
        constexpr u32 Q = G::W / G::CH;
        const u32* src = static_cast<const u32*>(w) + (size_t(8 * b) * (n >> 4) + rt) * G::W;
        const size_t kbs = size_t(n >> 4) * G::W;
#pragma unroll
        for (u32 i = lane; i < 8 * Q; i += 32) {
            u32 kb = i / Q, c = i - kb * Q;
            if constexpr (G::CH == 4) cp16_cg(dst + kb * G::W + c * 4, src + kb * kbs + c * 4);
            else cp8_ca(dst + kb * G::W + c * 2, src + kb * kbs + c * 2);
        }
    }
    cp_commit();
}

// 스트리밍 단: 워프 w가 kb 8b+w, 8b+w+WPC, …의 WPC타일 연속 구간을 복사한다. plain8은 워프 자기 16행.
template<int C, int WPC>
FQ2_INLINE void q4d_issue_cta(const void* w, u32 n, u32 k, u32 cta, u32 b, u32* stage) {
    using G = Q4d<C>;
    using L = Q4dS<C, WPC>;
    const u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if constexpr (G::P8) {
        q4d_issue<C>(w, n, k, cta * WPC + warp, b, stage + warp * G::STAGE);
    } else {
        constexpr u32 Q = WPC * G::W / G::CH;  // kb 한 줄의 청크 수
#pragma unroll
        for (u32 kb = warp; kb < 8; kb += WPC) {
            const u32* src = static_cast<const u32*>(w) + (size_t(8 * b + kb) * (n >> 4) + cta * WPC) * G::W;
            u32* dst = stage + kb * L::KBS;
#pragma unroll
            for (u32 i = lane; i < Q; i += 32) {
                if constexpr (G::CH == 4) cp16_cg(dst + i * 4, src + i * 4);
                else cp8_ca(dst + i * 2, src + i * 2);
            }
        }
        cp_commit();
    }
}

// 타일 행 r 디코드(tile_row<C>와 같은 값). fq5p5(C=13)는 coarse 24비트 창 4개를 3워드 1회 로드로
// 뽑는다(C=9 경로와 같은 창, 결합은 fold(s·K0) + (s·K1 & 0x0f)). 나머지는 tile_row_m16.
template<int C>
FQ2_INLINE uint4 q4d_tile_row(const u32* w, int r) {
    if constexpr (C == FQ2_CODE_FQ5P5) {
        constexpr u32 k00 = FQ2_K0[0], k01 = FQ2_K0[1], k02 = FQ2_K0[2], k03 = FQ2_K0[3];
        constexpr u32 k10 = FQ2_K1[0], k11 = FQ2_K1[1], k12 = FQ2_K1[2], k13 = FQ2_K1[3];
        constexpr u32 nib = 0x0f0f0f0fu, mask24 = 0x00ffffffu, bias = 0x80808080u;
        int bit_end = 24 * (r + 1);
        int i2 = (bit_end - 1) >> 5;
        int i1 = i2 ? i2 - 1 : 11;
        int i0 = i1 ? i1 - 1 : 11;
        u32 sh = ((bit_end - 1) & 31) + 1;
        u32 w2 = w[i2], w1 = w[i1], w0 = w[i0];
        u32 hi = __funnelshift_lc(w2, w1, sh);
        u32 lo = __funnelshift_lc(w1, w0, sh);
        u32 s0 = __funnelshift_rc(hi, lo, 18) & mask24;
        u32 s1 = __funnelshift_rc(hi, lo, 12) & mask24;
        u32 s2 = __funnelshift_rc(hi, lo, 6) & mask24;
        u32 s3 = hi & mask24;
        u32 q0 = fold(s0 * k00) + ((s0 * k10) & nib);
        u32 q1 = fold(s1 * k01) + ((s1 * k11) & nib);
        u32 q2 = fold(s2 * k02) + ((s2 * k12) & nib);
        u32 q3 = fold(s3 * k03) + ((s3 * k13) & nib);
        u32 a = w[12 + 2 * r], b = w[13 + 2 * r];
        return make_uint4((3u * q0 + 4u * (a & nib)) ^ bias, (3u * q1 + 4u * ((a >> 4) & nib)) ^ bias,
                          (3u * q2 + 4u * (b & nib)) ^ bias, (3u * q3 + 4u * ((b >> 4) & nib)) ^ bias);
    } else {
        return tile_row_m16<C>(w, r);
    }
}

// sp = 워프 16행 타일의 kb 0 위치, KST = kb 간격(u32). plain8은 (행, 청크 ^ 4(행&1)) 배치.
template<int C, u32 KST>
FQ2_INLINE uint4 q4d_row(const u32* sp, u32 kb, u32 r) {
    if constexpr (Q4d<C>::P8) {
        uint4 v = reinterpret_cast<const uint4*>(sp)[r * 8 + (kb ^ ((r & 1) << 2))];
        constexpr u32 bias = 0x80808080u;
        return make_uint4(v.x ^ bias, v.y ^ bias, v.z ^ bias, v.w ^ bias);
    } else {
        return q4d_tile_row<C>(sp + kb * KST, int(r));
    }
}

// 워프 16행 × 128 K. a0/a1 = 토큰 g의 kb t·4+t 16 B. d0 = 행 2t·2t+1, d1 = 행 8+2t·9+2t (토큰 g).
template<int C, u32 KST>
FQ2_INLINE void q4d_mma(const u32* sp, uint4 a0, uint4 a1, int4& d0, int4& d1) {
    u32 lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    d0 = make_int4(0, 0, 0, 0);
    d1 = d0;
    uint4 w0 = q4d_row<C, KST>(sp, t, g), w1 = q4d_row<C, KST>(sp, t, g + 8);
    mma_act_w(d0, a0.x, 0u, a0.y, 0u, w0.x, w0.y);
    mma_act_w(d0, a0.z, 0u, a0.w, 0u, w0.z, w0.w);
    mma_act_w(d1, a0.x, 0u, a0.y, 0u, w1.x, w1.y);
    mma_act_w(d1, a0.z, 0u, a0.w, 0u, w1.z, w1.w);
    w0 = q4d_row<C, KST>(sp, 4 + t, g);
    w1 = q4d_row<C, KST>(sp, 4 + t, g + 8);
    mma_act_w(d0, a1.x, 0u, a1.y, 0u, w0.x, w0.y);
    mma_act_w(d0, a1.z, 0u, a1.w, 0u, w0.z, w0.w);
    mma_act_w(d1, a1.x, 0u, a1.y, 0u, w1.x, w1.y);
    mma_act_w(d1, a1.z, 0u, a1.w, 0u, w1.z, w1.w);
}

// 슬라이스 누산: 슬라이스 ks = 블록 [ks·B/nsl, (ks+1)·B/nsl)(b64와 같은 경계). 슬라이스가 끝나면
// tot에 고정 순서로 합친다(첫 슬라이스는 대입, 빈 슬라이스는 +0 — b64와 같은 연산).
struct Q4dChain {
    float4 v, tot;
    u32 ks, bnd, nsl, B;
    FQ2_INLINE Q4dChain(u32 nsl_, u32 B_) : v(make_float4(0, 0, 0, 0)), tot(v), ks(0), bnd(B_ / nsl_), nsl(nsl_), B(B_) {
        close(0);
    }
    FQ2_INLINE void add(int d0, int d1, int d2, int d3, float sc, float centre, int su) {
        v.x = accumulate(v.x, d0, sc, centre, su);
        v.y = accumulate(v.y, d1, sc, centre, su);
        v.z = accumulate(v.z, d2, sc, centre, su);
        v.w = accumulate(v.w, d3, sc, centre, su);
    }
    // 처리한 블록 수 done에서 끝나는 슬라이스를 모두 닫는다.
    FQ2_INLINE void close(u32 done) {
        while (ks < nsl && bnd == done) {
            if (ks == 0) {
                tot = v;
            } else {
                tot.x = tot.x + v.x; tot.y = tot.y + v.y; tot.z = tot.z + v.z; tot.w = tot.w + v.w;
            }
            v = make_float4(0, 0, 0, 0);
            ++ks;
            bnd = (ks + 1) * B / nsl;
        }
    }
    FQ2_INLINE void end(u32 b) { close(b + 1); }
};

FQ2_INLINE const Q4dDesc& q4d_desc(const Q4dArgs& A, u32& cta) {
    u32 bx = blockIdx.x, p = 0;
    if (A.count > 1 && bx >= A.d[1].cta_begin) p = 1;
    if (A.count > 2 && bx >= A.d[2].cta_begin) p = 2;
    if (A.count > 3 && bx >= A.d[3].cta_begin) p = 3;
    cta = bx - A.d[p].cta_begin;
    return A.d[p];
}

// tot × (rows·unit). 행 r0 = rt·16 + 2t (+1, +8, +9).
FQ2_INLINE float4 q4d_scale(const Q4dDesc& D, u32 r0, float4 tot) {
    const float u = D.unit;
    return make_float4(tot.x * (D.rows[r0] * u), tot.y * (D.rows[r0 + 1] * u),
                       tot.z * (D.rows[r0 + 8] * u), tot.w * (D.rows[r0 + 9] * u));
}

FQ2_INLINE void q4d_store(const Q4dDesc& D, u32 g, u32 r0, float4 o) {
    float* y = D.y + size_t(g) * D.n + r0;
    *reinterpret_cast<float2*>(y) = make_float2(o.x, o.y);
    *reinterpret_cast<float2*>(y + 8) = make_float2(o.z, o.w);
}

// 스트리밍: CTA = WPC개 16행 타일(워프마다 1개), K 전체를 NST단 협력 cp.async로 흘린다(블록당 배리어 1회).
// grid(Σ N/(16·WPC)), block 32·WPC. rot=128(WPC=8 전용)이면 CTA 128행 역회전까지 마친다(이전 inverse와 같은 연산).
template<int C, int WPC>
FQ2_INLINE void q4d_stream(const Q4dArgs& A, u32* smem) {
    using G = Q4d<C>;
    using L = Q4dS<C, WPC>;
    constexpr u32 NST = L::NST, KST = G::P8 ? 0 : L::KBS;
    constexpr float centre = fq2_centre_s8(C);
    u32 cta;
    const Q4dDesc& D = q4d_desc(A, cta);
    const u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const u32 rt = cta * WPC + warp, K = A.k, B = K >> 7, M = A.m, n = D.n;
    const void* w = D.w;
    const u32 wofs = G::P8 ? warp * G::STAGE : warp * G::W;  // 단 안 워프 16행 타일의 kb 0 위치
#pragma unroll
    for (u32 s = 0; s + 1 < NST; ++s) {
        if (s < B) q4d_issue_cta<C, WPC>(w, n, K, cta, s, smem + s * L::CSTAGE);
        else cp_commit();
    }
    const bool act = g < M;
    const u32 gm = act ? g : 0;
    const int8_t* ag = A.a + size_t(gm) * K + t * 16;
    const float* sg = A.scales + size_t(gm) * B;
    const int* ug = A.sums + size_t(gm) * B;
    uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0;
    float sc = 0.f;
    int su = 0;
    if (act) {
        a0 = __ldg(reinterpret_cast<const uint4*>(ag));
        a1 = __ldg(reinterpret_cast<const uint4*>(ag + 64));
        sc = sg[0];
        su = ug[0];
    }
    Q4dChain ch(D.nsl, B);
    u32 slot = 0;
#pragma unroll 1
    for (u32 b = 0; b < B; ++b) {
        uint4 n0 = make_uint4(0, 0, 0, 0), n1 = n0;
        float nsc = 0.f;
        int nsu = 0;
        if (act && b + 1 < B) {
            n0 = __ldg(reinterpret_cast<const uint4*>(ag + (b + 1) * 128));
            n1 = __ldg(reinterpret_cast<const uint4*>(ag + (b + 1) * 128 + 64));
            nsc = sg[b + 1];
            nsu = ug[b + 1];
        }
        cp_wait<NST - 2>();
        __syncthreads();  // 블록 b 전원 도착 + 블록 b-1 소비 완료 → 그 단에 b+NST-1 발행
        const u32 nb = b + NST - 1;
        if (nb < B) q4d_issue_cta<C, WPC>(w, n, K, cta, nb, smem + (slot == 0 ? NST - 1 : slot - 1) * L::CSTAGE);
        else cp_commit();
        int4 d0, d1;
        q4d_mma<C, KST>(smem + slot * L::CSTAGE + wofs, a0, a1, d0, d1);
        if (act) ch.add(d0.x, d0.y, d1.x, d1.y, sc, centre, su);
        ch.end(b);
        a0 = n0; a1 = n1; sc = nsc; su = nsu;
        slot = slot + 1 == NST ? 0 : slot + 1;
    }
    cp_wait<0>();
    const u32 r0 = rt * 16 + 2 * t;
    const float4 o = q4d_scale(D, r0, ch.tot);
    if (WPC != 8 || D.rot != 128) {
        if (act) q4d_store(D, g, r0, o);
        return;
    }
    __syncthreads();
    float* ep = reinterpret_cast<float*>(smem);  // [토큰 8][행 128]
    if (act) {
        float* e = ep + g * 128 + warp * 16 + 2 * t;
        e[0] = o.x; e[1] = o.y; e[8] = o.z; e[9] = o.w;
    }
    __syncthreads();
    if (warp < M) inverse(ep + warp * 128, D.y + size_t(warp) * n, D.osign, cta * 128);
}

// K 분할: CTA = 16행 타일 1개, 8워프가 B/8 블록씩 2단 cp.async로 정수 내적을 만들고
// 워프 0이 블록 0..B-1 순서로 부동소수 누산한다(rot=0, B%8==0, B<=32). grid(Σ N/16), block 256.
template<int C>
FQ2_INLINE void q4d_split(const Q4dArgs& A, u32* smem) {
    using G = Q4d<C>;
    constexpr float centre = fq2_centre_s8(C);
    u32 cta;
    const Q4dDesc& D = q4d_desc(A, cta);
    const u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const u32 rt = cta, K = A.k, B = K >> 7, M = A.m, n = D.n;
    const u32 per8 = B >> 3, b0 = warp * per8;
    const void* w = D.w;
    u32* st = smem + warp * (2 * G::STAGE);
    int4* dots = reinterpret_cast<int4*>(smem + 16 * G::STAGE);  // [B][32]
    q4d_issue<C>(w, n, K, rt, b0, st);
    if (per8 > 1) q4d_issue<C>(w, n, K, rt, b0 + 1, st + G::STAGE);
    else cp_commit();
    const bool act = g < M;
    const int8_t* ag = A.a + size_t(act ? g : 0) * K + t * 16;
#pragma unroll 1
    for (u32 i = 0; i < per8; ++i) {
        const u32 b = b0 + i;
        uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0;
        if (act) {
            a0 = __ldg(reinterpret_cast<const uint4*>(ag + b * 128));
            a1 = __ldg(reinterpret_cast<const uint4*>(ag + b * 128 + 64));
        }
        cp_wait<1>();
        __syncwarp();
        int4 d0, d1;
        q4d_mma<C, G::W>(st + (i & 1) * G::STAGE, a0, a1, d0, d1);
        dots[b * 32 + lane] = make_int4(d0.x, d0.y, d1.x, d1.y);
        __syncwarp();
        if (i + 2 < per8) q4d_issue<C>(w, n, K, rt, b + 2, st + (i & 1) * G::STAGE);
        else cp_commit();
    }
    cp_wait<0>();
    __syncthreads();
    if (warp || !act) return;
    const float* sg = A.scales + size_t(g) * B;
    const int* ug = A.sums + size_t(g) * B;
    Q4dChain ch(D.nsl, B);
#pragma unroll 4
    for (u32 b = 0; b < B; ++b) {
        int4 d = dots[b * 32 + lane];
        ch.add(d.x, d.y, d.z, d.w, sg[b], centre, ug[b]);
        ch.end(b);
    }
    const u32 r0 = rt * 16 + 2 * t;
    q4d_store(D, g, r0, q4d_scale(D, r0, ch.tot));
}
} // namespace fq2

// ───────────── Qwen4 디코드 MoE(M=1..8, 고유 전문가 합집합) 워프 스트리밍 커널 (Phase 2B) ─────────────
// fitq2_q4_moe_b128과 같은 (전문가, 토큰 슬롯) 대응·A 행(route 0 = 토큰, 1 = 슬롯)·K 2분할 누산((s0)+s1)·출력 위치라
// 출력이 비트 동일하다. CTA = (고유 전문가 슬롯 blockIdx.y, 출력 타일 blockIdx.x), 전문가 코드는 CTA 진입에서 1회 분기.
// 가중치는 q4d 스트리밍과 같은 kb행 협력 cp.async 3단. rot=128(gate_up)은 8워프 CTA(128행 역회전), rot=0(down)은 2워프 CTA.
namespace fq2 {
template<int C, int WPC>
FQ2_INLINE void q4d_moe_body(const uint64_t* table, u32 e, const int* slot, const int8_t* a, const float* scales,
                             const int* sums, float* y, u32 N, u32 K, u32 E, u32 rot_out, u32 route, u32* smem) {
    using G = Q4d<C>;
    using L = Q4dS<C, WPC>;
    constexpr u32 NST = L::NST, KST = G::P8 ? 0 : L::KBS;
    constexpr float centre = fq2_centre_s8(C);
    const void* w = reinterpret_cast<const void*>(table[e]);
    const float* rows = reinterpret_cast<const float*>(table[E + e]);
    const u32* osign = reinterpret_cast<const u32*>(table[2 * E + e]);
    const float unit = reinterpret_cast<const float*>(reinterpret_cast<const u32*>(table + 4 * E) + E)[e];
    const u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const u32 cta = blockIdx.x, rt = cta * WPC + warp, B = K >> 7;
    const u32 wofs = G::P8 ? warp * G::STAGE : warp * G::W;
#pragma unroll
    for (u32 s = 0; s + 1 < NST; ++s) {
        if (s < B) q4d_issue_cta<C, WPC>(w, N, K, cta, s, smem + s * L::CSTAGE);
        else cp_commit();
    }
    const int sl = slot[g];
    const bool act = sl >= 0;
    const u32 arow = act ? (route ? u32(sl) : g) : 0;
    const int8_t* ag = a + size_t(arow) * K + t * 16;
    const float* sg = scales + size_t(arow) * B;
    const int* ug = sums + size_t(arow) * B;
    uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0;
    float sc = 0.f;
    int su = 0;
    if (act) {
        a0 = __ldg(reinterpret_cast<const uint4*>(ag));
        a1 = __ldg(reinterpret_cast<const uint4*>(ag + 64));
        sc = sg[0];
        su = ug[0];
    }
    Q4dChain ch(2, B);
    u32 slot_i = 0;
#pragma unroll 1
    for (u32 b = 0; b < B; ++b) {
        uint4 n0 = make_uint4(0, 0, 0, 0), n1 = n0;
        float nsc = 0.f;
        int nsu = 0;
        if (act && b + 1 < B) {
            n0 = __ldg(reinterpret_cast<const uint4*>(ag + (b + 1) * 128));
            n1 = __ldg(reinterpret_cast<const uint4*>(ag + (b + 1) * 128 + 64));
            nsc = sg[b + 1];
            nsu = ug[b + 1];
        }
        cp_wait<NST - 2>();
        __syncthreads();
        const u32 nb = b + NST - 1;
        if (nb < B) q4d_issue_cta<C, WPC>(w, N, K, cta, nb, smem + (slot_i == 0 ? NST - 1 : slot_i - 1) * L::CSTAGE);
        else cp_commit();
        int4 d0, d1;
        q4d_mma<C, KST>(smem + slot_i * L::CSTAGE + wofs, a0, a1, d0, d1);
        if (act) ch.add(d0.x, d0.y, d1.x, d1.y, sc, centre, su);
        ch.end(b);
        a0 = n0; a1 = n1; sc = nsc; su = nsu;
        slot_i = slot_i + 1 == NST ? 0 : slot_i + 1;
    }
    cp_wait<0>();
    const u32 r0 = rt * 16 + 2 * t;
    const float4 o = make_float4(ch.tot.x * (rows[r0] * unit), ch.tot.y * (rows[r0 + 1] * unit),
                                 ch.tot.z * (rows[r0 + 8] * unit), ch.tot.w * (rows[r0 + 9] * unit));
    if (WPC != 8 || rot_out != 128) {
        if (act) {
            float* yo = y + size_t(sl) * N + r0;
            *reinterpret_cast<float2*>(yo) = make_float2(o.x, o.y);
            *reinterpret_cast<float2*>(yo + 8) = make_float2(o.z, o.w);
        }
        return;
    }
    __syncthreads();
    float* ep = reinterpret_cast<float*>(smem);  // [토큰 8][행 128]
    if (act) {
        float* q = ep + g * 128 + warp * 16 + 2 * t;
        q[0] = o.x; q[1] = o.y; q[8] = o.z; q[9] = o.w;
    }
    __syncthreads();
    if (slot[warp] >= 0) inverse(ep + warp * 128, y + size_t(slot[warp]) * N, osign, cta * 128);
}
// FITQ2 전문가에는 plain8이 없다(호스트가 plain8 전문가가 있으면 fitq2_q4_moe_b128_kernel로 보낸다).
template<int C> FQ2_INLINE void q4d_moe8(const uint64_t* tb, u32 e, const int* sl, const int8_t* a, const float* sc,
    const int* su, float* y, u32 N, u32 K, u32 E, u32 ro, u32 rt, u32* sm) {
    if constexpr (C != FQ2_CODE_PLAIN8) q4d_moe_body<C, 8>(tb, e, sl, a, sc, su, y, N, K, E, ro, rt, sm);
}
template<int C> FQ2_INLINE void q4d_moe2(const uint64_t* tb, u32 e, const int* sl, const int8_t* a, const float* sc,
    const int* su, float* y, u32 N, u32 K, u32 E, u32 ro, u32 rt, u32* sm) {
    if constexpr (C != FQ2_CODE_PLAIN8) q4d_moe_body<C, 2>(tb, e, sl, a, sc, su, y, N, K, E, ro, rt, sm);
}

// 슬롯 표(토큰 t → t*8+k 또는 -1)는 moe_b128과 같은 규칙으로 만든다.
FQ2_INLINE bool q4d_moe_slots(const u32* ids, const u32* uids, const u32* umask, const u32* n_uniq, u32 E,
                              u32& e, int* slot) {
    if (blockIdx.y >= *n_uniq) return false;
    e = uids[blockIdx.y];
    if (e >= E) return false;
    if (threadIdx.x < 8) {
        const u32 tid = threadIdx.x, mask = umask[blockIdx.y];
        int sl = -1;
        if ((mask >> tid) & 1u) {
            for (u32 k = 0; k < 8; ++k) {
                if (ids[tid * 8 + k] == e) { sl = int(tid * 8 + k); break; }
            }
        }
        slot[tid] = sl;
    }
    __syncthreads();
    return true;
}
} // namespace fq2
