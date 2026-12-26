// FITQ 2.0 청크 프리필 전용 커널(트랙 G). fitq2_sm86.cu의 프리필 GEMM과 수치가 비트 단위로 같다:
// 128 K 블록마다 정수 내적을 끝까지 구한 뒤 FP32 fmaf를 K 블록 순서대로 누산하는 규칙을 그대로 지킨다.
// 바뀐 것은 메모리 파이프라인뿐이다(cp.async 2단 버퍼·단일 barrier + 가중치 레지스터 선적재 + 스케일 MMA 전 선발행).
#include "fitq2_sm86.cuh"

namespace fq2p {
using fq2::u32;
constexpr float norm128 = 0.08838834764831844f;
constexpr u32 full = 0xffffffffu;

FQ2_INLINE float stepx(float x, int d) {
    float y = __shfl_xor_sync(full, x, d);
    return (threadIdx.x & d) ? y - x : x + y;
}
FQ2_INLINE void bfly(float& a, float& b) { float x = a; a = x + b; b = x - b; }
FQ2_INLINE float4 fht128(float4 x) {
    bfly(x.x,x.y); bfly(x.z,x.w);
    bfly(x.x,x.z); bfly(x.y,x.w);
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        x.x = stepx(x.x,d); x.y = stepx(x.y,d);
        x.z = stepx(x.z,d); x.w = stepx(x.w,d);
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
FQ2_INLINE u32 panel(u32 r, u32 k) { return r*8 + ((r&7)^k); }

FQ2_INLINE uint4 matrix4(const uint4* p, u32 row, u32 col) {
    u32 lane = threadIdx.x & 31;
    u32 addr = __cvta_generic_to_shared(p+panel(row+(lane&15),col+(lane>>4)));
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(addr));
    return v;
}
FQ2_INLINE void cp16(uint4* dst, const void* src) {
    u32 d = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src));
}
FQ2_INLINE void commit() { asm volatile("cp.async.commit_group;"); }
template<int N> FQ2_INLINE void wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }

// 한 단(stage) = W 128행 × 128 K (1024 uint4) + A MT행 × 128 K (8·MT uint4). MT=64: 2단 48 KiB, MT=32: 2단 40 KiB.
template<u32 MT> constexpr u32 STAGE = 1024 + 8*MT;

// 코드가 컴파일 시간에 정해진 행 디코드(fq2::load_row의 런타임 switch 제거). 수치는 load_row와 같다.
template<u32 C>
FQ2_INLINE uint4 load_row_c(const void* streams, u32 n, u32 k, u32 r, u32 kb) {
    if constexpr (C == FQ2_CODE_PLAIN8) {
        uint4 v = static_cast<const uint4*>(streams)[size_t(r)*(k >> 4) + kb];
        constexpr u32 b = 0x80808080u;
        return make_uint4(v.x ^ b, v.y ^ b, v.z ^ b, v.w ^ b);
    } else {
        const u32* w = static_cast<const u32*>(streams) + (size_t(kb)*(n >> 4) + (r >> 4))*fq2_words(C);
        return fq2::tile_row<C>(w, int(r & 15));
    }
}

// 128 출력 × MT 토큰(MT=64 또는 32). 워프 8개가 32 출력 × MT/2 토큰씩 맡는다.
// 트랙 G-3 실측: MT=32(119 regs, SM당 2블록)는 16K 5,943 tok/s로 MT=64+스위즐(6,086)보다 느려 채택하지 않았다
// (점유율보다 128 K 블록당 MMA 밀도·W 타일 재사용이 지배). 템플릿만 남겨 둔다.
// Grouped면 전문가 가중치(코드 C)를 레지스터로 미리 디코드해 두고 다음 단에 쓴다.
template<bool Grouped, u32 MT, u32 C = 0>
FQ2_INLINE void gemm(uint4* buf, const void* weights, const float* rows, const u32* signs,
                     const int8_t* a, const float* scales, const int* sums,
                     float* y, u32 N, u32 K, u32 M, u32 code, float unit,
                     u32 rot, const u32* slots, u32 shift, u32 bn, u32 bm) {
    constexpr u32 J = MT/16, S = STAGE<MT>;
    u32 tid = threadIdx.x, lane = tid&31, warp = tid/32;
    u32 n0 = bn*128, m0 = Grouped ? 0 : bm*MT;
    u32 nr = (warp%4)*32, mr = (warp/4)*(MT/2);
    u32 B = K/128;
    u32 token = tid/8, kb = tid%8;
    u32 x0 = Grouped ? (token<M ? slots[token]>>shift : 0) : min(m0+token,M-1);
    u32 x1 = Grouped ? (token+32<M ? slots[token+32]>>shift : 0) : min(m0+token+32,M-1);
    // 이 스레드가 에필로그에서 쓰는 토큰 8개의 A 행(스케일·합 조회용).
    auto srow = [&](u32 e) -> u32 {
        u32 h = mr+(e/2)*8+(lane%4)*2+(e&1);
        return Grouped ? (h<M ? slots[h]>>shift : 0) : min(m0+h,M-1);
    };
    const uint4* ax = reinterpret_cast<const uint4*>(a);
    float centre = fq2_centre_s8(code);
    float4 v[2][J] = {};
    uint4 wr[4];
    auto load_w = [&](u32 b) {
#pragma unroll
        for (u32 l=0; l<4; ++l) {
            u32 r = tid%128, k = tid/128+2*l;
            wr[l] = load_row_c<C>(weights,N,K,n0+r,b*8+k);
        }
    };
    auto issue = [&](u32 b, uint4* s) {
        cp16(s+1024+panel(token,kb), ax + size_t(x0)*8*B + 8*b + kb);
        if (MT == 64) cp16(s+1024+panel(token+32,kb), ax + size_t(x1)*8*B + 8*b + kb);
        if (!Grouped) {
#pragma unroll
            for (u32 l=0; l<4; ++l) {
                u32 r = token+32*l;
                cp16(s+panel(r,kb), static_cast<const uint4*>(weights) + (size_t(n0+r)*B+b)*8+kb);
            }
        }
        commit();
    };
    auto store_w = [&](uint4* s) {
#pragma unroll
        for (u32 l=0; l<4; ++l) {
            u32 r = tid%128, k = tid/128+2*l;
            s[panel(r,k)] = wr[l];
        }
    };
    // 에필로그 토큰 행(상수)을 루프 밖에서 한 번만 구한다(Grouped는 slots 글로벌 조회 제거).
    u32 ro[2*J];
#pragma unroll
    for (u32 e=0; e<2*J; ++e) ro[e] = srow(e);
    if (Grouped) { load_w(0); store_w(buf); }
    issue(0, buf);
    // 2단 버퍼 + 단일 barrier: 루프 머리의 barrier가 직전 단 계산 종료를 보장하므로
    // 그 직후 다음 슬롯에 A(cp.async)·W(store_w)를 써도 안전하다.
    for (u32 b=0; b<B; ++b) {
        uint4* cur = buf + (b&1)*S;
        uint4* nxt = buf + ((b+1)&1)*S;
        bool more = b+1 < B;
        wait<0>();
        __syncthreads();
        if (more) {
            issue(b+1, nxt);
            if (Grouped) load_w(b+1);
        }
        // 스케일·합은 MMA 전에 발행해 MMA 동안 지연을 숨긴다(128 K마다의 동기 조회 스톨 제거).
        float sc[2*J]; int su[2*J];
#pragma unroll
        for (u32 e=0; e<2*J; ++e) {
            size_t i0 = size_t(ro[e])*B + b;
            sc[e] = __ldg(scales+i0);
            su[e] = __ldg(sums+i0);
        }
        int4 d[2][J] = {};
#pragma unroll
        for (int k=0; k<8; k+=2) {
            uint4 w[2] = {matrix4(cur,nr,k),matrix4(cur,nr+16,k)};
#pragma unroll
            for (int j=0; j<int(J); j+=2) {
                uint4 x = matrix4(cur+1024,mr+8*j,k);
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
        if (Grouped && more) store_w(nxt);
#pragma unroll
        for (int j=0; j<int(J); ++j) {
            float s0 = sc[2*j], s1 = sc[2*j+1];
            float o0 = centre*float(su[2*j]), o1 = centre*float(su[2*j+1]);
#pragma unroll
            for (int i=0; i<2; ++i) {
                int4 p = d[i][j];
                float4& z = v[i][j];
                z.x = fmaf(s0,float(p.x)-o0,z.x);
                z.y = fmaf(s1,float(p.y)-o1,z.y);
                z.z = fmaf(s0,float(p.z)-o0,z.z);
                z.w = fmaf(s1,float(p.w)-o1,z.w);
            }
        }
    }
    __syncthreads();
    float* tile = reinterpret_cast<float*>(buf);
#pragma unroll
    for (int i=0; i<2; ++i) {
        u32 n = nr+i*16+lane/4;
        float s0 = rows[n0+n]*unit, s1 = rows[n0+n+8]*unit;
#pragma unroll
        for (int j=0; j<int(J); ++j) {
            u32 m = mr+8*j+(lane%4)*2;
            u32 o = panel(m,n/16)*16 + (n&15);
            u32 nx = panel(m+1,n/16)*16 + (n&15);
            float4 z = v[i][j];
            tile[o] = z.x*s0; tile[nx] = z.y*s0;
            tile[o+8] = z.z*s1; tile[nx+8] = z.w*s1;
        }
    }
    __syncthreads();
    for (u32 i=warp; i<MT && m0+i<M; i+=8) {
        u32 out = Grouped ? slots[i] : m0+i;
        u32 col = lane*4;
        float4 z = *reinterpret_cast<const float4*>(tile+panel(i,col/16)*16+(col&15));
        if (rot==128) {
            z = signs4(fht128(z),signs,n0+col);
            z = make_float4(z.x*norm128,z.y*norm128,z.z*norm128,z.w*norm128);
        }
        *reinterpret_cast<float4*>(y+size_t(out)*N+n0+col) = z;
    }
}
} // namespace fq2p

using fq2p::u32;

// Dense: grid(N/128, ceil(M/MT)), block(256). 블록 순서를 M 타일 8개 묶음 단위로 재배열해(그룹 스위즐)
// 동시에 도는 블록들이 같은 W 타일을 L2에서 공유하게 한다(W가 L2 6 MiB보다 크면 M 타일마다 DRAM 재독).
template<u32 MT>
FQ2_INLINE void dense(const int8_t* w, const float* rows, const u32* signs, const int8_t* a,
    const float* scales, const int* sums, float* y, u32 N, u32 K, u32 M, u32 code, float unit, u32 rot) {
    __shared__ uint4 buf[2*fq2p::STAGE<MT>];
    constexpr u32 G = 8;
    u32 tn = gridDim.x, tm = gridDim.y, L = blockIdx.y*tn + blockIdx.x;
    u32 first = (L/(G*tn))*G, gs = min(tm-first, G), r = L%(G*tn);
    fq2p::gemm<false,MT>(buf,w,rows,signs,a,scales,sums,y,N,K,M,code,unit,rot,nullptr,0,r/gs,first+r%gs);
}
extern "C" __global__ void __launch_bounds__(256) fitq2_pf_dense_kernel(
    const int8_t* w, const float* rows, const u32* signs, const int8_t* a,
    const float* scales, const int* sums, float* y, u32 N, u32 K, u32 M,
    u32 code, float unit, u32 rot) {
    dense<64>(w,rows,signs,a,scales,sums,y,N,K,M,code,unit,rot);
}

// fitq2_q4_grouped_kernel과 같은 인자·그리드.
extern "C" __global__ void __launch_bounds__(256) fitq2_pf_grouped_kernel(
    const uint64_t* table, const int4* wl, const int* count, const u32* sorted,
    const int8_t* a, const float* scales, const int* sums, float* y, u32 N, u32 K, u32 route) {
    if (blockIdx.y >= *count) return;
    int4 work = wl[blockIdx.y];
    u32 e = work.x;
    __shared__ uint4 buf[2*fq2p::STAGE<64>];
    const u32* codes = reinterpret_cast<const u32*>(table+4*256);
    const float* units = reinterpret_cast<const float*>(codes+256);
    const void* w = reinterpret_cast<const void*>(table[e]);
    const float* rows = reinterpret_cast<const float*>(table[256+e]);
    const u32* signs = reinterpret_cast<const u32*>(table[512+e]);
    u32 code = codes[e], rot = route ? 0 : 128, shift = route ? 0 : 3;
    const u32* slots = sorted+work.y;
    float unit = units[e];
    switch (code) {
#define FQ2P_CASE(I) case I: fq2p::gemm<true,64,I>(buf,w,rows,signs,a,scales,sums,y,N,K,work.z,code,unit,rot,slots,shift,blockIdx.x,0); break
        FQ2P_CASE(0); FQ2P_CASE(1); FQ2P_CASE(2); FQ2P_CASE(3); FQ2P_CASE(4);
        FQ2P_CASE(5); FQ2P_CASE(6); FQ2P_CASE(7); FQ2P_CASE(8); FQ2P_CASE(9);
        FQ2P_CASE(10); FQ2P_CASE(11); FQ2P_CASE(12); FQ2P_CASE(13); FQ2P_CASE(14); FQ2P_CASE(15);
#undef FQ2P_CASE
    }
}
