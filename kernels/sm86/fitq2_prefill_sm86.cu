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

FQ2_INLINE void mma_pair(int4& h, int4& q, uint4 p, uint4 x) {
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

FQ2_INLINE uint4 signed8(uint4 v) {
    constexpr u32 mask = 0x80808080u;
    return make_uint4(v.x ^ mask, v.y ^ mask, v.z ^ mask, v.w ^ mask);
}

// 한 단(stage) = W 128행 × 128 K (1024 uint4) + A MT행 × 128 K (8·MT uint4). MT=64: 2단 48 KiB, MT=32: 2단 40 KiB.
template<u32 MT> constexpr u32 STAGE = 1024 + 8*MT;

// 타일 포인터 w가 주어졌을 때 r_in_tile(0..15) 행을 디코드(C<=FQ4P5는 2(q-centre) 변환 포함).
// SMEM 패킹 버퍼에서도 동일하게 호출 가능(글로벌 메모리 접근 0).
template<u32 C>
FQ2_INLINE uint4 decode_tile_row_c(const u32* w, u32 i) {
    uint4 v;
    if constexpr (C == 9 || C == 8 || C == 10) {
        // 16개 레인이 16행의 coarse 비트를 한 번씩 읽고 이전 행을 회전 공유한다.
        constexpr u32 bits = C == 9 ? 24 : 32;
        u32 cur = C == 9 ? fq2::window<12, 24>(w, (i + 1) * 24) : w[i];
        u32 prev = __shfl_sync(full, cur, (i + 15) & 15, 16);
        u32 f = C == 8 ? w[16 + i / 2] >> (4 * (i & 1)) : w[bits / 2 + i];
        auto field = [&](u32 j, u32 k0, u32 k1) {
            u32 d = (j + 1) * (bits / 4);
            u32 st = __funnelshift_lc(cur << (32 - bits), prev, d) & (0xffffffffu >> (32 - bits));
            u32 q = fq2::fold(st * k0);
            if (C == 10) q += (st * k1) & 0x0f0f0f0fu;
            return q + (C == 8 ? ((f >> j) & 0x01010101u) * 8 : ((f >> (j * 2)) & 0x03030303u) * 4);
        };
        constexpr u32 k00 = FQ2_K0[0], k01 = FQ2_K0[1], k02 = FQ2_K0[2], k03 = FQ2_K0[3];
        constexpr u32 k10 = FQ2_K1[0], k11 = FQ2_K1[1], k12 = FQ2_K1[2], k13 = FQ2_K1[3];
        v = make_uint4(field(0, k00, k10), field(1, k01, k11), field(2, k02, k12), field(3, k03, k13));
    } else {
        v = fq2::tile_row<C>(w, int(i));
    }
    // fq0p5..fq4p5는 q∈[0,57]이다. 2(q−centre)를 각 바이트에 정확히 담아
    // MMA 자체에서 중심을 제거한다. 부호 비트 변환 전에는 바이트 간 올림이 없다.
    if constexpr (C <= FQ2_CODE_FQ4P5) {
        constexpr u32 bias = (128u - u32(2 * fq2_centre_s8(C))) * 0x01010101u;
        return signed8(make_uint4(2 * v.x + bias, 2 * v.y + bias, 2 * v.z + bias, 2 * v.w + bias));
    }
    return v;
}

// 코드가 컴파일 시간에 정해진 행 디코드(fq2::load_row의 런타임 switch 제거). 수치는 load_row와 같다.
template<u32 C>
FQ2_INLINE uint4 load_row_c(const void* streams, u32 n, u32 k, u32 r, u32 kb) {
    if constexpr (C == FQ2_CODE_PLAIN8) {
        uint4 v = static_cast<const uint4*>(streams)[size_t(r)*(k >> 4) + kb];
        constexpr u32 b = 0x80808080u;
        return make_uint4(v.x ^ b, v.y ^ b, v.z ^ b, v.w ^ b);
    } else {
        const u32* w = static_cast<const u32*>(streams) + (size_t(kb)*(n >> 4) + (r >> 4))*fq2_words(C);
        return decode_tile_row_c<C>(w, r & 15);
    }
}

// 128 출력 × MT 토큰(MT=64 또는 32). 워프 8개가 32 출력 × MT/2 토큰씩 맡는다.
// 트랙 G-3 실측: MT=32(119 regs, SM당 2블록)는 16K 5,943 tok/s로 MT=64+스위즐(6,086)보다 느려 채택하지 않았다
// (점유율보다 128 K 블록당 MMA 밀도·W 타일 재사용이 지배). 템플릿만 남겨 둔다.
// Grouped면 전문가 가중치(코드 C)를 레지스터로 미리 디코드해 두고 다음 단에 쓴다.
// Packed(dense 전용): W를 언팩 사본(DRAM) 대신 패킹 스트림에서 load_row_c<C>로 직접 디코드해 SMEM 2단 버퍼에 적재한다.
// C<=FQ4P5는 load_row_c가 2(q−centre)를 내므로 정수 내적 ×0.5가 언팩 경로의 (q·a − centre·Σa)와 정확히 같다(비트 동일).
template<bool Grouped, u32 MT, u32 C = 0, bool Packed = false>
FQ2_INLINE void gemm(uint4* buf, const void* weights, const float* rows, const u32* signs,
                     const int8_t* a, const float* scales, const int* sums,
                     float* y, u32 N, u32 K, u32 M, u32 code, float unit,
                     u32 rot, const u32* slots, u32 shift, u32 bn, u32 bm, const float2* meta = nullptr, u32 stride = 0) {
    constexpr u32 NT = (C == FQ2_CODE_PLAIN8 && !Packed) ? 64 : 128;
    constexpr bool Half = Packed && C <= FQ2_CODE_FQ4P5;
    constexpr u32 J = Grouped ? 2 : NT/32, W = NT*8, S = Grouped ? 1024 : W+8*MT, NW = Grouped ? 2 : 4, T = Grouped ? 2 : 1;
    u32 tid = threadIdx.x, lane = tid&31, warp = tid/32;
    u32 n0 = bn*NT, m0 = Grouped ? 0 : bm*MT;
    u32 nr = (warp%(NT/32))*32, mr = (warp/(NT/32))*(J*8);
    u32 B = K/128;
    u32 token = tid/8, kb = tid%8;
    auto input = [&](u32 r) {
        if (!Grouped) return min(m0+r,M-1);
        if (r>=M) return 0u;
        return shift ? slots[r]>>3 : bm+r;
    };
    u32 x0 = input(token);
    u32 x1 = input(token+32);
    u32 x2 = input(token+64);

    // 이 스레드가 에필로그에서 쓰는 토큰 8개의 A 행(스케일·합 조회용).
    auto srow = [&](u32 e) -> u32 {
        u32 h = mr+(e/2)*8+(lane%4)*2+(e&1);
        return Grouped ? (h<M ? slots[h]>>shift : 0) : min(m0+h,M-1);
    };
    const uint4* ax = reinterpret_cast<const uint4*>(a);
    float centre = fq2_centre_s8((C == FQ2_CODE_PLAIN8 || Packed) ? C : code);
    float4 v[T][2][J] = {};
    uint4 wr[NW];
    auto load_w = [&](u32 b) {
        u32 r = tid%128;
        if constexpr (Packed) {
#pragma unroll
            for (u32 l=0; l<NW; ++l) wr[l] = load_row_c<C>(weights,N,K,n0+r,b*8+tid/128+(8/NW)*l);
            return;
        }
        switch (code) {
#define PF_LOAD(I) case I: \
            _Pragma("unroll") for (u32 l=0; l<NW; ++l) \
                wr[l] = load_row_c<I>(weights,N,K,n0+r,b*8+tid/128+(8/NW)*l); \
            break
            PF_LOAD(0); PF_LOAD(1); PF_LOAD(2); PF_LOAD(3); PF_LOAD(4);
            PF_LOAD(5); PF_LOAD(6); PF_LOAD(7); PF_LOAD(8); PF_LOAD(9);
            PF_LOAD(10); PF_LOAD(11); PF_LOAD(12); PF_LOAD(13); PF_LOAD(14); PF_LOAD(15);
#undef PF_LOAD
        }
    };
    auto issue = [&](u32 b, uint4* s) {
        cp16(s+W+panel(token,kb), ax + x0*8*B + 8*b + kb);
        if (!Grouped) cp16(s+W+panel(token+32,kb), ax + x1*8*B + 8*b + kb);
        if (Grouped && M>64) {
            cp16(s+W+panel(token+64,kb), ax + x2*8*B + 8*b + kb);

        }
        if (!Grouped && !Packed) {
#pragma unroll
            for (u32 l=0; l<J; ++l) {
                u32 r = token+32*l;
                cp16(s+panel(r,kb), static_cast<const uint4*>(weights) + (size_t(n0+r)*B+b)*8+kb);
            }
        }
        commit();
    };
    auto store_w = [&](uint4* s) {
#pragma unroll
        for (u32 l=0; l<NW; ++l) {
            u32 r = tid%128, k = tid/128+(8/NW)*l;
            s[panel(r,k)] = wr[l];
        }
    };
    // 에필로그 토큰 행(상수)을 루프 밖에서 한 번만 구한다(Grouped는 slots 글로벌 조회 제거).
    u32 ro[2*J];
#pragma unroll
    for (u32 e=0; e<2*J; ++e) ro[e] = srow(e);
    issue(0, buf);
    if (Grouped || Packed) { load_w(0); store_w(buf); }
    // 2단 버퍼 + 단일 barrier: 루프 머리의 barrier가 직전 단 계산 종료를 보장하므로
    // 그 직후 다음 슬롯에 A(cp.async)·W(store_w)를 써도 안전하다.
#pragma unroll 1
    for (u32 b=0; b<B; ++b) {
        uint4* cur = buf + (b&1)*S;
        uint4* nxt = buf + ((b+1)&1)*S;
        bool more = b+1 < B;
        wait<0>();
        __syncthreads();
        if (more) {
            issue(b+1, nxt);
            
        }
#pragma unroll
        for (int part=0; part<int(T); ++part) {
        if (part==1 && M<=64) continue;
        // 스케일·합은 MMA 전에 발행해 MMA 동안 지연을 숨긴다(128 K마다의 동기 조회 스톨 제거).
        float sc[2*J], off[2*J];
#pragma unroll
        for (u32 e=0; e<2*J; ++e) {
            u32 i0 = ro[e]*B + b;
            if (Grouped) {
                u32 h = mr+(e/2)*8+(lane%4)*2+(e&1);
                float2 t = __ldg(meta + b*stride + min(h+64*part,M-1));
                sc[e] = t.x;
                off[e] = C == 1 ? 0.f : t.y;
            } else {
                sc[e] = __ldg(scales+i0);
                off[e] = (C == FQ2_CODE_PLAIN8 || Half) ? 0 : centre*float(__ldg(sums+i0));
            }
        }
        if ((Grouped || Packed) && !part && more) load_w(b+1);
        int4 d[2][J] = {};
#pragma unroll
        for (int k=0; k<8; k+=2) {
            uint4* ws = Grouped ? buf : cur;
            uint4 w[2] = {matrix4(ws,nr,k),matrix4(ws,nr+16,k)};
#pragma unroll
            for (int j=0; j<int(J); j+=2) {
                uint4 x = matrix4(cur+W,mr+8*j+64*part,k);
#pragma unroll
                for (int i=0; i<2; ++i) {
                    uint4 p = (!Grouped && !Packed && C == FQ2_CODE_PLAIN8) ? signed8(w[i]) : w[i];
                    int4& h = d[i][j];
                    int4& q = d[i][j+1];
                    mma_pair(h, q, p, x);
                }
            }
        }
        if (Grouped && more && (part==1 || M<=64)) {
            __syncthreads();
            store_w(buf);
        }
        // 다음 단 W: 직전 단(nxt) 계산은 루프 머리 barrier에서 끝났으므로 바로 써도 안전하다.
        if (Packed && more) store_w(nxt);
#pragma unroll
        for (int j=0; j<int(J); ++j) {
            float s0 = sc[2*j], s1 = sc[2*j+1];
            float o0 = off[2*j], o1 = off[2*j+1];
#pragma unroll
            for (int i=0; i<2; ++i) {
                int4 p = d[i][j];
                float4& z = v[part][i][j];
                constexpr float hs = Half ? 0.5f : 1.f;
                z.x = fmaf(s0,float(p.x)*hs-o0,z.x);
                z.y = fmaf(s1,float(p.y)*hs-o1,z.y);
                z.z = fmaf(s0,float(p.z)*hs-o0,z.z);
                z.w = fmaf(s1,float(p.w)*hs-o1,z.w);
            }
        }
        }

    }
#pragma unroll
    for (int part=0; part<int(T); ++part) {
    if (part==1 && M<=64) break;
    __syncthreads();
    auto elem = [&](u32 m, u32 n) {
        return (m*(NT/16) + ((m&(NT/16-1))^(n/16)))*16 + (n&15);
    };
    float* tile = reinterpret_cast<float*>(buf);
#pragma unroll
    for (int i=0; i<2; ++i) {
        u32 n = nr+i*16+lane/4;
        float s0 = rows[n0+n]*unit, s1 = rows[n0+n+8]*unit;
#pragma unroll
        for (int j=0; j<int(J); ++j) {
            u32 m = mr+8*j+(lane%4)*2;
            u32 o = elem(m,n);
            u32 nx = elem(m+1,n);
            float4 z = v[part][i][j];
            tile[o] = z.x*s0; tile[nx] = z.y*s0;
            tile[o+8] = z.z*s1; tile[nx+8] = z.w*s1;
        }
    }
    __syncthreads();
    #pragma unroll 4
    for (u32 i=tid/(NT/4); i<64 && m0+part*64+i<M; i+=(Grouped ? 512 : 256)/(NT/4)) {
        u32 out = Grouped ? (shift ? bm+part*64+i : slots[part*64+i]) : m0+i;
        u32 col = (tid%(NT/4))*4;
        float4 z = *reinterpret_cast<const float4*>(tile+elem(i,col));
        if (rot==128) {
            z = signs4(fht128(z),signs,n0+col);
            z = make_float4(z.x*norm128,z.y*norm128,z.z*norm128,z.w*norm128);
        }
        *reinterpret_cast<float4*>(y+size_t(out)*N+n0+col) = z;
    }
    }
}
// 패킹 스트림 cp.async 직독 Dense GEMM (128 출력 × 64 토큰, 256 스레드, 정적 SMEM 44 KiB).
// - buf[0..1023]    (16 KiB): 현재 단 언팩 W (panel 레이아웃, MMA ldmatrix 소비)
// - buf[1024..1535] ( 8 KiB): A 짝수 단 (cp.async)
// - buf[1536..2047] ( 8 KiB): A 홀수 단 (cp.async)
// - buf[2048..2815] (12 KiB): 다음 단 패킹 원시 W (8 kb × 8 r-tile × W_WORDS u32, 워프당 1 kb 100% 병합 cp.async)
// 직전 L-4 역전(-25%)의 근본 원인(1-block/SM에서 글로벌 스칼라 로드 + ALU 디코드가 MMA 앞에 동기 노출)을
// cp.async 비동기 패킹 프리페치 + SMEM 디코드로 해소한다. unpack_s8 DRAM 쓰기·재읽기 왕복 완전 제거.
template<u32 C>
FQ2_INLINE void gemm_dense_packed(uint4* buf, const void* weights, const float* rows, const u32* signs,
                                  const int8_t* a, const float* scales, const int* sums,
                                  float* y, u32 N, u32 K, u32 M, float unit, u32 rot, u32 bn, u32 bm) {
    if constexpr (C == FQ2_CODE_PLAIN8) {
        gemm<false, 64, FQ2_CODE_PLAIN8, true>(buf, weights, rows, signs, a, scales, sums, y,
                                               N, K, M, FQ2_CODE_PLAIN8, unit, rot, nullptr, 0, bn, bm);
        return;
    } else {
        constexpr u32 W_WORDS = fq2_words(C);
        constexpr u32 NQ = 2 * W_WORDS; // 8 r-tile 연속 블록의 uint4 개수 (8..96, 16B 정렬 수학적 보장)
        constexpr bool Half = (C <= FQ2_CODE_FQ4P5);
        constexpr float centre = fq2_centre_s8(C);

        uint4* sw = buf;
        uint4* sa0 = buf + 1024;
        uint4* sa1 = buf + 1536;
        u32* spack = reinterpret_cast<u32*>(buf + 2048);

        u32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
        u32 n0 = bn * 128, m0 = bm * 64;
        u32 nr = (warp & 3) * 32, mr = (warp >> 2) * 32;
        u32 B = K / 128;
        u32 token = tid >> 3, kb = tid & 7;
        u32 x0 = min(m0 + token, M - 1);
        u32 x1 = min(m0 + token + 32, M - 1);

        u32 ro[8];
#pragma unroll
        for (u32 e = 0; e < 8; ++e) {
            u32 h = mr + (e >> 1) * 8 + (lane & 3) * 2 + (e & 1);
            ro[e] = min(m0 + h, M - 1);
        }

        const uint4* ax = reinterpret_cast<const uint4*>(a);
        const u32* wbase = static_cast<const u32*>(weights) + size_t(n0 >> 4) * W_WORDS;
        const size_t stride_kb = size_t(N >> 4) * W_WORDS;

        auto issue = [&](u32 b) {
            uint4* sa = (b & 1) ? sa1 : sa0;
            cp16(sa + panel(token, kb), ax + size_t(x0) * 8 * B + 8 * b + kb);
            cp16(sa + panel(token + 32, kb), ax + size_t(x1) * 8 * B + 8 * b + kb);
            // 워프 0..7이 kb 0..7의 연속 8 r-tile 블록을 16B 정렬 cp.async 병합 로드.
            const uint4* src_kb = reinterpret_cast<const uint4*>(wbase + size_t(8 * b + warp) * stride_kb);
            uint4* dst_kb = reinterpret_cast<uint4*>(spack) + size_t(warp) * NQ;
#pragma unroll
            for (u32 i = lane; i < NQ; i += 32) {
                cp16(dst_kb + i, src_kb + i);
            }
            commit();
        };

        auto decode_spack_to_sw = [&]() {
            u32 r_local = tid & 127;
            u32 rt = r_local >> 4;
            u32 rr = r_local & 15;
            u32 kb_half = tid >> 7;
#pragma unroll
            for (u32 l = 0; l < 4; ++l) {
                u32 kl = kb_half + 2 * l;
                const u32* w = spack + (size_t(kl) * 8 + rt) * W_WORDS;
                sw[panel(r_local, kl)] = decode_tile_row_c<C>(w, rr);
            }
        };

        float4 v[2][4] = {};
        issue(0);
        wait<0>();
        __syncthreads();
        decode_spack_to_sw();
        __syncthreads();
        if (B > 1) issue(1);

#pragma unroll 1
        for (u32 b = 0; b < B; ++b) {
            uint4* sa = (b & 1) ? sa1 : sa0;
            float sc[8], off[8];
#pragma unroll
            for (u32 e = 0; e < 8; ++e) {
                u32 i0 = ro[e] * B + b;
                sc[e] = __ldg(scales + i0);
                off[e] = Half ? 0.f : centre * float(__ldg(sums + i0));
            }
            int4 d[2][4] = {};
#pragma unroll
            for (int k = 0; k < 8; k += 2) {
                uint4 w[2] = {matrix4(sw, nr, k), matrix4(sw, nr + 16, k)};
#pragma unroll
                for (int j = 0; j < 4; j += 2) {
                    uint4 x = matrix4(sa, mr + 8 * j, k);
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        mma_pair(d[i][j], d[i][j + 1], w[i], x);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float s0 = sc[2 * j], s1 = sc[2 * j + 1];
                float o0 = off[2 * j], o1 = off[2 * j + 1];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    int4 p = d[i][j];
                    float4& z = v[i][j];
                    constexpr float hs = Half ? 0.5f : 1.f;
                    z.x = fmaf(s0, float(p.x) * hs - o0, z.x);
                    z.y = fmaf(s1, float(p.y) * hs - o1, z.y);
                    z.z = fmaf(s0, float(p.z) * hs - o0, z.z);
                    z.w = fmaf(s1, float(p.w) * hs - o1, z.w);
                }
            }
            if (b + 1 < B) {
                wait<0>();
                __syncthreads();
                decode_spack_to_sw();
                __syncthreads();
                if (b + 2 < B) issue(b + 2);
            }
        }

        __syncthreads();
        auto elem = [&](u32 m, u32 n) {
            return (m * 8 + ((m & 7) ^ (n >> 4))) * 16 + (n & 15);
        };
        float* tile = reinterpret_cast<float*>(buf);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            u32 n = nr + i * 16 + (lane >> 2);
            float s0 = rows[n0 + n] * unit, s1 = rows[n0 + n + 8] * unit;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                u32 m = mr + 8 * j + (lane & 3) * 2;
                u32 o = elem(m, n);
                u32 nx = elem(m + 1, n);
                float4 z = v[i][j];
                tile[o] = z.x * s0; tile[nx] = z.y * s0;
                tile[o + 8] = z.z * s1; tile[nx + 8] = z.w * s1;
            }
        }
        __syncthreads();
#pragma unroll 4
        for (u32 i = tid >> 5; i < 64 && m0 + i < M; i += 8) {
            u32 col = lane * 4;
            float4 z = *reinterpret_cast<const float4*>(tile + elem(i, col));
            if (rot == 128) {
                z = signs4(fht128(z), signs, n0 + col);
                z = make_float4(z.x * norm128, z.y * norm128, z.z * norm128, z.w * norm128);
            }
            *reinterpret_cast<float4*>(y + size_t(m0 + i) * N + n0 + col) = z;
        }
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

// Packed dense: grid(N/128, ceil(M/64)), block(256). fitq2_pf_dense_kernel과 같은 스위즐·타일·누산 순서이며
// W만 fitq2_unpack_s8 DRAM 사본 대신 cp.async 패킹 원시 프리페치 + SMEM 디코드로 직독한다(C6).
// 코드는 진입에서 1회 분기(FQ2_DISPATCH, C2). SMEM은 커널에 한 번만 선언해 인스턴스별 중복 할당을 막는다.
template<u32 C>
FQ2_INLINE void dense_packed(uint4* buf, const void* w, const float* rows, const u32* signs, const int8_t* a,
    const float* scales, const int* sums, float* y, u32 N, u32 K, u32 M, float unit, u32 rot) {
    constexpr u32 G = 8;
    u32 tn = gridDim.x, tm = gridDim.y, L = blockIdx.y*tn + blockIdx.x;
    u32 first = (L/(G*tn))*G, gs = min(tm-first, G), r = L%(G*tn);
    fq2p::gemm_dense_packed<C>(buf,w,rows,signs,a,scales,sums,y,N,K,M,unit,rot,r/gs,first+r%gs);
}
extern "C" __global__ void __launch_bounds__(256) fitq2_pf_dense_packed_kernel(
    const void* w, const float* rows, const u32* signs, const int8_t* a,
    const float* scales, const int* sums, float* y, u32 N, u32 K, u32 M,
    u32 code, float unit, u32 rot) {
    __shared__ uint4 buf[2*fq2p::STAGE<64>];
    FQ2_DISPATCH(code, dense_packed, buf,w,rows,signs,a,scales,sums,y,N,K,M,unit,rot)
}

// 같은 본문·같은 누산 순서(비트 동일)의 SM당 2블록 판(레지스터 ≤128, SMEM 48 KiB×2).
// 1블록/SM에서는 언팩(ALU) 단계와 MMA 단계가 __syncthreads로 직렬화되지만, 2블록이면 서로 다른 블록의
// 언팩과 MMA가 겹친다(텐서·정수 파이프 동시 사용). Hy41 대배치 프리필 전용 진입점.
extern "C" __global__ void __launch_bounds__(256, 2) fitq2_pf_dense_packed_b2_kernel(
    const void* w, const float* rows, const u32* signs, const int8_t* a,
    const float* scales, const int* sums, float* y, u32 N, u32 K, u32 M,
    u32 code, float unit, u32 rot) {
    __shared__ uint4 buf[2*fq2p::STAGE<64>];
    // Hy41 코어 코드(fq4=10, fq5=12)만 특화 → 레지스터 128 이내 0 spill. 그 외 코드는 호스트가 기본 커널로 보낸다.
    if (code == 10) dense_packed<10>(buf,w,rows,signs,a,scales,sums,y,N,K,M,unit,rot);
    else if (code == 12) dense_packed<12>(buf,w,rows,signs,a,scales,sums,y,N,K,M,unit,rot);
}

// HC down은 128 K마다 스케일이 다르다. K 순서를 유지하고 plain8 부호만 MMA 직전에 바꾼다.
extern "C" __global__ void __launch_bounds__(256) fitq2_pf_hc_down_kernel(
    const uint4* w, const float* rows, const u32* signs, const int8_t* a,
    const float* scales, float* lo, float unit, u32 M) {
    __shared__ uint4 buf[2048];
    fq2p::gemm<false,64,FQ2_CODE_PLAIN8>(buf,w,rows,signs,a,scales,nullptr,lo,256,8192,M,
        FQ2_CODE_PLAIN8,unit,0,nullptr,0,blockIdx.x,blockIdx.y);
}

// 같은 라우트가 사용하는 A 스케일과 중심 보정을 한 번만 읽어 K 블록별로 묶는다.
extern "C" __global__ void fitq2_pf_meta_kernel(
    const uint64_t* table, const u32* ids, const u32* sorted, const float* scales,
    const int* sums, float2* meta, u32* experts, u32 stride, u32 shift) {
    u32 i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=stride) return;
    u32 slot = sorted[i];
    auto codes = reinterpret_cast<const u32*>(table+4*256);
    u32 e = ids[slot];
    if (shift && blockIdx.y==0) experts[i] = e;
    u32 code = codes[e];
    u32 j = (shift ? slot>>3 : i)*gridDim.y+blockIdx.y;
    meta[blockIdx.y*stride+i] = code<=FQ2_CODE_FQ4P5 ? make_float2(scales[j]*0.5f,0.f)
        : make_float2(scales[j],fq2_centre_s8(code)*float(sums[j]));
}

extern "C" __global__ void __launch_bounds__(512) fitq2_pf_grouped_kernel(
    const uint64_t* table, const int4* wl, const int* count, const u32* sorted, const u32* offsets,
    const int8_t* a, const float2* meta, u32 stride, float* y, u32 N, u32 K, u32 route) {
    if (blockIdx.y >= *count) return;
    int4 work = wl[blockIdx.y];
    u32 e = work.x;
    if ((work.y-offsets[e])&64) return;
    if (blockIdx.y+1 < *count && wl[blockIdx.y+1].x == work.x)
        work.z += wl[blockIdx.y+1].z;
    __shared__ uint4 buf[2*fq2p::STAGE<64>];
    const u32* codes = reinterpret_cast<const u32*>(table+4*256);
    const float* units = reinterpret_cast<const float*>(codes+256);
    const void* w = reinterpret_cast<const void*>(table[e]);
    const float* rows = reinterpret_cast<const float*>(table[256+e]);
    const u32* signs = reinterpret_cast<const u32*>(table[512+e]);
    u32 code = codes[e], rot = route ? 0 : 128, shift = route ? 0 : 3;
    const u32* slots = sorted+work.y;
    float unit = units[e];
    if (code <= FQ2_CODE_FQ4P5)
        fq2p::gemm<true,64,1>(buf,w,rows,signs,a,nullptr,nullptr,y,N,K,work.z,code,unit,
            rot,slots,shift,blockIdx.x,work.y,meta+work.y,stride);
    else
        fq2p::gemm<true,64>(buf,w,rows,signs,a,nullptr,nullptr,y,N,K,work.z,code,unit,
            rot,slots,shift,blockIdx.x,work.y,meta+work.y,stride);
}

// ───────────────────── HC 청크 융합(트랙 G-5) ─────────────────────
// 기존 고속 경로(qwen4_hc_norm_rht_f32 → quant → hc.down → qwen4_hc_mid_f32 → quant → hc.up → qwen4_hc_mix_out_f32
// → 다음 투영 quant)와 수치가 비트 단위로 같다(같은 연산·같은 합산 순서). 줄인 것은 xn(8192 f32)·mid·blk_in 왕복과
// 양자화 런치 3회/HC다. xn은 저장하지 않고 mix 단계에서 res·hc_inv·(1+hc_norm)으로 같은 식으로 재계산한다.
namespace fq2p {
FQ2_INLINE float4 read4(const float* p) { return *reinterpret_cast<const float4*>(p); }
FQ2_INLINE float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
FQ2_INLINE float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(full, v, o);
    return v;
}
FQ2_INLINE float bf_lo(u32 w) { return __uint_as_float(w << 16); }
FQ2_INLINE float bf_hi(u32 w) { return __uint_as_float(w & 0xffff0000u); }
FQ2_INLINE void ldbf8(const uint16_t* p, float (&f)[8]) {
    uint4 w = __ldg(reinterpret_cast<const uint4*>(p));
    f[0] = bf_lo(w.x); f[1] = bf_hi(w.x); f[2] = bf_lo(w.y); f[3] = bf_hi(w.y);
    f[4] = bf_lo(w.z); f[5] = bf_hi(w.z); f[6] = bf_lo(w.w); f[7] = bf_hi(w.w);
}
FQ2_INLINE float4 bf4(const uint16_t* p) {
    uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    return make_float4(bf_lo(u.x), bf_hi(u.x), bf_lo(u.y), bf_hi(u.y));
}
// 출력 회전 S_out·H128/√128 (qwen4 q4c_h128_out과 같은 연산: fmaf(±1,v,o) = v+o / o−v).
FQ2_INLINE float4 h128_out(float4 v, const u32* sg, u32 gi) {
    const float scale = 1.0f / sqrtf(128.0f);
    v = signs4(fht128(v), sg, gi);
    return make_float4(v.x*scale, v.y*scale, v.z*scale, v.w*scale);
}
FQ2_INLINE int q8(float x, float inv) { return max(-127, min(127, __float2int_rn(x * inv))); }
// fq2::quant128과 같은 수치(워프 1개 = 128원소 블록 1개).
FQ2_INLINE void quant128(float4 x, int8_t* a, float* scales, int* sums, size_t i) {
    x.x *= norm128; x.y *= norm128; x.z *= norm128; x.w *= norm128;
    float peak = fmaxf(fmaxf(fabsf(x.x),fabsf(x.y)),fmaxf(fabsf(x.z),fabsf(x.w)));
    peak = __uint_as_float(__reduce_max_sync(full, __float_as_uint(fmaxf(peak, 1e-8f))));
    float inv = __fdiv_rn(127.f, peak);
    int p = q8(x.x,inv), q = q8(x.y,inv), r = q8(x.z,inv), s = q8(x.w,inv);
    *reinterpret_cast<char4*>(a+i) = make_char4(p,q,r,s);
    int sum = __reduce_add_sync(full, p+q+r+s);
    if (!(threadIdx.x & 31)) {
        scales[i >> 7] = __fdiv_rn(peak,127.f);
        sums[i >> 7] = sum;
    }
}
// H128(sign_in) + A8: fq2::rht(K, rot=128)와 같다.
FQ2_INLINE void rq(float4 v, const u32* sg, u32 col, int8_t* a, float* sc, int* su, size_t i) {
    quant128(fht128(signs4(v, sg, col)), a, sc, su, i);
}
} // namespace fq2p

// HC-1: [지연 combine] + 스트림별 RMSNorm + block_inject + hc.down용 H128+A8 직출력. grid(1, M), block 1024.
// qwen4_hc_norm_rht_f32(sign=null)과 같은 합산 순서. xn은 쓰지 않고 inv[r][4]만 남긴다.
extern "C" __global__ void __launch_bounds__(1024) fitq2_pf_hc_norm_quant_kernel(
    float* __restrict__ res, const float* __restrict__ pend_blk, const float* __restrict__ pend_inj,
    const u32* __restrict__ pend_osign, const uint16_t* __restrict__ hc_norm, const uint16_t* __restrict__ inj_w,
    const u32* __restrict__ dn_sign, float* __restrict__ inj_out, float* __restrict__ hc_inv,
    int8_t* __restrict__ a, float* __restrict__ sc, int* __restrict__ su) {
    using namespace fq2p;
    __shared__ float sblk[2048];
    __shared__ float red[32 * 4], rms[32];
    const u32 t = threadIdx.x, lane = t & 31, warp = t >> 5, g = t >> 8, e0 = t * 8;
    const size_t r = blockIdx.y;
    res += r * 8192;
    if (pend_blk != nullptr) { pend_blk += r * 2048; pend_inj += r * 4; }
    if (pend_blk != nullptr && warp < 16) {
        float4 v = read4(pend_blk + warp * 128 + lane * 4);
        if (pend_osign != nullptr) v = h128_out(v, pend_osign, warp * 128 + lane * 4);
        *reinterpret_cast<float4*>(&sblk[warp * 128 + lane * 4]) = v;
    }
    float x[8];
    {
        float4 u = read4(res + e0), w = read4(res + e0 + 4);
        x[0]=u.x; x[1]=u.y; x[2]=u.z; x[3]=u.w; x[4]=w.x; x[5]=w.y; x[6]=w.z; x[7]=w.w;
    }
    if (pend_blk != nullptr) {
        __syncthreads();
        const float w = 2.0f * sigm(pend_inj[g] / 4.0f);
        float4 l = read4(sblk+(e0&2047)), h = read4(sblk+(e0&2047)+4);
        x[0] += l.x*w; x[1] += l.y*w; x[2] += l.z*w; x[3] += l.w*w;
        x[4] += h.x*w; x[5] += h.y*w; x[6] += h.z*w; x[7] += h.w*w;
        *reinterpret_cast<float4*>(res + e0) = make_float4(x[0],x[1],x[2],x[3]);
        *reinterpret_cast<float4*>(res + e0 + 4) = make_float4(x[4],x[5],x[6],x[7]);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss = wsum(ss);
    if (lane == 0) rms[warp] = ss;
    __syncthreads();
    float gs = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) gs += rms[g * 8 + w];
    const float inv = 1.0f / sqrtf(gs / 2048.0f + 1e-6f);
    if ((t & 255) == 0) hc_inv[r * 4 + g] = inv;
    float gm[8];
    ldbf8(hc_norm + e0, gm);
    float xn[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) xn[i] = x[i] * inv * (1.0f + gm[i]);
    if (inj_w != nullptr) {
        float p[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float wv[8];
            ldbf8(inj_w + (size_t)s * 8192 + e0, wv);
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc = fmaf(wv[i], xn[i], acc);
            p[s] = wsum(acc);
        }
        if (lane == 0) {
#pragma unroll
            for (int s = 0; s < 4; ++s) red[s * 32 + warp] = p[s];
        }
        __syncthreads();
        if (t < 4) {
            float acc = 0.f;
            for (int w = 0; w < 32; ++w) acc += red[t * 32 + w];
            inj_out[r * 4 + t] = acc;
        }
    }
    // 16레인 × 8원소가 한 H128을 끝낸다. 기존 4원소/레인과 같은 버터플라이 순서다.
    const u32 flags = dn_sign ? dn_sign[e0>>5] >> (e0&31) : 0;
#pragma unroll
    for (int i=0; i<8; ++i) if ((flags>>i)&1) xn[i] = -xn[i];
#pragma unroll
    for (int d=1; d<=4; d*=2) {
#pragma unroll
        for (int i=0; i<8; ++i) if (!(i&d)) bfly(xn[i],xn[i+d]);
    }
    float peak = 1e-8f;
#pragma unroll
    for (int i=0; i<8; ++i) {
#pragma unroll
        for (int d=1; d<16; d*=2) xn[i] = stepx(xn[i],d);
        xn[i] *= norm128;
        peak = fmaxf(peak,fabsf(xn[i]));
    }
    const u32 mask = lane < 16 ? 0xffffu : 0xffff0000u;
    peak = __uint_as_float(__reduce_max_sync(mask,__float_as_uint(peak)));
    float qi = __fdiv_rn(127.f,peak);
    int q[8], sum = 0;
#pragma unroll
    for (int i=0; i<8; ++i) { q[i] = q8(xn[i],qi); sum += q[i]; }
    auto out = reinterpret_cast<char4*>(a+r*8192+e0);
    out[0] = make_char4(q[0],q[1],q[2],q[3]);
    out[1] = make_char4(q[4],q[5],q[6],q[7]);
    sum = __reduce_add_sync(mask,sum);
    if (!(lane&15)) {
        sc[r*64+t/16] = __fdiv_rn(peak,127.f);
        su[r*64+t/16] = sum;
    }
}

// HC-2: lo(hc.down 출력, 회전 완료) → silu(/4) → hc.up용 H128+A8. qwen4_hc_mid_f32(null,null) + quant(256)와 같다.
// grid(ceil(M/4)), block 256(워프 2개 = 1행).
extern "C" __global__ void __launch_bounds__(256) fitq2_pf_hc_mid_quant_kernel(
    const float* __restrict__ lo, const u32* __restrict__ down_sign, const u32* __restrict__ up_sign,
    int8_t* __restrict__ a, float* __restrict__ sc, int* __restrict__ su, u32 M) {
    using namespace fq2p;
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    u32 r = blockIdx.x * 4 + warp / 2;
    if (r >= M) return;
    u32 col = (warp & 1) * 128 + lane * 4;
    size_t off = size_t(r) * 256 + col;
    float4 v = read4(lo + off);
    if (down_sign) v = h128_out(v, down_sign, col);
    float y0 = v.x / 4.0f, y1 = v.y / 4.0f, y2 = v.z / 4.0f, y3 = v.w / 4.0f;
    v = make_float4(y0 * sigm(y0), y1 * sigm(y1), y2 * sigm(y2), y3 * sigm(y3));
    rq(v, up_sign, col, a, sc, su, off);
}

namespace fq2p {
FQ2_INLINE void mix_stream(float4& acc, float4 v, float4 x, float4 gm, float inv, u32 s) {
    float4 o = make_float4(
        sigm(v.x) * (x.x * inv * (1.0f + gm.x)), sigm(v.y) * (x.y * inv * (1.0f + gm.y)),
        sigm(v.z) * (x.z * inv * (1.0f + gm.z)), sigm(v.w) * (x.w * inv * (1.0f + gm.w)));
    if (s == 0) acc = o;
    else {  // 참조는 smem 경유 합산이라 FMA 축약이 없다 → __fadd_rn으로 축약 금지.
        acc.x = __fadd_rn(acc.x, o.x); acc.y = __fadd_rn(acc.y, o.y);
        acc.z = __fadd_rn(acc.z, o.z); acc.w = __fadd_rn(acc.w, o.w);
    }
}
FQ2_INLINE void mix_store(float4 acc, size_t r, u32 col, float* blk_in, float* tap,
                         const u32* rot_sign, int8_t* a, float* sc, int* su) {
    float4 out = make_float4(acc.x / 4.0f, acc.y / 4.0f, acc.z / 4.0f, acc.w / 4.0f);
    *reinterpret_cast<float4*>(blk_in + r * 2048 + col) = out;
    if (tap != nullptr) *reinterpret_cast<float4*>(tap + r * 10240 + col) = out;
    if (rot_sign != nullptr) rq(out, rot_sign, col, a, sc, su, r * 2048 + col);
}
} // namespace fq2p

// HC-3: gate(hc.up 출력, 회전 완료) → sigmoid(gate)·xn 4스트림 평균 → blk_in(+tap) (+옵션 다음 투영용 H128+A8).
// xn = res·inv·(1+hc_norm) 재계산(qwen4_hc_norm_rht_f32와 같은 식). qwen4_hc_mix_out_f32와 같은 합산 순서.
// grid(M), block 512(워프 16개 × 128열).
extern "C" __global__ void __launch_bounds__(512) fitq2_pf_hc_mix_quant_kernel(
    const float* __restrict__ gate, const float* __restrict__ res, const float* __restrict__ hc_inv,
    const uint16_t* __restrict__ hc_norm, float* __restrict__ blk_in, float* __restrict__ tap,
    const u32* __restrict__ rot_sign, int8_t* __restrict__ a, float* __restrict__ sc, int* __restrict__ su) {
    using namespace fq2p;
    const size_t r = blockIdx.x;
    const u32 col = threadIdx.x * 4;
    float4 acc = make_float4(0, 0, 0, 0);
#pragma unroll
    for (u32 s = 0; s < 4; ++s) {
        u32 gi = s * 2048 + col;
        float inv = hc_inv[r * 4 + s];
        float4 v = read4(gate + r * 8192 + gi);
        float4 x = read4(res + r * 8192 + gi);
        float4 gm = bf4(hc_norm + gi);
        mix_stream(acc, v, x, gm, inv, s);
    }
    mix_store(acc, r, col, blk_in, tap, rot_sign, a, sc, su);
}

// HC up plain8. CTA당 32토큰 × 128열, 워프당 16열. 두 K 블록의 스케일을 따로
// 적용하고, 소비가 끝난 W 공간에서만 게이트를 전치한다. 네 스트림의 합은 레지스터에 남긴다.
extern "C" __global__ void __launch_bounds__(256) fitq2_pf_hc_up_mix_quant_kernel(
    const uint4* __restrict__ w, const float* __restrict__ rows, const u32* __restrict__ signs,
    const uint4* __restrict__ ax, const float* __restrict__ sx, const float* __restrict__ res,
    const float* __restrict__ hc_inv, const uint16_t* __restrict__ hc_norm,
    float* __restrict__ blk_in, float* __restrict__ tap, const u32* __restrict__ rot_sign,
    int8_t* __restrict__ a, float* __restrict__ sc, int* __restrict__ su, float unit, u32 M) {
    using namespace fq2p;
    __shared__ uint4 sw[2048], sa[512];
    const u32 tid = threadIdx.x, warp = tid/32, lane = tid%32;
    const u32 m0 = blockIdx.y*32, n0 = blockIdx.x*128, col = n0 + lane*4;
    const u32 row = tid/8, k = tid%8, n = warp*16 + lane/4;
    const u32 t = (lane%4)*2;
    float4 acc[4] = {};
    float2 scale[4];
#pragma unroll
    for (u32 b=0; b<2; ++b) {
        cp16(sa + b*256 + panel(row,k), ax + min(m0+row,M-1)*16 + b*8+k);
    }
#pragma unroll
    for (u32 j=0; j<4; ++j) {
        scale[j] = reinterpret_cast<const float2*>(sx)[min(m0+j*8+t,M-1)];
    }
    float2 odd[4];
#pragma unroll
    for (u32 j=0; j<4; ++j) {
        odd[j] = reinterpret_cast<const float2*>(sx)[min(m0+j*8+t+1,M-1)];
    }
    auto stage = [&](u32 s, u32 b) {
#pragma unroll
        for (u32 i=0; i<4; ++i) {
            u32 r = row + 32*i;
            cp16(sw+((s&1)^b)*1024+panel(r,k),w+(s*2048+n0+r)*16+b*8+k);
        }
        commit();
    };
    stage(0,0);
    stage(0,1);
#pragma unroll 1
    for (u32 s=0; s<4; ++s) {
        const u32 gi = s*2048 + col;
        float4 gm = bf4(hc_norm + gi);
        float rs0 = rows[s*2048+n0+n]*unit, rs1 = rows[s*2048+n0+n+8]*unit;
        float4 v[4] = {};
#pragma unroll
        for (u32 b=0; b<2; ++b) {
            if (b==0) wait<1>(); else wait<0>();
            __syncthreads();
            int4 d[4] = {};
#pragma unroll
            for (u32 l=0; l<8; l+=2) {
                uint4 p = signed8(matrix4(sw+((s&1)^b)*1024,warp*16,l));
#pragma unroll
                for (u32 j=0; j<4; j+=2)
                    mma_pair(d[j],d[j+1],p,matrix4(sa+b*256,j*8,l));
            }
#pragma unroll
            for (u32 j=0; j<4; ++j) {
                float f = b ? scale[j].y : scale[j].x, g = b ? odd[j].y : odd[j].x;
                v[j].x = fmaf(f,float(d[j].x),v[j].x);
                v[j].y = fmaf(g,float(d[j].y),v[j].y);
                v[j].z = fmaf(f,float(d[j].z),v[j].z);
                v[j].w = fmaf(g,float(d[j].w),v[j].w);
            }
        }
        // K=1의 배리어 이후 K=0 자리에 전치한다. 다음 스트림은 두 절반을 바꿔
        // 현재 게이트를 소비하는 동안 다음 첫 K 블록을 미리 읽는다.
        float* tile = reinterpret_cast<float*>(sw+(s&1)*1024);
#pragma unroll
        for (u32 j=0; j<4; ++j) {
            u32 m = 8*j+t;
            u32 i = panel(m,warp)*16+(n&15), h = panel(m+1,warp)*16+(n&15);
            tile[i] = v[j].x*rs0; tile[h] = v[j].y*rs0;
            tile[i+8] = v[j].z*rs1; tile[h+8] = v[j].w*rs1;
        }
        __syncthreads();
        if (s<3) stage(s+1,0);
#pragma unroll
        for (u32 j=0; j<4; ++j) {
            u32 m = 8*j+warp, r = min(m0+m,M-1);
            float4 z = read4(tile+panel(m,lane/4)*16+4*(lane%4));
            mix_stream(acc[j], h128_out(z,signs,gi), read4(res+r*8192+gi), gm, hc_inv[r*4+s], s);
        }
        if (s<3) {
            __syncthreads();
            stage(s+1,1);
        }
    }
#pragma unroll
    for (u32 j=0; j<4; ++j) {
        u32 r = m0+8*j+warp;
        if (r<M) mix_store(acc[j],r,col,blk_in,tap,rot_sign,a,sc,su);
    }
}

// GDN 게이트와 다음 투영의 H128+A8. pf_gdn_gate의 4워프 제곱합을
// 레인당 연속 4원소로 다시 배치하되 XOR 16,8,4,2,1 및 워프 합산 순서는 보존한다.
extern "C" __global__ void fitq2_pf_gdn_gate_quant_kernel(
    const float* o, const float* z, const uint16_t* norm, const u32* sign,
    int8_t* a, float* sc, int* su) {
    using namespace fq2p;
    u32 lane = threadIdx.x&31, col = blockIdx.x*128+lane*4;
    u32 i = blockIdx.y*4096+col;
    float4 v = read4(o+i), g = read4(z+i), w = bf4(norm+lane*4);
    auto squares = [](float x) {
        float p = __fmul_rn(x,x);
#pragma unroll
        for (int d=4; d; d>>=1) p += __shfl_xor_sync(full,p,d);
        return p;
    };
    float partial = (squares(v.x)+squares(v.z))+(squares(v.y)+squares(v.w));
    float ss = 0;
#pragma unroll
    for (int j=0; j<32; j+=8) ss += __shfl_sync(full,partial,j);
    float inv = 1.f/sqrtf(ss/128.f+1e-6f);
    v = make_float4(v.x*inv*w.x*sigm(g.x), v.y*inv*w.y*sigm(g.y),
                    v.z*inv*w.z*sigm(g.z), v.w*inv*w.w*sigm(g.w));
    rq(v,sign,col,a,sc,su,i);
}
