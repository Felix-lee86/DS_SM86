#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

// FITQ 2.0 전체 타일 전용. 코드 순서는 공용 로더의 u32 ABI와 동일하다.
enum FQ2Code : uint32_t {
    FQ2_CODE_FQ0P5 = 0, FQ2_CODE_FQ0P75, FQ2_CODE_FQ1, FQ2_CODE_FQ1P25,
    FQ2_CODE_FQ1P5, FQ2_CODE_FQ1P75, FQ2_CODE_FQ2, FQ2_CODE_FQ2P5,
    FQ2_CODE_FQ3, FQ2_CODE_FQ3P5, FQ2_CODE_FQ4, FQ2_CODE_FQ4P5,
    FQ2_CODE_FQ5, FQ2_CODE_FQ5P5, FQ2_CODE_FQ6, FQ2_CODE_PLAIN8
};

static constexpr uint32_t FQ2_K0[4] = {0xA4B0A0D3u,0x56A38BFBu,0x67BC822Du,0xED744423u};
static constexpr uint32_t FQ2_K1[4] = {0xCA260199u,0xE0A3BAE7u,0x30541CA5u,0x6764AA37u};

// plain8은 링이 없으므로 0. 행 간격은 K 바이트다.
__host__ __device__ constexpr uint32_t fq2_words(uint32_t id) {
    return id < 7 ? 4 + 2 * id : id < 15 ? 4 * (id - 2) : 0;
}

__host__ __device__ constexpr float fq2_centre_s8(uint32_t id) {
    return id == 0 ? 1.5f : id == 1 ? 1.f : id == 2 ? 7.5f :
           id <= 5 ? 15.f : id <= 7 ? 22.5f : id == 8 ? 19.f :
           id == 9 ? 21.f : id <= 11 ? 28.5f : id == 12 ? -13.5f :
           id == 13 ? -30.5f : id == 14 ? -8.f : 0.f;
}

namespace fq2 {
using u32 = uint32_t;
#define FQ2_INLINE __device__ __forceinline__

// MSB 우선 전체 링은 항상 32비트의 배수. 끝 위치 직전 L비트를 추출한다.
// 마지막 창이 워드 경계에서 끝나도 다음 타일을 읽지 않는다.
template<int W, int L = 32>
FQ2_INLINE u32 window(const u32* w, int end) {
    int i = (end - 1) >> 5;
    u32 prev = w[i ? i - 1 : W - 1];
    u32 st = __funnelshift_lc(w[i], prev, ((end - 1) & 31) + 1);
    return st & (0xffffffffu >> (32 - L));
}

FQ2_INLINE u32 fold(u32 v) { return v - 15u * ((v >> 4) & 0x0f0f0f0fu); }

template<int C, int P>
FQ2_INLINE u32 coarse(const u32* w, int r) {
    constexpr int S = C == 5 ? 7 : C == 7 || C == 11 ? 10 : C == 9 || C == 13 ? 6 : 8;
    u32 st = window<2*S, S == 6 ? 24 : 32>(w, (4*r + P + 1)*S);
    u32 a = fold(st * FQ2_K0[P]);
    u32 b = st * FQ2_K1[P];
    return C == 5 || C == 8 || C == 9 ? a : a + (C == 14 ? fold(b) : (b & 0x0f0f0f0fu));
}

template<int C>
FQ2_INLINE uint4 tile_row(const u32* w, int r) {
    constexpr u32 k00 = FQ2_K0[0], k01 = FQ2_K0[1], k02 = FQ2_K0[2], k03 = FQ2_K0[3];
    constexpr u32 k10 = FQ2_K1[0], k11 = FQ2_K1[1], k12 = FQ2_K1[2], k13 = FQ2_K1[3];
    constexpr u32 pairs = 0x03030303u, nib = 0x0f0f0f0fu;
    if (C <= 1) { // V=16
        u32 st = window<fq2_words(C)>(w, (r + 1) * (C == 0 ? 8 : 12));
        u32 a = st * ((r & 2) ? ((r & 1) ? k03 : k02)
                             : ((r & 1) ? k01 : k00));
        if (C == 1) a -= (a >> 1) & 0x55555555u;
        return make_uint4(a & pairs, (a >> 2) & pairs, (a >> 4) & pairs, (a >> 6) & pairs);
    }
    if (C <= 4) { // V=8
        constexpr int S = fq2_words(C);
        u32 a = window<S>(w, (2*r + 1)*S), b = window<S>(w, (2*r + 2)*S);
        u32 x = a * ((r & 1) ? k02 : k00);
        u32 z = b * ((r & 1) ? k03 : k01);
        if (C == 2) return make_uint4(x & nib, (x >> 4) & nib, z & nib, (z >> 4) & nib);
        return make_uint4(fold(x), fold(a * ((r & 1) ? k12 : k10)),
                          fold(z), fold(b * ((r & 1) ? k13 : k11)));
    }
    // V=4. 네 바이트의 최댓값이 모두 255 이하라서 워드 단위 곱셈·덧셈이 가능하다.
    // S=8(C=6,8,10,12,14)은 행당 coarse 32b → w[r]·w[(r-1)&15] 단 2회 로드 후 funnelshift로 4패스 재사용.
    uint4 q;
    if constexpr (C == 6 || C == 8 || C == 10 || C == 12 || C == 14) {
        u32 cur = w[r];
        u32 prev = w[(r - 1) & 15];
        auto eval_s8 = [&](u32 st, u32 k0, u32 k1) -> u32 {
            u32 a = fold(st * k0);
            if constexpr (C == 8) return a;
            u32 b = st * k1;
            return a + (C == 14 ? fold(b) : (b & 0x0f0f0f0fu));
        };
        q = make_uint4(
            eval_s8(__funnelshift_lc(cur, prev, 8), k00, k10),
            eval_s8(__funnelshift_lc(cur, prev, 16), k01, k11),
            eval_s8(__funnelshift_lc(cur, prev, 24), k02, k12),
            eval_s8(cur, k03, k13));
    } else {
        q = make_uint4(coarse<C,0>(w,r), coarse<C,1>(w,r), coarse<C,2>(w,r), coarse<C,3>(w,r));
    }
    if (C < 8) return q;
    const u32* fine = w + (C == 9 || C == 13 ? 12 : C == 11 ? 20 : 16);
    uint4 f;
    if (C == 8) {
        u32 v = fine[r >> 1] >> (4*(r & 1));
        constexpr u32 one = 0x01010101u;
        f = make_uint4(v & one, (v >> 1) & one, (v >> 2) & one, (v >> 3) & one);
    } else if (C <= 11) {
        u32 v = fine[r];
        f = make_uint4(v & pairs, (v >> 2) & pairs, (v >> 4) & pairs, (v >> 6) & pairs);
    } else if (C == 12) {
        const u32* p = fine + 3*(r >> 1);
        u32 a = p[0], b = p[1], c = p[2];
        constexpr u32 seven = 0x07070707u;
        f = (r & 1) ? make_uint4(c & seven, (c >> 3) & seven,
                       ((a >> 6) & pairs) | ((b >> 4) & 0x04040404u),
                       ((b >> 7) & 0x01010101u) | ((c >> 5) & 0x06060606u))
                    : make_uint4(a & seven, (a >> 3) & seven, b & seven, (b >> 3) & seven);
    } else {
        u32 a = fine[2*r], b = fine[2*r+1];
        f = make_uint4(a & nib, (a >> 4) & nib, b & nib, (b >> 4) & nib);
    }
    constexpr u32 sc = C < 12 ? 1 : C == 12 ? 4 : 3;
    constexpr u32 d = C == 8 ? 8 : C == 12 ? 7 : 4;
    constexpr u32 bias = C >= 12 ? 0x80808080u : 0;
    return make_uint4((sc*q.x + d*f.x) ^ bias, (sc*q.y + d*f.y) ^ bias,
                      (sc*q.z + d*f.z) ^ bias, (sc*q.w + d*f.w) ^ bias);
}

// input_major 타일 좌표. CODE는 컴파일타임 상수라 런타임 switch가 없다(호스트가 코드를 이미 안다).
template<int CODE>
FQ2_INLINE uint4 load_row_t(const void* streams, u32 n, u32 k, u32 r, u32 kb) {
    if constexpr (CODE == FQ2_CODE_PLAIN8) {
        uint4 v = static_cast<const uint4*>(streams)[size_t(r)*(k >> 4) + kb];
        constexpr u32 b = 0x80808080u;
        return make_uint4(v.x ^ b, v.y ^ b, v.z ^ b, v.w ^ b);
    } else {
        const u32* w = static_cast<const u32*>(streams) + (size_t(kb)*(n >> 4) + (r >> 4))*fq2_words(CODE);
        return tile_row<CODE>(w, int(r & 15));
    }
}

// 코드가 런타임 값인 경로(프리필·언팩·GEMV)용 범용 폴백.
FQ2_INLINE uint4 load_row(const void* streams, u32 n, u32 k, u32 r, u32 kb, u32 id) {
    switch (id) {
#define FQ2_CASE(I) case I: return load_row_t<I>(streams, n, k, r, kb)
        FQ2_CASE(0); FQ2_CASE(1); FQ2_CASE(2); FQ2_CASE(3); FQ2_CASE(4);
        FQ2_CASE(5); FQ2_CASE(6); FQ2_CASE(7); FQ2_CASE(8); FQ2_CASE(9);
        FQ2_CASE(10); FQ2_CASE(11); FQ2_CASE(12); FQ2_CASE(13); FQ2_CASE(14); FQ2_CASE(15);
#undef FQ2_CASE
    }
    return make_uint4(0,0,0,0);
}

// 커널 진입에서 코드별 본문 템플릿으로 1회 분기한다. 코드는 CTA 전체에서 동일.
#define FQ2_DISPATCH(code, F, ...) switch (code) { \
    case 0: F<0>(__VA_ARGS__); break; case 1: F<1>(__VA_ARGS__); break; \
    case 2: F<2>(__VA_ARGS__); break; case 3: F<3>(__VA_ARGS__); break; \
    case 4: F<4>(__VA_ARGS__); break; case 5: F<5>(__VA_ARGS__); break; \
    case 6: F<6>(__VA_ARGS__); break; case 7: F<7>(__VA_ARGS__); break; \
    case 8: F<8>(__VA_ARGS__); break; case 9: F<9>(__VA_ARGS__); break; \
    case 10: F<10>(__VA_ARGS__); break; case 11: F<11>(__VA_ARGS__); break; \
    case 12: F<12>(__VA_ARGS__); break; case 13: F<13>(__VA_ARGS__); break; \
    case 14: F<14>(__VA_ARGS__); break; case 15: F<15>(__VA_ARGS__); break; \
    default: break; }
} // namespace fq2
