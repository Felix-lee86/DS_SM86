/* Hy4.1-flash FITQ 2.0 전(全) 16종 코덱 Zero-Copy AVX2/FMA CPU 전문가 엔진.
 *
 * 설계: docs/DESIGN_HY41.md (Phase 2-A)
 *  - FITQ 2.0 `tile_row<C>`(kernels/sm86/fitq2_sm86.cuh)와 비트 동일한 16×16 타일 디코더.
 *    · V=4 코덱(5..14): 8스텝(2행×16열=32바이트) 단위 AVX2 SIMD 디코드.
 *    · V=8/16 코덱(0..4): 스칼라 참조 포팅(정확성 우선).
 *    · plain8(15): 행 우선 저장 바이트 제로카피.
 *  - 단일 스레드 전문가 전체 파이프라인(gate_up → unrotate → Clamped SwiGLU
 *    → down sign_in+FWHT128+A8 block-128 → down → FWHT128 → out_signs×norm128×router_weight).
 *    내부 barrier 0회, malloc/free 0회(호출자 스크래치 사용).
 *
 * 컴파일: gcc -O3 -mavx2 -mfma -mf16c -Wall -Wextra -Werror -c hy41_avx2.c
 */
#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define HY41_HIDDEN 3072u
#define HY41_INTER 1536u
#define HY41_NORM128 0.08838834764831844f
#define HY41_SCRATCH_ALIGN 64u

typedef struct {
    uint32_t code_id; /* 0..15 (15=plain8) */
    uint32_t n;       /* 출력 행 N */
    uint32_t k;       /* 입력 열 K (128 배수) */
    float unit;
    const void* streams;      /* packed: [K/16, N/16, W] u32 / plain8: [N,K] u8 */
    const float* s_row;       /* [N] f32 */
    const uint32_t* out_signs;/* ceil(N/32) words, bit=1 -> -1 */
    const uint32_t* sign_in;  /* down 전용 ceil(K/32) words */
} Hy41Avx2Tensor;

/* FITQ 2.0 상수 (fitq2_sm86.cuh / ds-core::fitq2_pack 동일) */
static const uint32_t k_k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static const uint32_t k_k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
static const int32_t k_k0v_l[8] = {0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423,
                                   0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423};
static const int32_t k_k1v_l[8] = {0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37,
                                   0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37};

/* V=4 코덱(5..14) 그룹별 윈도우 메타데이터: group k(스텝 8k..8k+7) */
typedef struct {
    int32_t imin;
    int32_t idx[8];
    int32_t sh[8];
} Hy41GrpTab;

static const Hy41GrpTab k_grp[10][8] = {
  { /* code 5 S=7 */
    { 0, {0,0,0,0,1,1,1,1}, {7,14,21,28,3,10,17,24} },
    { 1, {0,1,1,1,1,2,2,2}, {31,6,13,20,27,2,9,16} },
    { 3, {0,0,1,1,1,1,2,2}, {23,30,5,12,19,26,1,8} },
    { 5, {0,0,0,1,1,1,1,1}, {15,22,29,4,11,18,25,32} },
    { 7, {0,0,0,0,1,1,1,1}, {7,14,21,28,3,10,17,24} },
    { 8, {0,1,1,1,1,2,2,2}, {31,6,13,20,27,2,9,16} },
    { 10, {0,0,1,1,1,1,2,2}, {23,30,5,12,19,26,1,8} },
    { 12, {0,0,0,1,1,1,1,1}, {15,22,29,4,11,18,25,32} },
  },
  { /* code 6 S=8 */
    { 0, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 2, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 4, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 6, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 8, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 10, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 12, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 14, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
  },
  { /* code 7 S=10 */
    { 0, {0,0,0,1,1,1,2,2}, {10,20,30,8,18,28,6,16} },
    { 2, {0,1,1,1,2,2,2,2}, {26,4,14,24,2,12,22,32} },
    { 5, {0,0,0,1,1,1,2,2}, {10,20,30,8,18,28,6,16} },
    { 7, {0,1,1,1,2,2,2,2}, {26,4,14,24,2,12,22,32} },
    { 10, {0,0,0,1,1,1,2,2}, {10,20,30,8,18,28,6,16} },
    { 12, {0,1,1,1,2,2,2,2}, {26,4,14,24,2,12,22,32} },
    { 15, {0,0,0,1,1,1,2,2}, {10,20,30,8,18,28,6,16} },
    { 17, {0,1,1,1,2,2,2,2}, {26,4,14,24,2,12,22,32} },
  },
  { /* code 8 S=8 */
    { 0, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 2, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 4, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 6, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 8, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 10, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 12, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 14, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
  },
  { /* code 9 S=6 */
    { 0, {0,0,0,0,0,1,1,1}, {6,12,18,24,30,4,10,16} },
    { 1, {0,0,1,1,1,1,1,1}, {22,28,2,8,14,20,26,32} },
    { 3, {0,0,0,0,0,1,1,1}, {6,12,18,24,30,4,10,16} },
    { 4, {0,0,1,1,1,1,1,1}, {22,28,2,8,14,20,26,32} },
    { 6, {0,0,0,0,0,1,1,1}, {6,12,18,24,30,4,10,16} },
    { 7, {0,0,1,1,1,1,1,1}, {22,28,2,8,14,20,26,32} },
    { 9, {0,0,0,0,0,1,1,1}, {6,12,18,24,30,4,10,16} },
    { 10, {0,0,1,1,1,1,1,1}, {22,28,2,8,14,20,26,32} },
  },
  { /* code 10 S=8 */
    { 0, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 2, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 4, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 6, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 8, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 10, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 12, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 14, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
  },
  { /* code 11 S=10 */
    { 0, {0,0,0,1,1,1,2,2}, {10,20,30,8,18,28,6,16} },
    { 2, {0,1,1,1,2,2,2,2}, {26,4,14,24,2,12,22,32} },
    { 5, {0,0,0,1,1,1,2,2}, {10,20,30,8,18,28,6,16} },
    { 7, {0,1,1,1,2,2,2,2}, {26,4,14,24,2,12,22,32} },
    { 10, {0,0,0,1,1,1,2,2}, {10,20,30,8,18,28,6,16} },
    { 12, {0,1,1,1,2,2,2,2}, {26,4,14,24,2,12,22,32} },
    { 15, {0,0,0,1,1,1,2,2}, {10,20,30,8,18,28,6,16} },
    { 17, {0,1,1,1,2,2,2,2}, {26,4,14,24,2,12,22,32} },
  },
  { /* code 12 S=8 */
    { 0, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 2, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 4, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 6, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 8, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 10, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 12, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 14, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
  },
  { /* code 13 S=6 */
    { 0, {0,0,0,0,0,1,1,1}, {6,12,18,24,30,4,10,16} },
    { 1, {0,0,1,1,1,1,1,1}, {22,28,2,8,14,20,26,32} },
    { 3, {0,0,0,0,0,1,1,1}, {6,12,18,24,30,4,10,16} },
    { 4, {0,0,1,1,1,1,1,1}, {22,28,2,8,14,20,26,32} },
    { 6, {0,0,0,0,0,1,1,1}, {6,12,18,24,30,4,10,16} },
    { 7, {0,0,1,1,1,1,1,1}, {22,28,2,8,14,20,26,32} },
    { 9, {0,0,0,0,0,1,1,1}, {6,12,18,24,30,4,10,16} },
    { 10, {0,0,1,1,1,1,1,1}, {22,28,2,8,14,20,26,32} },
  },
  { /* code 14 S=8 */
    { 0, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 2, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 4, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 6, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 8, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 10, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 12, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
    { 14, {0,0,0,0,1,1,1,1}, {8,16,24,32,8,16,24,32} },
  },
};

/* ------------------------------------------------------------------------- */
/* 스칼라 참조 포팅 (코드 0..4, V=16/8)                                        */
/* ------------------------------------------------------------------------- */

static inline uint32_t fold32(uint32_t v) {
    return v - 15u * ((v >> 4) & 0x0f0f0f0fu);
}

static inline uint32_t fsh32(uint32_t cur, uint32_t prev, int sh) {
    if (sh >= 32) return cur;
    return (prev << sh) | (cur >> (32 - sh));
}

static inline uint32_t window_fast(const uint32_t* w, int end, int l_bits, int w_words) {
    int i = (end - 1) >> 5;
    uint32_t prev = w[i ? i - 1 : w_words - 1];
    int sh = ((end - 1) & 31) + 1;
    uint32_t st = fsh32(w[i], prev, sh);
    if (l_bits < 32) st &= (0xffffffffu >> (32 - l_bits));
    return st;
}

static void decode_tile_small(int code, const uint32_t* w, uint8_t* out) {
    if (code <= 1) {
        int ww = code == 0 ? 4 : 6;
        int ks = code == 0 ? 8 : 12;
        for (int r = 0; r < 16; ++r) {
            uint32_t st = window_fast(w, (r + 1) * ks, 32, ww);
            uint32_t a = st * k_k0[r & 3];
            if (code == 1) a -= (a >> 1) & 0x55555555u;
            for (int q = 0; q < 4; ++q) {
                uint32_t v = (a >> (2 * q)) & 0x03030303u;
                for (int e = 0; e < 4; ++e)
                    out[r * 16 + 4 * q + e] = (uint8_t)((v >> (8 * e)) & 0xffu);
            }
        }
        return;
    }
    int s_words = code == 2 ? 8 : (code == 3 ? 10 : 12);
    for (int r = 0; r < 16; ++r) {
        uint32_t a = window_fast(w, (2 * r + 1) * s_words, 32, s_words);
        uint32_t b = window_fast(w, (2 * r + 2) * s_words, 32, s_words);
        int odd = r & 1;
        uint32_t x = a * k_k0[odd ? 2 : 0];
        uint32_t z = b * k_k0[odd ? 3 : 1];
        if (code == 2) {
            for (int q = 0; q < 2; ++q) {
                uint32_t vx = (x >> (4 * q)) & 0x0f0f0f0fu;
                uint32_t vz = (z >> (4 * q)) & 0x0f0f0f0fu;
                for (int e = 0; e < 4; ++e) {
                    out[r * 16 + 4 * q + e] = (uint8_t)((vx >> (8 * e)) & 0xffu);
                    out[r * 16 + 8 + 4 * q + e] = (uint8_t)((vz >> (8 * e)) & 0xffu);
                }
            }
        } else {
            uint32_t vals[4];
            vals[0] = fold32(x);
            vals[1] = fold32(a * k_k1[odd ? 2 : 0]);
            vals[2] = fold32(z);
            vals[3] = fold32(b * k_k1[odd ? 3 : 1]);
            for (int q = 0; q < 4; ++q)
                for (int e = 0; e < 4; ++e)
                    out[r * 16 + 4 * q + e] = (uint8_t)((vals[q] >> (8 * e)) & 0xffu);
        }
    }
}

/* ------------------------------------------------------------------------- */
/* V=4 코덱(5..14) AVX2 SIMD 디코더 (8스텝 = 2행×16열 = 32B 동시)              */
/* ------------------------------------------------------------------------- */

static inline __m256i foldv(__m256i v) {
    const __m256i nib = _mm256_set1_epi32(0x0f0f0f0f);
    /* 바이트별 (low nibble + high nibble) = v - 15*(v>>4) (자리올림 없음). 4 ops. */
    return _mm256_add_epi32(_mm256_and_si256(v, nib),
                            _mm256_and_si256(_mm256_srli_epi32(v, 4), nib));
}

#define DEFINE_DECODE_V4(NAME, C, S, FB, COMB, QMODE)                                              \
    static inline void decode_tile_##NAME(const uint32_t* w, uint8_t* out, int out_stride,          \
                                          int col_off) {                                           \
        enum { WW = 2 * (S) };                                                                     \
        uint32_t wtmp[WW + 4];                                                                     \
        wtmp[0] = w[WW - 1];                                                                       \
        for (int i = 0; i < WW; ++i) wtmp[i + 1] = w[i];                                           \
        wtmp[WW + 1] = w[0];                                                                       \
        wtmp[WW + 2] = w[1];                                                                       \
        wtmp[WW + 3] = w[2];                                                                       \
        const uint32_t* fine = w + WW;                                                             \
        const __m256i kv0 = _mm256_loadu_si256((const __m256i*)(const void*)k_k0v_l);              \
        const __m256i kv1 = _mm256_loadu_si256((const __m256i*)(const void*)k_k1v_l);              \
        const __m256i nibv = _mm256_set1_epi32(0x0f0f0f0f);                                        \
        for (int k = 0; k < 8; ++k) {                                                              \
            const Hy41GrpTab* gt = &k_grp[(C) - 5][k];                                             \
            __m256i cur = _mm256_broadcastsi128_si256(                                             \
                _mm_loadu_si128((const __m128i*)(const void*)(wtmp + gt->imin + 1)));              \
            __m256i prev = _mm256_broadcastsi128_si256(                                            \
                _mm_loadu_si128((const __m128i*)(const void*)(wtmp + gt->imin)));                  \
            __m256i idxv = _mm256_loadu_si256((const __m256i*)(const void*)gt->idx);               \
            cur = _mm256_permutevar8x32_epi32(cur, idxv);                                          \
            prev = _mm256_permutevar8x32_epi32(prev, idxv);                                        \
            __m256i shv = _mm256_loadu_si256((const __m256i*)(const void*)gt->sh);                 \
            __m256i rshv = _mm256_sub_epi32(_mm256_set1_epi32(32), shv);                           \
            __m256i st = _mm256_or_si256(_mm256_sllv_epi32(prev, shv),                             \
                                         _mm256_srlv_epi32(cur, rshv));                            \
            if ((S) == 6) st = _mm256_and_si256(st, _mm256_set1_epi32(0x00ffffff));                  \
            __m256i av = foldv(_mm256_mullo_epi32(st, kv0));                                       \
            __m256i coarse;                                                                        \
            if ((COMB) == 0) {                                                                     \
                coarse = av;                                                                       \
            } else if ((COMB) == 1) {                                                              \
                coarse = _mm256_add_epi32(                                                         \
                    av, _mm256_and_si256(_mm256_mullo_epi32(st, kv1), nibv));                      \
            } else {                                                                               \
                coarse = _mm256_add_epi32(av, foldv(_mm256_mullo_epi32(st, kv1)));                 \
            }                                                                                      \
            __m256i qv = coarse;                                                                   \
            if ((FB) != 0) {                                                                       \
                __m256i fw;                                                                        \
                if ((FB) == 1) {                                                                   \
                    __m256i fv = _mm256_set1_epi32((int)fine[k]);                                  \
                    fw = _mm256_and_si256(                                                         \
                        _mm256_srlv_epi32(                                                         \
                            fv, _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)),                        \
                        _mm256_set1_epi32(0x01010101));                                            \
                } else if ((FB) == 2) {                                                            \
                    __m256i fv = _mm256_broadcastq_epi64(                                          \
                        _mm_loadl_epi64((const __m128i*)(const void*)(fine + 2 * k)));             \
                    fv = _mm256_permutevar8x32_epi32(                                              \
                        fv, _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1));                            \
                    fw = _mm256_and_si256(                                                         \
                        _mm256_srlv_epi32(                                                         \
                            fv, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6)),                        \
                        _mm256_set1_epi32(0x03030303));                                            \
                } else if ((FB) == 3) {                                                            \
                    uint32_t u0 = fine[3 * k], u1 = fine[3 * k + 1], u2 = fine[3 * k + 2];         \
                    __m256i bv = _mm256_setr_epi32((int)u0, (int)u0, (int)u1, (int)u1, (int)u2,    \
                                                   (int)u2, (int)u0, (int)u1);                     \
                    const __m256i s3 = _mm256_setr_epi32(0, 3, 0, 3, 0, 3, 6, 7);                  \
                    const __m256i m3 = _mm256_setr_epi32(0x07070707, 0x07070707, 0x07070707,       \
                                                         0x07070707, 0x07070707, 0x07070707,       \
                                                         0x03030303, 0x01010101);                  \
                    fw = _mm256_and_si256(_mm256_srlv_epi32(bv, s3), m3);                          \
                    __m256i b2 = _mm256_setr_epi32(0, 0, 0, 0, 0, 0, (int)u1, (int)u2);            \
                    const __m256i s4 = _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 4, 5);                  \
                    const __m256i m4 = _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 0x04040404, 0x06060606);\
                    fw = _mm256_or_si256(fw, _mm256_and_si256(_mm256_srlv_epi32(b2, s4), m4));     \
                } else {                                                                           \
                    __m256i fv = _mm256_broadcastsi128_si256(                                      \
                        _mm_loadu_si128((const __m128i*)(const void*)(fine + 4 * k)));             \
                    fv = _mm256_permutevar8x32_epi32(                                              \
                        fv, _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3));                            \
                    fw = _mm256_and_si256(                                                         \
                        _mm256_srlv_epi32(                                                         \
                            fv, _mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4)),                        \
                        _mm256_set1_epi32(0x0f0f0f0f));                                            \
                }                                                                                  \
                if ((QMODE) == 1) {                                                                \
                    qv = _mm256_add_epi32(coarse, _mm256_slli_epi32(fw, 3));                       \
                } else if ((QMODE) == 2) {                                                         \
                    qv = _mm256_add_epi32(coarse, _mm256_slli_epi32(fw, 2));                       \
                } else if ((QMODE) == 3) {                                                         \
                    qv = _mm256_add_epi32(_mm256_mullo_epi32(coarse, _mm256_set1_epi32(4)),        \
                                          _mm256_mullo_epi32(fw, _mm256_set1_epi32(7)));           \
                } else {                                                                           \
                    qv = _mm256_add_epi32(_mm256_mullo_epi32(coarse, _mm256_set1_epi32(3)),        \
                                          _mm256_slli_epi32(fw, 2));                               \
                }                                                                                  \
            }                                                                                      \
            __m128i lo = _mm256_castsi256_si128(qv);                                               \
            __m128i hi = _mm256_extracti128_si256(qv, 1);                                          \
            _mm_storeu_si128((__m128i*)(void*)(out + (2 * k) * out_stride + col_off), lo);         \
            _mm_storeu_si128((__m128i*)(void*)(out + (2 * k + 1) * out_stride + col_off), hi);     \
        }                                                                                          \
    }


/* S8 코덱(6,8,10,12,14): 8행×16열 = 128값 단위 AVX2 고속 디코더.
 * 행 r의 4개 청크(P=0..3)를 8행씩 벡터 레인에 매핑하고 4×8 전치로 행 우선 저장. */
#define DEFINE_DECODE_V4_FAST8(NAME, C, FB, COMB, QMODE)                                           \
    static inline void decode_tile_##NAME(const uint32_t* w, uint8_t* out, int out_stride,          \
                                          int col_off) {                                           \
        uint32_t wt[17];                                                                           \
        wt[0] = w[15];                                                                             \
        _mm256_storeu_si256((__m256i*)(void*)(wt + 1),                                             \
                            _mm256_loadu_si256((const __m256i*)(const void*)w));                   \
        _mm256_storeu_si256((__m256i*)(void*)(wt + 9),                                             \
                            _mm256_loadu_si256((const __m256i*)(const void*)(w + 8)));             \
        const uint32_t* fine = w + 16;                                                             \
        const __m256i nib = _mm256_set1_epi32(0x0f0f0f0f);                                         \
        _Pragma("GCC unroll 2")                                                                \
        for (int rb = 0; rb < 2; ++rb) {                                                           \
            int r0 = rb * 8;                                                                       \
            __m256i cur = _mm256_loadu_si256((const __m256i*)(const void*)(wt + 1 + r0));          \
            __m256i prev = _mm256_loadu_si256((const __m256i*)(const void*)(wt + r0));             \
            __m256i fA = _mm256_setzero_si256();                                                   \
            __m256i fB = _mm256_setzero_si256();                                                   \
            __m256i fC = _mm256_setzero_si256();                                                   \
            if ((FB) == 3) {                                                                \
                const uint32_t* fp = fine + rb * 12;                                               \
                __m256i y0 = _mm256_loadu_si256((const __m256i*)(const void*)fp);                  \
                __m256i y1 = _mm256_loadu_si256((const __m256i*)(const void*)(fp + 4));            \
                __m256i a0 = _mm256_permutevar8x32_epi32(                                          \
                    y0, _mm256_setr_epi32(0, 3, 6, 0, 0, 0, 0, 0));                                \
                __m256i a1 = _mm256_permutevar8x32_epi32(                                          \
                    y1, _mm256_setr_epi32(0, 0, 0, 5, 0, 0, 0, 0));                                \
                __m256i A4 = _mm256_blend_epi32(a0, a1, 0x08);                                     \
                __m256i b0 = _mm256_permutevar8x32_epi32(                                          \
                    y0, _mm256_setr_epi32(1, 4, 7, 0, 0, 0, 0, 0));                                \
                __m256i b1 = _mm256_permutevar8x32_epi32(                                          \
                    y1, _mm256_setr_epi32(0, 0, 0, 6, 0, 0, 0, 0));                                \
                __m256i B4 = _mm256_blend_epi32(b0, b1, 0x08);                                     \
                __m256i c0 = _mm256_permutevar8x32_epi32(                                          \
                    y0, _mm256_setr_epi32(2, 5, 0, 0, 0, 0, 0, 0));                                \
                __m256i c1 = _mm256_permutevar8x32_epi32(                                          \
                    y1, _mm256_setr_epi32(0, 0, 4, 7, 0, 0, 0, 0));                                \
                __m256i C4 = _mm256_blend_epi32(c0, c1, 0x0C);                                     \
                const __m256i dup = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);                     \
                fA = _mm256_permutevar8x32_epi32(A4, dup);                                         \
                fB = _mm256_permutevar8x32_epi32(B4, dup);                                         \
                fC = _mm256_permutevar8x32_epi32(C4, dup);                                         \
            } else if ((FB) == 4) {                                                                \
                const uint32_t* fp = fine + rb * 16;                                               \
                __m256i y0 = _mm256_loadu_si256((const __m256i*)(const void*)fp);                  \
                __m256i y1 = _mm256_loadu_si256((const __m256i*)(const void*)(fp + 8));            \
                __m256i a0 = _mm256_permutevar8x32_epi32(                                          \
                    y0, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0));                                \
                __m256i a1 = _mm256_permutevar8x32_epi32(                                          \
                    y1, _mm256_setr_epi32(0, 0, 0, 0, 0, 2, 4, 6));                                \
                fA = _mm256_blend_epi32(a0, a1, 0xF0);                                             \
                __m256i b0 = _mm256_permutevar8x32_epi32(                                          \
                    y0, _mm256_setr_epi32(1, 3, 5, 7, 0, 0, 0, 0));                                \
                __m256i b1 = _mm256_permutevar8x32_epi32(                                          \
                    y1, _mm256_setr_epi32(0, 0, 0, 0, 1, 3, 5, 7));                                \
                fB = _mm256_blend_epi32(b0, b1, 0xF0);                                             \
            }                                                                                      \
            __m256i qv[4];                                                                         \
            _Pragma("GCC unroll 4")                                                                \
            for (int P = 0; P < 4; ++P) {                                                          \
                __m256i st;                                                                        \
                if (P == 0)                                                                        \
                    st = _mm256_or_si256(_mm256_slli_epi32(prev, 8),                               \
                                         _mm256_srli_epi32(cur, 24));                              \
                else if (P == 1)                                                                   \
                    st = _mm256_or_si256(_mm256_slli_epi32(prev, 16),                              \
                                         _mm256_srli_epi32(cur, 16));                              \
                else if (P == 2)                                                                   \
                    st = _mm256_or_si256(_mm256_slli_epi32(prev, 24),                              \
                                         _mm256_srli_epi32(cur, 8));                               \
                else                                                                               \
                    st = cur;                                                                      \
                const int k0 = (int)k_k0[P];                                                       \
                __m256i av = foldv(_mm256_mullo_epi32(st, _mm256_set1_epi32(k0)));                 \
                __m256i coarse;                                                                    \
                if ((COMB) == 0) {                                                                 \
                    coarse = av;                                                                   \
                } else if ((COMB) == 1) {                                                          \
                    const int k1 = (int)k_k1[P];                                                   \
                    coarse = _mm256_add_epi32(                                                     \
                        av, _mm256_and_si256(_mm256_mullo_epi32(st, _mm256_set1_epi32(k1)), nib)); \
                } else {                                                                           \
                    const int k1 = (int)k_k1[P];                                                   \
                    coarse = _mm256_add_epi32(                                                     \
                        av, foldv(_mm256_mullo_epi32(st, _mm256_set1_epi32(k1))));                 \
                }                                                                                  \
                __m256i qv_p;                                                                      \
                if ((FB) == 3) {                                                            \
                    __m256i ev, od;                                                                \
                    if (P == 0) {                                                                  \
                        ev = _mm256_and_si256(fA, _mm256_set1_epi32(0x07070707));                  \
                        od = _mm256_and_si256(fC, _mm256_set1_epi32(0x07070707));                  \
                    } else if (P == 1) {                                                           \
                        ev = _mm256_and_si256(_mm256_srli_epi32(fA, 3),                            \
                                              _mm256_set1_epi32(0x07070707));                      \
                        od = _mm256_and_si256(_mm256_srli_epi32(fC, 3),                            \
                                              _mm256_set1_epi32(0x07070707));                      \
                    } else if (P == 2) {                                                           \
                        ev = _mm256_and_si256(fB, _mm256_set1_epi32(0x07070707));                  \
                        od = _mm256_or_si256(                                                      \
                            _mm256_and_si256(_mm256_srli_epi32(fA, 6),                             \
                                             _mm256_set1_epi32(0x03030303)),                       \
                            _mm256_and_si256(_mm256_srli_epi32(fB, 4),                             \
                                             _mm256_set1_epi32(0x04040404)));                      \
                    } else {                                                                       \
                        ev = _mm256_and_si256(_mm256_srli_epi32(fB, 3),                            \
                                              _mm256_set1_epi32(0x07070707));                      \
                        od = _mm256_or_si256(                                                      \
                            _mm256_and_si256(_mm256_srli_epi32(fB, 7),                             \
                                             _mm256_set1_epi32(0x01010101)),                       \
                            _mm256_and_si256(_mm256_srli_epi32(fC, 5),                             \
                                             _mm256_set1_epi32(0x06060606)));                      \
                    }                                                                              \
                    __m256i f = _mm256_blend_epi32(ev, od, 0xAA);                                  \
                    qv_p = _mm256_add_epi32(                                                       \
                        _mm256_slli_epi32(coarse, 2),                                              \
                        _mm256_sub_epi32(_mm256_slli_epi32(f, 3), f));                             \
                } else {                                                                           \
                    __m256i f;                                                                     \
                    if (P == 0) f = _mm256_and_si256(fA, nib);                                     \
                    else if (P == 1) f = _mm256_and_si256(_mm256_srli_epi32(fA, 4), nib);          \
                    else if (P == 2) f = _mm256_and_si256(fB, nib);                                \
                    else f = _mm256_and_si256(_mm256_srli_epi32(fB, 4), nib);                      \
                    qv_p = _mm256_add_epi32(                                                       \
                        _mm256_mullo_epi32(coarse, _mm256_set1_epi32(3)),                          \
                        _mm256_slli_epi32(f, 2));                                                  \
                }                                                                                  \
                qv[P] = qv_p;                                                                      \
            }                                                                                      \
            __m256i t0 = _mm256_unpacklo_epi32(qv[0], qv[1]);                                      \
            __m256i t1 = _mm256_unpackhi_epi32(qv[0], qv[1]);                                      \
            __m256i t2 = _mm256_unpacklo_epi32(qv[2], qv[3]);                                      \
            __m256i t3 = _mm256_unpackhi_epi32(qv[2], qv[3]);                                      \
            __m256i b0 = _mm256_unpacklo_epi64(t0, t2);                                            \
            __m256i b1 = _mm256_unpackhi_epi64(t0, t2);                                            \
            __m256i b2 = _mm256_unpacklo_epi64(t1, t3);                                            \
            __m256i b3 = _mm256_unpackhi_epi64(t1, t3);                                            \
            uint8_t* base = out + (size_t)r0 * (size_t)out_stride + col_off;                       \
            _mm_storeu_si128((__m128i*)(void*)(base + (size_t)0 * out_stride),                     \
                             _mm256_castsi256_si128(b0));                                          \
            _mm_storeu_si128((__m128i*)(void*)(base + (size_t)4 * out_stride),                     \
                             _mm256_extracti128_si256(b0, 1));                                     \
            _mm_storeu_si128((__m128i*)(void*)(base + (size_t)1 * out_stride),                     \
                             _mm256_castsi256_si128(b1));                                          \
            _mm_storeu_si128((__m128i*)(void*)(base + (size_t)5 * out_stride),                     \
                             _mm256_extracti128_si256(b1, 1));                                     \
            _mm_storeu_si128((__m128i*)(void*)(base + (size_t)2 * out_stride),                     \
                             _mm256_castsi256_si128(b2));                                          \
            _mm_storeu_si128((__m128i*)(void*)(base + (size_t)6 * out_stride),                     \
                             _mm256_extracti128_si256(b2, 1));                                     \
            _mm_storeu_si128((__m128i*)(void*)(base + (size_t)3 * out_stride),                     \
                             _mm256_castsi256_si128(b3));                                          \
            _mm_storeu_si128((__m128i*)(void*)(base + (size_t)7 * out_stride),                     \
                             _mm256_extracti128_si256(b3, 1));                                     \
        }                                                                                          \
    }

/* S8 고속 경로: C=6,8,10,12,14 */
/* S=8, fq2/3/4. 128비트 레인 하나가 행 하나를 완성한다. 이전 두 워드와
 * 현재 두 워드에서 8개의 순환 창을 vpshufb 한 번으로 꺼내 전치를 없앤다.
 * GEMM 내부는 [행쌍][열 타일][2][16], 단일 타일 검사는 [16][16]이다. */
static inline __attribute__((always_inline)) void decode_pair_tile(
    int code, const uint32_t* w, uint8_t* out, int stride, int col) {
    const __m256i windows = _mm256_setr_epi8(
        11,4,5,6, 10,11,4,5, 9,10,11,4, 8,9,10,11,
        15,8,9,10, 14,15,8,9, 13,14,15,8, 12,13,14,15);
    const __m256i k0 = _mm256_loadu_si256((const __m256i*)k_k0v_l);
    const __m256i k1 = _mm256_loadu_si256((const __m256i*)k_k1v_l);
    _Pragma("GCC unroll 8")
    for (int r = 0; r < 16; r += 2) {
        __m128i v = r ? _mm_loadu_si128((const __m128i*)(w + r - 2))
                      : _mm_alignr_epi8(_mm_loadu_si128((const __m128i*)w),
                                        _mm_loadu_si128((const __m128i*)(w + 12)), 8);
        __m256i st = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(v), windows);
        __m256i q = foldv(_mm256_mullo_epi32(st, k0));
        if (code != 8) {
            __m256i b = _mm256_mullo_epi32(st, k1);
            q = _mm256_add_epi32(q, _mm256_and_si256(b, _mm256_set1_epi8(15)));
        }
        if (code == 8) {
            __m256i f = _mm256_set1_epi32((int)w[16 + r/2]);
            f = _mm256_srlv_epi32(f, _mm256_setr_epi32(0,1,2,3,4,5,6,7));
            q = _mm256_add_epi32(q, _mm256_and_si256(_mm256_slli_epi32(f,3), _mm256_set1_epi8(8)));
        } else if (code == 10) {
            __m256i f = _mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i*)(w + 16 + r)));
            f = _mm256_shuffle_epi8(f, _mm256_setr_epi32(
                0x03020100,0x03020100,0x03020100,0x03020100,
                0x07060504,0x07060504,0x07060504,0x07060504));
            f = _mm256_srlv_epi32(f, _mm256_setr_epi32(0,2,4,6,0,2,4,6));
            q = _mm256_add_epi32(q, _mm256_and_si256(_mm256_slli_epi32(f,2), _mm256_set1_epi8(12)));
        }
        _mm256_storeu_si256((__m256i*)(out + r*stride + col*2), q);
    }
}

#define PAIR_TILE(C) \
    static inline void decode_tile_##C(const uint32_t* w, uint8_t* out, int stride, int col) { \
        decode_pair_tile(C, w, out, stride, col); \
    }
PAIR_TILE(6)
PAIR_TILE(8)
PAIR_TILE(10)
DEFINE_DECODE_V4_FAST8(12, 12, 3, 1, 3)
DEFINE_DECODE_V4_FAST8(14, 14, 4, 2, 4)

/* C=5 (fq1p75): S=7, fb=0 */
DEFINE_DECODE_V4(5, 5, 7, 0, 0, 0)
/* C=7 (fq2p5): S=10, fb=0 */
DEFINE_DECODE_V4(7, 7, 10, 0, 1, 0)
/* C=9 (fq3p5): S=6, fb=2 */
DEFINE_DECODE_V4(9, 9, 6, 2, 0, 2)
/* C=11 (fq4p5): S=10, fb=2 */
DEFINE_DECODE_V4(11, 11, 10, 2, 1, 2)
/* C=13 (fq5p5): S=6, fb=4 */
DEFINE_DECODE_V4(13, 13, 6, 4, 1, 4)

/* ------------------------------------------------------------------------- */
/* 8타일(128열) 블록 디코더 디스패치                                            */
/* ------------------------------------------------------------------------- */

typedef void (*Hy41Decode8)(const void* streams, uint32_t n, uint32_t k, int b, uint32_t tr,
                            uint8_t* qbuf);

#define DEFINE_DECODE8(NAME, C, WPT)                                                               \
    static void decode8_##NAME(const void* streams, uint32_t n, uint32_t k, int b, uint32_t tr,    \
                               uint8_t* qbuf) {                                                    \
        (void)k;                                                                                   \
        const uint32_t* base = (const uint32_t*)streams;                                           \
        uint32_t rows16 = n >> 4;                                                                  \
        for (int j = 0; j < 8; ++j) {                                                              \
            size_t tile = (size_t)(b * 8 + j) * rows16 + tr;                                       \
            if (((C) == 6 || (C) == 8) && tr + 4 < rows16)                                       \
                __builtin_prefetch(base + (tile + 4) * (WPT), 0, 3);                               \
            decode_tile_##NAME(base + tile * (WPT), qbuf, 128, j * 16);                            \
        }                                                                                          \
    }

DEFINE_DECODE8(5, 5, 14)
DEFINE_DECODE8(6, 6, 16)
DEFINE_DECODE8(7, 7, 20)
DEFINE_DECODE8(8, 8, 24)
DEFINE_DECODE8(9, 9, 28)
DEFINE_DECODE8(10, 10, 32)
DEFINE_DECODE8(11, 11, 36)
DEFINE_DECODE8(12, 12, 40)
DEFINE_DECODE8(13, 13, 44)
DEFINE_DECODE8(14, 14, 48)

static void decode8_small(int code, const void* streams, uint32_t n, uint32_t k, int b, uint32_t tr,
                          uint8_t* qbuf) {
    (void)k;
    static const int wpt[5] = {4, 6, 8, 10, 12};
    const uint32_t* base = (const uint32_t*)streams;
    uint32_t rows16 = n >> 4;
    uint8_t tmp[256];
    for (int j = 0; j < 8; ++j) {
        size_t tile = (size_t)(b * 8 + j) * rows16 + tr;
        decode_tile_small(code, base + tile * (size_t)wpt[code], tmp);
        for (int r = 0; r < 16; ++r)
            memcpy(qbuf + (size_t)r * 128 + (size_t)j * 16, tmp + (size_t)r * 16, 16);
    }
}

#define DEFINE_DECODE8_SMALL(ID)                                                                   \
    static void decode8_##ID(const void* streams, uint32_t n, uint32_t k, int b, uint32_t tr,      \
                             uint8_t* qbuf) {                                                      \
        decode8_small(ID, streams, n, k, b, tr, qbuf);                                             \
    }

DEFINE_DECODE8_SMALL(0)
DEFINE_DECODE8_SMALL(1)
DEFINE_DECODE8_SMALL(2)
DEFINE_DECODE8_SMALL(3)
DEFINE_DECODE8_SMALL(4)

static void decode8_plain8(const void* streams, uint32_t n, uint32_t k, int b, uint32_t tr,
                           uint8_t* qbuf) {
    (void)n;
    const uint8_t* src = (const uint8_t*)streams;
    for (int r = 0; r < 16; ++r)
        memcpy(qbuf + (size_t)r * 128,
               src + (size_t)(tr * 16u + (uint32_t)r) * k + (size_t)b * 128u, 128);
}

static Hy41Decode8 decode8_for(uint32_t code_id) {
    switch (code_id) {
        case 0: return decode8_0;
        case 1: return decode8_1;
        case 2: return decode8_2;
        case 3: return decode8_3;
        case 4: return decode8_4;
        case 5: return decode8_5;
        case 6: return decode8_6;
        case 7: return decode8_7;
        case 8: return decode8_8;
        case 9: return decode8_9;
        case 10: return decode8_10;
        case 11: return decode8_11;
        case 12: return decode8_12;
        case 13: return decode8_13;
        case 14: return decode8_14;
        case 15: return decode8_plain8;
        default: return NULL;
    }
}

/* ------------------------------------------------------------------------- */
/* 디코드 API (fitq2_sm86.cuh `tile_row<C>` / `load_row_t<C>` 바이트 그대로)      */
/* ------------------------------------------------------------------------- */

void hy41_avx2_decode_tile(uint32_t code_id, const uint32_t* words, uint8_t out[256]) {
    if (code_id <= 4) {
        decode_tile_small((int)code_id, words, out);
        return;
    }
    if (code_id <= 14) {
        switch (code_id) {
            case 5: decode_tile_5(words, out, 16, 0); break;
            case 6: decode_tile_6(words, out, 16, 0); break;
            case 7: decode_tile_7(words, out, 16, 0); break;
            case 8: decode_tile_8(words, out, 16, 0); break;
            case 9: decode_tile_9(words, out, 16, 0); break;
            case 10: decode_tile_10(words, out, 16, 0); break;
            case 11: decode_tile_11(words, out, 16, 0); break;
            case 12: decode_tile_12(words, out, 16, 0); break;
            case 13: decode_tile_13(words, out, 16, 0); break;
            default: decode_tile_14(words, out, 16, 0); break;
        }
        if (code_id >= 12) {
            for (int i = 0; i < 256; ++i) out[i] ^= 0x80u;
        }
        return;
    }
    if (code_id == 15) {
        const uint8_t* src = (const uint8_t*)words;
        for (int i = 0; i < 256; ++i) out[i] = (uint8_t)(src[i] ^ 0x80u);
    }
}

/* ------------------------------------------------------------------------- */
/* GEMM: q[16x128] × A8[Mx128] → float 누산 (factored centre)                  */
/* ------------------------------------------------------------------------- */

static inline int hsum_epi32(__m256i acc) {
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

/* 코드 0..11: q_u8(<=57) unsigned × x_i8 signed → maddubs(오버플로 없음).
 * x 벡터 4개는 호출자가 미리 로드해 16행에서 재사용한다(로드 4x 절감). */
static inline __attribute__((always_inline)) int dot_unsigned_x(
    const uint8_t* q, __m256i x0, __m256i x1, __m256i x2, __m256i x3) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i p0 = _mm256_maddubs_epi16(
        _mm256_loadu_si256((const __m256i*)(const void*)(q + 0)), x0);
    __m256i p1 = _mm256_maddubs_epi16(
        _mm256_loadu_si256((const __m256i*)(const void*)(q + 32)), x1);
    __m256i p2 = _mm256_maddubs_epi16(
        _mm256_loadu_si256((const __m256i*)(const void*)(q + 64)), x2);
    __m256i p3 = _mm256_maddubs_epi16(
        _mm256_loadu_si256((const __m256i*)(const void*)(q + 96)), x3);
    __m256i acc = _mm256_add_epi32(
        _mm256_add_epi32(_mm256_madd_epi16(p0, ones), _mm256_madd_epi16(p1, ones)),
        _mm256_add_epi32(_mm256_madd_epi16(p2, ones), _mm256_madd_epi16(p3, ones)));
    return hsum_epi32(acc);
}

/* 코드 12..15: q를 signed(q-128)로 바꿔 signed×signed 정확 내적(포화 없음). */
static inline __attribute__((always_inline)) int dot_signed_x(
    const uint8_t* q, __m256i x0, __m256i x1, __m256i x2, __m256i x3) {
    const __m256i flip = _mm256_set1_epi8((char)0x80);
    __m256i qv0 = _mm256_xor_si256(
        _mm256_loadu_si256((const __m256i*)(const void*)(q + 0)), flip);
    __m256i qv1 = _mm256_xor_si256(
        _mm256_loadu_si256((const __m256i*)(const void*)(q + 32)), flip);
    __m256i qv2 = _mm256_xor_si256(
        _mm256_loadu_si256((const __m256i*)(const void*)(q + 64)), flip);
    __m256i qv3 = _mm256_xor_si256(
        _mm256_loadu_si256((const __m256i*)(const void*)(q + 96)), flip);
    __m256i a0 = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(qv0)),
                          _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x0))),
        _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(qv0, 1)),
                          _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x0, 1))));
    __m256i a1 = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(qv1)),
                          _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x1))),
        _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(qv1, 1)),
                          _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x1, 1))));
    __m256i a2 = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(qv2)),
                          _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x2))),
        _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(qv2, 1)),
                          _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x2, 1))));
    __m256i a3 = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(qv3)),
                          _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x3))),
        _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(qv3, 1)),
                          _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x3, 1))));
    __m256i acc = _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
    return hsum_epi32(acc);
}

static const float k_centre[16] = {
    1.5f, 1.0f, 7.5f, 15.0f, 15.0f, 15.0f, 22.5f, 22.5f,
    19.0f, 21.0f, 28.5f, 28.5f, -13.5f, -30.5f, -8.0f, 0.0f,
};

/* q <= 57이므로 4개 항의 합도 57*128*4 < 32768. 16비트에서 먼저
 * 두 타일을 합쳐 madd 수를 절반으로 줄이고 마지막에만 8행을 재배열한다. */
static inline __m256i pair_dot(const __m256i* q, const __m256i* x) {
    __m256i sum = _mm256_setzero_si256();
    _Pragma("GCC unroll 4")
    for (int i = 0; i < 8; i += 2) {
        __m256i a = _mm256_maddubs_epi16(q[i], x[i]);
        __m256i b = _mm256_maddubs_epi16(q[i+1], x[i+1]);
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_add_epi16(a,b), _mm256_set1_epi16(1)));
    }
    return sum;
}

static inline void pair_gemv(const uint8_t* buf, const int8_t* a, float sc, float bias, float* y) {
    __m256i x[8];
    for (int j = 0; j < 8; ++j)
        x[j] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(a + j*16)));
    for (int r = 0; r < 16; r += 8) {
        const __m256i* q = (const __m256i*)(buf + r*128);
        __m256i ab = _mm256_hadd_epi32(pair_dot(q, x), pair_dot(q+8, x));
        __m256i cd = _mm256_hadd_epi32(pair_dot(q+16, x), pair_dot(q+24, x));
        __m256i dots = _mm256_permutevar8x32_epi32(_mm256_hadd_epi32(ab,cd),
                                                   _mm256_setr_epi32(0,4,1,5,2,6,3,7));
        __m256 v = _mm256_sub_ps(_mm256_cvtepi32_ps(dots), _mm256_set1_ps(bias));
        _mm256_storeu_ps(y+r, _mm256_fmadd_ps(v, _mm256_set1_ps(sc), _mm256_loadu_ps(y+r)));
    }
}

static void hy41_gemm_rows(const Hy41Avx2Tensor* t, const int8_t* a, const float* scales,
                           const int32_t* sums, int m_tokens, uint32_t tr_begin, uint32_t tr_end,
                           float* y, uint32_t y_stride) {
    uint32_t n = t->n, k = t->k;
    int n_blocks = (int)(k >> 7);
    Hy41Decode8 d8 = decode8_for(t->code_id);
    if (!d8 || tr_begin >= tr_end) return;
    int signed_mode = t->code_id >= 12;
    uint32_t cid = t->code_id < 16 ? t->code_id : 15;
    float centre = k_centre[cid];
    uint32_t out_rows = (tr_end - tr_begin) << 4;
    uint32_t row_base = tr_begin << 4;
    uint8_t qbuf[16 * 128] __attribute__((aligned(32)));

    for (int m = 0; m < m_tokens; ++m)
        memset(y + (size_t)m * y_stride, 0, (size_t)out_rows * sizeof(float));

    for (int b = 0; b < n_blocks; ++b) {
        for (uint32_t tr = tr_begin; tr < tr_end; ++tr) {
            d8(t->streams, n, k, b, tr, qbuf);
            uint32_t local_off = (tr - tr_begin) << 4;
            for (int m = 0; m < m_tokens; ++m) {
                const int8_t* xm = a + (size_t)m * k + ((size_t)b << 7);
                __m256i x0 = _mm256_loadu_si256((const __m256i*)(const void*)(xm + 0));
                __m256i x1 = _mm256_loadu_si256((const __m256i*)(const void*)(xm + 32));
                __m256i x2 = _mm256_loadu_si256((const __m256i*)(const void*)(xm + 64));
                __m256i x3 = _mm256_loadu_si256((const __m256i*)(const void*)(xm + 96));
                float sc = scales[(size_t)m * (size_t)n_blocks + (size_t)b];
                float sm = (float)sums[(size_t)m * (size_t)n_blocks + (size_t)b];
                float* ym = y + (size_t)m * y_stride + (size_t)local_off;
                if (cid == 6 || cid == 8 || cid == 10) {
                    pair_gemv(qbuf, xm, sc, centre * sm, ym);
                } else if (!signed_mode) {
                    _Pragma("GCC unroll 4")
                    for (int r = 0; r < 16; ++r) {
                        int dot = dot_unsigned_x(qbuf + (size_t)r * 128, x0, x1, x2, x3);
                        ym[r] = fmaf(sc, (float)dot - centre * sm, ym[r]);
                    }
                } else {
                    _Pragma("GCC unroll 4")
                    for (int r = 0; r < 16; ++r) {
                        int dot = dot_signed_x(qbuf + (size_t)r * 128, x0, x1, x2, x3);
                        ym[r] = fmaf(sc, (float)dot - centre * sm, ym[r]);
                    }
                }
            }
        }
    }
    for (int m = 0; m < m_tokens; ++m) {
        float* ym = y + (size_t)m * y_stride;
        for (uint32_t r = 0; r < out_rows; ++r) ym[r] *= t->s_row[row_base + r] * t->unit;
    }
}

static void hy41_gemm(const Hy41Avx2Tensor* t, const int8_t* a, const float* scales,
                      const int32_t* sums, int m_tokens, float* y) {
    hy41_gemm_rows(t, a, scales, sums, m_tokens, 0, t->n >> 4, y, t->n);
}

/* ------------------------------------------------------------------------- */
/* 전문가 파이프라인                                                           */
/* ------------------------------------------------------------------------- */

static inline int sign_bit(const uint32_t* bits, uint32_t i) {
    return (int)((bits[i >> 5] >> (i & 31)) & 1u);
}

static void fwht128(float* x) {
    /* 8개씩 처음 세 단계를 레지스터에서 수행하고 나머지는 연속 벡터끼리 더한다. */
    for (int i = 0; i < 128; i += 8) {
        __m256 v = _mm256_loadu_ps(x+i);
        __m256 t = _mm256_permute_ps(v, 0xb1);
        v = _mm256_blend_ps(_mm256_add_ps(v,t), _mm256_sub_ps(t,v), 0xaa);
        t = _mm256_permute_ps(v, 0x4e);
        v = _mm256_blend_ps(_mm256_add_ps(v,t), _mm256_sub_ps(t,v), 0xcc);
        t = _mm256_permute2f128_ps(v,v,1);
        _mm256_storeu_ps(x+i, _mm256_blend_ps(_mm256_add_ps(v,t), _mm256_sub_ps(t,v), 0xf0));
    }
    for (int h = 8; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += 2 * h) {
            for (int j = 0; j < h; ++j) {
                float a = x[i + j];
                float b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
        }
    }
}

static inline size_t align_up(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

size_t hy41_avx2_scratch_bytes(int m) {
    int mm = m < 1 ? 1 : (m > 16 ? 16 : m);
    size_t off = 0;
    off = align_up(off + (size_t)mm * HY41_HIDDEN * sizeof(float), HY41_SCRATCH_ALIGN);
    off = align_up(off + (size_t)mm * HY41_INTER, HY41_SCRATCH_ALIGN);
    off = align_up(off + (size_t)mm * 12u * sizeof(float), HY41_SCRATCH_ALIGN);
    off = align_up(off + (size_t)mm * 12u * sizeof(int32_t), HY41_SCRATCH_ALIGN);
    off = align_up(off + (size_t)HY41_INTER * sizeof(float), HY41_SCRATCH_ALIGN);
    return off + HY41_SCRATCH_ALIGN;
}

void hy41_avx2_run_expert_batch(const Hy41Avx2Tensor* gate_up, const Hy41Avx2Tensor* down,
                                const int8_t* x_i8, const float* scale_a, const int32_t* sum_a,
                                int m_tokens, const float* router_w, float* y_exp, void* scratch) {
    if (!gate_up || !down || !x_i8 || !scale_a || !sum_a || !y_exp || !scratch) return;
    if (m_tokens < 1 || m_tokens > 16) return;
    if (gate_up->code_id > 15 || down->code_id > 15) return;

    uintptr_t base = ((uintptr_t)scratch + (HY41_SCRATCH_ALIGN - 1u)) &
                     ~(uintptr_t)(HY41_SCRATCH_ALIGN - 1u);
    size_t off = 0;
    float* gu_out = (float*)(void*)(base + off);
    off = align_up(off + (size_t)m_tokens * HY41_HIDDEN * sizeof(float), HY41_SCRATCH_ALIGN);
    int8_t* a_dn = (int8_t*)(void*)(base + off);
    off = align_up(off + (size_t)m_tokens * HY41_INTER, HY41_SCRATCH_ALIGN);
    float* sc_dn = (float*)(void*)(base + off);
    off = align_up(off + (size_t)m_tokens * 12u * sizeof(float), HY41_SCRATCH_ALIGN);
    int32_t* sum_dn = (int32_t*)(void*)(base + off);
    off = align_up(off + (size_t)m_tokens * 12u * sizeof(int32_t), HY41_SCRATCH_ALIGN);
    float* hbuf = (float*)(void*)(base + off);

    /* 1) gate_up GEMM */
    hy41_gemm(gate_up, x_i8, scale_a, sum_a, m_tokens, gu_out);

    /* 2) 토큰별 mid: 역회전(128) → Clamped SwiGLU(10) → down sign_in+FWHT128+A8 양자화 */
    for (int m = 0; m < m_tokens; ++m) {
        float* g = gu_out + (size_t)m * HY41_HIDDEN;
        for (int b = 0; b < 24; ++b) {
            float* blk = g + ((size_t)b << 7);
            fwht128(blk);
            for (int i = 0; i < 128; ++i) {
                uint32_t gi = (uint32_t)((b << 7) + i);
                float v = blk[i];
                if (gate_up->out_signs && sign_bit(gate_up->out_signs, gi)) v = -v;
                blk[i] = v * HY41_NORM128;
            }
        }
        for (uint32_t i = 0; i < HY41_INTER; ++i) {
            float gg = g[i];
            if (gg > 10.0f) gg = 10.0f;
            float uu = g[HY41_INTER + i];
            if (uu > 10.0f) uu = 10.0f;
            else if (uu < -10.0f) uu = -10.0f;
            float silu = gg / (1.0f + expf(-gg));
            hbuf[i] = silu * uu;
        }
        for (int b = 0; b < 12; ++b) {
            float* blk = hbuf + ((size_t)b << 7);
            for (int i = 0; i < 128; ++i) {
                uint32_t gi = (uint32_t)((b << 7) + i);
                if (down->sign_in && sign_bit(down->sign_in, gi)) blk[i] = -blk[i];
            }
            fwht128(blk);
            float peak = 0.0f;
            for (int i = 0; i < 128; ++i) {
                blk[i] *= HY41_NORM128;
                float av = fabsf(blk[i]);
                if (av > peak) peak = av;
            }
            float amax = peak > 1e-8f ? peak : 1e-8f;
            float inv = 127.0f / amax;
            int32_t sum = 0;
            int8_t* dst = a_dn + (size_t)m * HY41_INTER + ((size_t)b << 7);
            for (int i = 0; i < 128; ++i) {
                int q = (int)rintf(blk[i] * inv);
                if (q > 127) q = 127;
                else if (q < -127) q = -127;
                dst[i] = (int8_t)q;
                sum += q;
            }
            sc_dn[(size_t)m * 12u + (size_t)b] = amax / 127.0f;
            sum_dn[(size_t)m * 12u + (size_t)b] = sum;
        }
    }

    /* 3) down 부호는 전문가마다 달라 역회전과 가중합의 순서를 바꿀 수 없다. */
    hy41_gemm(down, a_dn, sc_dn, sum_dn, m_tokens, y_exp);
    for (int m = 0; m < m_tokens; ++m) {
        float* ym = y_exp + (size_t)m * HY41_INTER;
        for (int b = 0; b < 12; ++b) fwht128(ym + 128*b);
        float w = router_w ? router_w[m] : 1.0f;
        for (uint32_t i = 0; i < HY41_INTER; ++i) {
            float v = ym[i];
            if (down->out_signs && sign_bit(down->out_signs, i)) v = -v;
            ym[i] = (v * HY41_NORM128) * w;
        }
    }
}

/* miss < num_threads용 128-블록(blk=0..11) 수평 분할 Stage 1:
 * gate[blk] + up[blk] → 역-FWHT128/out_signs → Clamped SwiGLU(10) → down sign_in+FWHT128+A8.
 * 단일스레드 hy41_avx2_run_expert_batch와 모든 부동소수 연산 순서가 비트 동일하다. */
void hy41_avx2_run_expert_stage1_blk(const Hy41Avx2Tensor* gate_up, const Hy41Avx2Tensor* down,
                                     const int8_t* x_i8, const float* scale_a, const int32_t* sum_a,
                                     int m_tokens, int blk, int8_t* a_dn, float* sc_dn,
                                     int32_t* sum_dn) {
    if (!gate_up || !down || !x_i8 || !scale_a || !sum_a || !a_dn || !sc_dn || !sum_dn) return;
    if (m_tokens < 1 || m_tokens > 16 || blk < 0 || blk >= 12) return;
    if (gate_up->code_id > 15 || down->code_id > 15) return;

    float g_blk[16 * 128] __attribute__((aligned(32)));
    float u_blk[16 * 128] __attribute__((aligned(32)));
    float hbuf[128] __attribute__((aligned(32)));
    uint32_t tr_g = (uint32_t)blk * 8u;
    uint32_t tr_u = 96u + tr_g;
    uint32_t base_i = (uint32_t)blk << 7;

    hy41_gemm_rows(gate_up, x_i8, scale_a, sum_a, m_tokens, tr_g, tr_g + 8u, g_blk, 128u);
    hy41_gemm_rows(gate_up, x_i8, scale_a, sum_a, m_tokens, tr_u, tr_u + 8u, u_blk, 128u);

    for (int m = 0; m < m_tokens; ++m) {
        float* gb = g_blk + (size_t)m * 128u;
        float* ub = u_blk + (size_t)m * 128u;
        fwht128(gb);
        fwht128(ub);
        for (int i = 0; i < 128; ++i) {
            uint32_t gi = base_i + (uint32_t)i;
            uint32_t ui = HY41_INTER + gi;
            float gv = gb[i];
            if (gate_up->out_signs && sign_bit(gate_up->out_signs, gi)) gv = -gv;
            gv *= HY41_NORM128;
            if (gv > 10.0f) gv = 10.0f;

            float uv = ub[i];
            if (gate_up->out_signs && sign_bit(gate_up->out_signs, ui)) uv = -uv;
            uv *= HY41_NORM128;
            if (uv > 10.0f) uv = 10.0f;
            else if (uv < -10.0f) uv = -10.0f;

            float h = (gv / (1.0f + expf(-gv))) * uv;
            if (down->sign_in && sign_bit(down->sign_in, gi)) h = -h;
            hbuf[i] = h;
        }
        fwht128(hbuf);
        float peak = 0.0f;
        for (int i = 0; i < 128; ++i) {
            hbuf[i] *= HY41_NORM128;
            float av = fabsf(hbuf[i]);
            if (av > peak) peak = av;
        }
        float amax = peak > 1e-8f ? peak : 1e-8f;
        float inv = 127.0f / amax;
        int32_t sum = 0;
        int8_t* dst = a_dn + (size_t)m * HY41_INTER + (size_t)base_i;
        for (int i = 0; i < 128; ++i) {
            int q = (int)rintf(hbuf[i] * inv);
            if (q > 127) q = 127;
            else if (q < -127) q = -127;
            dst[i] = (int8_t)q;
            sum += q;
        }
        sc_dn[(size_t)m * 12u + (size_t)blk] = amax / 127.0f;
        sum_dn[(size_t)m * 12u + (size_t)blk] = sum;
    }
}

/* miss < num_threads용 128-블록(blk=0..11) 수평 분할 Stage 2:
 * down[blk] GEMM → 역-FWHT128 → out_signs → * norm128 * router_w[m] → y_exp[m, blk*128..+128]. */
void hy41_avx2_run_expert_stage2_blk(const Hy41Avx2Tensor* down, const int8_t* a_dn,
                                     const float* sc_dn, const int32_t* sum_dn, int m_tokens,
                                     const float* router_w, int blk, float* y_exp) {
    if (!down || !a_dn || !sc_dn || !sum_dn || !y_exp) return;
    if (m_tokens < 1 || m_tokens > 16 || blk < 0 || blk >= 12) return;
    if (down->code_id > 15) return;

    float y_blk[16 * 128] __attribute__((aligned(32)));
    uint32_t tr_d = (uint32_t)blk * 8u;
    uint32_t base_i = (uint32_t)blk << 7;

    hy41_gemm_rows(down, a_dn, sc_dn, sum_dn, m_tokens, tr_d, tr_d + 8u, y_blk, 128u);

    for (int m = 0; m < m_tokens; ++m) {
        float* yb = y_blk + (size_t)m * 128u;
        fwht128(yb);
        float w = router_w ? router_w[m] : 1.0f;
        float* dst = y_exp + (size_t)m * HY41_INTER + (size_t)base_i;
        for (int i = 0; i < 128; ++i) {
            uint32_t gi = base_i + (uint32_t)i;
            float v = yb[i];
            if (down->out_signs && sign_bit(down->out_signs, gi)) v = -v;
            dst[i] = (v * HY41_NORM128) * w;
        }
    }
}
