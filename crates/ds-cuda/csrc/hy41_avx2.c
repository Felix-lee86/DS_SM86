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

/* PAIR=1: 행쌍 레이아웃 [행쌍][열 타일][2][16] 32B 저장(pair_gemv 직결, 단일 타일 stride=16이면
 * [16][16] 행 우선과 동일). PAIR=0: 행 우선 [16][stride] (부호 코덱 13 → dot_signed_x).
 * 창 워드: 순환 v[j] = w[imin-1+j] 한 번 로드 → prev = v[idx], cur = v[idx+1]
 * (idx는 그룹 내 비감소, 최대 2). 타일 밖 읽기·순환 경계만 스칼라 조립. */
#define DEFINE_DECODE_V4(NAME, C, S, FB, COMB, QMODE, PAIR)                                        \
    static inline void decode_tile_##NAME(const uint32_t* w, uint8_t* out, int out_stride,          \
                                          int col_off) {                                           \
        enum { WW = 2 * (S), WPT_ = 2 * (S) + 8 * (FB) };                                          \
        const uint32_t* fine = w + WW;                                                             \
        const __m256i kv0 = _mm256_loadu_si256((const __m256i*)(const void*)k_k0v_l);              \
        const __m256i kv1 = _mm256_loadu_si256((const __m256i*)(const void*)k_k1v_l);              \
        const __m256i nibv = _mm256_set1_epi32(0x0f0f0f0f);                                        \
        _Pragma("GCC unroll 8")                                                                    \
        for (int k = 0; k < 8; ++k) {                                                              \
            const Hy41GrpTab* gt = &k_grp[(C) - 5][k];                                             \
            const int im = gt->imin;                                                               \
            __m128i v4;                                                                            \
            if (im == 0)                                                                           \
                v4 = _mm_alignr_epi8(_mm_loadu_si128((const __m128i*)(const void*)w),              \
                                     _mm_loadu_si128((const __m128i*)(const void*)(w + WW - 4)),   \
                                     12);                                                          \
            else if (im + 2 >= WPT_ || im + gt->idx[7] >= WW)                                      \
                v4 = _mm_setr_epi32((int)w[(im - 1) % WW], (int)w[im % WW],                        \
                                    (int)w[(im + 1) % WW], (int)w[(im + 2) % WW]);                 \
            else                                                                                   \
                v4 = _mm_loadu_si128((const __m128i*)(const void*)(w + im - 1));                   \
            __m256i v8 = _mm256_broadcastsi128_si256(v4);                                          \
            __m256i idxv = _mm256_loadu_si256((const __m256i*)(const void*)gt->idx);               \
            __m256i prev = _mm256_permutevar8x32_epi32(v8, idxv);                                  \
            __m256i cur = _mm256_permutevar8x32_epi32(                                             \
                v8, _mm256_add_epi32(idxv, _mm256_set1_epi32(1)));                                 \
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
            if (PAIR) {                                                                            \
                _mm256_storeu_si256((__m256i*)(void*)(out + (2 * k) * out_stride + 2 * col_off), qv); \
            } else {                                                                               \
                __m128i lo = _mm256_castsi256_si128(qv);                                           \
                __m128i hi = _mm256_extracti128_si256(qv, 1);                                      \
                _mm_storeu_si128((__m128i*)(void*)(out + (2 * k) * out_stride + col_off), lo);     \
                _mm_storeu_si128((__m128i*)(void*)(out + (2 * k + 1) * out_stride + col_off), hi); \
            }                                                                                      \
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
            /* 레인 l 바이트 e = fine 비트(8e+l): 가변 시프트(Haswell 2×p0) 대신 AND+비교(p0 0회). */
            __m256i f = _mm256_and_si256(_mm256_set1_epi32((int)w[16 + r/2]),
                                         _mm256_setr_epi32(0x01010101, 0x02020202, 0x04040404,
                                                           0x08080808, 0x10101010, 0x20202020,
                                                           0x40404040, (int)0x80808080));
            q = _mm256_add_epi32(q, _mm256_andnot_si256(_mm256_cmpeq_epi8(f, _mm256_setzero_si256()),
                                                        _mm256_set1_epi8(8)));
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

/* lanes=rows 디코더(C7 S=10, C9 S=6): 64비트 레인 하나가 행 하나다.
 * 행 r의 4스텝 창은 모두 스트림 바이트 R*r 근처 8바이트(BE) X 안에 있고, 행 간 오프셋이
 * 바이트 정렬(S*4 비트 = 8의 배수)이라 스텝 P의 창 = X >> c_P (즉치, 행 공통)다.
 * 레인 배치 [r0P0 r0P1 r1P0 r1P1 | r2P0 r2P1 r3P0 r3P1] / [.. P2 P3 ..] 두 벡터를 만들고
 * 64비트 unpack + 128비트 교환으로 행쌍 [행 2k | 행 2k+1] 32B 저장(기존 PAIR 레이아웃 동일).
 * vpermd·가변 시프트 0회. 스트림 바이트 s의 메모리 위치 = s ^ 3(워드 내 MSB 우선). */
#define ROWS_KV(a, b) _mm256_setr_epi32((int)(a), (int)(b), (int)(a), (int)(b), \
                                        (int)(a), (int)(b), (int)(a), (int)(b))
static inline __attribute__((always_inline)) void rows_store(__m256i q01, __m256i q23, uint8_t* out,
                                                             int stride, int col, int q) {
    __m256i lo = _mm256_unpacklo_epi64(q01, q23), hi = _mm256_unpackhi_epi64(q01, q23);
    _mm256_storeu_si256((__m256i*)(void*)(out + (4 * q) * stride + 2 * col),
                        _mm256_permute2x128_si256(lo, hi, 0x20));
    _mm256_storeu_si256((__m256i*)(void*)(out + (4 * q + 2) * stride + 2 * col),
                        _mm256_permute2x128_si256(lo, hi, 0x31));
}

/* C=7 (fq2p5): S=10, fb=0, COMB=1. 행 r의 X = 스트림 바이트 [5r-3, 5r+5). */
static inline void decode_tile_7(const uint32_t* w, uint8_t* out, int stride, int col) {
    const __m256i shuf = _mm256_setr_epi8(11, 4, 5, 6, 7, 0, 1, 2, 14, 15, 8, 9, 10, 11, 4, 5,
                                          9, 10, 11, 4, 5, 6, 7, 0, 12, 13, 14, 15, 8, 9, 10, 11);
    const __m256i k0a = ROWS_KV(k_k0[0], k_k0[1]), k0b = ROWS_KV(k_k0[2], k_k0[3]);
    const __m256i k1a = ROWS_KV(k_k1[0], k_k1[1]), k1b = ROWS_KV(k_k1[2], k_k1[3]);
    const __m256i nib = _mm256_set1_epi8(15);
    _Pragma("GCC unroll 4")
    for (int q = 0; q < 4; ++q) {
        __m128i lo = q ? _mm_loadu_si128((const __m128i*)(const void*)(w + 5 * q - 1))
                       : _mm_alignr_epi8(_mm_loadu_si128((const __m128i*)(const void*)w),
                                         _mm_loadu_si128((const __m128i*)(const void*)(w + 16)), 12);
        __m128i hi = _mm_loadu_si128((const __m128i*)(const void*)(w + 5 * q + 1));
        __m256i x = _mm256_shuffle_epi8(_mm256_set_m128i(hi, lo), shuf);
        __m256i v01 = _mm256_blend_epi32(_mm256_srli_epi64(x, 30), _mm256_slli_epi64(x, 12), 0xAA);
        __m256i v23 = _mm256_blend_epi32(_mm256_srli_epi64(x, 10), _mm256_shuffle_epi32(x, 0xA0), 0xAA);
        __m256i q01 = _mm256_add_epi32(foldv(_mm256_mullo_epi32(v01, k0a)),
                                       _mm256_and_si256(_mm256_mullo_epi32(v01, k1a), nib));
        __m256i q23 = _mm256_add_epi32(foldv(_mm256_mullo_epi32(v23, k0b)),
                                       _mm256_and_si256(_mm256_mullo_epi32(v23, k1b), nib));
        rows_store(q01, q23, out, stride, col, q);
    }
}

/* C=9 (fq3p5): S=6(L=24), fb=2, QMODE=2. 행 r의 X = 스트림 바이트 [3r-3, 3r+5)
 * (끝 2바이트는 창 밖이라 q=3에서 fine 워드를 읽어도 결과 무관). fine[r] 2비트×(P, 바이트). */
static inline void decode_tile_9(const uint32_t* w, uint8_t* out, int stride, int col) {
    const __m256i shuf = _mm256_setr_epi8(11, 4, 5, 6, 7, 0, 1, 2, 8, 9, 10, 11, 4, 5, 6, 7,
                                          9, 10, 11, 4, 5, 6, 7, 0, 14, 15, 8, 9, 10, 11, 4, 5);
    const __m256i k0a = ROWS_KV(k_k0[0], k_k0[1]), k0b = ROWS_KV(k_k0[2], k_k0[3]);
    const __m256i m24 = _mm256_set1_epi32(0x00ffffff), c12 = _mm256_set1_epi8(12);
    const uint32_t* fine = w + 12;
    _Pragma("GCC unroll 4")
    for (int q = 0; q < 4; ++q) {
        __m128i lo = q ? _mm_loadu_si128((const __m128i*)(const void*)(w + 3 * q - 1))
                       : _mm_alignr_epi8(_mm_loadu_si128((const __m128i*)(const void*)w),
                                         _mm_loadu_si128((const __m128i*)(const void*)(w + 8)), 12);
        __m128i hi = _mm_loadu_si128((const __m128i*)(const void*)(w + 3 * q));
        __m256i x = _mm256_shuffle_epi8(_mm256_set_m128i(hi, lo), shuf);
        __m256i v01 = _mm256_and_si256(
            _mm256_blend_epi32(_mm256_srli_epi64(x, 34), _mm256_slli_epi64(x, 4), 0xAA), m24);
        __m256i v23 = _mm256_and_si256(
            _mm256_blend_epi32(_mm256_srli_epi64(x, 22), _mm256_bslli_epi128(x, 2), 0xAA), m24);
        __m256i f = _mm256_permutevar8x32_epi32(
            _mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(const void*)(fine + 4 * q))),
            _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3));
        __m256i f01 = _mm256_and_si256(_mm256_blend_epi32(_mm256_slli_epi32(f, 2), f, 0xAA), c12);
        __m256i f23 = _mm256_and_si256(
            _mm256_blend_epi32(_mm256_srli_epi32(f, 2), _mm256_srli_epi32(f, 4), 0xAA), c12);
        __m256i q01 = _mm256_add_epi32(foldv(_mm256_mullo_epi32(v01, k0a)), f01);
        __m256i q23 = _mm256_add_epi32(foldv(_mm256_mullo_epi32(v23, k0b)), f23);
        rows_store(q01, q23, out, stride, col, q);
    }
}
#undef ROWS_KV

/* C=5 (fq1p75): S=7, fb=0 */
DEFINE_DECODE_V4(5, 5, 7, 0, 0, 0, 1)
/* C=11 (fq4p5): S=10, fb=2 */
DEFINE_DECODE_V4(11, 11, 10, 2, 1, 2, 1)
/* C=13 (fq5p5): S=6, fb=4 — 부호 코덱은 행 우선 유지 */
DEFINE_DECODE_V4(13, 13, 6, 4, 1, 4, 0)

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
            if (tr + 4 < rows16)                                                                   \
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

/* 코드 12..15: q_s8 = q_u8 - 128 항등식을 q_u8 = 2*(q_u8>>1) + (q_u8&1)로 분해해
 * 포화 없는 maddubs_epi16으로 정확 내적(비트 동일, Haswell Port5 병목 해소). */
static inline __attribute__((always_inline)) int dot_signed_x(
    const uint8_t* q, __m256i x0, __m256i x1, __m256i x2, __m256i x3, int32_t sum_x) {
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i mask7f = _mm256_set1_epi8(0x7f);
    const __m256i mask01 = _mm256_set1_epi8(0x01);
    __m256i q0 = _mm256_loadu_si256((const __m256i*)(const void*)(q + 0));
    __m256i q1 = _mm256_loadu_si256((const __m256i*)(const void*)(q + 32));
    __m256i q2 = _mm256_loadu_si256((const __m256i*)(const void*)(q + 64));
    __m256i q3 = _mm256_loadu_si256((const __m256i*)(const void*)(q + 96));

    __m256i h0 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q0, 1), mask7f), x0);
    __m256i h1 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q1, 1), mask7f), x1);
    __m256i h2 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q2, 1), mask7f), x2);
    __m256i h3 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q3, 1), mask7f), x3);
    __m256i acc_hi = _mm256_add_epi32(
        _mm256_add_epi32(_mm256_madd_epi16(h0, ones), _mm256_madd_epi16(h1, ones)),
        _mm256_add_epi32(_mm256_madd_epi16(h2, ones), _mm256_madd_epi16(h3, ones)));

    __m256i l0 = _mm256_maddubs_epi16(_mm256_and_si256(q0, mask01), x0);
    __m256i l1 = _mm256_maddubs_epi16(_mm256_and_si256(q1, mask01), x1);
    __m256i l2 = _mm256_maddubs_epi16(_mm256_and_si256(q2, mask01), x2);
    __m256i l3 = _mm256_maddubs_epi16(_mm256_and_si256(q3, mask01), x3);
    __m256i lsum = _mm256_add_epi16(_mm256_add_epi16(l0, l1), _mm256_add_epi16(l2, l3));
    __m256i acc_lo = _mm256_madd_epi16(lsum, ones);

    __m256i total = _mm256_add_epi32(_mm256_slli_epi32(acc_hi, 1), acc_lo);
    return hsum_epi32(total) - (sum_x << 7);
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

/* ------------------------------------------------------------------------- */
/* CPU 고속 포맷 Q6_0 / Q5_0 g32 (code 16 / 17)                                 */
/* ------------------------------------------------------------------------- */
/* FITQ2 디코드(타일 윈도우·centre)를 로드 시 1회만 수행해 회전 도메인 그대로
 * 그룹-32 정수로 재패킹한다. 실가중치 = s_row*unit * d_g * (u - off).
 *  - d_g(f16)는 FITQ2 반-정수 격자 단위(0.5)의 배수: 그룹의 2(q-centre)가 6/5비트에
 *    정확히 들어가면 d_g = 0.5*j(정수 j)로 **무손실**, 아니면 amax 반올림 폴백.
 *  - 행 레이아웃(K=1536, G=48): [f16 d][G] | qs[16][G] (하위 4비트, 바이트 j = v[j] | v[j+16]<<4)
 *    | qh[G] (Q6: bit4 평면 32비트 + bit5 평면 32비트, Q5: bit4 평면 32비트).
 *  - 입력 A8(회전 도메인, 블록-128 스케일)과 출력 역회전 경로는 FITQ2와 동일하게 공유한다
 *    (활성 쪽 FWHT는 토큰당 O(n log n)라 가중치 바이트 대비 무시 가능). */
#define HY41_CODE_Q6 16u
#define HY41_CODE_Q5 17u
/* Q4_0 g32(code 18, 4.5 bpw): [f16 d][16B nibbles], qh 없음. 3.05bpw(2.5/3.0 bpw 원본) 전용 초고속. */
#define HY41_CODE_Q4 18u
#define HY41_FAST_MAX_G 48u
#define HY41_MAX_M_C 16
/* 손실 폴백 클리핑 후보 수·간격(최소제곱 재적합과 병용). */
#ifndef HY41_FAST_CAND
#define HY41_FAST_CAND 4
#endif
#define HY41_FAST_CSTEP 0.05f

static inline uint32_t fast_qh_bytes(uint32_t code) {
    return code == HY41_CODE_Q6 ? 8u : (code == HY41_CODE_Q5 ? 4u : 0u);
}
static inline int fast_off(uint32_t code) {
    return code == HY41_CODE_Q6 ? 32 : (code == HY41_CODE_Q5 ? 16 : 8);
}

size_t hy41_fast_row_bytes(uint32_t code, uint32_t k) {
    if ((code != HY41_CODE_Q6 && code != HY41_CODE_Q5 && code != HY41_CODE_Q4) || k == 0 || (k & 127u) ||
        (k >> 5) > HY41_FAST_MAX_G)
        return 0;
    return (size_t)(k >> 5) * (2u + 16u + fast_qh_bytes(code));
}

static inline __m256i bytes_from_bits_32(const uint8_t* p) {
    uint32_t x32;
    memcpy(&x32, p, sizeof(x32));
    const __m256i shuf = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                           0x0101010101010101LL, 0x0000000000000000LL);
    __m256i b = _mm256_shuffle_epi8(_mm256_set1_epi32((int)x32), shuf);
    b = _mm256_or_si256(b, _mm256_set1_epi64x(0x7fbfdfeff7fbfdfeLL));
    return _mm256_cmpeq_epi8(b, _mm256_set1_epi64x(-1));
}

static inline __attribute__((always_inline)) __m256i fast_unpack(const uint8_t* qs,
                                                                 const uint8_t* qh, int qhb) {
    __m128i t = _mm_loadu_si128((const __m128i*)(const void*)qs);
    __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(t), _mm_srli_epi16(t, 4), 1);
    v = _mm256_and_si256(v, _mm256_set1_epi8(0x0f));
    if (qhb == 0) return v;
    v = _mm256_or_si256(v, _mm256_and_si256(bytes_from_bits_32(qh), _mm256_set1_epi8(0x10)));
    if (qhb == 8)
        v = _mm256_or_si256(v,
                            _mm256_and_si256(bytes_from_bits_32(qh + 4), _mm256_set1_epi8(0x20)));
    return v;
}

static inline float hsum_ps(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

/* 1행 × mc(1..4) 토큰: 가중치 언팩은 토큰 간 공유, 블록-128마다 A8 스케일을 곱한다. */
static inline __attribute__((always_inline)) void fast_row_mc(
    const uint8_t* row, uint32_t gsize, uint32_t qhb, uint32_t G,
    const int8_t* a, uint32_t k, const float* sc, uint32_t nb, const __m256i* xo, int m0,
    const int mc, float rs, float* y, uint32_t y_stride, uint32_t local) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[4], blk[4];
    for (int j = 0; j < 4; ++j) acc[j] = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        for (int j = 0; j < 4; ++j) blk[j] = _mm256_setzero_ps();
        for (uint32_t gg = 0; gg < 4; ++gg) {
            uint32_t g = b * 4u + gg;
            const uint8_t* grp = row + (size_t)g * gsize;
            uint16_t dh;
            memcpy(&dh, grp, 2);
            __m256i w = fast_unpack(grp + 2, grp + 18, (int)qhb);
            __m256 d = _mm256_set1_ps(_cvtsh_ss(dh));
            for (int j = 0; j < mc; ++j) {
                int m = m0 + j;
                __m256i x = _mm256_loadu_si256(
                    (const __m256i*)(const void*)(a + (size_t)m * k + 32u * g));
                __m256i p = _mm256_sub_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), ones), xo[(size_t)m * G + g]);
                blk[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), d, blk[j]);
            }
        }
        for (int j = 0; j < mc; ++j)
            acc[j] = _mm256_fmadd_ps(blk[j], _mm256_set1_ps(sc[(size_t)(m0 + j) * nb + b]), acc[j]);
    }
    for (int j = 0; j < mc; ++j)
        y[(size_t)(m0 + j) * y_stride + local] = hsum_ps(acc[j]) * rs;
}

static void fast_gemm_rows(const Hy41Avx2Tensor* t, const int8_t* a, const float* scales,
                           int m_tokens, uint32_t tr_begin, uint32_t tr_end, float* y,
                           uint32_t y_stride) {
    const uint32_t k = t->k, G = k >> 5, nb = k >> 7;
    const uint32_t qhb = fast_qh_bytes(t->code_id);
    const size_t rb = hy41_fast_row_bytes(t->code_id, k);
    if (!rb || tr_begin >= tr_end) return;
    const __m256i off = _mm256_set1_epi8((char)fast_off(t->code_id));
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i xo[HY41_MAX_M_C * HY41_FAST_MAX_G];
    for (int m = 0; m < m_tokens; ++m)
        for (uint32_t g = 0; g < G; ++g) {
            __m256i x = _mm256_loadu_si256(
                (const __m256i*)(const void*)(a + (size_t)m * k + 32u * g));
            xo[(size_t)m * G + g] = _mm256_madd_epi16(_mm256_maddubs_epi16(off, x), ones);
        }
    const uint8_t* base = (const uint8_t*)t->streams;
    const uint32_t gsize = 2u + 16u + qhb;
    for (uint32_t r = tr_begin << 4; r < (tr_end << 4); ++r) {
        const uint8_t* row = base + (size_t)r * rb;
        float rs = t->s_row[r] * t->unit;
        uint32_t local = r - (tr_begin << 4);
        for (int m0 = 0; m0 < m_tokens; m0 += 4) {
            switch (m_tokens - m0) {
                case 1: fast_row_mc(row, gsize, qhb, G, a, k, scales, nb, xo, m0, 1, rs, y, y_stride, local); break;
                case 2: fast_row_mc(row, gsize, qhb, G, a, k, scales, nb, xo, m0, 2, rs, y, y_stride, local); break;
                case 3: fast_row_mc(row, gsize, qhb, G, a, k, scales, nb, xo, m0, 3, rs, y, y_stride, local); break;
                default: fast_row_mc(row, gsize, qhb, G, a, k, scales, nb, xo, m0, 4, rs, y, y_stride, local); break;
            }
        }
    }
}

static inline int hmax_epi32(__m256i v) {
    __m128i m = _mm_max_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    m = _mm_max_epi32(m, _mm_shuffle_epi32(m, 0x4e));
    m = _mm_max_epi32(m, _mm_shuffle_epi32(m, 0xb1));
    return _mm_cvtsi128_si32(m);
}

static inline int hor_epi32(__m256i v) {
    __m128i m = _mm_or_si128(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    m = _mm_or_si128(m, _mm_shuffle_epi32(m, 0x4e));
    m = _mm_or_si128(m, _mm_shuffle_epi32(m, 0xb1));
    return _mm_cvtsi128_si32(m);
}

/* int32 ×4 벡터(값 0..31 순서) → u8 32바이트(값 순서). */
static inline __m256i pack_u8_32(const __m256i* u) {
    __m256i c = _mm256_packus_epi16(_mm256_packs_epi32(u[0], u[1]), _mm256_packs_epi32(u[2], u[3]));
    return _mm256_permutevar8x32_epi32(c, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}

/* 그룹 1개(원시 q 32바이트) 양자화·패킹. t = 2(q - centre) 정수. 반환 1 = 무손실.
 *  - 무손실 격자: 2의 거듭제곱 d(정수 centre면 t가 짝수 → d=2 등)로 전 원소가 나눠떨어지고
 *    t/d가 [-off, off-1]에 들어가면 d_g = 0.5*d (f16 정확 표현).
 *  - 손실 폴백(make_qx_quants 방식): 클리핑 후보 HY41_FAST_CAND개마다 반올림 → 최소제곱 스케일 재적합
 *    → f16 반올림 스케일로 재반올림, 그룹 SSE 최소 스케일. 전 과정 AVX2. */
static int fast_group(const uint8_t* q, int xor80, int c2, int off, uint16_t* d_out,
                      uint8_t* qs, uint8_t* qh, int qhb) {
    __m256i qb = _mm256_loadu_si256((const __m256i*)(const void*)q);
    if (xor80) qb = _mm256_xor_si256(qb, _mm256_set1_epi8((char)0x80));
    __m128i b0 = _mm256_castsi256_si128(qb), b1 = _mm256_extracti128_si256(qb, 1);
    const __m256i c2v = _mm256_set1_epi32(c2);
    __m256i t[4] = {
        _mm256_sub_epi32(_mm256_slli_epi32(_mm256_cvtepu8_epi32(b0), 1), c2v),
        _mm256_sub_epi32(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(b0, 8)), 1), c2v),
        _mm256_sub_epi32(_mm256_slli_epi32(_mm256_cvtepu8_epi32(b1), 1), c2v),
        _mm256_sub_epi32(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(b1, 8)), 1), c2v),
    };
    __m256i mx = _mm256_max_epi32(_mm256_max_epi32(t[0], t[1]), _mm256_max_epi32(t[2], t[3]));
    __m256i mn = _mm256_min_epi32(_mm256_min_epi32(t[0], t[1]), _mm256_min_epi32(t[2], t[3]));
    __m256i ov = _mm256_or_si256(_mm256_or_si256(t[0], t[1]), _mm256_or_si256(t[2], t[3]));
    int ap = hmax_epi32(mx), an = hmax_epi32(_mm256_sub_epi32(_mm256_setzero_si256(), mn));
    int orv = hor_epi32(ov);
    if (ap < 0) ap = 0;
    if (an < 0) an = 0;
    const __m256i offv = _mm256_set1_epi32(off);
    __m256i u[4];
    int exact = 1;
    if (orv == 0) {
        *d_out = 0;
        for (int j = 0; j < 4; ++j) u[j] = offv;
    } else {
        int jmin = (ap + off - 2) / (off - 1);
        int jn = (an + off - 1) / off;
        if (jn > jmin) jmin = jn;
        int dd = 1, sh = 0;
        while (dd < jmin) {
            dd <<= 1;
            ++sh;
        }
        if (sh <= __builtin_ctz((unsigned)orv)) {
            *d_out = _cvtss_sh(0.5f * (float)dd, 0);
            for (int j = 0; j < 4; ++j) u[j] = _mm256_add_epi32(_mm256_srai_epi32(t[j], sh), offv);
        } else {
            exact = 0;
            __m256 tf[4];
            for (int j = 0; j < 4; ++j) tf[j] = _mm256_cvtepi32_ps(t[j]);
            const __m256 lo = _mm256_set1_ps((float)-off), hi = _mm256_set1_ps((float)(off - 1));
            float base = fmaxf((float)ap / (float)(off - 1), (float)an / (float)off);
            float best_err = INFINITY;
            uint16_t best_h = _cvtss_sh(0.5f * base, 0);
#define QCLAMP(x, iv) _mm256_min_ps(_mm256_max_ps(_mm256_round_ps(_mm256_mul_ps(x, iv), \
                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), lo), hi)
            for (int c = 0; c < HY41_FAST_CAND; ++c) {
                __m256 iv = _mm256_set1_ps(1.0f / (base * (1.0f - HY41_FAST_CSTEP * (float)c)));
                __m256 stq = _mm256_setzero_ps(), sqq = _mm256_setzero_ps();
                for (int j = 0; j < 4; ++j) {
                    __m256 qq = QCLAMP(tf[j], iv);
                    stq = _mm256_fmadd_ps(tf[j], qq, stq);
                    sqq = _mm256_fmadd_ps(qq, qq, sqq);
                }
                float a2 = hsum_ps(sqq);
                if (!(a2 > 0.0f)) continue;
                uint16_t h = _cvtss_sh(0.5f * (hsum_ps(stq) / a2), 0);
                float sv = 2.0f * _cvtsh_ss(h);
                if (!(sv > 0.0f)) continue;
                __m256 iv2 = _mm256_set1_ps(1.0f / sv), svv = _mm256_set1_ps(sv);
                __m256 err = _mm256_setzero_ps();
                for (int j = 0; j < 4; ++j) {
                    __m256 e = _mm256_fnmadd_ps(QCLAMP(tf[j], iv2), svv, tf[j]);
                    err = _mm256_fmadd_ps(e, e, err);
                }
                float es = hsum_ps(err);
                if (es < best_err) {
                    best_err = es;
                    best_h = h;
                }
            }
            *d_out = best_h;
            __m256 iv = _mm256_set1_ps(1.0f / (2.0f * _cvtsh_ss(best_h)));
            for (int j = 0; j < 4; ++j)
                u[j] = _mm256_add_epi32(_mm256_cvtps_epi32(QCLAMP(tf[j], iv)), offv);
#undef QCLAMP
        }
    }
    __m256i ub = pack_u8_32(u);
    __m256i lo4 = _mm256_and_si256(ub, _mm256_set1_epi8(0x0f));
    __m128i s16 = _mm_or_si128(_mm256_castsi256_si128(lo4),
                               _mm_slli_epi16(_mm256_extracti128_si256(lo4, 1), 4));
    _mm_storeu_si128((__m128i*)(void*)qs, s16);
    if (qhb == 0) return exact;
    uint32_t p4 = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(ub, 3));
    memcpy(qh, &p4, 4);
    if (qhb == 8) {
        uint32_t p5 = (uint32_t)_mm256_movemask_epi8(_mm256_slli_epi16(ub, 2));
        memcpy(qh + 4, &p5, 4);
    }
    return exact;
}

static const int k_wpt[15] = {4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48};

/* FITQ2 텐서(code 0..14) → Q6_0/Q5_0 g32. dst는 n*row_bytes. 반환: 폴백(손실) 그룹 수, 오류 -1. */
long hy41_avx2_fast_convert(const Hy41Avx2Tensor* src, uint32_t code, uint8_t* dst) {
    if (!src || !dst || src->code_id > 14 || !src->streams) return -1;
    const uint32_t n = src->n, k = src->k, G = k >> 5;
    const size_t rb = hy41_fast_row_bytes(code, k);
    if (!rb || (n & 15u)) return -1;
    const int off = fast_off(code);
    const uint32_t qhb = fast_qh_bytes(code);
    const int signed_x = src->code_id >= 12;
    const int c2 = (int)lrintf(2.0f * (k_centre[src->code_id] + (signed_x ? 128.0f : 0.0f)));
    const uint32_t* words = (const uint32_t*)src->streams;
    const uint32_t rows16 = n >> 4;
    uint8_t q[16 * 1536];
    long lossy = 0;
    for (uint32_t tr = 0; tr < rows16; ++tr) {
        for (uint32_t ct = 0; ct < (k >> 4); ++ct) {
            uint8_t tile[256];
            hy41_avx2_decode_tile(src->code_id,
                                  words + ((size_t)ct * rows16 + tr) * (size_t)k_wpt[src->code_id],
                                  tile);
            for (int r = 0; r < 16; ++r)
                memcpy(q + (size_t)r * k + ct * 16u, tile + r * 16, 16);
        }
        const uint32_t gsize = 2u + 16u + qhb;
        for (int r = 0; r < 16; ++r) {
            uint8_t* row = dst + ((size_t)tr * 16u + (size_t)r) * rb;
            for (uint32_t g = 0; g < G; ++g) {
                uint8_t* grp = row + (size_t)g * gsize;
                lossy += !fast_group(q + (size_t)r * k + g * 32u, signed_x, c2, off,
                                     (uint16_t*)(void*)grp, grp + 2, grp + 18, (int)qhb);
            }
        }
    }
    return lossy;
}

static void hy41_gemm_rows(const Hy41Avx2Tensor* t, const int8_t* a, const float* scales,
                           const int32_t* sums, int m_tokens, uint32_t tr_begin, uint32_t tr_end,
                           float* y, uint32_t y_stride) {
    if (t->code_id >= HY41_CODE_Q6 && t->code_id <= HY41_CODE_Q4) {
        fast_gemm_rows(t, a, scales, m_tokens, tr_begin, tr_end, y, y_stride);
        return;
    }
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
                int32_t sm_i = sums[(size_t)m * (size_t)n_blocks + (size_t)b];
                float sm = (float)sm_i;
                float* ym = y + (size_t)m * y_stride + (size_t)local_off;
                if (cid >= 5 && cid <= 11) {
                    /* 행쌍 레이아웃 코덱(5..11, q<=57): 정수 내적 동일 → 비트 동일 */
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
                        int dot = dot_signed_x(qbuf + (size_t)r * 128, x0, x1, x2, x3, sm_i);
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

/* 단일 텐서 GEMM y[M,N] 노출(스칼라 참조 대조 단위테스트용, hy41_gemm 그대로). */
void hy41_avx2_gemm(const Hy41Avx2Tensor* t, const int8_t* a, const float* scales,
                    const int32_t* sums, int m_tokens, float* y) {
    if (!t || !a || !scales || !sums || !y || m_tokens < 1 || m_tokens > 16) return;
    if (t->code_id > HY41_CODE_Q4) return;
    hy41_gemm(t, a, scales, sums, m_tokens, y);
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
            for (int j = 0; j < h; j += 8) {
                __m256 a = _mm256_loadu_ps(x + i + j);
                __m256 b = _mm256_loadu_ps(x + i + j + h);
                _mm256_storeu_ps(x + i + j, _mm256_add_ps(a, b));
                _mm256_storeu_ps(x + i + j + h, _mm256_sub_ps(a, b));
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
    if (gate_up->code_id > HY41_CODE_Q4 || down->code_id > HY41_CODE_Q4) return;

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
        if (gate_up->out_signs) for (int b = 0; b < 24; ++b) {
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
        if (down->out_signs) for (int b = 0; b < 12; ++b) fwht128(ym + 128*b);
        float w = router_w ? router_w[m] : 1.0f;
        for (uint32_t i = 0; i < HY41_INTER; ++i) {
            float v = ym[i];
            if (down->out_signs && sign_bit(down->out_signs, i)) v = -v;
            ym[i] = (down->out_signs ? v * HY41_NORM128 : v) * w;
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
    if (gate_up->code_id > HY41_CODE_Q4 || down->code_id > HY41_CODE_Q4) return;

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
        if (gate_up->out_signs) { fwht128(gb); fwht128(ub); }
        for (int i = 0; i < 128; ++i) {
            uint32_t gi = base_i + (uint32_t)i;
            uint32_t ui = HY41_INTER + gi;
            float gv = gb[i];
            if (gate_up->out_signs && sign_bit(gate_up->out_signs, gi)) gv = -gv;
            if (gate_up->out_signs) gv *= HY41_NORM128;
            if (gv > 10.0f) gv = 10.0f;

            float uv = ub[i];
            if (gate_up->out_signs && sign_bit(gate_up->out_signs, ui)) uv = -uv;
            if (gate_up->out_signs) uv *= HY41_NORM128;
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
    if (down->code_id > HY41_CODE_Q4) return;

    float y_blk[16 * 128] __attribute__((aligned(32)));
    uint32_t tr_d = (uint32_t)blk * 8u;
    uint32_t base_i = (uint32_t)blk << 7;

    hy41_gemm_rows(down, a_dn, sc_dn, sum_dn, m_tokens, tr_d, tr_d + 8u, y_blk, 128u);

    for (int m = 0; m < m_tokens; ++m) {
        float* yb = y_blk + (size_t)m * 128u;
        if (down->out_signs) fwht128(yb);
        float w = router_w ? router_w[m] : 1.0f;
        float* dst = y_exp + (size_t)m * HY41_INTER + (size_t)base_i;
        for (int i = 0; i < 128; ++i) {
            uint32_t gi = base_i + (uint32_t)i;
            float v = yb[i];
            if (down->out_signs && sign_bit(down->out_signs, gi)) v = -v;
            dst[i] = (down->out_signs ? v * HY41_NORM128 : v) * w;
        }
    }
}
