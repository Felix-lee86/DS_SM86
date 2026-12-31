// `qwen4_prefill_dense_sm86` — Qwen4 프리필 Dense GEMM·dequant·unpack·epilogue.
// qwen4_prefill_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 qwen4_prefill_common.cuh.
// 호스트는 `cubin_registry::SPLIT_GROUPS`로 `qwen4_prefill_sm86` 그룹의 모듈 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "qwen4_prefill_common.cuh"

// ───────────────────────────── dense GEMM ─────────────────────────────
// grid = (ceil(N/64), ceil(M/PF_TB)), block = 128(워프 4개 = 16행 타일 4개). y[M][N].
#define PF_DENSE(KIND, NAME)                                                                              \
  extern "C" __global__ void __launch_bounds__(128) pf_gemm_dense_##NAME(                                 \
      const uint16_t* __restrict__ xh, const uint16_t* __restrict__ xl, const float* __restrict__ sumx,   \
      const void* __restrict__ w, const __half* __restrict__ sr, float unit, float* __restrict__ y,       \
      int N, int K, int M) {                                                                               \
    __shared__ int xrow_s[PF_TB];                                                                          \
    const int m0 = blockIdx.y * PF_TB;                                                                     \
    const int cnt = min(PF_TB, M - m0);                                                                    \
    for (int i = threadIdx.x; i < PF_TB; i += 128) xrow_s[i] = m0 + min(i, cnt - 1);                       \
    __syncthreads();                                                                                       \
    const int rowtile = blockIdx.x * 4 + (threadIdx.x >> 5);                                               \
    if (rowtile * 16 >= N) return;                                                                         \
    float acc[PF_NT][4];                                                                                   \
    _Pragma("unroll") for (int a = 0; a < PF_NT; ++a) { acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f; } \
    pf_warp_gemm<KIND>(w, rowtile, K, xh, xl, xrow_s, cnt, acc);                                           \
    pf_store<KIND>(acc, rowtile, N, y, xrow_s, xrow_s, cnt, sumx, sr, unit);                               \
  }

PF_DENSE(0, t2)

PF_DENSE(1, t2p5)

PF_DENSE(2, t3)

PF_DENSE(3, t3p5)

PF_DENSE(4, t4)

PF_DENSE(5, t5)

PF_DENSE(6, t6)

PF_DENSE(7, p8)

PF_DENSE(8, bf)

// ───────────────────────────── cuBLAS 경로용 가중치 언팩 / 에필로그 ─────────────────────────────

// packed 타일 → f16 [N][K] 행 우선(정수 q−floor(c)는 f16에서 정확). grid = (N/16, ceil(K/16/8)), block = 256(워프 = k16 타일 1개).
template <int T>
__device__ __forceinline__ void pf_dequant_body(const uint32_t* __restrict__ streams, __half* __restrict__ out, int K) {
  typedef PfTier<T> TR;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int j = blockIdx.y * 8 + warp, tc = K >> 4;
  if (j >= tc) return;
  const PfStep sa = pf_make_step<T>(lane), sb = pf_make_step<T>(lane + 32);
  const uint32_t* tile = streams + ((size_t)blockIdx.x * tc + j) * TR::W;
  const uint32_t ra = pf_decode_step<T>(tile, sa), rb = pf_decode_step<T>(tile, sb);
  __half* oa = out + (size_t)(blockIdx.x * 16 + g) * K + j * 16 + 4 * t;
  __half* ob = oa + (size_t)8 * K;
  __half2 a01 = __halves2half2(__int2half_rn((int)(ra & 255u) - TR::CFL), __int2half_rn((int)((ra >> 8) & 255u) - TR::CFL));
  __half2 a23 = __halves2half2(__int2half_rn((int)((ra >> 16) & 255u) - TR::CFL), __int2half_rn((int)(ra >> 24) - TR::CFL));
  __half2 b01 = __halves2half2(__int2half_rn((int)(rb & 255u) - TR::CFL), __int2half_rn((int)((rb >> 8) & 255u) - TR::CFL));
  __half2 b23 = __halves2half2(__int2half_rn((int)((rb >> 16) & 255u) - TR::CFL), __int2half_rn((int)(rb >> 24) - TR::CFL));
  *reinterpret_cast<uint2*>(oa) = make_uint2(*reinterpret_cast<uint32_t*>(&a01), *reinterpret_cast<uint32_t*>(&a23));
  *reinterpret_cast<uint2*>(ob) = make_uint2(*reinterpret_cast<uint32_t*>(&b01), *reinterpret_cast<uint32_t*>(&b23));
}

#define PF_DEQ(T, NAME)                                                                              \
  extern "C" __global__ void __launch_bounds__(256) pf_dequant_##NAME(                                \
      const uint32_t* __restrict__ st, __half* __restrict__ out, int K) {                             \
    pf_dequant_body<T>(st, out, K);                                                                   \
  }

PF_DEQ(0, t2) PF_DEQ(1, t2p5) PF_DEQ(2, t3) PF_DEQ(3, t3p5) PF_DEQ(4, t4) PF_DEQ(5, t5) PF_DEQ(6, t6)

// 실값 f16 언팩: w[n][k] = unit · s_row[n] · (q − CENTRE). frac·Σx 항을 가중치에 흡수해 에필로그를 제거한다.
template <int T>
__device__ __forceinline__ void pf_dequant_real_body(const uint32_t* __restrict__ streams, __half* __restrict__ out,
                                                     const __half* __restrict__ sr, float unit, int K) {
  typedef PfTier<T> TR;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int j = blockIdx.y * 8 + warp, tc = K >> 4;
  if (j >= tc) return;
  const PfStep sa = pf_make_step<T>(lane), sb = pf_make_step<T>(lane + 32);
  const uint32_t* tile = streams + ((size_t)blockIdx.x * tc + j) * TR::W;
  const uint32_t ra = pf_decode_step<T>(tile, sa), rb = pf_decode_step<T>(tile, sb);
  const int row_a = blockIdx.x * 16 + g, row_b = row_a + 8;
  const float sca = unit * __half2float(__ldg(sr + row_a));
  const float scb = unit * __half2float(__ldg(sr + row_b));
  __half* oa = out + (size_t)row_a * K + j * 16 + 4 * t;
  __half* ob = oa + (size_t)8 * K;
  const float c = TR::CENTRE;
  __half2 a01 = __floats2half2_rn(sca * ((float)(int)(ra & 255u) - c), sca * ((float)(int)((ra >> 8) & 255u) - c));
  __half2 a23 = __floats2half2_rn(sca * ((float)(int)((ra >> 16) & 255u) - c), sca * ((float)(int)(ra >> 24) - c));
  __half2 b01 = __floats2half2_rn(scb * ((float)(int)(rb & 255u) - c), scb * ((float)(int)((rb >> 8) & 255u) - c));
  __half2 b23 = __floats2half2_rn(scb * ((float)(int)((rb >> 16) & 255u) - c), scb * ((float)(int)(rb >> 24) - c));
  *reinterpret_cast<uint2*>(oa) = make_uint2(*reinterpret_cast<uint32_t*>(&a01), *reinterpret_cast<uint32_t*>(&a23));
  *reinterpret_cast<uint2*>(ob) = make_uint2(*reinterpret_cast<uint32_t*>(&b01), *reinterpret_cast<uint32_t*>(&b23));
}

#define PF_DEQ_REAL(T, NAME)                                                                                    \
  extern "C" __global__ void __launch_bounds__(256) pf_dequant_real_##NAME(                                     \
      const uint32_t* __restrict__ st, __half* __restrict__ out, const __half* __restrict__ sr, float unit,     \
      int K) {                                                                                                  \
    pf_dequant_real_body<T>(st, out, sr, unit, K);                                                              \
  }

PF_DEQ_REAL(0, t2) PF_DEQ_REAL(1, t2p5) PF_DEQ_REAL(2, t3) PF_DEQ_REAL(3, t3p5) PF_DEQ_REAL(4, t4)

PF_DEQ_REAL(5, t5) PF_DEQ_REAL(6, t6)

// plain8(u8, 중심 128) → f16, 1차원. n은 4의 배수.
extern "C" __global__ void __launch_bounds__(256)
pf_dequant_p8(const uint8_t* __restrict__ w, __half* __restrict__ out, int n) {
  const int i = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (i >= n) return;
  const uint32_t v = *reinterpret_cast<const uint32_t*>(w + i);
  const __half2 a = __halves2half2(__int2half_rn((int)(v & 255u) - 128), __int2half_rn((int)((v >> 8) & 255u) - 128));
  const __half2 b = __halves2half2(__int2half_rn((int)((v >> 16) & 255u) - 128), __int2half_rn((int)(v >> 24) - 128));
  *reinterpret_cast<uint2*>(out + i) = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}

// plain8 실값 f16 언팩: w = s_row[n] · (u8 − 128). K는 행 길이(나눗셈으로 행 인덱스 계산).
extern "C" __global__ void __launch_bounds__(256)
pf_dequant_p8_real(const uint8_t* __restrict__ w, __half* __restrict__ out, const __half* __restrict__ sr, int K,
                   int n) {
  const int i = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (i >= n) return;
  const float sc = __half2float(__ldg(sr + i / K));
  const uint32_t v = *reinterpret_cast<const uint32_t*>(w + i);
  const __half2 a =
      __floats2half2_rn(sc * ((float)(int)(v & 255u) - 128.0f), sc * ((float)(int)((v >> 8) & 255u) - 128.0f));
  const __half2 b =
      __floats2half2_rn(sc * ((float)(int)((v >> 16) & 255u) - 128.0f), sc * ((float)(int)(v >> 24) - 128.0f));
  *reinterpret_cast<uint2*>(out + i) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}

// f16 → f32, 1차원. n은 4의 배수.
extern "C" __global__ void __launch_bounds__(256)
pf_f16_to_f32(const uint16_t* __restrict__ s, float* __restrict__ d, int n) {
  const int i = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (i >= n) return;
  const uint2 v = __ldg(reinterpret_cast<const uint2*>(s + i));
  const __half2 a = *reinterpret_cast<const __half2*>(&v.x);
  const __half2 b = *reinterpret_cast<const __half2*>(&v.y);
  const float2 fa = __half22float2(a), fb = __half22float2(b);
  *reinterpret_cast<float4*>(d + i) = make_float4(fa.x, fa.y, fb.x, fb.y);
}

// BF16 → f16, 1차원. n은 2의 배수.
extern "C" __global__ void __launch_bounds__(256)
pf_dequant_bf(const uint32_t* __restrict__ w, uint32_t* __restrict__ out, int n2) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n2) out[i] = pf_bf16x2_f16x2(w[i]);
}

// y[m][n] = (y − frac·Σx[m]) · unit·s_row[n]. grid = (ceil(N/256), M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_epilogue(float* __restrict__ y, const float* __restrict__ sumx, const __half* __restrict__ sr, float unit, float frac,
            int N) {
  const int n = blockIdx.x * 256 + threadIdx.x;
  if (n >= N) return;
  const size_t i = (size_t)blockIdx.y * N + n;
  const float xs = frac != 0.f ? __ldg(sumx + blockIdx.y) : 0.f;
  y[i] = fmaf(-frac, xs, y[i]) * (unit * __half2float(__ldg(sr + n)));
}

// dense INT8. grid = (N/64, ceil(M/PF_TB)), block = 128. N은 64의 배수, K는 128의 배수.
#define PF_DENSE_I8(KIND, NAME)                                                                                 \
  extern "C" __global__ void __launch_bounds__(128) pf_gemm_dense_i8_##NAME(                                    \
      const int8_t* __restrict__ xq, const float* __restrict__ sx, const float* __restrict__ sq,                \
      const void* __restrict__ w, const __half* __restrict__ sr, float unit, float* __restrict__ y, int N,      \
      int K, int M) {                                                                                           \
    __shared__ int xrow_s[PF_TB];                                                                               \
    __shared__ __align__(16) uint8_t sA[PfI8Cfg<KIND>::NST * PF_RA8];                                           \
    __shared__ __align__(16) uint8_t sW[PfI8Cfg<KIND>::NST * 4 * PfI8Cfg<KIND>::RW];                            \
    const int m0 = blockIdx.y * PF_TB;                                                                          \
    const int cnt = min(PF_TB, M - m0);                                                                         \
    for (int i = threadIdx.x; i < PF_TB; i += 128) xrow_s[i] = m0 + min(i, cnt - 1);                            \
    __syncthreads();                                                                                            \
    const int rowtile = blockIdx.x * 4 + (threadIdx.x >> 5);                                                    \
    int acc[1][PF_NT][4];                                                                                       \
    _Pragma("unroll") for (int a = 0; a < PF_NT; ++a) { acc[0][a][0] = acc[0][a][1] = acc[0][a][2] = acc[0][a][3] = 0; } \
    pf_warp_gemm_i8<KIND, 1>(w, rowtile, K, xq, xrow_s, sA, sW, acc, (cnt + 7) >> 3);                           \
    pf_store_i8<KIND, 1>(acc, rowtile, N, y, xrow_s, xrow_s, cnt, sx, sq, sr, unit);                            \
  }

PF_DENSE_I8(0, t2)

PF_DENSE_I8(1, t2p5)

PF_DENSE_I8(2, t3)

PF_DENSE_I8(3, t3p5)

PF_DENSE_I8(4, t4)

PF_DENSE_I8(5, t5)

PF_DENSE_I8(6, t6)

PF_DENSE_I8(7, p8)

// ───────────────────────────── Phase 2B-4: cuBLAS INT8 dense 경로 ─────────────────────────────
// 가중치를 s8 [N][K]로 언팩하고 cublasGemmEx(INT8→INT32)로 곱한 뒤 에필로그로 스케일을 적용한다.
// k 순서는 활성(pf_quant_i8/pf_hc_norm_rht_i8)과 같은 32-그룹 교차 배치로 둔다 — 두 피연산자의 k 순열이 같으면 내적은 불변.
// FITQ: 워프 = 32-k 그룹 1개(k16 타일 2개) × 16행. grid = (N/16, ceil(K/32/8)), block = 256.
template <int T>
__device__ __forceinline__ void pf_unpack_s8_body(const uint32_t* __restrict__ streams, int8_t* __restrict__ out, int K) {
  typedef PfTier<T> TR;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int jj = blockIdx.y * 8 + warp, tc = K >> 4;
  if (jj >= (K >> 5)) return;
  const PfStep sa = pf_make_step<T>(lane), sb = pf_make_step<T>(lane + 32);
  const uint32_t* tile = streams + ((size_t)blockIdx.x * tc + 2 * jj) * TR::W;
  const uint32_t a0 = pf_s8<T>(pf_decode_step<T>(tile, sa)), b0 = pf_s8<T>(pf_decode_step<T>(tile, sb));
  const uint32_t a1 = pf_s8<T>(pf_decode_step<T>(tile + TR::W, sa)), b1 = pf_s8<T>(pf_decode_step<T>(tile + TR::W, sb));
  int8_t* oa = out + (size_t)(blockIdx.x * 16 + g) * K + jj * 32 + 8 * t;
  *reinterpret_cast<uint2*>(oa) = make_uint2(a0, a1);
  *reinterpret_cast<uint2*>(oa + (size_t)8 * K) = make_uint2(b0, b1);
}

#define PF_UNPACK_S8(T, NAME)                                                                          \
  extern "C" __global__ void __launch_bounds__(256) pf_unpack_s8_##NAME(                                \
      const uint32_t* __restrict__ st, int8_t* __restrict__ out, int K) {                               \
    pf_unpack_s8_body<T>(st, out, K);                                                                   \
  }

PF_UNPACK_S8(0, t2) PF_UNPACK_S8(1, t2p5) PF_UNPACK_S8(2, t3) PF_UNPACK_S8(3, t3p5) PF_UNPACK_S8(4, t4)

PF_UNPACK_S8(5, t5) PF_UNPACK_S8(6, t6)

// plain8(u8, 중심 128) → s8 교차 배치. 스레드 = 32바이트 그룹 1개. ng = N·K/32.
extern "C" __global__ void __launch_bounds__(256)
pf_unpack_s8_p8(const uint4* __restrict__ w, uint4* __restrict__ out, int ng) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= ng) return;
  const uint4 lo = __ldg(w + 2 * i), hi = __ldg(w + 2 * i + 1);
  const uint32_t x = 0x80808080u;
  out[2 * i] = make_uint4(lo.x ^ x, hi.x ^ x, lo.y ^ x, hi.y ^ x);
  out[2 * i + 1] = make_uint4(lo.z ^ x, hi.z ^ x, lo.w ^ x, hi.w ^ x);
}
