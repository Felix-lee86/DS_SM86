// Qwen4 청크 프리필(Phase 2B-2) sm_86 커널. 기존 M≤8 검증창 커널과 분리된 별도 cubin(`qwen4_prefill_sm86`).
//
// 핵심: 가중치 FITQ 타일을 레지스터에서 즉시 디코드해 `mma.m16n8k16`(f16 입력, f32 누산)로 M = 수백~수천 토큰에 곱한다
// (가중치는 청크당 1회만 읽는다). dense 투영과 MoE 전문가 그룹 GEMM이 같은 워프 커널(`pf_warp_gemm`)을 쓴다.
//   y[tok][n] = unit·s_row[n]·( Σ_k (q−floor(c))[n][k]·x[tok][k] − frac·Σ_k x[tok][k] )     (기존 디코드 식과 동일)
// 활성 x는 f16(hi 단일: 11비트 가수)로 변환해 두고(`pf_cvt_f16`), Σx는 f16 반올림 값의 합이다.

#include <cuda_fp16.h>
#include <stdint.h>
#include "qwen4_common.cuh"
#include "qwen4_pf_decode.cuh"

#define PF_TB 64             // 한 패스가 처리하는 토큰 수(n8 타일 8개)
#define PF_NT (PF_TB / 8)
#define PF_EPS 1e-6f
#define PF_KIND_P8 7
#define PF_KIND_BF 8
// 텐서코어 fp32 누산은 절단(RZ)이라 긴 사슬은 편향이 커진다 → mma 몇 개마다 부분합 `part`를 일반 fp32 `acc`에 RN으로 합산한다.
#define PF_FLUSH()                                         \
  _Pragma("unroll") for (int q = 0; q < PF_NT; ++q) {      \
    acc[q][0] += part[q][0]; part[q][0] = 0.f;             \
    acc[q][1] += part[q][1]; part[q][1] = 0.f;             \
    acc[q][2] += part[q][2]; part[q][2] = 0.f;             \
    acc[q][3] += part[q][3]; part[q][3] = 0.f;             \
  }

// ───────────────────────────── 워프 GEMM 코어 ─────────────────────────────

// 워프 1개 = 16행 타일(rowtile) × cnt(≤PF_TB) 토큰. xrow_s[i] = i번째 토큰의 x 행 번호(f16 [Mx][K]).
template <int KIND>
__device__ __forceinline__ void pf_warp_gemm(const void* __restrict__ wptr, int rowtile, int K,
                                             const uint16_t* __restrict__ xh, const uint16_t* __restrict__ xl,
                                             const int* xrow_s, int cnt, float (&acc)[PF_NT][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int nnt = (cnt + 7) >> 3;
  int xo[PF_NT];
#pragma unroll
  for (int nt = 0; nt < PF_NT; ++nt) xo[nt] = xrow_s[min(nt * 8 + g, cnt - 1)] * K;
  float part[PF_NT][4];
#pragma unroll
  for (int q = 0; q < PF_NT; ++q) { part[q][0] = part[q][1] = part[q][2] = part[q][3] = 0.f; }
  if constexpr (KIND < PF_KIND_P8) {
    typedef PfTier<KIND> TR;
    const int tc = K >> 4;
    const PfStep sa = pf_make_step<KIND>(lane), sb = pf_make_step<KIND>(lane + 32);
    const __half2 subh = __float2half2_rn((float)(1024 + TR::CFL));
    const uint32_t sub2 = *reinterpret_cast<const uint32_t*>(&subh);
    const uint32_t* base = reinterpret_cast<const uint32_t*>(wptr) + (size_t)rowtile * tc * TR::W;
#pragma unroll 2
    for (int j = 0; j < tc; ++j) {
      const uint32_t* tile = base + (size_t)j * TR::W;
      const uint32_t ra = pf_decode_step<KIND>(tile, sa);
      const uint32_t rb = pf_decode_step<KIND>(tile, sb);
      const uint32_t a0 = pf_pair_f16(ra, 0x5140u, sub2);
      const uint32_t a1 = pf_pair_f16(rb, 0x5140u, sub2);
      const uint32_t a2 = pf_pair_f16(ra, 0x5342u, sub2);
      const uint32_t a3 = pf_pair_f16(rb, 0x5342u, sub2);
#pragma unroll
      for (int nt = 0; nt < PF_NT; ++nt) {
        if (nt < nnt) {
          const uint2 b = __ldg(reinterpret_cast<const uint2*>(xh + xo[nt] + j * 16 + 4 * t));
          pf_mma16(part[nt], a0, a1, a2, a3, b.x, b.y);
          if (xl != nullptr) {
            const uint2 l = __ldg(reinterpret_cast<const uint2*>(xl + xo[nt] + j * 16 + 4 * t));
            pf_mma16(part[nt], a0, a1, a2, a3, l.x, l.y);
          }
        }
      }
      if ((j & 7) == 7) PF_FLUSH()
    }
    PF_FLUSH()
  } else if constexpr (KIND == PF_KIND_P8) {
    const __half2 subh = __float2half2_rn(1152.0f);  // 1024 + 128
    const uint32_t sub2 = *reinterpret_cast<const uint32_t*>(&subh);
    const uint8_t* wA = reinterpret_cast<const uint8_t*>(wptr) + (size_t)(rowtile * 16 + g) * K + 16 * t;
    const uint8_t* wB = wA + (size_t)8 * K;
    for (int c = 0; c < K; c += 64) {
      const uint4 va = __ldg(reinterpret_cast<const uint4*>(wA + c));
      const uint4 vb = __ldg(reinterpret_cast<const uint4*>(wB + c));
      const uint32_t wav[4] = {va.x, va.y, va.z, va.w};
      const uint32_t wbv[4] = {vb.x, vb.y, vb.z, vb.w};
      uint32_t a[4][4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        a[s][0] = pf_pair_f16(wav[s], 0x5140u, sub2);
        a[s][1] = pf_pair_f16(wbv[s], 0x5140u, sub2);
        a[s][2] = pf_pair_f16(wav[s], 0x5342u, sub2);
        a[s][3] = pf_pair_f16(wbv[s], 0x5342u, sub2);
      }
#pragma unroll
      for (int nt = 0; nt < PF_NT; ++nt) {
        if (nt < nnt) {
          const uint4* bp = reinterpret_cast<const uint4*>(xh + xo[nt] + c + 16 * t);
          const uint4 b0 = __ldg(bp), b1 = __ldg(bp + 1);
          pf_mma16(part[nt], a[0][0], a[0][1], a[0][2], a[0][3], b0.x, b0.y);
          pf_mma16(part[nt], a[1][0], a[1][1], a[1][2], a[1][3], b0.z, b0.w);
          pf_mma16(part[nt], a[2][0], a[2][1], a[2][2], a[2][3], b1.x, b1.y);
          pf_mma16(part[nt], a[3][0], a[3][1], a[3][2], a[3][3], b1.z, b1.w);
          if (xl != nullptr) {
            const uint4* lp = reinterpret_cast<const uint4*>(xl + xo[nt] + c + 16 * t);
            const uint4 l0 = __ldg(lp), l1 = __ldg(lp + 1);
            pf_mma16(part[nt], a[0][0], a[0][1], a[0][2], a[0][3], l0.x, l0.y);
            pf_mma16(part[nt], a[1][0], a[1][1], a[1][2], a[1][3], l0.z, l0.w);
            pf_mma16(part[nt], a[2][0], a[2][1], a[2][2], a[2][3], l1.x, l1.y);
            pf_mma16(part[nt], a[3][0], a[3][1], a[3][2], a[3][3], l1.z, l1.w);
          }
        }
      }
      if (((c >> 6) & 1) == 1) PF_FLUSH()
    }
    PF_FLUSH()
  } else {  // BF16 exact [N][K] (행 우선)
    const uint16_t* wA = reinterpret_cast<const uint16_t*>(wptr) + (size_t)(rowtile * 16 + g) * K + 16 * t;
    const uint16_t* wB = wA + (size_t)8 * K;
    for (int c = 0; c < K; c += 64) {
      const uint4 va0 = __ldg(reinterpret_cast<const uint4*>(wA + c));
      const uint4 va1 = __ldg(reinterpret_cast<const uint4*>(wA + c + 8));
      const uint4 vb0 = __ldg(reinterpret_cast<const uint4*>(wB + c));
      const uint4 vb1 = __ldg(reinterpret_cast<const uint4*>(wB + c + 8));
      const uint32_t wav[8] = {va0.x, va0.y, va0.z, va0.w, va1.x, va1.y, va1.z, va1.w};
      const uint32_t wbv[8] = {vb0.x, vb0.y, vb0.z, vb0.w, vb1.x, vb1.y, vb1.z, vb1.w};
      uint32_t a[4][4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        a[s][0] = pf_bf16x2_f16x2(wav[2 * s]);
        a[s][1] = pf_bf16x2_f16x2(wbv[2 * s]);
        a[s][2] = pf_bf16x2_f16x2(wav[2 * s + 1]);
        a[s][3] = pf_bf16x2_f16x2(wbv[2 * s + 1]);
      }
#pragma unroll
      for (int nt = 0; nt < PF_NT; ++nt) {
        if (nt < nnt) {
          const uint4* bp = reinterpret_cast<const uint4*>(xh + xo[nt] + c + 16 * t);
          const uint4 b0 = __ldg(bp), b1 = __ldg(bp + 1);
          pf_mma16(part[nt], a[0][0], a[0][1], a[0][2], a[0][3], b0.x, b0.y);
          pf_mma16(part[nt], a[1][0], a[1][1], a[1][2], a[1][3], b0.z, b0.w);
          pf_mma16(part[nt], a[2][0], a[2][1], a[2][2], a[2][3], b1.x, b1.y);
          pf_mma16(part[nt], a[3][0], a[3][1], a[3][2], a[3][3], b1.z, b1.w);
          if (xl != nullptr) {
            const uint4* lp = reinterpret_cast<const uint4*>(xl + xo[nt] + c + 16 * t);
            const uint4 l0 = __ldg(lp), l1 = __ldg(lp + 1);
            pf_mma16(part[nt], a[0][0], a[0][1], a[0][2], a[0][3], l0.x, l0.y);
            pf_mma16(part[nt], a[1][0], a[1][1], a[1][2], a[1][3], l0.z, l0.w);
            pf_mma16(part[nt], a[2][0], a[2][1], a[2][2], a[2][3], l1.x, l1.y);
            pf_mma16(part[nt], a[3][0], a[3][1], a[3][2], a[3][3], l1.z, l1.w);
          }
        }
      }
      if (((c >> 6) & 1) == 1) PF_FLUSH()
    }
    PF_FLUSH()
  }
}

// 결과 기록: y[out_s[i]·N + 행] = (acc − frac·Σx[xrow]) · unit·s_row[행]. C 레지스터 = (행 g | g+8) × (토큰 2t | 2t+1).
template <int KIND>
__device__ __forceinline__ void pf_store(const float (&acc)[PF_NT][4], int rowtile, int N, float* __restrict__ y,
                                         const int* xrow_s, const int* out_s, int cnt, const float* __restrict__ sumx,
                                         const __half* __restrict__ s_row, float unit) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int ra = rowtile * 16 + g, rb = ra + 8;
  float frac = 0.f, sa = 1.f, sb = 1.f;
  if constexpr (KIND < PF_KIND_P8) frac = PfTier<KIND>::FRAC;
  if constexpr (KIND != PF_KIND_BF) {
    sa = unit * __half2float(__ldg(s_row + ra));
    sb = unit * __half2float(__ldg(s_row + rb));
  }
  const int nnt = (cnt + 7) >> 3;
#pragma unroll
  for (int nt = 0; nt < PF_NT; ++nt) {
    if (nt < nnt) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int i = nt * 8 + 2 * t + c;
        if (i < cnt) {
          const float xs = (frac != 0.f) ? __ldg(sumx + xrow_s[i]) : 0.f;
          const size_t o = (size_t)out_s[i] * N;
          y[o + ra] = fmaf(-frac, xs, acc[nt][c]) * sa;
          y[o + rb] = fmaf(-frac, xs, acc[nt][2 + c]) * sb;
        }
      }
    }
  }
}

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

// ───────────────────────────── MoE 그룹 GEMM ─────────────────────────────
// 작업 목록 wl[w] = (전문가, 정렬 위치 시작, 토큰 수 ≤ PF_TB). sorted_slot[p] = 슬롯 번호 s(= 토큰·8 + k).
// gu_mode=1: x 행 = 토큰(s>>3, 8전문가 공유 입력), 0: x 행 = 슬롯 s(down 입력). 출력 행 = 슬롯 s.
// grid = (N/64, 최대 작업 수), block = 128.
extern "C" __global__ void __launch_bounds__(128) pf_gemm_moe(
    const uint16_t* __restrict__ xh, const uint16_t* __restrict__ xl, const float* __restrict__ sumx,
    const uint64_t* __restrict__ tb_streams,
    const uint64_t* __restrict__ tb_srow, const uint32_t* __restrict__ tb_tier, const float* __restrict__ tb_unit,
    const int4* __restrict__ wl, const int* __restrict__ nwl, const int* __restrict__ sorted_slot,
    float* __restrict__ y, int N, int K, int gu_mode) {
  __shared__ int xrow_s[PF_TB];
  __shared__ int out_s[PF_TB];
  const int w = blockIdx.y;
  if (w >= *nwl) return;
  const int4 it = wl[w];
  const int e = it.x, cnt = it.z;
  for (int i = threadIdx.x; i < PF_TB; i += 128) {
    const int slot = sorted_slot[it.y + min(i, cnt - 1)];
    xrow_s[i] = gu_mode ? (slot >> 3) : slot;
    out_s[i] = slot;
  }
  __syncthreads();
  const int rowtile = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (rowtile * 16 >= N) return;
  float acc[PF_NT][4];
#pragma unroll
  for (int a = 0; a < PF_NT; ++a) { acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f; }
  const void* wp = reinterpret_cast<const void*>(tb_streams[e]);
  const __half* sr = reinterpret_cast<const __half*>(tb_srow[e]);
  const float unit = tb_unit[e];
#define PF_MOE_CASE(T)                                                       \
  case T:                                                                    \
    pf_warp_gemm<T>(wp, rowtile, K, xh, xl, xrow_s, cnt, acc);               \
    pf_store<T>(acc, rowtile, N, y, xrow_s, out_s, cnt, sumx, sr, unit);     \
    break;
  switch (tb_tier[e]) {
    PF_MOE_CASE(0) PF_MOE_CASE(1) PF_MOE_CASE(2) PF_MOE_CASE(3) PF_MOE_CASE(4) PF_MOE_CASE(5)
    default: pf_warp_gemm<6>(wp, rowtile, K, xh, xl, xrow_s, cnt, acc);
             pf_store<6>(acc, rowtile, N, y, xrow_s, out_s, cnt, sumx, sr, unit); break;
  }
#undef PF_MOE_CASE
}

// ───────────────────────────── 활성 변환 / 보조 ─────────────────────────────

// f32 [M][K] → f16 [M][K] + 행 합(f16 반올림 값 기준, 고정 순서). grid = M, block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_cvt_f16(const float* __restrict__ x, uint16_t* __restrict__ xh, uint16_t* __restrict__ xl, float* __restrict__ sumx, int K) {
  __shared__ float red[8];
  const size_t row = blockIdx.x;
  x += row * K;
  xh += row * K;
  if (xl != nullptr) xl += row * K;
  float s = 0.f;
  for (int i = threadIdx.x * 4; i < K; i += 1024) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(x + i));
    const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    s += (fa.x + fa.y) + (fb.x + fb.y);
    if (xl != nullptr) {  // 잔차 f16(hi+lo ≈ 22비트): Σx에도 lo를 더한다
      const __half2 la = __floats2half2_rn(v.x - fa.x, v.y - fa.y), lb = __floats2half2_rn(v.z - fb.x, v.w - fb.y);
      const float2 fla = __half22float2(la), flb = __half22float2(lb);
      s += (fla.x + fla.y) + (flb.x + flb.y);
      uint2 lo;
      lo.x = *reinterpret_cast<const uint32_t*>(&la);
      lo.y = *reinterpret_cast<const uint32_t*>(&lb);
      *reinterpret_cast<uint2*>(xl + i) = lo;
    }
    uint2 o;
    o.x = *reinterpret_cast<const uint32_t*>(&a);
    o.y = *reinterpret_cast<const uint32_t*>(&b);
    *reinterpret_cast<uint2*>(xh + i) = o;
  }
  s = q4c_block_sum<256>(s, red);
  if (threadIdx.x == 0 && sumx != nullptr) sumx[row] = s;
}

// h[i] = f16(silu(g[i])·u[i]). 1차원.
extern "C" __global__ void __launch_bounds__(256)
pf_swiglu_f16(const float* __restrict__ g, const float* __restrict__ u, uint16_t* __restrict__ h,
              uint16_t* __restrict__ hl, int n) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) {
    const float f = q4c_silu(g[i]) * u[i];
    const __half v = __float2half(f);
    h[i] = *reinterpret_cast<const uint16_t*>(&v);
    if (hl != nullptr) {
      const __half l = __float2half(f - __half2float(v));
      hl[i] = *reinterpret_cast<const uint16_t*>(&l);
    }
  }
}

extern "C" __global__ void __launch_bounds__(256)
pf_zero_i32(int* __restrict__ p, int n) {
  for (int i = threadIdx.x; i < n; i += 256) p[i] = 0;
}

extern "C" __global__ void __launch_bounds__(256)
pf_copy_f32(const float* __restrict__ src, float* __restrict__ dst, int n) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) dst[i] = src[i];
}

// ───────────────────────────── 라우터 top-8 / 전문가 정렬 ─────────────────────────────

// 토큰당 워프 1개: softmax + top-8(동점 낮은 인덱스) + 공유 게이트 sigmoid(wsg·x). 기존 `qwen4_moe_router_top8_m_f32`와 같은 수식.
// grid = ceil(M/8), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_router_top8(const float* __restrict__ x, const uint16_t* __restrict__ wsg, const float* __restrict__ logits,
               int* __restrict__ top_ids, float* __restrict__ top_w, float* __restrict__ sg_out, int M) {
  __shared__ float sp[8][256];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int m = blockIdx.x * 8 + warp;
  if (m >= M) return;
  const float* lg = logits + (size_t)m * 256;
  float mx = -INFINITY;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = lg[lane * 8 + i];
    sp[warp][lane * 8 + i] = v;
    mx = fmaxf(mx, v);
  }
  mx = q4c_warp_max(mx);
  float ex = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float ee = expf(sp[warp][lane * 8 + i] - mx);
    sp[warp][lane * 8 + i] = ee;
    ex += ee;
  }
  const float sum = q4c_warp_sum(ex);
#pragma unroll
  for (int i = 0; i < 8; ++i) sp[warp][lane * 8 + i] /= sum;
  __syncwarp();
  float sel_p = 0.f, tot = 0.f;
  int sel_i = 0;
  for (int r = 0; r < 8; ++r) {
    float bv = sp[warp][lane * 8];
    int bi = lane * 8;
#pragma unroll
    for (int i = 1; i < 8; ++i) {
      const float c = sp[warp][lane * 8 + i];
      if (c > bv) { bv = c; bi = lane * 8 + i; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((bi >> 3) == lane) sp[warp][bi] = -1.0f;
    __syncwarp();
    if (lane == r) { sel_p = bv; sel_i = bi; }
    tot += bv;
  }
  tot = fmaxf(tot, 6.1035156e-5f);
  if (lane < 8) {
    top_ids[m * 8 + lane] = sel_i;
    top_w[m * 8 + lane] = sel_p / tot;
  }
  float a = 0.f;
  const float* xm = x + (size_t)m * 2048;
  for (int c = lane; c < 256; c += 32) {
    float f[8];
    q4c_ldbf8(wsg + c * 8, f);
    const float4 xa = __ldg(reinterpret_cast<const float4*>(xm + c * 8)), xb = __ldg(reinterpret_cast<const float4*>(xm + c * 8 + 4));
    a = fmaf(f[0], xa.x, fmaf(f[1], xa.y, fmaf(f[2], xa.z, fmaf(f[3], xa.w, a))));
    a = fmaf(f[4], xb.x, fmaf(f[5], xb.y, fmaf(f[6], xb.z, fmaf(f[7], xb.w, a))));
  }
  a = q4c_warp_sum(a);
  if (lane == 0) sg_out[m] = q4c_sigmoid(a);
}

// 전문가별 슬롯 수 히스토그램. grid = ceil(8M/256), block = 256. cnt[256]는 미리 0.
extern "C" __global__ void __launch_bounds__(256)
pf_moe_count(const int* __restrict__ top_ids, int* __restrict__ cnt, int nslots) {
  const int s = blockIdx.x * 256 + threadIdx.x;
  if (s < nslots) atomicAdd(cnt + top_ids[s], 1);
}

// 단일 블록 256스레드(= 전문가). off[e] = 정렬 위치 시작, 작업 목록(전문가당 ceil(cnt/PF_TB) 항목), *nwl = 총 항목 수, cursor = 0.
extern "C" __global__ void __launch_bounds__(256)
pf_moe_plan(const int* __restrict__ cnt, int* __restrict__ off, int* __restrict__ cursor, int4* __restrict__ wl,
            int* __restrict__ nwl) {
  __shared__ int s1[8], s2[8];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int c = cnt[t];
  const int nt = (c + PF_TB - 1) / PF_TB;
  int x = c, y = nt;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, x, o), b = __shfl_up_sync(0xffffffffu, y, o);
    if (lane >= o) { x += a; y += b; }
  }
  if (lane == 31) { s1[warp] = x; s2[warp] = y; }
  __syncthreads();
  int b1 = 0, b2 = 0, t1 = 0, t2 = 0;
  for (int w = 0; w < 8; ++w) {
    if (w < warp) { b1 += s1[w]; b2 += s2[w]; }
    t1 += s1[w];
    t2 += s2[w];
  }
  const int o1 = x - c + b1, o2 = y - nt + b2;
  off[t] = o1;
  cursor[t] = 0;
  for (int k = 0; k < nt; ++k) wl[o2 + k] = make_int4(t, o1 + k * PF_TB, min(PF_TB, c - k * PF_TB), 0);
  if (t == 0) *nwl = t2;
}

// 슬롯을 전문가 순으로 흩뿌린다(전문가 내 순서는 비결정이지만 토큰별 결과는 열 독립이라 영향 없다). grid = ceil(8M/256), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_moe_scatter(const int* __restrict__ top_ids, const int* __restrict__ off, int* __restrict__ cursor,
               int* __restrict__ sorted_slot, int nslots) {
  const int s = blockIdx.x * 256 + threadIdx.x;
  if (s < nslots) {
    const int e = top_ids[s];
    sorted_slot[off[e] + atomicAdd(cursor + e, 1)] = s;
  }
}

// ───────────────────────────── GDN 청크 ─────────────────────────────

// conv1d(k=4, 인과) + SiLU. 입력 qkv(역회전된 원 입력) [M][8192], 청크 앞 3토큰은 링(위치&15 슬롯)에서 읽는다.
// grid = (ceil(M/64), 32), block = 256(스레드 = 채널, 64토큰 구간을 순차 처리).
extern "C" __global__ void __launch_bounds__(256)
pf_gdn_conv(const float* __restrict__ qkv, const float* __restrict__ ring, const uint16_t* __restrict__ conv_w,
            const int* __restrict__ meta, float* __restrict__ out, int M) {
  const int c = blockIdx.y * 256 + threadIdx.x;
  const int m0 = blockIdx.x * 64, m1 = min(M, m0 + 64);
  const int pos = meta[0];
  float h[3];
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    const int idx = m0 - 3 + r;
    h[r] = idx >= 0 ? qkv[(size_t)idx * 8192 + c] : ring[(size_t)((pos + idx) & 15) * 8192 + c];
  }
  const float w0 = q4c_bf16(conv_w, c * 4), w1 = q4c_bf16(conv_w, c * 4 + 1), w2 = q4c_bf16(conv_w, c * 4 + 2),
              w3 = q4c_bf16(conv_w, c * 4 + 3);
  for (int m = m0; m < m1; ++m) {
    const float cur = qkv[(size_t)m * 8192 + c];
    float a = 0.f;
    a = fmaf(w0, h[0], a);
    a = fmaf(w1, h[1], a);
    a = fmaf(w2, h[2], a);
    a = fmaf(w3, cur, a);
    out[(size_t)m * 8192 + c] = q4c_silu(a);
    h[0] = h[1];
    h[1] = h[2];
    h[2] = cur;
  }
}

// 청크 마지막 ≤3토큰의 원 입력을 링에 기록한다(conv 커널이 모두 끝난 뒤). grid = (32, 3), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_gdn_ring_commit(const float* __restrict__ qkv, float* __restrict__ ring, const int* __restrict__ meta, int M) {
  const int m = M - 1 - (int)blockIdx.y;
  if (m < 0) return;
  const int c = blockIdx.x * 256 + threadIdx.x;
  ring[(size_t)((meta[0] + m) & 15) * 8192 + c] = qkv[(size_t)m * 8192 + c];
}

// q/k L2 정규화(+q 1/√128). conv 출력을 제자리 갱신. grid = (16 키헤드, M), block = 128. 기존 verify 커널과 같은 연산 순서.
extern "C" __global__ void __launch_bounds__(128)
pf_gdn_norm(float* __restrict__ cv) {
  __shared__ float red[4];
  const int kh = blockIdx.x, t = threadIdx.x;
  float* qp = cv + (size_t)blockIdx.y * 8192 + kh * 128 + t;
  float* kp = qp + 2048;
  float q = *qp, k = *kp;
  const float qs = q4c_block_sum<128>(q * q, red);
  const float ks = q4c_block_sum<128>(k * k, red);
  q = q * (1.0f / sqrtf(qs + PF_EPS));
  q = q * (1.0f / sqrtf(128.0f));
  k = k * (1.0f / sqrtf(ks + PF_EPS));
  *qp = q;
  *kp = k;
}

// 델타 규칙 점화식. V-헤드 h 블록 1개(256스레드)가 청크 전체 토큰을 16개씩 smem에 올려 순차 처리한다(상태 S는 레지스터).
// 상태 S(전역)는 청크 끝 상태로 제자리 갱신한다. o 출력 [M][4096]. grid = 32, block = 256.
#define PF_GT 16
extern "C" __global__ void __launch_bounds__(256)
pf_gdn_rec(const float* __restrict__ cv, const float* __restrict__ ab_a, const float* __restrict__ ab_b,
           const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias, float* __restrict__ S,
           float* __restrict__ o_out, int M) {
  __shared__ __align__(16) float sq[PF_GT][128], sk[PF_GT][128], sv[PF_GT][128], so[PF_GT][128];
  __shared__ float sdec[PF_GT], sbet[PF_GT];
  const int h = blockIdx.x, kh = h >> 1;
  const int t = threadIdx.x;
  const int vi = t >> 1, half = t & 1;
  float* Sh = S + (size_t)h * 16384;
  float srow[64];
#pragma unroll
  for (int kc = 0; kc < 16; ++kc) {
    const float4 s4 = *reinterpret_cast<const float4*>(Sh + (half * 16 + kc) * 512 + vi * 4);
    srow[kc * 4 + 0] = s4.x; srow[kc * 4 + 1] = s4.y; srow[kc * 4 + 2] = s4.z; srow[kc * 4 + 3] = s4.w;
  }
  const float alog = q4c_bf16(a_log, h), dtb = q4c_bf16(dt_bias, h);
  for (int m0 = 0; m0 < M; m0 += PF_GT) {
    const int tn = min(PF_GT, M - m0);
    __syncthreads();
    for (int idx = t; idx < tn * 128; idx += 256) {
      const int m = idx >> 7, d = idx & 127;
      const float* row = cv + (size_t)(m0 + m) * 8192;
      sq[m][d] = row[kh * 128 + d];
      sk[m][d] = row[2048 + kh * 128 + d];
      sv[m][d] = row[4096 + h * 128 + d];
    }
    if (t < tn) {
      const float a_v = ab_a[(size_t)(m0 + t) * 32 + h], b_v = ab_b[(size_t)(m0 + t) * 32 + h];
      const float sp_in = a_v + dtb;
      const float softplus = sp_in > 20.0f ? sp_in : log1pf(expf(sp_in));
      const float g = -expf(alog) * softplus;
      sdec[t] = expf(g);
      sbet[t] = q4c_sigmoid(b_v);
    }
    __syncthreads();
    for (int m = 0; m < tn; ++m) {
      const float decay = sdec[m], beta = sbet[m];
#pragma unroll
      for (int i = 0; i < 64; ++i) srow[i] *= decay;
      float kv = 0.f;
#pragma unroll
      for (int kc = 0; kc < 16; ++kc) {
        const float4 k4 = *reinterpret_cast<const float4*>(&sk[m][(half * 16 + kc) * 4]);
        kv = fmaf(srow[kc * 4 + 0], k4.x, kv);
        kv = fmaf(srow[kc * 4 + 1], k4.y, kv);
        kv = fmaf(srow[kc * 4 + 2], k4.z, kv);
        kv = fmaf(srow[kc * 4 + 3], k4.w, kv);
      }
      kv += __shfl_xor_sync(0xffffffffu, kv, 1);
      const float d = (sv[m][vi] - kv) * beta;
      float o = 0.f;
#pragma unroll
      for (int kc = 0; kc < 16; ++kc) {
        const float4 k4 = *reinterpret_cast<const float4*>(&sk[m][(half * 16 + kc) * 4]);
        const float4 q4 = *reinterpret_cast<const float4*>(&sq[m][(half * 16 + kc) * 4]);
        float4 n;
        n.x = fmaf(d, k4.x, srow[kc * 4 + 0]);
        n.y = fmaf(d, k4.y, srow[kc * 4 + 1]);
        n.z = fmaf(d, k4.z, srow[kc * 4 + 2]);
        n.w = fmaf(d, k4.w, srow[kc * 4 + 3]);
        o = fmaf(n.x, q4.x, o);
        o = fmaf(n.y, q4.y, o);
        o = fmaf(n.z, q4.z, o);
        o = fmaf(n.w, q4.w, o);
        srow[kc * 4 + 0] = n.x; srow[kc * 4 + 1] = n.y; srow[kc * 4 + 2] = n.z; srow[kc * 4 + 3] = n.w;
      }
      o += __shfl_xor_sync(0xffffffffu, o, 1);
      if (half == 0) so[m][vi] = o;
    }
    __syncthreads();
    for (int idx = t; idx < tn * 128; idx += 256) {
      const int m = idx >> 7, d = idx & 127;
      o_out[(size_t)(m0 + m) * 4096 + h * 128 + d] = so[m][d];
    }
  }
#pragma unroll
  for (int kc = 0; kc < 16; ++kc) {
    float4 n;
    n.x = srow[kc * 4 + 0]; n.y = srow[kc * 4 + 1]; n.z = srow[kc * 4 + 2]; n.w = srow[kc * 4 + 3];
    *reinterpret_cast<float4*>(Sh + (half * 16 + kc) * 512 + vi * 4) = n;
  }
}

// 게이트 RMSNorm × sigmoid(z). grid = (32, M), block = 128.
extern "C" __global__ void __launch_bounds__(128)
pf_gdn_gate(const float* __restrict__ o_in, const float* __restrict__ z, const uint16_t* __restrict__ norm_w,
            float* __restrict__ gated) {
  __shared__ float red[4];
  const int h = blockIdx.x, vi = threadIdx.x;
  const size_t i = (size_t)blockIdx.y * 4096 + h * 128 + vi;
  const float ov = o_in[i];
  const float ss = q4c_block_sum<128>(ov * ov, red);
  const float inv = 1.0f / sqrtf(ss / 128.0f + PF_EPS);
  gated[i] = ov * inv * q4c_bf16(norm_w, vi) * q4c_sigmoid(z[i]);
}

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

template <int T> struct PfI8 { static constexpr int C8 = PfTier<T>::CFL + ((T <= 2) ? 2 : 0); };
template <int T>
__device__ __forceinline__ uint32_t pf_s8(uint32_t q) {
  // 바이트별 q + (128 − C8) 는 0..255 범위(전수 스캔 범위 확인)라 자리올림이 없다 → XOR 0x80 으로 2의 보수 s8.
  if constexpr (PfI8<T>::C8 == 128) return q ^ 0x80808080u;
  else return (q + (uint32_t)(128 - PfI8<T>::C8) * 0x01010101u) ^ 0x80808080u;
}
template <int KIND>
__device__ __forceinline__ float pf_i8_corr() {
  if constexpr (KIND < PF_KIND_P8) return (float)(PfI8<KIND>::C8 - PfTier<KIND>::CFL) - PfTier<KIND>::FRAC;
  else return 0.f;
}
// 32-k 그룹 내 k(0..31) → 교차 배치 바이트 위치.
__device__ __forceinline__ int pf_i8_pos(int kk) { return (kk < 16) ? (8 * (kk >> 2) + (kk & 3)) : (8 * ((kk - 16) >> 2) + 4 + (kk & 3)); }


// ───────────────────────────── HC 정규화+RHT 직접 f16 출력 융합 ─────────────────────────────
// `qwen4_hc_norm_rht_f32`와 같은 계산이지만 회전 결과 xr을 f32 버퍼에 쓰고 다시 pf_cvt_f16으로 읽는 왕복을 없애고
// xh(±lo)·sumx를 여기서 직접 기록한다. xr_out != null 이면 디버그용 f32 출력도 함께 쓴다.
// I8 = true: xh_out 자리에 s8(교차 배치) [M][8192], sx_out에 토큰 스케일, sumx_out에 Σq(INT8 경로, xl 무시).
template <bool I8>
__device__ __forceinline__ void pf_hc_norm_rht_body(float* __restrict__ res, const float* __restrict__ pend_blk, const float* __restrict__ pend_inj,
                   const uint32_t* __restrict__ pend_osign, const uint16_t* __restrict__ hc_norm,
                   const uint16_t* __restrict__ inj_w, const uint32_t* __restrict__ sign_bits,
                   float* __restrict__ xn_out, uint16_t* __restrict__ xh_out, uint16_t* __restrict__ xl_out,
                   float* __restrict__ sumx_out, float* __restrict__ xr_out, float* __restrict__ inj_out,
                   float* __restrict__ sx_out, float* __restrict__ inv_out) {
  __shared__ float sm[8192];
  __shared__ float sblk[2048];
  __shared__ float red[32 * 4];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = t >> 8;
  const int e0 = t * 8;
  const size_t r = blockIdx.y;
  res += r * 8192;
  if (xn_out != nullptr) xn_out += r * 8192;
  int8_t* xq_out = reinterpret_cast<int8_t*>(xh_out) + r * 8192;
  xh_out += r * 8192;
  if (xl_out != nullptr) xl_out += r * 8192;
  if (xr_out != nullptr) xr_out += r * 8192;
  if (pend_blk != nullptr) { pend_blk += r * 2048; pend_inj += r * 4; }
  if (inj_out != nullptr) inj_out += r * 4;
  if (pend_blk != nullptr && warp < 16) {
    float4 v = q4c_ld4(pend_blk + warp * 128 + lane * 4);
    v = q4c_h128_out(v, pend_osign, warp * 128, lane);
    *reinterpret_cast<float4*>(&sblk[warp * 128 + lane * 4]) = v;
  }
  float x[8];
  q4c_ld8(res + e0, x);
  if (pend_blk != nullptr) {
    __syncthreads();
    const float w = 2.0f * q4c_sigmoid(pend_inj[g] / 4.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] += sblk[(e0 & 2047) + i] * w;
    q4c_st8(res + e0, x);
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
  ss = q4c_warp_sum(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  float gs = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) gs += red[g * 8 + w];
  const float inv = 1.0f / sqrtf(gs / 2048.0f + PF_EPS);
  float gm[8];
  q4c_ldbf8(hc_norm + e0, gm);
  float xn[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) xn[i] = x[i] * inv * (1.0f + gm[i]);
  if (xn_out != nullptr) q4c_st8(xn_out + e0, xn);
  if (inv_out != nullptr && (t & 255) == 0) inv_out[r * 4 + g] = inv;
  if (inj_w != nullptr) {
    float p[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float wv[8];
      q4c_ldbf8(inj_w + (size_t)s * 8192 + e0, wv);
      float a = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) a = fmaf(wv[i], xn[i], a);
      p[s] = q4c_warp_sum(a);
    }
    __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (int s = 0; s < 4; ++s) red[s * 32 + warp] = p[s];
    }
    __syncthreads();
    if (t < 4) {
      float a = 0.f;
      for (int w = 0; w < 32; ++w) a += red[t * 32 + w];
      inj_out[t] = a;
    }
  }
  if (sign_bits != nullptr) {
    q4c_sign_in8(xn, sign_bits, e0);
    q4c_wht256(xn, lane);
    q4c_st8(sm + e0, xn);
    __syncthreads();
    if (t < 256) {
      float c[32];
#pragma unroll
      for (int m = 0; m < 32; ++m) c[m] = sm[m * 256 + t];
#pragma unroll
      for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          if (!(i & h)) {
            const float a = c[i], b = c[i + h];
            c[i] = a + b;
            c[i + h] = a - b;
          }
        }
      }
#pragma unroll
      for (int m = 0; m < 32; ++m) sm[m * 256 + t] = c[m];
    }
    __syncthreads();
    const float sc = 1.0f / sqrtf(8192.0f);
    float o[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = sm[e0 + i] * sc;
    if (xr_out != nullptr) q4c_st8(xr_out + e0, o);
    if constexpr (I8) {
      float am = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(o[i]));
      am = q4c_warp_max(am);
      __syncthreads();
      if (lane == 0) red[warp] = am;
      __syncthreads();
      am = 0.f;
#pragma unroll 8
      for (int w = 0; w < 32; ++w) am = fmaxf(am, red[w]);
      __syncthreads();
      const float inv = am > 0.f ? 127.0f / am : 0.f;
      int qi[8], qs = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) { qi[i] = __float2int_rn(o[i] * inv); qs += qi[i]; }
      const uint32_t w0 = (uint32_t)(qi[0] & 255) | ((uint32_t)(qi[1] & 255) << 8) | ((uint32_t)(qi[2] & 255) << 16) | ((uint32_t)(qi[3] & 255) << 24);
      const uint32_t w1 = (uint32_t)(qi[4] & 255) | ((uint32_t)(qi[5] & 255) << 8) | ((uint32_t)(qi[6] & 255) << 16) | ((uint32_t)(qi[7] & 255) << 24);
      *reinterpret_cast<uint32_t*>(xq_out + (e0 & ~31) + pf_i8_pos(e0 & 31)) = w0;
      *reinterpret_cast<uint32_t*>(xq_out + (e0 & ~31) + pf_i8_pos((e0 + 4) & 31)) = w1;
      const float total = q4c_block_sum<1024>((float)qs, red);
      if (t == 0) { sumx_out[r] = total; sx_out[r] = am / 127.0f; }
      return;
    }
    float s = 0.f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float xa = o[2 * p], xb = o[2 * p + 1];
      const __half2 a = __floats2half2_rn(xa, xb);
      const float2 fa = __half22float2(a);
      s += fa.x + fa.y;
      *reinterpret_cast<uint32_t*>(xh_out + e0 + 2 * p) = *reinterpret_cast<const uint32_t*>(&a);
      if (xl_out != nullptr) {
        const __half2 la = __floats2half2_rn(xa - fa.x, xb - fa.y);
        const float2 fla = __half22float2(la);
        s += fla.x + fla.y;
        *reinterpret_cast<uint32_t*>(xl_out + e0 + 2 * p) = *reinterpret_cast<const uint32_t*>(&la);
      }
    }
    const float total = q4c_block_sum<1024>(s, red);
    if (t == 0) sumx_out[r] = total;
  }
}

extern "C" __global__ void __launch_bounds__(1024)
pf_hc_norm_rht_f16(float* __restrict__ res, const float* __restrict__ pend_blk, const float* __restrict__ pend_inj,
                   const uint32_t* __restrict__ pend_osign, const uint16_t* __restrict__ hc_norm,
                   const uint16_t* __restrict__ inj_w, const uint32_t* __restrict__ sign_bits,
                   float* __restrict__ xn_out, uint16_t* __restrict__ xh_out, uint16_t* __restrict__ xl_out,
                   float* __restrict__ sumx_out, float* __restrict__ xr_out, float* __restrict__ inj_out) {
  pf_hc_norm_rht_body<false>(res, pend_blk, pend_inj, pend_osign, hc_norm, inj_w, sign_bits, xn_out, xh_out, xl_out,
                             sumx_out, xr_out, inj_out, nullptr, nullptr);
}

extern "C" __global__ void __launch_bounds__(1024)
pf_hc_norm_rht_i8(float* __restrict__ res, const float* __restrict__ pend_blk, const float* __restrict__ pend_inj,
                  const uint32_t* __restrict__ pend_osign, const uint16_t* __restrict__ hc_norm,
                  const uint16_t* __restrict__ inj_w, const uint32_t* __restrict__ sign_bits,
                  float* __restrict__ xn_out, int8_t* __restrict__ xq_out, float* __restrict__ sx_out,
                  float* __restrict__ sq_out, float* __restrict__ xr_out, float* __restrict__ inj_out,
                  float* __restrict__ inv_out) {
  // xn_out = null이면 xn을 쓰지 않고 그룹별 1/rms(inv_out [M][4])만 남긴다(pf_hc_mix_out_i8이 res에서 재계산).
  pf_hc_norm_rht_body<true>(res, pend_blk, pend_inj, pend_osign, hc_norm, inj_w, sign_bits, xn_out,
                            reinterpret_cast<uint16_t*>(xq_out), nullptr, sq_out, xr_out, inj_out, sx_out, inv_out);
}

// ───────────────────────────── MoE 그룹 GEMM v2: B 타일 smem cp.async 3단 파이프라인 ─────────────────────────────
// 토큰 행(≤64)의 x 타일 [64][KC=64 halves]를 cp.async로 smem에 3단 버퍼링하고(행 간격 160 B: LDS.64 뱅크 충돌 없음) 워프는 가중치 타일을
// 레지스터에서 디코드해 mma한다. 청크(4 스텝) 안의 타일 로드는 완전 언롤되어 한꺼번에 발행된다. hi 단일 f16 전용.
#define PF_KC 64
#define PF_SROW 80  // smem 행 길이(halves) = 160 B

__device__ __forceinline__ void pf_cp16(uint16_t* sdst, const uint16_t* gsrc) {
  const uint32_t sa = (uint32_t)__cvta_generic_to_shared(sdst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(gsrc));
}

template <int KIND>
__device__ __forceinline__ void pf_warp_gemm2(const uint32_t* __restrict__ wbase, int rowtile, int K,
                                              const uint16_t* __restrict__ xh, const int* xrow_s, uint16_t* sB,
                                              float (&acc)[PF_NT][4], int nnt) {
  typedef PfTier<KIND> TR;
  const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int tc = K >> 4, nchunk = K / PF_KC;
  float part[PF_NT][4];
#pragma unroll
  for (int q = 0; q < PF_NT; ++q) { part[q][0] = part[q][1] = part[q][2] = part[q][3] = 0.f; }
  const PfStep sa = pf_make_step<KIND>(lane), sb = pf_make_step<KIND>(lane + 32);
  const __half2 subh = __float2half2_rn((float)(1024 + TR::CFL));
  const uint32_t sub2 = *reinterpret_cast<const uint32_t*>(&subh);
  const uint32_t* base = wbase + (size_t)rowtile * tc * TR::W;
  auto issue = [&](int c, int stage) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + 128 * i, r = idx >> 3, sg = idx & 7;
      pf_cp16(sB + (size_t)stage * (PF_TB * PF_SROW) + r * PF_SROW + sg * 8, xh + (size_t)xrow_s[r] * K + c * PF_KC + sg * 8);
    }
  };
  issue(0, 0);
  asm volatile("cp.async.commit_group;\n");
  if (nchunk > 1) issue(1, 1);
  asm volatile("cp.async.commit_group;\n");
  for (int c = 0; c < nchunk; ++c) {
    asm volatile("cp.async.wait_group 1;\n");
    __syncthreads();
    if (c + 2 < nchunk) issue(c + 2, (c + 2) % 3);
    asm volatile("cp.async.commit_group;\n");
    const uint16_t* sb_ = sB + (size_t)(c % 3) * (PF_TB * PF_SROW);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t* tile = base + (size_t)(c * 4 + s) * TR::W;
      const uint32_t ra = pf_decode_step<KIND>(tile, sa);
      const uint32_t rb = pf_decode_step<KIND>(tile, sb);
      const uint32_t a0 = pf_pair_f16(ra, 0x5140u, sub2);
      const uint32_t a1 = pf_pair_f16(rb, 0x5140u, sub2);
      const uint32_t a2 = pf_pair_f16(ra, 0x5342u, sub2);
      const uint32_t a3 = pf_pair_f16(rb, 0x5342u, sub2);
#pragma unroll
      for (int nt = 0; nt < PF_NT; ++nt) {
        if (nt < nnt) {
          const uint2 b = *reinterpret_cast<const uint2*>(sb_ + (nt * 8 + g) * PF_SROW + s * 16 + 4 * t);
          pf_mma16(part[nt], a0, a1, a2, a3, b.x, b.y);
        }
      }
    }
    PF_FLUSH()
  }
  asm volatile("cp.async.wait_group 0;\n");
}

extern "C" __global__ void __launch_bounds__(128) pf_gemm_moe2(
    const uint16_t* __restrict__ xh, const float* __restrict__ sumx, const uint64_t* __restrict__ tb_streams,
    const uint64_t* __restrict__ tb_srow, const uint32_t* __restrict__ tb_tier, const float* __restrict__ tb_unit,
    const int4* __restrict__ wl, const int* __restrict__ nwl, const int* __restrict__ sorted_slot,
    float* __restrict__ y, int N, int K, int gu_mode) {
  __shared__ int xrow_s[PF_TB];
  __shared__ int out_s[PF_TB];
  __shared__ __align__(16) uint16_t sB[3 * PF_TB * PF_SROW];
  const int w = blockIdx.y;
  if (w >= *nwl) return;
  const int4 it = wl[w];
  const int e = it.x, cnt = it.z;
  for (int i = threadIdx.x; i < PF_TB; i += 128) {
    const int slot = sorted_slot[it.y + min(i, cnt - 1)];
    xrow_s[i] = gu_mode ? (slot >> 3) : slot;
    out_s[i] = slot;
  }
  __syncthreads();
  const int rowtile = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int nnt = (cnt + 7) >> 3;
  float acc[PF_NT][4];
#pragma unroll
  for (int a = 0; a < PF_NT; ++a) { acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f; }
  const uint32_t* wp = reinterpret_cast<const uint32_t*>(tb_streams[e]);
  const __half* sr = reinterpret_cast<const __half*>(tb_srow[e]);
  const float unit = tb_unit[e];
#define PF_MOE2_CASE(T)                                                                         \
  case T:                                                                                       \
    pf_warp_gemm2<T>(wp, rowtile, K, xh, xrow_s, sB, acc, nnt);                                 \
    pf_store<T>(acc, rowtile, N, y, xrow_s, out_s, cnt, sumx, sr, unit);                        \
    break;
  switch (tb_tier[e]) {
    PF_MOE2_CASE(0) PF_MOE2_CASE(1) PF_MOE2_CASE(2) PF_MOE2_CASE(3) PF_MOE2_CASE(4) PF_MOE2_CASE(5)
    default: pf_warp_gemm2<6>(wp, rowtile, K, xh, xrow_s, sB, acc, nnt);
             pf_store<6>(acc, rowtile, N, y, xrow_s, out_s, cnt, sumx, sr, unit); break;
  }
#undef PF_MOE2_CASE
}

// ───────────────────────────── QSA/dense 어텐션(GQA 공유 · 텐서코어 QKᵀ) ─────────────────────────────
// 블록 1개 = (KV 헤드 kh, 쿼리 행) → 같은 K/V를 쓰는 q 헤드 8개를 함께 처리한다(기존 커널은 q 헤드마다 K/V를 따로 읽었다).
//  · QKᵀ: mma.m16n8k16(행 = q 헤드 8개 + 영 패딩 8개, 열 = 키 8개). q는 hi/lo f16 두 번(22비트)으로 정밀 유지, K는 f16 정확.
//  · 키 32개 청크마다 소프트맥스(online, 헤드당 16스레드) → P를 smem에 두고, PV는 스레드가 차원 2개씩 맡아 f32 FMA(정밀 손실 없음).
//  · 슬롯 j → 토큰: n_kv ≤ 2051 dense(j), 그 외 j < 2048은 선택 블록 sel[j>>2]*4+(j&3), 이후는 불완전 꼬리(기존 `qwen4_attn_qsa_gate_f32`와 동일).
// out[row][(kh*8+h)*256 + d] = softmax(q·k/16)·v · sigmoid(gate). grid = (2, M), block = 128.
extern "C" __global__ void __launch_bounds__(128)
pf_attn_tc(const float* __restrict__ q_in, const float* __restrict__ g_in, const __half* __restrict__ kq,
           const __half* __restrict__ vq, const int* __restrict__ meta, const int* __restrict__ sel,
           float* __restrict__ out) {
  __shared__ float sS[8][32];
  __shared__ __align__(16) float sP[32][8];
  __shared__ float sAl[8], sL[8];
  __shared__ int sTk[32];
  const int kh = blockIdx.x, row = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int p = meta[0] + row;
  const int n_kv = p + 1;
  const bool sparse = n_kv > 2051;
  const int nb4 = ((p + 1) >> 2) << 2;
  const int nk = sparse ? (2048 + (n_kv - nb4)) : n_kv;
  q_in += (size_t)row * 4096 + (size_t)(kh * 8) * 256;
  g_in += (size_t)row * 4096 + (size_t)(kh * 8) * 256;
  out += (size_t)row * 4096 + (size_t)(kh * 8) * 256;
  sel += (size_t)row * 512;
  // Q 프래그먼트(행 g = 헤드 kh*8+g, 차원 16s+4t..+3): A = {a0 = (4t,4t+1), a2 = (4t+2,4t+3)}, a1=a3=0(패딩 행).
  uint32_t qh0[16], qh2[16], ql0[16], ql2[16];
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(q_in + g * 256 + s * 16 + 4 * t));
    const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    const __half2 la = __floats2half2_rn(v.x - fa.x, v.y - fa.y), lb = __floats2half2_rn(v.z - fb.x, v.w - fb.y);
    qh0[s] = *reinterpret_cast<const uint32_t*>(&a);
    qh2[s] = *reinterpret_cast<const uint32_t*>(&b);
    ql0[s] = *reinterpret_cast<const uint32_t*>(&la);
    ql2[s] = *reinterpret_cast<const uint32_t*>(&lb);
  }
  float acc[8][2];
#pragma unroll
  for (int h = 0; h < 8; ++h) { acc[h][0] = 0.f; acc[h][1] = 0.f; }
  float m_run = -1e30f, lsum = 0.f;
  const int hh = tid >> 4, kk = tid & 15;  // 소프트맥스 담당: 헤드 hh, 키 kk / kk+16
  for (int c0 = 0; c0 < nk; c0 += 32) {
    if (tid < 32) {
      const int j = c0 + tid;
      int tk = 0;
      if (j < nk) tk = sparse ? ((j < 2048) ? (__ldg(sel + (j >> 2)) << 2) + (j & 3) : nb4 + (j - 2048)) : j;
      sTk[tid] = tk;
    }
    __syncthreads();
    {  // QKᵀ: 워프 w가 키 8개 타일
      float sc[4] = {0.f, 0.f, 0.f, 0.f};
      const __half* kr = kq + ((size_t)sTk[warp * 8 + g] * 2 + kh) * 256 + 4 * t;
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        const uint2 b = __ldg(reinterpret_cast<const uint2*>(kr + s * 16));
        pf_mma16(sc, qh0[s], 0u, qh2[s], 0u, b.x, b.y);
        pf_mma16(sc, ql0[s], 0u, ql2[s], 0u, b.x, b.y);
      }
      const int k0 = warp * 8 + 2 * t;
      sS[g][k0] = (c0 + k0 < nk) ? sc[0] * 0.0625f : -INFINITY;
      sS[g][k0 + 1] = (c0 + k0 + 1 < nk) ? sc[1] * 0.0625f : -INFINITY;
    }
    __syncthreads();
    {  // online softmax(헤드 hh, 16스레드)
      const float s0 = sS[hh][kk], s1 = sS[hh][kk + 16];
      float mx = fmaxf(s0, s1);
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      const float m_new = fmaxf(m_run, mx);
      const float al = expf(m_run - m_new);
      const float p0 = expf(s0 - m_new), p1 = expf(s1 - m_new);
      lsum = lsum * al + p0 + p1;
      m_run = m_new;
      sP[kk][hh] = p0;
      sP[kk + 16][hh] = p1;
      if (kk == 0) sAl[hh] = al;
    }
    __syncthreads();
    {  // PV: 스레드 = 차원 2개
#pragma unroll
      for (int h = 0; h < 8; ++h) { const float a = sAl[h]; acc[h][0] *= a; acc[h][1] *= a; }
      const int nvalid = min(32, nk - c0);
      for (int k = 0; k < nvalid; ++k) {
        const __half2 v2 = __ldg(reinterpret_cast<const __half2*>(vq + ((size_t)sTk[k] * 2 + kh) * 256 + 2 * tid));
        const float2 vf = __half22float2(v2);
        const float4 pa = *reinterpret_cast<const float4*>(&sP[k][0]);
        const float4 pb = *reinterpret_cast<const float4*>(&sP[k][4]);
        acc[0][0] = fmaf(pa.x, vf.x, acc[0][0]); acc[0][1] = fmaf(pa.x, vf.y, acc[0][1]);
        acc[1][0] = fmaf(pa.y, vf.x, acc[1][0]); acc[1][1] = fmaf(pa.y, vf.y, acc[1][1]);
        acc[2][0] = fmaf(pa.z, vf.x, acc[2][0]); acc[2][1] = fmaf(pa.z, vf.y, acc[2][1]);
        acc[3][0] = fmaf(pa.w, vf.x, acc[3][0]); acc[3][1] = fmaf(pa.w, vf.y, acc[3][1]);
        acc[4][0] = fmaf(pb.x, vf.x, acc[4][0]); acc[4][1] = fmaf(pb.x, vf.y, acc[4][1]);
        acc[5][0] = fmaf(pb.y, vf.x, acc[5][0]); acc[5][1] = fmaf(pb.y, vf.y, acc[5][1]);
        acc[6][0] = fmaf(pb.z, vf.x, acc[6][0]); acc[6][1] = fmaf(pb.z, vf.y, acc[6][1]);
        acc[7][0] = fmaf(pb.w, vf.x, acc[7][0]); acc[7][1] = fmaf(pb.w, vf.y, acc[7][1]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int o = 1; o < 16; o <<= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
  if (kk == 0) sL[hh] = lsum;
  __syncthreads();
#pragma unroll
  for (int h = 0; h < 8; ++h) {
    const float inv = 1.0f / sL[h];
    const int d = 2 * tid;
    out[h * 256 + d] = acc[h][0] * inv * q4c_sigmoid(g_in[h * 256 + d]);
    out[h * 256 + d + 1] = acc[h][1] * inv * q4c_sigmoid(g_in[h * 256 + d + 1]);
  }
}

// ───────────────────────────── QSA 블록 점수(쿼리 16개 타일 · 텐서코어) ─────────────────────────────
// Q2 Step 2C-2: 고속 QSA 점수 커널(FP16 blkk + 256쿼리/CTA + 단일 FP16 mma + FP16 점수 출력).
// 1 CTA가 blkk 64블록을 레지스터에 단 1회 로드하고 32쿼리씩 8패스(총 256쿼리)를 처리해 blkk 대역폭 32× 절감.
// 정적 SMEM = 128행 × 136 halves = 34 KB (< 48 KB). grid = (ceil(nvis_max/64), ceil(rows/256)), block = 128.
#define PF_QS16 136
extern "C" __global__ void __launch_bounds__(128, 2)
pf_qsa_score_tc_f16(const float* __restrict__ qidx, const __half* __restrict__ blkk, const int* __restrict__ meta,
                    uint16_t* __restrict__ scores, int stride, int rows) {
  __shared__ __align__(16) uint16_t sQh[128 * PF_QS16];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int q0 = blockIdx.y * 256, base = blockIdx.x * 64;
  const int qrem = rows - q0;
  if (qrem <= 0) return;
  const int pbase = meta[0] + q0;
  const int plast = pbase + min(255, qrem - 1);
  if (plast + 1 <= 2051) return;
  const int nvis_max = (plast + 1) >> 2;
  if (base >= nvis_max) return;
  // blkk 64블록(워프당 16블록 = 2×8) 단 1회 FP16 직로드(변환 0, 레지스터 32개)
  uint32_t bh[2][8][2];
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const int b = base + warp * 16 + n * 8 + g;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      uint2 v = make_uint2(0u, 0u);
      if (b < nvis_max) v = __ldg(reinterpret_cast<const uint2*>(blkk + (size_t)b * 128 + k * 16 + 4 * t));
      bh[n][k][0] = v.x;
      bh[n][k][1] = v.y;
    }
  }
  const float scale = 1.0f / sqrtf(128.0f);
#pragma unroll 1
  for (int qp = 0; qp < 8; ++qp) {
    const int qbase = q0 + qp * 32;
    if (qbase >= rows) break;
    const int qcnt = min(32, rows - qbase);
    // 32쿼리 × 4헤드 = 128행 × 128차원 적재(4096 float4 / 128스레드 = 32회)
#pragma unroll 4
    for (int i = 0; i < 32; ++i) {
      const int idx = tid + 128 * i, r = idx >> 5, c4 = idx & 31;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if ((r >> 2) < qcnt) v = __ldg(reinterpret_cast<const float4*>(qidx + (size_t)qbase * 512 + (size_t)r * 128 + c4 * 4));
      const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
      *reinterpret_cast<uint2*>(&sQh[r * PF_QS16 + c4 * 4]) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
    }
    __syncthreads();
    const int nmt = (qcnt + 3) >> 2;
#pragma unroll 1
    for (int mt = 0; mt < nmt; ++mt) {
      float C[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const uint2 h0 = *reinterpret_cast<const uint2*>(&sQh[(16 * mt + g) * PF_QS16 + k * 16 + 4 * t]);
        const uint2 h8 = *reinterpret_cast<const uint2*>(&sQh[(16 * mt + g + 8) * PF_QS16 + k * 16 + 4 * t]);
        pf_mma16(C[0], h0.x, h8.x, h0.y, h8.y, bh[0][k][0], bh[0][k][1]);
        pf_mma16(C[1], h0.x, h8.x, h0.y, h8.y, bh[1][k][0], bh[1][k][1]);
      }
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          v[i] = fmaxf(C[n][i], 0.f);
          v[i] += __shfl_xor_sync(0xffffffffu, v[i], 4);
          v[i] += __shfl_xor_sync(0xffffffffu, v[i], 8);
        }
        if ((g & 3) == 0) {
          const int col = base + warp * 16 + n * 8 + 2 * t;
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int qi = 4 * mt + (g >> 2) + 2 * half;
            if (qi < qcnt) {
              const int nvis = (meta[0] + qbase + qi + 1) >> 2;
              uint16_t* sp = scores + (size_t)(qbase + qi) * stride;
              if (col < nvis) {
                const __half h0 = __float2half_rn(v[2 * half] * scale);
                sp[col] = *reinterpret_cast<const uint16_t*>(&h0);
              }
              if (col + 1 < nvis) {
                const __half h1 = __float2half_rn(v[2 * half + 1] * scale);
                sp[col + 1] = *reinterpret_cast<const uint16_t*>(&h1);
              }
            }
          }
        }
      }
    }
    __syncthreads();
  }
}

// score[q][b] = Σ_h relu(q_idx[q][h]·blk_k[b]) / √128 (h = 0..3). 기존 커널은 쿼리마다 블록 키 전체(256K에서 32 MiB)를 다시 읽었다.
// CTA = 쿼리 16개 × 블록 64개. A = (쿼리 4개 × 헤드 4 = 16행) 4타일, B = 블록 키 8개/타일. hi/lo f16 3회 mma(hh, hl, lh)로 ~22비트 정밀.
// 헤드 합산은 레인 xor 4, 8. 가시 블록(b < (p+1)>>2)만 기록. grid = (ceil(max_blocks/64), ceil(rows/16)), block = 128.
#define PF_QS 144  // smem 행 길이(halves)
extern "C" __global__ void __launch_bounds__(128)
pf_qsa_score_tc(const float* __restrict__ qidx, const __half* __restrict__ blkk, const int* __restrict__ meta,
                float* __restrict__ scores, int stride, int rows) {
  __shared__ __align__(16) uint16_t sQh[64 * PF_QS];
  __shared__ __align__(16) uint16_t sQl[64 * PF_QS];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int q0 = blockIdx.y * 16, base = blockIdx.x * 64;
  const int pbase = meta[0] + q0;
  const int plast = pbase + min(15, rows - 1 - q0);
  if (plast + 1 <= 2051) return;
  const int nvis_max = (plast + 1) >> 2;
  if (base >= nvis_max) return;
  for (int i = 0; i < 16; ++i) {
    const int idx = tid + 128 * i, r = idx >> 5, c4 = idx & 31;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (q0 + (r >> 2) < rows) v = __ldg(reinterpret_cast<const float4*>(qidx + (size_t)q0 * 512 + (size_t)r * 128 + c4 * 4));
    const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    const __half2 la = __floats2half2_rn(v.x - fa.x, v.y - fa.y), lb = __floats2half2_rn(v.z - fb.x, v.w - fb.y);
    *reinterpret_cast<uint2*>(&sQh[r * PF_QS + c4 * 4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
    *reinterpret_cast<uint2*>(&sQl[r * PF_QS + c4 * 4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&la), *reinterpret_cast<const uint32_t*>(&lb));
  }
  uint32_t bh[2][8][2], bl[2][8][2];
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const int b = base + warp * 16 + n * 8 + g;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      uint2 v = make_uint2(0u, 0u);
      if (b < nvis_max) v = __ldg(reinterpret_cast<const uint2*>(blkk + (size_t)b * 128 + k * 16 + 4 * t));
      bh[n][k][0] = v.x;
      bh[n][k][1] = v.y;
      bl[n][k][0] = 0u;
      bl[n][k][1] = 0u;
    }
  }
  __syncthreads();
  const float scale = 1.0f / sqrtf(128.0f);
#pragma unroll
  for (int mt = 0; mt < 4; ++mt) {
    float C[2][4];
#pragma unroll
    for (int n = 0; n < 2; ++n) { C[n][0] = C[n][1] = C[n][2] = C[n][3] = 0.f; }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint2 h0 = *reinterpret_cast<const uint2*>(&sQh[(16 * mt + g) * PF_QS + k * 16 + 4 * t]);
      const uint2 h8 = *reinterpret_cast<const uint2*>(&sQh[(16 * mt + g + 8) * PF_QS + k * 16 + 4 * t]);
      const uint2 l0 = *reinterpret_cast<const uint2*>(&sQl[(16 * mt + g) * PF_QS + k * 16 + 4 * t]);
      const uint2 l8 = *reinterpret_cast<const uint2*>(&sQl[(16 * mt + g + 8) * PF_QS + k * 16 + 4 * t]);
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        pf_mma16(C[n], h0.x, h8.x, h0.y, h8.y, bh[n][k][0], bh[n][k][1]);
        pf_mma16(C[n], h0.x, h8.x, h0.y, h8.y, bl[n][k][0], bl[n][k][1]);
        pf_mma16(C[n], l0.x, l8.x, l0.y, l8.y, bh[n][k][0], bh[n][k][1]);
      }
    }
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = fmaxf(C[n][i], 0.f);
        v[i] += __shfl_xor_sync(0xffffffffu, v[i], 4);
        v[i] += __shfl_xor_sync(0xffffffffu, v[i], 8);
      }
      if ((g & 3) == 0) {
        const int col = base + warp * 16 + n * 8 + 2 * t;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int qi = 4 * mt + (g >> 2) + 2 * half;
          if (q0 + qi < rows) {
            const int nvis = (meta[0] + q0 + qi + 1) >> 2;
            float* sp = scores + (size_t)(q0 + qi) * stride;
            if (col < nvis) sp[col] = v[2 * half] * scale;
            if (col + 1 < nvis) sp[col + 1] = v[2 * half + 1] * scale;
          }
        }
      }
    }
  }
}

// ───────────────────────────── GDN 점화식 v2: v 차원 4분할 + 다음 타일 레지스터 선읽기 ─────────────────────────────
// 상태 열(v)은 서로 독립이므로 헤드당 블록 4개가 v 32열씩 맡는다(레인 8개 = k 128행을 16행씩 → shfl xor 1,2,4 리덕션).
// 다음 16토큰 타일의 q/k/v/ab를 현재 타일 계산 동안 레지스터로 미리 읽어 전역 지연을 숨긴다. 상태 레이아웃은 v1과 동일(S[k>>2][v][k&3]).
// grid = 128 (= 헤드 32 × v분할 4), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_gdn_rec2(const float* __restrict__ cv, const float* __restrict__ ab_a, const float* __restrict__ ab_b,
            const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias, float* __restrict__ S,
            float* __restrict__ o_out, int M) {
  __shared__ __align__(16) float sq[PF_GT][160], sk[PF_GT][160], sv[PF_GT][32], so[PF_GT][32];  // 16 float마다 4 패딩: 레인 8개 float4 읽기 충돌 없음
  __shared__ float sdec[PF_GT], sbet[PF_GT];
  const int h = blockIdx.x >> 2, vs = blockIdx.x & 3, kh = h >> 1;
  const int t = threadIdx.x, vl = t >> 3, part = t & 7, vi = vs * 32 + vl;
  float* Sh = S + (size_t)h * 16384;
  float srow[16];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const float4 s4 = *reinterpret_cast<const float4*>(Sh + (4 * part + c) * 512 + vi * 4);
    srow[c * 4 + 0] = s4.x; srow[c * 4 + 1] = s4.y; srow[c * 4 + 2] = s4.z; srow[c * 4 + 3] = s4.w;
  }
  const float alog = q4c_bf16(a_log, h), dtb = q4c_bf16(dt_bias, h);
  float rq[8], rk[8], rv[2], ra = 0.f, rb = 0.f;
  auto load_tile = [&](int m0) {
    const int tn = min(PF_GT, M - m0);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = t + 256 * i, m = idx >> 7, d = idx & 127;
      rq[i] = 0.f; rk[i] = 0.f;
      if (m < tn) {
        const float* row = cv + (size_t)(m0 + m) * 8192;
        rq[i] = row[kh * 128 + d];
        rk[i] = row[2048 + kh * 128 + d];
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = t + 256 * i, m = idx >> 5, d = idx & 31;
      rv[i] = (m < tn) ? cv[(size_t)(m0 + m) * 8192 + 4096 + h * 128 + vs * 32 + d] : 0.f;
    }
    if (t < tn) { ra = ab_a[(size_t)(m0 + t) * 32 + h]; rb = ab_b[(size_t)(m0 + t) * 32 + h]; }
  };
  load_tile(0);
  for (int m0 = 0; m0 < M; m0 += PF_GT) {
    const int tn = min(PF_GT, M - m0);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = t + 256 * i;
      sq[idx >> 7][(idx & 127) + (((idx & 127) >> 4) << 2)] = rq[i];
      sk[idx >> 7][(idx & 127) + (((idx & 127) >> 4) << 2)] = rk[i];
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = t + 256 * i;
      sv[idx >> 5][idx & 31] = rv[i];
    }
    if (t < tn) {
      const float sp_in = ra + dtb;
      const float softplus = sp_in > 20.0f ? sp_in : log1pf(expf(sp_in));
      sdec[t] = expf(-expf(alog) * softplus);
      sbet[t] = q4c_sigmoid(rb);
    }
    __syncthreads();
    if (m0 + PF_GT < M) load_tile(m0 + PF_GT);
    for (int m = 0; m < tn; ++m) {
      const float decay = sdec[m], beta = sbet[m];
#pragma unroll
      for (int i = 0; i < 16; ++i) srow[i] *= decay;
      float kv0 = 0.f, kv1 = 0.f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float4 k4 = *reinterpret_cast<const float4*>(&sk[m][(4 * part + c) * 4 + (part << 2)]);
        kv0 = fmaf(srow[c * 4 + 0], k4.x, kv0);
        kv1 = fmaf(srow[c * 4 + 1], k4.y, kv1);
        kv0 = fmaf(srow[c * 4 + 2], k4.z, kv0);
        kv1 = fmaf(srow[c * 4 + 3], k4.w, kv1);
      }
      float kv = kv0 + kv1;
      kv += __shfl_xor_sync(0xffffffffu, kv, 1);
      kv += __shfl_xor_sync(0xffffffffu, kv, 2);
      kv += __shfl_xor_sync(0xffffffffu, kv, 4);
      const float d = (sv[m][vl] - kv) * beta;
      float o0 = 0.f, o1 = 0.f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float4 k4 = *reinterpret_cast<const float4*>(&sk[m][(4 * part + c) * 4 + (part << 2)]);
        const float4 q4 = *reinterpret_cast<const float4*>(&sq[m][(4 * part + c) * 4 + (part << 2)]);
        float4 n;
        n.x = fmaf(d, k4.x, srow[c * 4 + 0]);
        n.y = fmaf(d, k4.y, srow[c * 4 + 1]);
        n.z = fmaf(d, k4.z, srow[c * 4 + 2]);
        n.w = fmaf(d, k4.w, srow[c * 4 + 3]);
        o0 = fmaf(n.x, q4.x, o0);
        o1 = fmaf(n.y, q4.y, o1);
        o0 = fmaf(n.z, q4.z, o0);
        o1 = fmaf(n.w, q4.w, o1);
        srow[c * 4 + 0] = n.x; srow[c * 4 + 1] = n.y; srow[c * 4 + 2] = n.z; srow[c * 4 + 3] = n.w;
      }
      float o = o0 + o1;
      o += __shfl_xor_sync(0xffffffffu, o, 1);
      o += __shfl_xor_sync(0xffffffffu, o, 2);
      o += __shfl_xor_sync(0xffffffffu, o, 4);
      if (part == 0) so[m][vl] = o;
    }
    __syncthreads();
    for (int idx = t; idx < tn * 32; idx += 256) {
      const int m = idx >> 5, d = idx & 31;
      o_out[(size_t)(m0 + m) * 4096 + h * 128 + vs * 32 + d] = so[m][d];
    }
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    float4 n;
    n.x = srow[c * 4 + 0]; n.y = srow[c * 4 + 1]; n.z = srow[c * 4 + 2]; n.w = srow[c * 4 + 3];
    *reinterpret_cast<float4*>(Sh + (4 * part + c) * 512 + vi * 4) = n;
  }
}

// ───────────────────────────── Phase 2B-3B: INT8 텐서코어(mma.m16n8k32.s8) 경로 ─────────────────────────────
// 활성: 토큰별 동적 INT8. q = rint(x·127/amax), sx = amax/127, sq = Σq(정수, f32 정확). 32-k 그룹 안에서 바이트를
// 교차 배치한다(바이트 8t+i = k 4t+i, 8t+4+i = k 16+4t+i, i<4) → mma B 프래그먼트(b0 = k 4t.., b1 = k 16+4t..)가 LDS.64 한 번.
// 가중치: FITQ q(0..255)를 s8 = q − C8 로 무손실 변환(C8 = floor(c) + OFF, SyAv t2/t2p5/t3만 OFF=2 → q−128, 나머지 OFF=0).
//   y[tok][n] = sx[tok]·unit·s_row[n]·( Σ_k s8w·qx + (OFF − FRAC)·sq[tok] )   (s32 누산은 정확 → 절단 편향 플러시 불필요)
// f32 [rows][K] → s8(교차 배치) + sx + sq. grid = rows, block = 256. K는 128의 배수, ≤ 8192.
extern "C" __global__ void __launch_bounds__(256)
pf_quant_i8(const float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ sx, float* __restrict__ sq, int K) {
  __shared__ float red[8];
  const size_t row = blockIdx.x;
  x += row * K;
  xq += row * K;
  const int t = threadIdx.x;
  float4 v[8];
  float am = 0.f;
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int i = t * 4 + it * 1024;
    v[it] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (i < K) v[it] = __ldg(reinterpret_cast<const float4*>(x + i));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v[it].x), fabsf(v[it].y)), fmaxf(fabsf(v[it].z), fabsf(v[it].w))));
  }
  am = q4c_warp_max(am);
  if ((t & 31) == 0) red[t >> 5] = am;
  __syncthreads();
  am = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) am = fmaxf(am, red[w]);
  __syncthreads();
  const float inv = am > 0.f ? 127.0f / am : 0.f;
  int s = 0;
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int i = t * 4 + it * 1024;
    if (i < K) {
      const int a = __float2int_rn(v[it].x * inv), b = __float2int_rn(v[it].y * inv);
      const int c = __float2int_rn(v[it].z * inv), d = __float2int_rn(v[it].w * inv);
      s += a + b + c + d;
      const uint32_t wv = (uint32_t)(a & 255) | ((uint32_t)(b & 255) << 8) | ((uint32_t)(c & 255) << 16) | ((uint32_t)(d & 255) << 24);
      *reinterpret_cast<uint32_t*>(xq + (i & ~31) + pf_i8_pos(i & 31)) = wv;
    }
  }
  const float tot = q4c_block_sum<256>((float)s, red);
  if (t == 0) { sx[row] = am / 127.0f; sq[row] = tot; }
}

#define PF_KC8 128    // 청크당 k 바이트(= k32 스텝 4개)
#define PF_RA8 (PF_TB * PF_KC8)  // 활성 스테이지 바이트(64행 × 128 B, 16 B 조각 XOR 스위즐)
template <int KIND> struct PfI8Cfg {
#ifndef PF_I8_NST
#define PF_I8_NST 2
#endif
  static constexpr int NST = (KIND == PF_KIND_P8) ? 2 : PF_I8_NST;  // 파이프라인 단수
  static constexpr int RW = (KIND == PF_KIND_P8) ? 2048 : 1536;  // 워프당 가중치 스테이지 바이트(P8 16행×128 B, FITQ 8타일×W워드)
};
__device__ __forceinline__ void pf_cpa16(void* sdst, const void* gsrc) {
  const uint32_t sa = (uint32_t)__cvta_generic_to_shared(sdst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(gsrc));
}
__device__ __forceinline__ void pf_cpa4(void* sdst, const void* gsrc) {
  const uint32_t sa = (uint32_t)__cvta_generic_to_shared(sdst);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(sa), "l"(gsrc));
}

// 워프 1개 = 16행 타일 RT개(32행이면 RT=2) × nnt·8 토큰. 토큰 행 x 타일(s8)과 워프 가중치(FITQ 타일 원본 / P8 행)를 함께 cp.async NST단으로
// smem에 올리고 가중치는 smem에서 s8로 디코드한다(전역 지연이 청크 2개 앞서 숨겨짐). B(활성) 프래그먼트 LDS 한 번을 RT개 mma가 공유한다.
// rowtile0 = 워프의 첫 16행 타일(연속 RT개). sA/sW는 호출 커널이 NST단 크기(sW는 4워프×RT×RW)로 잡는다.
template <int KIND, int RT>
__device__ __forceinline__ void pf_warp_gemm_i8(const void* __restrict__ wptr, int rowtile0, int K,
                                                const int8_t* __restrict__ xq, const int* xrow_s, uint8_t* sA,
                                                uint8_t* sW, int (&acc)[RT][PF_NT][4], int nnt) {
  constexpr int NST = PfI8Cfg<KIND>::NST, RW = PfI8Cfg<KIND>::RW;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int nchunk = K / PF_KC8;
  uint8_t* sWw = sW + warp * (RW * RT);
  const uint8_t* wbytes;
  int wstride = 0;  // FITQ: 청크당 바이트, P8: 행 길이
  size_t rtstep;    // 다음 16행 타일까지 바이트
  if constexpr (KIND < PF_KIND_P8) {
    wstride = 8 * PfTier<KIND>::W * 4;
    rtstep = (size_t)(K >> 4) * PfTier<KIND>::W * 4;
    wbytes = reinterpret_cast<const uint8_t*>(wptr) + (size_t)rowtile0 * rtstep;
  } else {
    wstride = K;
    rtstep = (size_t)16 * K;
    wbytes = reinterpret_cast<const uint8_t*>(wptr) + (size_t)rowtile0 * rtstep;
  }
  const bool al16 = ((reinterpret_cast<uintptr_t>(wbytes) | (uintptr_t)wstride | (uintptr_t)rtstep) & 15) == 0;
  auto issue = [&](int c, int stage) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + 128 * i, r = idx >> 3, p = idx & 7;
      pf_cpa16(sA + stage * PF_RA8 + r * PF_KC8 + ((p ^ (2 * (r & 3))) << 4), xq + (size_t)xrow_s[r] * K + c * PF_KC8 + p * 16);
    }
#pragma unroll
    for (int rr = 0; rr < RT; ++rr) {
      uint8_t* dst = sWw + stage * (4 * RW * RT) + rr * RW;
      const uint8_t* wb = wbytes + (size_t)rr * rtstep;
      if constexpr (KIND < PF_KIND_P8) {
        const uint8_t* src = wb + (size_t)c * wstride;
        if (al16) {
          for (int i = lane; i < wstride / 16; i += 32) pf_cpa16(dst + i * 16, src + i * 16);
        } else {
          for (int i = lane; i < wstride / 4; i += 32) pf_cpa4(dst + i * 4, src + i * 4);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int idx = lane + 32 * i, r = idx >> 3, p = idx & 7;
          const uint8_t* src = wb + (size_t)r * K + c * PF_KC8 + p * 16;
          uint8_t* d = dst + r * PF_KC8 + ((p ^ (r & 7)) << 4);
          if (al16) pf_cpa16(d, src);
          else { pf_cpa4(d, src); pf_cpa4(d + 4, src + 4); pf_cpa4(d + 8, src + 8); pf_cpa4(d + 12, src + 12); }
        }
      }
    }
  };
#pragma unroll
  for (int st = 0; st < NST - 1; ++st) {
    if (st < nchunk) issue(st, st);
    asm volatile("cp.async.commit_group;\n");
  }
  PfStep sa, sb;
  if constexpr (KIND < PF_KIND_P8) { sa = pf_make_step<KIND>(lane); sb = pf_make_step<KIND>(lane + 32); }
  for (int c = 0; c < nchunk; ++c) {
    if constexpr (NST == 3) asm volatile("cp.async.wait_group 1;\n");
    else asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();
    if (c + NST - 1 < nchunk) issue(c + NST - 1, (c + NST - 1) % NST);
    asm volatile("cp.async.commit_group;\n");
    const int stg = c % NST;
    const uint8_t* sb_ = sA + stg * PF_RA8;
    const uint8_t* sw_ = sWw + stg * (4 * RW * RT);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      uint32_t a0[RT], a1[RT], a2[RT], a3[RT];
#pragma unroll
      for (int rr = 0; rr < RT; ++rr) {
        const uint8_t* swr = sw_ + rr * RW;
        if constexpr (KIND < PF_KIND_P8) {
          typedef PfTier<KIND> TR;
          const uint32_t* tile = reinterpret_cast<const uint32_t*>(swr) + (2 * s) * TR::W;
          a0[rr] = pf_s8<KIND>(pf_decode_step_s<KIND>(tile, sa));
          a1[rr] = pf_s8<KIND>(pf_decode_step_s<KIND>(tile, sb));
          a2[rr] = pf_s8<KIND>(pf_decode_step_s<KIND>(tile + TR::W, sa));
          a3[rr] = pf_s8<KIND>(pf_decode_step_s<KIND>(tile + TR::W, sb));
        } else {
          const int pa = (2 * s) ^ g, pb = (2 * s + 1) ^ g;  // 행 g, g+8 모두 (r & 7) = g
          a0[rr] = *reinterpret_cast<const uint32_t*>(swr + g * PF_KC8 + (pa << 4) + 4 * t) ^ 0x80808080u;
          a1[rr] = *reinterpret_cast<const uint32_t*>(swr + (g + 8) * PF_KC8 + (pa << 4) + 4 * t) ^ 0x80808080u;
          a2[rr] = *reinterpret_cast<const uint32_t*>(swr + g * PF_KC8 + (pb << 4) + 4 * t) ^ 0x80808080u;
          a3[rr] = *reinterpret_cast<const uint32_t*>(swr + (g + 8) * PF_KC8 + (pb << 4) + 4 * t) ^ 0x80808080u;
        }
      }
#pragma unroll
      for (int nt = 0; nt < PF_NT; ++nt) {
        if (nt < nnt) {
          const int r = nt * 8 + g, p = (2 * s + (t >> 1)) ^ (2 * (r & 3));
          const uint2 b = *reinterpret_cast<const uint2*>(sb_ + r * PF_KC8 + (p << 4) + 8 * (t & 1));
#pragma unroll
          for (int rr = 0; rr < RT; ++rr) pf_mma_s8(acc[rr][nt], a0[rr], a1[rr], a2[rr], a3[rr], b.x, b.y);
        }
      }
    }
  }
  asm volatile("cp.async.wait_group 0;\n");
}

// y[out_s[i]·N + 행] = sx[xrow]·unit·s_row[행]·(acc + corr·sq[xrow]).
template <int KIND, int RT>
__device__ __forceinline__ void pf_store_i8(const int (&acc)[RT][PF_NT][4], int rowtile0, int N, float* __restrict__ y,
                                            const int* xrow_s, const int* out_s, int cnt, const float* __restrict__ sx,
                                            const float* __restrict__ sq, const __half* __restrict__ s_row, float unit) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const float corr = pf_i8_corr<KIND>();
  const int nnt = (cnt + 7) >> 3;
#pragma unroll
  for (int rr = 0; rr < RT; ++rr) {
    const int ra = (rowtile0 + rr) * 16 + g, rb = ra + 8;
    const float sa = unit * __half2float(__ldg(s_row + ra)), sb = unit * __half2float(__ldg(s_row + rb));
#pragma unroll
    for (int nt = 0; nt < PF_NT; ++nt) {
      if (nt < nnt) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int i = nt * 8 + 2 * t + c;
          if (i < cnt) {
            const int xr = xrow_s[i];
            const float xs = __ldg(sx + xr);
            const float cq = (corr != 0.f) ? corr * __ldg(sq + xr) : 0.f;
            const size_t o = (size_t)out_s[i] * N;
            y[o + ra] = ((float)acc[rr][nt][c] + cq) * (xs * sa);
            y[o + rb] = ((float)acc[rr][nt][2 + c] + cq) * (xs * sb);
          }
        }
      }
    }
  }
}

// MoE 에필로그. RT=2(CTA 128행)는 결과 타일을 smem(sOut[토큰][행+4])에 옮겨 토큰 행당 512 B를 float4로 병합 기록한다
// (행 g가 8개씩만 연속인 4 B 분산 기록은 STG 수가 16배이고 DRAM 기록 효율도 낮다). sOut은 사용을 마친 sA/sW 영역을 재사용한다.
// tsx[i] = 토큰 스케일, tcq[i] = Σq(여기서 corr 곱). RT=1은 기존 직접 기록.
template <int KIND, int RT>
__device__ __forceinline__ void pf_moe_epi(const int (&acc)[RT][PF_NT][4], int rowtile0, int N, float* __restrict__ y,
                                           const int* xrow_s, const int* out_s, int cnt, const float* __restrict__ sx,
                                           const float* __restrict__ sq, const __half* __restrict__ s_row, float unit,
                                           float* sOut, const float* tsx, const float* tcq) {
  if constexpr (RT != 2) {
    pf_store_i8<KIND, RT>(acc, rowtile0, N, y, xrow_s, out_s, cnt, sx, sq, s_row, unit);
  } else {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    constexpr int RS = 132;
    const float corr = pf_i8_corr<KIND>();
    __syncthreads();  // 모든 워프의 mma(sA/sW 읽기)가 끝난 뒤 sOut을 덮어쓴다
    const int nnt = (cnt + 7) >> 3;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int rl = warp * 32 + rr * 16 + g;  // CTA 안 행
      const float sa = unit * __half2float(__ldg(s_row + (rowtile0 + rr) * 16 + g));
      const float sb = unit * __half2float(__ldg(s_row + (rowtile0 + rr) * 16 + g + 8));
#pragma unroll
      for (int nt = 0; nt < PF_NT; ++nt) {
        if (nt < nnt) {
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            const int i = nt * 8 + 2 * t + c;
            const float xs = tsx[i], cq = corr * tcq[i];
            sOut[i * RS + rl] = ((float)acc[rr][nt][c] + cq) * (xs * sa);
            sOut[i * RS + rl + 8] = ((float)acc[rr][nt][2 + c] + cq) * (xs * sb);
          }
        }
      }
    }
    __syncthreads();
    const int row0 = (rowtile0 - warp * 2) * 16;  // CTA 첫 행
    for (int i = warp; i < cnt; i += 4) {
      const float4 v = *reinterpret_cast<const float4*>(&sOut[i * RS + lane * 4]);
      *reinterpret_cast<float4*>(y + (size_t)out_s[i] * N + row0 + lane * 4) = v;
    }
  }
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

// MoE 그룹 INT8 GEMM(pf_gemm_moe2와 같은 작업 목록·행 규약). 워프당 16행 타일 RT개 → CTA = 64·RT행.
// grid = (N/(64·RT), 최대 작업 수), block = 128. RT=2는 B 프래그먼트·활성 타일 L2 재읽기를 절반으로 줄인다.
#define PF_MOE_I8(NAME, RT, MINB)                                                                                    \
  extern "C" __global__ void __launch_bounds__(128, MINB) NAME(                                                      \
      const int8_t* __restrict__ xq, const float* __restrict__ sx, const float* __restrict__ sq,                     \
      const uint64_t* __restrict__ tb_streams, const uint64_t* __restrict__ tb_srow,                                 \
      const uint32_t* __restrict__ tb_tier, const float* __restrict__ tb_unit, const int4* __restrict__ wl,          \
      const int* __restrict__ nwl, const int* __restrict__ sorted_slot, float* __restrict__ y, int N, int K,         \
      int gu_mode) {                                                                                                 \
    __shared__ int xrow_s[PF_TB];                                                                                    \
    __shared__ int out_s[PF_TB];                                                                                     \
    __shared__ float tsx[PF_TB], tcq[PF_TB];                                                                         \
    __shared__ __align__(16) uint8_t smem[PF_I8_NST * PF_RA8 + PF_I8_NST * 4 * RT * 1536];                           \
    uint8_t* sA = smem;                                                                                              \
    uint8_t* sW = smem + PF_I8_NST * PF_RA8;                                                                         \
    const int w = blockIdx.y;                                                                                        \
    if (w >= *nwl) return;                                                                                           \
    const int4 it = wl[w];                                                                                           \
    const int e = it.x, cnt = it.z;                                                                                  \
    for (int i = threadIdx.x; i < PF_TB; i += 128) {                                                                 \
      const int slot = sorted_slot[it.y + min(i, cnt - 1)];                                                          \
      const int xr = gu_mode ? (slot >> 3) : slot;                                                                   \
      xrow_s[i] = xr;                                                                                                \
      out_s[i] = slot;                                                                                               \
      tsx[i] = __ldg(sx + xr);                                                                                       \
      tcq[i] = __ldg(sq + xr);                                                                                       \
    }                                                                                                                \
    __syncthreads();                                                                                                 \
    const int rowtile = (blockIdx.x * 4 + (threadIdx.x >> 5)) * RT;                                                  \
    const int nnt = (cnt + 7) >> 3;                                                                                  \
    int acc[RT][PF_NT][4];                                                                                           \
    _Pragma("unroll") for (int r = 0; r < RT; ++r)                                                                   \
    _Pragma("unroll") for (int a = 0; a < PF_NT; ++a) { acc[r][a][0] = acc[r][a][1] = acc[r][a][2] = acc[r][a][3] = 0; } \
    const void* wp = reinterpret_cast<const void*>(tb_streams[e]);                                                   \
    const __half* sr = reinterpret_cast<const __half*>(tb_srow[e]);                                                  \
    const float unit = tb_unit[e];                                                                                   \
    switch (tb_tier[e]) {                                                                                            \
      PF_MOEI8_CASE(0, RT) PF_MOEI8_CASE(1, RT) PF_MOEI8_CASE(2, RT) PF_MOEI8_CASE(3, RT) PF_MOEI8_CASE(4, RT)       \
      PF_MOEI8_CASE(5, RT)                                                                                           \
      default:                                                                                                       \
        pf_warp_gemm_i8<6, RT>(wp, rowtile, K, xq, xrow_s, sA, sW, acc, nnt);                                        \
        pf_moe_epi<6, RT>(acc, rowtile, N, y, xrow_s, out_s, cnt, sx, sq, sr, unit, reinterpret_cast<float*>(smem), tsx, tcq); \
        break;                                                                                                       \
    }                                                                                                                \
  }
#define PF_MOEI8_CASE(T, RT)                                                       \
  case T:                                                                          \
    pf_warp_gemm_i8<T, RT>(wp, rowtile, K, xq, xrow_s, sA, sW, acc, nnt);          \
    pf_moe_epi<T, RT>(acc, rowtile, N, y, xrow_s, out_s, cnt, sx, sq, sr, unit, reinterpret_cast<float*>(smem), tsx, tcq); \
    break;
// MoE FP16 에필로그(RT=2 전용): y_gu / y_dn DRAM 트래픽을 절반(384→192 MiB/층)으로 줄인다.
template <int KIND>
__device__ __forceinline__ void pf_moe_epi_f16(const int (&acc)[2][PF_NT][4], int rowtile0, int N, __half* __restrict__ y,
                                               const int* out_s, int cnt, const __half* __restrict__ s_row, float unit,
                                               float* sOut, const float* tsx, const float* tcq) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  constexpr int RS = 132;
  const float corr = pf_i8_corr<KIND>();
  __syncthreads();
  const int nnt = (cnt + 7) >> 3;
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int rl = warp * 32 + rr * 16 + g;
    const float sa = unit * __half2float(__ldg(s_row + (rowtile0 + rr) * 16 + g));
    const float sb = unit * __half2float(__ldg(s_row + (rowtile0 + rr) * 16 + g + 8));
#pragma unroll
    for (int nt = 0; nt < PF_NT; ++nt) {
      if (nt < nnt) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int i = nt * 8 + 2 * t + c;
          const float xs = tsx[i], cq = corr * tcq[i];
          sOut[i * RS + rl] = ((float)acc[rr][nt][c] + cq) * (xs * sa);
          sOut[i * RS + rl + 8] = ((float)acc[rr][nt][2 + c] + cq) * (xs * sb);
        }
      }
    }
  }
  __syncthreads();
  const int row0 = (rowtile0 - warp * 2) * 16;
  for (int i = warp; i < cnt; i += 4) {
    const float4 v = *reinterpret_cast<const float4*>(&sOut[i * RS + lane * 4]);
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h0);
    u.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(y + (size_t)out_s[i] * N + row0 + lane * 4) = u;
  }
}

// MoE 그룹 INT8 GEMM (RT=2, FP16 직출력 버전: y_gu/y_dn 트래픽 50% 절감).
extern "C" __global__ void __launch_bounds__(128, 1) pf_gemm_moe_i8r2_f16(
    const int8_t* __restrict__ xq, const float* __restrict__ sx, const float* __restrict__ sq,
    const uint64_t* __restrict__ tb_streams, const uint64_t* __restrict__ tb_srow,
    const uint32_t* __restrict__ tb_tier, const float* __restrict__ tb_unit, const int4* __restrict__ wl,
    const int* __restrict__ nwl, const int* __restrict__ sorted_slot, __half* __restrict__ y, int N, int K,
    int gu_mode) {
  __shared__ int xrow_s[PF_TB];
  __shared__ int out_s[PF_TB];
  __shared__ float tsx[PF_TB], tcq[PF_TB];
  __shared__ __align__(16) uint8_t smem[PF_I8_NST * PF_RA8 + PF_I8_NST * 4 * 2 * 1536];
  uint8_t* sA = smem;
  uint8_t* sW = smem + PF_I8_NST * PF_RA8;
  const int w = blockIdx.y;
  if (w >= *nwl) return;
  const int4 it = wl[w];
  const int e = it.x, cnt = it.z;
  for (int i = threadIdx.x; i < PF_TB; i += 128) {
    const int slot = sorted_slot[it.y + min(i, cnt - 1)];
    const int xr = gu_mode ? (slot >> 3) : slot;
    xrow_s[i] = xr;
    out_s[i] = slot;
    tsx[i] = __ldg(sx + xr);
    tcq[i] = __ldg(sq + xr);
  }
  __syncthreads();
  const int rowtile = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
  const int nnt = (cnt + 7) >> 3;
  int acc[2][PF_NT][4];
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int a = 0; a < PF_NT; ++a) { acc[r][a][0] = acc[r][a][1] = acc[r][a][2] = acc[r][a][3] = 0; }
  const void* wp = reinterpret_cast<const void*>(tb_streams[e]);
  const __half* sr = reinterpret_cast<const __half*>(tb_srow[e]);
  const float unit = tb_unit[e];
#define PF_MOEI8_F16_CASE(T)                                                                                       \
  case T:                                                                                                          \
    pf_warp_gemm_i8<T, 2>(wp, rowtile, K, xq, xrow_s, sA, sW, acc, nnt);                                           \
    pf_moe_epi_f16<T>(acc, rowtile, N, y, out_s, cnt, sr, unit, reinterpret_cast<float*>(smem), tsx, tcq);         \
    break;
  switch (tb_tier[e]) {
    PF_MOEI8_F16_CASE(0) PF_MOEI8_F16_CASE(1) PF_MOEI8_F16_CASE(2) PF_MOEI8_F16_CASE(3) PF_MOEI8_F16_CASE(4)
    PF_MOEI8_F16_CASE(5)
    default:
      pf_warp_gemm_i8<6, 2>(wp, rowtile, K, xq, xrow_s, sA, sW, acc, nnt);
      pf_moe_epi_f16<6>(acc, rowtile, N, y, out_s, cnt, sr, unit, reinterpret_cast<float*>(smem), tsx, tcq);
      break;
  }
#undef PF_MOEI8_F16_CASE
}

PF_MOE_I8(pf_gemm_moe_i8, 1, 1)
PF_MOE_I8(pf_gemm_moe_i8r2, 2, 1)
#undef PF_MOEI8_CASE


// ───────────────────────────── 어텐션 v2: QKᵀ·PV 모두 텐서코어(GQA 8헤드, 청크당 배리어 1회) ─────────────────────────────
// 블록 = (KV 헤드 kh, 쿼리 행), 워프 4개. 키 64개 청크마다:
//  1) 워프 w가 키 16개(n8 타일 2개)의 QKᵀ: A 행 0-7 = q_hi(헤드 8개), 행 8-15 = q_lo → c0+c2 = q·k(22비트 정밀), mma 수 절반.
//  2) 점수(×1/16)를 smem(이중 버퍼)에 쓰고 배리어 1회.
//  3) 모든 워프가 헤드 g의 64점수로 같은 online softmax(m, α, p)를 계산 — 레인(g,t)은 키 {2t,2t+1,2t+8,2t+9}+16ks만 맡아
//     PV A 프래그먼트(a0/a2 = p_hi, a1/a3 = p_lo 잔차 → 행 g+8 출력을 행 g에 더함)를 셔플 없이 만든다.
//  4) PV: 워프 w = 차원 64개(n8 타일 8개, 열 n = g ↔ 차원 w·64 + 8g + nt) — V는 키별 LDG.128 한 번 + __byte_perm.
// 워프마다 소유 차원이 달라 워프 간 결합이 필요 없다. 슬롯 → 토큰 규약은 pf_attn_tc와 동일. grid = (2, M), block = 128.
#ifndef PF_ATTN2_MINB
#define PF_ATTN2_MINB 1  // 3 이상은 스필·역효과(실측)
#endif
extern "C" __global__ void __launch_bounds__(128, PF_ATTN2_MINB)
pf_attn_tc2(const float* __restrict__ q_in, const float* __restrict__ g_in, const __half* __restrict__ kq,
            const __half* __restrict__ vq, const int* __restrict__ meta, const int* __restrict__ sel,
            float* __restrict__ out) {
  __shared__ int sTk[2112];  // nk ≤ 2051 → 64 배수 올림
  __shared__ float sS[2][8][68];
  const int kh = blockIdx.x, row = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int p = meta[0] + row;
  const int n_kv = p + 1;
  const bool sparse = n_kv > 2051;
  const int nb4 = ((p + 1) >> 2) << 2;
  const int nk = sparse ? (2048 + (n_kv - nb4)) : n_kv;
  q_in += (size_t)row * 4096 + (size_t)(kh * 8) * 256;
  g_in += (size_t)row * 4096 + (size_t)(kh * 8) * 256;
  out += (size_t)row * 4096 + (size_t)(kh * 8) * 256;
  sel += (size_t)row * 512;
  const int nkp = (nk + 63) & ~63;
  for (int j = tid; j < nkp; j += 128) {
    int tk = 0;
    if (j < nk) tk = sparse ? ((j < 2048) ? (__ldg(sel + (j >> 2)) << 2) + (j & 3) : nb4 + (j - 2048)) : j;
    sTk[j] = tk;
  }
  uint32_t qh0[16], qh2[16], ql0[16], ql2[16];
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(q_in + g * 256 + s * 16 + 4 * t));
    const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    const __half2 la = __floats2half2_rn(v.x - fa.x, v.y - fa.y), lb = __floats2half2_rn(v.z - fb.x, v.w - fb.y);
    qh0[s] = *reinterpret_cast<const uint32_t*>(&a);
    qh2[s] = *reinterpret_cast<const uint32_t*>(&b);
    ql0[s] = *reinterpret_cast<const uint32_t*>(&la);
    ql2[s] = *reinterpret_cast<const uint32_t*>(&lb);
  }
  __syncthreads();
  float acc[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
  float m_run = -1e30f, lsum = 0.f;
  const int dbase = warp * 64 + 8 * g;  // V LDG.128: 차원 dbase..dbase+7
  int buf = 0;
  for (int c0 = 0; c0 < nk; c0 += 64, buf ^= 1) {
    // 1) QKᵀ(워프 키 16개)
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int kl = warp * 16 + nt * 8;
      float sc[4] = {0.f, 0.f, 0.f, 0.f};
      const __half* kr = kq + ((size_t)sTk[c0 + kl + g] * 2 + kh) * 256 + 4 * t;
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        const uint2 b = __ldg(reinterpret_cast<const uint2*>(kr + s * 16));
        pf_mma16(sc, qh0[s], ql0[s], qh2[s], ql2[s], b.x, b.y);
      }
      const int k0 = kl + 2 * t;
      sS[buf][g][k0] = (c0 + k0 < nk) ? (sc[0] + sc[2]) * 0.0625f : -INFINITY;
      sS[buf][g][k0 + 1] = (c0 + k0 + 1 < nk) ? (sc[1] + sc[3]) * 0.0625f : -INFINITY;
    }
    __syncthreads();
    // 3) online softmax(헤드 g, 레인 t 담당 키 16개)
    float sv[4][4];
    float mx = -INFINITY;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const float2 x0 = *reinterpret_cast<const float2*>(&sS[buf][g][ks * 16 + 2 * t]);
      const float2 x1 = *reinterpret_cast<const float2*>(&sS[buf][g][ks * 16 + 2 * t + 8]);
      sv[ks][0] = x0.x; sv[ks][1] = x0.y; sv[ks][2] = x1.x; sv[ks][3] = x1.y;
      mx = fmaxf(mx, fmaxf(fmaxf(x0.x, x0.y), fmaxf(x1.x, x1.y)));
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const float m_new = fmaxf(m_run, mx);
    const float al = expf(m_run - m_new);
    m_run = m_new;
    lsum *= al;
    uint32_t pa[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      float pv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) { pv[i] = expf(sv[ks][i] - m_new); lsum += pv[i]; }
      const __half2 h0 = __floats2half2_rn(pv[0], pv[1]), h2 = __floats2half2_rn(pv[2], pv[3]);
      const float2 f0 = __half22float2(h0), f2 = __half22float2(h2);
      const __half2 l0 = __floats2half2_rn(pv[0] - f0.x, pv[1] - f0.y), l2 = __floats2half2_rn(pv[2] - f2.x, pv[3] - f2.y);
      pa[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
      pa[ks][1] = *reinterpret_cast<const uint32_t*>(&l0);
      pa[ks][2] = *reinterpret_cast<const uint32_t*>(&h2);
      pa[ks][3] = *reinterpret_cast<const uint32_t*>(&l2);
    }
    // 4) PV(워프 차원 64개)
    float part[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) { part[i][0] = part[i][1] = part[i][2] = part[i][3] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int kb = c0 + ks * 16 + 2 * t;
      const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(vq + ((size_t)sTk[kb] * 2 + kh) * 256 + dbase));
      const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(vq + ((size_t)sTk[kb + 1] * 2 + kh) * 256 + dbase));
      const uint4 v8 = __ldg(reinterpret_cast<const uint4*>(vq + ((size_t)sTk[kb + 8] * 2 + kh) * 256 + dbase));
      const uint4 v9 = __ldg(reinterpret_cast<const uint4*>(vq + ((size_t)sTk[kb + 9] * 2 + kh) * 256 + dbase));
      const uint32_t r0[4] = {v0.x, v0.y, v0.z, v0.w}, r1[4] = {v1.x, v1.y, v1.z, v1.w};
      const uint32_t r8[4] = {v8.x, v8.y, v8.z, v8.w}, r9[4] = {v9.x, v9.y, v9.z, v9.w};
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const uint32_t sl = (nt & 1) ? 0x7632u : 0x5410u;
        const uint32_t b0 = __byte_perm(r0[nt >> 1], r1[nt >> 1], sl);
        const uint32_t b1 = __byte_perm(r8[nt >> 1], r9[nt >> 1], sl);
        pf_mma16(part[nt], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0, b1);
      }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      acc[nt][0] = fmaf(acc[nt][0], al, part[nt][0] + part[nt][2]);
      acc[nt][1] = fmaf(acc[nt][1], al, part[nt][1] + part[nt][3]);
    }
  }
  lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
  lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
  const float inv = 1.0f / lsum;
  // 레인(g,t): 헤드 g, 차원 w·64 + 16t + i  (c0 → i = nt, c1 → i = 8 + nt)
  const int d0 = warp * 64 + 16 * t;
  float o[16];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) { o[nt] = acc[nt][0]; o[8 + nt] = acc[nt][1]; }
#pragma unroll
  for (int i = 0; i < 16; i += 4) {
    const float4 gv = __ldg(reinterpret_cast<const float4*>(g_in + g * 256 + d0 + i));
    float4 r;
    r.x = o[i] * inv * q4c_sigmoid(gv.x);
    r.y = o[i + 1] * inv * q4c_sigmoid(gv.y);
    r.z = o[i + 2] * inv * q4c_sigmoid(gv.z);
    r.w = o[i + 3] * inv * q4c_sigmoid(gv.w);
    *reinterpret_cast<float4*>(out + g * 256 + d0 + i) = r;
  }
}

// 2바이트 INT8 × 스케일 → __half2(uint32_t) 즉시 역양자화.
__device__ __forceinline__ uint32_t pf_i8x2_to_h2(uint16_t u, float sc) {
  const int8_t b0 = (int8_t)(u & 0xFFu);
  const int8_t b1 = (int8_t)((u >> 8) & 0xFFu);
  const __half2 h = __floats2half2_rn((float)b0 * sc, (float)b1 * sc);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// 4바이트 INT8 × 32차원 그룹 스케일 → __half2 2개(uint2) 즉시 역양자화.
__device__ __forceinline__ uint2 pf_i8x4_to_h2x2(uint32_t w, float sc) {
  const int8_t b0 = (int8_t)(w & 0xFFu);
  const int8_t b1 = (int8_t)((w >> 8) & 0xFFu);
  const int8_t b2 = (int8_t)((w >> 16) & 0xFFu);
  const int8_t b3 = (int8_t)((w >> 24) & 0xFFu);
  const __half2 h0 = __floats2half2_rn((float)b0 * sc, (float)b1 * sc);
  const __half2 h1 = __floats2half2_rn((float)b2 * sc, (float)b3 * sc);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

// V 8원소(단일 32차원 그룹 vg = warp*2 + (g>>2)) INT8 8B + 4B 스케일 → FP16 uint4.
__device__ __forceinline__ uint4 pf_load_v8_i8(const int8_t* __restrict__ vq, const __half* __restrict__ vs,
                                               size_t tk_h, int dbase, int vg) {
  const uint2 q = __ldg(reinterpret_cast<const uint2*>(vq + tk_h * 256 + dbase));
  const float s = __half2float(__ldg(vs + tk_h * 8 + vg));
  const uint2 a = pf_i8x4_to_h2x2(q.x, s);
  const uint2 b = pf_i8x4_to_h2x2(q.y, s);
  return make_uint4(a.x, a.y, b.x, b.y);
}

// 어텐션 v2(INT8 KV, 전치 m16n8k16): GQA 8헤드에 맞춰 QKᵀ = K[16×16]·Qᵀ[16×8], PV = Vᵀ[16×16]·Pᵀ[16×8]로 전치해
// 빈 행 0%로 mma 명령 수·레지스터를 모두 절반 감축(점유율 2→4 CTA/SM). INT8 KV(8비트) 대비 FP16 단일 정밀(11비트)로 충분.
// grid = (M, 2): KV 헤드 kh별로 M행 전체를 연속 스케줄링해 L2 캐시 공유율 2배 극대화. block = 128.
// FAR = true: 토큰 tk ≥ near_cap의 K/V를 Far Pinned RAM 가상 기저(kqf..vsf)에서 Zero-Copy 직독(FAR = false = 기존 커널).
template <bool FAR>
__device__ __forceinline__ void pf_attn_tc2_i8_body(const float* __restrict__ q_in, const float* __restrict__ g_in,
               const int8_t* __restrict__ kq, const __half* __restrict__ ks,
               const int8_t* __restrict__ vq, const __half* __restrict__ vs,
               const int* __restrict__ meta, const int* __restrict__ sel,
               float* __restrict__ out, const int8_t* kqf, const __half* ksf,
               const int8_t* vqf, const __half* vsf, int near_cap) {
  __shared__ int sTk[2112];
  __shared__ float sS[2][8][68];
  const int row = blockIdx.x, kh = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int p = meta[0] + row;
  const int n_kv = p + 1;
  const bool sparse = n_kv > 2051;
  const int nb4 = ((p + 1) >> 2) << 2;
  const int nk = sparse ? (2048 + (n_kv - nb4)) : n_kv;
  q_in += (size_t)row * 4096 + (size_t)(kh * 8) * 256;
  g_in += (size_t)row * 4096 + (size_t)(kh * 8) * 256;
  out += (size_t)row * 4096 + (size_t)(kh * 8) * 256;
  sel += (size_t)row * 512;
  const int nkp = (nk + 63) & ~63;
  for (int j = tid; j < nkp; j += 128) {
    int tk = 0;
    if (j < nk) tk = sparse ? ((j < 2048) ? (__ldg(sel + (j >> 2)) << 2) + (j & 3) : nb4 + (j - 2048)) : j;
    sTk[j] = tk;
  }
  // Bᵀ = Q[8 heads × 16 dims]: 레인(g,t)는 헤드 g의 차원 {2t,2t+1,2t+8,2t+9} + 16s 로드(단 32 레지스터)
  uint32_t qb0[16], qb1[16];
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const float2 v0 = __ldg(reinterpret_cast<const float2*>(q_in + g * 256 + s * 16 + 2 * t));
    const float2 v1 = __ldg(reinterpret_cast<const float2*>(q_in + g * 256 + s * 16 + 2 * t + 8));
    const __half2 h0 = __floats2half2_rn(v0.x, v0.y), h1 = __floats2half2_rn(v1.x, v1.y);
    qb0[s] = *reinterpret_cast<const uint32_t*>(&h0);
    qb1[s] = *reinterpret_cast<const uint32_t*>(&h1);
  }
  __syncthreads();
  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
  float m_run = -1e30f, lsum = 0.f;
  const int dbase = warp * 64 + 8 * g;
  const int vg = warp * 2 + (g >> 2);
  int buf = 0;
  for (int c0 = 0; c0 < nk; c0 += 64, buf ^= 1) {
    // 1) QKᵀ 전치: A = K[16 keys × 16 dims], Bᵀ = Q[8 heads × 16 dims] → 4B 코얼레싱 로드 + 셔플(LSU 명령 절반)
    const int k_lo = warp * 16 + g, k_hi = k_lo + 8;
    const bool f_lo = FAR && sTk[c0 + k_lo] >= near_cap, f_hi = FAR && sTk[c0 + k_hi] >= near_cap;
    const size_t tk_lo = (size_t)sTk[c0 + k_lo] * 2 + kh;
    const size_t tk_hi = (size_t)sTk[c0 + k_hi] * 2 + kh;
    const int8_t* kr_lo = (f_lo ? kqf : kq) + tk_lo * 256 + 4 * t;
    const int8_t* kr_hi = (f_hi ? kqf : kq) + tk_hi * 256 + 4 * t;
    const __half* ks_lo = (f_lo ? ksf : ks) + tk_lo * 8;
    const __half* ks_hi = (f_hi ? ksf : ks) + tk_hi * 8;
    const int src0 = (g << 2) | (t >> 1);
    const int src1 = (g << 2) | (2 + (t >> 1));
    const int hi16 = (t & 1) << 4;
    float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int g32 = 0; g32 < 8; ++g32) {
      const float slo = __half2float(__ldg(ks_lo + g32)), shi = __half2float(__ldg(ks_hi + g32));
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int s = 2 * g32 + sub;
        const int off = s * 16;
        const uint32_t wlo = __ldg(reinterpret_cast<const uint32_t*>(kr_lo + off));
        const uint32_t whi = __ldg(reinterpret_cast<const uint32_t*>(kr_hi + off));
        const uint16_t lo0 = (uint16_t)((__shfl_sync(0xffffffffu, wlo, src0) >> hi16) & 0xFFFFu);
        const uint16_t lo2 = (uint16_t)((__shfl_sync(0xffffffffu, wlo, src1) >> hi16) & 0xFFFFu);
        const uint16_t hi0 = (uint16_t)((__shfl_sync(0xffffffffu, whi, src0) >> hi16) & 0xFFFFu);
        const uint16_t hi2 = (uint16_t)((__shfl_sync(0xffffffffu, whi, src1) >> hi16) & 0xFFFFu);
        const uint32_t a0 = pf_i8x2_to_h2(lo0, slo);
        const uint32_t a2 = pf_i8x2_to_h2(lo2, slo);
        const uint32_t a1 = pf_i8x2_to_h2(hi0, shi);
        const uint32_t a3 = pf_i8x2_to_h2(hi2, shi);
        pf_mma16(sc, a0, a1, a2, a3, qb0[s], qb1[s]);
      }
    }
    const bool vlo = (c0 + k_lo < nk), vhi = (c0 + k_hi < nk);
    sS[buf][2 * t][k_lo]     = vlo ? sc[0] * 0.0625f : -INFINITY;
    sS[buf][2 * t + 1][k_lo] = vlo ? sc[1] * 0.0625f : -INFINITY;
    sS[buf][2 * t][k_hi]     = vhi ? sc[2] * 0.0625f : -INFINITY;
    sS[buf][2 * t + 1][k_hi] = vhi ? sc[3] * 0.0625f : -INFINITY;
    __syncthreads();
    // 2) online softmax(레인(g,t) = 헤드 g, 키 {2t,2t+1,2t+8,2t+9}+16ks → PV의 Bᵀ = P 프래그먼트 직생성)
    float sv[4][4];
    float mx = -INFINITY;
#pragma unroll
    for (int ks_i = 0; ks_i < 4; ++ks_i) {
      const float2 x0 = *reinterpret_cast<const float2*>(&sS[buf][g][ks_i * 16 + 2 * t]);
      const float2 x1 = *reinterpret_cast<const float2*>(&sS[buf][g][ks_i * 16 + 2 * t + 8]);
      sv[ks_i][0] = x0.x; sv[ks_i][1] = x0.y; sv[ks_i][2] = x1.x; sv[ks_i][3] = x1.y;
      mx = fmaxf(mx, fmaxf(fmaxf(x0.x, x0.y), fmaxf(x1.x, x1.y)));
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const float m_new = fmaxf(m_run, mx);
    const float al = expf(m_run - m_new);
    m_run = m_new;
    lsum *= al;
    uint32_t pb[4][2];
#pragma unroll
    for (int ks_i = 0; ks_i < 4; ++ks_i) {
      float pv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) { pv[i] = expf(sv[ks_i][i] - m_new); lsum += pv[i]; }
      const __half2 h0 = __floats2half2_rn(pv[0], pv[1]), h1 = __floats2half2_rn(pv[2], pv[3]);
      pb[ks_i][0] = *reinterpret_cast<const uint32_t*>(&h0);
      pb[ks_i][1] = *reinterpret_cast<const uint32_t*>(&h1);
    }
    // 3) PV 전치: A = Vᵀ[16 dims × 16 keys](4타일 = 64차원), Bᵀ = P[8 heads × 16 keys]
    float part[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { part[i][0] = part[i][1] = part[i][2] = part[i][3] = 0.f; }
#pragma unroll
    for (int ks_i = 0; ks_i < 4; ++ks_i) {
      const int kb = c0 + ks_i * 16 + 2 * t;
#define PF_FV(i) (FAR && sTk[i] >= near_cap)
      const uint4 v0 = pf_load_v8_i8(PF_FV(kb) ? vqf : vq, PF_FV(kb) ? vsf : vs, (size_t)sTk[kb] * 2 + kh, dbase, vg);
      const uint4 v1 = pf_load_v8_i8(PF_FV(kb + 1) ? vqf : vq, PF_FV(kb + 1) ? vsf : vs, (size_t)sTk[kb + 1] * 2 + kh, dbase, vg);
      const uint4 v8 = pf_load_v8_i8(PF_FV(kb + 8) ? vqf : vq, PF_FV(kb + 8) ? vsf : vs, (size_t)sTk[kb + 8] * 2 + kh, dbase, vg);
      const uint4 v9 = pf_load_v8_i8(PF_FV(kb + 9) ? vqf : vq, PF_FV(kb + 9) ? vsf : vs, (size_t)sTk[kb + 9] * 2 + kh, dbase, vg);
#undef PF_FV
      const uint32_t r0[4] = {v0.x, v0.y, v0.z, v0.w}, r1[4] = {v1.x, v1.y, v1.z, v1.w};
      const uint32_t r8[4] = {v8.x, v8.y, v8.z, v8.w}, r9[4] = {v9.x, v9.y, v9.z, v9.w};
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const uint32_t a0 = __byte_perm(r0[mt], r1[mt], 0x5410u);
        const uint32_t a1 = __byte_perm(r0[mt], r1[mt], 0x7632u);
        const uint32_t a2 = __byte_perm(r8[mt], r9[mt], 0x5410u);
        const uint32_t a3 = __byte_perm(r8[mt], r9[mt], 0x7632u);
        pf_mma16(part[mt], a0, a1, a2, a3, pb[ks_i][0], pb[ks_i][1]);
      }
    }
    // acc[mt]의 헤드 2t, 2t+1에 대응하는 al을 헤드 레인((2t)*4, (2t+1)*4)에서 가져온다.
    const float al0 = __shfl_sync(0xffffffffu, al, (2 * t) * 4);
    const float al1 = __shfl_sync(0xffffffffu, al, (2 * t + 1) * 4);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      acc[mt][0] = fmaf(acc[mt][0], al0, part[mt][0]);
      acc[mt][2] = fmaf(acc[mt][2], al0, part[mt][2]);
      acc[mt][1] = fmaf(acc[mt][1], al1, part[mt][1]);
      acc[mt][3] = fmaf(acc[mt][3], al1, part[mt][3]);
    }
  }
  lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
  lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
  const float inv_g = 1.0f / lsum;
  const float inv0 = __shfl_sync(0xffffffffu, inv_g, (2 * t) * 4);
  const float inv1 = __shfl_sync(0xffffffffu, inv_g, (2 * t + 1) * 4);
  // 레인(g,t): 헤드 2t와 2t+1의 연속 8차원 dbase..dbase+7을 STG.128 4회로 코얼레싱 저장.
  {
    const int h0 = 2 * t;
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(g_in + h0 * 256 + dbase));
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(g_in + h0 * 256 + dbase + 4));
    float4 o0, o1;
    o0.x = acc[0][0] * inv0 * q4c_sigmoid(g0.x);
    o0.y = acc[0][2] * inv0 * q4c_sigmoid(g0.y);
    o0.z = acc[1][0] * inv0 * q4c_sigmoid(g0.z);
    o0.w = acc[1][2] * inv0 * q4c_sigmoid(g0.w);
    o1.x = acc[2][0] * inv0 * q4c_sigmoid(g1.x);
    o1.y = acc[2][2] * inv0 * q4c_sigmoid(g1.y);
    o1.z = acc[3][0] * inv0 * q4c_sigmoid(g1.z);
    o1.w = acc[3][2] * inv0 * q4c_sigmoid(g1.w);
    *reinterpret_cast<float4*>(out + h0 * 256 + dbase) = o0;
    *reinterpret_cast<float4*>(out + h0 * 256 + dbase + 4) = o1;
  }
  {
    const int h1 = 2 * t + 1;
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(g_in + h1 * 256 + dbase));
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(g_in + h1 * 256 + dbase + 4));
    float4 o0, o1;
    o0.x = acc[0][1] * inv1 * q4c_sigmoid(g0.x);
    o0.y = acc[0][3] * inv1 * q4c_sigmoid(g0.y);
    o0.z = acc[1][1] * inv1 * q4c_sigmoid(g0.z);
    o0.w = acc[1][3] * inv1 * q4c_sigmoid(g0.w);
    o1.x = acc[2][1] * inv1 * q4c_sigmoid(g1.x);
    o1.y = acc[2][3] * inv1 * q4c_sigmoid(g1.y);
    o1.z = acc[3][1] * inv1 * q4c_sigmoid(g1.z);
    o1.w = acc[3][3] * inv1 * q4c_sigmoid(g1.w);
    *reinterpret_cast<float4*>(out + h1 * 256 + dbase) = o0;
    *reinterpret_cast<float4*>(out + h1 * 256 + dbase + 4) = o1;
  }
}

extern "C" __global__ void __launch_bounds__(128)
pf_attn_tc2_i8(const float* __restrict__ q_in, const float* __restrict__ g_in,
               const int8_t* __restrict__ kq, const __half* __restrict__ ks,
               const int8_t* __restrict__ vq, const __half* __restrict__ vs,
               const int* __restrict__ meta, const int* __restrict__ sel,
               float* __restrict__ out) {
  pf_attn_tc2_i8_body<false>(q_in, g_in, kq, ks, vq, vs, meta, sel, out, nullptr, nullptr, nullptr, nullptr, 0);
}

// C4-P2.5A Far Pinned RAM KV 청크 프리필 어텐션: 토큰 tk < near_cap → VRAM, tk ≥ near_cap → Far 가상 기저 직독.
extern "C" __global__ void __launch_bounds__(128)
pf_attn_tc2_i8_far(const float* __restrict__ q_in, const float* __restrict__ g_in,
                   const int8_t* __restrict__ kq, const __half* __restrict__ ks,
                   const int8_t* __restrict__ vq, const __half* __restrict__ vs,
                   const int* __restrict__ meta, const int* __restrict__ sel,
                   float* __restrict__ out, const int8_t* kqf, const __half* ksf,
                   const int8_t* vqf, const __half* vsf, int near_cap) {
  pf_attn_tc2_i8_body<true>(q_in, g_in, kq, ks, vq, vs, meta, sel, out, kqf, ksf, vqf, vsf, near_cap);
}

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

// INT8 에필로그 4원소: (acc + corr·sq[m])·sx[m]·unit·s_row[n..n+3] (pf_store_i8과 같은 연산 순서).
__device__ __forceinline__ float4 pf_epi4(int4 a, const float* __restrict__ sx, const float* __restrict__ sq,
                                          const __half* __restrict__ sr, float unit, float corr, size_t m, int n) {
  const float cq = corr * __ldg(sq + m), xs = __ldg(sx + m);
  const uint2 s2 = __ldg(reinterpret_cast<const uint2*>(sr + n));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s2.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s2.y));
  float4 o;
  o.x = ((float)a.x + cq) * (xs * (unit * f0.x));
  o.y = ((float)a.y + cq) * (xs * (unit * f0.y));
  o.z = ((float)a.z + cq) * (xs * (unit * f1.x));
  o.w = ((float)a.w + cq) * (xs * (unit * f1.y));
  return o;
}

// 제자리 s32 → f32: y[m][n] = (acc + corr·sq[m])·sx[m]·unit·s_row[n]. grid = (ceil(N/1024), M), block = 256. N은 4의 배수.
extern "C" __global__ void __launch_bounds__(256)
pf_epi_i8(float* __restrict__ y, const float* __restrict__ sx, const float* __restrict__ sq, const __half* __restrict__ sr,
          float unit, float corr, int N) {
  const int n = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (n >= N) return;
  const size_t m = blockIdx.y;
  float* p = y + m * N + n;
  *reinterpret_cast<float4*>(p) = pf_epi4(*reinterpret_cast<const int4*>(p), sx, sq, sr, unit, corr, m, n);
}

// split-K 부분합(s32 [splits][M][N]) 합산 + 에필로그 → y f32 [M][N]. grid = (ceil(N/1024), M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_epi_i8_sum(const int* __restrict__ c, int splits, float* __restrict__ y, const float* __restrict__ sx,
              const float* __restrict__ sq, const __half* __restrict__ sr, float unit, float corr, int N, int M) {
  const int n = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (n >= N) return;
  const size_t m = blockIdx.y;
  int4 a = make_int4(0, 0, 0, 0);
  for (int s = 0; s < splits; ++s) {
    const int4 v = __ldg(reinterpret_cast<const int4*>(c + ((size_t)s * M + m) * N + n));
    a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
  }
  *reinterpret_cast<float4*>(y + m * N + n) = pf_epi4(a, sx, sq, sr, unit, corr, m, n);
}

// 제자리 s32 → f32 + 출력 회전(qwen4_rht_out_f32와 같은 H128·부호·1/√128). grid = ceil(M·N/128/4), block = 128.
extern "C" __global__ void __launch_bounds__(128)
pf_rht_out_i8(float* __restrict__ y, const uint32_t* __restrict__ sign_bits, const float* __restrict__ sx,
              const float* __restrict__ sq, const __half* __restrict__ sr, float unit, float corr, int N, int M) {
  const int lane = threadIdx.x & 31, wid = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int nb = N >> 7;
  if (wid >= M * nb) return;
  const int row = wid / nb, blk = wid - row * nb;
  const int gi = blk * 128 + 4 * lane;
  float* p = y + (size_t)row * N + gi;
  const float4 v = pf_epi4(*reinterpret_cast<const int4*>(p), sx, sq, sr, unit, corr, row, gi);
  *reinterpret_cast<float4*>(p) = q4c_h128_out_w(v, __ldg(sign_bits + (gi >> 5)), gi, lane);
}

// qwen4_hc_mix_out_f32와 같은 계산이지만 gate_rot이 INT8 GEMM의 s32 누산(에필로그 미적용)이다 → 에필로그 패스 융합.
extern "C" __global__ void __launch_bounds__(1024)
pf_hc_mix_out_i8(const int* __restrict__ gate_acc, const uint32_t* __restrict__ osign, const float* __restrict__ sx,
                 const float* __restrict__ sq, const __half* __restrict__ sr, float unit, float corr,
                 const float* __restrict__ res, const float* __restrict__ inv, const uint16_t* __restrict__ hc_norm,
                 const uint32_t* __restrict__ rot_sign, float* __restrict__ blk_in,
                 float* __restrict__ xrot, float* __restrict__ tap) {
  // xn = res·inv[그룹]·(1 + hc_norm) 를 pf_hc_norm_rht_body와 같은 연산 순서로 재계산(비트 동일, xn f32 왕복 제거).
  __shared__ float sm[8192];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const size_t r = blockIdx.y;
  gate_acc += r * 8192;
  res += r * 8192;
  blk_in += r * 2048;
  if (xrot != nullptr) xrot += r * 2048;
  if (tap != nullptr) tap += r * 10240;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int c = warp + i * 32;
    float4 v = pf_epi4(*reinterpret_cast<const int4*>(gate_acc + c * 128 + lane * 4), sx, sq, sr, unit, corr, r, c * 128 + lane * 4);
    v = q4c_h128_out(v, osign, c * 128, lane);
    const int e = c * 128 + lane * 4;
    const float4 x = q4c_ld4(res + e);
    const float iv = __ldg(inv + r * 4 + (c >> 4));
    float4 n;
    n.x = x.x * iv * (1.0f + q4c_bf16(hc_norm, e));
    n.y = x.y * iv * (1.0f + q4c_bf16(hc_norm, e + 1));
    n.z = x.z * iv * (1.0f + q4c_bf16(hc_norm, e + 2));
    n.w = x.w * iv * (1.0f + q4c_bf16(hc_norm, e + 3));
    float4 o;
    o.x = q4c_sigmoid(v.x) * n.x;
    o.y = q4c_sigmoid(v.y) * n.y;
    o.z = q4c_sigmoid(v.z) * n.z;
    o.w = q4c_sigmoid(v.w) * n.w;
    *reinterpret_cast<float4*>(&sm[c * 128 + lane * 4]) = o;
  }
  __syncthreads();
  float a0, a1;
  {
    float a = sm[t];
    a += sm[2048 + t];
    a += sm[4096 + t];
    a += sm[6144 + t];
    a0 = a / 4.0f;
    float b = sm[t + 1024];
    b += sm[2048 + t + 1024];
    b += sm[4096 + t + 1024];
    b += sm[6144 + t + 1024];
    a1 = b / 4.0f;
  }
  blk_in[t] = a0;
  blk_in[t + 1024] = a1;
  if (tap != nullptr) {
    tap[t] = a0;
    tap[t + 1024] = a1;
  }
  if (rot_sign == nullptr) return;
  __syncthreads();
  sm[t] = a0;
  sm[t + 1024] = a1;
  __syncthreads();
  if (warp < 8) {
    float v[8];
    const int base = warp * 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = sm[base + i];
    q4c_sign_in8(v, rot_sign, base);
    q4c_wht_block<8>(v, warp, lane, sm + 2048, 1);
    const float sc = 1.0f / sqrtf(2048.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= sc;
    q4c_st8(xrot + base, v);
  }
}

// ───────────────────────────── Phase 2B-4: GDN chunkwise(WY) 점화식 ─────────────────────────────
// 게이트 델타 규칙 S_t = α_t S_{t−1} + β_t (v_t − α_t S_{t−1} k_t) k_tᵀ, o_t = S_t q_t (S = [v][k])를 64토큰 서브청크로 푼다.
// 서브청크 안에서 g_t = Σ_{s≤t} log α_s, γ_t = e^{g_t}, A[t][s] = β_t e^{g_t−g_s} (k_t·k_s) (s<t):
//   Ũ = (I+A)⁻¹ diag(β) V,  W = (I+A)⁻¹ diag(βγ) K                       (K1 pf_gdn_wy, 헤드×서브청크 병렬)
//   U = Ũ − W S₀ᵀ,  O = diag(γ) Q S₀ᵀ + tril(e^{g_t−g_s} Q Kᵀ) U,  S_C = γ_C S₀ + Uᵀ diag(e^{g_C−g_t}) K   (K2 pf_gdn_chunk, 서브청크 순차)
// 스크래치: ut/wt [32][MS][128], aqk [32][nch][64 s][64 t](= Aqkᵀ, s>t는 0), gl [32][MS] (MS = 청크 용량 행).
#define PF_WC 64
__device__ __forceinline__ uint32_t pf_tf32(float x) {
  uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ void pf_mma_tf32(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// K1. grid = (32 헤드, ceil(M/64)), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_gdn_wy(const float* __restrict__ cv, const float* __restrict__ ab_a, const float* __restrict__ ab_b,
          const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias, float* __restrict__ ut,
          float* __restrict__ wt, float* __restrict__ aqk, float* __restrict__ gl, int M, int MS) {
  __shared__ __align__(16) float sK[PF_WC * 36], sQ[PF_WC * 36];
  __shared__ __align__(16) float sAT[PF_WC][68];  // Aᵀ: sAT[s][t] = A[t][s]
  __shared__ float sg[PF_WC], sb[PF_WC];
  const int h = blockIdx.x, c = blockIdx.y, kh = h >> 1, tid = threadIdx.x;
  const int m0 = c * PF_WC, tn = min(PF_WC, M - m0);
  if (tid < PF_WC) {
    float lg = 0.f, bt = 0.f;
    if (tid < tn) {
      const float alog = q4c_bf16(a_log, h), dtb = q4c_bf16(dt_bias, h);
      const float sp_in = ab_a[(size_t)(m0 + tid) * 32 + h] + dtb;
      const float softplus = sp_in > 20.0f ? sp_in : log1pf(expf(sp_in));
      lg = -expf(alog) * softplus;
      bt = q4c_sigmoid(ab_b[(size_t)(m0 + tid) * 32 + h]);
    }
    sg[tid] = lg;
    sb[tid] = bt;
  }
  __syncthreads();
  if (tid == 0) {
    float a = 0.f;
    for (int i = 0; i < PF_WC; ++i) { a += sg[i]; sg[i] = a; }
  }
  // KKᵀ[t][s] = K_t·K_s 와 QKᵀ[t][s] = Q_t·K_s 를 TF32 텐서코어로(워프 w: 행 타일 w&3 × s 타일 4개(w>>2), k 32 조각 4개).
  const int lane = tid & 31, warp = tid >> 5, mg = lane >> 2, mt4 = lane & 3, mtile = warp & 3, nhalf = warp >> 2;
  float kk[4][4], kq[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) { kk[i][j] = 0.f; kq[i][j] = 0.f; }
  for (int ks = 0; ks < 4; ++ks) {
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = tid + 256 * i, r = idx >> 5, kc = idx & 31;
      float kv = 0.f, qv = 0.f;
      if (r < tn) {
        const float* row = cv + (size_t)(m0 + r) * 8192 + kh * 128 + ks * 32 + kc;
        qv = row[0];
        kv = row[2048];
      }
      sK[r * 36 + kc] = __uint_as_float(pf_tf32(kv));
      sQ[r * 36 + kc] = __uint_as_float(pf_tf32(qv));
    }
    __syncthreads();
#pragma unroll
    for (int k8 = 0; k8 < 4; ++k8) {
      const int kc = k8 * 8 + mt4, r0 = 16 * mtile + mg;
      const uint32_t k0 = __float_as_uint(sK[r0 * 36 + kc]), k1 = __float_as_uint(sK[(r0 + 8) * 36 + kc]);
      const uint32_t k2 = __float_as_uint(sK[r0 * 36 + kc + 4]), k3 = __float_as_uint(sK[(r0 + 8) * 36 + kc + 4]);
      const uint32_t q0 = __float_as_uint(sQ[r0 * 36 + kc]), q1 = __float_as_uint(sQ[(r0 + 8) * 36 + kc]);
      const uint32_t q2 = __float_as_uint(sQ[r0 * 36 + kc + 4]), q3 = __float_as_uint(sQ[(r0 + 8) * 36 + kc + 4]);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int sr = (nhalf * 4 + nt) * 8 + mg;
        const uint32_t b0 = __float_as_uint(sK[sr * 36 + kc]), b1 = __float_as_uint(sK[sr * 36 + kc + 4]);
        pf_mma_tf32(kk[nt], k0, k1, k2, k3, b0, b1);
        pf_mma_tf32(kq[nt], q0, q1, q2, q3, b0, b1);
      }
    }
  }
  float* aq = aqk + ((size_t)h * gridDim.y + c) * (PF_WC * PF_WC);
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int tr = 16 * mtile + mg + 8 * rr, sc = (nhalf * 4 + nt) * 8 + 2 * mt4;
      float2 ao;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int sj = sc + e;
        // A[t=tr][s=sj] (s<t) → sAT[s][t];  Aqk[t][s] (s≤t)
        sAT[sj][tr] = (sj < tr) ? sb[tr] * expf(sg[tr] - sg[sj]) * kk[nt][2 * rr + e] : 0.f;
        (e == 0 ? ao.x : ao.y) = (sj <= tr) ? expf(sg[tr] - sg[sj]) * kq[nt][2 * rr + e] : 0.f;
      }
      *reinterpret_cast<float2*>(aq + tr * PF_WC + sc) = ao;
    }
  }
  __syncthreads();
  // 전진 대입: 스레드 = 우변 열 1개(0..127 Ũ, 128..255 W). x는 레지스터(완전 언롤).
  const int j = tid & 127;
  const bool isw = tid >= 128;
  float x[PF_WC];
#pragma unroll
  for (int t = 0; t < PF_WC; ++t) {
    float v = 0.f;
    if (t < tn) {
      const float* row = cv + (size_t)(m0 + t) * 8192;
      v = isw ? sb[t] * expf(sg[t]) * row[2048 + kh * 128 + j] : sb[t] * row[4096 + h * 128 + j];
    }
    x[t] = v;
  }
  // 열 방향(right-looking): x[s] 확정 후 x[t>s] −= A[t][s]·x[s] — t끼리 독립이라 FMA 사슬 지연이 겹친다.
#pragma unroll
  for (int s = 0; s < PF_WC - 1; ++s) {
    const float xs = x[s];
#pragma unroll
    for (int t4 = (s + 1) & ~3; t4 < PF_WC; t4 += 4) {
      const float4 av = *reinterpret_cast<const float4*>(&sAT[s][t4]);
      if (t4 + 0 > s) x[t4 + 0] = fmaf(-av.x, xs, x[t4 + 0]);
      if (t4 + 1 > s) x[t4 + 1] = fmaf(-av.y, xs, x[t4 + 1]);
      if (t4 + 2 > s) x[t4 + 2] = fmaf(-av.z, xs, x[t4 + 2]);
      if (t4 + 3 > s) x[t4 + 3] = fmaf(-av.w, xs, x[t4 + 3]);
    }
  }
  float* dst = (isw ? wt : ut) + ((size_t)h * MS + m0) * 128 + j;
#pragma unroll
  for (int t = 0; t < PF_WC; ++t)
    if (t < tn) dst[(size_t)t * 128] = x[t];
  if (tid < tn) gl[(size_t)h * MS + m0 + tid] = sg[tid];
}

// K2(TF32 텐서코어). 블록 = (헤드 h, v 32열 조각 vs), 워프 8개. 서브청크마다 상태 S[v][k](32×128)를 워프별 f32 누산 레지스터에 두고
//   AB : [W;Q·e^g](128행) · Sᵀ  → 워프 w = 행 타일 w(16행) × v 타일 4개 × k 16스텝(m16n8k8 tf32). w<4: U = Ũ − (W Sᵀ) → sUT[v][t], w≥4: O 누산 시작.
//   C  : O += Aqk(t,s) · U (워프 4-7, s ≤ 타일 끝까지 인과 스텝만)
//   D  : S = e^{g_C} S + Uᵀ · (K·e^{g_C−g_t})  (전 워프, 워프 w = k 열 16개 × v 타일 2개 × t 8스텝)
// 피연산자는 smem에 쓰는 시점에 cvt.rna.tf32로 반올림(mma는 하위 13비트 무시). S 원본은 f32 레지스터라 반올림 오차가 누적되지 않는다.
// smem 배치(전부 k-연속 + 행 stride ≡ 4/8 mod 32 → 프래그먼트 LDS 무충돌): sS[v][132], sX[128][36] | Aqk[64][68] | K[32][136], sUT[v][68].
__device__ __forceinline__ float4 pf_tf32x4(float4 v, float sc) {
  float4 r;
  r.x = __uint_as_float(pf_tf32(v.x * sc));
  r.y = __uint_as_float(pf_tf32(v.y * sc));
  r.z = __uint_as_float(pf_tf32(v.z * sc));
  r.w = __uint_as_float(pf_tf32(v.w * sc));
  return r;
}
extern "C" __global__ void __launch_bounds__(256)
pf_gdn_chunk(const float* __restrict__ cv, const float* __restrict__ ut, const float* __restrict__ wt,
             const float* __restrict__ aqk, const float* __restrict__ gl, float* __restrict__ S,
             float* __restrict__ o_out, int M, int MS) {
  __shared__ __align__(16) float sS[32 * 132];
  __shared__ __align__(16) float sX[128 * 36];
  __shared__ __align__(16) float sUT[32 * 68];
  __shared__ float sg[PF_WC];
  const int h = blockIdx.x >> 2, vs = blockIdx.x & 3, kh = h >> 1, tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  float* Sh = S + (size_t)h * 16384;
  // 상태 레지스터: S[mt][nt2][4] = (v = mt·16 + g(+8), k = 16·warp + nt2·8 + 2t(+1))
  float sr[2][2][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int n2 = 0; n2 < 2; ++n2) {
      const int k = 16 * warp + n2 * 8 + 2 * t;
      const int va = vs * 32 + mt * 16 + g, vb = va + 8;
      const float2 x0 = *reinterpret_cast<const float2*>(Sh + (k >> 2) * 512 + va * 4 + (k & 3));
      const float2 x1 = *reinterpret_cast<const float2*>(Sh + (k >> 2) * 512 + vb * 4 + (k & 3));
      sr[mt][n2][0] = x0.x; sr[mt][n2][1] = x0.y; sr[mt][n2][2] = x1.x; sr[mt][n2][3] = x1.y;
    }
  auto write_sS = [&]() {
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int n2 = 0; n2 < 2; ++n2) {
        const int k = 16 * warp + n2 * 8 + 2 * t, va = mt * 16 + g;
        *reinterpret_cast<float2*>(&sS[va * 132 + k]) = make_float2(__uint_as_float(pf_tf32(sr[mt][n2][0])), __uint_as_float(pf_tf32(sr[mt][n2][1])));
        *reinterpret_cast<float2*>(&sS[(va + 8) * 132 + k]) = make_float2(__uint_as_float(pf_tf32(sr[mt][n2][2])), __uint_as_float(pf_tf32(sr[mt][n2][3])));
      }
  };
  write_sS();
  const int nch = (M + PF_WC - 1) / PF_WC;
  const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 pre[4];
  float2 uu[2][4];
  float gpre = 0.f;
  auto fetch = [&](int c, int j) {
    const int m0 = c * PF_WC, tn = min(PF_WC, M - m0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + 256 * i;
      if (j < 4) {
        const int r = idx >> 3, k4 = idx & 7;
        if (r < PF_WC) pre[i] = r < tn ? *reinterpret_cast<const float4*>(wt + ((size_t)h * MS + m0 + r) * 128 + j * 32 + k4 * 4) : z4;
        else pre[i] = (r - PF_WC) < tn ? *reinterpret_cast<const float4*>(cv + (size_t)(m0 + r - PF_WC) * 8192 + kh * 128 + j * 32 + k4 * 4) : z4;
      } else if (j == 4) {
        pre[i] = reinterpret_cast<const float4*>(aqk + ((size_t)h * nch + c) * (PF_WC * PF_WC))[idx];
      } else {
        const int r = idx >> 5, k4 = idx & 31, tt = (j - 5) * 32 + r;
        pre[i] = tt < tn ? *reinterpret_cast<const float4*>(cv + (size_t)(m0 + tt) * 8192 + 2048 + kh * 128 + k4 * 4) : z4;
      }
    }
    if (j == 0) {
      if (warp < 4) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr)
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int tr = 16 * warp + g + 8 * rr;
            uu[rr][nt] = tr < tn ? *reinterpret_cast<const float2*>(ut + ((size_t)h * MS + m0 + tr) * 128 + vs * 32 + nt * 8 + 2 * t) : make_float2(0.f, 0.f);
          }
      }
      gpre = tid < tn ? gl[(size_t)h * MS + m0 + tid] : 0.f;
    }
  };
  auto stash = [&](int j, int tn) {
    const float gC = sg[tn - 1];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + 256 * i;
      if (j < 4) {
        const int r = idx >> 3, k4 = idx & 7;
        const float sc = r >= PF_WC ? expf(sg[r - PF_WC]) : 1.f;
        *reinterpret_cast<float4*>(&sX[r * 36 + k4 * 4]) = pf_tf32x4(pre[i], sc);
      } else if (j == 4) {
        *reinterpret_cast<float4*>(&sX[(idx >> 4) * 68 + (idx & 15) * 4]) = pf_tf32x4(pre[i], 1.f);
      } else {
        const int r = idx >> 5, k4 = idx & 31, tt = (j - 5) * 32 + r;
        const float sc = tt < tn ? expf(gC - sg[tt]) : 0.f;
        *reinterpret_cast<float4*>(&sX[r * 136 + k4 * 4]) = pf_tf32x4(pre[i], sc);
      }
    }
  };
  fetch(0, 0);
  for (int c = 0; c < nch; ++c) {
    const int m0 = c * PF_WC, tn = min(PF_WC, M - m0);
    __syncthreads();
    if (tid < PF_WC) sg[tid] = gpre;
    __syncthreads();
    // ── AB
    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f; }
    for (int ks = 0; ks < 4; ++ks) {
      if (ks > 0) __syncthreads();
      stash(ks, tn);
      __syncthreads();
      fetch(c, ks + 1);
#pragma unroll
      for (int k8 = 0; k8 < 4; ++k8) {
        const int kk = k8 * 8;
        const uint32_t a0 = __float_as_uint(sX[(16 * warp + g) * 36 + kk + t]), a1 = __float_as_uint(sX[(16 * warp + g + 8) * 36 + kk + t]);
        const uint32_t a2 = __float_as_uint(sX[(16 * warp + g) * 36 + kk + t + 4]), a3 = __float_as_uint(sX[(16 * warp + g + 8) * 36 + kk + t + 4]);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float* bp = &sS[(nt * 8 + g) * 132 + ks * 32 + kk + t];
          pf_mma_tf32(acc[nt], a0, a1, a2, a3, __float_as_uint(bp[0]), __float_as_uint(bp[4]));
        }
      }
    }
    if (warp < 4) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int v = nt * 8 + 2 * t, tr = 16 * warp + g;
        sUT[v * 68 + tr] = __uint_as_float(pf_tf32(uu[0][nt].x - acc[nt][0]));
        sUT[(v + 1) * 68 + tr] = __uint_as_float(pf_tf32(uu[0][nt].y - acc[nt][1]));
        sUT[v * 68 + tr + 8] = __uint_as_float(pf_tf32(uu[1][nt].x - acc[nt][2]));
        sUT[(v + 1) * 68 + tr + 8] = __uint_as_float(pf_tf32(uu[1][nt].y - acc[nt][3]));
      }
    }
    __syncthreads();
    // ── C: O += Aqk·U (warp 4..7: 행 타일 mt = warp−4)
    stash(4, tn);
    __syncthreads();
    fetch(c, 5);
    if (warp >= 4) {
      const int mt = warp - 4;
      for (int s8 = 0; s8 < 2 * mt + 2; ++s8) {
        const int s0 = s8 * 8;
        const uint32_t a0 = __float_as_uint(sX[(16 * mt + g) * 68 + s0 + t]), a1 = __float_as_uint(sX[(16 * mt + g + 8) * 68 + s0 + t]);
        const uint32_t a2 = __float_as_uint(sX[(16 * mt + g) * 68 + s0 + t + 4]), a3 = __float_as_uint(sX[(16 * mt + g + 8) * 68 + s0 + t + 4]);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float* bp = &sUT[(nt * 8 + g) * 68 + s0 + t];
          pf_mma_tf32(acc[nt], a0, a1, a2, a3, __float_as_uint(bp[0]), __float_as_uint(bp[4]));
        }
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int tr = 16 * mt + g, v = nt * 8 + 2 * t;
        if (tr < tn) *reinterpret_cast<float2*>(o_out + (size_t)(m0 + tr) * 4096 + h * 128 + vs * 32 + v) = make_float2(acc[nt][0], acc[nt][1]);
        if (tr + 8 < tn) *reinterpret_cast<float2*>(o_out + (size_t)(m0 + tr + 8) * 4096 + h * 128 + vs * 32 + v) = make_float2(acc[nt][2], acc[nt][3]);
      }
    }
    __syncthreads();
    // ── D: S = e^{g_C} S + Uᵀ (K e^{g_C−g_t})
    const float eg = expf(sg[tn - 1]);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int n2 = 0; n2 < 2; ++n2)
#pragma unroll
        for (int e = 0; e < 4; ++e) sr[mt][n2][e] *= eg;
    for (int ts = 0; ts < 2; ++ts) {
      if (ts > 0) __syncthreads();
      stash(5 + ts, tn);
      __syncthreads();
      if (ts == 0) fetch(c, 6);
      else if (c + 1 < nch) fetch(c + 1, 0);
#pragma unroll
      for (int k8 = 0; k8 < 4; ++k8) {
        const int t0 = ts * 32 + k8 * 8;
        uint32_t b0[2], b1[2];
#pragma unroll
        for (int n2 = 0; n2 < 2; ++n2) {
          b0[n2] = __float_as_uint(sX[(k8 * 8 + t) * 136 + 16 * warp + n2 * 8 + g]);
          b1[n2] = __float_as_uint(sX[(k8 * 8 + t + 4) * 136 + 16 * warp + n2 * 8 + g]);
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          const uint32_t a0 = __float_as_uint(sUT[(mt * 16 + g) * 68 + t0 + t]), a1 = __float_as_uint(sUT[(mt * 16 + g + 8) * 68 + t0 + t]);
          const uint32_t a2 = __float_as_uint(sUT[(mt * 16 + g) * 68 + t0 + t + 4]), a3 = __float_as_uint(sUT[(mt * 16 + g + 8) * 68 + t0 + t + 4]);
#pragma unroll
          for (int n2 = 0; n2 < 2; ++n2) pf_mma_tf32(sr[mt][n2], a0, a1, a2, a3, b0[n2], b1[n2]);
        }
      }
    }
    write_sS();
  }
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int n2 = 0; n2 < 2; ++n2) {
      const int k = 16 * warp + n2 * 8 + 2 * t;
      const int va = vs * 32 + mt * 16 + g, vb = va + 8;
      *reinterpret_cast<float2*>(Sh + (k >> 2) * 512 + va * 4 + (k & 3)) = make_float2(sr[mt][n2][0], sr[mt][n2][1]);
      *reinterpret_cast<float2*>(Sh + (k >> 2) * 512 + vb * 4 + (k & 3)) = make_float2(sr[mt][n2][2], sr[mt][n2][3]);
    }
}

// ───────────────────────────── Q2 Step 2B: 512스레드(3 CTA/SM) HC + INT8 직출력 융합 5종 ─────────────────────────────

// 1) pf_hc_norm_rht_i8_512: 512스레드(16워프, 워프당 256-블록 2개 = 16원소/스레드), sblk를 sm[0..2047]과 별칭해
//    SMEM 32 KB, (512, 2)로 레지스터 여유 확보해 stack/spill 0 B 달성! grid = (1, M), block = 512.
extern "C" __global__ void __launch_bounds__(512, 2)
pf_hc_norm_rht_i8_512(float* __restrict__ res, const float* __restrict__ pend_blk, const float* __restrict__ pend_inj,
                      const uint32_t* __restrict__ pend_osign, const uint16_t* __restrict__ hc_norm,
                      const uint16_t* __restrict__ inj_w, const uint32_t* __restrict__ sign_bits,
                      int8_t* __restrict__ xq_out, float* __restrict__ sx_out, float* __restrict__ sq_out,
                      float* __restrict__ inj_out, float* __restrict__ inv_out) {
  __shared__ float sm[8192];
  __shared__ float red[64];  // 4*16
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = warp >> 2;
  const int e0 = warp * 512 + lane * 8;
  const int e1 = e0 + 256;
  const size_t r = blockIdx.y;
  res += r * 8192;
  xq_out += r * 8192;
  if (pend_blk != nullptr) { pend_blk += r * 2048; pend_inj += r * 4; }
  if (inj_out != nullptr) inj_out += r * 4;
  if (pend_blk != nullptr) {
    float4 v = q4c_ld4(pend_blk + warp * 128 + lane * 4);
    v = q4c_h128_out(v, pend_osign, warp * 128, lane);
    *reinterpret_cast<float4*>(&sm[warp * 128 + lane * 4]) = v;
  }
  float x0[8], x1[8];
  q4c_ld8(res + e0, x0);
  q4c_ld8(res + e1, x1);
  if (pend_blk != nullptr) {
    __syncthreads();
    const float w = 2.0f * q4c_sigmoid(pend_inj[g] / 4.0f);
    const int m0 = e0 & 2047, m1 = e1 & 2047;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      x0[i] += sm[m0 + i] * w;
      x1[i] += sm[m1 + i] * w;
    }
    q4c_st8(res + e0, x0);
    q4c_st8(res + e1, x1);
    __syncthreads();  // sm 재사용 보호
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss = fmaf(x0[i], x0[i], fmaf(x1[i], x1[i], ss));
  ss = q4c_warp_sum(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float gs = red[g * 4] + red[g * 4 + 1] + red[g * 4 + 2] + red[g * 4 + 3];
  const float inv = 1.0f / sqrtf(gs / 2048.0f + PF_EPS);
  if (inv_out != nullptr && (t & 127) == 0) inv_out[r * 4 + g] = inv;
  float gm0[8], gm1[8], xn0[8], xn1[8];
  q4c_ldbf8(hc_norm + e0, gm0);
  q4c_ldbf8(hc_norm + e1, gm1);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    xn0[i] = x0[i] * inv * (1.0f + gm0[i]);
    xn1[i] = x1[i] * inv * (1.0f + gm1[i]);
  }
  if (inj_w != nullptr) {
    float p[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float w0[8], w1[8];
      q4c_ldbf8(inj_w + (size_t)s * 8192 + e0, w0);
      q4c_ldbf8(inj_w + (size_t)s * 8192 + e1, w1);
      float a = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) a = fmaf(w0[i], xn0[i], fmaf(w1[i], xn1[i], a));
      p[s] = q4c_warp_sum(a);
    }
    __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (int s = 0; s < 4; ++s) red[s * 16 + warp] = p[s];
    }
    __syncthreads();
    if (t < 4) {
      float a = 0.f;
#pragma unroll
      for (int w = 0; w < 16; ++w) a += red[t * 16 + w];
      inj_out[t] = a;
    }
  }
  // RHT 8192: 각 워프가 256-블록 2개 처리 후 512스레드 전원 참여 H_32 = H_2 ⊗ H_16 (유휴 0, 레지스터 32→16)
  q4c_sign_in8(xn0, sign_bits, e0);
  q4c_wht256(xn0, lane);
  q4c_st8(sm + e0, xn0);
  q4c_sign_in8(xn1, sign_bits, e1);
  q4c_wht256(xn1, lane);
  q4c_st8(sm + e1, xn1);
  __syncthreads();
  {
    const int h2 = t >> 8, col = t & 255;
    const int mbase = h2 * 16;
    float c[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) c[m] = sm[(mbase + m) * 256 + col];
#pragma unroll
    for (int h = 1; h < 16; h <<= 1) {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        if (!(i & h)) {
          const float a = c[i], b = c[i + h];
          c[i] = a + b;
          c[i + h] = a - b;
        }
      }
    }
#pragma unroll
    for (int m = 0; m < 16; ++m) sm[(mbase + m) * 256 + col] = c[m];
  }
  __syncthreads();
  const float sc = 1.0f / sqrtf(8192.0f);
  const int lo0 = e0 & 4095, lo1 = e1 & 4095;
  const bool hi_half = (warp >= 8);
  float o0[8], o1[8], am = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float a0 = sm[lo0 + i], b0 = sm[lo0 + 4096 + i];
    const float a1 = sm[lo1 + i], b1 = sm[lo1 + 4096 + i];
    o0[i] = (hi_half ? (a0 - b0) : (a0 + b0)) * sc;
    o1[i] = (hi_half ? (a1 - b1) : (a1 + b1)) * sc;
    am = fmaxf(am, fmaxf(fabsf(o0[i]), fabsf(o1[i])));
  }
  am = q4c_warp_max(am);
  __syncthreads();
  if (lane == 0) red[warp] = am;
  __syncthreads();
  am = 0.f;
#pragma unroll
  for (int w = 0; w < 16; ++w) am = fmaxf(am, red[w]);
  __syncthreads();
  const float invq = am > 0.f ? 127.0f / am : 0.f;
  int q0[8], q1[8], qs = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    q0[i] = __float2int_rn(o0[i] * invq);
    q1[i] = __float2int_rn(o1[i] * invq);
    qs += q0[i] + q1[i];
  }
  const uint32_t a0 = (uint32_t)(q0[0] & 255) | ((uint32_t)(q0[1] & 255) << 8) | ((uint32_t)(q0[2] & 255) << 16) | ((uint32_t)(q0[3] & 255) << 24);
  const uint32_t a1 = (uint32_t)(q0[4] & 255) | ((uint32_t)(q0[5] & 255) << 8) | ((uint32_t)(q0[6] & 255) << 16) | ((uint32_t)(q0[7] & 255) << 24);
  const uint32_t b0 = (uint32_t)(q1[0] & 255) | ((uint32_t)(q1[1] & 255) << 8) | ((uint32_t)(q1[2] & 255) << 16) | ((uint32_t)(q1[3] & 255) << 24);
  const uint32_t b1 = (uint32_t)(q1[4] & 255) | ((uint32_t)(q1[5] & 255) << 8) | ((uint32_t)(q1[6] & 255) << 16) | ((uint32_t)(q1[7] & 255) << 24);
  *reinterpret_cast<uint32_t*>(xq_out + (e0 & ~31) + pf_i8_pos(e0 & 31)) = a0;
  *reinterpret_cast<uint32_t*>(xq_out + (e0 & ~31) + pf_i8_pos((e0 + 4) & 31)) = a1;
  *reinterpret_cast<uint32_t*>(xq_out + (e1 & ~31) + pf_i8_pos(e1 & 31)) = b0;
  *reinterpret_cast<uint32_t*>(xq_out + (e1 & ~31) + pf_i8_pos((e1 + 4) & 31)) = b1;
  const float ws = q4c_warp_sum((float)qs);
  if (lane == 0) red[warp] = ws;
  __syncthreads();
  if (t == 0) {
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < 16; ++w) total += red[w];
    sq_out[r] = total;
    sx_out[r] = am / 127.0f;
  }
}

// 2) pf_hc_mid_i8: qwen4_hc_mid_f32 + pf_quant_i8(256) 단일 융합(80회 런치 + lo2 왕복 완전 제거).
//    grid = (1, M), block = 64.
extern "C" __global__ void __launch_bounds__(64)
pf_hc_mid_i8(const float* __restrict__ lo_rot, const uint32_t* __restrict__ osign,
             const uint32_t* __restrict__ isign, int8_t* __restrict__ xq_out,
             float* __restrict__ sx_out, float* __restrict__ sq_out) {
  __shared__ float s[256];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const size_t r = blockIdx.y;
  lo_rot += r * 256;
  xq_out += r * 256;
  {
    float4 v = q4c_ld4(lo_rot + warp * 128 + lane * 4);
    v = q4c_h128_out(v, osign, warp * 128, lane);
    s[warp * 128 + lane * 4 + 0] = q4c_silu(v.x / 4.0f);
    s[warp * 128 + lane * 4 + 1] = q4c_silu(v.y / 4.0f);
    s[warp * 128 + lane * 4 + 2] = q4c_silu(v.z / 4.0f);
    s[warp * 128 + lane * 4 + 3] = q4c_silu(v.w / 4.0f);
  }
  __syncthreads();
  if (warp == 0) {
    float v[8];
    const int base = lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = s[base + i];
    if (isign != nullptr) {
      q4c_sign_in8(v, isign, base);
      q4c_wht256(v, lane);
      const float sc = 1.0f / sqrtf(256.0f);
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] *= sc;
    }
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
    am = q4c_warp_max(am);
    const float invq = am > 0.f ? 127.0f / am : 0.f;
    int qi[8], qs = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { qi[i] = __float2int_rn(v[i] * invq); qs += qi[i]; }
    const uint32_t w0 = (uint32_t)(qi[0] & 255) | ((uint32_t)(qi[1] & 255) << 8) | ((uint32_t)(qi[2] & 255) << 16) | ((uint32_t)(qi[3] & 255) << 24);
    const uint32_t w1 = (uint32_t)(qi[4] & 255) | ((uint32_t)(qi[5] & 255) << 8) | ((uint32_t)(qi[6] & 255) << 16) | ((uint32_t)(qi[7] & 255) << 24);
    *reinterpret_cast<uint32_t*>(xq_out + (base & ~31) + pf_i8_pos(base & 31)) = w0;
    *reinterpret_cast<uint32_t*>(xq_out + (base & ~31) + pf_i8_pos((base + 4) & 31)) = w1;
    const float total = q4c_warp_sum((float)qs);
    if (lane == 0) { sx_out[r] = am / 127.0f; sq_out[r] = total; }
  }
}

// 3) pf_hc_mix_out_i8_512: 512스레드(3 CTA/SM) + 4스트림 레지스터 누산(SMEM 32→16 KiB, 배리어 2회 제거, 128-bit 벡터 저장!).
//    gdn/full_attn/moe 진입 시 self.act(xrot) 80회 + self.cvt(blk_in) 80회 + xrot f32 왕복 완전 제거.
//    grid = (1, M), block = 512.
extern "C" __global__ void __launch_bounds__(512, 3)
pf_hc_mix_out_i8_512(const int* __restrict__ gate_acc, const uint32_t* __restrict__ osign, const float* __restrict__ sx,
                     const float* __restrict__ sq, const __half* __restrict__ sr, float unit, float corr,
                     const float* __restrict__ res, const float* __restrict__ inv, const uint16_t* __restrict__ hc_norm,
                     const uint32_t* __restrict__ rot_sign, float* __restrict__ blk_in,
                     uint16_t* __restrict__ xh_blk, int8_t* __restrict__ xq_rot,
                     float* __restrict__ sx_rot, float* __restrict__ sq_rot, float* __restrict__ tap) {
  __shared__ float sm[4096];
  __shared__ float red[16];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const size_t r = blockIdx.y;
  gate_acc += r * 8192;
  res += r * 8192;
  if (blk_in != nullptr) blk_in += r * 2048;
  if (xh_blk != nullptr) xh_blk += r * 2048;
  if (xq_rot != nullptr) xq_rot += r * 2048;
  if (tap != nullptr) tap += r * 10240;
  const int base = warp * 128 + lane * 4;
  float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int c = s * 16 + warp;
    const int e = s * 2048 + base;
    float4 v = pf_epi4(*reinterpret_cast<const int4*>(gate_acc + e), sx, sq, sr, unit, corr, r, e);
    v = q4c_h128_out(v, osign, c * 128, lane);
    const float4 x = q4c_ld4(res + e);
    const float iv = __ldg(inv + r * 4 + s);
    sum.x += q4c_sigmoid(v.x) * (x.x * iv * (1.0f + q4c_bf16(hc_norm, e)));
    sum.y += q4c_sigmoid(v.y) * (x.y * iv * (1.0f + q4c_bf16(hc_norm, e + 1)));
    sum.z += q4c_sigmoid(v.z) * (x.z * iv * (1.0f + q4c_bf16(hc_norm, e + 2)));
    sum.w += q4c_sigmoid(v.w) * (x.w * iv * (1.0f + q4c_bf16(hc_norm, e + 3)));
  }
  sum.x *= 0.25f;
  sum.y *= 0.25f;
  sum.z *= 0.25f;
  sum.w *= 0.25f;
  if (blk_in != nullptr) *reinterpret_cast<float4*>(blk_in + base) = sum;
  if (xh_blk != nullptr) {
    const __half2 h0 = __floats2half2_rn(sum.x, sum.y);
    const __half2 h1 = __floats2half2_rn(sum.z, sum.w);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h0);
    u.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(xh_blk + base) = u;
  }
  if (tap != nullptr) *reinterpret_cast<float4*>(tap + base) = sum;
  if (rot_sign == nullptr || xq_rot == nullptr) return;
  *reinterpret_cast<float4*>(&sm[base]) = sum;
  __syncthreads();
  float v[8];
  if (warp < 8) {
    const int b = warp * 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = sm[b + i];
    q4c_sign_in8(v, rot_sign, b);
    q4c_wht_block<8>(v, warp, lane, sm + 2048, 1);
    const float sc = 1.0f / sqrtf(2048.0f);
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] *= sc; am = fmaxf(am, fabsf(v[i])); }
    am = q4c_warp_max(am);
    if (lane == 0) red[warp] = am;
  }
  __syncthreads();
  float am = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) am = fmaxf(am, red[w]);
  __syncthreads();
  if (warp < 8) {
    const int b = warp * 256 + lane * 8;
    const float invq = am > 0.f ? 127.0f / am : 0.f;
    int qi[8], qs = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { qi[i] = __float2int_rn(v[i] * invq); qs += qi[i]; }
    const uint32_t w0 = (uint32_t)(qi[0] & 255) | ((uint32_t)(qi[1] & 255) << 8) | ((uint32_t)(qi[2] & 255) << 16) | ((uint32_t)(qi[3] & 255) << 24);
    const uint32_t w1 = (uint32_t)(qi[4] & 255) | ((uint32_t)(qi[5] & 255) << 8) | ((uint32_t)(qi[6] & 255) << 16) | ((uint32_t)(qi[7] & 255) << 24);
    *reinterpret_cast<uint32_t*>(xq_rot + (b & ~31) + pf_i8_pos(b & 31)) = w0;
    *reinterpret_cast<uint32_t*>(xq_rot + (b & ~31) + pf_i8_pos((b + 4) & 31)) = w1;
    const float ws = q4c_warp_sum((float)qs);
    if (lane == 0) red[warp] = ws;
  }
  __syncthreads();
  if (t == 0) {
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += red[w];
    sx_rot[r] = am / 127.0f;
    sq_rot[r] = total;
  }
}

// 3b) pf_hc_up_mix_i8: hc.up (Plain8 [8192,256] INT8 TC GEMM) + H128_out + sigmoid + res 믹스 단일 커널 완전 융합!
//     기존 cuBLAS hc.up + pf_hc_mix_out의 gate_rot INT32 134.2 MB 쓰기+읽기(268 MB × 80블록 = 21.5 GB/청크) + pf_unpack_s8_p8 완전 제거!
//     CTA = 32토큰 × 128출력차원(c = blockIdx.x, 0..15), 4워프(128스레드), SMEM 24.1 KiB(sW 16 KiB ≡ sOut 16 KiB 별칭).
//     grid = (16, ceil(M/32), 1), block = 128.
extern "C" __global__ void __launch_bounds__(128, 3)
pf_hc_up_mix_i8(const int8_t* __restrict__ xq, const float* __restrict__ sx,
                const uint8_t* __restrict__ w_u8, const __half* __restrict__ sr,
                const uint32_t* __restrict__ osign, const float* __restrict__ res,
                const float* __restrict__ inv, const uint16_t* __restrict__ hc_norm,
                float* __restrict__ blk_in, uint16_t* __restrict__ xh_blk,
                float* __restrict__ tap, int M) {
  __shared__ __align__(16) uint8_t sX[2 * 4096];  // 2×(32행 × 128 B) = 8 KiB
  __shared__ __align__(16) uint8_t sW[16384];     // 4워프 × 2타일 × 16행 × 128 B = 16 KiB (sOut[32][128] f32와 별칭)
  __shared__ float sSx[32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int c = blockIdx.x;
  const int m0 = (int)blockIdx.y * 32;
  const int cnt = min(32, M - m0);
  if (cnt <= 0) return;
  // 1) 입력 xq [32][256] INT8 및 sx [32]를 CTA 시작 시 단 1회 SMEM 적재
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = tid + 128 * i;  // 0..511 (32행 × 16개 16B 조각)
    const int r = idx >> 4, pa = idx & 15, kc = pa >> 3, p = pa & 7;
    const int rm = m0 + min(r, cnt - 1);
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(xq + (size_t)rm * 256 + pa * 16));
    *reinterpret_cast<uint4*>(&sX[kc * 4096 + r * 128 + ((p ^ (2 * (r & 3))) << 4)]) = v;
  }
  if (tid < 32) sSx[tid] = __ldg(sx + m0 + min(tid, cnt - 1));
  __syncthreads();

  float4 sum[8];
#pragma unroll
  for (int loc = 0; loc < 8; ++loc) sum[loc] = make_float4(0.f, 0.f, 0.f, 0.f);
  float* sOut = reinterpret_cast<float*>(sW);

#pragma unroll 1
  for (int s = 0; s < 4; ++s) {
    const int blk_idx = s * 16 + c;
    const int row_base = blk_idx * 128 + warp * 32;
    int acc[2][4][4];
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        acc[rr][nt][0] = 0; acc[rr][nt][1] = 0; acc[rr][nt][2] = 0; acc[rr][nt][3] = 0;
      }
    }
    // K = 256 = 2 청크 × 128 B
#pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
      uint8_t* sw_w = sW + warp * 4096;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        uint8_t* dst = sw_w + rr * 2048;
        const uint8_t* wb = w_u8 + (size_t)(row_base + rr * 16) * 256 + kc * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int idx = lane + 32 * i, r = idx >> 3, p = idx & 7;
          const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wb + (size_t)r * 256 + p * 16));
          *reinterpret_cast<uint4*>(dst + r * 128 + ((p ^ (r & 7)) << 4)) = wv;
        }
      }
      __syncwarp();
      const uint8_t* sx_c = sX + kc * 4096;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int pa = (2 * ks) ^ g, pb = (2 * ks + 1) ^ g;
        uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const uint8_t* swr = sw_w + rr * 2048;
          a0[rr] = *reinterpret_cast<const uint32_t*>(swr + g * 128 + (pa << 4) + 4 * t) ^ 0x80808080u;
          a1[rr] = *reinterpret_cast<const uint32_t*>(swr + (g + 8) * 128 + (pa << 4) + 4 * t) ^ 0x80808080u;
          a2[rr] = *reinterpret_cast<const uint32_t*>(swr + g * 128 + (pb << 4) + 4 * t) ^ 0x80808080u;
          a3[rr] = *reinterpret_cast<const uint32_t*>(swr + (g + 8) * 128 + (pb << 4) + 4 * t) ^ 0x80808080u;
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int rt = nt * 8 + g, px = (2 * ks + (t >> 1)) ^ (2 * (rt & 3));
          const uint2 b = *reinterpret_cast<const uint2*>(sx_c + rt * 128 + (px << 4) + 8 * (t & 1));
          pf_mma_s8(acc[0][nt], a0[0], a1[0], a2[0], a3[0], b.x, b.y);
          pf_mma_s8(acc[1][nt], a0[1], a1[1], a2[1], a3[1], b.x, b.y);
        }
      }
    }
    __syncthreads();
    // 에필로그 → sOut[32][128] (sW 재사용)
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int rl = warp * 32 + rr * 16 + g;
      const float sa = __half2float(__ldg(sr + blk_idx * 128 + rl));
      const float sb = __half2float(__ldg(sr + blk_idx * 128 + rl + 8));
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          const int ti = nt * 8 + 2 * t + cc;
          const float xs = sSx[ti];
          sOut[ti * 128 + rl] = (float)acc[rr][nt][cc] * (xs * sa);
          sOut[ti * 128 + rl + 8] = (float)acc[rr][nt][2 + cc] * (xs * sb);
        }
      }
    }
    __syncthreads();
    // 4워프가 32토큰을 8토큰씩 분담해 H128_out + sigmoid + res 믹스 누적
    const int e = s * 2048 + c * 128 + lane * 4;
    float hnw[4];
    hnw[0] = 1.0f + q4c_bf16(hc_norm, e);
    hnw[1] = 1.0f + q4c_bf16(hc_norm, e + 1);
    hnw[2] = 1.0f + q4c_bf16(hc_norm, e + 2);
    hnw[3] = 1.0f + q4c_bf16(hc_norm, e + 3);
#pragma unroll
    for (int loc = 0; loc < 8; ++loc) {
      const int ti = warp + 4 * loc;
      if (ti < cnt) {
        float4 v = *reinterpret_cast<const float4*>(&sOut[ti * 128 + lane * 4]);
        v = q4c_h128_out(v, osign, blk_idx * 128, lane);
        const size_t r = (size_t)(m0 + ti);
        const float4 x = q4c_ld4(res + r * 8192 + e);
        const float iv = __ldg(inv + r * 4 + s);
        sum[loc].x = fmaf(q4c_sigmoid(v.x), x.x * iv * hnw[0], sum[loc].x);
        sum[loc].y = fmaf(q4c_sigmoid(v.y), x.y * iv * hnw[1], sum[loc].y);
        sum[loc].z = fmaf(q4c_sigmoid(v.z), x.z * iv * hnw[2], sum[loc].z);
        sum[loc].w = fmaf(q4c_sigmoid(v.w), x.w * iv * hnw[3], sum[loc].w);
      }
    }
    if (s < 3) __syncthreads();
  }

  const int out_e = c * 128 + lane * 4;
#pragma unroll
  for (int loc = 0; loc < 8; ++loc) {
    const int ti = warp + 4 * loc;
    if (ti < cnt) {
      const size_t r = (size_t)(m0 + ti);
      float4 v = make_float4(sum[loc].x * 0.25f, sum[loc].y * 0.25f, sum[loc].z * 0.25f, sum[loc].w * 0.25f);
      if (blk_in != nullptr) *reinterpret_cast<float4*>(blk_in + r * 2048 + out_e) = v;
      if (xh_blk != nullptr) {
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(xh_blk + r * 2048 + out_e) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
      }
      if (tap != nullptr) *reinterpret_cast<float4*>(tap + r * 10240 + out_e) = v;
    }
  }
}

// 3c) pf_rot_in2048_i8_2k: blk_in [M][2048] f32 → WHT2048 + INT8 양자화 직출력 (pf_hc_up_mix_i8 후속, 8워프 SMEM 8 KiB → 6 CTA/SM).
//     grid = (1, M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_rot_in2048_i8_2k(const float* __restrict__ x, const uint32_t* __restrict__ sign_bits,
                    int8_t* __restrict__ xq_out, float* __restrict__ sx_out, float* __restrict__ sq_out) {
  __shared__ float sm[2048];
  __shared__ float red[8];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const size_t r = blockIdx.y;
  x += r * 2048;
  xq_out += r * 2048;
  const int b = warp * 256 + lane * 8;
  float v[8];
  q4c_ld8(x + b, v);
  q4c_sign_in8(v, sign_bits, b);
  q4c_wht_block<8>(v, warp, lane, sm, 1);
  const float sc = 1.0f / sqrtf(2048.0f);
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) { v[i] *= sc; am = fmaxf(am, fabsf(v[i])); }
  am = q4c_warp_max(am);
  if (lane == 0) red[warp] = am;
  __syncthreads();
  am = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) am = fmaxf(am, red[w]);
  __syncthreads();
  const float invq = am > 0.f ? 127.0f / am : 0.f;
  int qi[8], qs = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) { qi[i] = __float2int_rn(v[i] * invq); qs += qi[i]; }
  const uint32_t w0 = (uint32_t)(qi[0] & 255) | ((uint32_t)(qi[1] & 255) << 8) | ((uint32_t)(qi[2] & 255) << 16) | ((uint32_t)(qi[3] & 255) << 24);
  const uint32_t w1 = (uint32_t)(qi[4] & 255) | ((uint32_t)(qi[5] & 255) << 8) | ((uint32_t)(qi[6] & 255) << 16) | ((uint32_t)(qi[7] & 255) << 24);
  *reinterpret_cast<uint32_t*>(xq_out + (b & ~31) + pf_i8_pos(b & 31)) = w0;
  *reinterpret_cast<uint32_t*>(xq_out + (b & ~31) + pf_i8_pos((b + 4) & 31)) = w1;
  const float ws = q4c_warp_sum((float)qs);
  if (lane == 0) red[warp] = ws;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += red[w];
    sx_out[r] = am / 127.0f;
    sq_out[r] = total;
  }
}

// 4) pf_moe_swiglu_rht_i8: qwen4_moe_swiglu_rht_f32 + pf_quant_i8(512) 단일 융합(xdn f32 32MB 왕복 + 40회 런치 제거).
//    grid = (8, M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_moe_swiglu_rht_i8(const float* __restrict__ y_gu, const int* __restrict__ ids,
                     const uint64_t* __restrict__ tb_gu_osign, const uint64_t* __restrict__ tb_dn_sin,
                     int8_t* __restrict__ xdn_q, float* __restrict__ sx_dn, float* __restrict__ sq_dn) {
  __shared__ float yv[1024];
  __shared__ float red[2];
  const int slot = blockIdx.x;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const size_t row = blockIdx.y;
  ids += row * 8;
  y_gu += row * 8 * 1024;
  const size_t gslot = row * 8 + slot;
  xdn_q += gslot * 512;
  const int e = ids[slot];
  const uint32_t* osg = reinterpret_cast<const uint32_t*>(tb_gu_osign[e]);
  {
    const float4 v = q4c_ld4(y_gu + (size_t)slot * 1024 + warp * 128 + lane * 4);
    const float4 o = q4c_h128_out(v, osg, warp * 128, lane);
    *reinterpret_cast<float4*>(&yv[warp * 128 + lane * 4]) = o;
  }
  __syncthreads();
  float v[8];
  if (warp < 2) {
    const uint32_t* sin_ = reinterpret_cast<const uint32_t*>(tb_dn_sin[e]);
    const int base = warp * 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = q4c_silu(yv[base + i]) * yv[512 + base + i];
    q4c_sign_in8(v, sin_, base);
    q4c_wht256(v, lane);
    const float sc = 1.0f / sqrtf(256.0f);
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] *= sc; am = fmaxf(am, fabsf(v[i])); }
    am = q4c_warp_max(am);
    if (lane == 0) red[warp] = am;
  }
  __syncthreads();
  const float am = fmaxf(red[0], red[1]);
  __syncthreads();
  if (warp < 2) {
    const int base = warp * 256 + lane * 8;
    const float invq = am > 0.f ? 127.0f / am : 0.f;
    int qi[8], qs = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { qi[i] = __float2int_rn(v[i] * invq); qs += qi[i]; }
    const uint32_t w0 = (uint32_t)(qi[0] & 255) | ((uint32_t)(qi[1] & 255) << 8) | ((uint32_t)(qi[2] & 255) << 16) | ((uint32_t)(qi[3] & 255) << 24);
    const uint32_t w1 = (uint32_t)(qi[4] & 255) | ((uint32_t)(qi[5] & 255) << 8) | ((uint32_t)(qi[6] & 255) << 16) | ((uint32_t)(qi[7] & 255) << 24);
    *reinterpret_cast<uint32_t*>(xdn_q + (base & ~31) + pf_i8_pos(base & 31)) = w0;
    *reinterpret_cast<uint32_t*>(xdn_q + (base & ~31) + pf_i8_pos((base + 4) & 31)) = w1;
    const float ws = q4c_warp_sum((float)qs);
    if (lane == 0) red[warp] = ws;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    sx_dn[gslot] = am / 127.0f;
    sq_dn[gslot] = red[0] + red[1];
  }
}

// 4b) pf_moe_swiglu_rht_i8_f16: FP16 y_gu 입력(DRAM 읽기 절반!) → H128 + SwiGLU + WHT256 + INT8 양자화.
//     grid = (8, M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_moe_swiglu_rht_i8_f16(const __half* __restrict__ y_gu, const int* __restrict__ ids,
                         const uint64_t* __restrict__ tb_gu_osign, const uint64_t* __restrict__ tb_dn_sin,
                         int8_t* __restrict__ xdn_q, float* __restrict__ sx_dn, float* __restrict__ sq_dn) {
  __shared__ float yv[1024];
  __shared__ float red[2];
  const int slot = blockIdx.x;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const size_t row = blockIdx.y;
  ids += row * 8;
  y_gu += row * 8 * 1024;
  const size_t gslot = row * 8 + slot;
  xdn_q += gslot * 512;
  const int e = ids[slot];
  const uint32_t* osg = reinterpret_cast<const uint32_t*>(tb_gu_osign[e]);
  {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(y_gu + (size_t)slot * 1024 + warp * 128 + lane * 4));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    const float4 v = make_float4(f0.x, f0.y, f1.x, f1.y);
    const float4 o = q4c_h128_out(v, osg, warp * 128, lane);
    *reinterpret_cast<float4*>(&yv[warp * 128 + lane * 4]) = o;
  }
  __syncthreads();
  float v[8];
  if (warp < 2) {
    const uint32_t* sin_ = reinterpret_cast<const uint32_t*>(tb_dn_sin[e]);
    const int base = warp * 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = q4c_silu(yv[base + i]) * yv[512 + base + i];
    q4c_sign_in8(v, sin_, base);
    q4c_wht256(v, lane);
    const float sc = 1.0f / sqrtf(256.0f);
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] *= sc; am = fmaxf(am, fabsf(v[i])); }
    am = q4c_warp_max(am);
    if (lane == 0) red[warp] = am;
  }
  __syncthreads();
  const float am = fmaxf(red[0], red[1]);
  __syncthreads();
  if (warp < 2) {
    const int base = warp * 256 + lane * 8;
    const float invq = am > 0.f ? 127.0f / am : 0.f;
    int qi[8], qs = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { qi[i] = __float2int_rn(v[i] * invq); qs += qi[i]; }
    const uint32_t w0 = (uint32_t)(qi[0] & 255) | ((uint32_t)(qi[1] & 255) << 8) | ((uint32_t)(qi[2] & 255) << 16) | ((uint32_t)(qi[3] & 255) << 24);
    const uint32_t w1 = (uint32_t)(qi[4] & 255) | ((uint32_t)(qi[5] & 255) << 8) | ((uint32_t)(qi[6] & 255) << 16) | ((uint32_t)(qi[7] & 255) << 24);
    *reinterpret_cast<uint32_t*>(xdn_q + (base & ~31) + pf_i8_pos(base & 31)) = w0;
    *reinterpret_cast<uint32_t*>(xdn_q + (base & ~31) + pf_i8_pos((base + 4) & 31)) = w1;
    const float ws = q4c_warp_sum((float)qs);
    if (lane == 0) red[warp] = ws;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    sx_dn[gslot] = am / 127.0f;
    sq_dn[gslot] = red[0] + red[1];
  }
}

// 4c) pf_moe_down_reduce_f16: FP16 y_dn 입력(256→128 MiB/층 절반!) → H128 + 가중합 + 공유 전문가 합산 → blk_out.
//     grid = (16, M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_moe_down_reduce_f16(const __half* __restrict__ y_dn, const int* __restrict__ ids,
                       const float* __restrict__ w8, const uint64_t* __restrict__ tb_dn_osign,
                       const float* __restrict__ y_sh, const float* __restrict__ sg, float* __restrict__ blk_out) {
  __shared__ float part[8][128];
  const int blk = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int slot = threadIdx.x >> 5;
  ids += blockIdx.y * 8;
  w8 += blockIdx.y * 8;
  y_dn += (size_t)blockIdx.y * 8 * 2048;
  y_sh += (size_t)blockIdx.y * 2048;
  sg += blockIdx.y;
  blk_out += (size_t)blockIdx.y * 2048;
  const int e = ids[slot];
  const uint32_t* osg = reinterpret_cast<const uint32_t*>(tb_dn_osign[e]);
  const uint2 u = __ldg(reinterpret_cast<const uint2*>(y_dn + (size_t)slot * 2048 + blk * 128 + lane * 4));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  const float4 v = make_float4(f0.x, f0.y, f1.x, f1.y);
  const float4 o = q4c_h128_out(v, osg, blk * 128, lane);
  *reinterpret_cast<float4*>(&part[slot][lane * 4]) = o;
  __syncthreads();
  if (threadIdx.x < 128) {
    const int j = threadIdx.x;
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) acc += w8[s] * part[s][j];
    acc += sg[0] * __ldg(y_sh + blk * 128 + j);
    blk_out[blk * 128 + j] = acc;
  }
}

// 5) pf_rot_in2048_i8_4k: qwen4_rot_in2048_f32(4096) + pf_quant_i8(4096) 단일 융합(gated_rot/attn_rot 32MB 왕복 제거).
//    grid = (1, M), block = 256(8워프, SMEM 8 KB → 6 CTA/SM).
extern "C" __global__ void __launch_bounds__(256)
pf_rot_in2048_i8_4k(const float* __restrict__ x, const uint32_t* __restrict__ sign_bits,
                    int8_t* __restrict__ xq_out, float* __restrict__ sx_out, float* __restrict__ sq_out) {
  __shared__ float sm[2048];
  __shared__ float red[8];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const size_t r = blockIdx.y;
  x += r * 4096;
  xq_out += r * 4096;
  const int base = warp * 256 + lane * 8;
  const float sc = 1.0f / sqrtf(2048.0f);
  float v0[8], v1[8];
  // 블록 0 (0..2047)
  q4c_ld8(x + base, v0);
  q4c_sign_in8(v0, sign_bits, base);
  q4c_wht_block<8>(v0, warp, lane, sm, 1);
  // 블록 1 (2048..4095)
  const int base1 = 2048 + base;
  q4c_ld8(x + base1, v1);
  q4c_sign_in8(v1, sign_bits, base1);
  q4c_wht_block<8>(v1, warp, lane, sm, 1);
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v0[i] *= sc;
    v1[i] *= sc;
    am = fmaxf(am, fmaxf(fabsf(v0[i]), fabsf(v1[i])));
  }
  am = q4c_warp_max(am);
  if (lane == 0) red[warp] = am;
  __syncthreads();
  am = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) am = fmaxf(am, red[w]);
  __syncthreads();
  const float invq = am > 0.f ? 127.0f / am : 0.f;
  int q0[8], q1[8], qs = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    q0[i] = __float2int_rn(v0[i] * invq);
    q1[i] = __float2int_rn(v1[i] * invq);
    qs += q0[i] + q1[i];
  }
  const uint32_t a0 = (uint32_t)(q0[0] & 255) | ((uint32_t)(q0[1] & 255) << 8) | ((uint32_t)(q0[2] & 255) << 16) | ((uint32_t)(q0[3] & 255) << 24);
  const uint32_t a1 = (uint32_t)(q0[4] & 255) | ((uint32_t)(q0[5] & 255) << 8) | ((uint32_t)(q0[6] & 255) << 16) | ((uint32_t)(q0[7] & 255) << 24);
  const uint32_t b0 = (uint32_t)(q1[0] & 255) | ((uint32_t)(q1[1] & 255) << 8) | ((uint32_t)(q1[2] & 255) << 16) | ((uint32_t)(q1[3] & 255) << 24);
  const uint32_t b1 = (uint32_t)(q1[4] & 255) | ((uint32_t)(q1[5] & 255) << 8) | ((uint32_t)(q1[6] & 255) << 16) | ((uint32_t)(q1[7] & 255) << 24);
  *reinterpret_cast<uint32_t*>(xq_out + (base & ~31) + pf_i8_pos(base & 31)) = a0;
  *reinterpret_cast<uint32_t*>(xq_out + (base & ~31) + pf_i8_pos((base + 4) & 31)) = a1;
  *reinterpret_cast<uint32_t*>(xq_out + (base1 & ~31) + pf_i8_pos(base1 & 31)) = b0;
  *reinterpret_cast<uint32_t*>(xq_out + (base1 & ~31) + pf_i8_pos((base1 + 4) & 31)) = b1;
  const float ws = q4c_warp_sum((float)qs);
  if (lane == 0) red[warp] = ws;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += red[w];
    sx_out[r] = am / 127.0f;
    sq_out[r] = total;
  }
}

// ───────────────────────────── Q2 Step 2C-2: GDN WY/Chunk FP16 텐서코어(mma.m16n8k16, S 원본 FP32 유지) ─────────────────────────────
// sm_86에서 FP16 TC(142 TFLOPS, k=16)는 TF32 TC(71 TFLOPS, k=8)의 2배 처리량 + SMEM 절반.
// 상태 S 원본은 FP32 레지스터(sr[2][2][4])에 그대로 유지해 청크 간 누적 오차를 차단한다.

__device__ __forceinline__ uint2 pf_f4_to_h2x2(float4 v, float sc) {
  const __half2 h0 = __floats2half2_rn(v.x * sc, v.y * sc);
  const __half2 h1 = __floats2half2_rn(v.z * sc, v.w * sc);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

// K1 FP16: KKᵀ·QKᵀ를 mma.m16n8k16(FP16, FP32 누산)으로 2배 가속, 전진 대입은 FP32 유지. grid = (32, ceil(M/64)), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_gdn_wy_f16(const float* __restrict__ cv, const float* __restrict__ ab_a, const float* __restrict__ ab_b,
              const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias, float* __restrict__ ut,
              float* __restrict__ wt, float* __restrict__ aqk, float* __restrict__ gl, int M, int MS) {
  __shared__ __align__(16) uint16_t sK[PF_WC * 72], sQ[PF_WC * 72];
  __shared__ __align__(16) float sAT[PF_WC][68];
  __shared__ float sg[PF_WC], sb[PF_WC];
  const int h = blockIdx.x, c = blockIdx.y, kh = h >> 1, tid = threadIdx.x;
  const int m0 = c * PF_WC, tn = min(PF_WC, M - m0);
  if (tid < PF_WC) {
    float lg = 0.f, bt = 0.f;
    if (tid < tn) {
      const float alog = q4c_bf16(a_log, h), dtb = q4c_bf16(dt_bias, h);
      const float sp_in = ab_a[(size_t)(m0 + tid) * 32 + h] + dtb;
      const float softplus = sp_in > 20.0f ? sp_in : log1pf(expf(sp_in));
      lg = -expf(alog) * softplus;
      bt = q4c_sigmoid(ab_b[(size_t)(m0 + tid) * 32 + h]);
    }
    sg[tid] = lg;
    sb[tid] = bt;
  }
  __syncthreads();
  if (tid == 0) {
    float a = 0.f;
    for (int i = 0; i < PF_WC; ++i) { a += sg[i]; sg[i] = a; }
  }
  const int lane = tid & 31, warp = tid >> 5, mg = lane >> 2, mt4 = lane & 3, mtile = warp & 3, nhalf = warp >> 2;
  float kk[4][4], kq[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) { kk[i][j] = 0.f; kq[i][j] = 0.f; }
  const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int ks = 0; ks < 2; ++ks) {
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + 256 * i, r = idx >> 4, c4 = idx & 15;
      float4 qv = z4, kv = z4;
      if (r < tn) {
        const float* row = cv + (size_t)(m0 + r) * 8192 + kh * 128 + ks * 64 + c4 * 4;
        qv = *reinterpret_cast<const float4*>(row);
        kv = *reinterpret_cast<const float4*>(row + 2048);
      }
      *reinterpret_cast<uint2*>(&sQ[r * 72 + c4 * 4]) = pf_f4_to_h2x2(qv, 1.f);
      *reinterpret_cast<uint2*>(&sK[r * 72 + c4 * 4]) = pf_f4_to_h2x2(kv, 1.f);
    }
    __syncthreads();
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      const int kc = k16 * 16 + 4 * mt4, r0 = 16 * mtile + mg;
      const uint2 ka = *reinterpret_cast<const uint2*>(&sK[r0 * 72 + kc]);
      const uint2 kb = *reinterpret_cast<const uint2*>(&sK[(r0 + 8) * 72 + kc]);
      const uint2 qa = *reinterpret_cast<const uint2*>(&sQ[r0 * 72 + kc]);
      const uint2 qb = *reinterpret_cast<const uint2*>(&sQ[(r0 + 8) * 72 + kc]);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int sr = (nhalf * 4 + nt) * 8 + mg;
        const uint2 bk = *reinterpret_cast<const uint2*>(&sK[sr * 72 + kc]);
        pf_mma16(kk[nt], ka.x, kb.x, ka.y, kb.y, bk.x, bk.y);
        pf_mma16(kq[nt], qa.x, qb.x, qa.y, qb.y, bk.x, bk.y);
      }
    }
  }
  float* aq = aqk + ((size_t)h * gridDim.y + c) * (PF_WC * PF_WC);
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int tr = 16 * mtile + mg + 8 * rr, sc = (nhalf * 4 + nt) * 8 + 2 * mt4;
      float2 ao;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int sj = sc + e;
        sAT[sj][tr] = (sj < tr) ? sb[tr] * expf(sg[tr] - sg[sj]) * kk[nt][2 * rr + e] : 0.f;
        (e == 0 ? ao.x : ao.y) = (sj <= tr) ? expf(sg[tr] - sg[sj]) * kq[nt][2 * rr + e] : 0.f;
      }
      *reinterpret_cast<float2*>(aq + tr * PF_WC + sc) = ao;
    }
  }
  __syncthreads();
  const int j = tid & 127;
  const bool isw = tid >= 128;
  float x[PF_WC];
#pragma unroll
  for (int t = 0; t < PF_WC; ++t) {
    float v = 0.f;
    if (t < tn) {
      const float* row = cv + (size_t)(m0 + t) * 8192;
      v = isw ? sb[t] * expf(sg[t]) * row[2048 + kh * 128 + j] : sb[t] * row[4096 + h * 128 + j];
    }
    x[t] = v;
  }
#pragma unroll
  for (int s = 0; s < PF_WC - 1; ++s) {
    const float xs = x[s];
#pragma unroll
    for (int t4 = (s + 1) & ~3; t4 < PF_WC; t4 += 4) {
      const float4 av = *reinterpret_cast<const float4*>(&sAT[s][t4]);
      if (t4 + 0 > s) x[t4 + 0] = fmaf(-av.x, xs, x[t4 + 0]);
      if (t4 + 1 > s) x[t4 + 1] = fmaf(-av.y, xs, x[t4 + 1]);
      if (t4 + 2 > s) x[t4 + 2] = fmaf(-av.z, xs, x[t4 + 2]);
      if (t4 + 3 > s) x[t4 + 3] = fmaf(-av.w, xs, x[t4 + 3]);
    }
  }
  float* dst = (isw ? wt : ut) + ((size_t)h * MS + m0) * 128 + j;
#pragma unroll
  for (int t = 0; t < PF_WC; ++t)
    if (t < tn) dst[(size_t)t * 128] = x[t];
  if (tid < tn) gl[(size_t)h * MS + m0 + tid] = sg[tid];
}

// K2 FP16 + 소프트웨어 프리페치 파이프라인: AB·C·D 모두 mma.m16n8k16(FP16, FP32 누산), S 원본 sr[2][2][4]는 FP32 레지스터 유지.
// 현재 슬라이스 mma 동안 다음 슬라이스 글로벌 메모리를 pre[4]로 선읽기해 DRAM 지연을 은폐한다. SMEM 27 KB. grid = 128, block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_gdn_chunk_f16(const float* __restrict__ cv, const float* __restrict__ ut, const float* __restrict__ wt,
                 const float* __restrict__ aqk, const float* __restrict__ gl, float* __restrict__ S,
                 float* __restrict__ o_out, int M, int MS) {
  __shared__ __align__(16) uint16_t sS[32 * 136];
  __shared__ __align__(16) uint16_t sX[128 * 72];  // AB: [128][36]×2(또는 40), C: [64][72], D: Kᵀ[128][72]
  __shared__ __align__(16) uint16_t sUT[32 * 72];
  __shared__ float sg[PF_WC];
  const int h = blockIdx.x >> 2, vs = blockIdx.x & 3, kh = h >> 1, tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  float* Sh = S + (size_t)h * 16384;
  float sr[2][2][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int n2 = 0; n2 < 2; ++n2) {
      const int k = 16 * warp + n2 * 8 + 2 * t;
      const int va = vs * 32 + mt * 16 + g, vb = va + 8;
      const float2 x0 = *reinterpret_cast<const float2*>(Sh + (k >> 2) * 512 + va * 4 + (k & 3));
      const float2 x1 = *reinterpret_cast<const float2*>(Sh + (k >> 2) * 512 + vb * 4 + (k & 3));
      sr[mt][n2][0] = x0.x; sr[mt][n2][1] = x0.y; sr[mt][n2][2] = x1.x; sr[mt][n2][3] = x1.y;
    }
  auto write_sS = [&]() {
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int n2 = 0; n2 < 2; ++n2) {
        const int k = 16 * warp + n2 * 8 + 2 * t, va = mt * 16 + g;
        const __half2 h0 = __floats2half2_rn(sr[mt][n2][0], sr[mt][n2][1]);
        const __half2 h1 = __floats2half2_rn(sr[mt][n2][2], sr[mt][n2][3]);
        *reinterpret_cast<uint32_t*>(&sS[va * 136 + k]) = *reinterpret_cast<const uint32_t*>(&h0);
        *reinterpret_cast<uint32_t*>(&sS[(va + 8) * 136 + k]) = *reinterpret_cast<const uint32_t*>(&h1);
      }
  };
  write_sS();
  const int nch = (M + PF_WC - 1) / PF_WC;
  const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 pre[4];
  float2 uu[2][4];
  float gpre = 0.f;
  // j = 0..3: AB k-슬라이스(32차원씩 4회), j = 4: Aqk(64×64), j = 5..6: K(32토큰씩 2회)
  auto fetch = [&](int c, int j) {
    const int m0 = c * PF_WC, tn = min(PF_WC, M - m0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + 256 * i;
      if (j < 4) {
        const int r = idx >> 3, k4 = idx & 7;
        if (r < PF_WC) pre[i] = r < tn ? *reinterpret_cast<const float4*>(wt + ((size_t)h * MS + m0 + r) * 128 + j * 32 + k4 * 4) : z4;
        else pre[i] = (r - PF_WC) < tn ? *reinterpret_cast<const float4*>(cv + (size_t)(m0 + r - PF_WC) * 8192 + kh * 128 + j * 32 + k4 * 4) : z4;
      } else if (j == 4) {
        pre[i] = reinterpret_cast<const float4*>(aqk + ((size_t)h * nch + c) * (PF_WC * PF_WC))[idx];
      } else {
        const int r = idx >> 5, k4 = idx & 31, tt = (j - 5) * 32 + r;
        pre[i] = tt < tn ? *reinterpret_cast<const float4*>(cv + (size_t)(m0 + tt) * 8192 + 2048 + kh * 128 + k4 * 4) : z4;
      }
    }
    if (j == 0) {
      if (warp < 4) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr)
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int tr = 16 * warp + g + 8 * rr;
            uu[rr][nt] = tr < tn ? *reinterpret_cast<const float2*>(ut + ((size_t)h * MS + m0 + tr) * 128 + vs * 32 + nt * 8 + 2 * t) : make_float2(0.f, 0.f);
          }
      }
      gpre = tid < tn ? gl[(size_t)h * MS + m0 + tid] : 0.f;
    }
  };
  auto stash = [&](int j, int tn) {
    const float gC = sg[tn - 1];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + 256 * i;
      if (j < 4) {
        const int r = idx >> 3, k4 = idx & 7;
        const float sc = r >= PF_WC ? expf(sg[r - PF_WC]) : 1.f;
        *reinterpret_cast<uint2*>(&sX[r * 40 + k4 * 4]) = pf_f4_to_h2x2(pre[i], sc);
      } else if (j == 4) {
        *reinterpret_cast<uint2*>(&sX[(idx >> 4) * 72 + (idx & 15) * 4]) = pf_f4_to_h2x2(pre[i], 1.f);
      } else {
        const int r = idx >> 5, k4 = idx & 31, tt = (j - 5) * 32 + r;
        const float sc = tt < tn ? expf(gC - sg[tt]) : 0.f;
        const __half h0 = __float2half_rn(pre[i].x * sc), h1 = __float2half_rn(pre[i].y * sc);
        const __half h2 = __float2half_rn(pre[i].z * sc), h3 = __float2half_rn(pre[i].w * sc);
        sX[(k4 * 4 + 0) * 40 + r] = *reinterpret_cast<const uint16_t*>(&h0);
        sX[(k4 * 4 + 1) * 40 + r] = *reinterpret_cast<const uint16_t*>(&h1);
        sX[(k4 * 4 + 2) * 40 + r] = *reinterpret_cast<const uint16_t*>(&h2);
        sX[(k4 * 4 + 3) * 40 + r] = *reinterpret_cast<const uint16_t*>(&h3);
      }
    }
  };
  fetch(0, 0);
  for (int c = 0; c < nch; ++c) {
    const int m0 = c * PF_WC, tn = min(PF_WC, M - m0);
    __syncthreads();
    if (tid < PF_WC) sg[tid] = gpre;
    __syncthreads();
    // ── AB: 32차원씩 4슬라이스(각 2스텝 mma16) + 프리페치
    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f; }
    for (int ks = 0; ks < 4; ++ks) {
      if (ks > 0) __syncthreads();
      stash(ks, tn);
      __syncthreads();
      fetch(c, ks + 1);
#pragma unroll
      for (int k16 = 0; k16 < 2; ++k16) {
        const int kc = k16 * 16 + 4 * t;
        const uint2 a02 = *reinterpret_cast<const uint2*>(&sX[(16 * warp + g) * 40 + kc]);
        const uint2 a13 = *reinterpret_cast<const uint2*>(&sX[(16 * warp + g + 8) * 40 + kc]);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const uint2 b01 = *reinterpret_cast<const uint2*>(&sS[(nt * 8 + g) * 136 + ks * 32 + kc]);
          pf_mma16(acc[nt], a02.x, a13.x, a02.y, a13.y, b01.x, b01.y);
        }
      }
    }
    if (warp < 4) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int v = nt * 8 + 2 * t, tr = 16 * warp + g;
        const __half u0 = __float2half_rn(uu[0][nt].x - acc[nt][0]);
        const __half u1 = __float2half_rn(uu[0][nt].y - acc[nt][1]);
        const __half u2 = __float2half_rn(uu[1][nt].x - acc[nt][2]);
        const __half u3 = __float2half_rn(uu[1][nt].y - acc[nt][3]);
        sUT[v * 72 + tr] = *reinterpret_cast<const uint16_t*>(&u0);
        sUT[(v + 1) * 72 + tr] = *reinterpret_cast<const uint16_t*>(&u1);
        sUT[v * 72 + tr + 8] = *reinterpret_cast<const uint16_t*>(&u2);
        sUT[(v + 1) * 72 + tr + 8] = *reinterpret_cast<const uint16_t*>(&u3);
      }
    }
    __syncthreads();
    // ── C: O += Aqk · U (warp 4..7) + K 전반(j=5) 프리페치
    stash(4, tn);
    __syncthreads();
    fetch(c, 5);
    if (warp >= 4) {
      const int mt = warp - 4;
      for (int s16 = 0; s16 <= mt; ++s16) {
        const int sc = s16 * 16 + 4 * t;
        const uint2 a02 = *reinterpret_cast<const uint2*>(&sX[(16 * mt + g) * 72 + sc]);
        const uint2 a13 = *reinterpret_cast<const uint2*>(&sX[(16 * mt + g + 8) * 72 + sc]);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const uint2 b01 = *reinterpret_cast<const uint2*>(&sUT[(nt * 8 + g) * 72 + sc]);
          pf_mma16(acc[nt], a02.x, a13.x, a02.y, a13.y, b01.x, b01.y);
        }
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int tr = 16 * mt + g, v = vs * 32 + nt * 8 + 2 * t;
        if (tr < tn) *reinterpret_cast<float2*>(o_out + (size_t)(m0 + tr) * 4096 + h * 128 + v) = make_float2(acc[nt][0], acc[nt][1]);
        if (tr + 8 < tn) *reinterpret_cast<float2*>(o_out + (size_t)(m0 + tr + 8) * 4096 + h * 128 + v) = make_float2(acc[nt][2], acc[nt][3]);
      }
    }
    // ── D: 32토큰씩 2슬라이스(각 2스텝 mma16) + 다음 슬라이스/다음 청크 프리페치
    const float gC = sg[tn - 1];
    const float eg = expf(gC);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int n2 = 0; n2 < 2; ++n2)
#pragma unroll
        for (int e = 0; e < 4; ++e) sr[mt][n2][e] *= eg;
    for (int ts = 0; ts < 2; ++ts) {
      __syncthreads();
      stash(5 + ts, tn);
      __syncthreads();
      if (ts == 0) fetch(c, 6);
      else if (c + 1 < nch) fetch(c + 1, 0);
#pragma unroll
      for (int k16 = 0; k16 < 2; ++k16) {
        const int lc = k16 * 16 + 4 * t;
        const int tc = ts * 32 + lc;
        uint2 b01[2];
#pragma unroll
        for (int n2 = 0; n2 < 2; ++n2) b01[n2] = *reinterpret_cast<const uint2*>(&sX[(16 * warp + n2 * 8 + g) * 40 + lc]);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          const uint2 a02 = *reinterpret_cast<const uint2*>(&sUT[(mt * 16 + g) * 72 + tc]);
          const uint2 a13 = *reinterpret_cast<const uint2*>(&sUT[(mt * 16 + g + 8) * 72 + tc]);
#pragma unroll
          for (int n2 = 0; n2 < 2; ++n2) pf_mma16(sr[mt][n2], a02.x, a13.x, a02.y, a13.y, b01[n2].x, b01[n2].y);
        }
      }
    }
    write_sS();
  }
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int n2 = 0; n2 < 2; ++n2) {
      const int k = 16 * warp + n2 * 8 + 2 * t;
      const int va = vs * 32 + mt * 16 + g, vb = va + 8;
      *reinterpret_cast<float2*>(Sh + (k >> 2) * 512 + va * 4 + (k & 3)) = make_float2(sr[mt][n2][0], sr[mt][n2][1]);
      *reinterpret_cast<float2*>(Sh + (k >> 2) * 512 + vb * 4 + (k & 3)) = make_float2(sr[mt][n2][2], sr[mt][n2][3]);
    }
}

// 6) pf_gdn_conv_norm: pf_gdn_conv + pf_gdn_norm 단일 융합(cvb 64MB 읽기+쓰기 왕복 및 30회 런치 제거).
//    blockIdx.y < 16(Q/K)은 블록 256스레드가 128차원 헤드 2개를 정확히 커버해 conv 직후 즉시 L2 정규화(+Q 1/√128).
//    grid = (ceil(M/64), 32), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_gdn_conv_norm(const float* __restrict__ qkv, const float* __restrict__ ring, const uint16_t* __restrict__ conv_w,
                 const int* __restrict__ meta, float* __restrict__ out, int M) {
  __shared__ float red[2][4];
  const int tid = threadIdx.x, lane = tid & 31;
  const int sub_h = tid >> 7, sub_w = (tid >> 5) & 3;
  const int by = blockIdx.y;
  const int c = by * 256 + tid;
  const int m0 = blockIdx.x * 64, m1 = min(M, m0 + 64);
  const int pos = meta[0];
  float h[3];
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    const int idx = m0 - 3 + r;
    h[r] = idx >= 0 ? qkv[(size_t)idx * 8192 + c] : ring[(size_t)((pos + idx) & 15) * 8192 + c];
  }
  const float w0 = q4c_bf16(conv_w, c * 4), w1 = q4c_bf16(conv_w, c * 4 + 1), w2 = q4c_bf16(conv_w, c * 4 + 2),
              w3 = q4c_bf16(conv_w, c * 4 + 3);
  const bool do_norm = (by < 16);
  const float qscale = (by < 8) ? (1.0f / sqrtf(128.0f)) : 1.0f;
  for (int m = m0; m < m1; ++m) {
    const float cur = qkv[(size_t)m * 8192 + c];
    float a = fmaf(w3, cur, fmaf(w2, h[2], fmaf(w1, h[1], w0 * h[0])));
    float val = q4c_silu(a);
    if (do_norm) {
      float ss = q4c_warp_sum(val * val);
      if (lane == 0) red[sub_h][sub_w] = ss;
      __syncthreads();
      const float gs = red[sub_h][0] + red[sub_h][1] + red[sub_h][2] + red[sub_h][3];
      val = val * (1.0f / sqrtf(gs + PF_EPS)) * qscale;
      __syncthreads();
    }
    out[(size_t)m * 8192 + c] = val;
    h[0] = h[1];
    h[1] = h[2];
    h[2] = cur;
  }
}

// 7) pf_gdn_gate_rot_i8: pf_gdn_gate(o, z → RMSNorm×sigmoid) + pf_rot_in2048_i8_4k(WHT2048 → s8+sx+sq) 단일 융합!
//    반워프(16스레드 × 8원소 = 128차원 헤드 1개) 셔플로 배리어·SMEM 없이 RMSNorm을 끝내고 즉시 레지스터에서 WHT+INT8 직출력.
//    gated 64MB 왕복 + 30회 런치 완전 제거. grid = (1, M), block = 256.
__device__ __forceinline__ float pf_halfwarp_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

extern "C" __global__ void __launch_bounds__(256)
pf_gdn_gate_rot_i8(const float* __restrict__ o_in, const float* __restrict__ z_in, const uint16_t* __restrict__ norm_w,
                   const uint32_t* __restrict__ sign_bits, int8_t* __restrict__ xq_out,
                   float* __restrict__ sx_out, float* __restrict__ sq_out) {
  __shared__ float sm[2048];
  __shared__ float red[8];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int nbase = (lane & 15) * 8;  // 128차원 헤드 내 오프셋(반워프 16스레드 × 8원소 = 128)
  const size_t r = blockIdx.y;
  o_in += r * 4096;
  z_in += r * 4096;
  xq_out += r * 4096;
  const int base = warp * 256 + lane * 8;
  const float sc = 1.0f / sqrtf(2048.0f);
  float nw[8];
  q4c_ldbf8(norm_w + nbase, nw);
  float v0[8], v1[8];
  // 블록 0 (0..2047)
  {
    float z0[8];
    q4c_ld8(o_in + base, v0);
    q4c_ld8(z_in + base, z0);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(v0[i], v0[i], ss);
    const float inv = 1.0f / sqrtf(pf_halfwarp_sum(ss) / 128.0f + PF_EPS);
#pragma unroll
    for (int i = 0; i < 8; ++i) v0[i] = v0[i] * inv * nw[i] * q4c_sigmoid(z0[i]);
    q4c_sign_in8(v0, sign_bits, base);
    q4c_wht_block<8>(v0, warp, lane, sm, 1);
  }
  // 블록 1 (2048..4095)
  const int base1 = 2048 + base;
  {
    float z1[8];
    q4c_ld8(o_in + base1, v1);
    q4c_ld8(z_in + base1, z1);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(v1[i], v1[i], ss);
    const float inv = 1.0f / sqrtf(pf_halfwarp_sum(ss) / 128.0f + PF_EPS);
#pragma unroll
    for (int i = 0; i < 8; ++i) v1[i] = v1[i] * inv * nw[i] * q4c_sigmoid(z1[i]);
    q4c_sign_in8(v1, sign_bits, base1);
    q4c_wht_block<8>(v1, warp, lane, sm, 1);
  }
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v0[i] *= sc;
    v1[i] *= sc;
    am = fmaxf(am, fmaxf(fabsf(v0[i]), fabsf(v1[i])));
  }
  am = q4c_warp_max(am);
  if (lane == 0) red[warp] = am;
  __syncthreads();
  am = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) am = fmaxf(am, red[w]);
  __syncthreads();
  const float invq = am > 0.f ? 127.0f / am : 0.f;
  int q0[8], q1[8], qs = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    q0[i] = __float2int_rn(v0[i] * invq);
    q1[i] = __float2int_rn(v1[i] * invq);
    qs += q0[i] + q1[i];
  }
  const uint32_t a0 = (uint32_t)(q0[0] & 255) | ((uint32_t)(q0[1] & 255) << 8) | ((uint32_t)(q0[2] & 255) << 16) | ((uint32_t)(q0[3] & 255) << 24);
  const uint32_t a1 = (uint32_t)(q0[4] & 255) | ((uint32_t)(q0[5] & 255) << 8) | ((uint32_t)(q0[6] & 255) << 16) | ((uint32_t)(q0[7] & 255) << 24);
  const uint32_t b0 = (uint32_t)(q1[0] & 255) | ((uint32_t)(q1[1] & 255) << 8) | ((uint32_t)(q1[2] & 255) << 16) | ((uint32_t)(q1[3] & 255) << 24);
  const uint32_t b1 = (uint32_t)(q1[4] & 255) | ((uint32_t)(q1[5] & 255) << 8) | ((uint32_t)(q1[6] & 255) << 16) | ((uint32_t)(q1[7] & 255) << 24);
  *reinterpret_cast<uint32_t*>(xq_out + (base & ~31) + pf_i8_pos(base & 31)) = a0;
  *reinterpret_cast<uint32_t*>(xq_out + (base & ~31) + pf_i8_pos((base + 4) & 31)) = a1;
  *reinterpret_cast<uint32_t*>(xq_out + (base1 & ~31) + pf_i8_pos(base1 & 31)) = b0;
  *reinterpret_cast<uint32_t*>(xq_out + (base1 & ~31) + pf_i8_pos((base1 + 4) & 31)) = b1;
  const float ws = q4c_warp_sum((float)qs);
  if (lane == 0) red[warp] = ws;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += red[w];
    sx_out[r] = am / 127.0f;
    sq_out[r] = total;
  }
}
