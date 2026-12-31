// `qwen4_fitq_gemv_sm86` — Qwen4 FITQ 티어 GEMV(t2..t6, M=1/4/8/16).
// qwen4_fitq_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 qwen4_fitq_common.cuh.
// 호스트는 `cubin_registry::SPLIT_GROUPS`로 `qwen4_fitq_sm86` 그룹의 모듈 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "qwen4_fitq_common.cuh"

template <int T, int MT, int NW>
__device__ __forceinline__ void q4_gemv_tier(const float* __restrict__ x, const uint32_t* __restrict__ streams,
                                             const __half* __restrict__ s_row, float* __restrict__ y, int N,
                                             int K, int M, float unit) {
  q4_gemv_tier_at<T, MT, NW>(x, streams, s_row, y, N, K, M, unit, blockIdx.y * MT);
}

#define Q4_TIER_KERNEL(T, NAME, NW, MT)                                                            \
  extern "C" __global__ void __launch_bounds__(NW * 32)                                            \
      qwen4_fitq_gemv_##NAME##_w##NW##_m##MT(const float* __restrict__ x,                          \
                                             const uint32_t* __restrict__ st,                      \
                                             const __half* __restrict__ sr, float* __restrict__ y, \
                                             int N, int K, int M, float unit) {                    \
    q4_gemv_tier<T, MT, NW>(x, st, sr, y, N, K, M, unit);                                          \
  }

#define Q4_TIER_KERNELS(T, NAME)                                                                   \
  Q4_TIER_KERNEL(T, NAME, 8, 1) Q4_TIER_KERNEL(T, NAME, 8, 4)                                      \
  Q4_TIER_KERNEL(T, NAME, 16, 1) Q4_TIER_KERNEL(T, NAME, 16, 4)                                    \
  Q4_TIER_KERNEL(T, NAME, 32, 1)  /* NW=32는 1024스레드(레지스터 64개 상한)라 M 청크 4 변형은 spill -> 제외 */

Q4_TIER_KERNELS(0, t2)

Q4_TIER_KERNELS(1, t2p5)

Q4_TIER_KERNELS(2, t3)

Q4_TIER_KERNELS(3, t3p5)

Q4_TIER_KERNELS(4, t4)

Q4_TIER_KERNELS(5, t5)

Q4_TIER_KERNELS(6, t6)

// M≤8 packed GEMV Tensor Core(m16n8k16 f16, fp32 누산). 가중치 16x16 타일을 워프가 디코드해
// `mma.m16n8k16` 한 번(가중치 행 16 × 토큰 8 × K 16)으로 16×16 타일을 처리한다.
// 레인 (g=lane>>2, t=lane&3): A = 행 g/g+8의 열 4t..4t+3(스텝 lane/lane+32 그대로), B = 토큰 g의 열 4t..4t+3.
// 정수 가중치(q−floor(c))는 f16 정확, x는 hi/lo 분할, 소수부 frac·Σx 보정은 스칼라 FP32 유지.
template <int T, int NW>
__device__ __forceinline__ void q4_gemv_tier_tc_m8(const float* __restrict__ x, const uint32_t* __restrict__ streams,
                                                   const __half* __restrict__ s_row, float* __restrict__ y, int N,
                                                   int K, int M, float unit) {
  typedef Q4Tier<T> TR;
  __shared__ float red[NW][32][4];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int blk = blockIdx.x;
  const int tc = K >> 4;
  const Q4Step sa = q4_make_step<T>(lane);
  const Q4Step sb = q4_make_step<T>(lane + 32);
  const __half2 subh = __float2half2_rn((float)(1024 + TR::CFL));
  const uint32_t sub2 = *reinterpret_cast<const uint32_t*>(&subh);
  const float frac = TR::FRAC;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  float xs = 0.f;
  const uint32_t* base = streams + (size_t)blk * tc * TR::W;
  const bool active_g = g < M;
  for (int j = warp; j < tc; j += NW) {
    const uint32_t* tile = base + (size_t)j * TR::W;
    const uint32_t ra = q4_decode_step<T>(tile, sa);
    const uint32_t rb = q4_decode_step<T>(tile, sb);
    const uint32_t a0 = q4_tc_pair_f16(ra, 0x5140u, sub2);
    const uint32_t a1 = q4_tc_pair_f16(rb, 0x5140u, sub2);
    const uint32_t a2 = q4_tc_pair_f16(ra, 0x5342u, sub2);
    const uint32_t a3 = q4_tc_pair_f16(rb, 0x5342u, sub2);
    float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (active_g) xv = q4_ldx4(x + (size_t)g * K + (size_t)j * 16 + 4 * t);
    xs += (xv.x + xv.y) + (xv.z + xv.w);
#if Q4_TC_LO
    uint32_t bh0, bh1, bl0, bl1;
    q4_tc_hl4(xv, bh0, bh1, bl0, bl1);
    q4_tc_mma(acc, a0, a1, a2, a3, bh0, bh1);
    q4_tc_mma(acc, a0, a1, a2, a3, bl0, bl1);
#else
    uint32_t bh0, bh1;
    q4_tc_h4(xv, bh0, bh1);
    q4_tc_mma(acc, a0, a1, a2, a3, bh0, bh1);
#endif
  }
  xs += __shfl_xor_sync(0xffffffffu, xs, 1);
  xs += __shfl_xor_sync(0xffffffffu, xs, 2);
  const int n0 = 2 * t, n1 = n0 + 1;
  const float xs0 = __shfl_sync(0xffffffffu, xs, n0 * 4);
  const float xs1 = __shfl_sync(0xffffffffu, xs, n1 * 4);
  acc[0] = fmaf(-frac, xs0, acc[0]);
  acc[1] = fmaf(-frac, xs1, acc[1]);
  acc[2] = fmaf(-frac, xs0, acc[2]);
  acc[3] = fmaf(-frac, xs1, acc[3]);
  if (NW > 1) {
    if (warp > 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) red[warp][lane][i] = acc[i];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int w = 1; w < NW; ++w) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] += red[w][lane][i];
      }
    }
  }
  if (warp == 0) {
    const int ra_ = blk * 16 + g, rb_ = ra_ + 8;
    if (ra_ < N) {
      const float sa_ = unit * __half2float(__ldg(s_row + ra_));
      const float sb_ = unit * __half2float(__ldg(s_row + rb_));
      if (n0 < M) {
        y[(size_t)n0 * N + ra_] = acc[0] * sa_;
        y[(size_t)n0 * N + rb_] = acc[2] * sb_;
      }
      if (n1 < M) {
        y[(size_t)n1 * N + ra_] = acc[1] * sa_;
        y[(size_t)n1 * N + rb_] = acc[3] * sb_;
      }
    }
  }
}

#define Q4_TIER_KERNEL_M8(T, NAME, NW)                                                             \
  extern "C" __global__ void __launch_bounds__(NW * 32, 1)                                       \
      qwen4_fitq_gemv_##NAME##_w##NW##_m8(const float* __restrict__ x,                             \
                                          const uint32_t* __restrict__ st,                         \
                                          const __half* __restrict__ sr, float* __restrict__ y,    \
                                          int N, int K, int M, float unit) {                       \
    q4_gemv_tier_tc_m8<T, NW>(x, st, sr, y, N, K, M, unit);                                         \
  }

#define Q4_TIER_KERNELS_M8(T, NAME) Q4_TIER_KERNEL_M8(T, NAME, 8) Q4_TIER_KERNEL_M8(T, NAME, 16)

Q4_TIER_KERNELS_M8(0, t2)

Q4_TIER_KERNELS_M8(1, t2p5)

Q4_TIER_KERNELS_M8(2, t3)

Q4_TIER_KERNELS_M8(3, t3p5)

Q4_TIER_KERNELS_M8(4, t4)

Q4_TIER_KERNELS_M8(5, t5)

Q4_TIER_KERNELS_M8(6, t6)

// ═════════════════════════════════════════════════════════════════════════════
// Phase B: M≤16 트리 검증창 Weight-Stationary Tensor Core GEMV 커널
// (가중치 1회 로드·언팩으로 토큰 0..7 + 8..15 동시 처리, spill 0 B 보장)
// ═════════════════════════════════════════════════════════════════════════════

// 1) Dense Packed M≤16 (가중치 1회 언팩 → acc0[0..7] + acc1[8..15]). grid = (N/16), block = NW*32.
template <int T, int NW>
__device__ __forceinline__ void q4_gemv_tier_tc_m16(const float* __restrict__ x, const uint32_t* __restrict__ streams,
                                                    const __half* __restrict__ s_row, float* __restrict__ y, int N,
                                                    int K, int M, float unit) {
  typedef Q4Tier<T> TR;
  __shared__ float red[NW][32][8];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int blk = blockIdx.x;
  const int tc = K >> 4;
  const Q4Step sa = q4_make_step<T>(lane);
  const Q4Step sb = q4_make_step<T>(lane + 32);
  const __half2 subh = __float2half2_rn((float)(1024 + TR::CFL));
  const uint32_t sub2 = *reinterpret_cast<const uint32_t*>(&subh);
  const float frac = TR::FRAC;
  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};
  float xs0_l = 0.f, xs1_l = 0.f;
  const uint32_t* base = streams + (size_t)blk * tc * TR::W;
  const bool act0 = g < M;
  const bool act1 = (g + 8) < M;
  for (int j = warp; j < tc; j += NW) {
    const uint32_t* tile = base + (size_t)j * TR::W;
    const uint32_t ra = q4_decode_step<T>(tile, sa);
    const uint32_t rb = q4_decode_step<T>(tile, sb);
    const uint32_t a0 = q4_tc_pair_f16(ra, 0x5140u, sub2);
    const uint32_t a1 = q4_tc_pair_f16(rb, 0x5140u, sub2);
    const uint32_t a2 = q4_tc_pair_f16(ra, 0x5342u, sub2);
    const uint32_t a3 = q4_tc_pair_f16(rb, 0x5342u, sub2);
    const size_t col = (size_t)j * 16 + 4 * t;
    float4 xv0 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (act0) xv0 = q4_ldx4(x + (size_t)g * K + col);
    xs0_l += (xv0.x + xv0.y) + (xv0.z + xv0.w);
    uint32_t bh0, bh1, bl0, bl1;
    q4_tc_hl4(xv0, bh0, bh1, bl0, bl1);
    q4_tc_mma(acc0, a0, a1, a2, a3, bh0, bh1);
    q4_tc_mma(acc0, a0, a1, a2, a3, bl0, bl1);
    if (M > 8) {
      float4 xv1 = make_float4(0.f, 0.f, 0.f, 0.f);
      if (act1) xv1 = q4_ldx4(x + (size_t)(g + 8) * K + col);
      xs1_l += (xv1.x + xv1.y) + (xv1.z + xv1.w);
      q4_tc_hl4(xv1, bh0, bh1, bl0, bl1);
      q4_tc_mma(acc1, a0, a1, a2, a3, bh0, bh1);
      q4_tc_mma(acc1, a0, a1, a2, a3, bl0, bl1);
    }
  }
  xs0_l += __shfl_xor_sync(0xffffffffu, xs0_l, 1);
  xs0_l += __shfl_xor_sync(0xffffffffu, xs0_l, 2);
  xs1_l += __shfl_xor_sync(0xffffffffu, xs1_l, 1);
  xs1_l += __shfl_xor_sync(0xffffffffu, xs1_l, 2);
  const int n0 = 2 * t, n1 = n0 + 1;
  const float s0a = __shfl_sync(0xffffffffu, xs0_l, n0 * 4);
  const float s0b = __shfl_sync(0xffffffffu, xs0_l, n1 * 4);
  const float s1a = __shfl_sync(0xffffffffu, xs1_l, n0 * 4);
  const float s1b = __shfl_sync(0xffffffffu, xs1_l, n1 * 4);
  acc0[0] = fmaf(-frac, s0a, acc0[0]); acc0[1] = fmaf(-frac, s0b, acc0[1]);
  acc0[2] = fmaf(-frac, s0a, acc0[2]); acc0[3] = fmaf(-frac, s0b, acc0[3]);
  acc1[0] = fmaf(-frac, s1a, acc1[0]); acc1[1] = fmaf(-frac, s1b, acc1[1]);
  acc1[2] = fmaf(-frac, s1a, acc1[2]); acc1[3] = fmaf(-frac, s1b, acc1[3]);
  if (NW > 1) {
    if (warp > 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        red[warp][lane][i] = acc0[i];
        red[warp][lane][4 + i] = acc1[i];
      }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int w = 1; w < NW; ++w) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          acc0[i] += red[w][lane][i];
          acc1[i] += red[w][lane][4 + i];
        }
      }
    }
  }
  if (warp == 0) {
    const int ra_ = blk * 16 + g, rb_ = ra_ + 8;
    if (ra_ < N) {
      const float sa_ = unit * __half2float(__ldg(s_row + ra_));
      const float sb_ = unit * __half2float(__ldg(s_row + rb_));
      if (n0 < M) { y[(size_t)n0 * N + ra_] = acc0[0] * sa_; y[(size_t)n0 * N + rb_] = acc0[2] * sb_; }
      if (n1 < M) { y[(size_t)n1 * N + ra_] = acc0[1] * sa_; y[(size_t)n1 * N + rb_] = acc0[3] * sb_; }
      if (n0 + 8 < M) { y[(size_t)(n0 + 8) * N + ra_] = acc1[0] * sa_; y[(size_t)(n0 + 8) * N + rb_] = acc1[2] * sb_; }
      if (n1 + 8 < M) { y[(size_t)(n1 + 8) * N + ra_] = acc1[1] * sa_; y[(size_t)(n1 + 8) * N + rb_] = acc1[3] * sb_; }
    }
  }
}

#define Q4_TIER_M16_KERNEL(T, NAME, NW)                                                               \
  extern "C" __global__ void __launch_bounds__(NW * 32)                                               \
      qwen4_fitq_gemv_##NAME##_w##NW##_m16(const float* __restrict__ x,                               \
                                           const uint32_t* __restrict__ st,                           \
                                           const __half* __restrict__ sr, float* __restrict__ y,      \
                                           int N, int K, int M, float unit) {                         \
    q4_gemv_tier_tc_m16<T, NW>(x, st, sr, y, N, K, M, unit);                                          \
  }

#define Q4_TIER_M16_KERNELS(T, NAME) Q4_TIER_M16_KERNEL(T, NAME, 8) Q4_TIER_M16_KERNEL(T, NAME, 16)

Q4_TIER_M16_KERNELS(0, t2)

Q4_TIER_M16_KERNELS(1, t2p5)

Q4_TIER_M16_KERNELS(2, t3)

Q4_TIER_M16_KERNELS(3, t3p5)

Q4_TIER_M16_KERNELS(4, t4)

Q4_TIER_M16_KERNELS(5, t5)

Q4_TIER_M16_KERNELS(6, t6)
