// `qwen4_fitq_plain_sm86` — Qwen4 plain8 GEMV(RT/TC/split-K).
// qwen4_fitq_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 qwen4_fitq_common.cuh.
// 호스트는 `cubin_registry::SPLIT_GROUPS`로 `qwen4_fitq_sm86` 그룹의 모듈 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "qwen4_fitq_common.cuh"

// 바이트 k(0..3)를 정확한 fp32 값 u(0..255)로 변환(매직 넘버 2^23 | u 에서 2^23 을 뺀다).
template <int K>
__device__ __forceinline__ float q4_byte_f32(uint32_t w) {
  return __int_as_float(__byte_perm(w, 0x4B000000u, 0x7440 | K)) - 8388608.0f;
}

// ───────────────────────────── plain8 / BF16 GEMV (행당 WPR 워프) ─────────────────────────────

// WPR: 행당 워프 수(1,2,4,8). 블록 = 8 워프 = 8/WPR 행. K%16==0 (plain8), K%8==0 (bf16).
template <int WPR, int MT>
__device__ __forceinline__ void q4_gemv_plain8(const float* __restrict__ x, const uint8_t* __restrict__ u8,
                                               const __half* __restrict__ s_row, float* __restrict__ y,
                                               int N, int K, int M) {
  __shared__ float red[8][MT];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int rpb = 8 / WPR;
  const int row = blockIdx.x * rpb + warp / WPR;
  const int sub = warp % WPR;
  const int m0 = blockIdx.y * MT;
  float acc[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = 0.f;
  if (row < N) {
    const uint4* wrow = reinterpret_cast<const uint4*>(u8 + (size_t)row * K);
    const int chunks = K >> 4;
#pragma unroll 4
    for (int c = sub * 32 + lane; c < chunks; c += 32 * WPR) {
      const uint4 w = __ldg(wrow + c);
      float f[16];
      f[0] = q4_byte_f32<0>(w.x) - 128.0f;  f[1] = q4_byte_f32<1>(w.x) - 128.0f;
      f[2] = q4_byte_f32<2>(w.x) - 128.0f;  f[3] = q4_byte_f32<3>(w.x) - 128.0f;
      f[4] = q4_byte_f32<0>(w.y) - 128.0f;  f[5] = q4_byte_f32<1>(w.y) - 128.0f;
      f[6] = q4_byte_f32<2>(w.y) - 128.0f;  f[7] = q4_byte_f32<3>(w.y) - 128.0f;
      f[8] = q4_byte_f32<0>(w.z) - 128.0f;  f[9] = q4_byte_f32<1>(w.z) - 128.0f;
      f[10] = q4_byte_f32<2>(w.z) - 128.0f; f[11] = q4_byte_f32<3>(w.z) - 128.0f;
      f[12] = q4_byte_f32<0>(w.w) - 128.0f; f[13] = q4_byte_f32<1>(w.w) - 128.0f;
      f[14] = q4_byte_f32<2>(w.w) - 128.0f; f[15] = q4_byte_f32<3>(w.w) - 128.0f;
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        if (m0 + m < M) {
          const float* xp = x + (size_t)(m0 + m) * K + (size_t)c * 16;
          float a = acc[m];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float4 xv = q4_ldx4(xp + 4 * q);
            a = fmaf(f[4 * q], xv.x, fmaf(f[4 * q + 1], xv.y, fmaf(f[4 * q + 2], xv.z, fmaf(f[4 * q + 3], xv.w, a))));
          }
          acc[m] = a;
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const float s = q4_warp_sum(acc[m]);
    if (lane == 0) red[warp][m] = s;
  }
  __syncthreads();
  const int t = threadIdx.x;
  if (t < rpb * MT) {
    const int r = t / MT;
    const int m = t - r * MT;
    const int orow = blockIdx.x * rpb + r;
    if (orow < N && m0 + m < M) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < WPR; ++w) s += red[r * WPR + w][m];
      y[(size_t)(m0 + m) * N + orow] = s * __half2float(__ldg(s_row + orow));
    }
  }
}

template <int WPR, int MT>
__device__ __forceinline__ void q4_gemv_bf16(const float* __restrict__ x, const uint16_t* __restrict__ wt,
                                             float* __restrict__ y, int N, int K, int M) {
  __shared__ float red[8][MT];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int rpb = 8 / WPR;
  const int row = blockIdx.x * rpb + warp / WPR;
  const int sub = warp % WPR;
  const int m0 = blockIdx.y * MT;
  float acc[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) acc[m] = 0.f;
  if (row < N) {
    const uint4* wrow = reinterpret_cast<const uint4*>(wt + (size_t)row * K);
    const int chunks = K >> 3;
#pragma unroll 4
    for (int c = sub * 32 + lane; c < chunks; c += 32 * WPR) {
      const uint4 w = __ldg(wrow + c);
      float f[8];
      f[0] = __uint_as_float(w.x << 16); f[1] = __uint_as_float(w.x & 0xFFFF0000u);
      f[2] = __uint_as_float(w.y << 16); f[3] = __uint_as_float(w.y & 0xFFFF0000u);
      f[4] = __uint_as_float(w.z << 16); f[5] = __uint_as_float(w.z & 0xFFFF0000u);
      f[6] = __uint_as_float(w.w << 16); f[7] = __uint_as_float(w.w & 0xFFFF0000u);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        if (m0 + m < M) {
          const float* xp = x + (size_t)(m0 + m) * K + (size_t)c * 8;
          const float4 xa = q4_ldx4(xp);
          const float4 xb = q4_ldx4(xp + 4);
          float a = acc[m];
          a = fmaf(f[0], xa.x, fmaf(f[1], xa.y, fmaf(f[2], xa.z, fmaf(f[3], xa.w, a))));
          a = fmaf(f[4], xb.x, fmaf(f[5], xb.y, fmaf(f[6], xb.z, fmaf(f[7], xb.w, a))));
          acc[m] = a;
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const float s = q4_warp_sum(acc[m]);
    if (lane == 0) red[warp][m] = s;
  }
  __syncthreads();
  const int t = threadIdx.x;
  if (t < rpb * MT) {
    const int r = t / MT;
    const int m = t - r * MT;
    const int orow = blockIdx.x * rpb + r;
    if (orow < N && m0 + m < M) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < WPR; ++w) s += red[r * WPR + w][m];
      y[(size_t)(m0 + m) * N + orow] = s;
    }
  }
}

#define Q4_ROW_KERNELS(WPR)                                                                         \
  extern "C" __global__ void __launch_bounds__(256) qwen4_fitq_gemv_plain8_w##WPR##_m1(             \
      const float* __restrict__ x, const uint8_t* __restrict__ u8, const __half* __restrict__ sr,   \
      float* __restrict__ y, int N, int K, int M) {                                                 \
    q4_gemv_plain8<WPR, 1>(x, u8, sr, y, N, K, M);                                                  \
  }                                                                                                 \
  extern "C" __global__ void __launch_bounds__(256) qwen4_fitq_gemv_plain8_w##WPR##_m4(             \
      const float* __restrict__ x, const uint8_t* __restrict__ u8, const __half* __restrict__ sr,   \
      float* __restrict__ y, int N, int K, int M) {                                                 \
    q4_gemv_plain8<WPR, 4>(x, u8, sr, y, N, K, M);                                                  \
  }                                                                                                 \
  extern "C" __global__ void __launch_bounds__(256) qwen4_gemv_bf16_f32_w##WPR##_m1(                \
      const float* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ y, int N,    \
      int K, int M) {                                                                               \
    q4_gemv_bf16<WPR, 1>(x, w, y, N, K, M);                                                         \
  }                                                                                                 \
  extern "C" __global__ void __launch_bounds__(256) qwen4_gemv_bf16_f32_w##WPR##_m4(                \
      const float* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ y, int N,    \
      int K, int M) {                                                                               \
    q4_gemv_bf16<WPR, 4>(x, w, y, N, K, M);                                                         \
  }                                                                                                 \
  extern "C" __global__ void __launch_bounds__(256) qwen4_fitq_gemv_plain8_w##WPR##_m8(             \
      const float* __restrict__ x, const uint8_t* __restrict__ u8, const __half* __restrict__ sr,   \
      float* __restrict__ y, int N, int K, int M) {                                                 \
    q4_gemv_plain8<WPR, 8>(x, u8, sr, y, N, K, M);                                                  \
  }                                                                                                 \
  extern "C" __global__ void __launch_bounds__(256) qwen4_gemv_bf16_f32_w##WPR##_m8(                \
      const float* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ y, int N,    \
      int K, int M) {                                                                               \
    q4_gemv_bf16<WPR, 8>(x, w, y, N, K, M);                                                         \
  }

Q4_ROW_KERNELS(1)

Q4_ROW_KERNELS(2)

Q4_ROW_KERNELS(4)

Q4_ROW_KERNELS(8)

// ───────────────────────────── plain8 M=8 레지스터 타일(R행 공유) ─────────────────────────────
// 일반 `_m8`는 가중치 청크(16 B)마다 x 8행 × float4 4개 = 32 LDG를 다시 읽어 L1 대역이 병목이다(16 FMA/LDG 대신 4).
// 여기서는 워프 하나가 연속 R행을 맡아 x 청크를 1회 적재해 R행 가중치에 재사용한다(FMA/LDG 비 ×R).
// 행·토큰별 누산 순서는 q4_gemv_plain8<WPR,8>과 같아 비트 단위로 일치한다. 블록 = 8워프, 행 R·(8/WPR)개.
template <int WPR, int R>
__device__ __forceinline__ void q4_gemv_plain8_rt8(const float* __restrict__ x, const uint8_t* __restrict__ u8,
                                                   const __half* __restrict__ s_row, float* __restrict__ y, int N,
                                                   int K, int M) {
  __shared__ float red[8][R][8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int rpb = (8 / WPR) * R;
  const int grp = warp / WPR;
  const int sub = warp % WPR;
  const int row0 = blockIdx.x * rpb + grp * R;
  float acc[R][8];
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int m = 0; m < 8; ++m) acc[r][m] = 0.f;
  }
  const int chunks = K >> 4;
#pragma unroll 2
  for (int c = sub * 32 + lane; c < chunks; c += 32 * WPR) {
    float f[R][16];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int row = row0 + r;
      const uint4 w = (row < N) ? __ldg(reinterpret_cast<const uint4*>(u8 + (size_t)row * K) + c) : make_uint4(128, 128, 128, 128);
      q4c_unpack_u8x16(w, f[r]);
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < M) {
        const float* xp = x + (size_t)m * K + (size_t)c * 16;
        const float4 x0 = q4_ldx4(xp), x1 = q4_ldx4(xp + 4), x2 = q4_ldx4(xp + 8), x3 = q4_ldx4(xp + 12);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          float a = acc[r][m];
          a = fmaf(f[r][0], x0.x, fmaf(f[r][1], x0.y, fmaf(f[r][2], x0.z, fmaf(f[r][3], x0.w, a))));
          a = fmaf(f[r][4], x1.x, fmaf(f[r][5], x1.y, fmaf(f[r][6], x1.z, fmaf(f[r][7], x1.w, a))));
          a = fmaf(f[r][8], x2.x, fmaf(f[r][9], x2.y, fmaf(f[r][10], x2.z, fmaf(f[r][11], x2.w, a))));
          a = fmaf(f[r][12], x3.x, fmaf(f[r][13], x3.y, fmaf(f[r][14], x3.z, fmaf(f[r][15], x3.w, a))));
          acc[r][m] = a;
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const float sum = q4_warp_sum(acc[r][m]);
      if (lane == 0) red[warp][r][m] = sum;
    }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < rpb * 8; idx += 256) {
    const int lr = idx >> 3, m = idx & 7;
    const int orow = blockIdx.x * rpb + lr;
    if (orow < N && m < M) {
      const int g = lr / R, r = lr % R;
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < WPR; ++w) sum += red[g * WPR + w][r][m];
      y[(size_t)m * N + orow] = sum * __half2float(__ldg(s_row + orow));
    }
  }
}

#define Q4_PLAIN8_RT_KERNEL(WPR)                                                                    \
  extern "C" __global__ void __launch_bounds__(256) qwen4_fitq_gemv_plain8_w##WPR##_r4_m8(         \
      const float* __restrict__ x, const uint8_t* __restrict__ u8, const __half* __restrict__ sr,   \
      float* __restrict__ y, int N, int K, int M) {                                                 \
    q4_gemv_plain8_rt8<WPR, 4>(x, u8, sr, y, N, K, M);                                              \
  }

Q4_PLAIN8_RT_KERNEL(1)

Q4_PLAIN8_RT_KERNEL(2)

Q4_PLAIN8_RT_KERNEL(4)

Q4_PLAIN8_RT_KERNEL(8)

// ───────────────────────────── Tensor Core M≤8 GEMV (plain8 / BF16) ─────────────────────────────
// dflash2 검증 커널과 같은 레이아웃: 레인 (g=lane>>2, t=lane&3). plain8은 64열 청크에서 레인 t가 16연속
// 바이트(16열)를 읽고 s=0..3의 4바이트를 mma k 위치에 쓴다(64열 청크 = 4 mma × hi/lo).
// A 가중치 = 행 g/g+8, B 활성 = 토큰 g의 같은 열, C = 행 g/g+8 × 토큰 2t/2t+1.
template <int TILES, int KW, int SS, bool SPLIT, bool FUSE_KG = false>
__device__ __forceinline__ void q4_gemv_plain8_tc_body(const float* __restrict__ x, const uint8_t* __restrict__ u8,
                                                       const __half* __restrict__ s_row, float* __restrict__ y,
                                                       int N, int K, int M, const float* __restrict__ kg_vh = nullptr,
                                                       const float* __restrict__ kg_u = nullptr) {
  constexpr int NW = TILES * KW;
  constexpr int SLAB = KW * SS;
  constexpr int XS = SLAB + 4;
  constexpr int NC = SS / 64;
  constexpr int GR = NC < 4 ? NC : 4;
  constexpr int GPI = NC / GR;
  __shared__ __align__(16) __half xh[8][XS];
#if Q4_TC_LO
  __shared__ __align__(16) __half xl[8][XS];
#endif
  __shared__ float red[NW][32][4];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int tile = warp / KW, kw = warp % KW;
  const int row0 = ((int)blockIdx.x * TILES + tile) * 16;
  const bool active = row0 < N;
  const int klen = K / (int)gridDim.y;
  const int kbase = (int)blockIdx.y * klen;
  const int Kp = klen / KW;
  const int NIT = klen / SLAB;
  const int rA = min(row0 + g, N - 1), rB = min(row0 + g + 8, N - 1);
  const uint8_t* pA = u8 + (size_t)rA * K + kbase + (size_t)kw * Kp + 16 * t;
  const uint8_t* pB = u8 + (size_t)rB * K + kbase + (size_t)kw * Kp + 16 * t;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  uint4 wa[GR], wb[GR], na[GR], nb[GR];
#pragma unroll
  for (int c = 0; c < GR; ++c) {
    wa[c] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    wb[c] = wa[c];
    if (active) {
      wa[c] = __ldg(reinterpret_cast<const uint4*>(pA + (size_t)c * 64));
      wb[c] = __ldg(reinterpret_cast<const uint4*>(pB + (size_t)c * 64));
    }
  }
  const int fcount = 8 * (SLAB / 4);
  for (int it = 0; it < NIT; ++it) {
    __syncthreads();
#pragma unroll 1
    for (int f = tid; f < fcount; f += NW * 32) {
      const int token = f / (SLAB / 4);
      const int cl = (f % (SLAB / 4)) * 4;
      const int kk = cl / SS;
      const int j = cl - kk * SS;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (token < M) v = __ldg(reinterpret_cast<const float4*>(x + (size_t)token * K + kbase + (size_t)kk * Kp + (size_t)it * SS + j));
#if Q4_TC_LO
      uint32_t h0, h1, l0, l1;
      q4_tc_hl4(v, h0, h1, l0, l1);
      *reinterpret_cast<uint2*>(&xh[token][cl]) = make_uint2(h0, h1);
      *reinterpret_cast<uint2*>(&xl[token][cl]) = make_uint2(l0, l1);
#else
      uint32_t h0, h1;
      q4_tc_h4(v, h0, h1);
      *reinterpret_cast<uint2*>(&xh[token][cl]) = make_uint2(h0, h1);
#endif
    }
    __syncthreads();
#pragma unroll 1
    for (int gs = 0; gs < GPI; ++gs) {
      int ngs = gs + 1, nit = it;
      if (ngs == GPI) {
        ngs = 0;
        ++nit;
      }
      const bool has_next = active && nit < NIT;
#pragma unroll
      for (int c = 0; c < GR; ++c) {
        na[c] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        nb[c] = na[c];
        if (has_next) {
          const size_t off = (size_t)nit * SS + (size_t)(ngs * GR + c) * 64;
          na[c] = __ldg(reinterpret_cast<const uint4*>(pA + off));
          nb[c] = __ldg(reinterpret_cast<const uint4*>(pB + off));
        }
      }
      if (active) {
#pragma unroll
        for (int c = 0; c < GR; ++c) {
          const uint32_t wav[4] = {wa[c].x, wa[c].y, wa[c].z, wa[c].w};
          const uint32_t wbv[4] = {wb[c].x, wb[c].y, wb[c].z, wb[c].w};
          const int colbase = kw * SS + (gs * GR + c) * 64 + 16 * t;
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const int col = colbase + 4 * s;
            const uint2 bh = *reinterpret_cast<const uint2*>(&xh[g][col]);
            const uint32_t a0 = q4_tc_u8pair_f16(wav[s], 0x5140u);
            const uint32_t a1 = q4_tc_u8pair_f16(wbv[s], 0x5140u);
            const uint32_t a2 = q4_tc_u8pair_f16(wav[s], 0x5342u);
            const uint32_t a3 = q4_tc_u8pair_f16(wbv[s], 0x5342u);
            q4_tc_mma(acc, a0, a1, a2, a3, bh.x, bh.y);
#if Q4_TC_LO
            const uint2 bl = *reinterpret_cast<const uint2*>(&xl[g][col]);
            q4_tc_mma(acc, a0, a1, a2, a3, bl.x, bl.y);
#endif
          }
        }
      }
#pragma unroll
      for (int c = 0; c < GR; ++c) {
        wa[c] = na[c];
        wb[c] = nb[c];
      }
    }
  }
  if (KW > 1) {
    if (kw > 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) red[warp][lane][i] = acc[i];
    }
    __syncthreads();
    if (kw == 0) {
#pragma unroll
      for (int w = 1; w < KW; ++w) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] += red[tile * KW + w][lane][i];
      }
    }
  }
  if (kw == 0 && active) {
    const int ra_ = row0 + g, rb_ = ra_ + 8;
    const int n0 = 2 * t, n1 = n0 + 1;
    if (SPLIT) {
      float* po = y + (size_t)blockIdx.y * M * N;
      if (n0 < M) {
        po[(size_t)n0 * N + ra_] = acc[0];
        po[(size_t)n0 * N + rb_] = acc[2];
      }
      if (n1 < M) {
        po[(size_t)n1 * N + ra_] = acc[1];
        po[(size_t)n1 * N + rb_] = acc[3];
      }
    } else {
      const float sa_ = __half2float(__ldg(s_row + ra_));
      const float sb_ = __half2float(__ldg(s_row + rb_));
      if constexpr (FUSE_KG) {
        const float uA = __ldg(kg_u + ra_);
        const float uB = __ldg(kg_u + rb_);
        if (n0 < M) {
          const float vh0 = __ldg(kg_vh + n0);
          y[(size_t)n0 * N + ra_] = fmaf(vh0, uA, acc[0] * sa_);
          y[(size_t)n0 * N + rb_] = fmaf(vh0, uB, acc[2] * sb_);
        }
        if (n1 < M) {
          const float vh1 = __ldg(kg_vh + n1);
          y[(size_t)n1 * N + ra_] = fmaf(vh1, uA, acc[1] * sa_);
          y[(size_t)n1 * N + rb_] = fmaf(vh1, uB, acc[3] * sb_);
        }
      } else {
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
}

#define Q4_PLAIN8_TC_KERNEL(NAME, TILES, KW, SS, SPLIT)                                       \
  extern "C" __global__ void __launch_bounds__((TILES) * (KW) * 32)                          \
      qwen4_fitq_gemv_plain8_tc_##NAME##_m8(const float* __restrict__ x,                      \
                                            const uint8_t* __restrict__ u8,                   \
                                            const __half* __restrict__ sr,                    \
                                            float* __restrict__ y, int N, int K, int M) {     \
    q4_gemv_plain8_tc_body<TILES, KW, SS, SPLIT>(x, u8, sr, y, N, K, M);                      \
  }

Q4_PLAIN8_TC_KERNEL(t4k1_s1024, 4, 1, 1024, false)

Q4_PLAIN8_TC_KERNEL(t4k1_s256, 4, 1, 256, false)

Q4_PLAIN8_TC_KERNEL(t1k4_s256, 1, 4, 256, false)

Q4_PLAIN8_TC_KERNEL(t1k16_s64, 1, 16, 64, false)

Q4_PLAIN8_TC_KERNEL(t1k4_s256_split, 1, 4, 256, true)

Q4_PLAIN8_TC_KERNEL(t2k4_s256_split, 2, 4, 256, true)

// lm_head(plain8) + KO-Gate rank-1 1커널 융합: apply_ko_gate 별도 커널(7.95 MB R+W + 7,760× dot 중복) 완전 제거!
extern "C" __global__ void __launch_bounds__(128)
qwen4_fitq_gemv_plain8_tc_t4k1_s1024_kg_m8(const float* __restrict__ x, const uint8_t* __restrict__ u8,
                                           const __half* __restrict__ sr, float* __restrict__ y,
                                           const float* __restrict__ kg_vh, const float* __restrict__ kg_u,
                                           int N, int K, int M) {
  q4_gemv_plain8_tc_body<4, 1, 1024, false, true>(x, u8, sr, y, N, K, M, kg_vh, kg_u);
}

// Step 3A: HC down [256, 8192] plain8 split-K=8 + 즉석 4점 H_4 버터플라이 융합!
// xr_h2048[m][s*2048 + j] (H_2048 완료)를 로드할 때 4스트림 H_4를 레지스터에서 즉석 계산해 H_8192 완성.
// grid = (N/32 = 8, 8), block = 256 (TILES=2, KW=4: 워프 kw가 스트림 s=kw의 ks*256..+255 담당).
extern "C" __global__ void __launch_bounds__(256)
qwen4_fitq_gemv_plain8_tc_h4_split_m8(const float* __restrict__ xr_h2048, const uint8_t* __restrict__ u8,
                                      float* __restrict__ part, int N, int M) {
  constexpr int XS = 1028;
  __shared__ __align__(16) __half xh[8][XS];
#if Q4_TC_LO
  __shared__ __align__(16) __half xl[8][XS];
#endif
  __shared__ float red[8][32][4];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int tile = warp >> 2, kw = warp & 3;
  const int row0 = ((int)blockIdx.x * 2 + tile) * 16;
  const int ks = (int)blockIdx.y;
  const int coff = ks * 256;
  const int rA = min(row0 + g, N - 1), rB = min(row0 + g + 8, N - 1);
  // 256열 × 4스트림 = 1024열 중 워프 kw가 스트림 kw의 [coff .. coff+255]를 담당
  const uint8_t* pA = u8 + (size_t)rA * 8192 + (size_t)kw * 2048 + coff + 16 * t;
  const uint8_t* pB = u8 + (size_t)rB * 8192 + (size_t)kw * 2048 + coff + 16 * t;
  uint4 wa[4], wb[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    wa[c] = __ldg(reinterpret_cast<const uint4*>(pA + c * 64));
    wb[c] = __ldg(reinterpret_cast<const uint4*>(pB + c * 64));
  }
  // 8토큰 × 64개 float4 (= 512) → 스레드당 2개씩 4스트림 동시 로드 + 즉석 H_4 버터플라이
  for (int f = tid; f < 512; f += 256) {
    const int m = f >> 6;
    const int j4 = (f & 63) * 4;
    if (m < M) {
      const float* xm = xr_h2048 + (size_t)m * 8192 + coff + j4;
      const float4 x0 = __ldg(reinterpret_cast<const float4*>(xm));
      const float4 x1 = __ldg(reinterpret_cast<const float4*>(xm + 2048));
      const float4 x2 = __ldg(reinterpret_cast<const float4*>(xm + 4096));
      const float4 x3 = __ldg(reinterpret_cast<const float4*>(xm + 6144));
      const float4 a0 = make_float4(x0.x + x1.x, x0.y + x1.y, x0.z + x1.z, x0.w + x1.w);
      const float4 a1 = make_float4(x0.x - x1.x, x0.y - x1.y, x0.z - x1.z, x0.w - x1.w);
      const float4 b0 = make_float4(x2.x + x3.x, x2.y + x3.y, x2.z + x3.z, x2.w + x3.w);
      const float4 b1 = make_float4(x2.x - x3.x, x2.y - x3.y, x2.z - x3.z, x2.w - x3.w);
      const float4 yv[4] = {
          make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w),
          make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w),
          make_float4(a0.x - b0.x, a0.y - b0.y, a0.z - b0.z, a0.w - b0.w),
          make_float4(a1.x - b1.x, a1.y - b1.y, a1.z - b1.z, a1.w - b1.w),
      };
#pragma unroll
      for (int s = 0; s < 4; ++s) {
#if Q4_TC_LO
        uint32_t h0, h1, l0, l1;
        q4_tc_hl4(yv[s], h0, h1, l0, l1);
        *reinterpret_cast<uint2*>(&xh[m][s * 256 + j4]) = make_uint2(h0, h1);
        *reinterpret_cast<uint2*>(&xl[m][s * 256 + j4]) = make_uint2(l0, l1);
#else
        uint32_t h0, h1;
        q4_tc_h4(yv[s], h0, h1);
        *reinterpret_cast<uint2*>(&xh[m][s * 256 + j4]) = make_uint2(h0, h1);
#endif
      }
    } else {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        *reinterpret_cast<uint2*>(&xh[m][s * 256 + j4]) = make_uint2(0u, 0u);
#if Q4_TC_LO
        *reinterpret_cast<uint2*>(&xl[m][s * 256 + j4]) = make_uint2(0u, 0u);
#endif
      }
    }
  }
  __syncthreads();
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint32_t wav[4] = {wa[c].x, wa[c].y, wa[c].z, wa[c].w};
    const uint32_t wbv[4] = {wb[c].x, wb[c].y, wb[c].z, wb[c].w};
    const int colbase = kw * 256 + c * 64 + 16 * t;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int col = colbase + 4 * s;
      const uint2 bh = *reinterpret_cast<const uint2*>(&xh[g][col]);
      const uint32_t a0 = q4_tc_u8pair_f16(wav[s], 0x5140u);
      const uint32_t a1 = q4_tc_u8pair_f16(wbv[s], 0x5140u);
      const uint32_t a2 = q4_tc_u8pair_f16(wav[s], 0x5342u);
      const uint32_t a3 = q4_tc_u8pair_f16(wbv[s], 0x5342u);
      q4_tc_mma(acc, a0, a1, a2, a3, bh.x, bh.y);
#if Q4_TC_LO
      const uint2 bl = *reinterpret_cast<const uint2*>(&xl[g][col]);
      q4_tc_mma(acc, a0, a1, a2, a3, bl.x, bl.y);
#endif
    }
  }
  if (kw > 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) red[warp][lane][i] = acc[i];
  }
  __syncthreads();
  if (kw == 0) {
#pragma unroll
    for (int w = 1; w < 4; ++w) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] += red[tile * 4 + w][lane][i];
    }
    const int ra_ = row0 + g, rb_ = ra_ + 8;
    const int n0 = 2 * t, n1 = n0 + 1;
    float* po = part + (size_t)ks * M * N;
    if (n0 < M) {
      po[(size_t)n0 * N + ra_] = acc[0];
      po[(size_t)n0 * N + rb_] = acc[2];
    }
    if (n1 < M) {
      po[(size_t)n1 * N + ra_] = acc[1];
      po[(size_t)n1 * N + rb_] = acc[3];
    }
  }
}

// split-K plain8 부분합(KS부)을 s_row 스케일과 함께 결정적 순서로 합산한다. grid = M, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_fitq_plain8_splitk_reduce_m8(const float* __restrict__ part, const __half* __restrict__ s_row,
                                   float* __restrict__ y, int N, int M, int KS) {
  const int m = blockIdx.x;
  if (m >= M) return;
  for (int row = threadIdx.x; row < N; row += 256) {
    float s = 0.f;
    for (int ks = 0; ks < KS; ++ks) s += part[((size_t)ks * M + m) * N + row];
    y[(size_t)m * N + row] = s * __half2float(__ldg(s_row + row));
  }
}

// 2) Plain8 Tensor Core M≤16 (가중치 1회 로드·언팩 → acc0 + acc1, SMEM ≤ 41 KiB).
template <int TILES, int KW, int SS, bool SPLIT>
__device__ __forceinline__ void q4_gemv_plain8_tc_m16_body(const float* __restrict__ x, const uint8_t* __restrict__ u8,
                                                           const __half* __restrict__ s_row, float* __restrict__ y,
                                                           int N, int K, int M) {
  constexpr int NW = TILES * KW;
  constexpr int SLAB = KW * SS;
  constexpr int XS = SLAB + 4;
  constexpr int NC = SS / 64;
  constexpr int GR = NC < 2 ? NC : 2;
  constexpr int GPI = NC / GR;
  __shared__ __align__(16) __half xh[16][XS];
  __shared__ __align__(16) __half xl[16][XS];
  __shared__ float red[NW][32][8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int tile = warp / KW, kw = warp % KW;
  const int row0 = ((int)blockIdx.x * TILES + tile) * 16;
  const bool active = row0 < N;
  const int klen = K / (int)gridDim.y;
  const int kbase = (int)blockIdx.y * klen;
  const int Kp = klen / KW;
  const int NIT = klen / SLAB;
  const int rA = min(row0 + g, N - 1), rB = min(row0 + g + 8, N - 1);
  const uint8_t* pA = u8 + (size_t)rA * K + kbase + (size_t)kw * Kp + 16 * t;
  const uint8_t* pB = u8 + (size_t)rB * K + kbase + (size_t)kw * Kp + 16 * t;
  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};
  uint4 wa[GR], wb[GR], na[GR], nb[GR];
#pragma unroll
  for (int c = 0; c < GR; ++c) {
    wa[c] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    wb[c] = wa[c];
    if (active) {
      wa[c] = __ldg(reinterpret_cast<const uint4*>(pA + (size_t)c * 64));
      wb[c] = __ldg(reinterpret_cast<const uint4*>(pB + (size_t)c * 64));
    }
  }
  const int fcount = 16 * (SLAB / 4);
  for (int it = 0; it < NIT; ++it) {
    __syncthreads();
#pragma unroll 1
    for (int f = tid; f < fcount; f += NW * 32) {
      const int token = f / (SLAB / 4);
      const int cl = (f % (SLAB / 4)) * 4;
      const int kk = cl / SS;
      const int j = cl - kk * SS;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (token < M) v = __ldg(reinterpret_cast<const float4*>(x + (size_t)token * K + kbase + (size_t)kk * Kp + (size_t)it * SS + j));
      uint32_t h0, h1, l0, l1;
      q4_tc_hl4(v, h0, h1, l0, l1);
      *reinterpret_cast<uint2*>(&xh[token][cl]) = make_uint2(h0, h1);
      *reinterpret_cast<uint2*>(&xl[token][cl]) = make_uint2(l0, l1);
    }
    __syncthreads();
#pragma unroll 1
    for (int gs = 0; gs < GPI; ++gs) {
      int ngs = gs + 1, nit = it;
      if (ngs == GPI) { ngs = 0; ++nit; }
      const bool has_next = active && nit < NIT;
#pragma unroll
      for (int c = 0; c < GR; ++c) {
        na[c] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
        nb[c] = na[c];
        if (has_next) {
          const size_t off = (size_t)nit * SS + (size_t)(ngs * GR + c) * 64;
          na[c] = __ldg(reinterpret_cast<const uint4*>(pA + off));
          nb[c] = __ldg(reinterpret_cast<const uint4*>(pB + off));
        }
      }
      if (active) {
#pragma unroll
        for (int c = 0; c < GR; ++c) {
          const uint32_t wav[4] = {wa[c].x, wa[c].y, wa[c].z, wa[c].w};
          const uint32_t wbv[4] = {wb[c].x, wb[c].y, wb[c].z, wb[c].w};
          const int colbase = kw * SS + (gs * GR + c) * 64 + 16 * t;
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const int col = colbase + 4 * s;
            const uint32_t a0 = q4_tc_u8pair_f16(wav[s], 0x5140u);
            const uint32_t a1 = q4_tc_u8pair_f16(wbv[s], 0x5140u);
            const uint32_t a2 = q4_tc_u8pair_f16(wav[s], 0x5342u);
            const uint32_t a3 = q4_tc_u8pair_f16(wbv[s], 0x5342u);
            const uint2 bh0 = *reinterpret_cast<const uint2*>(&xh[g][col]);
            const uint2 bl0 = *reinterpret_cast<const uint2*>(&xl[g][col]);
            q4_tc_mma(acc0, a0, a1, a2, a3, bh0.x, bh0.y);
            q4_tc_mma(acc0, a0, a1, a2, a3, bl0.x, bl0.y);
            if (M > 8) {
              const uint2 bh1 = *reinterpret_cast<const uint2*>(&xh[g + 8][col]);
              const uint2 bl1 = *reinterpret_cast<const uint2*>(&xl[g + 8][col]);
              q4_tc_mma(acc1, a0, a1, a2, a3, bh1.x, bh1.y);
              q4_tc_mma(acc1, a0, a1, a2, a3, bl1.x, bl1.y);
            }
          }
        }
      }
#pragma unroll
      for (int c = 0; c < GR; ++c) { wa[c] = na[c]; wb[c] = nb[c]; }
    }
  }
  if (KW > 1) {
    if (kw > 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        red[warp][lane][i] = acc0[i];
        red[warp][lane][4 + i] = acc1[i];
      }
    }
    __syncthreads();
    if (kw == 0) {
#pragma unroll
      for (int w = 1; w < KW; ++w) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          acc0[i] += red[tile * KW + w][lane][i];
          acc1[i] += red[tile * KW + w][lane][4 + i];
        }
      }
    }
  }
  if (kw == 0 && active) {
    const int ra_ = row0 + g, rb_ = ra_ + 8;
    const int n0 = 2 * t, n1 = n0 + 1;
    if constexpr (SPLIT) {
      float* po = y + (size_t)blockIdx.y * M * N;
      if (n0 < M) { po[(size_t)n0 * N + ra_] = acc0[0]; po[(size_t)n0 * N + rb_] = acc0[2]; }
      if (n1 < M) { po[(size_t)n1 * N + ra_] = acc0[1]; po[(size_t)n1 * N + rb_] = acc0[3]; }
      if (n0 + 8 < M) { po[(size_t)(n0 + 8) * N + ra_] = acc1[0]; po[(size_t)(n0 + 8) * N + rb_] = acc1[2]; }
      if (n1 + 8 < M) { po[(size_t)(n1 + 8) * N + ra_] = acc1[1]; po[(size_t)(n1 + 8) * N + rb_] = acc1[3]; }
    } else {
      const float sa_ = __half2float(__ldg(s_row + ra_));
      const float sb_ = __half2float(__ldg(s_row + rb_));
      if (n0 < M) { y[(size_t)n0 * N + ra_] = acc0[0] * sa_; y[(size_t)n0 * N + rb_] = acc0[2] * sb_; }
      if (n1 < M) { y[(size_t)n1 * N + ra_] = acc0[1] * sa_; y[(size_t)n1 * N + rb_] = acc0[3] * sb_; }
      if (n0 + 8 < M) { y[(size_t)(n0 + 8) * N + ra_] = acc1[0] * sa_; y[(size_t)(n0 + 8) * N + rb_] = acc1[2] * sb_; }
      if (n1 + 8 < M) { y[(size_t)(n1 + 8) * N + ra_] = acc1[1] * sa_; y[(size_t)(n1 + 8) * N + rb_] = acc1[3] * sb_; }
    }
  }
}

#define Q4_PLAIN8_TC_M16_KERNEL(NAME, TILES, KW, SS, SPLIT)                                     \
  extern "C" __global__ void __launch_bounds__((TILES) * (KW) * 32)                             \
      qwen4_fitq_gemv_plain8_tc_##NAME##_m16(const float* __restrict__ x,                       \
                                             const uint8_t* __restrict__ u8,                    \
                                             const __half* __restrict__ sr,                     \
                                             float* __restrict__ y, int N, int K, int M) {      \
    q4_gemv_plain8_tc_m16_body<TILES, KW, SS, SPLIT>(x, u8, sr, y, N, K, M);                    \
  }

Q4_PLAIN8_TC_M16_KERNEL(t4k1_s512, 4, 1, 512, false)

Q4_PLAIN8_TC_M16_KERNEL(t4k1_s256, 4, 1, 256, false)

Q4_PLAIN8_TC_M16_KERNEL(t1k4_s128, 1, 4, 128, false)

Q4_PLAIN8_TC_M16_KERNEL(t2k4_s128_split, 2, 4, 128, true)
