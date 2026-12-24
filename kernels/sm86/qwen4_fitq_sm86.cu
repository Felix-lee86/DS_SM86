// Qwen4 FITQ 1.0 sm_86 커널 모음 (Muse-Glimmer `fitq_sm86.cu`와 완전히 분리된 신규 파일).
//
// 핵심 항등식(가중치 역회전 0회):
//   W = diag(s_out) * H_out * W_rot * H_in * diag(s_in)
//   y = W x = diag(s_out) * H_out * ( W_rot * ( H_in * (diag(s_in) * x) ) )
// 따라서 입력 x만 1회 회전(`qwen4_rht_in_f32`) -> 회전 기저 GEMV -> 출력 y_rot만 1회 역회전
// (`qwen4_rht_out_f32`)한다. 회전 기저 GEMV는 `FORMAT.md` §6 코덱 7종을 타일(16x16) 단위로
// 레지스터에서 직접 언팩한다(`qwen4_fitq_ref.rs`와 비트 단위 동일한 언팩 수식).
//
// 커널 목록(전부 extern "C", sm_86, spill 0 B 목표):
//   qwen4_rht_in_f32 / qwen4_rht_out_f32          : FWHT 입력/출력 회전(부호 포함)
//   qwen4_fitq_gemv_{t2,..,t6}_w{8,16,32}_m{1,4} : packed 회전 기저 GEMV(워프 수 NW, M 청크 1/4; w32는 m1만)
//   qwen4_fitq_gemv_plain8_w{1,2,4,8}_{m1,m4}     : plain8 회전 기저 GEMV
//   qwen4_gemv_bf16_f32_w{1,2,4,8}_{m1,m4}        : exact BF16 GEMV
//   qwen4_apply_ko_gate_f32                       : KO-Gate rank-r 로짓 가산
//
// 호스트(`qwen4_fitq_gpu.rs`)가 M>4이면 grid.y로 m-청크를 나눠 launch한다.

#include <cuda_fp16.h>
#include <stdint.h>

// ───────────────────────────── 공통 헬퍼 ─────────────────────────────

__device__ __forceinline__ uint32_t q4_syav_k(int i) {
  i &= 3;
  return i == 0 ? 0x229C08B7u : i == 1 ? 0x1721C301u : i == 2 ? 0x1CBE79B1u : 0xEF93FDEDu;
}
__device__ __forceinline__ uint32_t q4_k0(int i) {
  i &= 3;
  return i == 0 ? 0xA4B0A0D3u : i == 1 ? 0x56A38BFBu : i == 2 ? 0x67BC822Du : 0xED744423u;
}
__device__ __forceinline__ uint32_t q4_k1(int i) {
  i &= 3;
  return i == 0 ? 0xCA260199u : i == 1 ? 0xE0A3BAE7u : i == 2 ? 0x30541CA5u : 0x6764AA37u;
}

// 바이트 k(0..3)를 정확한 fp32 값 u(0..255)로 변환(매직 넘버 2^23 | u 에서 2^23 을 뺀다).
template <int K>
__device__ __forceinline__ float q4_byte_f32(uint32_t w) {
  return __int_as_float(__byte_perm(w, 0x4B000000u, 0x7440 | K)) - 8388608.0f;
}

// 바이트 k를 (2^23 + u) 부동소수로 변환(2^23 보정은 호출측이 한 번의 FADD로 처리).
template <int K>
__device__ __forceinline__ float q4_byte_raw(uint32_t w) {
  return __int_as_float(__byte_perm(w, 0x4B000000u, 0x7440 | K));
}

__device__ __forceinline__ float q4_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float4 q4_ldx4(const float* p) {
  return __ldg(reinterpret_cast<const float4*>(p));
}

// ───────────────────────────── FWHT 회전 ─────────────────────────────

// y[r, blk*rot + i] = scale * H_rot( sign[blk*rot + i] * x[r, blk*rot + i] )   (rot == 1이면 단순 복사)
// grid = (K/rot, M), block = max(32, min(1024, rot/2)), 동적 smem = rot*4 바이트(<= 32 KiB).
extern "C" __global__ void __launch_bounds__(1024)
qwen4_rht_in_f32(const float* __restrict__ x, const uint32_t* __restrict__ sign_bits,
                 float* __restrict__ y, int K, int rot, float scale) {
  extern __shared__ float q4_sm[];
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  const size_t off = (size_t)blockIdx.y * K + (size_t)blockIdx.x * rot;
  const int gbase = blockIdx.x * rot;
  if (rot == 1) {
    if (tid == 0) y[off] = x[off];
    return;
  }
  for (int i = tid; i < rot; i += nt) {
    const float v = x[off + i];
    const int gi = gbase + i;
    const uint32_t neg = (__ldg(sign_bits + (gi >> 5)) >> (gi & 31)) & 1u;
    q4_sm[i] = neg ? -v : v;
  }
  __syncthreads();
  for (int h = 1; h < rot; h <<= 1) {
    for (int p = tid; p < (rot >> 1); p += nt) {
      const int i = ((p & ~(h - 1)) << 1) | (p & (h - 1));
      const float a = q4_sm[i];
      const float b = q4_sm[i + h];
      q4_sm[i] = a + b;
      q4_sm[i + h] = a - b;
    }
    __syncthreads();
  }
  for (int i = tid; i < rot; i += nt) y[off + i] = q4_sm[i] * scale;
}

// y[r, blk*rot + i] = sign_out[blk*rot + i] * scale * H_rot( x[r, blk*rot + ..] ), rot == 128 전용(그 외 1은 복사).
// 워프 1개가 128 블록 1개를 처리(레인당 4원소, 레인 간 butterfly는 shfl_xor, 동기화 불필요).
// grid = ceil(M*(N/128)/4), block = 128.
extern "C" __global__ void __launch_bounds__(128)
qwen4_rht_out_f32(const float* __restrict__ x, const uint32_t* __restrict__ sign_bits,
                  float* __restrict__ y, int N, int M, int rot, float scale) {
  const int lane = threadIdx.x & 31;
  const int wid = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (rot == 1) {
    const int total = M * N;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) y[i] = x[i];
    return;
  }
  const int nb = N >> 7;  // 행당 128 블록 수
  if (wid >= M * nb) return;
  const int row = wid / nb;
  const int blk = wid - row * nb;
  const size_t off = (size_t)row * N + (size_t)blk * 128 + 4 * lane;
  float4 v4 = __ldg(reinterpret_cast<const float4*>(x + off));
  float v0 = v4.x, v1 = v4.y, v2 = v4.z, v3 = v4.w;
  // h = 1, 2 : 레인 내부
  float a, b;
  a = v0; b = v1; v0 = a + b; v1 = a - b;
  a = v2; b = v3; v2 = a + b; v3 = a - b;
  a = v0; b = v2; v0 = a + b; v2 = a - b;
  a = v1; b = v3; v1 = a + b; v3 = a - b;
  // h = 4..64 : 레인 비트 0..4
#pragma unroll
  for (int s = 0; s < 5; ++s) {
    const bool upper = (lane >> s) & 1;
    const float o0 = __shfl_xor_sync(0xffffffffu, v0, 1 << s);
    const float o1 = __shfl_xor_sync(0xffffffffu, v1, 1 << s);
    const float o2 = __shfl_xor_sync(0xffffffffu, v2, 1 << s);
    const float o3 = __shfl_xor_sync(0xffffffffu, v3, 1 << s);
    v0 = upper ? (o0 - v0) : (v0 + o0);
    v1 = upper ? (o1 - v1) : (v1 + o1);
    v2 = upper ? (o2 - v2) : (v2 + o2);
    v3 = upper ? (o3 - v3) : (v3 + o3);
  }
  const int gi = blk * 128 + 4 * lane;
  const uint32_t nib = (__ldg(sign_bits + (gi >> 5)) >> (gi & 31)) & 0xFu;
  float4 o;
  o.x = (nib & 1u ? -v0 : v0) * scale;
  o.y = (nib & 2u ? -v1 : v1) * scale;
  o.z = (nib & 4u ? -v2 : v2) * scale;
  o.w = (nib & 8u ? -v3 : v3) * scale;
  *reinterpret_cast<float4*>(y + off) = o;
}

// ───────────────────────────── packed 타일 GEMV ─────────────────────────────

template <int T> struct Q4Tier;
//                      KS_C FB   L   W  SC DEL   centre
#define Q4_DEF_TIER(ID, KSC, FB_, L_, W_, SC_, DEL_, CEN)                      \
  template <> struct Q4Tier<ID> {                                              \
    static constexpr int KS_C = KSC, FB = FB_, L = L_, W = W_, SC = SC_, DEL = DEL_; \
    static constexpr bool SPLIT = (FB_ > 0);                                   \
    static constexpr int WC = (FB_ > 0) ? ((64 * KSC + 31) / 32) : W_;         \
    static __device__ __forceinline__ float centre() { return CEN; }           \
  };
Q4_DEF_TIER(0, 8, 0, 32, 16, 1, 0, 32347.0f / 256.0f)   // t2
Q4_DEF_TIER(1, 10, 0, 32, 20, 1, 0, 32347.0f / 256.0f)  // t2p5
Q4_DEF_TIER(2, 12, 0, 32, 24, 1, 0, 32347.0f / 256.0f)  // t3
Q4_DEF_TIER(3, 6, 2, 24, 28, 1, 4, 21.0f)               // t3p5
Q4_DEF_TIER(4, 8, 2, 32, 32, 1, 4, 28.5f)               // t4
Q4_DEF_TIER(5, 8, 3, 32, 40, 4, 7, 114.5f)              // t5
Q4_DEF_TIER(6, 8, 4, 32, 48, 4, 3, 112.5f)              // t6

struct Q4Step {
  int w0, w1, sh;
  uint32_t k0, k1;
  int fw0, fs0, fw1, fs1;
  uint32_t fm0, fm1;
};

// 스텝 t(0..63)의 비트 창/상수 위치. 레인당 2회(t=lane, lane+32)만 계산되고 타일 루프에서 재사용한다.
template <int T>
__device__ __forceinline__ Q4Step q4_make_step(int t) {
  typedef Q4Tier<T> TR;
  Q4Step s;
  const int total = TR::WC * 32;
  const int end = ((t + 1) * TR::KS_C) % total;
  const int start = (end + total - TR::L) % total;
  s.w0 = start >> 5;
  s.sh = start & 31;
  s.w1 = (s.w0 + 1 == TR::WC) ? 0 : s.w0 + 1;
  s.fw0 = s.fw1 = 0;
  s.fs0 = s.fs1 = 0;
  s.fm0 = s.fm1 = 0;
  if (TR::SPLIT) {
    s.k0 = q4_k0(t);
    s.k1 = q4_k1(t);
    if (TR::FB == 2) {
      s.fw0 = t >> 2; s.fs0 = 2 * (t & 3); s.fm0 = 0x03030303u;
    } else if (TR::FB == 4) {
      s.fw0 = t >> 1; s.fs0 = 4 * (t & 1); s.fm0 = 0x0F0F0F0Fu;
    } else {  // FB == 3 : 8스텝 그룹이 3워드
      const int g3 = 3 * (t >> 3);
      switch (t & 7) {
        case 0: s.fw0 = g3;     s.fs0 = 0; s.fm0 = 0x07070707u; break;
        case 1: s.fw0 = g3;     s.fs0 = 3; s.fm0 = 0x07070707u; break;
        case 2: s.fw0 = g3 + 1; s.fs0 = 0; s.fm0 = 0x07070707u; break;
        case 3: s.fw0 = g3 + 1; s.fs0 = 3; s.fm0 = 0x07070707u; break;
        case 4: s.fw0 = g3 + 2; s.fs0 = 0; s.fm0 = 0x07070707u; break;
        case 5: s.fw0 = g3 + 2; s.fs0 = 3; s.fm0 = 0x07070707u; break;
        case 6:
          s.fw0 = g3;     s.fs0 = 6; s.fm0 = 0x03030303u;
          s.fw1 = g3 + 1; s.fs1 = 4; s.fm1 = 0x04040404u;
          break;
        default:
          s.fw0 = g3 + 1; s.fs0 = 7; s.fm0 = 0x01010101u;
          s.fw1 = g3 + 2; s.fs1 = 5; s.fm1 = 0x06060606u;
          break;
      }
    }
  } else {
    s.k0 = q4_syav_k(t);
    s.k1 = 0;
  }
  return s;
}

// 타일의 스텝 하나(4값, 바이트당 q)를 언팩한다.
template <int T>
__device__ __forceinline__ uint32_t q4_decode_step(const uint32_t* __restrict__ tile, const Q4Step& s) {
  typedef Q4Tier<T> TR;
  const uint32_t a = __ldg(tile + s.w0);
  const uint32_t b = __ldg(tile + s.w1);
  uint32_t x = __funnelshift_l(b, a, s.sh);
  if (!TR::SPLIT) {
    const uint32_t r1 = x * s.k0;
    return ((r1 & 0x87878787u) * 0x11u) + r1;
  }
  if (TR::L == 24) x >>= 8;
  const uint32_t a2 = x * s.k0;
  uint32_t c = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4) & 0x0F0F0F0Fu);
  if (T != 3) {
    const uint32_t b2 = x * s.k1;
    c += b2 & 0x0F0F0F0Fu;
  }
  uint32_t f = (__ldg(tile + TR::WC + s.fw0) >> s.fs0) & s.fm0;
  if (TR::FB == 3) f |= (__ldg(tile + TR::WC + s.fw1) >> s.fs1) & s.fm1;
  return (uint32_t)TR::SC * c + (uint32_t)TR::DEL * f;
}

// grid = (N/16, ceil(M/MT)), block = NW*32(NW 워프가 K 타일 열을 나눠 처리, smem 리덕션).
// 레인 l: 스텝 t=l(행 l/4, 열 4*(l%4)..+3)과 t=l+32(행 l/4+8) -> 레인 간 의존 없이 타일을 소비.
// 역양자화: w = (q - floor(c)) 를 정확한 fp32로 만들고(매직 2^23), 소수부 frac = c - floor(c)는
// 타일 x 합 Σx에 한 번만 곱해 뺀다: Σ(q-c)x = Σ(q-floor(c))x - frac·Σx  (항상 중심화된 값끼리 연산 -> 상쇄 오차 없음).
template <int T, int MT, int NW>
__device__ __forceinline__ void q4_gemv_tier(const float* __restrict__ x,
                                             const uint32_t* __restrict__ streams,
                                             const __half* __restrict__ s_row, float* __restrict__ y,
                                             int N, int K, int M, float unit) {
  typedef Q4Tier<T> TR;
  __shared__ float red[NW][16][MT];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int blk = blockIdx.x;
  const int m0 = blockIdx.y * MT;
  const int tc = K >> 4;
  const Q4Step sa = q4_make_step<T>(lane);
  const Q4Step sb = q4_make_step<T>(lane + 32);
  const float cen = TR::centre();
  const float cfl = floorf(cen);
  const float frac = cen - cfl;
  const float cmag = 8388608.0f + cfl;
  const int c0 = (lane & 3) * 4;
  float accA[MT], accB[MT], xsum[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) { accA[m] = 0.f; accB[m] = 0.f; xsum[m] = 0.f; }
  const uint32_t* base = streams + (size_t)blk * tc * TR::W;
#pragma unroll 4
  for (int j = warp; j < tc; j += NW) {
    const uint32_t* tile = base + (size_t)j * TR::W;
    const uint32_t ra = q4_decode_step<T>(tile, sa);
    const uint32_t rb = q4_decode_step<T>(tile, sb);
    const float wa0 = q4_byte_raw<0>(ra) - cmag, wa1 = q4_byte_raw<1>(ra) - cmag;
    const float wa2 = q4_byte_raw<2>(ra) - cmag, wa3 = q4_byte_raw<3>(ra) - cmag;
    const float wb0 = q4_byte_raw<0>(rb) - cmag, wb1 = q4_byte_raw<1>(rb) - cmag;
    const float wb2 = q4_byte_raw<2>(rb) - cmag, wb3 = q4_byte_raw<3>(rb) - cmag;
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      if (m0 + m < M) {
        const float4 xv = q4_ldx4(x + (size_t)(m0 + m) * K + (size_t)j * 16 + c0);
        accA[m] = fmaf(wa0, xv.x, fmaf(wa1, xv.y, fmaf(wa2, xv.z, fmaf(wa3, xv.w, accA[m]))));
        accB[m] = fmaf(wb0, xv.x, fmaf(wb1, xv.y, fmaf(wb2, xv.z, fmaf(wb3, xv.w, accB[m]))));
        xsum[m] += (xv.x + xv.y) + (xv.z + xv.w);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    accA[m] = fmaf(-frac, xsum[m], accA[m]);
    accB[m] = fmaf(-frac, xsum[m], accB[m]);
    accA[m] += __shfl_xor_sync(0xffffffffu, accA[m], 1);
    accA[m] += __shfl_xor_sync(0xffffffffu, accA[m], 2);
    accB[m] += __shfl_xor_sync(0xffffffffu, accB[m], 1);
    accB[m] += __shfl_xor_sync(0xffffffffu, accB[m], 2);
    if ((lane & 3) == 0) {
      red[warp][lane >> 2][m] = accA[m];
      red[warp][(lane >> 2) + 8][m] = accB[m];
    }
  }
  __syncthreads();
  const int t = threadIdx.x;
  if (t < 16 * MT) {
    const int row = t / MT;
    const int m = t - row * MT;
    if (m0 + m < M) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) s += red[w][row][m];
      const int n = blk * 16 + row;
      y[(size_t)(m0 + m) * N + n] = s * unit * __half2float(__ldg(s_row + n));
    }
  }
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
  }
Q4_ROW_KERNELS(1)
Q4_ROW_KERNELS(2)
Q4_ROW_KERNELS(4)
Q4_ROW_KERNELS(8)

// ───────────────────────────── KO-Gate ─────────────────────────────

// logits[m, i] += alpha * sum_r U[r, i] * dot(V[r, :], h[m, :])   (rank-r; 블록마다 dot을 재계산)
// grid = (ceil(vocab/256), M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_apply_ko_gate_f32(const float* __restrict__ h, const float* __restrict__ V,
                        const float* __restrict__ U, float* __restrict__ logits, int hidden,
                        int vocab, int rank, float alpha) {
  __shared__ float red[8];
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int i = blockIdx.x * 256 + tid;
  const float* hm = h + (size_t)m * hidden;
  float add = 0.f;
  for (int r = 0; r < rank; ++r) {
    const float* vr = V + (size_t)r * hidden;
    float p = 0.f;
    for (int k = tid; k < hidden; k += 256) p = fmaf(__ldg(vr + k), __ldg(hm + k), p);
    p = q4_warp_sum(p);
    if (lane == 0) red[warp] = p;
    __syncthreads();
    float d = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) d += red[w];
    __syncthreads();
    if (i < vocab) add = fmaf(alpha * d, __ldg(U + (size_t)r * vocab + i), add);
  }
  if (i < vocab) logits[(size_t)m * vocab + i] += add;
}
