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
#include "qwen4_common.cuh"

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

// ───────────────────────────── Tensor Core(m16n8k16 fp16) 보조 ─────────────────────────────

__device__ __forceinline__ void q4_tc_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 바이트 쌍을 f16x2(1024+b)로 만든 뒤 sub2(=1024+중심 정수) half2를 뺀다 → (b−중심) 정확 f16.
__device__ __forceinline__ uint32_t q4_tc_pair_f16(uint32_t w, uint32_t sel, uint32_t sub2) {
  const uint32_t v = __byte_perm(w, 0x64646464u, sel);
  __half2 h = *reinterpret_cast<const __half2*>(&v);
  const __half2 s = *reinterpret_cast<const __half2*>(&sub2);
  h = __hsub2(h, s);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// plain8(u8 중심 128) 4바이트 워드 → f16x2 두 쌍 (sel 0x5140=bytes0,1 / 0x5342=bytes2,3).
__device__ __forceinline__ uint32_t q4_tc_u8pair_f16(uint32_t w, uint32_t sel) {
  const __half2 s = __float2half2_rn(1152.0f);  // 1024 + 128
  return q4_tc_pair_f16(w, sel, *reinterpret_cast<const uint32_t*>(&s));
}

// M≤8 검증창 Tensor Core 활성 hi+lo 분할 여부:
//  - Q4_TC_LO / Q4_TC_LO_MOE = 1 기본 (전부 hi+lo 2× mma: 40층 MoE 라우팅·AR==Spec 100% 무손실 보장).
#ifndef Q4_TC_LO
#define Q4_TC_LO 1
#endif
#ifndef Q4_TC_LO_MOE
#define Q4_TC_LO_MOE 1
#endif

// f32 4개 → f16 hi(2 regs)만 변환(3.2 bpw / plain8 / BF16 가중치 정밀도 대비 FP16 활성 10비트 가수 충분).
__device__ __forceinline__ void q4_tc_h4(float4 v, uint32_t& bh0, uint32_t& bh1) {
  __half2 a = __floats2half2_rn(v.x, v.y);
  __half2 b = __floats2half2_rn(v.z, v.w);
  bh0 = *reinterpret_cast<const uint32_t*>(&a);
  bh1 = *reinterpret_cast<const uint32_t*>(&b);
}

// f32 4개 → f16 hi(2 regs) + lo(2 regs) (x = hi + lo, ~22비트 정밀도).
__device__ __forceinline__ void q4_tc_hl4(float4 v, uint32_t& bh0, uint32_t& bh1, uint32_t& bl0, uint32_t& bl1) {
  __half2 a = __floats2half2_rn(v.x, v.y);
  __half2 b = __floats2half2_rn(v.z, v.w);
  const float2 fa = __half22float2(a);
  const float2 fb = __half22float2(b);
  __half2 la = __floats2half2_rn(v.x - fa.x, v.y - fa.y);
  __half2 lb = __floats2half2_rn(v.z - fb.x, v.w - fb.y);
  bh0 = *reinterpret_cast<const uint32_t*>(&a);
  bh1 = *reinterpret_cast<const uint32_t*>(&b);
  bl0 = *reinterpret_cast<const uint32_t*>(&la);
  bl1 = *reinterpret_cast<const uint32_t*>(&lb);
}

// BF16 두 개(한 워드) → f16x2(정밀 손실 없음: BF16 7비트 가수 < f16 10비트).
__device__ __forceinline__ uint32_t q4_tc_bf16x2_f16x2(uint32_t w) {
  const float lo = __uint_as_float((w & 0xFFFFu) << 16);
  const float hi = __uint_as_float(w & 0xFFFF0000u);
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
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
    static constexpr float CENTRE = CEN;                                       \
    static constexpr int CFL = (int)CEN;                                       \
    static constexpr float FRAC = CENTRE - (float)CFL;                         \
    static __device__ __forceinline__ float centre() { return CENTRE; }        \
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
// m0: 이 블록이 맡는 첫 행(일반 GEMV는 blockIdx.y*MT, 그룹 MoE는 0).
template <int T, int MT, int NW>
__device__ __forceinline__ void q4_gemv_tier_at(const float* __restrict__ x,
                                                const uint32_t* __restrict__ streams,
                                                const __half* __restrict__ s_row, float* __restrict__ y,
                                                int N, int K, int M, float unit, int m0) {
  typedef Q4Tier<T> TR;
  __shared__ float red[NW][16][MT];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int blk = blockIdx.x;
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

// ───────────────────────────── M≤8 행 Weight-Stationary packed GEMV ─────────────────────────────
// 가중치 타일을 한 번만 디코드해 활성 행(mask 비트) 최대 8개에 동시에 곱한다(M=1을 8번 돌려 가중치를 8번 읽지 않는다).
// 행별 입력/출력 위치는 smem 배열 xo[m]/yo[m](float 오프셋)로 받는다: 일반 GEMV는 xo=m·K, yo=m·N,
// MoE 중복 전문가는 (토큰, 슬롯)마다 임의 위치. 행별 누산 순서는 q4_gemv_tier_at<T,1,NW>와 같아(같은 NW) 비트 단위로 일치한다.
template <int T, int NW>
__device__ __forceinline__ void q4_gemv_tier_rows(const float* __restrict__ x, const uint32_t* __restrict__ streams,
                                                  const __half* __restrict__ s_row, float* __restrict__ y, int N,
                                                  int K, float unit, unsigned mask, const int* xo, const int* yo,
                                                  float* red /* smem [NW][16][8] */) {
  typedef Q4Tier<T> TR;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int blk = blockIdx.x;
  const int tc = K >> 4;
  const Q4Step sa = q4_make_step<T>(lane);
  const Q4Step sb = q4_make_step<T>(lane + 32);
  const float cen = TR::centre();
  const float cfl = floorf(cen);
  const float frac = cen - cfl;
  const float cmag = 8388608.0f + cfl;
  const int c0 = (lane & 3) * 4;
  float accA[8], accB[8], xsum[8];
#pragma unroll
  for (int m = 0; m < 8; ++m) { accA[m] = 0.f; accB[m] = 0.f; xsum[m] = 0.f; }
  const uint32_t* base = streams + (size_t)blk * tc * TR::W;
#pragma unroll(T >= 3 ? 2 : 1)
  for (int j = warp; j < tc; j += NW) {
    const uint32_t* tile = base + (size_t)j * TR::W;
    const uint32_t ra = q4_decode_step<T>(tile, sa);
    const uint32_t rb = q4_decode_step<T>(tile, sb);
    const float wa0 = q4_byte_raw<0>(ra) - cmag, wa1 = q4_byte_raw<1>(ra) - cmag;
    const float wa2 = q4_byte_raw<2>(ra) - cmag, wa3 = q4_byte_raw<3>(ra) - cmag;
    const float wb0 = q4_byte_raw<0>(rb) - cmag, wb1 = q4_byte_raw<1>(rb) - cmag;
    const float wb2 = q4_byte_raw<2>(rb) - cmag, wb3 = q4_byte_raw<3>(rb) - cmag;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      if ((mask >> m) & 1u) {
        const float4 xv = q4_ldx4(x + xo[m] + (size_t)j * 16 + c0);
        accA[m] = fmaf(wa0, xv.x, fmaf(wa1, xv.y, fmaf(wa2, xv.z, fmaf(wa3, xv.w, accA[m]))));
        accB[m] = fmaf(wb0, xv.x, fmaf(wb1, xv.y, fmaf(wb2, xv.z, fmaf(wb3, xv.w, accB[m]))));
        xsum[m] += (xv.x + xv.y) + (xv.z + xv.w);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    accA[m] = fmaf(-frac, xsum[m], accA[m]);
    accB[m] = fmaf(-frac, xsum[m], accB[m]);
    accA[m] += __shfl_xor_sync(0xffffffffu, accA[m], 1);
    accA[m] += __shfl_xor_sync(0xffffffffu, accA[m], 2);
    accB[m] += __shfl_xor_sync(0xffffffffu, accB[m], 1);
    accB[m] += __shfl_xor_sync(0xffffffffu, accB[m], 2);
    if ((lane & 3) == 0) {
      red[(warp * 16 + (lane >> 2)) * 8 + m] = accA[m];
      red[(warp * 16 + (lane >> 2) + 8) * 8 + m] = accB[m];
    }
  }
  __syncthreads();
  for (int t = threadIdx.x; t < 16 * 8; t += NW * 32) {  // NW=2(64스레드)에서도 128개 (행,토큰) 출력을 모두 처리
    const int row = t >> 3;
    const int m = t & 7;
    if ((mask >> m) & 1u) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) sum += red[(w * 16 + row) * 8 + m];
      const int n = blk * 16 + row;
      y[yo[m] + n] = sum * unit * __half2float(__ldg(s_row + n));
    }
  }
}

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

template <int TILES, int KW, int SS, bool SPLIT>
__device__ __forceinline__ void q4_gemv_plain8_tc_body(const float* __restrict__ x, const uint8_t* __restrict__ u8,
                                                       const __half* __restrict__ s_row, float* __restrict__ y,
                                                       int N, int K, int M) {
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

// BF16 exact GEMV M≤8 Tensor Core(자연 16×16 타일). 레인 (g,t)가 행 g/g+8의 열 4t..4t+3(BF16 4개=8B)과
// 토큰 g의 같은 열(f32 4개=16B → hi/lo f16)을 mma.m16n8k16으로 곱한다(BF16→f16은 정밀 손실 없음).
template <int NW>
__device__ __forceinline__ void q4_gemv_bf16_tc_body(const float* __restrict__ x, const uint16_t* __restrict__ wt,
                                                     float* __restrict__ y, int N, int K, int M) {
  __shared__ float red[NW][32][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int blk = blockIdx.x;
  const int tc = K >> 4;
  const uint16_t* wA = wt + (size_t)(blk * 16 + g) * K;
  const uint16_t* wB = wt + (size_t)(blk * 16 + g + 8) * K;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const bool active_g = g < M;
  for (int j = warp; j < tc; j += NW) {
    const int col = j * 16 + 4 * t;
    const uint2 wa = __ldg(reinterpret_cast<const uint2*>(wA + col));
    const uint2 wb = __ldg(reinterpret_cast<const uint2*>(wB + col));
    float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (active_g) xv = __ldg(reinterpret_cast<const float4*>(x + (size_t)g * K + col));
    const uint32_t a0 = q4_tc_bf16x2_f16x2(wa.x), a1 = q4_tc_bf16x2_f16x2(wb.x);
    const uint32_t a2 = q4_tc_bf16x2_f16x2(wa.y), a3 = q4_tc_bf16x2_f16x2(wb.y);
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
    const int n0 = 2 * t, n1 = n0 + 1;
    if (n0 < M) {
      y[(size_t)n0 * N + ra_] = acc[0];
      y[(size_t)n0 * N + rb_] = acc[2];
    }
    if (n1 < M) {
      y[(size_t)n1 * N + ra_] = acc[1];
      y[(size_t)n1 * N + rb_] = acc[3];
    }
  }
}

#define Q4_BF16_TC_KERNEL(NW)                                                                  \
  extern "C" __global__ void __launch_bounds__((NW) * 32)                                   \
      qwen4_gemv_bf16_tc_m8_w##NW(const float* __restrict__ x, const uint16_t* __restrict__ wt, \
                                  float* __restrict__ y, int N, int K, int M) {               \
    q4_gemv_bf16_tc_body<NW>(x, wt, y, N, K, M);                                              \
  }
Q4_BF16_TC_KERNEL(4)
Q4_BF16_TC_KERNEL(8)
Q4_BF16_TC_KERNEL(16)

// 공유 전문가 gate/up(BF16 [512,2048] 2개) + SwiGLU M≤8 Tensor Core, NW=4(블록=128, grid=N/16=32).
extern "C" __global__ void __launch_bounds__(128)
qwen4_shared_gu_swiglu_tc_bf16_m(const float* __restrict__ x, const uint16_t* __restrict__ wg,
                                 const uint16_t* __restrict__ wu, float* __restrict__ h, int M) {
  constexpr int NW = 4;
  __shared__ float red[NW][32][8];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int blk = blockIdx.x;
  const int col0 = (blk * 16 + g) * 2048;
  const int K = 2048, tc = K >> 4;
  float ag[4] = {0.f, 0.f, 0.f, 0.f}, au[4] = {0.f, 0.f, 0.f, 0.f};
  const bool active_g = g < M;
  for (int j = warp; j < tc; j += NW) {
    const int col = j * 16 + 4 * t;
    const uint2 wga = __ldg(reinterpret_cast<const uint2*>(wg + col0 + col));
    const uint2 wgb = __ldg(reinterpret_cast<const uint2*>(wg + col0 + 8 * 2048 + col));
    const uint2 wua = __ldg(reinterpret_cast<const uint2*>(wu + col0 + col));
    const uint2 wub = __ldg(reinterpret_cast<const uint2*>(wu + col0 + 8 * 2048 + col));
    float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (active_g) xv = __ldg(reinterpret_cast<const float4*>(x + (size_t)g * 2048 + col));
    const uint32_t ga0 = q4_tc_bf16x2_f16x2(wga.x), ga1 = q4_tc_bf16x2_f16x2(wgb.x);
    const uint32_t ga2 = q4_tc_bf16x2_f16x2(wga.y), ga3 = q4_tc_bf16x2_f16x2(wgb.y);
    const uint32_t ua0 = q4_tc_bf16x2_f16x2(wua.x), ua1 = q4_tc_bf16x2_f16x2(wub.x);
    const uint32_t ua2 = q4_tc_bf16x2_f16x2(wua.y), ua3 = q4_tc_bf16x2_f16x2(wub.y);
#if Q4_TC_LO
    uint32_t bh0, bh1, bl0, bl1;
    q4_tc_hl4(xv, bh0, bh1, bl0, bl1);
    q4_tc_mma(ag, ga0, ga1, ga2, ga3, bh0, bh1);
    q4_tc_mma(ag, ga0, ga1, ga2, ga3, bl0, bl1);
    q4_tc_mma(au, ua0, ua1, ua2, ua3, bh0, bh1);
    q4_tc_mma(au, ua0, ua1, ua2, ua3, bl0, bl1);
#else
    uint32_t bh0, bh1;
    q4_tc_h4(xv, bh0, bh1);
    q4_tc_mma(ag, ga0, ga1, ga2, ga3, bh0, bh1);
    q4_tc_mma(au, ua0, ua1, ua2, ua3, bh0, bh1);
#endif
  }
  if (warp > 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      red[warp][lane][i] = ag[i];
      red[warp][lane][4 + i] = au[i];
    }
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int w = 1; w < NW; ++w) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        ag[i] += red[w][lane][i];
        au[i] += red[w][lane][4 + i];
      }
    }
    const int ra_ = blk * 16 + g, rb_ = ra_ + 8;
    const int n0 = 2 * t, n1 = n0 + 1;
    if (n0 < M) {
      h[(size_t)n0 * 512 + ra_] = q4c_silu(ag[0]) * au[0];
      h[(size_t)n0 * 512 + rb_] = q4c_silu(ag[2]) * au[2];
    }
    if (n1 < M) {
      h[(size_t)n1 * 512 + ra_] = q4c_silu(ag[1]) * au[1];
      h[(size_t)n1 * 512 + rb_] = q4c_silu(ag[3]) * au[3];
    }
  }
}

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

// ═════════════════════════════════════════════════════════════════════════════
// Phase 1B-2b: D2H 0회 Grouped MoE (top-8 라우팅 → 전문가 8개 동시 GEMV → SwiGLU+회전 → down → 가중 합)
// 모든 커널은 CUDA Graph 캡처 가능(호스트 동기·가변 인자 없음). 전문가 번호는 GPU 버퍼 `top_ids`에서 읽는다.
// ═════════════════════════════════════════════════════════════════════════════

// 라우터: mlp.gate [256,2048] BF16 GEMV → softmax → top-8 → 합 1 재정규화를 한 커널에서 끝낸다.
// 블록 b(0..31)의 워프 w가 전문가 8b+w 행을 처리하고, 마지막으로 도착한 블록이 top-8을 확정한다(결정적).
// block 0 워프 0은 공유 전문가 게이트 `sigmoid(shared_expert_gate · x)`도 `sg_out[0]`에 쓴다.
// 카운터는 마지막 블록이 0으로 되돌린다(재실행·그래프 반복 안전). grid = 32, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_moe_router_top8_f32(const float* __restrict__ x, const uint16_t* __restrict__ wr,
                          const uint16_t* __restrict__ wsg, float* logits, unsigned int* counter,
                          int* top_ids, float* top_w, float* sg_out) {
  __shared__ int is_last;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int e = blockIdx.x * 8 + warp;
  {
    float acc = 0.f;
    const uint4* row = reinterpret_cast<const uint4*>(wr + (size_t)e * 2048);
    for (int c = lane; c < 256; c += 32) {
      const uint4 w = __ldg(row + c);
      const float4 xa = q4c_ld4(x + c * 8), xb = q4c_ld4(x + c * 8 + 4);
      acc = fmaf(q4c_bf_lo(w.x), xa.x, acc); acc = fmaf(q4c_bf_hi(w.x), xa.y, acc);
      acc = fmaf(q4c_bf_lo(w.y), xa.z, acc); acc = fmaf(q4c_bf_hi(w.y), xa.w, acc);
      acc = fmaf(q4c_bf_lo(w.z), xb.x, acc); acc = fmaf(q4c_bf_hi(w.z), xb.y, acc);
      acc = fmaf(q4c_bf_lo(w.w), xb.z, acc); acc = fmaf(q4c_bf_hi(w.w), xb.w, acc);
    }
    acc = q4c_warp_sum(acc);
    if (lane == 0) logits[e] = acc;
  }
  if (blockIdx.x == 0 && warp == 0) {
    float acc = 0.f;
    const uint4* row = reinterpret_cast<const uint4*>(wsg);
    for (int c = lane; c < 256; c += 32) {
      const uint4 w = __ldg(row + c);
      const float4 xa = q4c_ld4(x + c * 8), xb = q4c_ld4(x + c * 8 + 4);
      acc = fmaf(q4c_bf_lo(w.x), xa.x, acc); acc = fmaf(q4c_bf_hi(w.x), xa.y, acc);
      acc = fmaf(q4c_bf_lo(w.y), xa.z, acc); acc = fmaf(q4c_bf_hi(w.y), xa.w, acc);
      acc = fmaf(q4c_bf_lo(w.z), xb.x, acc); acc = fmaf(q4c_bf_hi(w.z), xb.y, acc);
      acc = fmaf(q4c_bf_lo(w.w), xb.z, acc); acc = fmaf(q4c_bf_hi(w.w), xb.w, acc);
    }
    acc = q4c_warp_sum(acc);
    if (lane == 0) sg_out[0] = q4c_sigmoid(acc);
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned int prev = atomicAdd(counter, 1u);
    is_last = (prev == gridDim.x - 1) ? 1 : 0;
  }
  __syncthreads();
  if (!is_last || warp != 0) return;
  __threadfence();
  // 워프 0 하나가 softmax + top-8을 끝낸다(블록 배리어 없음). 레인 l은 전문가 8l..8l+7을 담당하고
  // 확률은 smem(sp)에 두어 선택된 항목을 -1로 지운다(동적 인덱스 → 스택 프레임 0 유지).
  __shared__ float sp[256];
  float mx = -INFINITY;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = __ldcg(logits + lane * 8 + i);
    sp[lane * 8 + i] = v;
    mx = fmaxf(mx, v);
  }
  mx = q4c_warp_max(mx);
  float ex = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float e = expf(sp[lane * 8 + i] - mx);
    sp[lane * 8 + i] = e;
    ex += e;
  }
  const float sum = q4c_warp_sum(ex);
#pragma unroll
  for (int i = 0; i < 8; ++i) sp[lane * 8 + i] = sp[lane * 8 + i] / sum;
  __syncwarp();
  float sel_p = 0.f, tot = 0.f;
  int sel_i = 0;
  for (int r = 0; r < 8; ++r) {
    float bv = sp[lane * 8];
    int bi = lane * 8;
#pragma unroll
    for (int i = 1; i < 8; ++i) {
      const float c = sp[lane * 8 + i];
      if (c > bv) { bv = c; bi = lane * 8 + i; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((bi >> 3) == lane) sp[bi] = -1.0f;
    __syncwarp();
    if (lane == r) { sel_p = bv; sel_i = bi; }
    tot += bv;  // 모든 레인이 같은 순서(r=0..7)로 누적
  }
  tot = fmaxf(tot, 6.1035156e-5f);
  if (lane < 8) {
    top_ids[lane] = sel_i;
    top_w[lane] = sel_p / tot;
  }
  if (lane == 0) *counter = 0u;
}

// 전문가 8개 동시 packed GEMV. grid = (N/16, 8 슬롯), block = NW*32. 슬롯 s의 전문가 = ids[s].
// 포인터 테이블 SoA(streams/s_row/tier/unit)에서 슬롯별 mixed-tier(t2..t6)를 분기 디스패치한다.
// SHARED_X: gate_up(8전문가 공유 입력 1벡터) / !SHARED_X: down(슬롯별 입력 [8, K]).
template <bool SHARED_X, int NW>
__device__ __forceinline__ void q4_moe_gemv_body(const float* __restrict__ x, const uint64_t* __restrict__ tb_streams,
                                                 const uint64_t* __restrict__ tb_srow,
                                                 const uint32_t* __restrict__ tb_tier,
                                                 const float* __restrict__ tb_unit, const int* __restrict__ ids,
                                                 float* __restrict__ y, int N, int K) {
  const int slot = blockIdx.y;
  const int e = ids[slot];
  const uint32_t* st = reinterpret_cast<const uint32_t*>(tb_streams[e]);
  const __half* sr = reinterpret_cast<const __half*>(tb_srow[e]);
  const float unit = tb_unit[e];
  const float* xs = SHARED_X ? x : x + (size_t)slot * K;
  float* ys = y + (size_t)slot * N;
  switch (tb_tier[e]) {
    case 0: q4_gemv_tier_at<0, 1, NW>(xs, st, sr, ys, N, K, 1, unit, 0); break;
    case 1: q4_gemv_tier_at<1, 1, NW>(xs, st, sr, ys, N, K, 1, unit, 0); break;
    case 2: q4_gemv_tier_at<2, 1, NW>(xs, st, sr, ys, N, K, 1, unit, 0); break;
    case 3: q4_gemv_tier_at<3, 1, NW>(xs, st, sr, ys, N, K, 1, unit, 0); break;
    case 4: q4_gemv_tier_at<4, 1, NW>(xs, st, sr, ys, N, K, 1, unit, 0); break;
    case 5: q4_gemv_tier_at<5, 1, NW>(xs, st, sr, ys, N, K, 1, unit, 0); break;
    default: q4_gemv_tier_at<6, 1, NW>(xs, st, sr, ys, N, K, 1, unit, 0); break;
  }
}

#define Q4_MOE_GEMV(NAME, SHARED, NW)                                                                  \
  extern "C" __global__ void __launch_bounds__(NW * 32, 1) qwen4_moe_gemv_##NAME##_w##NW(              \
      const float* __restrict__ x, const uint64_t* __restrict__ tb_streams,                            \
      const uint64_t* __restrict__ tb_srow, const uint32_t* __restrict__ tb_tier,                      \
      const float* __restrict__ tb_unit, const int* __restrict__ ids, float* __restrict__ y, int N,    \
      int K) {                                                                                         \
    q4_moe_gemv_body<SHARED, NW>(x, tb_streams, tb_srow, tb_tier, tb_unit, ids, y, N, K);              \
  }
Q4_MOE_GEMV(gu, true, 4)
Q4_MOE_GEMV(gu, true, 8)
Q4_MOE_GEMV(gu, true, 16)
Q4_MOE_GEMV(dn, false, 2)
Q4_MOE_GEMV(dn, false, 4)
Q4_MOE_GEMV(dn, false, 8)
Q4_MOE_GEMV(dn, false, 16)

// gate_up 출력(회전 기저)의 H_out(128)·S_out 역회전 + SwiGLU + down 입력 회전(S_in·H_in(256))을 슬롯별로 한 번에.
// y_gu[8][1024] → xdn[8][512]. grid = 8 슬롯, block = 256(워프 8개).
extern "C" __global__ void __launch_bounds__(256)
qwen4_moe_swiglu_rht_f32(const float* __restrict__ y_gu, const int* __restrict__ ids,
                         const uint64_t* __restrict__ tb_gu_osign, const uint64_t* __restrict__ tb_dn_sin,
                         float* __restrict__ xdn) {
  __shared__ float yv[1024];
  const int slot = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  ids += blockIdx.y * 8;  // 토큰(행) 오프셋
  y_gu += (size_t)blockIdx.y * 8 * 1024;
  xdn += (size_t)blockIdx.y * 8 * 512;
  const int e = ids[slot];
  const uint32_t* osg = reinterpret_cast<const uint32_t*>(tb_gu_osign[e]);
  {
    const float4 v = q4c_ld4(y_gu + (size_t)slot * 1024 + warp * 128 + lane * 4);
    const float4 o = q4c_h128_out(v, osg, warp * 128, lane);
    *reinterpret_cast<float4*>(&yv[warp * 128 + lane * 4]) = o;
  }
  __syncthreads();
  if (warp < 2) {
    const uint32_t* sin_ = reinterpret_cast<const uint32_t*>(tb_dn_sin[e]);
    float v[8];
    const int base = warp * 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = q4c_silu(yv[base + i]) * yv[512 + base + i];
    q4c_sign_in8(v, sin_, base);
    q4c_wht256(v, lane);
    const float sc = 1.0f / sqrtf(256.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= sc;
    q4c_st8(xdn + (size_t)slot * 512 + base, v);
  }
}

// down 출력 8슬롯의 H_out(128)·S_out 역회전 + 라우팅 가중 합(슬롯 순서 고정) + 게이트된 공유 전문가 합산.
// y_dn[8][2048], y_sh[2048], sg(스칼라) → blk_out[2048]. grid = 16(128열 블록), block = 256(워프 = 슬롯).
extern "C" __global__ void __launch_bounds__(256)
qwen4_moe_down_reduce_f32(const float* __restrict__ y_dn, const int* __restrict__ ids,
                          const float* __restrict__ w8, const uint64_t* __restrict__ tb_dn_osign,
                          const float* __restrict__ y_sh, const float* __restrict__ sg, float* __restrict__ blk_out) {
  __shared__ float part[8][128];
  const int blk = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int slot = threadIdx.x >> 5;
  ids += blockIdx.y * 8;  // 토큰(행) 오프셋
  w8 += blockIdx.y * 8;
  y_dn += (size_t)blockIdx.y * 8 * 2048;
  y_sh += (size_t)blockIdx.y * 2048;
  sg += blockIdx.y;
  blk_out += (size_t)blockIdx.y * 2048;
  const int e = ids[slot];
  const uint32_t* osg = reinterpret_cast<const uint32_t*>(tb_dn_osign[e]);
  const float4 v = q4c_ld4(y_dn + (size_t)slot * 2048 + blk * 128 + lane * 4);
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

// 공유 전문가 gate/up(BF16 [512,2048] 2개) + SwiGLU: h[i] = silu(g_i)·u_i. 워프당 행 1개, grid = 64, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_shared_gu_swiglu_bf16(const float* __restrict__ x, const uint16_t* __restrict__ wg,
                            const uint16_t* __restrict__ wu, float* __restrict__ h) {
  const int lane = threadIdx.x & 31;
  const int i = blockIdx.x * 8 + (threadIdx.x >> 5);
  float ag = 0.f, au = 0.f;
  const uint4* rg = reinterpret_cast<const uint4*>(wg + (size_t)i * 2048);
  const uint4* ru = reinterpret_cast<const uint4*>(wu + (size_t)i * 2048);
  for (int c = lane; c < 256; c += 32) {
    const uint4 a = __ldg(rg + c), b = __ldg(ru + c);
    const float4 xa = q4c_ld4(x + c * 8), xb = q4c_ld4(x + c * 8 + 4);
    ag = fmaf(q4c_bf_lo(a.x), xa.x, ag); ag = fmaf(q4c_bf_hi(a.x), xa.y, ag);
    ag = fmaf(q4c_bf_lo(a.y), xa.z, ag); ag = fmaf(q4c_bf_hi(a.y), xa.w, ag);
    ag = fmaf(q4c_bf_lo(a.z), xb.x, ag); ag = fmaf(q4c_bf_hi(a.z), xb.y, ag);
    ag = fmaf(q4c_bf_lo(a.w), xb.z, ag); ag = fmaf(q4c_bf_hi(a.w), xb.w, ag);
    au = fmaf(q4c_bf_lo(b.x), xa.x, au); au = fmaf(q4c_bf_hi(b.x), xa.y, au);
    au = fmaf(q4c_bf_lo(b.y), xa.z, au); au = fmaf(q4c_bf_hi(b.y), xa.w, au);
    au = fmaf(q4c_bf_lo(b.z), xb.x, au); au = fmaf(q4c_bf_hi(b.z), xb.y, au);
    au = fmaf(q4c_bf_lo(b.w), xb.z, au); au = fmaf(q4c_bf_hi(b.w), xb.w, au);
  }
  ag = q4c_warp_sum(ag);
  au = q4c_warp_sum(au);
  if (lane == 0) h[i] = q4c_silu(ag) * au;
}

// ═════════════════════════════════════════════════════════════════════════════
// 검증창(M≤8 토큰) MoE: 라우터(M행) + 중복 전문가 제거 계획 + 전문가당 가중치 1회 로드(Weight-Stationary)
// ═════════════════════════════════════════════════════════════════════════════

// 라우터 M행: 워프가 전문가 행 하나(BF16 2048)를 한 번 읽어 M개 토큰 dot을 동시에 낸다. 마지막 도착 블록이 토큰마다 워프 1개로
// softmax+top-8(M=1 커널과 같은 코드)을 끝내고, 이어서 토큰들의 전문가 합집합을 압축한다:
//   uids[u] = 고유 전문가 번호, umask[u] = 그 전문가를 고른 토큰 비트마스크, n_uniq[0] = 고유 개수.
// grid = 32, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_moe_router_m_f32(const float* __restrict__ x, const uint16_t* __restrict__ wr, const uint16_t* __restrict__ wsg,
                       float* logits, unsigned int* counter, int* top_ids, float* top_w, float* sg_out,
                       int* uids, unsigned int* umask, int* n_uniq, int M) {
  __shared__ int is_last;
  __shared__ float sp[8][256];
  __shared__ int sel[8][8];
  __shared__ int wcnt_s[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int e = blockIdx.x * 8 + warp;
  {
    float acc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.f;
    const uint4* row = reinterpret_cast<const uint4*>(wr + (size_t)e * 2048);
    for (int c = lane; c < 256; c += 32) {
      const uint4 w = __ldg(row + c);
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        if (m < M) {
          const float4 xa = q4c_ld4(x + (size_t)m * 2048 + c * 8), xb = q4c_ld4(x + (size_t)m * 2048 + c * 8 + 4);
          float a = acc[m];
          a = fmaf(q4c_bf_lo(w.x), xa.x, a); a = fmaf(q4c_bf_hi(w.x), xa.y, a);
          a = fmaf(q4c_bf_lo(w.y), xa.z, a); a = fmaf(q4c_bf_hi(w.y), xa.w, a);
          a = fmaf(q4c_bf_lo(w.z), xb.x, a); a = fmaf(q4c_bf_hi(w.z), xb.y, a);
          a = fmaf(q4c_bf_lo(w.w), xb.z, a); a = fmaf(q4c_bf_hi(w.w), xb.w, a);
          acc[m] = a;
        }
      }
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < M) {
        const float r = q4c_warp_sum(acc[m]);
        if (lane == 0) logits[(size_t)m * 256 + e] = r;
      }
    }
  }
  if (blockIdx.x == 0 && warp == 0) {
    float acc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.f;
    const uint4* row = reinterpret_cast<const uint4*>(wsg);
    for (int c = lane; c < 256; c += 32) {
      const uint4 w = __ldg(row + c);
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        if (m < M) {
          const float4 xa = q4c_ld4(x + (size_t)m * 2048 + c * 8), xb = q4c_ld4(x + (size_t)m * 2048 + c * 8 + 4);
          float a = acc[m];
          a = fmaf(q4c_bf_lo(w.x), xa.x, a); a = fmaf(q4c_bf_hi(w.x), xa.y, a);
          a = fmaf(q4c_bf_lo(w.y), xa.z, a); a = fmaf(q4c_bf_hi(w.y), xa.w, a);
          a = fmaf(q4c_bf_lo(w.z), xb.x, a); a = fmaf(q4c_bf_hi(w.z), xb.y, a);
          a = fmaf(q4c_bf_lo(w.w), xb.z, a); a = fmaf(q4c_bf_hi(w.w), xb.w, a);
          acc[m] = a;
        }
      }
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < M) {
        const float r = q4c_warp_sum(acc[m]);
        if (lane == 0) sg_out[m] = q4c_sigmoid(r);
      }
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned int prev = atomicAdd(counter, 1u);
    is_last = (prev == gridDim.x - 1) ? 1 : 0;
  }
  __syncthreads();
  if (!is_last) return;
  __threadfence();
  if (warp < M) {  // 토큰 warp의 softmax + top-8 (M=1 라우터와 같은 연산)
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float v = __ldcg(logits + (size_t)warp * 256 + lane * 8 + i);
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
    for (int i = 0; i < 8; ++i) sp[warp][lane * 8 + i] = sp[warp][lane * 8 + i] / sum;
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
      top_ids[warp * 8 + lane] = sel_i;
      top_w[warp * 8 + lane] = sel_p / tot;
      sel[warp][lane] = sel_i;
    }
  }
  __syncthreads();
  {  // 전문가 합집합 압축(스레드 = 전문가 번호)
    const int t = threadIdx.x;
    unsigned int mk = 0;
    for (int m = 0; m < M; ++m) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (sel[m][k] == t) mk |= 1u << m;
      }
    }
    const bool has = mk != 0;
    const unsigned int bal = __ballot_sync(0xffffffffu, has);
    const int wpos = __popc(bal & ((1u << lane) - 1u));
    if (lane == 0) wcnt_s[warp] = __popc(bal);
    __syncthreads();
    int base = 0, total = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) base += wcnt_s[w];
      total += wcnt_s[w];
    }
    if (has) {
      uids[base + wpos] = t;
      umask[base + wpos] = mk;
    }
    if (t == 0) {
      *n_uniq = total;
      *counter = 0u;
    }
  }
}

// 중복 제거된 전문가당 packed GEMV(Weight-Stationary). SHARED_X: gate_up(토큰당 입력 1벡터 x[m][K]) / !SHARED_X: down(입력 [(m·8+slot)][K],
// slot = 토큰 m의 top-8 안 전문가 위치). 출력 y[(m·8+slot)·N + n] — M=1 그룹 커널과 같은 [토큰][슬롯][N] 레이아웃이라 swiglu/down_reduce가 그대로 읽는다.
// 행 4개 변형: 활성 행이 4개 이하인 전문가가 대부분이라 누산 레지스터(accA/accB/xsum 12개)를 줄여 타일 로드를 4개씩 앞서 발행한다
// (unroll 4 → 워프당 비행 중 바이트 ↑, 메모리 지연 은닉). 활성 행이 5개 이상이면 둘째 패스(blockIdx.y 하위 비트 1)가 나머지를 맡는다.
template <int T, int NW>
__device__ __forceinline__ void q4_gemv_tier_rows4(const float* __restrict__ x, const uint32_t* __restrict__ streams,
                                                   const __half* __restrict__ s_row, float* __restrict__ y, int N,
                                                   int K, float unit, unsigned mask, const int* xo, const int* yo,
                                                   float* red /* smem [NW][16][4] */) {
  typedef Q4Tier<T> TR;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int blk = blockIdx.x;
  const int tc = K >> 4;
  const Q4Step sa = q4_make_step<T>(lane);
  const Q4Step sb = q4_make_step<T>(lane + 32);
  const float cen = TR::centre();
  const float cfl = floorf(cen);
  const float frac = cen - cfl;
  const float cmag = 8388608.0f + cfl;
  const int c0 = (lane & 3) * 4;
  float accA[4], accB[4], xsum[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) { accA[m] = 0.f; accB[m] = 0.f; xsum[m] = 0.f; }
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
    for (int m = 0; m < 4; ++m) {
      if ((mask >> m) & 1u) {
        const float4 xv = q4_ldx4(x + xo[m] + (size_t)j * 16 + c0);
        accA[m] = fmaf(wa0, xv.x, fmaf(wa1, xv.y, fmaf(wa2, xv.z, fmaf(wa3, xv.w, accA[m]))));
        accB[m] = fmaf(wb0, xv.x, fmaf(wb1, xv.y, fmaf(wb2, xv.z, fmaf(wb3, xv.w, accB[m]))));
        xsum[m] += (xv.x + xv.y) + (xv.z + xv.w);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    accA[m] = fmaf(-frac, xsum[m], accA[m]);
    accB[m] = fmaf(-frac, xsum[m], accB[m]);
    accA[m] += __shfl_xor_sync(0xffffffffu, accA[m], 1);
    accA[m] += __shfl_xor_sync(0xffffffffu, accA[m], 2);
    accB[m] += __shfl_xor_sync(0xffffffffu, accB[m], 1);
    accB[m] += __shfl_xor_sync(0xffffffffu, accB[m], 2);
    if ((lane & 3) == 0) {
      red[(warp * 16 + (lane >> 2)) * 4 + m] = accA[m];
      red[(warp * 16 + (lane >> 2) + 8) * 4 + m] = accB[m];
    }
  }
  __syncthreads();
  for (int t = threadIdx.x; t < 16 * 4; t += NW * 32) {
    const int row = t >> 2;
    const int m = t & 3;
    if ((mask >> m) & 1u) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) sum += red[(w * 16 + row) * 4 + m];
      const int n = blk * 16 + row;
      y[yo[m] + n] = sum * unit * __half2float(__ldg(s_row + n));
    }
  }
}

// grid = (N/16, 128): blockIdx.y = 2·슬롯 + 패스. 패스 p는 활성 행 목록의 [4p, 4p+4)번째를 맡는다(없으면 종료).
template <bool SHARED_X, int NW>
__device__ __forceinline__ void q4_moe_gemv_m4_body(const float* __restrict__ x, const uint64_t* __restrict__ tb_streams,
                                                    const uint64_t* __restrict__ tb_srow,
                                                    const uint32_t* __restrict__ tb_tier,
                                                    const float* __restrict__ tb_unit, const int* __restrict__ uids,
                                                    const unsigned int* __restrict__ umask,
                                                    const int* __restrict__ n_uniq, const int* __restrict__ top_ids,
                                                    float* __restrict__ y, int N, int K) {
  __shared__ int xo[4], yo[4];
  __shared__ float red[NW * 16 * 4];
  const int u = blockIdx.y >> 1;
  const int pass = blockIdx.y & 1;
  if (u >= *n_uniq) return;
  const int e = uids[u];
  const unsigned int full = umask[u];
  if (__popc(full) <= 4 * pass) return;
  // 이 패스의 행 목록(오름차순 4개)
  unsigned int rest = full;
  for (int i = 0; i < 4 * pass; ++i) rest &= rest - 1u;  // 앞 4개 제거
  unsigned int mask4 = 0;
  if (threadIdx.x < 4) {
    unsigned int r2 = rest;
    for (int i = 0; i < (int)threadIdx.x; ++i) r2 &= r2 - 1u;
    if (r2 != 0) {
      const int m = __ffs(r2) - 1;
      int slot = 0;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (top_ids[m * 8 + k] == e) slot = k;
      }
      xo[threadIdx.x] = SHARED_X ? m * K : (m * 8 + slot) * K;
      yo[threadIdx.x] = (m * 8 + slot) * N;
    }
  }
  {
    unsigned int r2 = rest;
    for (int i = 0; i < 4 && r2 != 0; ++i) { mask4 |= 1u << i; r2 &= r2 - 1u; }
  }
  __syncthreads();
  const uint32_t* st = reinterpret_cast<const uint32_t*>(tb_streams[e]);
  const __half* sr = reinterpret_cast<const __half*>(tb_srow[e]);
  const float unit = tb_unit[e];
  switch (tb_tier[e]) {
    case 0: q4_gemv_tier_rows4<0, NW>(x, st, sr, y, N, K, unit, mask4, xo, yo, red); break;
    case 1: q4_gemv_tier_rows4<1, NW>(x, st, sr, y, N, K, unit, mask4, xo, yo, red); break;
    case 2: q4_gemv_tier_rows4<2, NW>(x, st, sr, y, N, K, unit, mask4, xo, yo, red); break;
    case 3: q4_gemv_tier_rows4<3, NW>(x, st, sr, y, N, K, unit, mask4, xo, yo, red); break;
    case 4: q4_gemv_tier_rows4<4, NW>(x, st, sr, y, N, K, unit, mask4, xo, yo, red); break;
    case 5: q4_gemv_tier_rows4<5, NW>(x, st, sr, y, N, K, unit, mask4, xo, yo, red); break;
    default: q4_gemv_tier_rows4<6, NW>(x, st, sr, y, N, K, unit, mask4, xo, yo, red); break;
  }
}

#define Q4_MOE_GEMV_M4(NAME, SHARED, NW)                                                                     \
  extern "C" __global__ void __launch_bounds__(NW * 32, 4) qwen4_moe_gemv_m4_##NAME##_w##NW(                 \
      const float* __restrict__ x, const uint64_t* __restrict__ tb_streams,                                 \
      const uint64_t* __restrict__ tb_srow, const uint32_t* __restrict__ tb_tier,                           \
      const float* __restrict__ tb_unit, const int* __restrict__ uids, const unsigned int* __restrict__ umask, \
      const int* __restrict__ n_uniq, const int* __restrict__ top_ids, float* __restrict__ y, int N,        \
      int K) {                                                                                              \
    q4_moe_gemv_m4_body<SHARED, NW>(x, tb_streams, tb_srow, tb_tier, tb_unit, uids, umask, n_uniq, top_ids, y, N, K); \
  }
Q4_MOE_GEMV_M4(gu, true, 4)
Q4_MOE_GEMV_M4(dn, false, 2)
Q4_MOE_GEMV_M4(dn, false, 4)

// 공유 전문가 gate/up(BF16 [512,2048] 2개) + SwiGLU, M행: 워프당 행 1개, 가중치 1회 로드로 M개 토큰 dot. grid = 64, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_shared_gu_swiglu_bf16_m(const float* __restrict__ x, const uint16_t* __restrict__ wg,
                              const uint16_t* __restrict__ wu, float* __restrict__ h, int M) {
  const int lane = threadIdx.x & 31;
  const int i = blockIdx.x * 8 + (threadIdx.x >> 5);
  float ag[8], au[8];
#pragma unroll
  for (int m = 0; m < 8; ++m) { ag[m] = 0.f; au[m] = 0.f; }
  const uint4* rg = reinterpret_cast<const uint4*>(wg + (size_t)i * 2048);
  const uint4* ru = reinterpret_cast<const uint4*>(wu + (size_t)i * 2048);
  for (int c = lane; c < 256; c += 32) {
    const uint4 a = __ldg(rg + c), b = __ldg(ru + c);
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < M) {
        const float4 xa = q4c_ld4(x + (size_t)m * 2048 + c * 8), xb = q4c_ld4(x + (size_t)m * 2048 + c * 8 + 4);
        float g = ag[m], u = au[m];
        g = fmaf(q4c_bf_lo(a.x), xa.x, g); g = fmaf(q4c_bf_hi(a.x), xa.y, g);
        g = fmaf(q4c_bf_lo(a.y), xa.z, g); g = fmaf(q4c_bf_hi(a.y), xa.w, g);
        g = fmaf(q4c_bf_lo(a.z), xb.x, g); g = fmaf(q4c_bf_hi(a.z), xb.y, g);
        g = fmaf(q4c_bf_lo(a.w), xb.z, g); g = fmaf(q4c_bf_hi(a.w), xb.w, g);
        u = fmaf(q4c_bf_lo(b.x), xa.x, u); u = fmaf(q4c_bf_hi(b.x), xa.y, u);
        u = fmaf(q4c_bf_lo(b.y), xa.z, u); u = fmaf(q4c_bf_hi(b.y), xa.w, u);
        u = fmaf(q4c_bf_lo(b.z), xb.x, u); u = fmaf(q4c_bf_hi(b.z), xb.y, u);
        u = fmaf(q4c_bf_lo(b.w), xb.z, u); u = fmaf(q4c_bf_hi(b.w), xb.w, u);
        ag[m] = g; au[m] = u;
      }
    }
  }
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    if (m < M) {
      const float g = q4c_warp_sum(ag[m]);
      const float u = q4c_warp_sum(au[m]);
      if (lane == 0) h[(size_t)m * 512 + i] = q4c_silu(g) * u;
    }
  }
}

// ───────────────────────────── MoE Tensor Core M≤8 (중복 제거 전문가당 단일 패스) ─────────────────────────────
// 블록 하나 = 전문가 u(blockIdx.y, 0..63)의 출력 16행 타일(blockIdx.x). 활성 토큰 mask 전체를 한 번에
// mma.m16n8k16(열 8 = 토큰 0..7)으로 처리하고, 소수부 frac·Σx 보정은 스칼라 FP32로 유지한다.
template <int T, int NW>
__device__ __forceinline__ void q4_moe_tc_run(const float* __restrict__ x, const uint32_t* __restrict__ streams,
                                              const __half* __restrict__ s_row, float* __restrict__ y, int N,
                                              int K, float unit, unsigned mask, const int* xo, const int* yo,
                                              float* red) {
  constexpr int TILES = 2;
  typedef Q4Tier<T> TR;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int tc = K >> 4;
  const Q4Step sa = q4_make_step<T>(lane);
  const Q4Step sb = q4_make_step<T>(lane + 32);
  const __half2 subh = __float2half2_rn((float)(1024 + TR::CFL));
  const uint32_t sub2 = *reinterpret_cast<const uint32_t*>(&subh);
  const float frac = TR::FRAC;
  float acc[TILES][4];
#pragma unroll
  for (int r = 0; r < TILES; ++r) {
    acc[r][0] = 0.f;
    acc[r][1] = 0.f;
    acc[r][2] = 0.f;
    acc[r][3] = 0.f;
  }
  float xs = 0.f;
  const int tile0 = (int)blockIdx.x * TILES;
  const bool active_g = (mask >> g) & 1u;
  const float* xg = x + xo[g];
  for (int j = warp; j < tc; j += NW) {
    float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (active_g) xv = __ldg(reinterpret_cast<const float4*>(xg + (size_t)j * 16 + 4 * t));
    xs += (xv.x + xv.y) + (xv.z + xv.w);
#if Q4_TC_LO_MOE
    uint32_t bh0, bh1, bl0, bl1;
    q4_tc_hl4(xv, bh0, bh1, bl0, bl1);
#else
    uint32_t bh0, bh1;
    q4_tc_h4(xv, bh0, bh1);
#endif
#pragma unroll
    for (int r = 0; r < TILES; ++r) {
      const uint32_t* tile = streams + ((size_t)(tile0 + r) * tc + j) * TR::W;
      const uint32_t ra = q4_decode_step<T>(tile, sa);
      const uint32_t rb = q4_decode_step<T>(tile, sb);
      const uint32_t a0 = q4_tc_pair_f16(ra, 0x5140u, sub2);
      const uint32_t a1 = q4_tc_pair_f16(rb, 0x5140u, sub2);
      const uint32_t a2 = q4_tc_pair_f16(ra, 0x5342u, sub2);
      const uint32_t a3 = q4_tc_pair_f16(rb, 0x5342u, sub2);
      q4_tc_mma(acc[r], a0, a1, a2, a3, bh0, bh1);
#if Q4_TC_LO_MOE
      q4_tc_mma(acc[r], a0, a1, a2, a3, bl0, bl1);
#endif
    }
  }
  xs += __shfl_xor_sync(0xffffffffu, xs, 1);
  xs += __shfl_xor_sync(0xffffffffu, xs, 2);
  const int n0 = 2 * t, n1 = n0 + 1;
  const float xs0 = __shfl_sync(0xffffffffu, xs, n0 * 4);
  const float xs1 = __shfl_sync(0xffffffffu, xs, n1 * 4);
#pragma unroll
  for (int r = 0; r < TILES; ++r) {
    acc[r][0] = fmaf(-frac, xs0, acc[r][0]);
    acc[r][1] = fmaf(-frac, xs1, acc[r][1]);
    acc[r][2] = fmaf(-frac, xs0, acc[r][2]);
    acc[r][3] = fmaf(-frac, xs1, acc[r][3]);
  }
  if (NW > 1) {
    if (warp > 0) {
#pragma unroll
      for (int r = 0; r < TILES; ++r) {
#pragma unroll
        for (int i = 0; i < 4; ++i) red[((warp * 32 + lane) * TILES + r) * 4 + i] = acc[r][i];
      }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int w = 1; w < NW; ++w) {
#pragma unroll
        for (int r = 0; r < TILES; ++r) {
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[r][i] += red[((w * 32 + lane) * TILES + r) * 4 + i];
        }
      }
    }
  }
  if (warp == 0) {
#pragma unroll
    for (int r = 0; r < TILES; ++r) {
      const int ra_ = (tile0 + r) * 16 + g, rb_ = ra_ + 8;
      if (ra_ < N) {
        const float sa_ = unit * __half2float(__ldg(s_row + ra_));
        const float sb_ = unit * __half2float(__ldg(s_row + rb_));
        if ((mask >> n0) & 1u) {
          y[yo[n0] + ra_] = acc[r][0] * sa_;
          y[yo[n0] + rb_] = acc[r][2] * sb_;
        }
        if ((mask >> n1) & 1u) {
          y[yo[n1] + ra_] = acc[r][1] * sa_;
          y[yo[n1] + rb_] = acc[r][3] * sb_;
        }
      }
    }
  }
}

template <bool SHARED_X, int NW>
__device__ __forceinline__ void q4_moe_tc_body(const float* __restrict__ x, const uint64_t* __restrict__ tb_streams,
                                               const uint64_t* __restrict__ tb_srow,
                                               const uint32_t* __restrict__ tb_tier,
                                               const float* __restrict__ tb_unit, const int* __restrict__ uids,
                                               const unsigned int* __restrict__ umask, const int* __restrict__ n_uniq,
                                               const int* __restrict__ top_ids, float* __restrict__ y, int N, int K) {
  __shared__ int xo[8], yo[8];
  __shared__ float red[NW * 32 * 8];
  const int u = blockIdx.y;
  if (u >= *n_uniq) return;
  const int e = uids[u];
  const unsigned int mask = umask[u];
  if ((int)threadIdx.x < 8) {
    const int m = (int)threadIdx.x;
    int xoff = 0, yoff = 0;
    if ((mask >> m) & 1u) {
      int slot = 0;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (top_ids[m * 8 + k] == e) slot = k;
      }
      xoff = SHARED_X ? m * K : (m * 8 + slot) * K;
      yoff = (m * 8 + slot) * N;
    }
    xo[m] = xoff;
    yo[m] = yoff;
  }
  __syncthreads();
  const uint32_t* st = reinterpret_cast<const uint32_t*>(tb_streams[e]);
  const __half* sr = reinterpret_cast<const __half*>(tb_srow[e]);
  const float unit = tb_unit[e];
  switch (tb_tier[e]) {
    case 0: q4_moe_tc_run<0, NW>(x, st, sr, y, N, K, unit, mask, xo, yo, red); break;
    case 1: q4_moe_tc_run<1, NW>(x, st, sr, y, N, K, unit, mask, xo, yo, red); break;
    case 2: q4_moe_tc_run<2, NW>(x, st, sr, y, N, K, unit, mask, xo, yo, red); break;
    case 3: q4_moe_tc_run<3, NW>(x, st, sr, y, N, K, unit, mask, xo, yo, red); break;
    case 4: q4_moe_tc_run<4, NW>(x, st, sr, y, N, K, unit, mask, xo, yo, red); break;
    case 5: q4_moe_tc_run<5, NW>(x, st, sr, y, N, K, unit, mask, xo, yo, red); break;
    default: q4_moe_tc_run<6, NW>(x, st, sr, y, N, K, unit, mask, xo, yo, red); break;
  }
}

#define Q4_MOE_TC_KERNEL(NAME, SHARED, NW)                                                             \
  extern "C" __global__ void __launch_bounds__((NW) * 32)                                             \
      qwen4_moe_gemv_tc_##NAME##_w##NW(const float* __restrict__ x, const uint64_t* __restrict__ tb_streams, \
                                       const uint64_t* __restrict__ tb_srow,                           \
                                       const uint32_t* __restrict__ tb_tier,                           \
                                       const float* __restrict__ tb_unit, const int* __restrict__ uids, \
                                       const unsigned int* __restrict__ umask,                         \
                                       const int* __restrict__ n_uniq, const int* __restrict__ top_ids, \
                                       float* __restrict__ y, int N, int K) {                           \
    q4_moe_tc_body<SHARED, NW>(x, tb_streams, tb_srow, tb_tier, tb_unit, uids, umask, n_uniq, top_ids, y, N, K); \
  }
Q4_MOE_TC_KERNEL(gu, true, 2)
Q4_MOE_TC_KERNEL(gu, true, 4)
Q4_MOE_TC_KERNEL(gu, true, 8)
Q4_MOE_TC_KERNEL(dn, false, 2)
Q4_MOE_TC_KERNEL(dn, false, 4)
Q4_MOE_TC_KERNEL(dn, false, 8)

// 라우터 top-8 + 고유 전문가 합집합 압축 + 공유 전문가 게이트(sigmoid) — 로짓은 BF16 TC 커널이 먼저 계산한다.
// grid = 1, block = 256. 워프(0..M-1)가 레지스터 v[8]로 softmax+top-8(SMEM 8 KiB 제거), wsg 로드는 커널 선두 선발행.
extern "C" __global__ void __launch_bounds__(256)
qwen4_moe_router_top8_m_f32(const float* __restrict__ x, const uint16_t* __restrict__ wsg,
                            const float* __restrict__ logits, int* __restrict__ top_ids, float* __restrict__ top_w,
                            float* __restrict__ sg_out, int* __restrict__ uids, unsigned int* __restrict__ umask,
                            int* __restrict__ n_uniq, int M) {
  __shared__ int sel[8][8];
  __shared__ int wcnt_s[8];
  __shared__ float sgr[8][8];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int e0 = tid * 8;
  // wsg(BF16 4 KiB) 선두 선발행: softmax/top-8/합집합 계산 동안 L2 지연 은닉
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wsg + e0));
  if (warp < M) {
    const float* lg = logits + (size_t)warp * 256 + lane * 8;
    const float4 l0 = __ldcg(reinterpret_cast<const float4*>(lg));
    const float4 l1 = __ldcg(reinterpret_cast<const float4*>(lg + 4));
    float v[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
    float mx = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])), fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
    mx = q4c_warp_max(mx);
    float ex = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = expf(v[i] - mx);
      ex += v[i];
    }
    const float inv_sum = 1.0f / q4c_warp_sum(ex);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv_sum;
    float sel_p = 0.f, tot = 0.f;
    int sel_i = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      float bv = v[0];
      int bi = lane * 8;
#pragma unroll
      for (int i = 1; i < 8; ++i) {
        if (v[i] > bv) { bv = v[i]; bi = lane * 8 + i; }
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      if ((bi >> 3) == lane) {
        const int wi = bi & 7;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (i == wi) v[i] = -1.0f;
        }
      }
      if (lane == r) { sel_p = bv; sel_i = bi; }
      tot += bv;
    }
    tot = fmaxf(tot, 6.1035156e-5f);
    if (lane < 8) {
      top_ids[warp * 8 + lane] = sel_i;
      top_w[warp * 8 + lane] = sel_p / tot;
      sel[warp][lane] = sel_i;
    }
  }
  __syncthreads();
  {  // 전문가 합집합 압축(스레드 = 전문가 번호)
    unsigned int mk = 0;
    for (int m = 0; m < M; ++m) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (sel[m][k] == tid) mk |= 1u << m;
      }
    }
    const bool has = mk != 0;
    const unsigned int bal = __ballot_sync(0xffffffffu, has);
    const int wpos = __popc(bal & ((1u << lane) - 1u));
    if (lane == 0) wcnt_s[warp] = __popc(bal);
    __syncthreads();
    int base = 0, total = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) base += wcnt_s[w];
      total += wcnt_s[w];
    }
    if (has) {
      uids[base + wpos] = tid;
      umask[base + wpos] = mk;
    }
    if (tid == 0) *n_uniq = total;
  }
  {  // 공유 전문가 게이트 dot: sg_out[m] = sigmoid(wsg · x[m])
    float wf[8];
    q4c_unpack_bf8(wv, wf);
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < M) {
        const float4 xa = __ldg(reinterpret_cast<const float4*>(x + (size_t)m * 2048 + e0));
        const float4 xb = __ldg(reinterpret_cast<const float4*>(x + (size_t)m * 2048 + e0 + 4));
        float a = 0.f;
        a = fmaf(wf[0], xa.x, fmaf(wf[1], xa.y, fmaf(wf[2], xa.z, fmaf(wf[3], xa.w, a))));
        a = fmaf(wf[4], xb.x, fmaf(wf[5], xb.y, fmaf(wf[6], xb.z, fmaf(wf[7], xb.w, a))));
        const float v = q4c_warp_sum(a);
        if (lane == 0) sgr[warp][m] = v;
      }
    }
    __syncthreads();
    if (tid < M) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) s += sgr[w][tid];
      sg_out[tid] = q4c_sigmoid(s);
    }
  }
}

// ═════════════════════════════════════════════════════════════════════════════
// Q4 Phase A: 디코드 검증창(M≤8) INT8 W8A8 Tensor Core(mma.m16n8k32.s8) 단일 파이프라인
// ═════════════════════════════════════════════════════════════════════════════
// 프리필(qwen4_prefill_sm86.cu)과 100% 동일한 INT8 규약(32-k 교차 배치 + s8 무손실 중심화 + s32 정확 누산):
//   y[m][n] = sx[m] · unit · s_row[n] · ( Σ_k s8w · qx + corr · sq[m] )
// 기존 FP32→FP16 hi+lo 2중 변환·2× mma·q→f16 역양자화를 전 층에서 제거한다.

__device__ __forceinline__ void q4_mma_s8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int T> struct Q4I8 { static constexpr int C8 = Q4Tier<T>::CFL + ((T <= 2) ? 2 : 0); };
template <int T>
__device__ __forceinline__ uint32_t q4_s8(uint32_t q) {
  if constexpr (Q4I8<T>::C8 == 128) return q ^ 0x80808080u;
  else return (q + (uint32_t)(128 - Q4I8<T>::C8) * 0x01010101u) ^ 0x80808080u;
}
template <int T>
__device__ __forceinline__ float q4_i8_corr() {
  return (float)(Q4I8<T>::C8 - Q4Tier<T>::CFL) - Q4Tier<T>::FRAC;
}
__device__ __forceinline__ int q4_i8_pos(int kk) {
  return (kk < 16) ? (8 * (kk >> 2) + (kk & 3)) : (8 * ((kk - 16) >> 2) + 4 + (kk & 3));
}

// 1) Dense Packed INT8 W8A8 GEMV (M≤8). grid = (N/16), block = NW*32.
//    2타일(K=32)을 1회 mma.m16n8k32.s8로 처리: 가중치 q→s8 1명령, 활성 s8 8 B 1회 로드.
template <int T, int NW>
__device__ __forceinline__ void q4_gemv_tier_i8_m8(const int8_t* __restrict__ xq, const float* __restrict__ sx,
                                                   const float* __restrict__ sq, const uint32_t* __restrict__ streams,
                                                   const __half* __restrict__ s_row, float* __restrict__ y, int N,
                                                   int K, int M, float unit) {
  typedef Q4Tier<T> TR;
  __shared__ int red[NW][32][4];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int blk = blockIdx.x;
  const int tc2 = K >> 5;  // 32-k 그룹 수
  const Q4Step sa = q4_make_step<T>(lane);
  const Q4Step sb = q4_make_step<T>(lane + 32);
  int acc[4] = {0, 0, 0, 0};
  const uint32_t* base = streams + (size_t)blk * (tc2 * 2) * TR::W;
  const bool active_g = g < M;
  const int8_t* xg = xq + (size_t)g * K;
  for (int j2 = warp; j2 < tc2; j2 += NW) {
    const uint32_t* t0 = base + (size_t)(j2 * 2) * TR::W;
    const uint32_t* t1 = t0 + TR::W;
    const uint32_t a0 = q4_s8<T>(q4_decode_step<T>(t0, sa));
    const uint32_t a1 = q4_s8<T>(q4_decode_step<T>(t0, sb));
    const uint32_t a2 = q4_s8<T>(q4_decode_step<T>(t1, sa));
    const uint32_t a3 = q4_s8<T>(q4_decode_step<T>(t1, sb));
    uint2 xv = make_uint2(0u, 0u);
    if (active_g) xv = __ldg(reinterpret_cast<const uint2*>(xg + (size_t)j2 * 32 + 8 * t));
    q4_mma_s8(acc, a0, a1, a2, a3, xv.x, xv.y);
  }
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
    const int ra = blk * 16 + g, rb = ra + 8;
    if (ra < N) {
      const float sa_ = unit * __half2float(__ldg(s_row + ra));
      const float sb_ = unit * __half2float(__ldg(s_row + rb));
      const float corr = q4_i8_corr<T>();
      const int n0 = 2 * t, n1 = n0 + 1;
      if (n0 < M) {
        const float xs = __ldg(sx + n0);
        const float cq = corr * __ldg(sq + n0);
        y[(size_t)n0 * N + ra] = ((float)acc[0] + cq) * (xs * sa_);
        y[(size_t)n0 * N + rb] = ((float)acc[2] + cq) * (xs * sb_);
      }
      if (n1 < M) {
        const float xs = __ldg(sx + n1);
        const float cq = corr * __ldg(sq + n1);
        y[(size_t)n1 * N + ra] = ((float)acc[1] + cq) * (xs * sa_);
        y[(size_t)n1 * N + rb] = ((float)acc[3] + cq) * (xs * sb_);
      }
    }
  }
}

#define Q4_TIER_I8_KERNEL(T, NAME, NW)                                                                \
  extern "C" __global__ void __launch_bounds__(NW * 32)                                               \
      qwen4_fitq_gemv_i8_##NAME##_w##NW##_m8(const int8_t* __restrict__ xq,                           \
                                             const float* __restrict__ sx,                            \
                                             const float* __restrict__ sq,                            \
                                             const uint32_t* __restrict__ st,                         \
                                             const __half* __restrict__ sr, float* __restrict__ y,    \
                                             int N, int K, int M, float unit) {                       \
    q4_gemv_tier_i8_m8<T, NW>(xq, sx, sq, st, sr, y, N, K, M, unit);                                  \
  }
#define Q4_TIER_I8_KERNELS(T, NAME) Q4_TIER_I8_KERNEL(T, NAME, 4) Q4_TIER_I8_KERNEL(T, NAME, 8) Q4_TIER_I8_KERNEL(T, NAME, 16)
Q4_TIER_I8_KERNELS(0, t2)
Q4_TIER_I8_KERNELS(1, t2p5)
Q4_TIER_I8_KERNELS(2, t3)
Q4_TIER_I8_KERNELS(3, t3p5)
Q4_TIER_I8_KERNELS(4, t4)
Q4_TIER_I8_KERNELS(5, t5)
Q4_TIER_I8_KERNELS(6, t6)

// 2) MoE INT8 W8A8 GEMV (M≤8, TILES=2 = 32행/블록, 중복 제거 전문가당 단일 패스).
//    grid = (N/32, 64), block = NW*32.
template <int T, int NW>
__device__ __forceinline__ void q4_moe_i8_run(const int8_t* __restrict__ xq, const float* __restrict__ sx,
                                              const float* __restrict__ sq, const uint32_t* __restrict__ streams,
                                              const __half* __restrict__ s_row, float* __restrict__ y, int N,
                                              int K, float unit, unsigned mask, const int* xo, const int* xidx,
                                              const int* yo, int* red) {
  constexpr int TILES = 2;
  typedef Q4Tier<T> TR;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int tc2 = K >> 5;
  const Q4Step sa = q4_make_step<T>(lane);
  const Q4Step sb = q4_make_step<T>(lane + 32);
  int acc[TILES][4];
#pragma unroll
  for (int r = 0; r < TILES; ++r) {
    acc[r][0] = 0; acc[r][1] = 0; acc[r][2] = 0; acc[r][3] = 0;
  }
  const int tile0 = (int)blockIdx.x * TILES;
  const bool active_g = (mask >> g) & 1u;
  const int8_t* xg = xq + xo[g];
  for (int j2 = warp; j2 < tc2; j2 += NW) {
    uint2 xv = make_uint2(0u, 0u);
    if (active_g) xv = __ldg(reinterpret_cast<const uint2*>(xg + (size_t)j2 * 32 + 8 * t));
#pragma unroll
    for (int r = 0; r < TILES; ++r) {
      const uint32_t* t0 = streams + ((size_t)(tile0 + r) * (tc2 * 2) + j2 * 2) * TR::W;
      const uint32_t* t1 = t0 + TR::W;
      const uint32_t a0 = q4_s8<T>(q4_decode_step<T>(t0, sa));
      const uint32_t a1 = q4_s8<T>(q4_decode_step<T>(t0, sb));
      const uint32_t a2 = q4_s8<T>(q4_decode_step<T>(t1, sa));
      const uint32_t a3 = q4_s8<T>(q4_decode_step<T>(t1, sb));
      q4_mma_s8(acc[r], a0, a1, a2, a3, xv.x, xv.y);
    }
  }
  if (NW > 1) {
    if (warp > 0) {
#pragma unroll
      for (int r = 0; r < TILES; ++r) {
#pragma unroll
        for (int i = 0; i < 4; ++i) red[((warp * 32 + lane) * TILES + r) * 4 + i] = acc[r][i];
      }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int w = 1; w < NW; ++w) {
#pragma unroll
        for (int r = 0; r < TILES; ++r) {
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[r][i] += red[((w * 32 + lane) * TILES + r) * 4 + i];
        }
      }
    }
  }
  if (warp == 0) {
    const float corr = q4_i8_corr<T>();
    const int n0 = 2 * t, n1 = n0 + 1;
    const bool m0 = (mask >> n0) & 1u;
    const bool m1 = (mask >> n1) & 1u;
    const float xs0 = m0 ? __ldg(sx + xidx[n0]) : 0.f;
    const float cq0 = m0 ? corr * __ldg(sq + xidx[n0]) : 0.f;
    const float xs1 = m1 ? __ldg(sx + xidx[n1]) : 0.f;
    const float cq1 = m1 ? corr * __ldg(sq + xidx[n1]) : 0.f;
#pragma unroll
    for (int r = 0; r < TILES; ++r) {
      const int ra = (tile0 + r) * 16 + g, rb = ra + 8;
      if (ra < N) {
        const float sa_ = unit * __half2float(__ldg(s_row + ra));
        const float sb_ = unit * __half2float(__ldg(s_row + rb));
        if (m0) {
          y[yo[n0] + ra] = ((float)acc[r][0] + cq0) * (xs0 * sa_);
          y[yo[n0] + rb] = ((float)acc[r][2] + cq0) * (xs0 * sb_);
        }
        if (m1) {
          y[yo[n1] + ra] = ((float)acc[r][1] + cq1) * (xs1 * sa_);
          y[yo[n1] + rb] = ((float)acc[r][3] + cq1) * (xs1 * sb_);
        }
      }
    }
  }
}

template <bool SHARED_X, int NW>
__device__ __forceinline__ void q4_moe_i8_body(const int8_t* __restrict__ xq, const float* __restrict__ sx,
                                               const float* __restrict__ sq, const uint64_t* __restrict__ tb_streams,
                                               const uint64_t* __restrict__ tb_srow,
                                               const uint32_t* __restrict__ tb_tier,
                                               const float* __restrict__ tb_unit, const int* __restrict__ uids,
                                               const unsigned int* __restrict__ umask, const int* __restrict__ n_uniq,
                                               const int* __restrict__ top_ids, float* __restrict__ y, int N, int K) {
  __shared__ int xo[8], xidx[8], yo[8];
  __shared__ int red[NW * 32 * 8];
  const int u = blockIdx.y;
  if (u >= *n_uniq) return;
  const int e = uids[u];
  const unsigned int mask = umask[u];
  if ((int)threadIdx.x < 8) {
    const int m = (int)threadIdx.x;
    int xoff = 0, xi = 0, yoff = 0;
    if ((mask >> m) & 1u) {
      int slot = 0;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (top_ids[m * 8 + k] == e) slot = k;
      }
      xi = SHARED_X ? m : (m * 8 + slot);
      xoff = xi * K;
      yoff = (m * 8 + slot) * N;
    }
    xo[m] = xoff;
    xidx[m] = xi;
    yo[m] = yoff;
  }
  __syncthreads();
  const uint32_t* st = reinterpret_cast<const uint32_t*>(tb_streams[e]);
  const __half* sr = reinterpret_cast<const __half*>(tb_srow[e]);
  const float unit = tb_unit[e];
  switch (tb_tier[e]) {
    case 0: q4_moe_i8_run<0, NW>(xq, sx, sq, st, sr, y, N, K, unit, mask, xo, xidx, yo, red); break;
    case 1: q4_moe_i8_run<1, NW>(xq, sx, sq, st, sr, y, N, K, unit, mask, xo, xidx, yo, red); break;
    case 2: q4_moe_i8_run<2, NW>(xq, sx, sq, st, sr, y, N, K, unit, mask, xo, xidx, yo, red); break;
    case 3: q4_moe_i8_run<3, NW>(xq, sx, sq, st, sr, y, N, K, unit, mask, xo, xidx, yo, red); break;
    case 4: q4_moe_i8_run<4, NW>(xq, sx, sq, st, sr, y, N, K, unit, mask, xo, xidx, yo, red); break;
    case 5: q4_moe_i8_run<5, NW>(xq, sx, sq, st, sr, y, N, K, unit, mask, xo, xidx, yo, red); break;
    default: q4_moe_i8_run<6, NW>(xq, sx, sq, st, sr, y, N, K, unit, mask, xo, xidx, yo, red); break;
  }
}

#define Q4_MOE_I8_KERNEL(NAME, SHARED, NW)                                                               \
  extern "C" __global__ void __launch_bounds__((NW) * 32)                                                \
      qwen4_moe_gemv_i8_##NAME##_w##NW(const int8_t* __restrict__ xq, const float* __restrict__ sx,      \
                                       const float* __restrict__ sq,                                     \
                                       const uint64_t* __restrict__ tb_streams,                          \
                                       const uint64_t* __restrict__ tb_srow,                             \
                                       const uint32_t* __restrict__ tb_tier,                             \
                                       const float* __restrict__ tb_unit, const int* __restrict__ uids,  \
                                       const unsigned int* __restrict__ umask,                           \
                                       const int* __restrict__ n_uniq, const int* __restrict__ top_ids,  \
                                       float* __restrict__ y, int N, int K) {                            \
    q4_moe_i8_body<SHARED, NW>(xq, sx, sq, tb_streams, tb_srow, tb_tier, tb_unit, uids, umask, n_uniq, top_ids, y, N, K); \
  }
Q4_MOE_I8_KERNEL(gu, true, 2)
Q4_MOE_I8_KERNEL(gu, true, 4)
Q4_MOE_I8_KERNEL(dn, false, 2)
Q4_MOE_I8_KERNEL(dn, false, 4)

// 3) Plain8 INT8 W8A8 GEMV (M≤8): u8 ^ 0x80808080u XOR 1명령 → mma.m16n8k32.s8.
//    SPLIT=true: grid=(N/(TILES*16), KS), block=TILES*KW*32 → part[ks][m][n] = acc * sx[m] (s_row는 reduce가 곱함).
//    SPLIT=false: grid=(ceil(N/(TILES*16)), 1), block=TILES*KW*32 → y[m][n] = acc * sx[m] * s_row[n].
template <int TILES, int KW, bool SPLIT>
__device__ __forceinline__ void q4_gemv_plain8_i8_body(const int8_t* __restrict__ xq, const float* __restrict__ sx,
                                                       const uint8_t* __restrict__ u8, const __half* __restrict__ s_row,
                                                       float* __restrict__ y, int N, int K, int M) {
  constexpr int NW = TILES * KW;
  __shared__ int red[NW][32][4];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int tile = warp / KW, kw = warp % KW;
  const int row0 = ((int)blockIdx.x * TILES + tile) * 16;
  const bool active = row0 < N;
  const int klen = SPLIT ? (K / (int)gridDim.y) : K;
  const int kbase = SPLIT ? ((int)blockIdx.y * klen) : 0;
  const int rA = min(row0 + g, N - 1), rB = min(row0 + g + 8, N - 1);
  const uint8_t* pA = u8 + (size_t)rA * K + kbase;
  const uint8_t* pB = u8 + (size_t)rB * K + kbase;
  const bool active_g = g < M;
  const int8_t* xg = xq + (size_t)g * K + kbase;
  int acc[4] = {0, 0, 0, 0};
  const int steps = klen >> 5;  // 32-k 스텝 수
  for (int s = kw; s < steps; s += KW) {
    uint2 xv = make_uint2(0u, 0u);
    if (active_g) xv = __ldg(reinterpret_cast<const uint2*>(xg + (size_t)s * 32 + 8 * t));
    if (active) {
      const size_t ko = (size_t)s * 32 + 4 * t;
      const uint32_t a0 = __ldg(reinterpret_cast<const uint32_t*>(pA + ko)) ^ 0x80808080u;
      const uint32_t a1 = __ldg(reinterpret_cast<const uint32_t*>(pB + ko)) ^ 0x80808080u;
      const uint32_t a2 = __ldg(reinterpret_cast<const uint32_t*>(pA + ko + 16)) ^ 0x80808080u;
      const uint32_t a3 = __ldg(reinterpret_cast<const uint32_t*>(pB + ko + 16)) ^ 0x80808080u;
      q4_mma_s8(acc, a0, a1, a2, a3, xv.x, xv.y);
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
    const int ra = row0 + g, rb = ra + 8;
    const int n0 = 2 * t, n1 = n0 + 1;
    if constexpr (SPLIT) {
      float* po = y + (size_t)blockIdx.y * M * N;
      if (n0 < M) {
        const float xs = __ldg(sx + n0);
        po[(size_t)n0 * N + ra] = (float)acc[0] * xs;
        po[(size_t)n0 * N + rb] = (float)acc[2] * xs;
      }
      if (n1 < M) {
        const float xs = __ldg(sx + n1);
        po[(size_t)n1 * N + ra] = (float)acc[1] * xs;
        po[(size_t)n1 * N + rb] = (float)acc[3] * xs;
      }
    } else {
      const float sa_ = __half2float(__ldg(s_row + ra));
      const float sb_ = __half2float(__ldg(s_row + rb));
      if (n0 < M) {
        const float xs = __ldg(sx + n0);
        y[(size_t)n0 * N + ra] = (float)acc[0] * (xs * sa_);
        y[(size_t)n0 * N + rb] = (float)acc[2] * (xs * sb_);
      }
      if (n1 < M) {
        const float xs = __ldg(sx + n1);
        y[(size_t)n1 * N + ra] = (float)acc[1] * (xs * sa_);
        y[(size_t)n1 * N + rb] = (float)acc[3] * (xs * sb_);
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(256)
qwen4_fitq_gemv_plain8_i8_t2k4_split_m8(const int8_t* __restrict__ xq, const float* __restrict__ sx,
                                        const uint8_t* __restrict__ u8, const __half* __restrict__ sr,
                                        float* __restrict__ part, int N, int K, int M) {
  q4_gemv_plain8_i8_body<2, 4, true>(xq, sx, u8, sr, part, N, K, M);
}
extern "C" __global__ void __launch_bounds__(128)
qwen4_fitq_gemv_plain8_i8_t4k1_m8(const int8_t* __restrict__ xq, const float* __restrict__ sx,
                                  const uint8_t* __restrict__ u8, const __half* __restrict__ sr,
                                  float* __restrict__ y, int N, int K, int M) {
  q4_gemv_plain8_i8_body<4, 1, false>(xq, sx, u8, sr, y, N, K, M);
}
extern "C" __global__ void __launch_bounds__(128)
qwen4_fitq_gemv_plain8_i8_t1k4_m8(const int8_t* __restrict__ xq, const float* __restrict__ sx,
                                  const uint8_t* __restrict__ u8, const __half* __restrict__ sr,
                                  float* __restrict__ y, int N, int K, int M) {
  q4_gemv_plain8_i8_body<1, 4, false>(xq, sx, u8, sr, y, N, K, M);
}

// 4) MoE SwiGLU + RHT256 → INT8 직출력(M≤8). grid = (8, M), block = 256.
//    xdn_q[M*8][512] (교차 배치), sx_dn[M*8], sq_dn[M*8].
extern "C" __global__ void __launch_bounds__(256)
qwen4_moe_swiglu_rht_i8_m8(const float* __restrict__ y_gu, const int* __restrict__ ids,
                           const uint64_t* __restrict__ tb_gu_osign, const uint64_t* __restrict__ tb_dn_sin,
                           int8_t* __restrict__ xdn_q, float* __restrict__ sx_dn, float* __restrict__ sq_dn) {
  __shared__ float yv[1024];
  __shared__ float red[2];
  const int slot = blockIdx.x, row = blockIdx.y;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int gslot = row * 8 + slot;
  const int e = ids[gslot];
  const uint32_t* osg = reinterpret_cast<const uint32_t*>(tb_gu_osign[e]);
  {
    const float4 v = q4c_ld4(y_gu + (size_t)gslot * 1024 + warp * 128 + lane * 4);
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
    for (int i = 0; i < 8; ++i) {
      v[i] *= sc;
      am = fmaxf(am, fabsf(v[i]));
    }
    am = q4c_warp_max(am);
    if (lane == 0) red[warp] = am;
  }
  __syncthreads();
  const float am = fmaxf(red[0], red[1]);
  __syncthreads();
  if (warp < 2) {
    const float invq = am > 0.f ? 127.0f / am : 0.f;
    const int base = warp * 256 + lane * 8;
    int qi[8], qs = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      qi[i] = __float2int_rn(v[i] * invq);
      qs += qi[i];
    }
    const uint32_t w0 = (uint32_t)(qi[0] & 255) | ((uint32_t)(qi[1] & 255) << 8) | ((uint32_t)(qi[2] & 255) << 16) | ((uint32_t)(qi[3] & 255) << 24);
    const uint32_t w1 = (uint32_t)(qi[4] & 255) | ((uint32_t)(qi[5] & 255) << 8) | ((uint32_t)(qi[6] & 255) << 16) | ((uint32_t)(qi[7] & 255) << 24);
    int8_t* dst = xdn_q + (size_t)gslot * 512;
    *reinterpret_cast<uint32_t*>(dst + (base & ~31) + q4_i8_pos(base & 31)) = w0;
    *reinterpret_cast<uint32_t*>(dst + (base & ~31) + q4_i8_pos((base + 4) & 31)) = w1;
    const float ws = q4c_warp_sum((float)qs);
    if (lane == 0) red[warp] = ws;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    sx_dn[gslot] = am / 127.0f;
    sq_dn[gslot] = red[0] + red[1];
  }
}

