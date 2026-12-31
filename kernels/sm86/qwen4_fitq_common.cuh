#pragma once
// qwen4_fitq_sm86.cu 기능별 모듈 분할 — 아래 모듈 .cu가 공유하는 헤더.
// 커널(`__global__`)은 포함하지 않는다: 공용 매크로·헬퍼·구조체·템플릿만 원래 순서대로 둔다.
// 커널 정의는 {qwen4_fitq_plain_sm86,qwen4_fitq_gemv_sm86,qwen4_fitq_moetc_sm86,qwen4_fitq_moe_sm86,qwen4_fitq_misc_sm86}.cu 에 있다.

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
