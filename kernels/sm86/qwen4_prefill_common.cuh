#pragma once
// qwen4_prefill_sm86.cu 기능별 모듈 분할 — 아래 모듈 .cu가 공유하는 헤더.
// 커널(`__global__`)은 포함하지 않는다: 공용 매크로·헬퍼·구조체·템플릿만 원래 순서대로 둔다.
// 커널 정의는 {qwen4_prefill_moe2_sm86,qwen4_prefill_moe_sm86,qwen4_prefill_gdn_sm86,qwen4_prefill_misc_sm86,qwen4_prefill_dense_sm86}.cu 에 있다.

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
