#pragma once
// 단독·배치 드래프트의 공통 계산. 슬롯 경계와 행 인덱스만 호출부가 지정한다.
#include <stdint.h>

#include "qwen4_common.cuh"

#define Q4D_H 2048
#define Q4D_HD 128
#define Q4D_FF 6144
#define Q4D_EPS 1e-6f
#define Q4D_CAP 4096          // 링 셀 수(위치 & 4095). 윈도 2048 + 블록 8 + 여유
#define Q4D_NSPLIT 64         // 어텐션 키 분할 수
#define Q4D_PSTR 132          // 분할 부분결과 행 폭: [m, l, pad, pad, acc128]
#define Q4D_VOCAB 248320
#define Q4D_RANK 256
#define Q4D_TOPK 16
#define Q4D_NB1 31            // top-k 1단계 블록 수(블록당 8192 원소): 31×8192 ≥ 248320

// ───────────────────────────── 동적 컨볼루션(2탭, 그룹 16) ─────────────────────────────
// dyn: [행][512] = [s(2)][o(2)][그룹 128]; doff = s·256. base: [s][o][2048] BF16(이 s의 시작 포인터).
// ADD = false: out = conv(x), true: out += conv(x)(잔차 가산). grid = ceil(rows·2048/256), block = 256.
template <bool ADD>
__device__ __forceinline__ void q4d_conv_body(const float* __restrict__ x, const float* __restrict__ dyn,
                                              const uint16_t* __restrict__ base, float* __restrict__ out, int doff, int width = 0) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  const int t = i >> 11, c = i & 2047;
  const float* dr = dyn + (size_t)t * 512 + doff;
  float acc = (q4c_bf16(base, c) + dr[c >> 4]) * x[i];
  if (width ? t % width > 0 : t > 0) acc = fmaf(q4c_bf16(base, 2048 + c) + dr[128 + (c >> 4)], x[i - Q4D_H], acc);
  if (ADD) out[i] += acc;
  else out[i] = acc;
}

// ───────────────────────────── RoPE(neox, θ=1e7, 전 128차원) ─────────────────────────────
// 각도는 fp64로 계산(스택 0을 위해 pow/sincos 대신 exp2 + sincospi). t = 쌍 인덱스(0..63).
__device__ __forceinline__ void q4d_rope_cs(int pos, int t, float& c, float& s) {
  const double inv = exp2(-((double)t) * (2.0 / 128.0) * 23.253496664211536);  // 1e7^(-2t/128)
  const double ph = ((double)pos * inv) * 0.3183098861837907;                    // 각도/π
  const double r = ph - 2.0 * rint(ph * 0.5);
  double sd, cd;
  sincospi(r, &sd, &cd);
  c = (float)cd;
  s = (float)sd;
}

// 헤드 하나(128차원, 스레드 128개): RMSNorm(일반 w) + neox RoPE → 결과를 sx에 남긴다.
__device__ __forceinline__ float q4d_norm_rope(float x, const uint16_t* __restrict__ nw, int pos, float* sx, float* red) {
  const int t = threadIdx.x;
  const float ss = q4c_block_sum<128>(x * x, red);
  const float inv = 1.0f / sqrtf(ss / (float)Q4D_HD + Q4D_EPS);
  sx[t] = x * inv * q4c_bf16(nw, t);
  __syncthreads();
  const int j = t & 63;
  float c, s;
  q4d_rope_cs(pos, j, c, s);
  const float a = sx[j], b = sx[j + 64];
  const float r = (t < 64) ? (a * c - b * s) : (b * c + a * s);
  __syncthreads();
  return r;
}


__device__ __forceinline__ void q4d_qk_prep(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                          const uint16_t* __restrict__ qn, const uint16_t* __restrict__ kn, float* __restrict__ ring_k,
                          float* __restrict__ ring_v, int start, float* __restrict__ q_out, int row) {
  __shared__ float sx[128];
  __shared__ float red[4];
  const int hd = blockIdx.y, t = threadIdx.x;
  const int pos = start + blockIdx.x;
  if (hd < 16) {
    const float r = q4d_norm_rope(q[(size_t)row * 2048 + hd * 128 + t], qn, pos, sx, red);
    q_out[(size_t)row * 2048 + hd * 128 + t] = r;
  } else {
    const int kh = hd - 16;
    const float r = q4d_norm_rope(k[(size_t)row * 256 + kh * 128 + t], kn, pos, sx, red);
    const size_t cell = ((size_t)(pos & (Q4D_CAP - 1)) * 2 + kh) * 128 + t;
    ring_k[cell] = r;
    ring_v[cell] = v[(size_t)row * 256 + kh * 128 + t];
  }
}

__device__ __forceinline__ void q4d_attn_part(const float* __restrict__ q, const float* __restrict__ ring_k,
                            const float* __restrict__ ring_v, int s, float* __restrict__ part,
                            int bmode, int width = 8, int base = 0) {
  __shared__ __align__(16) float sk[32 * Q4D_HD];
  __shared__ __align__(16) float sv[32 * Q4D_HD];
  const int kh = blockIdx.x, split = blockIdx.y;
  const int tid = threadIdx.x, qi = tid >> 2, sl = tid & 3;
  const int row = qi >> 3, g = qi & 7;
  const int kmin = max(0, s - 2047), kmax = s + width - 1;
  const int total = kmax - kmin + 1;
  const int chunk = (total + Q4D_NSPLIT - 1) / Q4D_NSPLIT;
  const int start = kmin + split * chunk;
  const int end = min(kmax + 1, start + chunk);
  // bmode = 0: 인과(공식, is_causal=true). 1: 블록 내부 양방향(진단용 A/B — 수락률 비교 전용)
  const int qpos = bmode ? kmax : s + row;
  const int vis_lo = bmode ? kmin : max(0, s + row - 2047);

  float qv[32];
  {
    const float* qp = q + (size_t)(row + base) * 2048 + (kh * 8 + g) * 128 + sl * 32;
    const float scale = 0.08838834764831845f;  // 1/√128
#pragma unroll
    for (int i = 0; i < 32; i += 4) {
      const float4 t4 = *reinterpret_cast<const float4*>(qp + i);
      qv[i] = t4.x * scale;
      qv[i + 1] = t4.y * scale;
      qv[i + 2] = t4.z * scale;
      qv[i + 3] = t4.w * scale;
    }
  }
  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.f;
  float m = -INFINITY, l = 0.f;

  for (int ts = start; ts < end; ts += 32) {
    __syncthreads();
    // 타일 적재(K, V 각 32키 × 128차원 = 1024 float4 → 스레드당 32/width개)
#pragma unroll
    for (int r = 0; r < 32 / width; ++r) {
      const int f = tid + r * (32 * width);  // 0..1023
      const int j = f >> 5, d4 = (f & 31) * 4;
      const int p = ts + j;
      float4 kk = make_float4(0.f, 0.f, 0.f, 0.f), vv = kk;
      if (p < end) {
        const size_t cell = ((size_t)(p & (Q4D_CAP - 1)) * 2 + kh) * 128 + d4;
        kk = *reinterpret_cast<const float4*>(ring_k + cell);
        vv = *reinterpret_cast<const float4*>(ring_v + cell);
      }
      // 슬라이스 인터리브: 차원 d = 32·sl' + 4·i4 → 인덱스 i4·16 + sl'·4 (레인 4개의 sl 읽기가 연속 64 B라 smem 뱅크 충돌이 없다)
      const int so = j * Q4D_HD + ((d4 & 31) >> 2) * 16 + (d4 >> 5) * 4;
      *reinterpret_cast<float4*>(sk + so) = kk;
      *reinterpret_cast<float4*>(sv + so) = vv;
    }
    __syncthreads();
    const int nj = min(32, end - ts);
    for (int j = 0; j < nj; ++j) {
      const float* kp = sk + j * Q4D_HD + sl * 4;
      float sc = 0.f;
#pragma unroll
      for (int i = 0; i < 32; i += 4) {
        const float4 k4 = *reinterpret_cast<const float4*>(kp + (i >> 2) * 16);
        sc = fmaf(qv[i], k4.x, fmaf(qv[i + 1], k4.y, fmaf(qv[i + 2], k4.z, fmaf(qv[i + 3], k4.w, sc))));
      }
      sc += __shfl_xor_sync(0xffffffffu, sc, 1);
      sc += __shfl_xor_sync(0xffffffffu, sc, 2);
      const int p = ts + j;
      if (p <= qpos && p >= vis_lo) {
        const float mn = fmaxf(m, sc);
        const float a = __expf(m - mn);
        const float e = __expf(sc - mn);
        l = l * a + e;
        const float* vp = sv + j * Q4D_HD + sl * 4;
#pragma unroll
        for (int i = 0; i < 32; i += 4) {
          const float4 v4 = *reinterpret_cast<const float4*>(vp + (i >> 2) * 16);
          acc[i] = fmaf(e, v4.x, acc[i] * a);
          acc[i + 1] = fmaf(e, v4.y, acc[i + 1] * a);
          acc[i + 2] = fmaf(e, v4.z, acc[i + 2] * a);
          acc[i + 3] = fmaf(e, v4.w, acc[i + 3] * a);
        }
        m = mn;
      }
    }
  }
  float* po = part + ((size_t)(kh * Q4D_NSPLIT + split) * 64 + base * 8 + qi) * Q4D_PSTR;
  if (sl == 0) {
    po[0] = m;
    po[1] = l;
  }
#pragma unroll
  for (int i = 0; i < 32; i += 4) *reinterpret_cast<float4*>(po + 4 + sl * 32 + i) = make_float4(acc[i], acc[i + 1], acc[i + 2], acc[i + 3]);
}

__device__ __forceinline__ void q4d_select_path(const float* __restrict__ cval, const int* __restrict__ cidx, const float* __restrict__ hp,
                              const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ,
                              int anchor, int* __restrict__ drafts, int steps = 7) {
  __shared__ float score[Q4D_TOPK];
  __shared__ int prev_s;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) prev_s = anchor;
  __syncthreads();
  for (int p = 0; p < steps; ++p) {
    const int prev = prev_s;
    const int cand = cidx[p * Q4D_TOPK + warp];
    const uint16_t* pr = pred + (size_t)prev * Q4D_RANK;
    const uint16_t* sr = succ + (size_t)cand * Q4D_RANK;
    float v = 0.f;
    for (int i = lane; i < Q4D_RANK; i += 32) {
      const float ph = __fmul_rn(q4c_bf16(pr, i), hp[p * Q4D_RANK + i]);
      v = __fmaf_rn(ph, q4c_bf16(sr, i), v);
    }
    v = q4c_warp_sum(v);
    if (lane == 0) score[warp] = cval[p * Q4D_TOPK + warp] + v;
    __syncthreads();
    if (threadIdx.x == 0) {
      int best = 0;
      float bs = score[0];
      for (int k = 1; k < Q4D_TOPK; ++k)
        if (score[k] > bs) {
          bs = score[k];
          best = k;
        }
      const int tok = cidx[p * Q4D_TOPK + best];
      drafts[p] = tok;
      prev_s = tok;
    }
    __syncthreads();
  }
}
