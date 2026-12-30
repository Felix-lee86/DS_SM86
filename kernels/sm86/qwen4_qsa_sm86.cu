// Qwen4 QSA(Query-Sparse Attention) 인덱서 커널(sm_86). Full-Attn 10층에서 `n_kv > 2051`일 때만 활성.
// Muse-Glimmer 커널·`qwen4_layers_sm86.cu`와 분리된 별도 cubin(`qwen4_qsa_sm86`).
//
// 수식(CPU 참조 `qwen4_forward_ref.rs::qwen4_full_attn_step`와 동일):
//   idx_proj = index_qk_proj[(4+1)*128, 2048] · x      (BF16 exact, 호출측 GEMV)
//   q_idx[h] = RoPE64(RMSNorm_(1+w)(idx_proj[h*128..]), pos)         h = 0..3
//   idx_k[pos] = idx_proj[512..640]  (원시 키, 층별 [ctx][128] f32 저장)
//   블록 b(= 연속 4토큰) 키: mean(idx_k[4b..4b+3]) → RMSNorm_(1+w) → RoPE64(·, 4b)   (4번째 토큰이 도착하는 순간 완성)
//   score[b] = Σ_h relu(q_idx[h]·blk_k[b]) / √128,   b < nvis = (pos+1)/4
//   선택 = 점수 상위 512블록(동점은 낮은 인덱스 우선) + 불완전 꼬리 토큰(nvis*4 .. pos)
//   어텐션 = 선택 토큰(≤ 2048+3개)만 softmax(qk/16)v · sigmoid(gate)
// n_kv ≤ 2051이면 모든 커널이 즉시 반환하고 어텐션 커널이 dense로 동작해 기존 경로와 비트 단위로 같다.
// 모든 커널은 디바이스 메타(`meta[0] = pos`, 행 m = pos+m)만 읽는다 → CUDA Graph 캡처 안전.

#include <cuda_fp16.h>
#include <stdint.h>
#include "qwen4_common.cuh"

#define Q4Q_EPS 1e-6f
#define Q4Q_DENSE_MAX 2051
#define Q4Q_TOPK 512
// 원시 인덱서 키는 직전 4토큰 블록 평균(pos & 3 == 3)에만 쓰므로 8192행 링으로 충분하다(M≤4096 청크에서도 겹침 0, 비트 동일).
#define Q4Q_IKC_RING 8192
#define Q4Q_IKC_MASK 8191

// neox half-split 부분 RoPE(앞 64차원, θ=1e7), fp64 각도(`qwen4_layers_sm86.cu::q4l_rope64`와 동일 수식).
__device__ __forceinline__ void q4q_rope64(float* v, int pos, int t) {
  if (t < 32) {
    const double inv = exp2(-((double)t) * (2.0 / 64.0) * 23.253496664211536);
    const double ph = ((double)pos * inv) * 0.3183098861837907;
    const double r = ph - 2.0 * rint(ph * 0.5);
    double sd, cd;
    sincospi(r, &sd, &cd);
    const float s = (float)sd, c = (float)cd;
    const float a = v[t], b = v[t + 32];
    v[t] = a * c - b * s;
    v[t + 32] = b * c + a * s;
  }
}

// 인덱서 q 4헤드(RMSNorm+RoPE) → qidx[row][4][128], 원시 키 → idxk[pos][128]. grid = (5, M), block = 128.
extern "C" __global__ void __launch_bounds__(128)
qwen4_qsa_prep_f32(const float* __restrict__ idx_proj, const uint16_t* __restrict__ q_norm,
                   const int* __restrict__ meta, float* __restrict__ qidx, float* __restrict__ idxk) {
  __shared__ float sx[128];
  __shared__ float red[4];
  const int b = blockIdx.x, row = blockIdx.y, t = threadIdx.x;
  const int pos = meta[0] + row;
  idx_proj += (size_t)row * 640;
  if (b < 4) {
    const float x = idx_proj[b * 128 + t];
    const float ss = q4c_block_sum<128>(x * x, red);
    const float inv = 1.0f / sqrtf(ss / 128.0f + Q4Q_EPS);
    sx[t] = x * inv * (1.0f + q4c_bf16(q_norm, t));
    __syncthreads();
    q4q_rope64(sx, pos, t);
    __syncthreads();
    qidx[((size_t)row * 4 + b) * 128 + t] = sx[t];
  } else {
    idxk[(size_t)(pos & Q4Q_IKC_MASK) * 128 + t] = idx_proj[512 + t];
  }
}

// 4번째 토큰(pos & 3 == 3)이 도착한 행에서만 블록 b = pos>>2의 키를 완성한다(FP16 저장: 256K에서 320→160 MB, 대역폭 2×). grid = M, block = 128.
extern "C" __global__ void __launch_bounds__(128)
qwen4_qsa_blockkey_f32(const float* __restrict__ idxk, const uint16_t* __restrict__ k_norm,
                       const int* __restrict__ meta, __half* __restrict__ blkk) {
  __shared__ float sx[128];
  __shared__ float red[4];
  const int row = blockIdx.x, t = threadIdx.x;
  const int pos = meta[0] + row;
  if ((pos & 3) != 3) return;
  const int b = pos >> 2;
  float m = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) m += idxk[(size_t)((4 * b + j) & Q4Q_IKC_MASK) * 128 + t];
  m /= 4.0f;
  const float ss = q4c_block_sum<128>(m * m, red);
  const float inv = 1.0f / sqrtf(ss / 128.0f + Q4Q_EPS);
  sx[t] = m * inv * (1.0f + q4c_bf16(k_norm, t));
  __syncthreads();
  q4q_rope64(sx, 4 * b, t);
  __syncthreads();
  blkk[(size_t)b * 128 + t] = __float2half(sx[t]);
}

// 블록 점수(FP16 blkk). CTA 하나 = 블록 64개씩 스트라이드(512K에서도 grid.x≤128로 빈 CTA 오버헤드 차단).
// grid = (min(128, ceil(max_blocks/64)), M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_qsa_score_f32(const float* __restrict__ qidx, const __half* __restrict__ blkk, const int* __restrict__ meta,
                    float* __restrict__ scores, int stride) {
  __shared__ float sq[512];
  const int row = blockIdx.y;
  const int p = meta[0] + row;
  if (p + 1 <= Q4Q_DENSE_MAX) return;
  const int nvis = (p + 1) >> 2;
  if ((int)blockIdx.x * 64 >= nvis) return;
  for (int i = threadIdx.x; i < 512; i += 256) sq[i] = qidx[(size_t)row * 512 + i];
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float4 qv[4];
#pragma unroll
  for (int h = 0; h < 4; ++h) qv[h] = *reinterpret_cast<const float4*>(&sq[h * 128 + lane * 4]);
  const float scale = 1.0f / sqrtf(128.0f);
  const int step = (int)gridDim.x * 64;
  for (int base = (int)blockIdx.x * 64; base < nvis; base += step) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int b = base + warp + 8 * i;
      if (b >= nvis) break;
      const uint2 kh2 = __ldg(reinterpret_cast<const uint2*>(blkk + (size_t)b * 128 + lane * 4));
      const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kh2.x));
      const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kh2.y));
      float d[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) d[h] = fmaf(qv[h].w, k1.y, fmaf(qv[h].z, k1.x, fmaf(qv[h].y, k0.y, qv[h].x * k0.x)));
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
        for (int h = 0; h < 4; ++h) d[h] += __shfl_xor_sync(0xffffffffu, d[h], o);
      }
      if (lane == 0) {
        const float s = fmaxf(d[0], 0.f) + fmaxf(d[1], 0.f) + fmaxf(d[2], 0.f) + fmaxf(d[3], 0.f);
        scores[(size_t)row * stride + b] = s * scale;
      }
    }
  }
}

__device__ __forceinline__ uint32_t q4q_okey(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);  // 오름차순 단조 변환
}

// 블록(1024스레드) 배타 prefix 합. `sm`은 32 int. 결과는 결정적이다(워프 shuffle 스캔 + 워프 합계 스캔).
__device__ __forceinline__ int q4q_excl_scan(int v, int* sm) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) sm[warp] = x;
  __syncthreads();
  if (warp == 0) {
    const int w = sm[lane];
    int z = w;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, z, o);
      if (lane >= o) z += y;
    }
    sm[lane] = z - w;
  }
  __syncthreads();
  const int r = x - v + sm[warp];
  __syncthreads();  // sm 재사용 보호
  return r;
}

// 쿼리 행마다 점수 상위 512블록의 인덱스를 **오름차순**으로 sel[row][512]에 쓴다(동점은 낮은 인덱스 우선: 참조 정렬과 같은 집합).
// 8비트 radix select 4패스로 K번째 키 T를 구하고, T 초과는 전부, T와 같은 것은 앞에서부터 r개를 취한다.
// 출력 순서가 결정적(인덱스 오름차순)이라 어텐션 합산 순서가 실행·경로(AR/창)와 무관하다. grid = M, block = 1024.
extern "C" __global__ void __launch_bounds__(1024)
qwen4_qsa_select_f32(const float* __restrict__ scores, const int* __restrict__ meta, int* __restrict__ sel, int stride) {
  __shared__ int hist[256];
  __shared__ uint32_t s_want, s_mask;
  __shared__ int s_krem;
  __shared__ int s_scan[32];
  const int row = blockIdx.x, t = threadIdx.x;
  const int p = meta[0] + row;
  if (p + 1 <= Q4Q_DENSE_MAX) return;
  const int nvis = (p + 1) >> 2;
  const float* sc = scores + (size_t)row * stride;
  int* out = sel + (size_t)row * Q4Q_TOPK;
  if (t == 0) { s_want = 0; s_mask = 0; s_krem = Q4Q_TOPK; }
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (t < 256) hist[t] = 0;
    __syncthreads();
    const uint32_t want = s_want, mask = s_mask;
    for (int i = t; i < nvis; i += 1024) {
      const uint32_t k = q4q_okey(sc[i]);
      if ((k & mask) == want) atomicAdd(&hist[(k >> shift) & 255u], 1);
    }
    __syncthreads();
    if (t == 0) {
      int cum = 0, d = 255;
      const int krem = s_krem;
      for (; d > 0; --d) {
        if (cum + hist[d] >= krem) break;
        cum += hist[d];
      }
      s_krem = krem - cum;
      s_want = want | ((uint32_t)d << shift);
      s_mask = mask | (0xFFu << shift);
    }
    __syncthreads();
  }
  const uint32_t T = s_want;
  const int r = s_krem;  // T와 같은 키 중 취할 개수
  const int S = (nvis + 1023) / 1024;
  const int lo = t * S, hi = min(nvis, lo + S);
  int eqc = 0;
  for (int i = lo; i < hi; ++i) eqc += (q4q_okey(sc[i]) == T);
  const int eq_pre = q4q_excl_scan(eqc, s_scan);
  int rank = eq_pre, selc = 0;
  for (int i = lo; i < hi; ++i) {
    const uint32_t k = q4q_okey(sc[i]);
    if (k > T) ++selc;
    else if (k == T) { if (rank < r) ++selc; ++rank; }
  }
  int w = q4q_excl_scan(selc, s_scan);
  rank = eq_pre;
  for (int i = lo; i < hi; ++i) {
    const uint32_t k = q4q_okey(sc[i]);
    if (k > T) out[w++] = i;
    else if (k == T) { if (rank < r) out[w++] = i; ++rank; }
  }
}

// 음수가 아닌 FP16 점수(`uint16_t`, 부호 0이면 단조 증가)용 2패스 radix select.
// 4패스×4B → 2패스×2B로 256K 선택 트래픽 3배 감소, 동점 낮은 인덱스 우선·오름차순 결정적 출력 동일. grid = M, block = 1024.
__device__ __forceinline__ uint32_t q4q_okey16(uint16_t u) {
  return (u & 0x8000u) ? 0u : (uint32_t)u;
}

extern "C" __global__ void __launch_bounds__(1024)
qwen4_qsa_select_f16(const uint16_t* __restrict__ scores, const int* __restrict__ meta, int* __restrict__ sel, int stride) {
  __shared__ int hist[4][256];
  __shared__ uint32_t s_want, s_mask;
  __shared__ int s_krem;
  __shared__ int s_scan[32];
  const int row = blockIdx.x, t = threadIdx.x, bank = (t >> 5) & 3;
  const int p = meta[0] + row;
  if (p + 1 <= Q4Q_DENSE_MAX) return;
  const int nvis = (p + 1) >> 2;
  const uint16_t* sc = scores + (size_t)row * stride;
  int* out = sel + (size_t)row * Q4Q_TOPK;
  if (t == 0) { s_want = 0; s_mask = 0; s_krem = Q4Q_TOPK; }
  __syncthreads();
  // stride가 홀수일 수 있으므로 행 시작 주소의 16B 정렬 여부에 따라 8×u16 벡터 로드 분기
  const bool al16 = (((uintptr_t)sc) & 15u) == 0;
  const int nvec = al16 ? (nvis >> 3) : 0;
  const int tail0 = nvec << 3;
  for (int shift = 8; shift >= 0; shift -= 8) {
    hist[t >> 8][t & 255] = 0;
    __syncthreads();
    const uint32_t want = s_want, mask = s_mask;
    if (al16) {
      const uint4* sc4 = reinterpret_cast<const uint4*>(sc);
      for (int vi = t; vi < nvec; vi += 1024) {
        const uint4 v = __ldg(sc4 + vi);
        const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t k0 = q4q_okey16((uint16_t)(ws[j] & 0xFFFFu));
          if ((k0 & mask) == want) {
            const uint32_t b0 = (k0 >> shift) & 255u;
            if (shift == 0 || b0 != 0u) atomicAdd(&hist[bank][b0], 1);
          }
          const uint32_t k1 = q4q_okey16((uint16_t)(ws[j] >> 16));
          if ((k1 & mask) == want) {
            const uint32_t b1 = (k1 >> shift) & 255u;
            if (shift == 0 || b1 != 0u) atomicAdd(&hist[bank][b1], 1);
          }
        }
      }
      for (int i = tail0 + t; i < nvis; i += 1024) {
        const uint32_t k = q4q_okey16(__ldg(sc + i));
        if ((k & mask) == want) {
          const uint32_t b = (k >> shift) & 255u;
          if (shift == 0 || b != 0u) atomicAdd(&hist[bank][b], 1);
        }
      }
    } else {
      for (int i = t; i < nvis; i += 1024) {
        const uint32_t k = q4q_okey16(__ldg(sc + i));
        if ((k & mask) == want) {
          const uint32_t b = (k >> shift) & 255u;
          if (shift == 0 || b != 0u) atomicAdd(&hist[bank][b], 1);
        }
      }
    }
    __syncthreads();
    if (t < 256) hist[0][t] += hist[1][t] + hist[2][t] + hist[3][t];
    __syncthreads();
    if (t == 0) {
      if (shift == 8) {
        int nz = 0;
        for (int i = 1; i < 256; ++i) nz += hist[0][i];
        hist[0][0] = nvis - nz;
      }
      int cum = 0, d = 255;
      const int krem = s_krem;
      for (; d > 0; --d) {
        if (cum + hist[0][d] >= krem) break;
        cum += hist[0][d];
      }
      s_krem = krem - cum;
      s_want = want | ((uint32_t)d << shift);
      s_mask = mask | (0xFFu << shift);
    }
    __syncthreads();
  }
  // 2회 스캔 통합: 스캔 1에서 gtc·eqc 동시 집계 → 시작 쓰기 위치 w = gt_pre + min(eq_pre, r)
  const uint32_t T = s_want;
  const int r = s_krem;
  const int S = (nvis + 1023) / 1024;
  const int lo = t * S, hi = min(nvis, lo + S);
  int gtc = 0, eqc = 0;
  for (int i = lo; i < hi; ++i) {
    const uint32_t k = q4q_okey16(__ldg(sc + i));
    gtc += (k > T);
    eqc += (k == T);
  }
  const int gt_pre = q4q_excl_scan(gtc, s_scan);
  const int eq_pre = q4q_excl_scan(eqc, s_scan);
  int w = gt_pre + min(eq_pre, r);
  int rank = eq_pre;
  for (int i = lo; i < hi; ++i) {
    const uint32_t k = q4q_okey16(__ldg(sc + i));
    if (k > T) out[w++] = i;
    else if (k == T) { if (rank < r) out[w++] = i; ++rank; }
  }
}

// QSA/dense 겸용 디코드 어텐션(FP16 KV). 헤드 h × 쿼리 행 m 블록 1개, 워프 8개가 키 슬롯을 나눠 맡는 online-softmax.
// n_kv ≤ 2051: 슬롯 = 토큰(dense, 기존 `qwen4_attn_decode_gate_f32` kv_mode 1과 같은 방문 순서·연산).
// 그 외: 슬롯 j < 2048 → 선택 블록 sel[j/4]의 토큰 4개, j ≥ 2048 → 불완전 꼬리 토큰.
// out[m][h*256 + d] = softmax(q·k/16)·v · sigmoid(gate). grid = (16, M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_attn_qsa_gate_f32(const float* __restrict__ q_in, const float* __restrict__ g_in,
                        const __half* __restrict__ kq, const __half* __restrict__ vq,
                        const int* __restrict__ meta, const int* __restrict__ sel, float* __restrict__ out) {
  __shared__ float s_m[8], s_l[8];
  __shared__ float s_acc[8][256];
  const int h = blockIdx.x, row = blockIdx.y, kh = h >> 3;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int p = meta[0] + row;
  const int n_kv = p + 1;
  const bool sparse = n_kv > Q4Q_DENSE_MAX;
  const int nb4 = ((p + 1) >> 2) << 2;
  const int nk = sparse ? (Q4Q_TOPK * 4 + (n_kv - nb4)) : n_kv;
  q_in += (size_t)row * 4096;
  g_in += (size_t)row * 4096;
  out += (size_t)row * 4096;
  sel += (size_t)row * Q4Q_TOPK;
  float q8[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) q8[i] = q_in[h * 256 + lane * 8 + i];
  float m = -INFINITY, l = 0.f;
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
  for (int j = warp; j < nk; j += 8) {
    int tk = j;
    if (sparse) tk = (j < Q4Q_TOPK * 4) ? (__ldg(sel + (j >> 2)) << 2) + (j & 3) : nb4 + (j - Q4Q_TOPK * 4);
    const size_t row_off = ((size_t)tk * 2 + kh) * 256 + lane * 8;
    const uint4 kb = *reinterpret_cast<const uint4*>(kq + row_off);
    const uint4 vb = *reinterpret_cast<const uint4*>(vq + row_off);
    const __half2* kh2 = reinterpret_cast<const __half2*>(&kb);
    const __half2* vh2 = reinterpret_cast<const __half2*>(&vb);
    float kf[8], vf[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 a = __half22float2(kh2[i]);
      const float2 b = __half22float2(vh2[i]);
      kf[2 * i] = a.x; kf[2 * i + 1] = a.y;
      vf[2 * i] = b.x; vf[2 * i + 1] = b.y;
    }
    float dot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) dot = fmaf(q8[i], kf[i], dot);
    dot = q4c_warp_sum(dot * 1.0f);
    const float s = dot * 0.0625f;
    const float mn = fmaxf(m, s);
    const float a = expf(m - mn);
    const float pr = expf(s - mn);
    l = l * a + pr;
    const float vsc = 1.0f * pr;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = fmaf(vf[i], vsc, acc[i] * a);
    m = mn;
  }
  if (lane == 0) { s_m[warp] = m; s_l[warp] = l; }
#pragma unroll
  for (int i = 0; i < 8; ++i) s_acc[warp][lane * 8 + i] = acc[i];
  __syncthreads();
  float M = s_m[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) M = fmaxf(M, s_m[w]);
  float L = 0.f, A = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const float e = (s_m[w] == -INFINITY) ? 0.f : expf(s_m[w] - M);
    L = fmaf(e, s_l[w], L);
    A = fmaf(e, s_acc[w][t], A);
  }
  out[h * 256 + t] = (A / L) * q4c_sigmoid(g_in[h * 256 + t]);
}

// QSA/dense 겸용 디코드 어텐션(32차원 그룹별 absmax INT8 KV).
// n_kv ≤ 2051이면 `qwen4_attn_decode_gate_f32`(kv_mode 0)과 동일한 방문 순서·수식. grid = (16, M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_attn_qsa_gate_i8_f32(const float* __restrict__ q_in, const float* __restrict__ g_in,
                           const int8_t* __restrict__ kq, const __half* __restrict__ ks,
                           const int8_t* __restrict__ vq, const __half* __restrict__ vs,
                           const int* __restrict__ meta, const int* __restrict__ sel, float* __restrict__ out) {
  __shared__ float s_m[8], s_l[8];
  __shared__ float s_acc[8][256];
  const int h = blockIdx.x, row = blockIdx.y, kh = h >> 3;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int p = meta[0] + row;
  const int n_kv = p + 1;
  const bool sparse = n_kv > Q4Q_DENSE_MAX;
  const int nb4 = ((p + 1) >> 2) << 2;
  const int nk = sparse ? (Q4Q_TOPK * 4 + (n_kv - nb4)) : n_kv;
  q_in += (size_t)row * 4096;
  g_in += (size_t)row * 4096;
  out += (size_t)row * 4096;
  sel += (size_t)row * Q4Q_TOPK;
  float q8[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) q8[i] = q_in[h * 256 + lane * 8 + i];
  float m = -INFINITY, l = 0.f;
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
  for (int j = warp; j < nk; j += 8) {
    int tk = j;
    if (sparse) tk = (j < Q4Q_TOPK * 4) ? (__ldg(sel + (j >> 2)) << 2) + (j & 3) : nb4 + (j - Q4Q_TOPK * 4);
    const size_t tk_h = (size_t)tk * 2 + kh;
    const size_t row_off = tk_h * 256 + lane * 8;
    const uint2 kb = *reinterpret_cast<const uint2*>(kq + row_off);
    const uint2 vb = *reinterpret_cast<const uint2*>(vq + row_off);
    float kf[8], vf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t wk = i < 4 ? kb.x : kb.y;
      const uint32_t wv = i < 4 ? vb.x : vb.y;
      kf[i] = (float)(int8_t)((wk >> (8 * (i & 3))) & 0xFFu);
      vf[i] = (float)(int8_t)((wv >> (8 * (i & 3))) & 0xFFu);
    }
    const float ksc = __half2float(__ldg(ks + tk_h * 8 + (lane >> 2)));
    const float vsc0 = __half2float(__ldg(vs + tk_h * 8 + (lane >> 2)));
    float dot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) dot = fmaf(q8[i], kf[i], dot);
    dot = q4c_warp_sum(dot * ksc);
    const float s = dot * 0.0625f;
    const float mn = fmaxf(m, s);
    const float a = expf(m - mn);
    const float pr = expf(s - mn);
    l = l * a + pr;
    const float vsc = vsc0 * pr;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = fmaf(vf[i], vsc, acc[i] * a);
    m = mn;
  }
  if (lane == 0) { s_m[warp] = m; s_l[warp] = l; }
#pragma unroll
  for (int i = 0; i < 8; ++i) s_acc[warp][lane * 8 + i] = acc[i];
  __syncthreads();
  float M = s_m[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) M = fmaxf(M, s_m[w]);
  float L = 0.f, A = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const float e = (s_m[w] == -INFINITY) ? 0.f : expf(s_m[w] - M);
    L = fmaf(e, s_l[w], L);
    A = fmaf(e, s_acc[w][t], A);
  }
  out[h * 256 + t] = (A / L) * q4c_sigmoid(g_in[h * 256 + t]);
}

// ───────────────────────────── Q4 고속 GQA-8Q 공유 KV + Split-KV 어텐션 ─────────────────────────────
// 기존 `qwen4_attn_qsa_gate*_f32`는 Q헤드 16개마다 따로 KV를 읽어 8Q:1KV GQA에서 KV를 8배 중복 로드했다.
// 새 커널은 블록 1개가 (KV헤드 kh, 행 row, split sp)를 맡아 8워프가 4토큰의 K/V를 SMEM(8 KiB)에 1회만 협력 로드하고
// 8개 Q헤드(워프 0..7)가 동시에 공유 소비한다(KV 읽기량 8× 감소 + 82 SM 풀가동).
#define Q4Q_SPLIT 8

extern "C" __global__ void __launch_bounds__(256)
qwen4_attn_qsa_gqa_i8_part(const float* __restrict__ q_in, const int8_t* __restrict__ kq,
                           const __half* __restrict__ ks, const int8_t* __restrict__ vq,
                           const __half* __restrict__ vs, const int* __restrict__ meta,
                           const int* __restrict__ sel, float* __restrict__ part_ml,
                           float* __restrict__ part_acc) {
  __shared__ float sK[4][256];
  __shared__ float sV[4][256];
  const int kh = blockIdx.x, row = blockIdx.y, sp = blockIdx.z;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int h = kh * 8 + warp;
  const int p = meta[0] + row;
  const int n_kv = p + 1;
  const bool sparse = n_kv > Q4Q_DENSE_MAX;
  const int nb4 = ((p + 1) >> 2) << 2;
  const int nk = sparse ? (Q4Q_TOPK * 4 + (n_kv - nb4)) : n_kv;
  sel += (size_t)row * Q4Q_TOPK;
  const float* qrow = q_in + (size_t)row * 4096 + h * 256 + lane * 8;
  float q8[8];
  const float4 q0 = __ldg(reinterpret_cast<const float4*>(qrow));
  const float4 q1 = __ldg(reinterpret_cast<const float4*>(qrow + 4));
  q8[0] = q0.x; q8[1] = q0.y; q8[2] = q0.z; q8[3] = q0.w;
  q8[4] = q1.x; q8[5] = q1.y; q8[6] = q1.z; q8[7] = q1.w;
  float m = -INFINITY, l = 0.f;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int load_ti = warp & 3;
  const bool load_v = (warp >= 4);
  for (int j0 = sp * 4; j0 < nk; j0 += Q4Q_SPLIT * 4) {
    const int cnt = min(4, nk - j0);
    if (load_ti < cnt) {
      const int j = j0 + load_ti;
      const int tk = sparse
                         ? ((j < Q4Q_TOPK * 4) ? ((__ldg(sel + (j >> 2)) << 2) + (j & 3)) : (nb4 + (j - Q4Q_TOPK * 4)))
                         : j;
      const size_t tk_h = (size_t)tk * 2 + kh;
      const size_t row_off = tk_h * 256 + lane * 8;
      const uint2 raw = __ldg(reinterpret_cast<const uint2*>((load_v ? vq : kq) + row_off));
      const float sc = __half2float(__ldg((load_v ? vs : ks) + tk_h * 8 + (lane >> 2)));
      float4 f0, f1;
      f0.x = (float)(int8_t)(raw.x & 0xFFu) * sc;
      f0.y = (float)(int8_t)((raw.x >> 8) & 0xFFu) * sc;
      f0.z = (float)(int8_t)((raw.x >> 16) & 0xFFu) * sc;
      f0.w = (float)(int8_t)((raw.x >> 24) & 0xFFu) * sc;
      f1.x = (float)(int8_t)(raw.y & 0xFFu) * sc;
      f1.y = (float)(int8_t)((raw.y >> 8) & 0xFFu) * sc;
      f1.z = (float)(int8_t)((raw.y >> 16) & 0xFFu) * sc;
      f1.w = (float)(int8_t)((raw.y >> 24) & 0xFFu) * sc;
      float* dst = load_v ? &sV[load_ti][lane * 8] : &sK[load_ti][lane * 8];
      *reinterpret_cast<float4*>(dst) = f0;
      *reinterpret_cast<float4*>(dst + 4) = f1;
    }
    __syncthreads();
#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
      if (ti < cnt) {
        const float4 k0 = *reinterpret_cast<const float4*>(&sK[ti][lane * 8]);
        const float4 k1 = *reinterpret_cast<const float4*>(&sK[ti][lane * 8 + 4]);
        float dot = fmaf(q8[0], k0.x, fmaf(q8[1], k0.y, fmaf(q8[2], k0.z, q8[3] * k0.w)));
        dot = fmaf(q8[4], k1.x, fmaf(q8[5], k1.y, fmaf(q8[6], k1.z, fmaf(q8[7], k1.w, dot))));
        dot = q4c_warp_sum(dot);
        const float s = dot * 0.0625f;
        const float mn = fmaxf(m, s);
        const float a = expf(m - mn);
        const float pr = expf(s - mn);
        l = l * a + pr;
        const float4 v0 = *reinterpret_cast<const float4*>(&sV[ti][lane * 8]);
        const float4 v1 = *reinterpret_cast<const float4*>(&sV[ti][lane * 8 + 4]);
        acc[0] = fmaf(v0.x, pr, acc[0] * a);
        acc[1] = fmaf(v0.y, pr, acc[1] * a);
        acc[2] = fmaf(v0.z, pr, acc[2] * a);
        acc[3] = fmaf(v0.w, pr, acc[3] * a);
        acc[4] = fmaf(v1.x, pr, acc[4] * a);
        acc[5] = fmaf(v1.y, pr, acc[5] * a);
        acc[6] = fmaf(v1.z, pr, acc[6] * a);
        acc[7] = fmaf(v1.w, pr, acc[7] * a);
        m = mn;
      }
    }
    __syncthreads();
  }
  const size_t slot = ((size_t)row * 16 + h) * Q4Q_SPLIT + sp;
  if (lane == 0) {
    part_ml[slot * 2] = m;
    part_ml[slot * 2 + 1] = l;
  }
  float* dst = part_acc + slot * 256 + lane * 8;
  *reinterpret_cast<float4*>(dst) = make_float4(acc[0], acc[1], acc[2], acc[3]);
  *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

extern "C" __global__ void __launch_bounds__(256)
qwen4_attn_qsa_gqa_f16_part(const float* __restrict__ q_in, const __half* __restrict__ kq,
                            const __half* __restrict__ vq, const int* __restrict__ meta,
                            const int* __restrict__ sel, float* __restrict__ part_ml,
                            float* __restrict__ part_acc) {
  __shared__ float sK[4][256];
  __shared__ float sV[4][256];
  const int kh = blockIdx.x, row = blockIdx.y, sp = blockIdx.z;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int h = kh * 8 + warp;
  const int p = meta[0] + row;
  const int n_kv = p + 1;
  const bool sparse = n_kv > Q4Q_DENSE_MAX;
  const int nb4 = ((p + 1) >> 2) << 2;
  const int nk = sparse ? (Q4Q_TOPK * 4 + (n_kv - nb4)) : n_kv;
  sel += (size_t)row * Q4Q_TOPK;
  const float* qrow = q_in + (size_t)row * 4096 + h * 256 + lane * 8;
  float q8[8];
  const float4 q0 = __ldg(reinterpret_cast<const float4*>(qrow));
  const float4 q1 = __ldg(reinterpret_cast<const float4*>(qrow + 4));
  q8[0] = q0.x; q8[1] = q0.y; q8[2] = q0.z; q8[3] = q0.w;
  q8[4] = q1.x; q8[5] = q1.y; q8[6] = q1.z; q8[7] = q1.w;
  float m = -INFINITY, l = 0.f;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int load_ti = warp & 3;
  const bool load_v = (warp >= 4);
  for (int j0 = sp * 4; j0 < nk; j0 += Q4Q_SPLIT * 4) {
    const int cnt = min(4, nk - j0);
    if (load_ti < cnt) {
      const int j = j0 + load_ti;
      const int tk = sparse
                         ? ((j < Q4Q_TOPK * 4) ? ((__ldg(sel + (j >> 2)) << 2) + (j & 3)) : (nb4 + (j - Q4Q_TOPK * 4)))
                         : j;
      const size_t row_off = ((size_t)tk * 2 + kh) * 256 + lane * 8;
      const uint4 raw = __ldg(reinterpret_cast<const uint4*>((load_v ? vq : kq) + row_off));
      const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
      const float2 a0 = __half22float2(h2[0]), a1 = __half22float2(h2[1]);
      const float2 a2 = __half22float2(h2[2]), a3 = __half22float2(h2[3]);
      float* dst = load_v ? &sV[load_ti][lane * 8] : &sK[load_ti][lane * 8];
      *reinterpret_cast<float4*>(dst) = make_float4(a0.x, a0.y, a1.x, a1.y);
      *reinterpret_cast<float4*>(dst + 4) = make_float4(a2.x, a2.y, a3.x, a3.y);
    }
    __syncthreads();
#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
      if (ti < cnt) {
        const float4 k0 = *reinterpret_cast<const float4*>(&sK[ti][lane * 8]);
        const float4 k1 = *reinterpret_cast<const float4*>(&sK[ti][lane * 8 + 4]);
        float dot = fmaf(q8[0], k0.x, fmaf(q8[1], k0.y, fmaf(q8[2], k0.z, q8[3] * k0.w)));
        dot = fmaf(q8[4], k1.x, fmaf(q8[5], k1.y, fmaf(q8[6], k1.z, fmaf(q8[7], k1.w, dot))));
        dot = q4c_warp_sum(dot);
        const float s = dot * 0.0625f;
        const float mn = fmaxf(m, s);
        const float a = expf(m - mn);
        const float pr = expf(s - mn);
        l = l * a + pr;
        const float4 v0 = *reinterpret_cast<const float4*>(&sV[ti][lane * 8]);
        const float4 v1 = *reinterpret_cast<const float4*>(&sV[ti][lane * 8 + 4]);
        acc[0] = fmaf(v0.x, pr, acc[0] * a);
        acc[1] = fmaf(v0.y, pr, acc[1] * a);
        acc[2] = fmaf(v0.z, pr, acc[2] * a);
        acc[3] = fmaf(v0.w, pr, acc[3] * a);
        acc[4] = fmaf(v1.x, pr, acc[4] * a);
        acc[5] = fmaf(v1.y, pr, acc[5] * a);
        acc[6] = fmaf(v1.z, pr, acc[6] * a);
        acc[7] = fmaf(v1.w, pr, acc[7] * a);
        m = mn;
      }
    }
    __syncthreads();
  }
  const size_t slot = ((size_t)row * 16 + h) * Q4Q_SPLIT + sp;
  if (lane == 0) {
    part_ml[slot * 2] = m;
    part_ml[slot * 2 + 1] = l;
  }
  float* dst = part_acc + slot * 256 + lane * 8;
  *reinterpret_cast<float4*>(dst) = make_float4(acc[0], acc[1], acc[2], acc[3]);
  *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

// Q4 GQA Split-KV 병합 + sigmoid(gate). grid = (16, M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_attn_qsa_gqa_merge_f32(const float* __restrict__ part_ml, const float* __restrict__ part_acc,
                             const float* __restrict__ g_in, float* __restrict__ out) {
  __shared__ float s_m[Q4Q_SPLIT], s_l[Q4Q_SPLIT];
  const int h = blockIdx.x, row = blockIdx.y, t = threadIdx.x;
  const size_t base = ((size_t)row * 16 + h) * Q4Q_SPLIT;
  if (t < Q4Q_SPLIT) {
    s_m[t] = part_ml[(base + t) * 2];
    s_l[t] = part_ml[(base + t) * 2 + 1];
  }
  __syncthreads();
  float M = s_m[0];
#pragma unroll
  for (int s = 1; s < Q4Q_SPLIT; ++s) M = fmaxf(M, s_m[s]);
  float L = 0.f, A = 0.f;
#pragma unroll
  for (int s = 0; s < Q4Q_SPLIT; ++s) {
    const float e = (s_m[s] == -INFINITY) ? 0.f : expf(s_m[s] - M);
    L = fmaf(e, s_l[s], L);
    A = fmaf(e, part_acc[(base + s) * 256 + t], A);
  }
  out[(size_t)row * 4096 + h * 256 + t] = (A / L) * q4c_sigmoid(g_in[(size_t)row * 4096 + h * 256 + t]);
}

// ───────────────────────────── Q4 고속 GQA-8Q Tensor Core(mma.m16n8k16) + Split-KV ─────────────────────────────
// 스칼라 GQA(134.8 µs/층)의 연산·배리어 병목을 mma.m16n8k16(FP16 입력, FP32 누산)으로 완전 해소한다.
// 블록(128스레드 = 4워프) 1개 = (KV헤드 kh, 행 row, split sp), 스텝당 16개 KV토큰 × 8개 Q헤드 동시 처리!
// QKᵀ: 워프 w(0..3)가 K 차원 [w*64..+64) mma 4회 → sS[4][16][8] 합산 + online softmax → sP[8][16] FP16.
// PV : 워프 w(0..3)가 Vᵀ[w*64..+64][16] × sP[16][8] mma 4회 → 레지스터 acc[4][4] 직누적. SMEM 25 KiB.

__device__ __forceinline__ void q4q_mma16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 디코드(M≤8) 고속 QSA 점수 커널(FP16 blkk 1회 공유 로드 + mma.m16n8k16 + FP16 점수 출력).
// 기존 qwen4_qsa_score_f32는 grid.y=M으로 같은 blkk를 8회 중복 읽기(128K 696 MB, 512K 2.68 GB)했으나,
// 본 커널은 최대 8쿼리×4헤드=32행을 SMEM(8.5 KiB)에 1회 적재하고 blkk 64블록씩 단 1회만 읽어 M행 전원 공유한다(blkk 트래픽 8× 절감).
// pf_qsa_score_tc_f16과 동일한 mma·셔플·FP16 반올림 순서를 써서 AR(M=1) == Verify(M=4/8) 비트 일치를 보장한다.
// grid = (min(256, ceil(max_blocks/64)), 1, 1), block = 128.
#define Q4Q_QS16 136
extern "C" __global__ void __launch_bounds__(128, 2)
qwen4_qsa_score_tc_f16(const float* __restrict__ qidx, const __half* __restrict__ blkk,
                       const int* __restrict__ meta, uint16_t* __restrict__ scores,
                       int stride, int rows) {
  __shared__ __align__(16) uint16_t sQh[32 * Q4Q_QS16];
  const int pos0 = meta[0];
  const int plast = pos0 + rows - 1;
  if (plast + 1 <= Q4Q_DENSE_MAX) return;
  const int nvis_max = (plast + 1) >> 2;
  if ((int)blockIdx.x * 64 >= nvis_max) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  // 최대 8쿼리 × 4헤드 = 32행 × 128차원 FP16 적재 (1024 float4 / 128스레드 = 8회)
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int idx = tid + 128 * i, r = idx >> 5, c4 = idx & 31;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if ((r >> 2) < rows) v = __ldg(reinterpret_cast<const float4*>(qidx + (size_t)r * 128 + c4 * 4));
    const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    *reinterpret_cast<uint2*>(&sQh[r * Q4Q_QS16 + c4 * 4]) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
  }
  __syncthreads();
  const float scale = 1.0f / sqrtf(128.0f);
  const int nmt = (rows + 3) >> 2;
  const int step = (int)gridDim.x * 64;
  for (int base = (int)blockIdx.x * 64; base < nvis_max; base += step) {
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
#pragma unroll 1
    for (int mt = 0; mt < nmt; ++mt) {
      float C[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const uint2 h0 = *reinterpret_cast<const uint2*>(&sQh[(16 * mt + g) * Q4Q_QS16 + k * 16 + 4 * t]);
        const uint2 h8 = *reinterpret_cast<const uint2*>(&sQh[(16 * mt + g + 8) * Q4Q_QS16 + k * 16 + 4 * t]);
        q4q_mma16(C[0], h0.x, h8.x, h0.y, h8.y, bh[0][k][0], bh[0][k][1]);
        q4q_mma16(C[1], h0.x, h8.x, h0.y, h8.y, bh[1][k][0], bh[1][k][1]);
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
            if (qi < rows) {
              const int p_qi = pos0 + qi;
              if (p_qi + 1 > Q4Q_DENSE_MAX) {
                const int nvis = (p_qi + 1) >> 2;
                uint16_t* sp = scores + (size_t)qi * stride;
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
    }
  }
}

// FAR = true(INT8 전용): 선택 토큰 tk ≥ near_cap이면 Far Pinned RAM 가상 기저(kqf..vsf)에서 Zero-Copy 직독한다.
// FAR = false 인스턴스(기존 커널)는 추가 인자를 쓰지 않는다(SASS 비회귀 게이트로 검증).
template <bool FP16_KV, bool FAR = false>
__device__ __forceinline__ void q4q_gqa_tc_body(const float* __restrict__ q_in, const void* __restrict__ kq_v,
                                                const __half* __restrict__ ks, const void* __restrict__ vq_v,
                                                const __half* __restrict__ vs, const int* __restrict__ meta,
                                                const int* __restrict__ sel, float* __restrict__ part_ml,
                                                float* __restrict__ part_acc, const int8_t* kqf = nullptr,
                                                const __half* ksf = nullptr, const int8_t* vqf = nullptr,
                                                const __half* vsf = nullptr, int near_cap = 0) {
  __shared__ __align__(16) uint16_t sQ[8][264];
  __shared__ __align__(16) uint16_t sK[16][264];
  __shared__ __align__(16) uint16_t sVT[256][20];
  __shared__ __align__(16) uint16_t sP[8][20];
  __shared__ float sS[4][16][8];
  __shared__ float sM[8], sL[8], sAlpha[8];
  const int kh = blockIdx.x, row = blockIdx.y, sp = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int p = meta[0] + row;
  const int n_kv = p + 1;
  const bool sparse = n_kv > Q4Q_DENSE_MAX;
  const int nb4 = ((p + 1) >> 2) << 2;
  const int nk = sparse ? (Q4Q_TOPK * 4 + (n_kv - nb4)) : n_kv;
  sel += (size_t)row * Q4Q_TOPK;

  // Q[8헤드][256] FP16 1회 로드(128스레드 × 4회 × float4 = 2048원소)
  const float* qbase = q_in + (size_t)row * 4096 + (size_t)(kh * 8) * 256;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = tid + i * 128;  // 0..511 (각 float4)
    const int h = idx >> 6, d4 = (idx & 63) * 4;
    const float4 qv = __ldg(reinterpret_cast<const float4*>(qbase + h * 256 + d4));
    const __half2 h0 = __floats2half2_rn(qv.x, qv.y);
    const __half2 h1 = __floats2half2_rn(qv.z, qv.w);
    *reinterpret_cast<uint2*>(&sQ[h][d4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
  }
  if (tid < 8) {
    sM[tid] = -INFINITY;
    sL[tid] = 0.f;
  }
  __syncthreads();

  float acc[4][4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    acc[r][0] = 0.f; acc[r][1] = 0.f; acc[r][2] = 0.f; acc[r][3] = 0.f;
  }

  const int8_t* kq8 = reinterpret_cast<const int8_t*>(kq_v);
  const int8_t* vq8 = reinterpret_cast<const int8_t*>(vq_v);
  const __half* kq16 = reinterpret_cast<const __half*>(kq_v);
  const __half* vq16 = reinterpret_cast<const __half*>(vq_v);

  for (int j0 = sp * 16; j0 < nk; j0 += Q4Q_SPLIT * 16) {
    const int cnt = min(16, nk - j0);
    // 16토큰 × 256차원 K & V 협력 로드 (128스레드 × 4회 × 8원소 = 4096원소: ti = 0..15, d8 = 0..31)
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 128;  // 0..511
      const int ti = idx >> 5;         // 0..15
      const int l = idx & 31;          // 0..31 (차원 l*8..+7)
      const int d0 = l * 8;
      if (ti < cnt) {
        const int j = j0 + ti;
        const int tk = sparse
                           ? ((j < Q4Q_TOPK * 4) ? ((__ldg(sel + (j >> 2)) << 2) + (j & 3)) : (nb4 + (j - Q4Q_TOPK * 4)))
                           : j;
        const size_t tk_h = (size_t)tk * 2 + kh;
        const size_t row_off = tk_h * 256 + d0;
        if constexpr (FP16_KV) {
          const uint4 kb = __ldg(reinterpret_cast<const uint4*>(kq16 + row_off));
          const uint4 vb = __ldg(reinterpret_cast<const uint4*>(vq16 + row_off));
          *reinterpret_cast<uint4*>(&sK[ti][d0]) = kb;
          const uint16_t* vh = reinterpret_cast<const uint16_t*>(&vb);
#pragma unroll
          for (int q = 0; q < 8; ++q) sVT[d0 + q][ti] = vh[q];
        } else {
          const bool far = FAR && tk >= near_cap;
          const uint2 kb = __ldg(reinterpret_cast<const uint2*>((far ? kqf : kq8) + row_off));
          const uint2 vb = __ldg(reinterpret_cast<const uint2*>((far ? vqf : vq8) + row_off));
          const float ksc = __half2float(__ldg((far ? ksf : ks) + tk_h * 8 + (l >> 2)));
          const float vsc = __half2float(__ldg((far ? vsf : vs) + tk_h * 8 + (l >> 2)));
          __half2 kh2[4];
          uint16_t vh[8];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const uint32_t wk = q < 2 ? kb.x : kb.y;
            const uint32_t wv = q < 2 ? vb.x : vb.y;
            const int sh = (q & 1) * 16;
            const float k0 = (float)(int8_t)((wk >> sh) & 0xFFu) * ksc;
            const float k1 = (float)(int8_t)((wk >> (sh + 8)) & 0xFFu) * ksc;
            kh2[q] = __floats2half2_rn(k0, k1);
            const float v0 = (float)(int8_t)((wv >> sh) & 0xFFu) * vsc;
            const float v1 = (float)(int8_t)((wv >> (sh + 8)) & 0xFFu) * vsc;
            const __half2 h2 = __floats2half2_rn(v0, v1);
            const uint32_t u = *reinterpret_cast<const uint32_t*>(&h2);
            vh[2 * q] = (uint16_t)(u & 0xFFFFu);
            vh[2 * q + 1] = (uint16_t)(u >> 16);
          }
          *reinterpret_cast<uint4*>(&sK[ti][d0]) = *reinterpret_cast<const uint4*>(kh2);
#pragma unroll
          for (int q = 0; q < 8; ++q) sVT[d0 + q][ti] = vh[q];
        }
      } else {
        *reinterpret_cast<uint4*>(&sK[ti][d0]) = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int q = 0; q < 8; ++q) sVT[d0 + q][ti] = 0u;
      }
    }
    __syncthreads();

    // 1) QKᵀ: 워프 w가 K 차원 [w*64..+64) mma 4회 → sS[w][16][8]
    float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      const int d0 = warp * 64 + k16 * 16;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sK[g][d0 + 2 * t]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sK[g + 8][d0 + 2 * t]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sK[g][d0 + 2 * t + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sK[g + 8][d0 + 2 * t + 8]);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sQ[g][d0 + 2 * t]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sQ[g][d0 + 2 * t + 8]);
      q4q_mma16(sc, a0, a1, a2, a3, b0, b1);
    }
    sS[warp][g][2 * t] = sc[0];
    sS[warp][g][2 * t + 1] = sc[1];
    sS[warp][g + 8][2 * t] = sc[2];
    sS[warp][g + 8][2 * t + 1] = sc[3];
    __syncthreads();

    // 2) Online Softmax (8개 Q헤드 병렬, tid < 8): sS[0..3] 합산 → sS[0] 제자리 보관(스택 0 B) → sP[h][0..15] FP16
    if (tid < 8) {
      const int h = tid;
      float mx = sM[h];
#pragma unroll
      for (int ti = 0; ti < 16; ++ti) {
        const float v = (ti < cnt) ? (sS[0][ti][h] + sS[1][ti][h] + sS[2][ti][h] + sS[3][ti][h]) * 0.0625f : -INFINITY;
        sS[0][ti][h] = v;
        mx = fmaxf(mx, v);
      }
      const float a = (sM[h] == -INFINITY) ? 0.f : expf(sM[h] - mx);
      float ls = sL[h] * a;
#pragma unroll
      for (int ti = 0; ti < 16; ++ti) {
        const float pr = (ti < cnt) ? expf(sS[0][ti][h] - mx) : 0.f;
        ls += pr;
        const __half hp = __float2half_rn(pr);
        sP[h][ti] = *reinterpret_cast<const uint16_t*>(&hp);
      }
      sM[h] = mx;
      sL[h] = ls;
      sAlpha[h] = a;
    }
    __syncthreads();

    // 3) PV: 기존 acc 스케일 + 워프 w의 64출력차원(4×16) mma 4회 직누적
    const float a0_s = sAlpha[2 * t];
    const float a1_s = sAlpha[2 * t + 1];
    const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sP[g][2 * t]);
    const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&sP[g][2 * t + 8]);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      acc[r][0] *= a0_s;
      acc[r][1] *= a1_s;
      acc[r][2] *= a0_s;
      acc[r][3] *= a1_s;
      const int db = warp * 64 + r * 16;
      const uint32_t va0 = *reinterpret_cast<const uint32_t*>(&sVT[db + g][2 * t]);
      const uint32_t va1 = *reinterpret_cast<const uint32_t*>(&sVT[db + g + 8][2 * t]);
      const uint32_t va2 = *reinterpret_cast<const uint32_t*>(&sVT[db + g][2 * t + 8]);
      const uint32_t va3 = *reinterpret_cast<const uint32_t*>(&sVT[db + g + 8][2 * t + 8]);
      q4q_mma16(acc[r], va0, va1, va2, va3, pb0, pb1);
    }
    __syncthreads();
  }

  // 부분 결과 기록(part_ml / part_acc) — 기존 qwen4_attn_qsa_gqa_merge_f32와 100% 동일 레이아웃
  if (tid < 8) {
    const size_t slot = ((size_t)row * 16 + (kh * 8 + tid)) * Q4Q_SPLIT + sp;
    part_ml[slot * 2] = sM[tid];
    part_ml[slot * 2 + 1] = sL[tid];
  }
  const int h0 = kh * 8 + 2 * t;
  const int h1 = h0 + 1;
  const size_t s0 = ((size_t)row * 16 + h0) * Q4Q_SPLIT + sp;
  const size_t s1 = ((size_t)row * 16 + h1) * Q4Q_SPLIT + sp;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int db = warp * 64 + r * 16;
    part_acc[s0 * 256 + db + g] = acc[r][0];
    part_acc[s1 * 256 + db + g] = acc[r][1];
    part_acc[s0 * 256 + db + g + 8] = acc[r][2];
    part_acc[s1 * 256 + db + g + 8] = acc[r][3];
  }
}

extern "C" __global__ void __launch_bounds__(128)
qwen4_attn_qsa_gqa_i8_tc_part(const float* __restrict__ q_in, const int8_t* __restrict__ kq,
                              const __half* __restrict__ ks, const int8_t* __restrict__ vq,
                              const __half* __restrict__ vs, const int* __restrict__ meta,
                              const int* __restrict__ sel, float* __restrict__ part_ml,
                              float* __restrict__ part_acc) {
  q4q_gqa_tc_body<false>(q_in, kq, ks, vq, vs, meta, sel, part_ml, part_acc);
}

extern "C" __global__ void __launch_bounds__(128)
qwen4_attn_qsa_gqa_f16_tc_part(const float* __restrict__ q_in, const __half* __restrict__ kq,
                               const __half* __restrict__ vq, const int* __restrict__ meta,
                               const int* __restrict__ sel, float* __restrict__ part_ml,
                               float* __restrict__ part_acc) {
  q4q_gqa_tc_body<true>(q_in, kq, nullptr, vq, nullptr, meta, sel, part_ml, part_acc);
}

// C4-P2.5A Far Pinned RAM KV: QSA 점수·선택(blkk 100% VRAM)은 기존과 동일, 선택 top-2048 토큰의 K/V만 Near/Far 분기 직독.
extern "C" __global__ void __launch_bounds__(128)
qwen4_attn_qsa_gqa_i8_tc_far_part(const float* __restrict__ q_in, const int8_t* __restrict__ kq,
                                  const __half* __restrict__ ks, const int8_t* __restrict__ vq,
                                  const __half* __restrict__ vs, const int* __restrict__ meta,
                                  const int* __restrict__ sel, float* __restrict__ part_ml,
                                  float* __restrict__ part_acc, const int8_t* kqf, const __half* ksf,
                                  const int8_t* vqf, const __half* vsf, int near_cap) {
  q4q_gqa_tc_body<false, true>(q_in, kq, ks, vq, vs, meta, sel, part_ml, part_acc, kqf, ksf, vqf, vsf, near_cap);
}

// ═════════════════════════════════════════════════════════════════════════════
// Phase B: M≤16 트리 검증창 QSA 인덱서 + GQA-8Q Tensor Core 어텐션 + 커밋
// (과거 0..pos-1 정규 KV/QSA + 현재 트리 조상 anc_mask[row] 임시 16행 KV 동시 Attend, 롤백 오염 0%)
// ═════════════════════════════════════════════════════════════════════════════

// 1) 트리 QSA prep: qidx[row][4][128](RoPE pos0+depth[row]), 원시 키는 tmp_idxk[row][128]에 저장(정규 idxk 무오염).
// grid = (5, M), block = 128.
extern "C" __global__ void __launch_bounds__(128)
qwen4_qsa_prep_tree_f32(const float* __restrict__ idx_proj, const uint16_t* __restrict__ q_norm,
                        const int* __restrict__ tmeta, float* __restrict__ qidx, float* __restrict__ tmp_idxk) {
  __shared__ float sx[128];
  __shared__ float red[4];
  const int b = blockIdx.x, row = blockIdx.y, t = threadIdx.x;
  const int pos = tmeta[0] + tmeta[18 + row];
  idx_proj += (size_t)row * 640;
  if (b < 4) {
    const float x = idx_proj[b * 128 + t];
    const float ss = q4c_block_sum<128>(x * x, red);
    const float inv = 1.0f / sqrtf(ss / 128.0f + Q4Q_EPS);
    sx[t] = x * inv * (1.0f + q4c_bf16(q_norm, t));
    __syncthreads();
    q4q_rope64(sx, pos, t);
    __syncthreads();
    qidx[((size_t)row * 4 + b) * 128 + t] = sx[t];
  } else {
    tmp_idxk[(size_t)row * 128 + t] = idx_proj[512 + t];
  }
}

// 2) 트리 QSA 점수(FP16): 과거 완전 블록 nvis = pos0 >> 2에 대해 점수 산출(pos0 + depth + 1 > 2051일 때만).
// grid = (min(128, ceil(max_blocks/64)), M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_qsa_score_tree_f16(const float* __restrict__ qidx, const __half* __restrict__ blkk,
                         const int* __restrict__ tmeta, uint16_t* __restrict__ scores, int stride) {
  __shared__ float sq[512];
  const int row = blockIdx.y;
  const int pos0 = tmeta[0];
  const int p = pos0 + tmeta[18 + row];
  if (p + 1 <= Q4Q_DENSE_MAX) return;
  const int nvis = pos0 >> 2;
  if ((int)blockIdx.x * 64 >= nvis) return;
  for (int i = threadIdx.x; i < 512; i += 256) sq[i] = qidx[(size_t)row * 512 + i];
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float4 qv[4];
#pragma unroll
  for (int h = 0; h < 4; ++h) qv[h] = *reinterpret_cast<const float4*>(&sq[h * 128 + lane * 4]);
  const float scale = 1.0f / sqrtf(128.0f);
  const int step = (int)gridDim.x * 64;
  for (int base = (int)blockIdx.x * 64; base < nvis; base += step) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int b = base + warp + 8 * i;
      if (b >= nvis) break;
      const uint2 kh2 = __ldg(reinterpret_cast<const uint2*>(blkk + (size_t)b * 128 + lane * 4));
      const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kh2.x));
      const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kh2.y));
      float d[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) d[h] = fmaf(qv[h].w, k1.y, fmaf(qv[h].z, k1.x, fmaf(qv[h].y, k0.y, qv[h].x * k0.x)));
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
        for (int h = 0; h < 4; ++h) d[h] += __shfl_xor_sync(0xffffffffu, d[h], o);
      }
      if (lane == 0) {
        const float s = (fmaxf(d[0], 0.f) + fmaxf(d[1], 0.f) + fmaxf(d[2], 0.f) + fmaxf(d[3], 0.f)) * scale;
        const __half hval = __float2half_rn(s);
        scores[(size_t)row * stride + b] = *reinterpret_cast<const uint16_t*>(&hval);
      }
    }
  }
}

// 3) 트리 QSA Top-512 선택(FP16, 과거 nvis = pos0 >> 2 블록 중 상위 min(512, nvis)). grid = M, block = 1024.
extern "C" __global__ void __launch_bounds__(1024)
qwen4_qsa_select_tree_f16(const uint16_t* __restrict__ scores, const int* __restrict__ tmeta,
                          int* __restrict__ sel, int stride) {
  __shared__ int hist[4][256];
  __shared__ uint32_t s_want, s_mask;
  __shared__ int s_krem;
  __shared__ int s_scan[32];
  const int row = blockIdx.x, t = threadIdx.x, bank = (t >> 5) & 3;
  const int pos0 = tmeta[0];
  const int p = pos0 + tmeta[18 + row];
  if (p + 1 <= Q4Q_DENSE_MAX) return;
  const int nvis = pos0 >> 2;
  int* out = sel + (size_t)row * Q4Q_TOPK;
  if (nvis <= Q4Q_TOPK) {
    if (t < nvis) out[t] = t;
    return;
  }
  const uint16_t* sc = scores + (size_t)row * stride;
  if (t == 0) { s_want = 0; s_mask = 0; s_krem = Q4Q_TOPK; }
  __syncthreads();
  for (int shift = 8; shift >= 0; shift -= 8) {
    hist[t >> 8][t & 255] = 0;
    __syncthreads();
    const uint32_t want = s_want, mask = s_mask;
    for (int i = t; i < nvis; i += 1024) {
      const uint32_t k = q4q_okey16(__ldg(sc + i));
      if ((k & mask) == want) {
        const uint32_t b = (k >> shift) & 255u;
        if (shift == 0 || b != 0u) atomicAdd(&hist[bank][b], 1);
      }
    }
    __syncthreads();
    if (t < 256) hist[0][t] += hist[1][t] + hist[2][t] + hist[3][t];
    __syncthreads();
    if (t == 0) {
      if (shift == 8) {
        int nz = 0;
        for (int i = 1; i < 256; ++i) nz += hist[0][i];
        hist[0][0] = nvis - nz;
      }
      int cum = 0, d = 255;
      const int krem = s_krem;
      for (; d > 0; --d) {
        if (cum + hist[0][d] >= krem) break;
        cum += hist[0][d];
      }
      s_krem = krem - cum;
      s_want = want | ((uint32_t)d << shift);
      s_mask = mask | (0xFFu << shift);
    }
    __syncthreads();
  }
  const uint32_t T = s_want;
  const int r = s_krem;
  const int S = (nvis + 1023) / 1024;
  const int lo = t * S, hi = min(nvis, lo + S);
  int gtc = 0, eqc = 0;
  for (int i = lo; i < hi; ++i) {
    const uint32_t k = q4q_okey16(__ldg(sc + i));
    gtc += (k > T);
    eqc += (k == T);
  }
  const int gt_pre = q4q_excl_scan(gtc, s_scan);
  const int eq_pre = q4q_excl_scan(eqc, s_scan);
  int w = gt_pre + min(eq_pre, r);
  int rank = eq_pre;
  for (int i = lo; i < hi; ++i) {
    const uint32_t k = q4q_okey16(__ldg(sc + i));
    if (k > T) out[w++] = i;
    else if (k == T) { if (rank < r) out[w++] = i; ++rank; }
  }
}

// 4) 트리 GQA-8Q Tensor Core Split-KV 어텐션: 과거(정규 KV / QSA sel) + 트리 조상(tmp KV, anc_mask[row]).
// grid = (2, M, Q4Q_SPLIT), block = 128. merge는 기존 qwen4_attn_qsa_gqa_merge_f32 (grid=(16, M)) 그대로 재사용.
template <bool FP16_KV>
__device__ __forceinline__ void q4q_gqa_tc_tree_body(const float* __restrict__ q_in,
                                                     const void* __restrict__ kq_v, const __half* __restrict__ ks,
                                                     const void* __restrict__ vq_v, const __half* __restrict__ vs,
                                                     const void* __restrict__ tkq_v, const __half* __restrict__ tks,
                                                     const void* __restrict__ tvq_v, const __half* __restrict__ tvs,
                                                     const int* __restrict__ tmeta, const int* __restrict__ sel,
                                                     float* __restrict__ part_ml, float* __restrict__ part_acc) {
  __shared__ __align__(16) uint16_t sQ[8][264];
  __shared__ __align__(16) uint16_t sK[16][264];
  __shared__ __align__(16) uint16_t sVT[256][20];
  __shared__ __align__(16) uint16_t sP[8][20];
  __shared__ float sS[4][16][8];
  __shared__ float sM[8], sL[8], sAlpha[8];
  __shared__ int s_anc[16];
  const int kh = blockIdx.x, row = blockIdx.y, sp = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int pos0 = tmeta[0];
  const int dep = tmeta[18 + row];
  const unsigned int amask = (unsigned int)tmeta[34 + row];
  const int n_anc = __popc(amask);
  if (tid < 16 && ((amask >> tid) & 1u)) {
    s_anc[__popc(amask & ((1u << tid) - 1u))] = tid;
  }
  const bool sparse = (pos0 + dep + 1) > Q4Q_DENSE_MAX;
  const int nb_past = pos0 >> 2;
  const int n_sel_blk = min(Q4Q_TOPK, nb_past);
  const int n_past_sel = sparse ? (n_sel_blk * 4 + (pos0 - nb_past * 4)) : pos0;
  const int nk = n_past_sel + n_anc;
  sel += (size_t)row * Q4Q_TOPK;

  const float* qbase = q_in + (size_t)row * 4096 + (size_t)(kh * 8) * 256;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = tid + i * 128;
    const int h = idx >> 6, d4 = (idx & 63) * 4;
    const float4 qv = __ldg(reinterpret_cast<const float4*>(qbase + h * 256 + d4));
    const __half2 h0 = __floats2half2_rn(qv.x, qv.y);
    const __half2 h1 = __floats2half2_rn(qv.z, qv.w);
    *reinterpret_cast<uint2*>(&sQ[h][d4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
  }
  if (tid < 8) { sM[tid] = -INFINITY; sL[tid] = 0.f; }
  __syncthreads();

  float acc[4][4];
#pragma unroll
  for (int r = 0; r < 4; ++r) { acc[r][0] = 0.f; acc[r][1] = 0.f; acc[r][2] = 0.f; acc[r][3] = 0.f; }

  const int8_t* kq8 = reinterpret_cast<const int8_t*>(kq_v);
  const int8_t* vq8 = reinterpret_cast<const int8_t*>(vq_v);
  const __half* kq16 = reinterpret_cast<const __half*>(kq_v);
  const __half* vq16 = reinterpret_cast<const __half*>(vq_v);
  const int8_t* tkq8 = reinterpret_cast<const int8_t*>(tkq_v);
  const int8_t* tvq8 = reinterpret_cast<const int8_t*>(tvq_v);
  const __half* tkq16 = reinterpret_cast<const __half*>(tkq_v);
  const __half* tvq16 = reinterpret_cast<const __half*>(tvq_v);

  for (int j0 = sp * 16; j0 < nk; j0 += Q4Q_SPLIT * 16) {
    const int cnt = min(16, nk - j0);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 128;
      const int ti = idx >> 5;
      const int l = idx & 31;
      const int d0 = l * 8;
      if (ti < cnt) {
        const int j = j0 + ti;
        const bool is_tree = (j >= n_past_sel);
        const int tk = is_tree
                           ? s_anc[j - n_past_sel]
                           : (sparse
                                  ? ((j < n_sel_blk * 4) ? ((__ldg(sel + (j >> 2)) << 2) + (j & 3)) : (nb_past * 4 + (j - n_sel_blk * 4)))
                                  : j);
        const size_t tk_h = (size_t)tk * 2 + kh;
        const size_t row_off = tk_h * 256 + d0;
        if constexpr (FP16_KV) {
          const uint4 kb = __ldg(reinterpret_cast<const uint4*>((is_tree ? tkq16 : kq16) + row_off));
          const uint4 vb = __ldg(reinterpret_cast<const uint4*>((is_tree ? tvq16 : vq16) + row_off));
          *reinterpret_cast<uint4*>(&sK[ti][d0]) = kb;
          const uint16_t* vh = reinterpret_cast<const uint16_t*>(&vb);
#pragma unroll
          for (int q = 0; q < 8; ++q) sVT[d0 + q][ti] = vh[q];
        } else {
          const uint2 kb = __ldg(reinterpret_cast<const uint2*>((is_tree ? tkq8 : kq8) + row_off));
          const uint2 vb = __ldg(reinterpret_cast<const uint2*>((is_tree ? tvq8 : vq8) + row_off));
          const float ksc = __half2float(__ldg((is_tree ? tks : ks) + tk_h * 8 + (l >> 2)));
          const float vsc = __half2float(__ldg((is_tree ? tvs : vs) + tk_h * 8 + (l >> 2)));
          __half2 kh2[4];
          uint16_t vh[8];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const uint32_t wk = q < 2 ? kb.x : kb.y;
            const uint32_t wv = q < 2 ? vb.x : vb.y;
            const int sh = (q & 1) * 16;
            const float k0 = (float)(int8_t)((wk >> sh) & 0xFFu) * ksc;
            const float k1 = (float)(int8_t)((wk >> (sh + 8)) & 0xFFu) * ksc;
            kh2[q] = __floats2half2_rn(k0, k1);
            const float v0 = (float)(int8_t)((wv >> sh) & 0xFFu) * vsc;
            const float v1 = (float)(int8_t)((wv >> (sh + 8)) & 0xFFu) * vsc;
            const __half2 h2 = __floats2half2_rn(v0, v1);
            const uint32_t u = *reinterpret_cast<const uint32_t*>(&h2);
            vh[2 * q] = (uint16_t)(u & 0xFFFFu);
            vh[2 * q + 1] = (uint16_t)(u >> 16);
          }
          *reinterpret_cast<uint4*>(&sK[ti][d0]) = *reinterpret_cast<const uint4*>(kh2);
#pragma unroll
          for (int q = 0; q < 8; ++q) sVT[d0 + q][ti] = vh[q];
        }
      } else {
        *reinterpret_cast<uint4*>(&sK[ti][d0]) = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int q = 0; q < 8; ++q) sVT[d0 + q][ti] = 0u;
      }
    }
    __syncthreads();
    float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      const int d0 = warp * 64 + k16 * 16;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sK[g][d0 + 2 * t]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sK[g + 8][d0 + 2 * t]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sK[g][d0 + 2 * t + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sK[g + 8][d0 + 2 * t + 8]);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sQ[g][d0 + 2 * t]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sQ[g][d0 + 2 * t + 8]);
      q4q_mma16(sc, a0, a1, a2, a3, b0, b1);
    }
    sS[warp][g][2 * t] = sc[0]; sS[warp][g][2 * t + 1] = sc[1];
    sS[warp][g + 8][2 * t] = sc[2]; sS[warp][g + 8][2 * t + 1] = sc[3];
    __syncthreads();
    if (tid < 8) {
      const int h = tid;
      float mx = sM[h];
#pragma unroll
      for (int ti = 0; ti < 16; ++ti) {
        const float v = (ti < cnt) ? (sS[0][ti][h] + sS[1][ti][h] + sS[2][ti][h] + sS[3][ti][h]) * 0.0625f : -INFINITY;
        sS[0][ti][h] = v;
        mx = fmaxf(mx, v);
      }
      const float a = (sM[h] == -INFINITY) ? 0.f : expf(sM[h] - mx);
      float ls = sL[h] * a;
#pragma unroll
      for (int ti = 0; ti < 16; ++ti) {
        const float pr = (ti < cnt) ? expf(sS[0][ti][h] - mx) : 0.f;
        ls += pr;
        const __half hp = __float2half_rn(pr);
        sP[h][ti] = *reinterpret_cast<const uint16_t*>(&hp);
      }
      sM[h] = mx; sL[h] = ls; sAlpha[h] = a;
    }
    __syncthreads();
    const float a0_s = sAlpha[2 * t], a1_s = sAlpha[2 * t + 1];
    const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sP[g][2 * t]);
    const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&sP[g][2 * t + 8]);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      acc[r][0] *= a0_s; acc[r][1] *= a1_s; acc[r][2] *= a0_s; acc[r][3] *= a1_s;
      const int db = warp * 64 + r * 16;
      const uint32_t va0 = *reinterpret_cast<const uint32_t*>(&sVT[db + g][2 * t]);
      const uint32_t va1 = *reinterpret_cast<const uint32_t*>(&sVT[db + g + 8][2 * t]);
      const uint32_t va2 = *reinterpret_cast<const uint32_t*>(&sVT[db + g][2 * t + 8]);
      const uint32_t va3 = *reinterpret_cast<const uint32_t*>(&sVT[db + g + 8][2 * t + 8]);
      q4q_mma16(acc[r], va0, va1, va2, va3, pb0, pb1);
    }
    __syncthreads();
  }
  if (tid < 8) {
    const size_t slot = ((size_t)row * 16 + (kh * 8 + tid)) * Q4Q_SPLIT + sp;
    part_ml[slot * 2] = sM[tid];
    part_ml[slot * 2 + 1] = sL[tid];
  }
  const int h0 = kh * 8 + 2 * t, h1 = h0 + 1;
  const size_t s0 = ((size_t)row * 16 + h0) * Q4Q_SPLIT + sp;
  const size_t s1 = ((size_t)row * 16 + h1) * Q4Q_SPLIT + sp;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int db = warp * 64 + r * 16;
    part_acc[s0 * 256 + db + g] = acc[r][0];
    part_acc[s1 * 256 + db + g] = acc[r][1];
    part_acc[s0 * 256 + db + g + 8] = acc[r][2];
    part_acc[s1 * 256 + db + g + 8] = acc[r][3];
  }
}

extern "C" __global__ void __launch_bounds__(128)
qwen4_attn_qsa_gqa_i8_tc_tree_part(const float* __restrict__ q_in,
                                   const int8_t* __restrict__ kq, const __half* __restrict__ ks,
                                   const int8_t* __restrict__ vq, const __half* __restrict__ vs,
                                   const int8_t* __restrict__ tkq, const __half* __restrict__ tks,
                                   const int8_t* __restrict__ tvq, const __half* __restrict__ tvs,
                                   const int* __restrict__ tmeta, const int* __restrict__ sel,
                                   float* __restrict__ part_ml, float* __restrict__ part_acc) {
  q4q_gqa_tc_tree_body<false>(q_in, kq, ks, vq, vs, tkq, tks, tvq, tvs, tmeta, sel, part_ml, part_acc);
}

extern "C" __global__ void __launch_bounds__(128)
qwen4_attn_qsa_gqa_f16_tc_tree_part(const float* __restrict__ q_in,
                                    const __half* __restrict__ kq, const __half* __restrict__ vq,
                                    const __half* __restrict__ tkq, const __half* __restrict__ tvq,
                                    const int* __restrict__ tmeta, const int* __restrict__ sel,
                                    float* __restrict__ part_ml, float* __restrict__ part_acc) {
  q4q_gqa_tc_tree_body<true>(q_in, kq, nullptr, vq, nullptr, tkq, nullptr, tvq, nullptr, tmeta, sel, part_ml, part_acc);
}

// 5) 트리 QSA 커밋: 수락 경로 path[0..kacc]의 tmp_idxk → 정규 idxk 복사 + 완성된 4토큰 블록 blkk 갱신.
// grid = n_attn, block = 128.
extern "C" __global__ void __launch_bounds__(128)
qwen4_qsa_commit_tree_f32(const float* __restrict__ tmp_idxk_all, float* __restrict__ idxk_all,
                          const uint64_t* __restrict__ k_norm_ptrs, __half* __restrict__ blkk_all,
                          const int* __restrict__ pmeta, int max_blocks) {
  __shared__ float sx[128];
  __shared__ float red[4];
  const int ai = blockIdx.x, t = threadIdx.x;
  const int pos0 = pmeta[0];
  const int kacc = pmeta[1];
  const float* tmp = tmp_idxk_all + (size_t)ai * 16 * 128;
  float* idxk = idxk_all + (size_t)ai * Q4Q_IKC_RING * 128;
  const uint16_t* k_norm = reinterpret_cast<const uint16_t*>(k_norm_ptrs[ai]);
  __half* blkk = blkk_all + (size_t)ai * max_blocks * 128;
  for (int d = 0; d < kacc; ++d) {
    const int pos = pos0 + d;
    const int node = pmeta[2 + d];
    idxk[(size_t)(pos & Q4Q_IKC_MASK) * 128 + t] = tmp[(size_t)node * 128 + t];
  }
  __syncthreads();
  for (int d = 0; d < kacc; ++d) {
    const int pos = pos0 + d;
    if ((pos & 3) == 3) {
      const int b = pos >> 2;
      float m = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) m += idxk[(size_t)((4 * b + j) & Q4Q_IKC_MASK) * 128 + t];
      m /= 4.0f;
      const float ss = q4c_block_sum<128>(m * m, red);
      const float inv = 1.0f / sqrtf(ss / 128.0f + Q4Q_EPS);
      sx[t] = m * inv * (1.0f + q4c_bf16(k_norm, t));
      __syncthreads();
      q4q_rope64(sx, 4 * b, t);
      __syncthreads();
      blkk[(size_t)b * 128 + t] = __float2half(sx[t]);
      __syncthreads();
    }
  }
}

// ═════════════════════════════════════════════════════════════════════════════
// C4 동시성: 4슬롯 고정 파티션 배치 AR(M = B ≤ 4). 행 r = 슬롯 slot[r]의 위치 pos[r] 단일 토큰.
// 배치 메타 bm(i32[16]): [0..4) pos, [4..8) slot, [8..12) pbase = pos − row, [12] rows (`qwen4_slots.rs`와 일치).
// 본문은 기존 커널을 그대로 복제(M=1 고정)하거나 기존 템플릿 본문을 재사용해 슬롯 단독 AR M=1과 같은 연산 순서를 유지한다.
// 기존 QSA 커널 함수는 한 줄도 바꾸지 않는다(SASS 동일).
// ═════════════════════════════════════════════════════════════════════════════
#define Q4B_POS 0
#define Q4B_SLOT 4
#define Q4B_PBASE 8

// 슬롯 구간 시작 = 종류별 할당 시작 + slot × stride(바이트, 256 B 정렬).
template <typename T>
__device__ __forceinline__ T* q4b_slot_ptr(T* base, int slot, unsigned long long stride) {
  return reinterpret_cast<T*>(reinterpret_cast<uintptr_t>(base) + (uintptr_t)slot * (uintptr_t)stride);
}

// QSA prep 배치: `qwen4_qsa_prep_f32` 본문 복제. 행 r의 원시 키 링 = 슬롯 slot[r] 구간. grid = (5, B), block = 128.
extern "C" __global__ void __launch_bounds__(128)
qwen4_qsa_prep_batch_slot_f32(const float* __restrict__ idx_proj, const uint16_t* __restrict__ q_norm,
                              const int* __restrict__ bm, float* __restrict__ qidx, float* idxk_base,
                              unsigned long long idxk_stride) {
  __shared__ float sx[128];
  __shared__ float red[4];
  const int b = blockIdx.x, row = blockIdx.y, t = threadIdx.x;
  const int pos = bm[Q4B_POS + row];
  float* __restrict__ idxk = q4b_slot_ptr(idxk_base, bm[Q4B_SLOT + row], idxk_stride);
  idx_proj += (size_t)row * 640;
  if (b < 4) {
    const float x = idx_proj[b * 128 + t];
    const float ss = q4c_block_sum<128>(x * x, red);
    const float inv = 1.0f / sqrtf(ss / 128.0f + Q4Q_EPS);
    sx[t] = x * inv * (1.0f + q4c_bf16(q_norm, t));
    __syncthreads();
    q4q_rope64(sx, pos, t);
    __syncthreads();
    qidx[((size_t)row * 4 + b) * 128 + t] = sx[t];
  } else {
    idxk[(size_t)(pos & Q4Q_IKC_MASK) * 128 + t] = idx_proj[512 + t];
  }
}

// QSA 블록 키 배치: `qwen4_qsa_blockkey_f32` 본문 복제. 행 r의 원시/블록 키 = 슬롯 slot[r] 구간. grid = B, block = 128.
extern "C" __global__ void __launch_bounds__(128)
qwen4_qsa_blockkey_batch_slot_f32(const float* idxk_base, unsigned long long idxk_stride,
                                  const uint16_t* __restrict__ k_norm, const int* __restrict__ bm,
                                  __half* blkk_base, unsigned long long blkk_stride) {
  __shared__ float sx[128];
  __shared__ float red[4];
  const int row = blockIdx.x, t = threadIdx.x;
  const int pos = bm[Q4B_POS + row];
  if ((pos & 3) != 3) return;
  const int slot = bm[Q4B_SLOT + row];
  const float* __restrict__ idxk = q4b_slot_ptr(idxk_base, slot, idxk_stride);
  __half* __restrict__ blkk = q4b_slot_ptr(blkk_base, slot, blkk_stride);
  const int b = pos >> 2;
  float m = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) m += idxk[(size_t)((4 * b + j) & Q4Q_IKC_MASK) * 128 + t];
  m /= 4.0f;
  const float ss = q4c_block_sum<128>(m * m, red);
  const float inv = 1.0f / sqrtf(ss / 128.0f + Q4Q_EPS);
  sx[t] = m * inv * (1.0f + q4c_bf16(k_norm, t));
  __syncthreads();
  q4q_rope64(sx, 4 * b, t);
  __syncthreads();
  blkk[(size_t)b * 128 + t] = __float2half(sx[t]);
}

// QSA 점수 배치: `qwen4_qsa_score_tc_f16` 본문 복제(rows = 1, AR M=1과 같은 mma·FP16 반올림 순서).
// 행마다 블록 키가 다른 슬롯이라 blkk 공유 로드 대신 행별 CTA 열(grid.y). grid = (min(256, ceil(nblk/64)), B), block = 128.
extern "C" __global__ void __launch_bounds__(128, 2)
qwen4_qsa_score_tc_batch_slot_f16(const float* __restrict__ qidx, const __half* blkk_base, unsigned long long blkk_stride,
                                  const int* __restrict__ bm, uint16_t* __restrict__ scores, int stride) {
  __shared__ __align__(16) uint16_t sQh[32 * Q4Q_QS16];
  const int row = blockIdx.y, rows = 1;
  const int pos0 = bm[Q4B_POS + row];
  const __half* __restrict__ blkk = q4b_slot_ptr(blkk_base, bm[Q4B_SLOT + row], blkk_stride);
  qidx += (size_t)row * 512;
  scores += (size_t)row * stride;
  const int plast = pos0 + rows - 1;
  if (plast + 1 <= Q4Q_DENSE_MAX) return;
  const int nvis_max = (plast + 1) >> 2;
  if ((int)blockIdx.x * 64 >= nvis_max) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  // 최대 8쿼리 × 4헤드 = 32행 × 128차원 FP16 적재 (1024 float4 / 128스레드 = 8회)
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int idx = tid + 128 * i, r = idx >> 5, c4 = idx & 31;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if ((r >> 2) < rows) v = __ldg(reinterpret_cast<const float4*>(qidx + (size_t)r * 128 + c4 * 4));
    const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    *reinterpret_cast<uint2*>(&sQh[r * Q4Q_QS16 + c4 * 4]) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
  }
  __syncthreads();
  const float scale = 1.0f / sqrtf(128.0f);
  const int nmt = (rows + 3) >> 2;
  const int step = (int)gridDim.x * 64;
  for (int base = (int)blockIdx.x * 64; base < nvis_max; base += step) {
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
#pragma unroll 1
    for (int mt = 0; mt < nmt; ++mt) {
      float C[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const uint2 h0 = *reinterpret_cast<const uint2*>(&sQh[(16 * mt + g) * Q4Q_QS16 + k * 16 + 4 * t]);
        const uint2 h8 = *reinterpret_cast<const uint2*>(&sQh[(16 * mt + g + 8) * Q4Q_QS16 + k * 16 + 4 * t]);
        q4q_mma16(C[0], h0.x, h8.x, h0.y, h8.y, bh[0][k][0], bh[0][k][1]);
        q4q_mma16(C[1], h0.x, h8.x, h0.y, h8.y, bh[1][k][0], bh[1][k][1]);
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
            if (qi < rows) {
              const int p_qi = pos0 + qi;
              if (p_qi + 1 > Q4Q_DENSE_MAX) {
                const int nvis = (p_qi + 1) >> 2;
                uint16_t* sp = scores + (size_t)qi * stride;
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
    }
  }
}

// QSA top-512 선택 배치: `qwen4_qsa_select_f16` 본문 복제(행 r의 가시 블록 수 = pos[r] 기준). grid = B, block = 1024.
extern "C" __global__ void __launch_bounds__(1024)
qwen4_qsa_select_batch_slot_f16(const uint16_t* __restrict__ scores, const int* __restrict__ bm, int* __restrict__ sel,
                                int stride) {
  __shared__ int hist[4][256];
  __shared__ uint32_t s_want, s_mask;
  __shared__ int s_krem;
  __shared__ int s_scan[32];
  const int row = blockIdx.x, t = threadIdx.x, bank = (t >> 5) & 3;
  const int p = bm[Q4B_POS + row];
  if (p + 1 <= Q4Q_DENSE_MAX) return;
  const int nvis = (p + 1) >> 2;
  const uint16_t* sc = scores + (size_t)row * stride;
  int* out = sel + (size_t)row * Q4Q_TOPK;
  if (t == 0) { s_want = 0; s_mask = 0; s_krem = Q4Q_TOPK; }
  __syncthreads();
  // stride가 홀수일 수 있으므로 행 시작 주소의 16B 정렬 여부에 따라 8×u16 벡터 로드 분기
  const bool al16 = (((uintptr_t)sc) & 15u) == 0;
  const int nvec = al16 ? (nvis >> 3) : 0;
  const int tail0 = nvec << 3;
  for (int shift = 8; shift >= 0; shift -= 8) {
    hist[t >> 8][t & 255] = 0;
    __syncthreads();
    const uint32_t want = s_want, mask = s_mask;
    if (al16) {
      const uint4* sc4 = reinterpret_cast<const uint4*>(sc);
      for (int vi = t; vi < nvec; vi += 1024) {
        const uint4 v = __ldg(sc4 + vi);
        const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t k0 = q4q_okey16((uint16_t)(ws[j] & 0xFFFFu));
          if ((k0 & mask) == want) {
            const uint32_t b0 = (k0 >> shift) & 255u;
            if (shift == 0 || b0 != 0u) atomicAdd(&hist[bank][b0], 1);
          }
          const uint32_t k1 = q4q_okey16((uint16_t)(ws[j] >> 16));
          if ((k1 & mask) == want) {
            const uint32_t b1 = (k1 >> shift) & 255u;
            if (shift == 0 || b1 != 0u) atomicAdd(&hist[bank][b1], 1);
          }
        }
      }
      for (int i = tail0 + t; i < nvis; i += 1024) {
        const uint32_t k = q4q_okey16(__ldg(sc + i));
        if ((k & mask) == want) {
          const uint32_t b = (k >> shift) & 255u;
          if (shift == 0 || b != 0u) atomicAdd(&hist[bank][b], 1);
        }
      }
    } else {
      for (int i = t; i < nvis; i += 1024) {
        const uint32_t k = q4q_okey16(__ldg(sc + i));
        if ((k & mask) == want) {
          const uint32_t b = (k >> shift) & 255u;
          if (shift == 0 || b != 0u) atomicAdd(&hist[bank][b], 1);
        }
      }
    }
    __syncthreads();
    if (t < 256) hist[0][t] += hist[1][t] + hist[2][t] + hist[3][t];
    __syncthreads();
    if (t == 0) {
      if (shift == 8) {
        int nz = 0;
        for (int i = 1; i < 256; ++i) nz += hist[0][i];
        hist[0][0] = nvis - nz;
      }
      int cum = 0, d = 255;
      const int krem = s_krem;
      for (; d > 0; --d) {
        if (cum + hist[0][d] >= krem) break;
        cum += hist[0][d];
      }
      s_krem = krem - cum;
      s_want = want | ((uint32_t)d << shift);
      s_mask = mask | (0xFFu << shift);
    }
    __syncthreads();
  }
  // 2회 스캔 통합: 스캔 1에서 gtc·eqc 동시 집계 → 시작 쓰기 위치 w = gt_pre + min(eq_pre, r)
  const uint32_t T = s_want;
  const int r = s_krem;
  const int S = (nvis + 1023) / 1024;
  const int lo = t * S, hi = min(nvis, lo + S);
  int gtc = 0, eqc = 0;
  for (int i = lo; i < hi; ++i) {
    const uint32_t k = q4q_okey16(__ldg(sc + i));
    gtc += (k > T);
    eqc += (k == T);
  }
  const int gt_pre = q4q_excl_scan(gtc, s_scan);
  const int eq_pre = q4q_excl_scan(eqc, s_scan);
  int w = gt_pre + min(eq_pre, r);
  int rank = eq_pre;
  for (int i = lo; i < hi; ++i) {
    const uint32_t k = q4q_okey16(__ldg(sc + i));
    if (k > T) out[w++] = i;
    else if (k == T) { if (rank < r) out[w++] = i; ++rank; }
  }
}

// QSA GQA-8Q TC Split-KV 배치: `q4q_gqa_tc_body` 재사용. meta = &pbase[row] → 본문의 `meta[0] + row` = pos[row].
// 행 r의 KV·스케일 = 슬롯 slot[r] 구간. grid = (2, B, 8), block = 128.
extern "C" __global__ void __launch_bounds__(128)
qwen4_attn_qsa_gqa_i8_tc_batch_slot_part(const float* __restrict__ q_in, const int8_t* kq_base,
                                         const __half* ks_base, const int8_t* vq_base,
                                         const __half* vs_base, unsigned long long kv_stride,
                                         unsigned long long sc_stride, const int* __restrict__ bm,
                                         const int* __restrict__ sel, float* __restrict__ part_ml,
                                         float* __restrict__ part_acc) {
  const int slot = bm[Q4B_SLOT + blockIdx.y];
  q4q_gqa_tc_body<false>(q_in, q4b_slot_ptr(kq_base, slot, kv_stride), q4b_slot_ptr(ks_base, slot, sc_stride),
                         q4b_slot_ptr(vq_base, slot, kv_stride), q4b_slot_ptr(vs_base, slot, sc_stride),
                         bm + Q4B_PBASE + blockIdx.y, sel, part_ml, part_acc);
}

// C4-P2.5A 배치 Far: 행 r의 Far 가상 기저 = 슬롯 0 기준 + slot[r] × far_stride.
extern "C" __global__ void __launch_bounds__(128)
qwen4_attn_qsa_gqa_i8_tc_batch_slot_far_part(const float* __restrict__ q_in, const int8_t* kq_base,
                                             const __half* ks_base, const int8_t* vq_base,
                                             const __half* vs_base, unsigned long long kv_stride,
                                             unsigned long long sc_stride, const int* __restrict__ bm,
                                             const int* __restrict__ sel, float* __restrict__ part_ml,
                                             float* __restrict__ part_acc, const int8_t* kqf_base,
                                             const __half* ksf_base, const int8_t* vqf_base, const __half* vsf_base,
                                             unsigned long long far_stride, int near_cap) {
  const int slot = bm[Q4B_SLOT + blockIdx.y];
  q4q_gqa_tc_body<false, true>(q_in, q4b_slot_ptr(kq_base, slot, kv_stride), q4b_slot_ptr(ks_base, slot, sc_stride),
                               q4b_slot_ptr(vq_base, slot, kv_stride), q4b_slot_ptr(vs_base, slot, sc_stride),
                               bm + Q4B_PBASE + blockIdx.y, sel, part_ml, part_acc,
                               q4b_slot_ptr(kqf_base, slot, far_stride), q4b_slot_ptr(ksf_base, slot, far_stride),
                               q4b_slot_ptr(vqf_base, slot, far_stride), q4b_slot_ptr(vsf_base, slot, far_stride),
                               near_cap);
}

extern "C" __global__ void __launch_bounds__(128)
qwen4_attn_qsa_gqa_f16_tc_batch_slot_part(const float* __restrict__ q_in, const __half* kq_base,
                                          const __half* vq_base, unsigned long long kv_stride,
                                          const int* __restrict__ bm, const int* __restrict__ sel,
                                          float* __restrict__ part_ml, float* __restrict__ part_acc) {
  const int slot = bm[Q4B_SLOT + blockIdx.y];
  q4q_gqa_tc_body<true>(q_in, q4b_slot_ptr(kq_base, slot, kv_stride), nullptr, q4b_slot_ptr(vq_base, slot, kv_stride),
                        nullptr, bm + Q4B_PBASE + blockIdx.y, sel, part_ml, part_acc);
}
