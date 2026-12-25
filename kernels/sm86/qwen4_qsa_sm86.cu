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

// 블록 점수(FP16 blkk). CTA 하나 = 블록 64개(워프 8개 × 8행). grid = (ceil(max_blocks/64), M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_qsa_score_f32(const float* __restrict__ qidx, const __half* __restrict__ blkk, const int* __restrict__ meta,
                    float* __restrict__ scores, int stride) {
  __shared__ float sq[512];
  const int row = blockIdx.y;
  const int p = meta[0] + row;
  if (p + 1 <= Q4Q_DENSE_MAX) return;
  const int nvis = (p + 1) >> 2;
  const int base = blockIdx.x * 64;
  if (base >= nvis) return;
  for (int i = threadIdx.x; i < 512; i += 256) sq[i] = qidx[(size_t)row * 512 + i];
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float4 qv[4];
#pragma unroll
  for (int h = 0; h < 4; ++h) qv[h] = *reinterpret_cast<const float4*>(&sq[h * 128 + lane * 4]);
  const float scale = 1.0f / sqrtf(128.0f);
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
                           const int8_t* __restrict__ kq, const float* __restrict__ ks,
                           const int8_t* __restrict__ vq, const float* __restrict__ vs,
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
    const float ksc = __ldg(ks + tk_h * 8 + (lane >> 2));
    const float vsc0 = __ldg(vs + tk_h * 8 + (lane >> 2));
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
