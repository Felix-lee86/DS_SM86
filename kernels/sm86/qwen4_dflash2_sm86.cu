// Qwen4-35B-A3B DFlash2 5층 드래프터 sm_86 커널(Phase 2A-2). `drafter.fitq`는 회전 없는 plain8 + exact BF16뿐이라
// FWHT가 없다. 큰 선형은 `qwen4_fitq_sm86.cu`의 plain8 `r4_m8` GEMV를 그대로 쓰고, 여기에는 드래프터 고유 연산만 둔다.
// 모든 커널 이름은 `qwen4_dflash2_` 접두사(Muse `dflash2.cu`의 커널과 겹치지 않음). 스택·스필 0 B 가 목표다.
//
// 공식 수식(Basalt `qwen4exp/decode/dflash2.cpp` + DFlash2DraftModel 1차 판독):
//  * 컨텍스트: h = RMSNorm(fc(taps[10240]))·hidden_norm(일반 w, 1+w 아님) → 층별 K = RoPE(RMSNorm_k(k_proj h)), V = v_proj h (입력 LN·컨볼루션 없음)
//  * 블록 8행([anchor, MASK×7], 위치 s..s+7): 층마다
//      x = RMSNorm(h)·w → kernel_projection → dyn[8][512] → x2 = conv(x; base[0], dyn[s=0]) → q/k/v = proj(x2)
//      q,k: 헤드별 RMSNorm(q_norm/k_norm, 일반 w) → neox RoPE(θ=1e7) → 블록 K/V를 링에 기록(위치 p → 셀 p&4095)
//      어텐션: **인과**(is_causal=true): 행 t는 위치 [max(0, s+t-2047), s+t]를 본다(컨텍스트 + 블록 행 0..t), 스케일 1/√128
//      o = o_proj(attn) → h += conv(o; base[1], dyn[s=1])
//      x = RMSNorm(h)·w' → kernel_projection → conv → SwiGLU MLP → h += conv(m; base[1], dyn[s=1])
//    conv(x)[t,c] = (base[o=0][c] + dyn[t][o=0][c/16])·x[t,c] + (t>0 ? (base[o=1][c] + dyn[t][o=1][c/16])·x[t-1,c] : 0)
//  * 헤드: norm 후 행 1..7 → 타깃 lm_head(회전 기저 plain8) 로짓 → 행별 top-16 → hidden_projection[256]
//    score_j = logit_j + Σ_r pred[prev][r]·h[r]·succ[cand_j][r] (prev = anchor, 이후 직전 선택) → argmax 경로 7토큰
#include "qwen4_dflash_ops.cuh"

// ───────────────────────────── RMSNorm(일반 w) ─────────────────────────────
// out[r] = x[r]·rsqrt(mean(x²)+eps)·w[c] (BF16 가중치). grid = 행 수, block = 256(스레드당 8원소).
extern "C" __global__ void __launch_bounds__(256)
qwen4_dflash2_rms_f32(const float* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ out) {
  __shared__ float red[8];
  const size_t base = (size_t)blockIdx.x * Q4D_H + threadIdx.x * 8;
  float v[8];
  q4c_ld8(x + base, v);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
  ss = q4c_block_sum<256>(ss, red);
  const float inv = 1.0f / sqrtf(ss / (float)Q4D_H + Q4D_EPS);
  float wv[8];
  q4c_ldbf8(w + threadIdx.x * 8, wv);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = v[i] * inv * wv[i];
  q4c_st8(out + base, v);
}

extern "C" __global__ void __launch_bounds__(256)
qwen4_dflash2_conv_set_f32(const float* __restrict__ x, const float* __restrict__ dyn,
                           const uint16_t* __restrict__ base, float* __restrict__ out, int doff) {
  q4d_conv_body<false>(x, dyn, base, out, doff);
}

extern "C" __global__ void __launch_bounds__(256)
qwen4_dflash2_conv_add_f32(const float* __restrict__ x, const float* __restrict__ dyn,
                           const uint16_t* __restrict__ base, float* __restrict__ out, int doff) {
  q4d_conv_body<true>(x, dyn, base, out, doff);
}

// ───────────────────────────── 블록 q/k 준비 + 링 기록 ─────────────────────────────
// grid = (8행, 18) : 헤드 0..15 = q, 16..17 = k(+v 복사). meta[0] = s(앵커 위치). block = 128.
// ring_k/ring_v: 이 층의 [셀 4096][2][128] fp32.
extern "C" __global__ void __launch_bounds__(128)
qwen4_dflash2_qk_prep_f32(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                          const uint16_t* __restrict__ qn, const uint16_t* __restrict__ kn, float* __restrict__ ring_k,
                          float* __restrict__ ring_v, const int* __restrict__ meta, float* __restrict__ q_out) {
  q4d_qk_prep(q, k, v, qn, kn, ring_k, ring_v, meta[0], q_out, blockIdx.x);
}

// ───────────────────────────── 컨텍스트 K/V 링 기록 ─────────────────────────────
// 컨텍스트 행 r(r < meta[2])의 위치 = meta[1] + r. K = RoPE(RMSNorm_k(k_proj h)), V = v_proj h. grid = (8, 2), block = 128.
extern "C" __global__ void __launch_bounds__(128)
qwen4_dflash2_ctx_kv_f32(const float* __restrict__ k, const float* __restrict__ v, const uint16_t* __restrict__ kn,
                         float* __restrict__ ring_k, float* __restrict__ ring_v, const int* __restrict__ meta) {
  __shared__ float sx[128];
  __shared__ float red[4];
  const int row = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
  if (row >= meta[2]) return;  // 블록 전체 균일 분기
  const int pos = meta[1] + row;
  const float r = q4d_norm_rope(k[(size_t)row * 256 + kh * 128 + t], kn, pos, sx, red);
  const size_t cell = ((size_t)(pos & (Q4D_CAP - 1)) * 2 + kh) * 128 + t;
  ring_k[cell] = r;
  ring_v[cell] = v[(size_t)row * 256 + kh * 128 + t];
}

// ───────────────────────────── 어텐션(인과 슬라이딩 윈도, 키 분할 + 병합) ─────────────────────────────
// 쿼리 64개(행 8 × KV 그룹 내 헤드 8)를 한 블록이 맡고, 스레드 4개가 쿼리 하나(차원 32씩)를 맡는다. 키는 Q4D_NSPLIT개로 분할.
// 부분결과: part[((kh·NSPLIT + split)·64 + qi)·PSTR] = [m, l, -, -, acc[128]]. grid = (2, NSPLIT), block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_dflash2_attn_part_f32(const float* __restrict__ q, const float* __restrict__ ring_k,
                            const float* __restrict__ ring_v, const int* __restrict__ meta, float* __restrict__ part,
                            int bmode) {
  q4d_attn_part(q, ring_k, ring_v, meta[0], part, bmode);
}

// 분할 병합: out[row][head·128 + d]. grid = (16 헤드, 8 행), block = 128.
extern "C" __global__ void __launch_bounds__(128)
qwen4_dflash2_attn_merge_f32(const float* __restrict__ part, float* __restrict__ out) {
  const int hd = blockIdx.x, row = blockIdx.y, d = threadIdx.x;
  const int kh = hd >> 3, g = hd & 7, qi = row * 8 + g;
  float mm = -INFINITY;
  for (int sp = 0; sp < Q4D_NSPLIT; ++sp) mm = fmaxf(mm, part[((size_t)(kh * Q4D_NSPLIT + sp) * 64 + qi) * Q4D_PSTR]);
  float ll = 0.f, o = 0.f;
  for (int sp = 0; sp < Q4D_NSPLIT; ++sp) {
    const float* po = part + ((size_t)(kh * Q4D_NSPLIT + sp) * 64 + qi) * Q4D_PSTR;
    const float ms = po[0];
    const float w = (ms == -INFINITY) ? 0.f : __expf(ms - mm);
    ll = fmaf(w, po[1], ll);
    o = fmaf(w, po[4 + d], o);
  }
  out[(size_t)row * 2048 + hd * 128 + d] = o / ll;
}

// ───────────────────────────── SwiGLU ─────────────────────────────
// out = silu(g)·u over 8×6144. grid = 192, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_dflash2_swiglu_f32(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  out[i] = q4c_silu(g[i]) * u[i];
}

// ───────────────────────────── 헤드: top-16 ─────────────────────────────
__device__ __forceinline__ void q4d_warp_argmax(float& v, int& i) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, i, o);
    if (ov > v || (ov == v && oi < i)) {
      v = ov;
      i = oi;
    }
  }
}

// 1단계: 행당 31블록, 블록당 워프 8개(워프당 1024원소 = 레인 32 × 32). 워프별 top-16 → 블록 병합 → part[row][blk][16].
// logits [7][VOCAB]. grid = (31, 7), block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_dflash2_topk1_f32(const float* __restrict__ logits, float* __restrict__ pval, int* __restrict__ pidx) {
  __shared__ float cv[8][Q4D_TOPK];
  __shared__ int ci[8][Q4D_TOPK];
  const int row = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int base = blockIdx.x * 8192 + warp * 1024;
  const float* lg = logits + (size_t)row * Q4D_VOCAB;
  float v[32];
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const int idx = base + lane + 32 * j;
    v[j] = idx < Q4D_VOCAB ? lg[idx] : -INFINITY;
  }
  for (int r = 0; r < Q4D_TOPK; ++r) {
    float bv = v[0];
    int bj = 0;
#pragma unroll
    for (int j = 1; j < 32; ++j) {
      if (v[j] > bv) {
        bv = v[j];
        bj = j;
      }
    }
    float wv = bv;
    int wi = base + lane + 32 * bj;
    q4d_warp_argmax(wv, wi);
    if (lane == 0) {
      cv[warp][r] = wv;
      ci[warp][r] = wi;
    }
    // 승자 레인만 해당 레지스터를 제거(동적 인덱스 금지 → 언롤 비교)
    if (wi == base + lane + 32 * bj && bv == wv) {
#pragma unroll
      for (int j = 0; j < 32; ++j)
        if (j == bj) v[j] = -INFINITY;
    }
  }
  __syncthreads();
  if (warp == 0) {
    float mv[4];
    int mi[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int e = lane + 32 * k;  // 0..127 = warp(e/16), rank(e%16)
      mv[k] = cv[e >> 4][e & 15];
      mi[k] = ci[e >> 4][e & 15];
    }
    for (int r = 0; r < Q4D_TOPK; ++r) {
      float bv = mv[0];
      int bi = mi[0], bk = 0;
#pragma unroll
      for (int k = 1; k < 4; ++k) {
        if (mv[k] > bv || (mv[k] == bv && mi[k] < bi)) {
          bv = mv[k];
          bi = mi[k];
          bk = k;
        }
      }
      float wv = bv;
      int wi = bi;
      q4d_warp_argmax(wv, wi);
      if (lane == 0) {
        pval[((size_t)row * Q4D_NB1 + blockIdx.x) * Q4D_TOPK + r] = wv;
        pidx[((size_t)row * Q4D_NB1 + blockIdx.x) * Q4D_TOPK + r] = wi;
      }
      if (bi == wi && bv == wv) {
#pragma unroll
        for (int k = 0; k < 4; ++k)
          if (k == bk) mv[k] = -INFINITY;
      }
    }
  }
}

// 2단계: 행마다 워프 1개가 31×16 = 496 후보에서 top-16(내림차순) → cval/cidx [7][16]. grid = 7, block = 32.
extern "C" __global__ void __launch_bounds__(32)
qwen4_dflash2_topk2_f32(const float* __restrict__ pval, const int* __restrict__ pidx, float* __restrict__ cval,
                        int* __restrict__ cidx) {
  const int row = blockIdx.x, lane = threadIdx.x;
  const float* pv = pval + (size_t)row * Q4D_NB1 * Q4D_TOPK;
  const int* pi = pidx + (size_t)row * Q4D_NB1 * Q4D_TOPK;
  float mv[16];
  int mi[16];
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const int e = lane + 32 * k;  // 0..511
    mv[k] = e < Q4D_NB1 * Q4D_TOPK ? pv[e] : -INFINITY;
    mi[k] = e < Q4D_NB1 * Q4D_TOPK ? pi[e] : 0x7fffffff;
  }
  for (int r = 0; r < Q4D_TOPK; ++r) {
    float bv = mv[0];
    int bi = mi[0], bk = 0;
#pragma unroll
    for (int k = 1; k < 16; ++k) {
      if (mv[k] > bv || (mv[k] == bv && mi[k] < bi)) {
        bv = mv[k];
        bi = mi[k];
        bk = k;
      }
    }
    float wv = bv;
    int wi = bi;
    q4d_warp_argmax(wv, wi);
    if (lane == 0) {
      cval[row * Q4D_TOPK + r] = wv;
      cidx[row * Q4D_TOPK + r] = wi;
    }
    if (bi == wi && bv == wv) {
#pragma unroll
      for (int k = 0; k < 16; ++k)
        if (k == bk) mv[k] = -INFINITY;
    }
  }
}

// ───────────────────────────── 후보 선택기 경로 ─────────────────────────────
// 위치 p(0..6)마다 후보 16개를 워프 하나씩 맡아 score = 로짓 + Σ_r (pred[prev][r]·h[p][r])·succ[cand][r]를 계산하고
// 최고 점수(동점은 앞선 후보)를 고른다. prev = anchor(p=0) 또는 직전 선택. grid = 1, block = 512.
// hp: [7][256] fp32, pred/succ: [VOCAB][256] BF16, 출력 drafts[7].
extern "C" __global__ void __launch_bounds__(512)
qwen4_dflash2_select_path_f32(const float* __restrict__ cval, const int* __restrict__ cidx, const float* __restrict__ hp,
                              const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ,
                              const int* __restrict__ meta, int* __restrict__ drafts) {
  q4d_select_path(cval, cidx, hp, pred, succ, meta[3], drafts);
}

// T>0 무손실 조건부 드래프트 샘플링: 위치 p(0..6)마다 prev(anchor 또는 직전 샘플)에서 16개 후보의
// 조건부 점수 score = cval + (pred[prev]·hp[p])·succ[cand]를 계산하고, 온도/top_k/min_p/top_p 필터로
// f64 정규화 제안 분포 q_p를 구성해 호스트 난수 u_rand[p]로 d_p ~ q_p를 샘플링한다.
// grid = 1, block = 512. 스택 0 B 보장을 위해 소형 배열은 모두 __shared__에 둔다.
extern "C" __global__ void __launch_bounds__(512)
qwen4_dflash2_sample_cond_f32(const float* __restrict__ cval, const int* __restrict__ cidx,
                              const float* __restrict__ hp, const uint16_t* __restrict__ pred,
                              const uint16_t* __restrict__ succ, const int* __restrict__ meta,
                              const double* __restrict__ u_rand, float inv_temp, float trans_beta, int top_k,
                              float top_p, float min_p, int* __restrict__ out_drafts, int* __restrict__ out_cidx,
                              double* __restrict__ out_probs) {
  __shared__ float score[Q4D_TOPK];
  __shared__ float sc_s[Q4D_TOPK];
  __shared__ float w_s[Q4D_TOPK];
  __shared__ int ord_s[Q4D_TOPK];
  __shared__ int prev_s;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) prev_s = meta[3];
  __syncthreads();
  const bool apply_min_p = isfinite(min_p) && min_p > 0.f;
  const bool apply_top_p = isfinite(top_p) && top_p > 0.f && top_p < 1.f;
  for (int p = 0; p < 7; ++p) {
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
    // 온도 1/T는 로짓(cval)에만 적용하고, 전이 log-odds 보정(v)은 trans_beta로 분리해 고확신 구간 과증폭을 막는다.
    if (lane == 0) score[warp] = cval[p * Q4D_TOPK + warp] * inv_temp + v * trans_beta;
    __syncthreads();
    // FP32 워프 16레인 병렬 expf (기존 FP64 1스레드 직렬 112회 exp 제거: 118 → ~20 µs!)
    if (warp == 0) {
      if (lane < Q4D_TOPK) {
        const float raw = score[lane];
        sc_s[lane] = isnan(raw) ? -INFINITY : raw;
        ord_s[lane] = lane;
      }
      __syncwarp();
      if (lane == 0) {
        for (int i = 1; i < Q4D_TOPK; ++i) {
          const int ki = ord_s[i];
          const float si = sc_s[ki];
          const int idi = cidx[p * Q4D_TOPK + ki];
          int j = i - 1;
          while (j >= 0) {
            const int kj = ord_s[j];
            const float sj = sc_s[kj];
            const int idj = cidx[p * Q4D_TOPK + kj];
            if (si > sj || (si == sj && idi < idj)) {
              ord_s[j + 1] = kj;
              --j;
            } else {
              break;
            }
          }
          ord_s[j + 1] = ki;
        }
      }
      __syncwarp();
      const int k_cap = (top_k > 0 && top_k < Q4D_TOPK) ? top_k : Q4D_TOPK;
      const float mx = sc_s[ord_s[0]];
      if (lane < Q4D_TOPK) {
        if (lane < k_cap) {
          const float sj = sc_s[ord_s[lane]];
          w_s[lane] = isinf(mx) ? (isinf(sj) ? 1.0f : 0.0f) : __expf(sj - mx);
        } else {
          w_s[lane] = 0.0f;
        }
      }
      __syncwarp();
      if (lane == 0) {
        int keep = k_cap;
        if (apply_min_p) {
          const float thr = w_s[0] * min_p;
          int cut = 1;
          for (int j = 1; j < keep; ++j) {
            if (w_s[j] < thr) break;
            ++cut;
          }
          keep = cut;
        }
        if (apply_top_p) {
          float kept_sum = 0.0f;
          for (int j = 0; j < keep; ++j) kept_sum += w_s[j];
          if (kept_sum > 0.0f && isfinite(kept_sum)) {
            float cum = 0.0f;
            for (int j = 0; j < keep; ++j) {
              cum += w_s[j];
              if (cum / kept_sum >= top_p) {
                keep = j + 1;
                break;
              }
            }
          }
        }
        float inc_sum = 0.0f;
        for (int j = 0; j < keep; ++j) inc_sum += w_s[j];
        const float inv_sum = (inc_sum > 0.0f && isfinite(inc_sum)) ? (1.0f / inc_sum) : 0.0f;
        const float u = (float)u_rand[p];
        float cum = 0.0f;
        int chosen = keep - 1;
        bool picked = false;
        for (int j = 0; j < Q4D_TOPK; ++j) {
          const int idx_k = ord_s[j];
          out_cidx[p * Q4D_TOPK + j] = cidx[p * Q4D_TOPK + idx_k];
          const float pj = (j < keep) ? (w_s[j] * inv_sum) : 0.0f;
          out_probs[p * Q4D_TOPK + j] = (double)pj;
          if (!picked && j < keep) {
            cum += pj;
            if (u < cum) {
              chosen = j;
              picked = true;
            }
          }
        }
        const int tok = cidx[p * Q4D_TOPK + ord_s[chosen]];
        out_drafts[p] = tok;
        prev_s = tok;
      }
    }
    __syncthreads();
  }
}

// ───────────────────────────── plain8 텐서코어 GEMV(M ≤ 8) ─────────────────────────────
// y[m][n] = s_row[n] · Σ_k (u8[n][k] − 128) · x[m][k]. 가중치는 u8 → f16(정확, (1024+u)−1152)로, 활성은 f16 hi/lo 분할
// (x = hi + lo, 각 f16 → fp32 정밀도급)로 mma.sync.m16n8k16(f16, fp32 누산)에 넣는다. 가중치 16행 타일을 워프 하나가 맡고
// (A 행 g, g+8 = lane/4), K를 KW개 워프가 나눠(블록 내 smem 합산) 작은 N에서도 블록 수를 확보한다. 블록 = 워프 4개.
// k 매핑(A·B 동일): 레인 t = lane%4가 64열 청크 안에서 실제 k = 16t + 4s + {0..3}(s = mma k-스텝 0..3)을 맡는다
// → 가중치는 레인당 16 B(행당) 연속 적재, 활성은 smem에서 8 B 연속 적재(행 간격 1028 halves로 뱅크 충돌 회피).
struct Q4DMat {
  const uint8_t* u8;
  const __half* s;
  float* y;
  int n;
  int blk0;  // 이 행렬의 첫 블록 인덱스
};
struct Q4DMats {
  Q4DMat m[3];
  const float* x;  // [M][K] fp32 (모든 행렬 공통)
  int nmat, K, M, pad;
};

#define Q4D_XS 1028  // smem 행 간격(halves): 1024 + 4
// 드래프터 전용 hi-only FP16 TC mma(0 = hi-only 기본: 투기 초안이라 타깃 무손실 100% 유지, xl SMEM 절반 절감).
#ifndef Q4D_TC_LO
#define Q4D_TC_LO 0
#endif

__device__ __forceinline__ void q4d_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// u8 4바이트 워드의 바이트 쌍을 f16x2 정수값(u−128)으로: sel = 0x5140 → (b0,b1), 0x5342 → (b2,b3).
__device__ __forceinline__ uint32_t q4d_u8x2_f16(uint32_t w, uint32_t sel) {
  const uint32_t v = __byte_perm(w, 0x64646464u, sel);  // [b, 0x64, b', 0x64] = f16x2(1024+b, 1024+b')
  __half2 h = *reinterpret_cast<const __half2*>(&v);
  h = __hsub2(h, __float2half2_rn(1152.0f));
  return *reinterpret_cast<const uint32_t*>(&h);
}

template <int KW, bool FUSE_KG = false>
__device__ __forceinline__ void q4d_gemv_tc_body(const Q4DMats& P, const float* __restrict__ kg_vh = nullptr,
                                                 const float* __restrict__ kg_u = nullptr) {
  constexpr int SS = 1024 / KW;  // 워프당 한 반복의 K 폭
  constexpr int TILES = 4 / KW;  // 블록당 행 타일 수
  __shared__ __align__(16) __half xh[8][Q4D_XS];
#if Q4D_TC_LO
  __shared__ __align__(16) __half xl[8][Q4D_XS];
#endif
  __shared__ float red[4][32][4];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  int mi = 0;
  if (P.nmat > 1 && (int)blockIdx.x >= P.m[1].blk0) mi = 1;
  if (P.nmat > 2 && (int)blockIdx.x >= P.m[2].blk0) mi = 2;
  const Q4DMat mat = P.m[mi];
  const int K = P.K, M = P.M, N = mat.n;
  const int Kp = K / KW;
  const int tile = warp / KW, kw = warp % KW;
  const int row0 = ((int)blockIdx.x - mat.blk0) * TILES * 16 + tile * 16;
  const bool active = row0 < N;
  const int rA = min(row0 + g, N - 1), rB = min(row0 + g + 8, N - 1);
  const uint8_t* pA = mat.u8 + (size_t)rA * K + (size_t)kw * Kp + 16 * t;
  const uint8_t* pB = mat.u8 + (size_t)rB * K + (size_t)kw * Kp + 16 * t;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  constexpr int NC = SS / 64;          // 반복당 64열 청크 수
#if Q4D_TC_LO
  constexpr int GR = NC < 4 ? NC : 4;  // 한 번에 레지스터로 당겨 오는 청크 수
#else
  constexpr int GR = NC < 2 ? NC : 2;  // hi-only에서 레지스터 압박·스필 0 B 보장
#endif
  constexpr int GPI = NC / GR;         // 반복당 그룹 수
  const int NIT = Kp / SS;
  // 가중치는 x와 무관하므로 첫 그룹을 x 슬랩 변환(전역 지연)과 겹쳐 미리 당겨 온다. 이후에도 다음 그룹을 계산 전에 발행한다.
  uint4 wa[GR], wb[GR], na[GR], nb[GR];
#pragma unroll
  for (int c = 0; c < GR; ++c) {
    wa[c] = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
    wb[c] = wa[c];
  }
  if (active) {
#pragma unroll
    for (int c = 0; c < GR; ++c) {
      wa[c] = __ldg(reinterpret_cast<const uint4*>(pA + c * 64));
      wb[c] = __ldg(reinterpret_cast<const uint4*>(pB + c * 64));
    }
  }
  for (int it = 0; it < NIT; ++it) {
    __syncthreads();
    // x 슬랩(8토큰 × 1024열 = KW개 부분 범위 × SS열) → hi/lo f16 smem. 열 cl = kk·SS + j ↔ 전역 열 kk·Kp + it·SS + j.
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int f = tid + i * 128;  // float4 인덱스 0..2047
      const int token = f >> 8, cl = (f & 255) * 4;
      const int kk = cl / SS, j = cl % SS;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (token < M) v = __ldg(reinterpret_cast<const float4*>(P.x + (size_t)token * K + (size_t)kk * Kp + it * SS + j));
      const __half2 h01 = __floats2half2_rn(v.x, v.y), h23 = __floats2half2_rn(v.z, v.w);
      *reinterpret_cast<uint2*>(&xh[token][cl]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
#if Q4D_TC_LO
      const float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
      const __half2 l01 = __floats2half2_rn(v.x - f01.x, v.y - f01.y), l23 = __floats2half2_rn(v.z - f23.x, v.w - f23.y);
      *reinterpret_cast<uint2*>(&xl[token][cl]) = make_uint2(*reinterpret_cast<const uint32_t*>(&l01), *reinterpret_cast<const uint32_t*>(&l23));
#endif
    }
    __syncthreads();
#pragma unroll
    for (int gs = 0; gs < GPI; ++gs) {
      // 다음 그룹(같은 반복의 다음 그룹 또는 다음 반복의 첫 그룹) 선발행
#pragma unroll
      for (int c = 0; c < GR; ++c) {
        na[c] = wa[c];
        nb[c] = wb[c];
      }
      const int gi = it * GPI + gs;
      if (active && gi + 1 < NIT * GPI) {
        const int nit = (gi + 1) / GPI, ngs = (gi + 1) % GPI;
#pragma unroll
        for (int c = 0; c < GR; ++c) {
          na[c] = __ldg(reinterpret_cast<const uint4*>(pA + (size_t)nit * SS + (ngs * GR + c) * 64));
          nb[c] = __ldg(reinterpret_cast<const uint4*>(pB + (size_t)nit * SS + (ngs * GR + c) * 64));
        }
      }
      if (active) {
#pragma unroll
        for (int c = 0; c < GR; ++c) {
          const uint32_t wav[4] = {wa[c].x, wa[c].y, wa[c].z, wa[c].w};
          const uint32_t wbv[4] = {wb[c].x, wb[c].y, wb[c].z, wb[c].w};
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const int col = kw * SS + (gs * GR + c) * 64 + 16 * t + 4 * s;
            const uint2 bh = *reinterpret_cast<const uint2*>(&xh[g][col]);
            const uint32_t a0 = q4d_u8x2_f16(wav[s], 0x5140u), a1 = q4d_u8x2_f16(wbv[s], 0x5140u);
            const uint32_t a2 = q4d_u8x2_f16(wav[s], 0x5342u), a3 = q4d_u8x2_f16(wbv[s], 0x5342u);
            q4d_mma(acc, a0, a1, a2, a3, bh.x, bh.y);
#if Q4D_TC_LO
            const uint2 bl = *reinterpret_cast<const uint2*>(&xl[g][col]);
            q4d_mma(acc, a0, a1, a2, a3, bl.x, bl.y);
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
  // K 분할 워프 합산 후 출력. 타일 t 내 C: (행 g: 토큰 2t,2t+1 = c0,c1), (행 g+8: c2,c3)
  if (KW > 1) {
    __syncthreads();
    if (kw > 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) red[warp][lane][i] = acc[i];
    }
    __syncthreads();
    if (kw == 0) {
#pragma unroll
      for (int w = 1; w < KW; ++w) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] += red[warp + w][lane][i];
      }
    }
  }
  if (active && kw == 0) {
    const int ra = row0 + g, rb = row0 + g + 8;
    const float sa = __half2float(__ldg(mat.s + ra)), sb = __half2float(__ldg(mat.s + rb));
    const int n0 = 2 * t, n1 = 2 * t + 1;
    if constexpr (FUSE_KG) {
      const float uA = __ldg(kg_u + ra), uB = __ldg(kg_u + rb);
      if (n0 < M) {
        const float vh0 = __ldg(kg_vh + n0);
        mat.y[(size_t)n0 * N + ra] = fmaf(vh0, uA, acc[0] * sa);
        mat.y[(size_t)n0 * N + rb] = fmaf(vh0, uB, acc[2] * sb);
      }
      if (n1 < M) {
        const float vh1 = __ldg(kg_vh + n1);
        mat.y[(size_t)n1 * N + ra] = fmaf(vh1, uA, acc[1] * sa);
        mat.y[(size_t)n1 * N + rb] = fmaf(vh1, uB, acc[3] * sb);
      }
    } else {
      if (n0 < M) {
        mat.y[(size_t)n0 * N + ra] = acc[0] * sa;
        mat.y[(size_t)n0 * N + rb] = acc[2] * sb;
      }
      if (n1 < M) {
        mat.y[(size_t)n1 * N + ra] = acc[1] * sa;
        mat.y[(size_t)n1 * N + rb] = acc[3] * sb;
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(128) qwen4_dflash2_gemv_tc_kw1(const __grid_constant__ Q4DMats P) {
  q4d_gemv_tc_body<1>(P);
}
extern "C" __global__ void __launch_bounds__(128)
qwen4_dflash2_gemv_tc_kw1_kg(const __grid_constant__ Q4DMats P, const float* __restrict__ kg_vh,
                             const float* __restrict__ kg_u) {
  q4d_gemv_tc_body<1, true>(P, kg_vh, kg_u);
}
extern "C" __global__ void __launch_bounds__(128) qwen4_dflash2_gemv_tc_kw2(const __grid_constant__ Q4DMats P) {
  q4d_gemv_tc_body<2>(P);
}
extern "C" __global__ void __launch_bounds__(128) qwen4_dflash2_gemv_tc_kw4(const __grid_constant__ Q4DMats P) {
  q4d_gemv_tc_body<4>(P);
}

// ───────────────────────────── Phase B: Best-First 16노드 확률-최적 트리 생성 ─────────────────────────────
// `draft_run`이 이미 계산한 `cval[7][16]`, `cidx[7][16]`, `hp[7][256]` + `pred/succ` 코드북으로
// 추가 드래프트 호출 0회(0.00 ms)에 16노드 Best-First 트리를 구축한다(Basalt DDTree 원리, edge_scale=0.6).
// 출력 `out_tree[64]`: [0..16)=tok, [16..32)=parent(-1 for root), [32..48)=depth(0..7), [48..64)=anc_mask(u32).
// grid = 1, block = 512 (16워프: 워프 k가 후보 k의 pred·hp·succ 전이 내적을 병렬 계산).
extern "C" __global__ void __launch_bounds__(512)
qwen4_dflash2_build_tree16_f32(const float* __restrict__ cval, const int* __restrict__ cidx,
                               const float* __restrict__ hp, const uint16_t* __restrict__ pred,
                               const uint16_t* __restrict__ succ, const int* __restrict__ meta,
                               float edge_scale, int* __restrict__ out_tree) {
  __shared__ float s_sc[Q4D_TOPK];
  __shared__ int s_tok[16], s_par[16], s_dep[16];
  __shared__ unsigned int s_anc[16];
  __shared__ float s_lp[16];
  __shared__ int p_par[128], p_tok[128], p_dep[128];
  __shared__ float p_lp[128];
  __shared__ int s_pcnt, s_cur_tok, s_cur_dep;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    s_tok[0] = meta[3];
    s_par[0] = -1;
    s_dep[0] = 0;
    s_anc[0] = 1u;
    s_lp[0] = 0.0f;
    s_pcnt = 0;
    s_cur_tok = meta[3];
    s_cur_dep = 0;
  }
  __syncthreads();
  for (int step = 0; step < 16; ++step) {
    if (step > 0) {
      if (tid == 0) {
        int best = -1;
        float blp = -INFINITY;
        const int n = s_pcnt;
        for (int i = 0; i < n; ++i) {
          if (p_lp[i] > blp) {
            blp = p_lp[i];
            best = i;
          }
        }
        if (best >= 0) {
          const int par = p_par[best];
          const int tok = p_tok[best];
          const int dep = p_dep[best];
          s_tok[step] = tok;
          s_par[step] = par;
          s_dep[step] = dep;
          s_anc[step] = s_anc[par] | (1u << step);
          s_lp[step] = blp;
          p_lp[best] = -INFINITY;
          s_cur_tok = tok;
          s_cur_dep = dep;
        } else {
          // 폴백: 풀 고갈 시 루트 1등 후보 반복(실제 자연어에서는 발생하지 않음)
          s_tok[step] = cidx[0];
          s_par[step] = 0;
          s_dep[step] = 1;
          s_anc[step] = 1u | (1u << step);
          s_lp[step] = -100.0f;
          s_cur_tok = s_tok[step];
          s_cur_dep = 7;
        }
      }
      __syncthreads();
    }
    if (step == 15) break;
    const int dep = s_cur_dep;
    if (dep >= 7) continue;
    const int prev = s_cur_tok;
    const int cand = cidx[dep * Q4D_TOPK + warp];
    const uint16_t* pr = pred + (size_t)prev * Q4D_RANK;
    const uint16_t* sr = succ + (size_t)cand * Q4D_RANK;
    float v = 0.f;
    for (int i = lane; i < Q4D_RANK; i += 32) {
      const float ph = __fmul_rn(q4c_bf16(pr, i), hp[dep * Q4D_RANK + i]);
      v = __fmaf_rn(ph, q4c_bf16(sr, i), v);
    }
    v = q4c_warp_sum(v);
    if (lane == 0) s_sc[warp] = (cval[dep * Q4D_TOPK + warp] + v) * edge_scale;
    __syncthreads();
    if (tid == 0) {
      float mx = s_sc[0];
      for (int k = 1; k < Q4D_TOPK; ++k) mx = fmaxf(mx, s_sc[k]);
      float sum = 0.f;
      for (int k = 0; k < Q4D_TOPK; ++k) sum += expf(s_sc[k] - mx);
      const float lse = mx + logf(fmaxf(sum, 1e-30f));
      const float base_lp = s_lp[step];
      const int k_exp = (dep == 0) ? 6 : 4;
      unsigned int used = 0u;
      for (int r = 0; r < k_exp; ++r) {
        int bk = -1;
        float bs = -INFINITY;
        for (int k = 0; k < Q4D_TOPK; ++k) {
          if (!((used >> k) & 1u) && s_sc[k] > bs) {
            bs = s_sc[k];
            bk = k;
          }
        }
        if (bk < 0) break;
        used |= (1u << bk);
        const float lp = bs - lse;
        if (r > 0 && lp < -8.0f) break;  // 확률 < 3e-4 가지치기
        const int idx = s_pcnt;
        if (idx < 128) {
          p_par[idx] = step;
          p_tok[idx] = cidx[dep * Q4D_TOPK + bk];
          p_dep[idx] = dep + 1;
          p_lp[idx] = base_lp + lp;
          s_pcnt = idx + 1;
        }
      }
    }
    __syncthreads();
  }
  if (tid < 16) {
    out_tree[tid] = s_tok[tid];
    out_tree[16 + tid] = s_par[tid];
    out_tree[32 + tid] = s_dep[tid];
    out_tree[48 + tid] = (int)s_anc[tid];
  }
}
