// Qwen4 QSA(Query-Sparse Attention) ?몃뜳??而ㅻ꼸(sm_86). Full-Attn 10痢듭뿉??`n_kv > 2051`???뚮쭔 ?쒖꽦.
// Muse-Glimmer 而ㅻ꼸쨌`qwen4_layers_sm86.cu`? 遺꾨━??蹂꾨룄 cubin(`qwen4_qsa_sm86`).
//
// ?섏떇(CPU 李몄“ `qwen4_forward_ref.rs::qwen4_full_attn_step`? ?숈씪):
//   idx_proj = index_qk_proj[(4+1)*128, 2048] 쨌 x      (BF16 exact, ?몄텧痢?GEMV)
//   q_idx[h] = RoPE64(RMSNorm_(1+w)(idx_proj[h*128..]), pos)         h = 0..3
//   idx_k[pos] = idx_proj[512..640]  (?먯떆 ?? 痢듬퀎 [ctx][128] f32 ???
//   釉붾줉 b(= ?곗냽 4?좏겙) ?? mean(idx_k[4b..4b+3]) ??RMSNorm_(1+w) ??RoPE64(쨌, 4b)   (4踰덉㎏ ?좏겙???꾩갑?섎뒗 ?쒓컙 ?꾩꽦)
//   score[b] = 誇_h relu(q_idx[h]쨌blk_k[b]) / ??28,   b < nvis = (pos+1)/4
//   ?좏깮 = ?먯닔 ?곸쐞 512釉붾줉(?숈젏? ??? ?몃뜳???곗꽑) + 遺덉셿??瑗щ━ ?좏겙(nvis*4 .. pos)
//   ?댄뀗??= ?좏깮 ?좏겙(??2048+3媛?留?softmax(qk/16)v 쨌 sigmoid(gate)
// n_kv ??2051?대㈃ 紐⑤뱺 而ㅻ꼸??利됱떆 諛섑솚?섍퀬 ?댄뀗??而ㅻ꼸??dense濡??숈옉??湲곗〈 寃쎈줈? 鍮꾪듃 ?⑥쐞濡?媛숇떎.
// 紐⑤뱺 而ㅻ꼸? ?붾컮?댁뒪 硫뷀?(`meta[0] = pos`, ??m = pos+m)留??쎈뒗????CUDA Graph 罹≪쿂 ?덉쟾.

#include <cuda_fp16.h>
#include <stdint.h>
#include "qwen4_common.cuh"

#define Q4Q_EPS 1e-6f
#define Q4Q_DENSE_MAX 2051
#define Q4Q_TOPK 512
// ?먯떆 ?몃뜳???ㅻ뒗 吏곸쟾 4?좏겙 釉붾줉 ?됯퇏(pos & 3 == 3)?먮쭔 ?곕?濡?8192??留곸쑝濡?異⑸텇?섎떎(M??096 泥?겕?먯꽌??寃뱀묠 0, 鍮꾪듃 ?숈씪).
#define Q4Q_IKC_RING 8192
#define Q4Q_IKC_MASK 8191

// neox half-split 遺遺?RoPE(??64李⑥썝, 罐=1e7), fp64 媛곷룄(`qwen4_layers_sm86.cu::q4l_rope64`? ?숈씪 ?섏떇).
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

// ?몃뜳??q 4?ㅻ뱶(RMSNorm+RoPE) ??qidx[row][4][128], ?먯떆 ????idxk[pos][128]. grid = (5, M), block = 128.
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

// 4踰덉㎏ ?좏겙(pos & 3 == 3)???꾩갑???됱뿉?쒕쭔 釉붾줉 b = pos>>2???ㅻ? ?꾩꽦?쒕떎(FP16 ??? 256K?먯꽌 320??60 MB, ???룺 2횞). grid = M, block = 128.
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

// 釉붾줉 ?먯닔(FP16 blkk). CTA ?섎굹 = 釉붾줉 64媛쒖뵫 ?ㅽ듃?쇱씠??512K?먯꽌??grid.x??28濡?鍮?CTA ?ㅻ쾭?ㅻ뱶 李⑤떒).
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
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);  // ?ㅻ쫫李⑥닚 ?⑥“ 蹂??
}

// 釉붾줉(1024?ㅻ젅?? 諛고? prefix ?? `sm`? 32 int. 寃곌낵??寃곗젙?곸씠???뚰봽 shuffle ?ㅼ틪 + ?뚰봽 ?⑷퀎 ?ㅼ틪).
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
  __syncthreads();  // sm ?ъ궗??蹂댄샇
  return r;
}

// 荑쇰━ ?됰쭏???먯닔 ?곸쐞 512釉붾줉???몃뜳?ㅻ? **?ㅻ쫫李⑥닚**?쇰줈 sel[row][512]???대떎(?숈젏? ??? ?몃뜳???곗꽑: 李몄“ ?뺣젹怨?媛숈? 吏묓빀).
// 8鍮꾪듃 radix select 4?⑥뒪濡?K踰덉㎏ ??T瑜?援ы븯怨? T 珥덇낵???꾨?, T? 媛숈? 寃껋? ?욎뿉?쒕???r媛쒕? 痍⑦븳??
// 異쒕젰 ?쒖꽌媛 寃곗젙???몃뜳???ㅻ쫫李⑥닚)?대씪 ?댄뀗???⑹궛 ?쒖꽌媛 ?ㅽ뻾쨌寃쎈줈(AR/李?? 臾닿??섎떎. grid = M, block = 1024.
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
  const int r = s_krem;  // T? 媛숈? ??以?痍⑦븷 媛쒖닔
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

// ?뚯닔媛 ?꾨땶 FP16 ?먯닔(`uint16_t`, 遺??0?대㈃ ?⑥“ 利앷?)??2?⑥뒪 radix select.
// 4?⑥뒪횞4B ??2?⑥뒪횞2B濡?256K ?좏깮 ?몃옒??3諛?媛먯냼, ?숈젏 ??? ?몃뜳???곗꽑쨌?ㅻ쫫李⑥닚 寃곗젙??異쒕젰 ?숈씪. grid = M, block = 1024.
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
  // stride媛 ??섏씪 ???덉쑝誘濡????쒖옉 二쇱냼??16B ?뺣젹 ?щ????곕씪 8횞u16 踰≫꽣 濡쒕뱶 遺꾧린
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
  // 2???ㅼ틪 ?듯빀: ?ㅼ틪 1?먯꽌 gtc쨌eqc ?숈떆 吏묎퀎 ???쒖옉 ?곌린 ?꾩튂 w = gt_pre + min(eq_pre, r)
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

// QSA/dense 寃몄슜 ?붿퐫???댄뀗??FP16 KV). ?ㅻ뱶 h 횞 荑쇰━ ??m 釉붾줉 1媛? ?뚰봽 8媛쒓? ???щ’???섎닠 留〓뒗 online-softmax.
// n_kv ??2051: ?щ’ = ?좏겙(dense, 湲곗〈 `qwen4_attn_decode_gate_f32` kv_mode 1怨?媛숈? 諛⑸Ц ?쒖꽌쨌?곗궛).
// 洹??? ?щ’ j < 2048 ???좏깮 釉붾줉 sel[j/4]???좏겙 4媛? j ??2048 ??遺덉셿??瑗щ━ ?좏겙.
// out[m][h*256 + d] = softmax(q쨌k/16)쨌v 쨌 sigmoid(gate). grid = (16, M), block = 256.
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

// ????????????????????????????? Q4 怨좎냽 GQA-8Q 怨듭쑀 KV + Split-KV ?댄뀗???????????????????????????????
// 湲곗〈 `qwen4_attn_qsa_gate*_f32`??Q?ㅻ뱶 16媛쒕쭏???곕줈 KV瑜??쎌뼱 8Q:1KV GQA?먯꽌 KV瑜?8諛?以묐났 濡쒕뱶?덈떎.
// ??而ㅻ꼸? 釉붾줉 1媛쒓? (KV?ㅻ뱶 kh, ??row, split sp)瑜?留≪븘 8?뚰봽媛 4?좏겙??K/V瑜?SMEM(8 KiB)??1?뚮쭔 ?묐젰 濡쒕뱶?섍퀬
// 8媛?Q?ㅻ뱶(?뚰봽 0..7)媛 ?숈떆??怨듭쑀 ?뚮퉬?쒕떎(KV ?쎄린??8횞 媛먯냼 + 82 SM ?媛??.
#define Q4Q_SPLIT 8

extern "C" __global__ void __launch_bounds__(256)
qwen4_attn_qsa_gqa_i8_part(const float* __restrict__ q_in, const int8_t* __restrict__ kq,
                           const float* __restrict__ ks, const int8_t* __restrict__ vq,
                           const float* __restrict__ vs, const int* __restrict__ meta,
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
      const float sc = __ldg((load_v ? vs : ks) + tk_h * 8 + (lane >> 2));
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

// Q4 GQA Split-KV 蹂묓빀 + sigmoid(gate). grid = (16, M), block = 256.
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

// QSA/dense 寃몄슜 ?붿퐫???댄뀗??32李⑥썝 洹몃９蹂?absmax INT8 KV).
// n_kv ??2051?대㈃ `qwen4_attn_decode_gate_f32`(kv_mode 0)怨??숈씪??諛⑸Ц ?쒖꽌쨌?섏떇. grid = (16, M), block = 256.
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
