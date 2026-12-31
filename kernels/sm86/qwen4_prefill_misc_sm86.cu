// `qwen4_prefill_misc_sm86` — Qwen4 프리필 어텐션·QSA·HC·회전·양자화·유틸.
// qwen4_prefill_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 qwen4_prefill_common.cuh.
// 호스트는 `cubin_registry::SPLIT_GROUPS`로 `qwen4_prefill_sm86` 그룹의 모듈 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "qwen4_prefill_common.cuh"

// ───────────────────────────── 활성 변환 / 보조 ─────────────────────────────

// f32 [M][K] → f16 [M][K] + 행 합(f16 반올림 값 기준, 고정 순서). grid = M, block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_cvt_f16(const float* __restrict__ x, uint16_t* __restrict__ xh, uint16_t* __restrict__ xl, float* __restrict__ sumx, int K) {
  __shared__ float red[8];
  const size_t row = blockIdx.x;
  x += row * K;
  xh += row * K;
  if (xl != nullptr) xl += row * K;
  float s = 0.f;
  for (int i = threadIdx.x * 4; i < K; i += 1024) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(x + i));
    const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    s += (fa.x + fa.y) + (fb.x + fb.y);
    if (xl != nullptr) {  // 잔차 f16(hi+lo ≈ 22비트): Σx에도 lo를 더한다
      const __half2 la = __floats2half2_rn(v.x - fa.x, v.y - fa.y), lb = __floats2half2_rn(v.z - fb.x, v.w - fb.y);
      const float2 fla = __half22float2(la), flb = __half22float2(lb);
      s += (fla.x + fla.y) + (flb.x + flb.y);
      uint2 lo;
      lo.x = *reinterpret_cast<const uint32_t*>(&la);
      lo.y = *reinterpret_cast<const uint32_t*>(&lb);
      *reinterpret_cast<uint2*>(xl + i) = lo;
    }
    uint2 o;
    o.x = *reinterpret_cast<const uint32_t*>(&a);
    o.y = *reinterpret_cast<const uint32_t*>(&b);
    *reinterpret_cast<uint2*>(xh + i) = o;
  }
  s = q4c_block_sum<256>(s, red);
  if (threadIdx.x == 0 && sumx != nullptr) sumx[row] = s;
}

// h[i] = f16(silu(g[i])·u[i]). 1차원.
extern "C" __global__ void __launch_bounds__(256)
pf_swiglu_f16(const float* __restrict__ g, const float* __restrict__ u, uint16_t* __restrict__ h,
              uint16_t* __restrict__ hl, int n) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) {
    const float f = q4c_silu(g[i]) * u[i];
    const __half v = __float2half(f);
    h[i] = *reinterpret_cast<const uint16_t*>(&v);
    if (hl != nullptr) {
      const __half l = __float2half(f - __half2float(v));
      hl[i] = *reinterpret_cast<const uint16_t*>(&l);
    }
  }
}

extern "C" __global__ void __launch_bounds__(256)
pf_zero_i32(int* __restrict__ p, int n) {
  for (int i = threadIdx.x; i < n; i += 256) p[i] = 0;
}

extern "C" __global__ void __launch_bounds__(256)
pf_copy_f32(const float* __restrict__ src, float* __restrict__ dst, int n) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) dst[i] = src[i];
}

// ───────────────────────────── HC 정규화+RHT 직접 f16 출력 융합 ─────────────────────────────
// `qwen4_hc_norm_rht_f32`와 같은 계산이지만 회전 결과 xr을 f32 버퍼에 쓰고 다시 pf_cvt_f16으로 읽는 왕복을 없애고
// xh(±lo)·sumx를 여기서 직접 기록한다. xr_out != null 이면 디버그용 f32 출력도 함께 쓴다.
// I8 = true: xh_out 자리에 s8(교차 배치) [M][8192], sx_out에 토큰 스케일, sumx_out에 Σq(INT8 경로, xl 무시).
template <bool I8>
__device__ __forceinline__ void pf_hc_norm_rht_body(float* __restrict__ res, const float* __restrict__ pend_blk, const float* __restrict__ pend_inj,
                   const uint32_t* __restrict__ pend_osign, const uint16_t* __restrict__ hc_norm,
                   const uint16_t* __restrict__ inj_w, const uint32_t* __restrict__ sign_bits,
                   float* __restrict__ xn_out, uint16_t* __restrict__ xh_out, uint16_t* __restrict__ xl_out,
                   float* __restrict__ sumx_out, float* __restrict__ xr_out, float* __restrict__ inj_out,
                   float* __restrict__ sx_out, float* __restrict__ inv_out) {
  __shared__ float sm[8192];
  __shared__ float sblk[2048];
  __shared__ float red[32 * 4];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = t >> 8;
  const int e0 = t * 8;
  const size_t r = blockIdx.y;
  res += r * 8192;
  if (xn_out != nullptr) xn_out += r * 8192;
  int8_t* xq_out = reinterpret_cast<int8_t*>(xh_out) + r * 8192;
  xh_out += r * 8192;
  if (xl_out != nullptr) xl_out += r * 8192;
  if (xr_out != nullptr) xr_out += r * 8192;
  if (pend_blk != nullptr) { pend_blk += r * 2048; pend_inj += r * 4; }
  if (inj_out != nullptr) inj_out += r * 4;
  if (pend_blk != nullptr && warp < 16) {
    float4 v = q4c_ld4(pend_blk + warp * 128 + lane * 4);
    v = q4c_h128_out(v, pend_osign, warp * 128, lane);
    *reinterpret_cast<float4*>(&sblk[warp * 128 + lane * 4]) = v;
  }
  float x[8];
  q4c_ld8(res + e0, x);
  if (pend_blk != nullptr) {
    __syncthreads();
    const float w = 2.0f * q4c_sigmoid(pend_inj[g] / 4.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] += sblk[(e0 & 2047) + i] * w;
    q4c_st8(res + e0, x);
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
  ss = q4c_warp_sum(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  float gs = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) gs += red[g * 8 + w];
  const float inv = 1.0f / sqrtf(gs / 2048.0f + PF_EPS);
  float gm[8];
  q4c_ldbf8(hc_norm + e0, gm);
  float xn[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) xn[i] = x[i] * inv * (1.0f + gm[i]);
  if (xn_out != nullptr) q4c_st8(xn_out + e0, xn);
  if (inv_out != nullptr && (t & 255) == 0) inv_out[r * 4 + g] = inv;
  if (inj_w != nullptr) {
    float p[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float wv[8];
      q4c_ldbf8(inj_w + (size_t)s * 8192 + e0, wv);
      float a = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) a = fmaf(wv[i], xn[i], a);
      p[s] = q4c_warp_sum(a);
    }
    __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (int s = 0; s < 4; ++s) red[s * 32 + warp] = p[s];
    }
    __syncthreads();
    if (t < 4) {
      float a = 0.f;
      for (int w = 0; w < 32; ++w) a += red[t * 32 + w];
      inj_out[t] = a;
    }
  }
  if (sign_bits != nullptr) {
    q4c_sign_in8(xn, sign_bits, e0);
    q4c_wht256(xn, lane);
    q4c_st8(sm + e0, xn);
    __syncthreads();
    if (t < 256) {
      float c[32];
#pragma unroll
      for (int m = 0; m < 32; ++m) c[m] = sm[m * 256 + t];
#pragma unroll
      for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          if (!(i & h)) {
            const float a = c[i], b = c[i + h];
            c[i] = a + b;
            c[i + h] = a - b;
          }
        }
      }
#pragma unroll
      for (int m = 0; m < 32; ++m) sm[m * 256 + t] = c[m];
    }
    __syncthreads();
    const float sc = 1.0f / sqrtf(8192.0f);
    float o[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = sm[e0 + i] * sc;
    if (xr_out != nullptr) q4c_st8(xr_out + e0, o);
    if constexpr (I8) {
      float am = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(o[i]));
      am = q4c_warp_max(am);
      __syncthreads();
      if (lane == 0) red[warp] = am;
      __syncthreads();
      am = 0.f;
#pragma unroll 8
      for (int w = 0; w < 32; ++w) am = fmaxf(am, red[w]);
      __syncthreads();
      const float inv = am > 0.f ? 127.0f / am : 0.f;
      int qi[8], qs = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) { qi[i] = __float2int_rn(o[i] * inv); qs += qi[i]; }
      const uint32_t w0 = (uint32_t)(qi[0] & 255) | ((uint32_t)(qi[1] & 255) << 8) | ((uint32_t)(qi[2] & 255) << 16) | ((uint32_t)(qi[3] & 255) << 24);
      const uint32_t w1 = (uint32_t)(qi[4] & 255) | ((uint32_t)(qi[5] & 255) << 8) | ((uint32_t)(qi[6] & 255) << 16) | ((uint32_t)(qi[7] & 255) << 24);
      *reinterpret_cast<uint32_t*>(xq_out + (e0 & ~31) + pf_i8_pos(e0 & 31)) = w0;
      *reinterpret_cast<uint32_t*>(xq_out + (e0 & ~31) + pf_i8_pos((e0 + 4) & 31)) = w1;
      const float total = q4c_block_sum<1024>((float)qs, red);
      if (t == 0) { sumx_out[r] = total; sx_out[r] = am / 127.0f; }
      return;
    }
    float s = 0.f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float xa = o[2 * p], xb = o[2 * p + 1];
      const __half2 a = __floats2half2_rn(xa, xb);
      const float2 fa = __half22float2(a);
      s += fa.x + fa.y;
      *reinterpret_cast<uint32_t*>(xh_out + e0 + 2 * p) = *reinterpret_cast<const uint32_t*>(&a);
      if (xl_out != nullptr) {
        const __half2 la = __floats2half2_rn(xa - fa.x, xb - fa.y);
        const float2 fla = __half22float2(la);
        s += fla.x + fla.y;
        *reinterpret_cast<uint32_t*>(xl_out + e0 + 2 * p) = *reinterpret_cast<const uint32_t*>(&la);
      }
    }
    const float total = q4c_block_sum<1024>(s, red);
    if (t == 0) sumx_out[r] = total;
  }
}

extern "C" __global__ void __launch_bounds__(1024)
pf_hc_norm_rht_f16(float* __restrict__ res, const float* __restrict__ pend_blk, const float* __restrict__ pend_inj,
                   const uint32_t* __restrict__ pend_osign, const uint16_t* __restrict__ hc_norm,
                   const uint16_t* __restrict__ inj_w, const uint32_t* __restrict__ sign_bits,
                   float* __restrict__ xn_out, uint16_t* __restrict__ xh_out, uint16_t* __restrict__ xl_out,
                   float* __restrict__ sumx_out, float* __restrict__ xr_out, float* __restrict__ inj_out) {
  pf_hc_norm_rht_body<false>(res, pend_blk, pend_inj, pend_osign, hc_norm, inj_w, sign_bits, xn_out, xh_out, xl_out,
                             sumx_out, xr_out, inj_out, nullptr, nullptr);
}

extern "C" __global__ void __launch_bounds__(1024)
pf_hc_norm_rht_i8(float* __restrict__ res, const float* __restrict__ pend_blk, const float* __restrict__ pend_inj,
                  const uint32_t* __restrict__ pend_osign, const uint16_t* __restrict__ hc_norm,
                  const uint16_t* __restrict__ inj_w, const uint32_t* __restrict__ sign_bits,
                  float* __restrict__ xn_out, int8_t* __restrict__ xq_out, float* __restrict__ sx_out,
                  float* __restrict__ sq_out, float* __restrict__ xr_out, float* __restrict__ inj_out,
                  float* __restrict__ inv_out) {
  // xn_out = null이면 xn을 쓰지 않고 그룹별 1/rms(inv_out [M][4])만 남긴다(pf_hc_mix_out_i8이 res에서 재계산).
  pf_hc_norm_rht_body<true>(res, pend_blk, pend_inj, pend_osign, hc_norm, inj_w, sign_bits, xn_out,
                            reinterpret_cast<uint16_t*>(xq_out), nullptr, sq_out, xr_out, inj_out, sx_out, inv_out);
}

// ───────────────────────────── QSA/dense 어텐션(GQA 공유 · 텐서코어 QKᵀ) ─────────────────────────────
// 블록 1개 = (KV 헤드 kh, 쿼리 행) → 같은 K/V를 쓰는 q 헤드 8개를 함께 처리한다(기존 커널은 q 헤드마다 K/V를 따로 읽었다).
//  · QKᵀ: mma.m16n8k16(행 = q 헤드 8개 + 영 패딩 8개, 열 = 키 8개). q는 hi/lo f16 두 번(22비트)으로 정밀 유지, K는 f16 정확.
//  · 키 32개 청크마다 소프트맥스(online, 헤드당 16스레드) → P를 smem에 두고, PV는 스레드가 차원 2개씩 맡아 f32 FMA(정밀 손실 없음).
//  · 슬롯 j → 토큰: n_kv ≤ 2051 dense(j), 그 외 j < 2048은 선택 블록 sel[j>>2]*4+(j&3), 이후는 불완전 꼬리(기존 `qwen4_attn_qsa_gate_f32`와 동일).
// out[row][(kh*8+h)*256 + d] = softmax(q·k/16)·v · sigmoid(gate). grid = (2, M), block = 128.
extern "C" __global__ void __launch_bounds__(128)
pf_attn_tc(const float* __restrict__ q_in, const float* __restrict__ g_in, const __half* __restrict__ kq,
           const __half* __restrict__ vq, const int* __restrict__ meta, const int* __restrict__ sel,
           float* __restrict__ out) {
  __shared__ float sS[8][32];
  __shared__ __align__(16) float sP[32][8];
  __shared__ float sAl[8], sL[8];
  __shared__ int sTk[32];
  const int kh = blockIdx.x, row = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int p = meta[0] + row;
  const int n_kv = p + 1;
  const bool sparse = n_kv > 2051;
  const int nb4 = ((p + 1) >> 2) << 2;
  const int nk = sparse ? (2048 + (n_kv - nb4)) : n_kv;
  q_in += (size_t)row * 4096 + (size_t)(kh * 8) * 256;
  g_in += (size_t)row * 4096 + (size_t)(kh * 8) * 256;
  out += (size_t)row * 4096 + (size_t)(kh * 8) * 256;
  sel += (size_t)row * 512;
  // Q 프래그먼트(행 g = 헤드 kh*8+g, 차원 16s+4t..+3): A = {a0 = (4t,4t+1), a2 = (4t+2,4t+3)}, a1=a3=0(패딩 행).
  uint32_t qh0[16], qh2[16], ql0[16], ql2[16];
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(q_in + g * 256 + s * 16 + 4 * t));
    const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    const __half2 la = __floats2half2_rn(v.x - fa.x, v.y - fa.y), lb = __floats2half2_rn(v.z - fb.x, v.w - fb.y);
    qh0[s] = *reinterpret_cast<const uint32_t*>(&a);
    qh2[s] = *reinterpret_cast<const uint32_t*>(&b);
    ql0[s] = *reinterpret_cast<const uint32_t*>(&la);
    ql2[s] = *reinterpret_cast<const uint32_t*>(&lb);
  }
  float acc[8][2];
#pragma unroll
  for (int h = 0; h < 8; ++h) { acc[h][0] = 0.f; acc[h][1] = 0.f; }
  float m_run = -1e30f, lsum = 0.f;
  const int hh = tid >> 4, kk = tid & 15;  // 소프트맥스 담당: 헤드 hh, 키 kk / kk+16
  for (int c0 = 0; c0 < nk; c0 += 32) {
    if (tid < 32) {
      const int j = c0 + tid;
      int tk = 0;
      if (j < nk) tk = sparse ? ((j < 2048) ? (__ldg(sel + (j >> 2)) << 2) + (j & 3) : nb4 + (j - 2048)) : j;
      sTk[tid] = tk;
    }
    __syncthreads();
    {  // QKᵀ: 워프 w가 키 8개 타일
      float sc[4] = {0.f, 0.f, 0.f, 0.f};
      const __half* kr = kq + ((size_t)sTk[warp * 8 + g] * 2 + kh) * 256 + 4 * t;
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        const uint2 b = __ldg(reinterpret_cast<const uint2*>(kr + s * 16));
        pf_mma16(sc, qh0[s], 0u, qh2[s], 0u, b.x, b.y);
        pf_mma16(sc, ql0[s], 0u, ql2[s], 0u, b.x, b.y);
      }
      const int k0 = warp * 8 + 2 * t;
      sS[g][k0] = (c0 + k0 < nk) ? sc[0] * 0.0625f : -INFINITY;
      sS[g][k0 + 1] = (c0 + k0 + 1 < nk) ? sc[1] * 0.0625f : -INFINITY;
    }
    __syncthreads();
    {  // online softmax(헤드 hh, 16스레드)
      const float s0 = sS[hh][kk], s1 = sS[hh][kk + 16];
      float mx = fmaxf(s0, s1);
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      const float m_new = fmaxf(m_run, mx);
      const float al = expf(m_run - m_new);
      const float p0 = expf(s0 - m_new), p1 = expf(s1 - m_new);
      lsum = lsum * al + p0 + p1;
      m_run = m_new;
      sP[kk][hh] = p0;
      sP[kk + 16][hh] = p1;
      if (kk == 0) sAl[hh] = al;
    }
    __syncthreads();
    {  // PV: 스레드 = 차원 2개
#pragma unroll
      for (int h = 0; h < 8; ++h) { const float a = sAl[h]; acc[h][0] *= a; acc[h][1] *= a; }
      const int nvalid = min(32, nk - c0);
      for (int k = 0; k < nvalid; ++k) {
        const __half2 v2 = __ldg(reinterpret_cast<const __half2*>(vq + ((size_t)sTk[k] * 2 + kh) * 256 + 2 * tid));
        const float2 vf = __half22float2(v2);
        const float4 pa = *reinterpret_cast<const float4*>(&sP[k][0]);
        const float4 pb = *reinterpret_cast<const float4*>(&sP[k][4]);
        acc[0][0] = fmaf(pa.x, vf.x, acc[0][0]); acc[0][1] = fmaf(pa.x, vf.y, acc[0][1]);
        acc[1][0] = fmaf(pa.y, vf.x, acc[1][0]); acc[1][1] = fmaf(pa.y, vf.y, acc[1][1]);
        acc[2][0] = fmaf(pa.z, vf.x, acc[2][0]); acc[2][1] = fmaf(pa.z, vf.y, acc[2][1]);
        acc[3][0] = fmaf(pa.w, vf.x, acc[3][0]); acc[3][1] = fmaf(pa.w, vf.y, acc[3][1]);
        acc[4][0] = fmaf(pb.x, vf.x, acc[4][0]); acc[4][1] = fmaf(pb.x, vf.y, acc[4][1]);
        acc[5][0] = fmaf(pb.y, vf.x, acc[5][0]); acc[5][1] = fmaf(pb.y, vf.y, acc[5][1]);
        acc[6][0] = fmaf(pb.z, vf.x, acc[6][0]); acc[6][1] = fmaf(pb.z, vf.y, acc[6][1]);
        acc[7][0] = fmaf(pb.w, vf.x, acc[7][0]); acc[7][1] = fmaf(pb.w, vf.y, acc[7][1]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int o = 1; o < 16; o <<= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
  if (kk == 0) sL[hh] = lsum;
  __syncthreads();
#pragma unroll
  for (int h = 0; h < 8; ++h) {
    const float inv = 1.0f / sL[h];
    const int d = 2 * tid;
    out[h * 256 + d] = acc[h][0] * inv * q4c_sigmoid(g_in[h * 256 + d]);
    out[h * 256 + d + 1] = acc[h][1] * inv * q4c_sigmoid(g_in[h * 256 + d + 1]);
  }
}

// ───────────────────────────── QSA 블록 점수(쿼리 16개 타일 · 텐서코어) ─────────────────────────────
// Q2 Step 2C-2: 고속 QSA 점수 커널(FP16 blkk + 256쿼리/CTA + 단일 FP16 mma + FP16 점수 출력).
// 1 CTA가 blkk 64블록을 레지스터에 단 1회 로드하고 32쿼리씩 8패스(총 256쿼리)를 처리해 blkk 대역폭 32× 절감.
// 정적 SMEM = 128행 × 136 halves = 34 KB (< 48 KB). grid = (ceil(nvis_max/64), ceil(rows/256)), block = 128.
#define PF_QS16 136

extern "C" __global__ void __launch_bounds__(128, 2)
pf_qsa_score_tc_f16(const float* __restrict__ qidx, const __half* __restrict__ blkk, const int* __restrict__ meta,
                    uint16_t* __restrict__ scores, int stride, int rows) {
  __shared__ __align__(16) uint16_t sQh[128 * PF_QS16];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int q0 = blockIdx.y * 256, base = blockIdx.x * 64;
  const int qrem = rows - q0;
  if (qrem <= 0) return;
  const int pbase = meta[0] + q0;
  const int plast = pbase + min(255, qrem - 1);
  if (plast + 1 <= 2051) return;
  const int nvis_max = (plast + 1) >> 2;
  if (base >= nvis_max) return;
  // blkk 64블록(워프당 16블록 = 2×8) 단 1회 FP16 직로드(변환 0, 레지스터 32개)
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
  const float scale = 1.0f / sqrtf(128.0f);
#pragma unroll 1
  for (int qp = 0; qp < 8; ++qp) {
    const int qbase = q0 + qp * 32;
    if (qbase >= rows) break;
    const int qcnt = min(32, rows - qbase);
    // 32쿼리 × 4헤드 = 128행 × 128차원 적재(4096 float4 / 128스레드 = 32회)
#pragma unroll 4
    for (int i = 0; i < 32; ++i) {
      const int idx = tid + 128 * i, r = idx >> 5, c4 = idx & 31;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if ((r >> 2) < qcnt) v = __ldg(reinterpret_cast<const float4*>(qidx + (size_t)qbase * 512 + (size_t)r * 128 + c4 * 4));
      const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
      *reinterpret_cast<uint2*>(&sQh[r * PF_QS16 + c4 * 4]) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
    }
    __syncthreads();
    const int nmt = (qcnt + 3) >> 2;
#pragma unroll 1
    for (int mt = 0; mt < nmt; ++mt) {
      float C[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const uint2 h0 = *reinterpret_cast<const uint2*>(&sQh[(16 * mt + g) * PF_QS16 + k * 16 + 4 * t]);
        const uint2 h8 = *reinterpret_cast<const uint2*>(&sQh[(16 * mt + g + 8) * PF_QS16 + k * 16 + 4 * t]);
        pf_mma16(C[0], h0.x, h8.x, h0.y, h8.y, bh[0][k][0], bh[0][k][1]);
        pf_mma16(C[1], h0.x, h8.x, h0.y, h8.y, bh[1][k][0], bh[1][k][1]);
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
            if (qi < qcnt) {
              const int nvis = (meta[0] + qbase + qi + 1) >> 2;
              uint16_t* sp = scores + (size_t)(qbase + qi) * stride;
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
    __syncthreads();
  }
}

// score[q][b] = Σ_h relu(q_idx[q][h]·blk_k[b]) / √128 (h = 0..3). 기존 커널은 쿼리마다 블록 키 전체(256K에서 32 MiB)를 다시 읽었다.
// CTA = 쿼리 16개 × 블록 64개. A = (쿼리 4개 × 헤드 4 = 16행) 4타일, B = 블록 키 8개/타일. hi/lo f16 3회 mma(hh, hl, lh)로 ~22비트 정밀.
// 헤드 합산은 레인 xor 4, 8. 가시 블록(b < (p+1)>>2)만 기록. grid = (ceil(max_blocks/64), ceil(rows/16)), block = 128.
#define PF_QS 144  // smem 행 길이(halves)

extern "C" __global__ void __launch_bounds__(128)
pf_qsa_score_tc(const float* __restrict__ qidx, const __half* __restrict__ blkk, const int* __restrict__ meta,
                float* __restrict__ scores, int stride, int rows) {
  __shared__ __align__(16) uint16_t sQh[64 * PF_QS];
  __shared__ __align__(16) uint16_t sQl[64 * PF_QS];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int q0 = blockIdx.y * 16, base = blockIdx.x * 64;
  const int pbase = meta[0] + q0;
  const int plast = pbase + min(15, rows - 1 - q0);
  if (plast + 1 <= 2051) return;
  const int nvis_max = (plast + 1) >> 2;
  if (base >= nvis_max) return;
  for (int i = 0; i < 16; ++i) {
    const int idx = tid + 128 * i, r = idx >> 5, c4 = idx & 31;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (q0 + (r >> 2) < rows) v = __ldg(reinterpret_cast<const float4*>(qidx + (size_t)q0 * 512 + (size_t)r * 128 + c4 * 4));
    const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    const __half2 la = __floats2half2_rn(v.x - fa.x, v.y - fa.y), lb = __floats2half2_rn(v.z - fb.x, v.w - fb.y);
    *reinterpret_cast<uint2*>(&sQh[r * PF_QS + c4 * 4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
    *reinterpret_cast<uint2*>(&sQl[r * PF_QS + c4 * 4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&la), *reinterpret_cast<const uint32_t*>(&lb));
  }
  uint32_t bh[2][8][2], bl[2][8][2];
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const int b = base + warp * 16 + n * 8 + g;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      uint2 v = make_uint2(0u, 0u);
      if (b < nvis_max) v = __ldg(reinterpret_cast<const uint2*>(blkk + (size_t)b * 128 + k * 16 + 4 * t));
      bh[n][k][0] = v.x;
      bh[n][k][1] = v.y;
      bl[n][k][0] = 0u;
      bl[n][k][1] = 0u;
    }
  }
  __syncthreads();
  const float scale = 1.0f / sqrtf(128.0f);
#pragma unroll
  for (int mt = 0; mt < 4; ++mt) {
    float C[2][4];
#pragma unroll
    for (int n = 0; n < 2; ++n) { C[n][0] = C[n][1] = C[n][2] = C[n][3] = 0.f; }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint2 h0 = *reinterpret_cast<const uint2*>(&sQh[(16 * mt + g) * PF_QS + k * 16 + 4 * t]);
      const uint2 h8 = *reinterpret_cast<const uint2*>(&sQh[(16 * mt + g + 8) * PF_QS + k * 16 + 4 * t]);
      const uint2 l0 = *reinterpret_cast<const uint2*>(&sQl[(16 * mt + g) * PF_QS + k * 16 + 4 * t]);
      const uint2 l8 = *reinterpret_cast<const uint2*>(&sQl[(16 * mt + g + 8) * PF_QS + k * 16 + 4 * t]);
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        pf_mma16(C[n], h0.x, h8.x, h0.y, h8.y, bh[n][k][0], bh[n][k][1]);
        pf_mma16(C[n], h0.x, h8.x, h0.y, h8.y, bl[n][k][0], bl[n][k][1]);
        pf_mma16(C[n], l0.x, l8.x, l0.y, l8.y, bh[n][k][0], bh[n][k][1]);
      }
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
          if (q0 + qi < rows) {
            const int nvis = (meta[0] + q0 + qi + 1) >> 2;
            float* sp = scores + (size_t)(q0 + qi) * stride;
            if (col < nvis) sp[col] = v[2 * half] * scale;
            if (col + 1 < nvis) sp[col + 1] = v[2 * half + 1] * scale;
          }
        }
      }
    }
  }
}

// ───────────────────────────── Phase 2B-3B: INT8 텐서코어(mma.m16n8k32.s8) 경로 ─────────────────────────────
// 활성: 토큰별 동적 INT8. q = rint(x·127/amax), sx = amax/127, sq = Σq(정수, f32 정확). 32-k 그룹 안에서 바이트를
// 교차 배치한다(바이트 8t+i = k 4t+i, 8t+4+i = k 16+4t+i, i<4) → mma B 프래그먼트(b0 = k 4t.., b1 = k 16+4t..)가 LDS.64 한 번.
// 가중치: FITQ q(0..255)를 s8 = q − C8 로 무손실 변환(C8 = floor(c) + OFF, SyAv t2/t2p5/t3만 OFF=2 → q−128, 나머지 OFF=0).
//   y[tok][n] = sx[tok]·unit·s_row[n]·( Σ_k s8w·qx + (OFF − FRAC)·sq[tok] )   (s32 누산은 정확 → 절단 편향 플러시 불필요)
// f32 [rows][K] → s8(교차 배치) + sx + sq. grid = rows, block = 256. K는 128의 배수, ≤ 8192.
extern "C" __global__ void __launch_bounds__(256)
pf_quant_i8(const float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ sx, float* __restrict__ sq, int K) {
  __shared__ float red[8];
  const size_t row = blockIdx.x;
  x += row * K;
  xq += row * K;
  const int t = threadIdx.x;
  float4 v[8];
  float am = 0.f;
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int i = t * 4 + it * 1024;
    v[it] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (i < K) v[it] = __ldg(reinterpret_cast<const float4*>(x + i));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v[it].x), fabsf(v[it].y)), fmaxf(fabsf(v[it].z), fabsf(v[it].w))));
  }
  am = q4c_warp_max(am);
  if ((t & 31) == 0) red[t >> 5] = am;
  __syncthreads();
  am = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) am = fmaxf(am, red[w]);
  __syncthreads();
  const float inv = am > 0.f ? 127.0f / am : 0.f;
  int s = 0;
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int i = t * 4 + it * 1024;
    if (i < K) {
      const int a = __float2int_rn(v[it].x * inv), b = __float2int_rn(v[it].y * inv);
      const int c = __float2int_rn(v[it].z * inv), d = __float2int_rn(v[it].w * inv);
      s += a + b + c + d;
      const uint32_t wv = (uint32_t)(a & 255) | ((uint32_t)(b & 255) << 8) | ((uint32_t)(c & 255) << 16) | ((uint32_t)(d & 255) << 24);
      *reinterpret_cast<uint32_t*>(xq + (i & ~31) + pf_i8_pos(i & 31)) = wv;
    }
  }
  const float tot = q4c_block_sum<256>((float)s, red);
  if (t == 0) { sx[row] = am / 127.0f; sq[row] = tot; }
}

extern "C" __global__ void __launch_bounds__(128, PF_ATTN2_MINB)
pf_attn_tc2(const float* __restrict__ q_in, const float* __restrict__ g_in, const __half* __restrict__ kq,
            const __half* __restrict__ vq, const int* __restrict__ meta, const int* __restrict__ sel,
            float* __restrict__ out) {
  __shared__ int sTk[2112];  // nk ≤ 2051 → 64 배수 올림
  __shared__ float sS[2][8][68];
  const int kh = blockIdx.x, row = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int p = meta[0] + row;
  const int n_kv = p + 1;
  const bool sparse = n_kv > 2051;
  const int nb4 = ((p + 1) >> 2) << 2;
  const int nk = sparse ? (2048 + (n_kv - nb4)) : n_kv;
  q_in += (size_t)row * 4096 + (size_t)(kh * 8) * 256;
  g_in += (size_t)row * 4096 + (size_t)(kh * 8) * 256;
  out += (size_t)row * 4096 + (size_t)(kh * 8) * 256;
  sel += (size_t)row * 512;
  const int nkp = (nk + 63) & ~63;
  for (int j = tid; j < nkp; j += 128) {
    int tk = 0;
    if (j < nk) tk = sparse ? ((j < 2048) ? (__ldg(sel + (j >> 2)) << 2) + (j & 3) : nb4 + (j - 2048)) : j;
    sTk[j] = tk;
  }
  uint32_t qh0[16], qh2[16], ql0[16], ql2[16];
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(q_in + g * 256 + s * 16 + 4 * t));
    const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    const __half2 la = __floats2half2_rn(v.x - fa.x, v.y - fa.y), lb = __floats2half2_rn(v.z - fb.x, v.w - fb.y);
    qh0[s] = *reinterpret_cast<const uint32_t*>(&a);
    qh2[s] = *reinterpret_cast<const uint32_t*>(&b);
    ql0[s] = *reinterpret_cast<const uint32_t*>(&la);
    ql2[s] = *reinterpret_cast<const uint32_t*>(&lb);
  }
  __syncthreads();
  float acc[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
  float m_run = -1e30f, lsum = 0.f;
  const int dbase = warp * 64 + 8 * g;  // V LDG.128: 차원 dbase..dbase+7
  int buf = 0;
  for (int c0 = 0; c0 < nk; c0 += 64, buf ^= 1) {
    // 1) QKᵀ(워프 키 16개)
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int kl = warp * 16 + nt * 8;
      float sc[4] = {0.f, 0.f, 0.f, 0.f};
      const __half* kr = kq + ((size_t)sTk[c0 + kl + g] * 2 + kh) * 256 + 4 * t;
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        const uint2 b = __ldg(reinterpret_cast<const uint2*>(kr + s * 16));
        pf_mma16(sc, qh0[s], ql0[s], qh2[s], ql2[s], b.x, b.y);
      }
      const int k0 = kl + 2 * t;
      sS[buf][g][k0] = (c0 + k0 < nk) ? (sc[0] + sc[2]) * 0.0625f : -INFINITY;
      sS[buf][g][k0 + 1] = (c0 + k0 + 1 < nk) ? (sc[1] + sc[3]) * 0.0625f : -INFINITY;
    }
    __syncthreads();
    // 3) online softmax(헤드 g, 레인 t 담당 키 16개)
    float sv[4][4];
    float mx = -INFINITY;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const float2 x0 = *reinterpret_cast<const float2*>(&sS[buf][g][ks * 16 + 2 * t]);
      const float2 x1 = *reinterpret_cast<const float2*>(&sS[buf][g][ks * 16 + 2 * t + 8]);
      sv[ks][0] = x0.x; sv[ks][1] = x0.y; sv[ks][2] = x1.x; sv[ks][3] = x1.y;
      mx = fmaxf(mx, fmaxf(fmaxf(x0.x, x0.y), fmaxf(x1.x, x1.y)));
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const float m_new = fmaxf(m_run, mx);
    const float al = expf(m_run - m_new);
    m_run = m_new;
    lsum *= al;
    uint32_t pa[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      float pv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) { pv[i] = expf(sv[ks][i] - m_new); lsum += pv[i]; }
      const __half2 h0 = __floats2half2_rn(pv[0], pv[1]), h2 = __floats2half2_rn(pv[2], pv[3]);
      const float2 f0 = __half22float2(h0), f2 = __half22float2(h2);
      const __half2 l0 = __floats2half2_rn(pv[0] - f0.x, pv[1] - f0.y), l2 = __floats2half2_rn(pv[2] - f2.x, pv[3] - f2.y);
      pa[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
      pa[ks][1] = *reinterpret_cast<const uint32_t*>(&l0);
      pa[ks][2] = *reinterpret_cast<const uint32_t*>(&h2);
      pa[ks][3] = *reinterpret_cast<const uint32_t*>(&l2);
    }
    // 4) PV(워프 차원 64개)
    float part[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) { part[i][0] = part[i][1] = part[i][2] = part[i][3] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int kb = c0 + ks * 16 + 2 * t;
      const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(vq + ((size_t)sTk[kb] * 2 + kh) * 256 + dbase));
      const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(vq + ((size_t)sTk[kb + 1] * 2 + kh) * 256 + dbase));
      const uint4 v8 = __ldg(reinterpret_cast<const uint4*>(vq + ((size_t)sTk[kb + 8] * 2 + kh) * 256 + dbase));
      const uint4 v9 = __ldg(reinterpret_cast<const uint4*>(vq + ((size_t)sTk[kb + 9] * 2 + kh) * 256 + dbase));
      const uint32_t r0[4] = {v0.x, v0.y, v0.z, v0.w}, r1[4] = {v1.x, v1.y, v1.z, v1.w};
      const uint32_t r8[4] = {v8.x, v8.y, v8.z, v8.w}, r9[4] = {v9.x, v9.y, v9.z, v9.w};
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const uint32_t sl = (nt & 1) ? 0x7632u : 0x5410u;
        const uint32_t b0 = __byte_perm(r0[nt >> 1], r1[nt >> 1], sl);
        const uint32_t b1 = __byte_perm(r8[nt >> 1], r9[nt >> 1], sl);
        pf_mma16(part[nt], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0, b1);
      }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      acc[nt][0] = fmaf(acc[nt][0], al, part[nt][0] + part[nt][2]);
      acc[nt][1] = fmaf(acc[nt][1], al, part[nt][1] + part[nt][3]);
    }
  }
  lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
  lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
  const float inv = 1.0f / lsum;
  // 레인(g,t): 헤드 g, 차원 w·64 + 16t + i  (c0 → i = nt, c1 → i = 8 + nt)
  const int d0 = warp * 64 + 16 * t;
  float o[16];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) { o[nt] = acc[nt][0]; o[8 + nt] = acc[nt][1]; }
#pragma unroll
  for (int i = 0; i < 16; i += 4) {
    const float4 gv = __ldg(reinterpret_cast<const float4*>(g_in + g * 256 + d0 + i));
    float4 r;
    r.x = o[i] * inv * q4c_sigmoid(gv.x);
    r.y = o[i + 1] * inv * q4c_sigmoid(gv.y);
    r.z = o[i + 2] * inv * q4c_sigmoid(gv.z);
    r.w = o[i + 3] * inv * q4c_sigmoid(gv.w);
    *reinterpret_cast<float4*>(out + g * 256 + d0 + i) = r;
  }
}

// 2바이트 INT8 × 스케일 → __half2(uint32_t) 즉시 역양자화.
__device__ __forceinline__ uint32_t pf_i8x2_to_h2(uint16_t u, float sc) {
  const int8_t b0 = (int8_t)(u & 0xFFu);
  const int8_t b1 = (int8_t)((u >> 8) & 0xFFu);
  const __half2 h = __floats2half2_rn((float)b0 * sc, (float)b1 * sc);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// 4바이트 INT8 × 32차원 그룹 스케일 → __half2 2개(uint2) 즉시 역양자화.
__device__ __forceinline__ uint2 pf_i8x4_to_h2x2(uint32_t w, float sc) {
  const int8_t b0 = (int8_t)(w & 0xFFu);
  const int8_t b1 = (int8_t)((w >> 8) & 0xFFu);
  const int8_t b2 = (int8_t)((w >> 16) & 0xFFu);
  const int8_t b3 = (int8_t)((w >> 24) & 0xFFu);
  const __half2 h0 = __floats2half2_rn((float)b0 * sc, (float)b1 * sc);
  const __half2 h1 = __floats2half2_rn((float)b2 * sc, (float)b3 * sc);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

// V 8원소(단일 32차원 그룹 vg = warp*2 + (g>>2)) INT8 8B + 4B 스케일 → FP16 uint4.
__device__ __forceinline__ uint4 pf_load_v8_i8(const int8_t* __restrict__ vq, const __half* __restrict__ vs,
                                               size_t tk_h, int dbase, int vg) {
  const uint2 q = __ldg(reinterpret_cast<const uint2*>(vq + tk_h * 256 + dbase));
  const float s = __half2float(__ldg(vs + tk_h * 8 + vg));
  const uint2 a = pf_i8x4_to_h2x2(q.x, s);
  const uint2 b = pf_i8x4_to_h2x2(q.y, s);
  return make_uint4(a.x, a.y, b.x, b.y);
}

// 어텐션 v2(INT8 KV, 전치 m16n8k16): GQA 8헤드에 맞춰 QKᵀ = K[16×16]·Qᵀ[16×8], PV = Vᵀ[16×16]·Pᵀ[16×8]로 전치해
// 빈 행 0%로 mma 명령 수·레지스터를 모두 절반 감축(점유율 2→4 CTA/SM). INT8 KV(8비트) 대비 FP16 단일 정밀(11비트)로 충분.
// grid = (M, 2): KV 헤드 kh별로 M행 전체를 연속 스케줄링해 L2 캐시 공유율 2배 극대화. block = 128.
// FAR = true: 토큰 tk ≥ near_cap의 K/V를 Far Pinned RAM 가상 기저(kqf..vsf)에서 Zero-Copy 직독(FAR = false = 기존 커널).
template <bool FAR>
__device__ __forceinline__ void pf_attn_tc2_i8_body(const float* __restrict__ q_in, const float* __restrict__ g_in,
               const int8_t* __restrict__ kq, const __half* __restrict__ ks,
               const int8_t* __restrict__ vq, const __half* __restrict__ vs,
               const int* __restrict__ meta, const int* __restrict__ sel,
               float* __restrict__ out, const int8_t* kqf, const __half* ksf,
               const int8_t* vqf, const __half* vsf, int near_cap) {
  __shared__ int sTk[2112];
  __shared__ float sS[2][8][68];
  const int row = blockIdx.x, kh = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int p = meta[0] + row;
  const int n_kv = p + 1;
  const bool sparse = n_kv > 2051;
  const int nb4 = ((p + 1) >> 2) << 2;
  const int nk = sparse ? (2048 + (n_kv - nb4)) : n_kv;
  q_in += (size_t)row * 4096 + (size_t)(kh * 8) * 256;
  g_in += (size_t)row * 4096 + (size_t)(kh * 8) * 256;
  out += (size_t)row * 4096 + (size_t)(kh * 8) * 256;
  sel += (size_t)row * 512;
  const int nkp = (nk + 63) & ~63;
  for (int j = tid; j < nkp; j += 128) {
    int tk = 0;
    if (j < nk) tk = sparse ? ((j < 2048) ? (__ldg(sel + (j >> 2)) << 2) + (j & 3) : nb4 + (j - 2048)) : j;
    sTk[j] = tk;
  }
  // Bᵀ = Q[8 heads × 16 dims]: 레인(g,t)는 헤드 g의 차원 {2t,2t+1,2t+8,2t+9} + 16s 로드(단 32 레지스터)
  uint32_t qb0[16], qb1[16];
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const float2 v0 = __ldg(reinterpret_cast<const float2*>(q_in + g * 256 + s * 16 + 2 * t));
    const float2 v1 = __ldg(reinterpret_cast<const float2*>(q_in + g * 256 + s * 16 + 2 * t + 8));
    const __half2 h0 = __floats2half2_rn(v0.x, v0.y), h1 = __floats2half2_rn(v1.x, v1.y);
    qb0[s] = *reinterpret_cast<const uint32_t*>(&h0);
    qb1[s] = *reinterpret_cast<const uint32_t*>(&h1);
  }
  __syncthreads();
  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
  float m_run = -1e30f, lsum = 0.f;
  const int dbase = warp * 64 + 8 * g;
  const int vg = warp * 2 + (g >> 2);
  int buf = 0;
  for (int c0 = 0; c0 < nk; c0 += 64, buf ^= 1) {
    // 1) QKᵀ 전치: A = K[16 keys × 16 dims], Bᵀ = Q[8 heads × 16 dims] → 4B 코얼레싱 로드 + 셔플(LSU 명령 절반)
    const int k_lo = warp * 16 + g, k_hi = k_lo + 8;
    const bool f_lo = FAR && sTk[c0 + k_lo] >= near_cap, f_hi = FAR && sTk[c0 + k_hi] >= near_cap;
    const size_t tk_lo = (size_t)sTk[c0 + k_lo] * 2 + kh;
    const size_t tk_hi = (size_t)sTk[c0 + k_hi] * 2 + kh;
    const int8_t* kr_lo = (f_lo ? kqf : kq) + tk_lo * 256 + 4 * t;
    const int8_t* kr_hi = (f_hi ? kqf : kq) + tk_hi * 256 + 4 * t;
    const __half* ks_lo = (f_lo ? ksf : ks) + tk_lo * 8;
    const __half* ks_hi = (f_hi ? ksf : ks) + tk_hi * 8;
    const int src0 = (g << 2) | (t >> 1);
    const int src1 = (g << 2) | (2 + (t >> 1));
    const int hi16 = (t & 1) << 4;
    float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int g32 = 0; g32 < 8; ++g32) {
      const float slo = __half2float(__ldg(ks_lo + g32)), shi = __half2float(__ldg(ks_hi + g32));
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int s = 2 * g32 + sub;
        const int off = s * 16;
        const uint32_t wlo = __ldg(reinterpret_cast<const uint32_t*>(kr_lo + off));
        const uint32_t whi = __ldg(reinterpret_cast<const uint32_t*>(kr_hi + off));
        const uint16_t lo0 = (uint16_t)((__shfl_sync(0xffffffffu, wlo, src0) >> hi16) & 0xFFFFu);
        const uint16_t lo2 = (uint16_t)((__shfl_sync(0xffffffffu, wlo, src1) >> hi16) & 0xFFFFu);
        const uint16_t hi0 = (uint16_t)((__shfl_sync(0xffffffffu, whi, src0) >> hi16) & 0xFFFFu);
        const uint16_t hi2 = (uint16_t)((__shfl_sync(0xffffffffu, whi, src1) >> hi16) & 0xFFFFu);
        const uint32_t a0 = pf_i8x2_to_h2(lo0, slo);
        const uint32_t a2 = pf_i8x2_to_h2(lo2, slo);
        const uint32_t a1 = pf_i8x2_to_h2(hi0, shi);
        const uint32_t a3 = pf_i8x2_to_h2(hi2, shi);
        pf_mma16(sc, a0, a1, a2, a3, qb0[s], qb1[s]);
      }
    }
    const bool vlo = (c0 + k_lo < nk), vhi = (c0 + k_hi < nk);
    sS[buf][2 * t][k_lo]     = vlo ? sc[0] * 0.0625f : -INFINITY;
    sS[buf][2 * t + 1][k_lo] = vlo ? sc[1] * 0.0625f : -INFINITY;
    sS[buf][2 * t][k_hi]     = vhi ? sc[2] * 0.0625f : -INFINITY;
    sS[buf][2 * t + 1][k_hi] = vhi ? sc[3] * 0.0625f : -INFINITY;
    __syncthreads();
    // 2) online softmax(레인(g,t) = 헤드 g, 키 {2t,2t+1,2t+8,2t+9}+16ks → PV의 Bᵀ = P 프래그먼트 직생성)
    float sv[4][4];
    float mx = -INFINITY;
#pragma unroll
    for (int ks_i = 0; ks_i < 4; ++ks_i) {
      const float2 x0 = *reinterpret_cast<const float2*>(&sS[buf][g][ks_i * 16 + 2 * t]);
      const float2 x1 = *reinterpret_cast<const float2*>(&sS[buf][g][ks_i * 16 + 2 * t + 8]);
      sv[ks_i][0] = x0.x; sv[ks_i][1] = x0.y; sv[ks_i][2] = x1.x; sv[ks_i][3] = x1.y;
      mx = fmaxf(mx, fmaxf(fmaxf(x0.x, x0.y), fmaxf(x1.x, x1.y)));
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const float m_new = fmaxf(m_run, mx);
    const float al = expf(m_run - m_new);
    m_run = m_new;
    lsum *= al;
    uint32_t pb[4][2];
#pragma unroll
    for (int ks_i = 0; ks_i < 4; ++ks_i) {
      float pv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) { pv[i] = expf(sv[ks_i][i] - m_new); lsum += pv[i]; }
      const __half2 h0 = __floats2half2_rn(pv[0], pv[1]), h1 = __floats2half2_rn(pv[2], pv[3]);
      pb[ks_i][0] = *reinterpret_cast<const uint32_t*>(&h0);
      pb[ks_i][1] = *reinterpret_cast<const uint32_t*>(&h1);
    }
    // 3) PV 전치: A = Vᵀ[16 dims × 16 keys](4타일 = 64차원), Bᵀ = P[8 heads × 16 keys]
    float part[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { part[i][0] = part[i][1] = part[i][2] = part[i][3] = 0.f; }
#pragma unroll
    for (int ks_i = 0; ks_i < 4; ++ks_i) {
      const int kb = c0 + ks_i * 16 + 2 * t;
#define PF_FV(i) (FAR && sTk[i] >= near_cap)
      const uint4 v0 = pf_load_v8_i8(PF_FV(kb) ? vqf : vq, PF_FV(kb) ? vsf : vs, (size_t)sTk[kb] * 2 + kh, dbase, vg);
      const uint4 v1 = pf_load_v8_i8(PF_FV(kb + 1) ? vqf : vq, PF_FV(kb + 1) ? vsf : vs, (size_t)sTk[kb + 1] * 2 + kh, dbase, vg);
      const uint4 v8 = pf_load_v8_i8(PF_FV(kb + 8) ? vqf : vq, PF_FV(kb + 8) ? vsf : vs, (size_t)sTk[kb + 8] * 2 + kh, dbase, vg);
      const uint4 v9 = pf_load_v8_i8(PF_FV(kb + 9) ? vqf : vq, PF_FV(kb + 9) ? vsf : vs, (size_t)sTk[kb + 9] * 2 + kh, dbase, vg);
#undef PF_FV
      const uint32_t r0[4] = {v0.x, v0.y, v0.z, v0.w}, r1[4] = {v1.x, v1.y, v1.z, v1.w};
      const uint32_t r8[4] = {v8.x, v8.y, v8.z, v8.w}, r9[4] = {v9.x, v9.y, v9.z, v9.w};
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const uint32_t a0 = __byte_perm(r0[mt], r1[mt], 0x5410u);
        const uint32_t a1 = __byte_perm(r0[mt], r1[mt], 0x7632u);
        const uint32_t a2 = __byte_perm(r8[mt], r9[mt], 0x5410u);
        const uint32_t a3 = __byte_perm(r8[mt], r9[mt], 0x7632u);
        pf_mma16(part[mt], a0, a1, a2, a3, pb[ks_i][0], pb[ks_i][1]);
      }
    }
    // acc[mt]의 헤드 2t, 2t+1에 대응하는 al을 헤드 레인((2t)*4, (2t+1)*4)에서 가져온다.
    const float al0 = __shfl_sync(0xffffffffu, al, (2 * t) * 4);
    const float al1 = __shfl_sync(0xffffffffu, al, (2 * t + 1) * 4);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      acc[mt][0] = fmaf(acc[mt][0], al0, part[mt][0]);
      acc[mt][2] = fmaf(acc[mt][2], al0, part[mt][2]);
      acc[mt][1] = fmaf(acc[mt][1], al1, part[mt][1]);
      acc[mt][3] = fmaf(acc[mt][3], al1, part[mt][3]);
    }
  }
  lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
  lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
  const float inv_g = 1.0f / lsum;
  const float inv0 = __shfl_sync(0xffffffffu, inv_g, (2 * t) * 4);
  const float inv1 = __shfl_sync(0xffffffffu, inv_g, (2 * t + 1) * 4);
  // 레인(g,t): 헤드 2t와 2t+1의 연속 8차원 dbase..dbase+7을 STG.128 4회로 코얼레싱 저장.
  {
    const int h0 = 2 * t;
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(g_in + h0 * 256 + dbase));
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(g_in + h0 * 256 + dbase + 4));
    float4 o0, o1;
    o0.x = acc[0][0] * inv0 * q4c_sigmoid(g0.x);
    o0.y = acc[0][2] * inv0 * q4c_sigmoid(g0.y);
    o0.z = acc[1][0] * inv0 * q4c_sigmoid(g0.z);
    o0.w = acc[1][2] * inv0 * q4c_sigmoid(g0.w);
    o1.x = acc[2][0] * inv0 * q4c_sigmoid(g1.x);
    o1.y = acc[2][2] * inv0 * q4c_sigmoid(g1.y);
    o1.z = acc[3][0] * inv0 * q4c_sigmoid(g1.z);
    o1.w = acc[3][2] * inv0 * q4c_sigmoid(g1.w);
    *reinterpret_cast<float4*>(out + h0 * 256 + dbase) = o0;
    *reinterpret_cast<float4*>(out + h0 * 256 + dbase + 4) = o1;
  }
  {
    const int h1 = 2 * t + 1;
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(g_in + h1 * 256 + dbase));
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(g_in + h1 * 256 + dbase + 4));
    float4 o0, o1;
    o0.x = acc[0][1] * inv1 * q4c_sigmoid(g0.x);
    o0.y = acc[0][3] * inv1 * q4c_sigmoid(g0.y);
    o0.z = acc[1][1] * inv1 * q4c_sigmoid(g0.z);
    o0.w = acc[1][3] * inv1 * q4c_sigmoid(g0.w);
    o1.x = acc[2][1] * inv1 * q4c_sigmoid(g1.x);
    o1.y = acc[2][3] * inv1 * q4c_sigmoid(g1.y);
    o1.z = acc[3][1] * inv1 * q4c_sigmoid(g1.z);
    o1.w = acc[3][3] * inv1 * q4c_sigmoid(g1.w);
    *reinterpret_cast<float4*>(out + h1 * 256 + dbase) = o0;
    *reinterpret_cast<float4*>(out + h1 * 256 + dbase + 4) = o1;
  }
}

extern "C" __global__ void __launch_bounds__(128)
pf_attn_tc2_i8(const float* __restrict__ q_in, const float* __restrict__ g_in,
               const int8_t* __restrict__ kq, const __half* __restrict__ ks,
               const int8_t* __restrict__ vq, const __half* __restrict__ vs,
               const int* __restrict__ meta, const int* __restrict__ sel,
               float* __restrict__ out) {
  pf_attn_tc2_i8_body<false>(q_in, g_in, kq, ks, vq, vs, meta, sel, out, nullptr, nullptr, nullptr, nullptr, 0);
}

// C4-P2.5A Far Pinned RAM KV 청크 프리필 어텐션: 토큰 tk < near_cap → VRAM, tk ≥ near_cap → Far 가상 기저 직독.
extern "C" __global__ void __launch_bounds__(128)
pf_attn_tc2_i8_far(const float* __restrict__ q_in, const float* __restrict__ g_in,
                   const int8_t* __restrict__ kq, const __half* __restrict__ ks,
                   const int8_t* __restrict__ vq, const __half* __restrict__ vs,
                   const int* __restrict__ meta, const int* __restrict__ sel,
                   float* __restrict__ out, const int8_t* kqf, const __half* ksf,
                   const int8_t* vqf, const __half* vsf, int near_cap) {
  pf_attn_tc2_i8_body<true>(q_in, g_in, kq, ks, vq, vs, meta, sel, out, kqf, ksf, vqf, vsf, near_cap);
}

// INT8 에필로그 4원소: (acc + corr·sq[m])·sx[m]·unit·s_row[n..n+3] (pf_store_i8과 같은 연산 순서).
__device__ __forceinline__ float4 pf_epi4(int4 a, const float* __restrict__ sx, const float* __restrict__ sq,
                                          const __half* __restrict__ sr, float unit, float corr, size_t m, int n) {
  const float cq = corr * __ldg(sq + m), xs = __ldg(sx + m);
  const uint2 s2 = __ldg(reinterpret_cast<const uint2*>(sr + n));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s2.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s2.y));
  float4 o;
  o.x = ((float)a.x + cq) * (xs * (unit * f0.x));
  o.y = ((float)a.y + cq) * (xs * (unit * f0.y));
  o.z = ((float)a.z + cq) * (xs * (unit * f1.x));
  o.w = ((float)a.w + cq) * (xs * (unit * f1.y));
  return o;
}

// 제자리 s32 → f32: y[m][n] = (acc + corr·sq[m])·sx[m]·unit·s_row[n]. grid = (ceil(N/1024), M), block = 256. N은 4의 배수.
extern "C" __global__ void __launch_bounds__(256)
pf_epi_i8(float* __restrict__ y, const float* __restrict__ sx, const float* __restrict__ sq, const __half* __restrict__ sr,
          float unit, float corr, int N) {
  const int n = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (n >= N) return;
  const size_t m = blockIdx.y;
  float* p = y + m * N + n;
  *reinterpret_cast<float4*>(p) = pf_epi4(*reinterpret_cast<const int4*>(p), sx, sq, sr, unit, corr, m, n);
}

// split-K 부분합(s32 [splits][M][N]) 합산 + 에필로그 → y f32 [M][N]. grid = (ceil(N/1024), M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_epi_i8_sum(const int* __restrict__ c, int splits, float* __restrict__ y, const float* __restrict__ sx,
              const float* __restrict__ sq, const __half* __restrict__ sr, float unit, float corr, int N, int M) {
  const int n = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (n >= N) return;
  const size_t m = blockIdx.y;
  int4 a = make_int4(0, 0, 0, 0);
  for (int s = 0; s < splits; ++s) {
    const int4 v = __ldg(reinterpret_cast<const int4*>(c + ((size_t)s * M + m) * N + n));
    a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
  }
  *reinterpret_cast<float4*>(y + m * N + n) = pf_epi4(a, sx, sq, sr, unit, corr, m, n);
}

// 제자리 s32 → f32 + 출력 회전(qwen4_rht_out_f32와 같은 H128·부호·1/√128). grid = ceil(M·N/128/4), block = 128.
extern "C" __global__ void __launch_bounds__(128)
pf_rht_out_i8(float* __restrict__ y, const uint32_t* __restrict__ sign_bits, const float* __restrict__ sx,
              const float* __restrict__ sq, const __half* __restrict__ sr, float unit, float corr, int N, int M) {
  const int lane = threadIdx.x & 31, wid = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int nb = N >> 7;
  if (wid >= M * nb) return;
  const int row = wid / nb, blk = wid - row * nb;
  const int gi = blk * 128 + 4 * lane;
  float* p = y + (size_t)row * N + gi;
  const float4 v = pf_epi4(*reinterpret_cast<const int4*>(p), sx, sq, sr, unit, corr, row, gi);
  *reinterpret_cast<float4*>(p) = q4c_h128_out_w(v, __ldg(sign_bits + (gi >> 5)), gi, lane);
}

// qwen4_hc_mix_out_f32와 같은 계산이지만 gate_rot이 INT8 GEMM의 s32 누산(에필로그 미적용)이다 → 에필로그 패스 융합.
extern "C" __global__ void __launch_bounds__(1024)
pf_hc_mix_out_i8(const int* __restrict__ gate_acc, const uint32_t* __restrict__ osign, const float* __restrict__ sx,
                 const float* __restrict__ sq, const __half* __restrict__ sr, float unit, float corr,
                 const float* __restrict__ res, const float* __restrict__ inv, const uint16_t* __restrict__ hc_norm,
                 const uint32_t* __restrict__ rot_sign, float* __restrict__ blk_in,
                 float* __restrict__ xrot, float* __restrict__ tap) {
  // xn = res·inv[그룹]·(1 + hc_norm) 를 pf_hc_norm_rht_body와 같은 연산 순서로 재계산(비트 동일, xn f32 왕복 제거).
  __shared__ float sm[8192];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const size_t r = blockIdx.y;
  gate_acc += r * 8192;
  res += r * 8192;
  blk_in += r * 2048;
  if (xrot != nullptr) xrot += r * 2048;
  if (tap != nullptr) tap += r * 10240;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int c = warp + i * 32;
    float4 v = pf_epi4(*reinterpret_cast<const int4*>(gate_acc + c * 128 + lane * 4), sx, sq, sr, unit, corr, r, c * 128 + lane * 4);
    v = q4c_h128_out(v, osign, c * 128, lane);
    const int e = c * 128 + lane * 4;
    const float4 x = q4c_ld4(res + e);
    const float iv = __ldg(inv + r * 4 + (c >> 4));
    float4 n;
    n.x = x.x * iv * (1.0f + q4c_bf16(hc_norm, e));
    n.y = x.y * iv * (1.0f + q4c_bf16(hc_norm, e + 1));
    n.z = x.z * iv * (1.0f + q4c_bf16(hc_norm, e + 2));
    n.w = x.w * iv * (1.0f + q4c_bf16(hc_norm, e + 3));
    float4 o;
    o.x = q4c_sigmoid(v.x) * n.x;
    o.y = q4c_sigmoid(v.y) * n.y;
    o.z = q4c_sigmoid(v.z) * n.z;
    o.w = q4c_sigmoid(v.w) * n.w;
    *reinterpret_cast<float4*>(&sm[c * 128 + lane * 4]) = o;
  }
  __syncthreads();
  float a0, a1;
  {
    float a = sm[t];
    a += sm[2048 + t];
    a += sm[4096 + t];
    a += sm[6144 + t];
    a0 = a / 4.0f;
    float b = sm[t + 1024];
    b += sm[2048 + t + 1024];
    b += sm[4096 + t + 1024];
    b += sm[6144 + t + 1024];
    a1 = b / 4.0f;
  }
  blk_in[t] = a0;
  blk_in[t + 1024] = a1;
  if (tap != nullptr) {
    tap[t] = a0;
    tap[t + 1024] = a1;
  }
  if (rot_sign == nullptr) return;
  __syncthreads();
  sm[t] = a0;
  sm[t + 1024] = a1;
  __syncthreads();
  if (warp < 8) {
    float v[8];
    const int base = warp * 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = sm[base + i];
    q4c_sign_in8(v, rot_sign, base);
    q4c_wht_block<8>(v, warp, lane, sm + 2048, 1);
    const float sc = 1.0f / sqrtf(2048.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= sc;
    q4c_st8(xrot + base, v);
  }
}

// ───────────────────────────── Q2 Step 2B: 512스레드(3 CTA/SM) HC + INT8 직출력 융합 5종 ─────────────────────────────

// 1) pf_hc_norm_rht_i8_512: 512스레드(16워프, 워프당 256-블록 2개 = 16원소/스레드), sblk를 sm[0..2047]과 별칭해
//    SMEM 32 KB, (512, 2)로 레지스터 여유 확보해 stack/spill 0 B 달성! grid = (1, M), block = 512.
extern "C" __global__ void __launch_bounds__(512, 2)
pf_hc_norm_rht_i8_512(float* __restrict__ res, const float* __restrict__ pend_blk, const float* __restrict__ pend_inj,
                      const uint32_t* __restrict__ pend_osign, const uint16_t* __restrict__ hc_norm,
                      const uint16_t* __restrict__ inj_w, const uint32_t* __restrict__ sign_bits,
                      int8_t* __restrict__ xq_out, float* __restrict__ sx_out, float* __restrict__ sq_out,
                      float* __restrict__ inj_out, float* __restrict__ inv_out) {
  __shared__ float sm[8192];
  __shared__ float red[64];  // 4*16
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = warp >> 2;
  const int e0 = warp * 512 + lane * 8;
  const int e1 = e0 + 256;
  const size_t r = blockIdx.y;
  res += r * 8192;
  xq_out += r * 8192;
  if (pend_blk != nullptr) { pend_blk += r * 2048; pend_inj += r * 4; }
  if (inj_out != nullptr) inj_out += r * 4;
  if (pend_blk != nullptr) {
    float4 v = q4c_ld4(pend_blk + warp * 128 + lane * 4);
    v = q4c_h128_out(v, pend_osign, warp * 128, lane);
    *reinterpret_cast<float4*>(&sm[warp * 128 + lane * 4]) = v;
  }
  float x0[8], x1[8];
  q4c_ld8(res + e0, x0);
  q4c_ld8(res + e1, x1);
  if (pend_blk != nullptr) {
    __syncthreads();
    const float w = 2.0f * q4c_sigmoid(pend_inj[g] / 4.0f);
    const int m0 = e0 & 2047, m1 = e1 & 2047;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      x0[i] += sm[m0 + i] * w;
      x1[i] += sm[m1 + i] * w;
    }
    q4c_st8(res + e0, x0);
    q4c_st8(res + e1, x1);
    __syncthreads();  // sm 재사용 보호
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss = fmaf(x0[i], x0[i], fmaf(x1[i], x1[i], ss));
  ss = q4c_warp_sum(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float gs = red[g * 4] + red[g * 4 + 1] + red[g * 4 + 2] + red[g * 4 + 3];
  const float inv = 1.0f / sqrtf(gs / 2048.0f + PF_EPS);
  if (inv_out != nullptr && (t & 127) == 0) inv_out[r * 4 + g] = inv;
  float gm0[8], gm1[8], xn0[8], xn1[8];
  q4c_ldbf8(hc_norm + e0, gm0);
  q4c_ldbf8(hc_norm + e1, gm1);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    xn0[i] = x0[i] * inv * (1.0f + gm0[i]);
    xn1[i] = x1[i] * inv * (1.0f + gm1[i]);
  }
  if (inj_w != nullptr) {
    float p[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float w0[8], w1[8];
      q4c_ldbf8(inj_w + (size_t)s * 8192 + e0, w0);
      q4c_ldbf8(inj_w + (size_t)s * 8192 + e1, w1);
      float a = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) a = fmaf(w0[i], xn0[i], fmaf(w1[i], xn1[i], a));
      p[s] = q4c_warp_sum(a);
    }
    __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (int s = 0; s < 4; ++s) red[s * 16 + warp] = p[s];
    }
    __syncthreads();
    if (t < 4) {
      float a = 0.f;
#pragma unroll
      for (int w = 0; w < 16; ++w) a += red[t * 16 + w];
      inj_out[t] = a;
    }
  }
  // RHT 8192: 각 워프가 256-블록 2개 처리 후 512스레드 전원 참여 H_32 = H_2 ⊗ H_16 (유휴 0, 레지스터 32→16)
  q4c_sign_in8(xn0, sign_bits, e0);
  q4c_wht256(xn0, lane);
  q4c_st8(sm + e0, xn0);
  q4c_sign_in8(xn1, sign_bits, e1);
  q4c_wht256(xn1, lane);
  q4c_st8(sm + e1, xn1);
  __syncthreads();
  {
    const int h2 = t >> 8, col = t & 255;
    const int mbase = h2 * 16;
    float c[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) c[m] = sm[(mbase + m) * 256 + col];
#pragma unroll
    for (int h = 1; h < 16; h <<= 1) {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        if (!(i & h)) {
          const float a = c[i], b = c[i + h];
          c[i] = a + b;
          c[i + h] = a - b;
        }
      }
    }
#pragma unroll
    for (int m = 0; m < 16; ++m) sm[(mbase + m) * 256 + col] = c[m];
  }
  __syncthreads();
  const float sc = 1.0f / sqrtf(8192.0f);
  const int lo0 = e0 & 4095, lo1 = e1 & 4095;
  const bool hi_half = (warp >= 8);
  float o0[8], o1[8], am = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float a0 = sm[lo0 + i], b0 = sm[lo0 + 4096 + i];
    const float a1 = sm[lo1 + i], b1 = sm[lo1 + 4096 + i];
    o0[i] = (hi_half ? (a0 - b0) : (a0 + b0)) * sc;
    o1[i] = (hi_half ? (a1 - b1) : (a1 + b1)) * sc;
    am = fmaxf(am, fmaxf(fabsf(o0[i]), fabsf(o1[i])));
  }
  am = q4c_warp_max(am);
  __syncthreads();
  if (lane == 0) red[warp] = am;
  __syncthreads();
  am = 0.f;
#pragma unroll
  for (int w = 0; w < 16; ++w) am = fmaxf(am, red[w]);
  __syncthreads();
  const float invq = am > 0.f ? 127.0f / am : 0.f;
  int q0[8], q1[8], qs = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    q0[i] = __float2int_rn(o0[i] * invq);
    q1[i] = __float2int_rn(o1[i] * invq);
    qs += q0[i] + q1[i];
  }
  const uint32_t a0 = (uint32_t)(q0[0] & 255) | ((uint32_t)(q0[1] & 255) << 8) | ((uint32_t)(q0[2] & 255) << 16) | ((uint32_t)(q0[3] & 255) << 24);
  const uint32_t a1 = (uint32_t)(q0[4] & 255) | ((uint32_t)(q0[5] & 255) << 8) | ((uint32_t)(q0[6] & 255) << 16) | ((uint32_t)(q0[7] & 255) << 24);
  const uint32_t b0 = (uint32_t)(q1[0] & 255) | ((uint32_t)(q1[1] & 255) << 8) | ((uint32_t)(q1[2] & 255) << 16) | ((uint32_t)(q1[3] & 255) << 24);
  const uint32_t b1 = (uint32_t)(q1[4] & 255) | ((uint32_t)(q1[5] & 255) << 8) | ((uint32_t)(q1[6] & 255) << 16) | ((uint32_t)(q1[7] & 255) << 24);
  *reinterpret_cast<uint32_t*>(xq_out + (e0 & ~31) + pf_i8_pos(e0 & 31)) = a0;
  *reinterpret_cast<uint32_t*>(xq_out + (e0 & ~31) + pf_i8_pos((e0 + 4) & 31)) = a1;
  *reinterpret_cast<uint32_t*>(xq_out + (e1 & ~31) + pf_i8_pos(e1 & 31)) = b0;
  *reinterpret_cast<uint32_t*>(xq_out + (e1 & ~31) + pf_i8_pos((e1 + 4) & 31)) = b1;
  const float ws = q4c_warp_sum((float)qs);
  if (lane == 0) red[warp] = ws;
  __syncthreads();
  if (t == 0) {
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < 16; ++w) total += red[w];
    sq_out[r] = total;
    sx_out[r] = am / 127.0f;
  }
}

// 2) pf_hc_mid_i8: qwen4_hc_mid_f32 + pf_quant_i8(256) 단일 융합(80회 런치 + lo2 왕복 완전 제거).
//    grid = (1, M), block = 64.
extern "C" __global__ void __launch_bounds__(64)
pf_hc_mid_i8(const float* __restrict__ lo_rot, const uint32_t* __restrict__ osign,
             const uint32_t* __restrict__ isign, int8_t* __restrict__ xq_out,
             float* __restrict__ sx_out, float* __restrict__ sq_out) {
  __shared__ float s[256];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const size_t r = blockIdx.y;
  lo_rot += r * 256;
  xq_out += r * 256;
  {
    float4 v = q4c_ld4(lo_rot + warp * 128 + lane * 4);
    v = q4c_h128_out(v, osign, warp * 128, lane);
    s[warp * 128 + lane * 4 + 0] = q4c_silu(v.x / 4.0f);
    s[warp * 128 + lane * 4 + 1] = q4c_silu(v.y / 4.0f);
    s[warp * 128 + lane * 4 + 2] = q4c_silu(v.z / 4.0f);
    s[warp * 128 + lane * 4 + 3] = q4c_silu(v.w / 4.0f);
  }
  __syncthreads();
  if (warp == 0) {
    float v[8];
    const int base = lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = s[base + i];
    if (isign != nullptr) {
      q4c_sign_in8(v, isign, base);
      q4c_wht256(v, lane);
      const float sc = 1.0f / sqrtf(256.0f);
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] *= sc;
    }
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
    am = q4c_warp_max(am);
    const float invq = am > 0.f ? 127.0f / am : 0.f;
    int qi[8], qs = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { qi[i] = __float2int_rn(v[i] * invq); qs += qi[i]; }
    const uint32_t w0 = (uint32_t)(qi[0] & 255) | ((uint32_t)(qi[1] & 255) << 8) | ((uint32_t)(qi[2] & 255) << 16) | ((uint32_t)(qi[3] & 255) << 24);
    const uint32_t w1 = (uint32_t)(qi[4] & 255) | ((uint32_t)(qi[5] & 255) << 8) | ((uint32_t)(qi[6] & 255) << 16) | ((uint32_t)(qi[7] & 255) << 24);
    *reinterpret_cast<uint32_t*>(xq_out + (base & ~31) + pf_i8_pos(base & 31)) = w0;
    *reinterpret_cast<uint32_t*>(xq_out + (base & ~31) + pf_i8_pos((base + 4) & 31)) = w1;
    const float total = q4c_warp_sum((float)qs);
    if (lane == 0) { sx_out[r] = am / 127.0f; sq_out[r] = total; }
  }
}

// 3) pf_hc_mix_out_i8_512: 512스레드(3 CTA/SM) + 4스트림 레지스터 누산(SMEM 32→16 KiB, 배리어 2회 제거, 128-bit 벡터 저장!).
//    gdn/full_attn/moe 진입 시 self.act(xrot) 80회 + self.cvt(blk_in) 80회 + xrot f32 왕복 완전 제거.
//    grid = (1, M), block = 512.
extern "C" __global__ void __launch_bounds__(512, 3)
pf_hc_mix_out_i8_512(const int* __restrict__ gate_acc, const uint32_t* __restrict__ osign, const float* __restrict__ sx,
                     const float* __restrict__ sq, const __half* __restrict__ sr, float unit, float corr,
                     const float* __restrict__ res, const float* __restrict__ inv, const uint16_t* __restrict__ hc_norm,
                     const uint32_t* __restrict__ rot_sign, float* __restrict__ blk_in,
                     uint16_t* __restrict__ xh_blk, int8_t* __restrict__ xq_rot,
                     float* __restrict__ sx_rot, float* __restrict__ sq_rot, float* __restrict__ tap) {
  __shared__ float sm[4096];
  __shared__ float red[16];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const size_t r = blockIdx.y;
  gate_acc += r * 8192;
  res += r * 8192;
  if (blk_in != nullptr) blk_in += r * 2048;
  if (xh_blk != nullptr) xh_blk += r * 2048;
  if (xq_rot != nullptr) xq_rot += r * 2048;
  if (tap != nullptr) tap += r * 10240;
  const int base = warp * 128 + lane * 4;
  float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int c = s * 16 + warp;
    const int e = s * 2048 + base;
    float4 v = pf_epi4(*reinterpret_cast<const int4*>(gate_acc + e), sx, sq, sr, unit, corr, r, e);
    v = q4c_h128_out(v, osign, c * 128, lane);
    const float4 x = q4c_ld4(res + e);
    const float iv = __ldg(inv + r * 4 + s);
    sum.x += q4c_sigmoid(v.x) * (x.x * iv * (1.0f + q4c_bf16(hc_norm, e)));
    sum.y += q4c_sigmoid(v.y) * (x.y * iv * (1.0f + q4c_bf16(hc_norm, e + 1)));
    sum.z += q4c_sigmoid(v.z) * (x.z * iv * (1.0f + q4c_bf16(hc_norm, e + 2)));
    sum.w += q4c_sigmoid(v.w) * (x.w * iv * (1.0f + q4c_bf16(hc_norm, e + 3)));
  }
  sum.x *= 0.25f;
  sum.y *= 0.25f;
  sum.z *= 0.25f;
  sum.w *= 0.25f;
  if (blk_in != nullptr) *reinterpret_cast<float4*>(blk_in + base) = sum;
  if (xh_blk != nullptr) {
    const __half2 h0 = __floats2half2_rn(sum.x, sum.y);
    const __half2 h1 = __floats2half2_rn(sum.z, sum.w);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h0);
    u.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(xh_blk + base) = u;
  }
  if (tap != nullptr) *reinterpret_cast<float4*>(tap + base) = sum;
  if (rot_sign == nullptr || xq_rot == nullptr) return;
  *reinterpret_cast<float4*>(&sm[base]) = sum;
  __syncthreads();
  float v[8];
  if (warp < 8) {
    const int b = warp * 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = sm[b + i];
    q4c_sign_in8(v, rot_sign, b);
    q4c_wht_block<8>(v, warp, lane, sm + 2048, 1);
    const float sc = 1.0f / sqrtf(2048.0f);
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] *= sc; am = fmaxf(am, fabsf(v[i])); }
    am = q4c_warp_max(am);
    if (lane == 0) red[warp] = am;
  }
  __syncthreads();
  float am = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) am = fmaxf(am, red[w]);
  __syncthreads();
  if (warp < 8) {
    const int b = warp * 256 + lane * 8;
    const float invq = am > 0.f ? 127.0f / am : 0.f;
    int qi[8], qs = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { qi[i] = __float2int_rn(v[i] * invq); qs += qi[i]; }
    const uint32_t w0 = (uint32_t)(qi[0] & 255) | ((uint32_t)(qi[1] & 255) << 8) | ((uint32_t)(qi[2] & 255) << 16) | ((uint32_t)(qi[3] & 255) << 24);
    const uint32_t w1 = (uint32_t)(qi[4] & 255) | ((uint32_t)(qi[5] & 255) << 8) | ((uint32_t)(qi[6] & 255) << 16) | ((uint32_t)(qi[7] & 255) << 24);
    *reinterpret_cast<uint32_t*>(xq_rot + (b & ~31) + pf_i8_pos(b & 31)) = w0;
    *reinterpret_cast<uint32_t*>(xq_rot + (b & ~31) + pf_i8_pos((b + 4) & 31)) = w1;
    const float ws = q4c_warp_sum((float)qs);
    if (lane == 0) red[warp] = ws;
  }
  __syncthreads();
  if (t == 0) {
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += red[w];
    sx_rot[r] = am / 127.0f;
    sq_rot[r] = total;
  }
}

// 3b) pf_hc_up_mix_i8: hc.up (Plain8 [8192,256] INT8 TC GEMM) + H128_out + sigmoid + res 믹스 단일 커널 완전 융합!
//     기존 cuBLAS hc.up + pf_hc_mix_out의 gate_rot INT32 134.2 MB 쓰기+읽기(268 MB × 80블록 = 21.5 GB/청크) + pf_unpack_s8_p8 완전 제거!
//     CTA = 32토큰 × 128출력차원(c = blockIdx.x, 0..15), 4워프(128스레드), SMEM 24.1 KiB(sW 16 KiB ≡ sOut 16 KiB 별칭).
//     grid = (16, ceil(M/32), 1), block = 128.
extern "C" __global__ void __launch_bounds__(128, 3)
pf_hc_up_mix_i8(const int8_t* __restrict__ xq, const float* __restrict__ sx,
                const uint8_t* __restrict__ w_u8, const __half* __restrict__ sr,
                const uint32_t* __restrict__ osign, const float* __restrict__ res,
                const float* __restrict__ inv, const uint16_t* __restrict__ hc_norm,
                float* __restrict__ blk_in, uint16_t* __restrict__ xh_blk,
                float* __restrict__ tap, int M) {
  __shared__ __align__(16) uint8_t sX[2 * 4096];  // 2×(32행 × 128 B) = 8 KiB
  __shared__ __align__(16) uint8_t sW[16384];     // 4워프 × 2타일 × 16행 × 128 B = 16 KiB (sOut[32][128] f32와 별칭)
  __shared__ float sSx[32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int c = blockIdx.x;
  const int m0 = (int)blockIdx.y * 32;
  const int cnt = min(32, M - m0);
  if (cnt <= 0) return;
  // 1) 입력 xq [32][256] INT8 및 sx [32]를 CTA 시작 시 단 1회 SMEM 적재
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = tid + 128 * i;  // 0..511 (32행 × 16개 16B 조각)
    const int r = idx >> 4, pa = idx & 15, kc = pa >> 3, p = pa & 7;
    const int rm = m0 + min(r, cnt - 1);
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(xq + (size_t)rm * 256 + pa * 16));
    *reinterpret_cast<uint4*>(&sX[kc * 4096 + r * 128 + ((p ^ (2 * (r & 3))) << 4)]) = v;
  }
  if (tid < 32) sSx[tid] = __ldg(sx + m0 + min(tid, cnt - 1));
  __syncthreads();

  float4 sum[8];
#pragma unroll
  for (int loc = 0; loc < 8; ++loc) sum[loc] = make_float4(0.f, 0.f, 0.f, 0.f);
  float* sOut = reinterpret_cast<float*>(sW);

#pragma unroll 1
  for (int s = 0; s < 4; ++s) {
    const int blk_idx = s * 16 + c;
    const int row_base = blk_idx * 128 + warp * 32;
    int acc[2][4][4];
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        acc[rr][nt][0] = 0; acc[rr][nt][1] = 0; acc[rr][nt][2] = 0; acc[rr][nt][3] = 0;
      }
    }
    // K = 256 = 2 청크 × 128 B
#pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
      uint8_t* sw_w = sW + warp * 4096;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        uint8_t* dst = sw_w + rr * 2048;
        const uint8_t* wb = w_u8 + (size_t)(row_base + rr * 16) * 256 + kc * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int idx = lane + 32 * i, r = idx >> 3, p = idx & 7;
          const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wb + (size_t)r * 256 + p * 16));
          *reinterpret_cast<uint4*>(dst + r * 128 + ((p ^ (r & 7)) << 4)) = wv;
        }
      }
      __syncwarp();
      const uint8_t* sx_c = sX + kc * 4096;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int pa = (2 * ks) ^ g, pb = (2 * ks + 1) ^ g;
        uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const uint8_t* swr = sw_w + rr * 2048;
          a0[rr] = *reinterpret_cast<const uint32_t*>(swr + g * 128 + (pa << 4) + 4 * t) ^ 0x80808080u;
          a1[rr] = *reinterpret_cast<const uint32_t*>(swr + (g + 8) * 128 + (pa << 4) + 4 * t) ^ 0x80808080u;
          a2[rr] = *reinterpret_cast<const uint32_t*>(swr + g * 128 + (pb << 4) + 4 * t) ^ 0x80808080u;
          a3[rr] = *reinterpret_cast<const uint32_t*>(swr + (g + 8) * 128 + (pb << 4) + 4 * t) ^ 0x80808080u;
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int rt = nt * 8 + g, px = (2 * ks + (t >> 1)) ^ (2 * (rt & 3));
          const uint2 b = *reinterpret_cast<const uint2*>(sx_c + rt * 128 + (px << 4) + 8 * (t & 1));
          pf_mma_s8(acc[0][nt], a0[0], a1[0], a2[0], a3[0], b.x, b.y);
          pf_mma_s8(acc[1][nt], a0[1], a1[1], a2[1], a3[1], b.x, b.y);
        }
      }
    }
    __syncthreads();
    // 에필로그 → sOut[32][128] (sW 재사용)
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int rl = warp * 32 + rr * 16 + g;
      const float sa = __half2float(__ldg(sr + blk_idx * 128 + rl));
      const float sb = __half2float(__ldg(sr + blk_idx * 128 + rl + 8));
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          const int ti = nt * 8 + 2 * t + cc;
          const float xs = sSx[ti];
          sOut[ti * 128 + rl] = (float)acc[rr][nt][cc] * (xs * sa);
          sOut[ti * 128 + rl + 8] = (float)acc[rr][nt][2 + cc] * (xs * sb);
        }
      }
    }
    __syncthreads();
    // 4워프가 32토큰을 8토큰씩 분담해 H128_out + sigmoid + res 믹스 누적
    const int e = s * 2048 + c * 128 + lane * 4;
    float hnw[4];
    hnw[0] = 1.0f + q4c_bf16(hc_norm, e);
    hnw[1] = 1.0f + q4c_bf16(hc_norm, e + 1);
    hnw[2] = 1.0f + q4c_bf16(hc_norm, e + 2);
    hnw[3] = 1.0f + q4c_bf16(hc_norm, e + 3);
#pragma unroll
    for (int loc = 0; loc < 8; ++loc) {
      const int ti = warp + 4 * loc;
      if (ti < cnt) {
        float4 v = *reinterpret_cast<const float4*>(&sOut[ti * 128 + lane * 4]);
        v = q4c_h128_out(v, osign, blk_idx * 128, lane);
        const size_t r = (size_t)(m0 + ti);
        const float4 x = q4c_ld4(res + r * 8192 + e);
        const float iv = __ldg(inv + r * 4 + s);
        sum[loc].x = fmaf(q4c_sigmoid(v.x), x.x * iv * hnw[0], sum[loc].x);
        sum[loc].y = fmaf(q4c_sigmoid(v.y), x.y * iv * hnw[1], sum[loc].y);
        sum[loc].z = fmaf(q4c_sigmoid(v.z), x.z * iv * hnw[2], sum[loc].z);
        sum[loc].w = fmaf(q4c_sigmoid(v.w), x.w * iv * hnw[3], sum[loc].w);
      }
    }
    if (s < 3) __syncthreads();
  }

  const int out_e = c * 128 + lane * 4;
#pragma unroll
  for (int loc = 0; loc < 8; ++loc) {
    const int ti = warp + 4 * loc;
    if (ti < cnt) {
      const size_t r = (size_t)(m0 + ti);
      float4 v = make_float4(sum[loc].x * 0.25f, sum[loc].y * 0.25f, sum[loc].z * 0.25f, sum[loc].w * 0.25f);
      if (blk_in != nullptr) *reinterpret_cast<float4*>(blk_in + r * 2048 + out_e) = v;
      if (xh_blk != nullptr) {
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(xh_blk + r * 2048 + out_e) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
      }
      if (tap != nullptr) *reinterpret_cast<float4*>(tap + r * 10240 + out_e) = v;
    }
  }
}

// 3c) pf_rot_in2048_i8_2k: blk_in [M][2048] f32 → WHT2048 + INT8 양자화 직출력 (pf_hc_up_mix_i8 후속, 8워프 SMEM 8 KiB → 6 CTA/SM).
//     grid = (1, M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_rot_in2048_i8_2k(const float* __restrict__ x, const uint32_t* __restrict__ sign_bits,
                    int8_t* __restrict__ xq_out, float* __restrict__ sx_out, float* __restrict__ sq_out) {
  __shared__ float sm[2048];
  __shared__ float red[8];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const size_t r = blockIdx.y;
  x += r * 2048;
  xq_out += r * 2048;
  const int b = warp * 256 + lane * 8;
  float v[8];
  q4c_ld8(x + b, v);
  q4c_sign_in8(v, sign_bits, b);
  q4c_wht_block<8>(v, warp, lane, sm, 1);
  const float sc = 1.0f / sqrtf(2048.0f);
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) { v[i] *= sc; am = fmaxf(am, fabsf(v[i])); }
  am = q4c_warp_max(am);
  if (lane == 0) red[warp] = am;
  __syncthreads();
  am = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) am = fmaxf(am, red[w]);
  __syncthreads();
  const float invq = am > 0.f ? 127.0f / am : 0.f;
  int qi[8], qs = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) { qi[i] = __float2int_rn(v[i] * invq); qs += qi[i]; }
  const uint32_t w0 = (uint32_t)(qi[0] & 255) | ((uint32_t)(qi[1] & 255) << 8) | ((uint32_t)(qi[2] & 255) << 16) | ((uint32_t)(qi[3] & 255) << 24);
  const uint32_t w1 = (uint32_t)(qi[4] & 255) | ((uint32_t)(qi[5] & 255) << 8) | ((uint32_t)(qi[6] & 255) << 16) | ((uint32_t)(qi[7] & 255) << 24);
  *reinterpret_cast<uint32_t*>(xq_out + (b & ~31) + pf_i8_pos(b & 31)) = w0;
  *reinterpret_cast<uint32_t*>(xq_out + (b & ~31) + pf_i8_pos((b + 4) & 31)) = w1;
  const float ws = q4c_warp_sum((float)qs);
  if (lane == 0) red[warp] = ws;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += red[w];
    sx_out[r] = am / 127.0f;
    sq_out[r] = total;
  }
}

// 5) pf_rot_in2048_i8_4k: qwen4_rot_in2048_f32(4096) + pf_quant_i8(4096) 단일 융합(gated_rot/attn_rot 32MB 왕복 제거).
//    grid = (1, M), block = 256(8워프, SMEM 8 KB → 6 CTA/SM).
extern "C" __global__ void __launch_bounds__(256)
pf_rot_in2048_i8_4k(const float* __restrict__ x, const uint32_t* __restrict__ sign_bits,
                    int8_t* __restrict__ xq_out, float* __restrict__ sx_out, float* __restrict__ sq_out) {
  __shared__ float sm[2048];
  __shared__ float red[8];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const size_t r = blockIdx.y;
  x += r * 4096;
  xq_out += r * 4096;
  const int base = warp * 256 + lane * 8;
  const float sc = 1.0f / sqrtf(2048.0f);
  float v0[8], v1[8];
  // 블록 0 (0..2047)
  q4c_ld8(x + base, v0);
  q4c_sign_in8(v0, sign_bits, base);
  q4c_wht_block<8>(v0, warp, lane, sm, 1);
  // 블록 1 (2048..4095)
  const int base1 = 2048 + base;
  q4c_ld8(x + base1, v1);
  q4c_sign_in8(v1, sign_bits, base1);
  q4c_wht_block<8>(v1, warp, lane, sm, 1);
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v0[i] *= sc;
    v1[i] *= sc;
    am = fmaxf(am, fmaxf(fabsf(v0[i]), fabsf(v1[i])));
  }
  am = q4c_warp_max(am);
  if (lane == 0) red[warp] = am;
  __syncthreads();
  am = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) am = fmaxf(am, red[w]);
  __syncthreads();
  const float invq = am > 0.f ? 127.0f / am : 0.f;
  int q0[8], q1[8], qs = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    q0[i] = __float2int_rn(v0[i] * invq);
    q1[i] = __float2int_rn(v1[i] * invq);
    qs += q0[i] + q1[i];
  }
  const uint32_t a0 = (uint32_t)(q0[0] & 255) | ((uint32_t)(q0[1] & 255) << 8) | ((uint32_t)(q0[2] & 255) << 16) | ((uint32_t)(q0[3] & 255) << 24);
  const uint32_t a1 = (uint32_t)(q0[4] & 255) | ((uint32_t)(q0[5] & 255) << 8) | ((uint32_t)(q0[6] & 255) << 16) | ((uint32_t)(q0[7] & 255) << 24);
  const uint32_t b0 = (uint32_t)(q1[0] & 255) | ((uint32_t)(q1[1] & 255) << 8) | ((uint32_t)(q1[2] & 255) << 16) | ((uint32_t)(q1[3] & 255) << 24);
  const uint32_t b1 = (uint32_t)(q1[4] & 255) | ((uint32_t)(q1[5] & 255) << 8) | ((uint32_t)(q1[6] & 255) << 16) | ((uint32_t)(q1[7] & 255) << 24);
  *reinterpret_cast<uint32_t*>(xq_out + (base & ~31) + pf_i8_pos(base & 31)) = a0;
  *reinterpret_cast<uint32_t*>(xq_out + (base & ~31) + pf_i8_pos((base + 4) & 31)) = a1;
  *reinterpret_cast<uint32_t*>(xq_out + (base1 & ~31) + pf_i8_pos(base1 & 31)) = b0;
  *reinterpret_cast<uint32_t*>(xq_out + (base1 & ~31) + pf_i8_pos((base1 + 4) & 31)) = b1;
  const float ws = q4c_warp_sum((float)qs);
  if (lane == 0) red[warp] = ws;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += red[w];
    sx_out[r] = am / 127.0f;
    sq_out[r] = total;
  }
}
