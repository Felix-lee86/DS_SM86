// Qwen4 40층 융합 레이어 커널(sm_86). Phase 1B-2b: `AR M=1` 한 토큰 전체를 CUDA Graph 1회로 재생하기 위한 융합 커널 모음.
// Muse-Glimmer 커널·`qwen4_fitq_sm86.cu`(GEMV/회전)와 분리된 별도 cubin(`qwen4_layers_sm86`).
//
// 설계 원칙: 모든 커널은 고정 주소·디바이스 메타(`meta[0] = pos`)만 읽는다(호스트 가변 인자 없음) → 스트림 캡처 안전.
// 수식은 CPU 참조(`qwen4_forward_ref.rs`, HF와 소수점 11자리 일치)를 그대로 옮긴 것이다.
//   - HC: 그룹 RMSNorm((1+w), eps=1e-6) → lo = silu(down·xn/4) → gate = up·lo → mixed = mean_s(sigmoid(gate_s)·xn_s)
//   - combine: res_s += blk_out · 2·sigmoid(inject_s/4)   (다음 HC 커널 시작부에서 지연 적용 → 런치·왕복 제거)
//   - GDN/FullAttn/PLE: 아래 각 커널 주석 참조.

#include <cuda_fp16.h>
#include <stdint.h>
#include "qwen4_common.cuh"

#define Q4L_EPS 1e-6f

// ───────────────────────────── 잔차 초기화 / combine ─────────────────────────────

// res[s*2048 + j] = emb[j] (HC=4 스트림에 임베딩을 그대로 복제). grid = 32, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_embed_init_f32(const float* __restrict__ emb, float* __restrict__ res) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < 8192) res[i] = emb[i & 2047];
}

// M행: res[m][s*2048 + j] = emb[m][j]. grid = (32, M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_embed_init_m_f32(const float* __restrict__ emb, float* __restrict__ res) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < 8192) res[(size_t)blockIdx.y * 8192 + i] = emb[(size_t)blockIdx.y * 2048 + (i & 2047)];
}

// res[m][s*2048 + j] += blk[m][j] · 2·sigmoid(inj[m][s]/4). grid = (32, M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_hc_combine_f32(float* __restrict__ res, const float* __restrict__ blk, const float* __restrict__ inj) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  const int row = blockIdx.y;
  if (i < 8192) {
    const float w = 2.0f * q4c_sigmoid(inj[row * 4 + (i >> 11)] / 4.0f);
    res[(size_t)row * 8192 + i] += blk[(size_t)row * 2048 + (i & 2047)] * w;
  }
}

// ───────────────────────────── Hyper-Connection ─────────────────────────────

// [지연 combine] → 그룹 RMSNorm((1+w)) → inject = block_inject·xn → (선택) S_in·H_in(8192) 회전. 단일 블록 1024스레드.
//   pend_blk != null : res += H_out(S_out(pend_blk)) · 2·sigmoid(pend_inj[s]/4) 를 먼저 적용하고 res를 갱신한다.
//                      pend_osign != null 이면 pend_blk는 회전 기저 출력(out_proj 직후)이라 128 블록 역회전을 여기서 수행한다.
//   inj_w == null    : inject 생략(최종 믹서).     sign_bits == null : 회전 생략(최종 믹서 = BF16 exact, 무회전).
extern "C" __global__ void __launch_bounds__(1024)
qwen4_hc_norm_rht_f32(float* __restrict__ res, const float* __restrict__ pend_blk, const float* __restrict__ pend_inj,
                      const uint32_t* __restrict__ pend_osign, const uint16_t* __restrict__ hc_norm,
                      const uint16_t* __restrict__ inj_w, const uint32_t* __restrict__ sign_bits,
                      float* __restrict__ xn_out, float* __restrict__ xr_out, float* __restrict__ inj_out) {
  __shared__ float sm[8192];
  __shared__ float sblk[2048];
  __shared__ float red[32 * 4];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = t >> 8;
  const int e0 = t * 8;
  {  // 행(blockIdx.y)별 버퍼 오프셋(M=1이면 0)
    const size_t r = blockIdx.y;
    res += r * 8192;
    xn_out += r * 8192;
    if (xr_out != nullptr) xr_out += r * 8192;
    if (pend_blk != nullptr) { pend_blk += r * 2048; pend_inj += r * 4; }
    if (inj_out != nullptr) inj_out += r * 4;
  }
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
  const float inv = 1.0f / sqrtf(gs / 2048.0f + Q4L_EPS);
  float gm[8];
  q4c_ldbf8(hc_norm + e0, gm);
  float xn[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) xn[i] = x[i] * inv * (1.0f + gm[i]);
  q4c_st8(xn_out + e0, xn);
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
    // 워프 간 32점 WHT: smem 전치 1회(원소 = m*256 + c, m = 워프 번호). 스레드 c<256이 열 하나를 레지스터에서 변환한다.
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
    q4c_st8(xr_out + e0, o);
  }
}

// lo = silu(H_out(128)·S_out(lo_rot)/4) 후 up 입력 회전 S_in·H_in(256)/16. (osign/isign == null 이면 해당 회전 생략)
// 단일 블록 64스레드(워프 2개).
extern "C" __global__ void __launch_bounds__(64)
qwen4_hc_mid_f32(const float* __restrict__ lo_rot, const uint32_t* __restrict__ osign,
                 const uint32_t* __restrict__ isign, float* __restrict__ lo2) {
  __shared__ float s[256];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  lo_rot += (size_t)blockIdx.y * 256;
  lo2 += (size_t)blockIdx.y * 256;
  {
    float4 v = q4c_ld4(lo_rot + warp * 128 + lane * 4);
    v = q4c_h128_out(v, osign, warp * 128, lane);
    s[warp * 128 + lane * 4 + 0] = q4c_silu(v.x / 4.0f);
    s[warp * 128 + lane * 4 + 1] = q4c_silu(v.y / 4.0f);
    s[warp * 128 + lane * 4 + 2] = q4c_silu(v.z / 4.0f);
    s[warp * 128 + lane * 4 + 3] = q4c_silu(v.w / 4.0f);
  }
  __syncthreads();
  if (isign == nullptr) {
    for (int i = threadIdx.x; i < 256; i += 64) lo2[i] = s[i];
    return;
  }
  if (warp == 0) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = s[lane * 8 + i];
    q4c_sign_in8(v, isign, lane * 8);
    q4c_wht256(v, lane);
    const float sc = 1.0f / sqrtf(256.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= sc;
    q4c_st8(lo2 + lane * 8, v);
  }
}

// gate = H_out(128)·S_out(gate_rot) → blk_in[j] = (Σ_s sigmoid(gate[s,j])·xn[s,j]) / 4 (스트림 순서 고정).
// rot_sign != null 이면 xrot = S_in·H_in(2048)·blk_in/√2048 도 함께 낸다(토큰믹서/MoE 입력 회전). 단일 블록 1024스레드.
extern "C" __global__ void __launch_bounds__(1024)
qwen4_hc_mix_out_f32(const float* __restrict__ gate_rot, const uint32_t* __restrict__ osign,
                     const float* __restrict__ xn, const uint32_t* __restrict__ rot_sign,
                     float* __restrict__ blk_in, float* __restrict__ xrot, float* __restrict__ tap) {
  __shared__ float sm[8192];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  {  // 행(blockIdx.y)별 오프셋. tap = DFlash2 은닉 캡처 버퍼 [M][5*2048]의 이 층 슬롯 시작(행 간격 10240)
    const size_t r = blockIdx.y;
    gate_rot += r * 8192;
    xn += r * 8192;
    blk_in += r * 2048;
    if (xrot != nullptr) xrot += r * 2048;
    if (tap != nullptr) tap += r * 10240;
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int c = warp + r * 32;
    float4 v = q4c_ld4(gate_rot + c * 128 + lane * 4);
    v = q4c_h128_out(v, osign, c * 128, lane);
    const float4 n = q4c_ld4(xn + c * 128 + lane * 4);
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
    // 워프 0..7만 참여하는 이름 붙은 배리어(id 1)로 교환 스크래치(sm[2048..4096))를 사용한다.
    q4c_wht_block<8>(v, warp, lane, sm + 2048, 1);
    const float sc = 1.0f / sqrtf(2048.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= sc;
    q4c_st8(xrot + base, v);
  }
}

// ───────────────────── Q3 고속 M≤8 HC 커널(512/256스레드, 100% 무손실) ─────────────────────

// M≤8 HC norm + RHT(8192): block=512(16워프), sm[8192](32 KiB, sblk 별칭), 512스레드 전원 참여 32점 WHT + 128B 코얼레싱 직출력.
// block_inject는 별도 커널(`qwen4_hc_inject_m8_f32`)이 inj_w를 1회만 읽어 8토큰 전부 처리한다(8× 중복 읽기 제거).
// grid = (1, M), block = 512.
extern "C" __global__ void __launch_bounds__(512, 2)
qwen4_hc_norm_rht_m8_f32(float* __restrict__ res, const float* __restrict__ pend_blk, const float* __restrict__ pend_inj,
                         const uint32_t* __restrict__ pend_osign, const uint16_t* __restrict__ hc_norm,
                         const uint32_t* __restrict__ sign_bits, float* __restrict__ xn_out,
                         float* __restrict__ xr_out) {
  __shared__ float sm[8192];
  __shared__ float red[16];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int g = warp >> 2, lw = warp & 3;
  const int e0 = g * 2048 + lw * 256 + lane * 8;
  const int e1 = g * 2048 + (lw + 4) * 256 + lane * 8;
  {
    const size_t r = blockIdx.y;
    res += r * 8192;
    xn_out += r * 8192;
    if (xr_out != nullptr) xr_out += r * 8192;
    if (pend_blk != nullptr) { pend_blk += r * 2048; pend_inj += r * 4; }
  }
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
    const int b0 = lw * 256 + lane * 8;
    const int b1 = (lw + 4) * 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      x0[i] += sm[b0 + i] * w;
      x1[i] += sm[b1 + i] * w;
    }
    q4c_st8(res + e0, x0);
    q4c_st8(res + e1, x1);
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    ss = fmaf(x0[i], x0[i], ss);
    ss = fmaf(x1[i], x1[i], ss);
  }
  ss = q4c_warp_sum(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  const float gs = red[g * 4 + 0] + red[g * 4 + 1] + red[g * 4 + 2] + red[g * 4 + 3];
  const float inv = 1.0f / sqrtf(gs / 2048.0f + Q4L_EPS);
  float gm0[8], gm1[8];
  q4c_ldbf8(hc_norm + e0, gm0);
  q4c_ldbf8(hc_norm + e1, gm1);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    x0[i] = x0[i] * inv * (1.0f + gm0[i]);
    x1[i] = x1[i] * inv * (1.0f + gm1[i]);
  }
  q4c_st8(xn_out + e0, x0);
  q4c_st8(xn_out + e1, x1);
  if (sign_bits == nullptr) return;
  q4c_sign_in8(x0, sign_bits, e0);
  q4c_wht256(x0, lane);
  q4c_sign_in8(x1, sign_bits, e1);
  q4c_wht256(x1, lane);
  q4c_st8(sm + e0, x0);
  q4c_st8(sm + e1, x1);
  __syncthreads();
  // 512스레드 전원 참여 32점 WHT: col=t&255, half=t>>8 (각 16점 WHT + 1회 sm 교환으로 h=16 완성 → 128B 코얼레싱 직출력)
  const int col = t & 255, half = t >> 8;
  float c[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) c[i] = sm[(half * 16 + i) * 256 + col];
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
  for (int i = 0; i < 16; ++i) sm[(half * 16 + i) * 256 + col] = c[i];
  __syncthreads();
  const float sc = 1.0f / sqrtf(8192.0f);
  const int ohalf = 1 - half;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float o = sm[(ohalf * 16 + i) * 256 + col];
    const float val = half == 0 ? (c[i] + o) : (o - c[i]);
    xr_out[(half * 16 + i) * 256 + col] = val * sc;
  }
}

// Step 3A: H_8192 = H_4 ⊗ H_2048 직교 분리 — 4스트림 완전 독립 병렬 처리!
// 기존 qwen4_hc_norm_rht_m8_f32(grid=(1,8)=8 CTA, sm=32 KiB) → grid=(4,M)=32 CTA(4× SM 가동), sm=8 KiB(1/4)!
// 출력 xr_out에는 H_2048 * (1/sqrt(8192))까지 적용되고, 마지막 4점 버터플라이 H_4는 hc.down 커널이 로드 시 즉석 수행한다.
// grid = (4, M), block = 256 (8워프).
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_hc_norm_h2048_m8_f32(float* __restrict__ res, const float* __restrict__ pend_blk, const float* __restrict__ pend_inj,
                           const uint32_t* __restrict__ pend_osign, const uint16_t* __restrict__ hc_norm,
                           const uint32_t* __restrict__ sign_bits, float* __restrict__ xn_out,
                           float* __restrict__ xr_out) {
  __shared__ float sm[2048];
  __shared__ float red[8];
  const int s = (int)blockIdx.x;
  const size_t r = (size_t)blockIdx.y;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int soff = s * 2048;
  const int local_e = warp * 256 + lane * 8;
  const int global_e = soff + local_e;
  res += r * 8192 + soff;
  xn_out += r * 8192 + soff;
  if (xr_out != nullptr) xr_out += r * 8192 + soff;
  float x[8];
  q4c_ld8(res + local_e, x);
  if (pend_blk != nullptr) {
    pend_blk += r * 2048;
    pend_inj += r * 4;
    // 8워프가 2048원소 = 16개 H128 청크를 워프당 2청크씩(256원소) 병렬 역회전 → sm[2048]
    const int p0 = warp * 256 + lane * 4;
    const int p1 = p0 + 128;
    float4 v0 = q4c_h128_out(q4c_ld4(pend_blk + p0), pend_osign, warp * 256, lane);
    float4 v1 = q4c_h128_out(q4c_ld4(pend_blk + p1), pend_osign, warp * 256 + 128, lane);
    *reinterpret_cast<float4*>(&sm[p0]) = v0;
    *reinterpret_cast<float4*>(&sm[p1]) = v1;
    __syncwarp();
    const float w = 2.0f * q4c_sigmoid(pend_inj[s] / 4.0f);
    const float4 pa = *reinterpret_cast<const float4*>(&sm[local_e]);
    const float4 pb = *reinterpret_cast<const float4*>(&sm[local_e + 4]);
    x[0] = fmaf(pa.x, w, x[0]); x[1] = fmaf(pa.y, w, x[1]);
    x[2] = fmaf(pa.z, w, x[2]); x[3] = fmaf(pa.w, w, x[3]);
    x[4] = fmaf(pb.x, w, x[4]); x[5] = fmaf(pb.y, w, x[5]);
    x[6] = fmaf(pb.z, w, x[6]); x[7] = fmaf(pb.w, w, x[7]);
    q4c_st8(res + local_e, x);
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss = fmaf(x[i], x[i], ss);
  ss = q4c_warp_sum(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  float gs = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) gs += red[w];
  const float inv = 1.0f / sqrtf(gs / 2048.0f + Q4L_EPS);
  float gm[8];
  q4c_ldbf8(hc_norm + global_e, gm);
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] = x[i] * inv * (1.0f + gm[i]);
  q4c_st8(xn_out + local_e, x);
  if (sign_bits == nullptr) return;
  q4c_sign_in8(x, sign_bits, global_e);
  q4c_wht_block<8>(x, warp, lane, sm, 0);
  const float sc = 1.0f / sqrtf(8192.0f);
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] *= sc;
  q4c_st8(xr_out + local_e, x);
}

// block_inject [4, 8192] BF16 × xn [M, 8192] → inj_out [M, 4]. inj_w 1회 로드로 M개 토큰 전부 dot.
// grid = 4(스트림 s), block = 512.
extern "C" __global__ void __launch_bounds__(512)
qwen4_hc_inject_m8_f32(const float* __restrict__ xn, const uint16_t* __restrict__ inj_w, float* __restrict__ inj_out,
                       int M) {
  __shared__ float red[16][8];
  const int s = blockIdx.x;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int e0 = t * 16;
  const uint16_t* wp = inj_w + (size_t)s * 8192 + e0;
  float w0[8], w1[8];
  q4c_ldbf8(wp, w0);
  q4c_ldbf8(wp + 8, w1);
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    if (m < M) {
      const float* xp = xn + (size_t)m * 8192 + e0;
      float x0[8], x1[8];
      q4c_ld8(xp, x0);
      q4c_ld8(xp + 8, x1);
      float a = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        a = fmaf(w0[i], x0[i], a);
        a = fmaf(w1[i], x1[i], a);
      }
      a = q4c_warp_sum(a);
      if (lane == 0) red[warp][m] = a;
    }
  }
  __syncthreads();
  if (t < M) {
    float a = 0.f;
#pragma unroll
    for (int w = 0; w < 16; ++w) a += red[w][t];
    inj_out[t * 4 + s] = a;
  }
}

// hc.down split-K 부분합 합산 + s_row 스케일 + H128 역회전 + SiLU(/4) + S_in·H_in(256) 1커널 융합(80회 런치·lo 왕복 제거).
// grid = (1, M), block = 64.
extern "C" __global__ void __launch_bounds__(64)
qwen4_hc_down_reduce_mid_f32(const float* __restrict__ part, const __half* __restrict__ s_row,
                             const uint32_t* __restrict__ osign, const uint32_t* __restrict__ isign,
                             float* __restrict__ lo2, int M, int KS) {
  __shared__ float sm[256];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int m = blockIdx.y;
  const int col = warp * 128 + lane * 4;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int ks = 0; ks < KS; ++ks) {
    const float4 p4 = q4c_ld4(part + ((size_t)ks * M + m) * 256 + col);
    acc.x += p4.x;
    acc.y += p4.y;
    acc.z += p4.z;
    acc.w += p4.w;
  }
  acc.x *= __half2float(__ldg(s_row + col + 0));
  acc.y *= __half2float(__ldg(s_row + col + 1));
  acc.z *= __half2float(__ldg(s_row + col + 2));
  acc.w *= __half2float(__ldg(s_row + col + 3));
  float4 v = q4c_h128_out(acc, osign, warp * 128, lane);
  sm[col + 0] = q4c_silu(v.x / 4.0f);
  sm[col + 1] = q4c_silu(v.y / 4.0f);
  sm[col + 2] = q4c_silu(v.z / 4.0f);
  sm[col + 3] = q4c_silu(v.w / 4.0f);
  __syncthreads();
  lo2 += (size_t)m * 256;
  if (isign == nullptr) {
    for (int i = threadIdx.x; i < 256; i += 64) lo2[i] = sm[i];
    return;
  }
  if (warp == 0) {
    float u[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) u[i] = sm[lane * 8 + i];
    q4c_sign_in8(u, isign, lane * 8);
    q4c_wht256(u, lane);
    const float sc = 1.0f / sqrtf(256.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i) u[i] *= sc;
    q4c_st8(lo2 + lane * 8, u);
  }
}

// M≤8 HC mix_out + WHT2048: block=256(8워프), sm[2048](8 KiB, 1/4 축소), 4스트림 레지스터 누산 → 256스레드 100% 가동.
// grid = (1, M), block = 256. 스트림 합산 순서(0,1,2,3) 기존과 100% 비트 일치.
extern "C" __global__ void __launch_bounds__(256)
qwen4_hc_mix_out_m8_f32(const float* __restrict__ gate_rot, const uint32_t* __restrict__ osign,
                        const float* __restrict__ xn, const uint32_t* __restrict__ rot_sign,
                        float* __restrict__ blk_in, float* __restrict__ xrot, float* __restrict__ tap) {
  __shared__ float sm[2048];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  {
    const size_t r = blockIdx.y;
    gate_rot += r * 8192;
    xn += r * 8192;
    blk_in += r * 2048;
    if (xrot != nullptr) xrot += r * 2048;
    if (tap != nullptr) tap += r * 10240;
  }
  float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 a1 = make_float4(0.f, 0.f, 0.f, 0.f);
  const int o0 = warp * 256 + lane * 4;
  const int o1 = o0 + 128;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int base0 = s * 2048 + o0;
    const int base1 = s * 2048 + o1;
    float4 g0 = q4c_h128_out(q4c_ld4(gate_rot + base0), osign, s * 2048 + warp * 256, lane);
    float4 n0 = q4c_ld4(xn + base0);
    a0.x += q4c_sigmoid(g0.x) * n0.x;
    a0.y += q4c_sigmoid(g0.y) * n0.y;
    a0.z += q4c_sigmoid(g0.z) * n0.z;
    a0.w += q4c_sigmoid(g0.w) * n0.w;
    float4 g1 = q4c_h128_out(q4c_ld4(gate_rot + base1), osign, s * 2048 + warp * 256 + 128, lane);
    float4 n1 = q4c_ld4(xn + base1);
    a1.x += q4c_sigmoid(g1.x) * n1.x;
    a1.y += q4c_sigmoid(g1.y) * n1.y;
    a1.z += q4c_sigmoid(g1.z) * n1.z;
    a1.w += q4c_sigmoid(g1.w) * n1.w;
  }
  a0.x *= 0.25f; a0.y *= 0.25f; a0.z *= 0.25f; a0.w *= 0.25f;
  a1.x *= 0.25f; a1.y *= 0.25f; a1.z *= 0.25f; a1.w *= 0.25f;
  *reinterpret_cast<float4*>(blk_in + o0) = a0;
  *reinterpret_cast<float4*>(blk_in + o1) = a1;
  if (tap != nullptr) {
    *reinterpret_cast<float4*>(tap + o0) = a0;
    *reinterpret_cast<float4*>(tap + o1) = a1;
  }
  if (rot_sign == nullptr) return;
  *reinterpret_cast<float4*>(&sm[o0]) = a0;
  *reinterpret_cast<float4*>(&sm[o1]) = a1;
  __syncwarp();
  float v[8];
  const int base = warp * 256 + lane * 8;
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = sm[base + i];
  __syncthreads();
  q4c_sign_in8(v, rot_sign, base);
  q4c_wht_block<8>(v, warp, lane, sm, 0);
  const float sc = 1.0f / sqrtf(2048.0f);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] *= sc;
  q4c_st8(xrot + base, v);
}

// ───────────────────── HC 융합 체인(M=1): front → up_mid → mix_out ─────────────────────
// 기존 5커널(norm_rht → down → mid → up → mix_out, 합 29.7 µs/HC)을 3커널로 줄인다.
//  - front : 지연 combine + 그룹 RMSNorm + S_in·H_in(8192) 회전 + down(plain8 [256,8192]) GEMV.
//            64 블록이 각자 회전까지 중복 계산(공유 입력 32 KiB는 L2 히트)하고 자기 행 4개만 dot → 회전 결과의 전역 왕복·커널 경계 제거.
//            블록 0만 res_out(combine 결과)·xn을 기록한다(res_in/res_out 핑퐁: 다른 블록이 읽는 res_in을 덮어쓰지 않음).
//            모든 전역 로드(가중치·부호·hc_norm·res·pend)는 커널 시작에 한꺼번에 발행해 DRAM 지연을 1회로 겹친다.
//  - up_mid: hc_mid(H128 역회전+SiLU+S_in·H_in(256))를 블록마다 선행 계산(256 float, L2)하고 up(plain8 [8192,256]) GEMV.
//            추가 블록 1개가 inject dot(4×8192)을 병렬 계산한다(다음 combine에서만 쓰이므로 임계 경로 밖).
//  - mix_out: 기존 커널 그대로.

extern "C" __global__ void __launch_bounds__(1024)
qwen4_hc_front_f32(const float* __restrict__ res_in, float* __restrict__ res_out, const float* __restrict__ pend_blk,
                   const float* __restrict__ pend_inj, const uint32_t* __restrict__ pend_osign,
                   const uint16_t* __restrict__ hc_norm, const uint32_t* __restrict__ sign_bits,
                   const uint8_t* __restrict__ wdown, const __half* __restrict__ sdown, float* __restrict__ xn_out,
                   float* __restrict__ lo_rot) {
  __shared__ float sm[8192];
  __shared__ float sblk[2048];
  __shared__ float red[32];
  __shared__ float red2[32];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = t >> 8;
  const int e0 = t * 8;
  const bool lead = blockIdx.x == 0;
  // ── 1) 전역 로드 발행: 지연에 민감한 작은 입력(res·pend·hc_norm·부호)을 먼저, 2 MiB 가중치 스트림은 그 뒤에 발행해
  //      작은 로드가 가중치 대기열 뒤에 밀리지 않게 한다(가중치는 WHT 연산과 겹쳐 도착).
  const int row = blockIdx.x * 4 + (warp >> 3);
  float gm[8];
  q4c_ldbf8(hc_norm + e0, gm);
  const uint32_t sgw = __ldg(sign_bits + (e0 >> 5));
  float x[8];
  q4c_ld8(res_in + e0, x);
  const bool has_pend = pend_blk != nullptr;
  float4 pv = make_float4(0.f, 0.f, 0.f, 0.f);
  uint32_t pw = 0;
  const int pgi = warp * 128 + 4 * lane;
  if (has_pend && warp < 16) {
    pv = q4c_ld4(pend_blk + pgi);
    if (pend_osign != nullptr) pw = __ldg(pend_osign + (pgi >> 5));
  }
  const float pinj = has_pend ? pend_inj[g] : 0.f;
  const float srow = t < 4 ? __half2float(__ldg(sdown + blockIdx.x * 4 + t)) : 0.f;
  const uint4* wr = reinterpret_cast<const uint4*>(wdown + (size_t)row * 8192) + (warp & 7) * 64 + lane;
  const uint4 w0 = __ldcs(wr), w1 = __ldcs(wr + 32);
  // ── 2) 지연 combine
  if (has_pend) {
    if (warp < 16) {
      if (pend_osign != nullptr) pv = q4c_h128_out_w(pv, pw, pgi, lane);
      *reinterpret_cast<float4*>(&sblk[pgi]) = pv;
    }
    __syncthreads();
    const float w = 2.0f * q4c_sigmoid(pinj / 4.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] += sblk[(e0 & 2047) + i] * w;
  }
  // ── 3) 그룹 RMSNorm
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
  ss = q4c_warp_sum(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  float gs = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) gs += red[g * 8 + w];
  const float inv = 1.0f / sqrtf(gs / 2048.0f + Q4L_EPS);
  float xn[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) xn[i] = x[i] * inv * (1.0f + gm[i]);
  if (lead) {
    q4c_st8(res_out + e0, x);
    q4c_st8(xn_out + e0, xn);
  }
  // ── 4) S_in·H_in(8192) 회전 (스케일 1/√8192는 dot 결과에 곱한다)
  q4c_sign_in8_w(xn, sgw, e0);
  q4c_wht256(xn, lane);
  q4c_st8(sm + e0, xn);
  __syncthreads();
  float c[32];
  if (t < 256) {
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
  }
  __syncthreads();  // 쓰기 위치가 다른 스레드의 읽기 열과 겹치므로(스위즐) 읽기·쓰기 단계를 분리
  if (t < 256) {
#pragma unroll
    for (int m = 0; m < 32; ++m) sm[q4c_swz16(m * 256 + t)] = c[m];
  }
  __syncthreads();
  // ── 5) down GEMV: 워프 8개가 행 1개(워프당 1 KiB), 블록 = 행 4개
  float f[16];
  float a = 0.f;
  {
    const int c0 = (warp & 7) * 64 + lane;
    q4c_unpack_u8x16(w0, f);
    a = q4c_dot16_swz(f, sm + 16 * c0, c0, a);
    q4c_unpack_u8x16(w1, f);
    a = q4c_dot16_swz(f, sm + 16 * (c0 + 32), c0 + 32, a);
  }
  a = q4c_warp_sum(a);
  if (lane == 0) red2[warp] = a;
  __syncthreads();
  if (t < 4) {
    float r = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) r += red2[t * 8 + w];
    lo_rot[blockIdx.x * 4 + t] = r * (1.0f / sqrtf(8192.0f)) * srow;
  }
}

// grid = 512 + 1, block = 256. 블록 b<512: up 행 16개(워프당 2행, 반워프당 1행·청크 1개). 블록 512: inject dot.
extern "C" __global__ void __launch_bounds__(256)
qwen4_hc_up_mid_f32(const float* __restrict__ lo_rot, const uint32_t* __restrict__ dosign,
                    const uint32_t* __restrict__ usign, const uint8_t* __restrict__ wup,
                    const __half* __restrict__ sup, float* __restrict__ gate_rot, const float* __restrict__ xn,
                    const uint16_t* __restrict__ inj_w, float* __restrict__ inj_out) {
  __shared__ float s[256];
  __shared__ float x2[256];
  __shared__ float red[32];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  if (blockIdx.x == 512) {
    float p[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int e0 = (t + 256 * q) * 8;
      float xv[8];
      q4c_ld8(xn + e0, xv);
#pragma unroll
      for (int sidx = 0; sidx < 4; ++sidx) {
        float wv[8];
        q4c_ldbf8(inj_w + (size_t)sidx * 8192 + e0, wv);
#pragma unroll
        for (int i = 0; i < 8; ++i) p[sidx] = fmaf(wv[i], xv[i], p[sidx]);
      }
    }
#pragma unroll
    for (int sidx = 0; sidx < 4; ++sidx) {
      const float r = q4c_warp_sum(p[sidx]);
      if (lane == 0) red[sidx * 8 + warp] = r;
    }
    __syncthreads();
    if (t < 4) {
      float a = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) a += red[t * 8 + w];
      inj_out[t] = a;
    }
    return;
  }
  // 전역 로드 일괄 발행
  const int row0 = blockIdx.x * 16 + warp * 2 + (lane >> 4);
  const uint4 w = __ldg(reinterpret_cast<const uint4*>(wup + (size_t)row0 * 256) + (lane & 15));
  const float srow = __half2float(__ldg(sup + row0));
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  uint32_t sw = 0, isw = 0;
  const int gi = warp * 128 + 4 * lane;
  if (warp < 2) {
    v = q4c_ld4(lo_rot + gi);
    sw = __ldg(dosign + (gi >> 5));
  }
  if (warp == 0) isw = __ldg(usign + (lane >> 2));
  // hc_mid: H128 역회전 + SiLU(/4)
  if (warp < 2) {
    v = q4c_h128_out_w(v, sw, gi, lane);
    s[gi + 0] = q4c_silu(v.x / 4.0f);
    s[gi + 1] = q4c_silu(v.y / 4.0f);
    s[gi + 2] = q4c_silu(v.z / 4.0f);
    s[gi + 3] = q4c_silu(v.w / 4.0f);
  }
  __syncthreads();
  if (warp == 0) {
    float u[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) u[i] = s[lane * 8 + i];
    q4c_sign_in8_w(u, isw, lane * 8);
    q4c_wht256(u, lane);
    const float sc = 1.0f / sqrtf(256.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i) u[i] *= sc;
    *reinterpret_cast<float4*>(x2 + q4c_swz16(lane * 8)) = make_float4(u[0], u[1], u[2], u[3]);
    *reinterpret_cast<float4*>(x2 + q4c_swz16(lane * 8 + 4)) = make_float4(u[4], u[5], u[6], u[7]);
  }
  __syncthreads();
  float f[16];
  q4c_unpack_u8x16(w, f);
  float a = q4c_dot16_swz(f, x2 + 16 * (lane & 15), lane & 15, 0.f);
  a += __shfl_xor_sync(0xffffffffu, a, 8);
  a += __shfl_xor_sync(0xffffffffu, a, 4);
  a += __shfl_xor_sync(0xffffffffu, a, 2);
  a += __shfl_xor_sync(0xffffffffu, a, 1);
  if ((lane & 15) == 0) gate_rot[row0] = a * srow;
}

// ───────────────────────────── 입력 회전(2048) ─────────────────────────────

// y[b*2048 + i] = S_in·H_in(2048)·x / √2048 (블록 b가 K 방향 2048 구간 1개). grid = K/2048, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_rot_in2048_f32(const float* __restrict__ x, const uint32_t* __restrict__ sign_bits, float* __restrict__ y) {
  __shared__ float sm[2048];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int base = blockIdx.x * 2048 + warp * 256 + lane * 8;
  x += (size_t)blockIdx.y * gridDim.x * 2048;  // 행 간격 = K(= grid.x · 2048)
  y += (size_t)blockIdx.y * gridDim.x * 2048;
  float v[8];
  q4c_ld8(x + base, v);
  q4c_sign_in8(v, sign_bits, base);
  q4c_wht_block<8>(v, warp, lane, sm, 0);
  const float sc = 1.0f / sqrtf(2048.0f);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] *= sc;
  q4c_st8(y + base, v);
}

// ───────────────────────────── GDN 1커널 융합(30층) ─────────────────────────────

// V-헤드 h(블록 1개, 256스레드: 값 차원 vi=t>>1 를 2스레드가 열 절반씩 분담)당 한 번에:
//   qkv_rot/z_rot의 H_out(128)·S_out 역회전 → depthwise conv(k=4, 링버퍼 상태)+SiLU → Q/K L2norm(q *= 1/√128)
//   → g = -exp(A_log)·softplus(a+dt_bias), β = sigmoid(b) → delta-rule(S *= e^g; d=(v-Sk)β; S += d⊗k; o = Sq)
//   → RMSNorm(o)·w · sigmoid(z) → gated_out[h*128 + vi]. 상태 S는 [h][kc(32)][vi(128)][4] 레이아웃(워프 코얼레싱).
// conv 링버퍼: ring[(pos & 15)][8192] = 해당 위치의 conv 입력(원 채널값). pos-1..pos-3 슬롯만 읽고 pos 슬롯에 쓰므로
// K헤드를 공유하는 형제 블록(h, h^1)과 경합이 없다. 슬롯 16개: M≤8 검증창이 쓴 슬롯이 롤백 시 필요한 과거 3슬롯과 겹치지 않는다. grid = 32, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_gdn_step_fused_f32(const float* __restrict__ qkv_rot, const float* __restrict__ z_rot,
                         const float* __restrict__ x, const uint32_t* __restrict__ qkv_osign,
                         const uint32_t* __restrict__ z_osign, const uint16_t* __restrict__ wa,
                         const uint16_t* __restrict__ wb, const uint16_t* __restrict__ conv_w,
                         const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias,
                         const uint16_t* __restrict__ norm_w, float* ring, float* __restrict__ S,
                         const int* __restrict__ meta, float* __restrict__ gated_out) {
  __shared__ float sq[128], sk[128], sv[128], sz[128];
  __shared__ float red[8];
  __shared__ float sab[2];
  const int h = blockIdx.x, kh = h >> 1;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int pos = meta[0];

  if (warp < 4) {
    const float* src;
    const uint32_t* sg;
    int gi0;
    float* dst;
    if (warp == 0) { src = qkv_rot + kh * 128; sg = qkv_osign; gi0 = kh * 128; dst = sq; }
    else if (warp == 1) { src = qkv_rot + 2048 + kh * 128; sg = qkv_osign; gi0 = 2048 + kh * 128; dst = sk; }
    else if (warp == 2) { src = qkv_rot + 4096 + h * 128; sg = qkv_osign; gi0 = 4096 + h * 128; dst = sv; }
    else { src = z_rot + h * 128; sg = z_osign; gi0 = h * 128; dst = sz; }
    float4 v = q4c_ld4(src + lane * 4);
    v = q4c_h128_out(v, sg, gi0, lane);
    *reinterpret_cast<float4*>(dst + lane * 4) = v;
  } else if (warp < 6) {
    // a, b (BF16 [32,2048] · blk_in): 워프 4/5가 헤드 h 행 하나씩
    const uint16_t* w = (warp == 4 ? wa : wb) + (size_t)h * 2048;
    float acc = 0.f;
    for (int c = lane; c < 256; c += 32) {
      float f[8], xv[8];
      q4c_ldbf8(w + c * 8, f);
      q4c_ld8(x + c * 8, xv);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc = fmaf(f[i], xv[i], acc);
    }
    acc = q4c_warp_sum(acc);
    if (lane == 0) sab[warp - 4] = acc;
  }
  __syncthreads();

  // depthwise conv(k=4) + SiLU. 탭 k는 (3-k) 토큰 전 입력. 스레드 t<128이 채널 t(q/k/v 각 1개)를 맡는다.
  float cq = 0.f, ck = 0.f, cv = 0.f;
  if (t < 128) {
    const int cq_ch = kh * 128 + t, ck_ch = 2048 + kh * 128 + t, cv_ch = 4096 + h * 128 + t;
    const float curq = sq[t], curk = sk[t], curv = sv[t];
    float aq = 0.f, ak = 0.f, av = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int back = 3 - k;
      float vq, vk, vv;
      if (back == 0) {
        vq = curq; vk = curk; vv = curv;
      } else {
        const float* r = ring + (size_t)((pos - back) & 15) * 8192;
        vq = r[cq_ch]; vk = r[ck_ch]; vv = r[cv_ch];
      }
      aq += q4c_bf16(conv_w, cq_ch * 4 + k) * vq;
      ak += q4c_bf16(conv_w, ck_ch * 4 + k) * vk;
      av += q4c_bf16(conv_w, cv_ch * 4 + k) * vv;
    }
    cq = q4c_silu(aq);
    ck = q4c_silu(ak);
    cv = q4c_silu(av);
    float* wr = ring + (size_t)(pos & 15) * 8192;
    if ((h & 1) == 0) {
      wr[cq_ch] = curq;
      wr[ck_ch] = curk;
    }
    wr[cv_ch] = curv;
  }
  // Q/K L2norm (t >= 128 은 0을 기여)
  {
    const float qs = q4c_block_sum<256>(cq * cq, red);
    const float ks = q4c_block_sum<256>(ck * ck, red);
    const float iq = 1.0f / sqrtf(qs + Q4L_EPS);
    const float ik = 1.0f / sqrtf(ks + Q4L_EPS);
    cq = cq * iq;
    cq = cq * (1.0f / sqrtf(128.0f));
    ck = ck * ik;
  }
  __syncthreads();
  if (t < 128) {
    sq[t] = cq;
    sk[t] = ck;
    sv[t] = cv;  // conv+SiLU 후 v (delta-rule 입력)
  }
  __syncthreads();

  const float a_v = sab[0], b_v = sab[1];
  const float sp_in = a_v + q4c_bf16(dt_bias, h);
  const float softplus = sp_in > 20.0f ? sp_in : log1pf(expf(sp_in));
  const float g = -expf(q4c_bf16(a_log, h)) * softplus;
  const float decay = expf(g);
  const float beta = q4c_sigmoid(b_v);

  // delta-rule: 스레드 쌍(2vi, 2vi+1)이 값 차원 vi의 행 S[vi][0..127]을 열 절반씩 레지스터에 올린다.
  const int vi = t >> 1, half = t & 1;
  float* Sh = S + (size_t)h * 16384;
  float srow[64];
#pragma unroll
  for (int kc = 0; kc < 16; ++kc) {
    const float4 s4 = *reinterpret_cast<const float4*>(Sh + (half * 16 + kc) * 512 + vi * 4);
    srow[kc * 4 + 0] = s4.x * decay;
    srow[kc * 4 + 1] = s4.y * decay;
    srow[kc * 4 + 2] = s4.z * decay;
    srow[kc * 4 + 3] = s4.w * decay;
  }
  float kv = 0.f;
#pragma unroll
  for (int kc = 0; kc < 16; ++kc) {
    const float4 k4 = *reinterpret_cast<const float4*>(&sk[(half * 16 + kc) * 4]);
    kv = fmaf(srow[kc * 4 + 0], k4.x, kv);
    kv = fmaf(srow[kc * 4 + 1], k4.y, kv);
    kv = fmaf(srow[kc * 4 + 2], k4.z, kv);
    kv = fmaf(srow[kc * 4 + 3], k4.w, kv);
  }
  kv += __shfl_xor_sync(0xffffffffu, kv, 1);
  const float d = (sv[vi] - kv) * beta;
  float o = 0.f;
#pragma unroll
  for (int kc = 0; kc < 16; ++kc) {
    const float4 k4 = *reinterpret_cast<const float4*>(&sk[(half * 16 + kc) * 4]);
    const float4 q4 = *reinterpret_cast<const float4*>(&sq[(half * 16 + kc) * 4]);
    float4 n;
    n.x = fmaf(d, k4.x, srow[kc * 4 + 0]);
    n.y = fmaf(d, k4.y, srow[kc * 4 + 1]);
    n.z = fmaf(d, k4.z, srow[kc * 4 + 2]);
    n.w = fmaf(d, k4.w, srow[kc * 4 + 3]);
    o = fmaf(n.x, q4.x, o);
    o = fmaf(n.y, q4.y, o);
    o = fmaf(n.z, q4.z, o);
    o = fmaf(n.w, q4.w, o);
    *reinterpret_cast<float4*>(Sh + (half * 16 + kc) * 512 + vi * 4) = n;
  }
  o += __shfl_xor_sync(0xffffffffu, o, 1);
  // 게이트 RMSNorm(감마 plain) × sigmoid(z)
  const float ss = q4c_block_sum<256>(half == 0 ? o * o : 0.f, red);
  const float inv = 1.0f / sqrtf(ss / 128.0f + Q4L_EPS);
  if (half == 0) gated_out[h * 128 + vi] = o * inv * q4c_bf16(norm_w, vi) * q4c_sigmoid(sz[vi]);
}

// ───────────────────── GDN 검증창(M≤8 연속 토큰): 상태 비파괴 + 롤백용 캐시 ─────────────────────

// V-헤드 h 블록 1개(256스레드)가 토큰 M개를 한 번에 처리한다. 병렬 단계(역회전·a/b dot·conv·L2norm·RMS 게이트)는
// 토큰 간 독립이라 한 번에 풀고, 델타 규칙 점화식만 상태 S를 레지스터에 올린 채 토큰 순서대로 돈다(블록 배리어 없음).
// 수식·FMA 순서는 `qwen4_gdn_step_fused_f32`(M=1)와 동일하다(토큰 m의 결과가 M=1을 m번 돌린 것과 비트 단위로 같도록).
//  - 상태 S(전역)는 **읽기 전용**: 갱신하지 않는다. 대신 토큰별 (k, v, decay, β)를 `cache`에 저장하고,
//    `qwen4_gdn_replay_f32`가 수락 길이 k만큼만 S를 다시 전진시킨다(롤백 = 재계산, 스냅샷 복사 0).
//  - conv 링(16슬롯): 창 토큰의 원 입력을 ring[(pos+m)&15]에 쓰고, 창 안 과거 탭은 smem에서 읽는다. 창 밖 탭(pos-3..pos-1)은
//    링에서 읽으며 창이 쓰는 슬롯과 겹치지 않으므로(16 ≥ 8+3) 거부된 토큰의 쓰기는 롤백 후에도 해롭지 않다(다음 실행이 덮어쓴다).
// cache 레이아웃(층별): [m][h][258] = k(128) | v(128) | decay | beta.   grid = 32, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_gdn_verify_f32(const float* __restrict__ qkv_rot, const float* __restrict__ z_rot, const float* __restrict__ x,
                     const uint32_t* __restrict__ qkv_osign, const uint32_t* __restrict__ z_osign,
                     const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
                     const uint16_t* __restrict__ conv_w, const uint16_t* __restrict__ a_log,
                     const uint16_t* __restrict__ dt_bias, const uint16_t* __restrict__ norm_w, float* ring,
                     const float* __restrict__ S, const int* __restrict__ meta, float* __restrict__ gated_out,
                     float* __restrict__ cache, int M) {
  __shared__ float sq[8][128], sk[8][128], sv[8][128], sz[8][128], so[8][128];
  __shared__ float redq[8][8], redk[8][8], redg[8][8];
  __shared__ float sab[8][2], sdec[8], sbet[8];
  const int h = blockIdx.x, kh = h >> 1;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int pos = meta[0];

  // ── 병렬 1: 역회전(H128·S_out) 4구간 × M토큰, a/b dot
  for (int j = warp; j < 4 * M; j += 8) {
    const int m = j >> 2, sec = j & 3;
    const float* src;
    const uint32_t* sg;
    int gi0;
    float* dst;
    if (sec == 0) { src = qkv_rot + (size_t)m * 8192 + kh * 128; sg = qkv_osign; gi0 = kh * 128; dst = sq[m]; }
    else if (sec == 1) { src = qkv_rot + (size_t)m * 8192 + 2048 + kh * 128; sg = qkv_osign; gi0 = 2048 + kh * 128; dst = sk[m]; }
    else if (sec == 2) { src = qkv_rot + (size_t)m * 8192 + 4096 + h * 128; sg = qkv_osign; gi0 = 4096 + h * 128; dst = sv[m]; }
    else { src = z_rot + (size_t)m * 4096 + h * 128; sg = z_osign; gi0 = h * 128; dst = sz[m]; }
    float4 v = q4c_ld4(src + lane * 4);
    v = q4c_h128_out(v, sg, gi0, lane);
    *reinterpret_cast<float4*>(dst + lane * 4) = v;
  }
  for (int j = warp; j < 2 * M; j += 8) {
    const int m = j >> 1, which = j & 1;
    const uint16_t* w = (which ? wb : wa) + (size_t)h * 2048;
    const float* xm = x + (size_t)m * 2048;
    float acc = 0.f;
    for (int c = lane; c < 256; c += 32) {
      float f[8], xv[8];
      q4c_ldbf8(w + c * 8, f);
      q4c_ld8(xm + c * 8, xv);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc = fmaf(f[i], xv[i], acc);
    }
    acc = q4c_warp_sum(acc);
    if (lane == 0) sab[m][which] = acc;
  }
  __syncthreads();

  // ── 병렬 2: conv(k=4)+SiLU(채널 t<128, 토큰 전부) + 링 기록 + L2norm
  float cq[8], ck[8], cv[8];
#pragma unroll
  for (int m = 0; m < 8; ++m) { cq[m] = 0.f; ck[m] = 0.f; cv[m] = 0.f; }
  if (t < 128) {
    const int cq_ch = kh * 128 + t, ck_ch = 2048 + kh * 128 + t, cv_ch = 4096 + h * 128 + t;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < M) {
        float aq = 0.f, ak = 0.f, av = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int idx = m - (3 - k);
          float vq, vk, vv;
          if (idx >= 0) {
            vq = sq[idx][t]; vk = sk[idx][t]; vv = sv[idx][t];
          } else {
            const float* r = ring + (size_t)((pos + idx) & 15) * 8192;
            vq = r[cq_ch]; vk = r[ck_ch]; vv = r[cv_ch];
          }
          aq += q4c_bf16(conv_w, cq_ch * 4 + k) * vq;
          ak += q4c_bf16(conv_w, ck_ch * 4 + k) * vk;
          av += q4c_bf16(conv_w, cv_ch * 4 + k) * vv;
        }
        cq[m] = q4c_silu(aq);
        ck[m] = q4c_silu(ak);
        cv[m] = q4c_silu(av);
      }
    }
    // 링 기록(원 입력): 형제 블록(h, h^1)이 q/k 채널을 공유하므로 짝수 h만 쓴다.
    for (int m = 0; m < M; ++m) {
      float* wr = ring + (size_t)((pos + m) & 15) * 8192;
      if ((h & 1) == 0) {
        wr[cq_ch] = sq[m][t];
        wr[ck_ch] = sk[m][t];
      }
      wr[cv_ch] = sv[m][t];
    }
  }
  // 토큰별 Q/K 제곱합(기존 block_sum과 같은 순서: 워프 합 → 워프 0..7 순차 합)
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const float qw = q4c_warp_sum(cq[m] * cq[m]);
    const float kw = q4c_warp_sum(ck[m] * ck[m]);
    if (lane == 0) { redq[warp][m] = qw; redk[warp][m] = kw; }
  }
  if (t < M) {
    const float a_v = sab[t][0], b_v = sab[t][1];
    const float sp_in = a_v + q4c_bf16(dt_bias, h);
    const float softplus = sp_in > 20.0f ? sp_in : log1pf(expf(sp_in));
    const float g = -expf(q4c_bf16(a_log, h)) * softplus;
    const float decay = expf(g);
    sdec[t] = decay;
    sbet[t] = q4c_sigmoid(b_v);
  }
  __syncthreads();
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    float qs = 0.f, ks = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) { qs += redq[w][m]; ks += redk[w][m]; }
    const float iq = 1.0f / sqrtf(qs + Q4L_EPS);
    const float ik = 1.0f / sqrtf(ks + Q4L_EPS);
    cq[m] = cq[m] * iq;
    cq[m] = cq[m] * (1.0f / sqrtf(128.0f));
    ck[m] = ck[m] * ik;
  }
  __syncthreads();  // 모든 스레드가 raw(sq/sk/sv)를 다 읽은 뒤 정규화 값으로 덮어쓴다
  if (t < 128) {
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < M) {
        sq[m][t] = cq[m];
        sk[m][t] = ck[m];
        sv[m][t] = cv[m];
        float* cc = cache + ((size_t)m * 32 + h) * 258;
        cc[t] = ck[m];
        cc[128 + t] = cv[m];
      }
    }
  }
  if (t < M) {
    float* cc = cache + ((size_t)t * 32 + h) * 258;
    cc[256] = sdec[t];
    cc[257] = sbet[t];
  }
  __syncthreads();

  // ── 순차: 델타 규칙(상태 S는 레지스터, 전역에 쓰지 않는다)
  const int vi = t >> 1, half = t & 1;
  const float* Sh = S + (size_t)h * 16384;
  float srow[64];
#pragma unroll
  for (int kc = 0; kc < 16; ++kc) {
    const float4 s4 = *reinterpret_cast<const float4*>(Sh + (half * 16 + kc) * 512 + vi * 4);
    srow[kc * 4 + 0] = s4.x; srow[kc * 4 + 1] = s4.y; srow[kc * 4 + 2] = s4.z; srow[kc * 4 + 3] = s4.w;
  }
  for (int m = 0; m < M; ++m) {
    const float decay = sdec[m], beta = sbet[m];
#pragma unroll
    for (int i = 0; i < 64; ++i) srow[i] *= decay;
    float kv = 0.f;
#pragma unroll
    for (int kc = 0; kc < 16; ++kc) {
      const float4 k4 = *reinterpret_cast<const float4*>(&sk[m][(half * 16 + kc) * 4]);
      kv = fmaf(srow[kc * 4 + 0], k4.x, kv);
      kv = fmaf(srow[kc * 4 + 1], k4.y, kv);
      kv = fmaf(srow[kc * 4 + 2], k4.z, kv);
      kv = fmaf(srow[kc * 4 + 3], k4.w, kv);
    }
    kv += __shfl_xor_sync(0xffffffffu, kv, 1);
    const float d = (sv[m][vi] - kv) * beta;
    float o = 0.f;
#pragma unroll
    for (int kc = 0; kc < 16; ++kc) {
      const float4 k4 = *reinterpret_cast<const float4*>(&sk[m][(half * 16 + kc) * 4]);
      const float4 q4 = *reinterpret_cast<const float4*>(&sq[m][(half * 16 + kc) * 4]);
      float4 n;
      n.x = fmaf(d, k4.x, srow[kc * 4 + 0]);
      n.y = fmaf(d, k4.y, srow[kc * 4 + 1]);
      n.z = fmaf(d, k4.z, srow[kc * 4 + 2]);
      n.w = fmaf(d, k4.w, srow[kc * 4 + 3]);
      o = fmaf(n.x, q4.x, o);
      o = fmaf(n.y, q4.y, o);
      o = fmaf(n.z, q4.z, o);
      o = fmaf(n.w, q4.w, o);
      srow[kc * 4 + 0] = n.x; srow[kc * 4 + 1] = n.y; srow[kc * 4 + 2] = n.z; srow[kc * 4 + 3] = n.w;
    }
    o += __shfl_xor_sync(0xffffffffu, o, 1);
    if (half == 0) so[m][vi] = o;
  }
  __syncthreads();

  // ── 병렬 3: 게이트 RMSNorm × sigmoid(z)
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const float ov = (m < M && half == 0) ? so[m][vi] : 0.f;
    const float w = q4c_warp_sum(ov * ov);
    if (lane == 0) redg[warp][m] = w;
  }
  __syncthreads();
  if (half == 0) {
    for (int m = 0; m < M; ++m) {
      float ss = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) ss += redg[w][m];
      const float inv = 1.0f / sqrtf(ss / 128.0f + Q4L_EPS);
      gated_out[(size_t)m * 4096 + h * 128 + vi] = so[m][vi] * inv * q4c_bf16(norm_w, vi) * q4c_sigmoid(sz[m][vi]);
    }
  }
}

// ───────────────────── Q3 GDN 검증창 3단계 분리(128-CTA S 병렬 + gate·rot 융합) ─────────────────────
// 1단계(prep): 역회전 + a/b dot + conv+SiLU + ring + L2norm → cache(k,v,dec,beta) + q_out + z_out. grid = 32, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_gdn_verify_prep_f32(const float* __restrict__ qkv_rot, const float* __restrict__ z_rot, const float* __restrict__ x,
                          const uint32_t* __restrict__ qkv_osign, const uint32_t* __restrict__ z_osign,
                          const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
                          const uint16_t* __restrict__ conv_w, const uint16_t* __restrict__ a_log,
                          const uint16_t* __restrict__ dt_bias, float* ring, const int* __restrict__ meta,
                          float* __restrict__ q_out, float* __restrict__ z_out, float* __restrict__ cache, int M) {
  __shared__ float sq[8][128], sk[8][128], sv[8][128], sz[8][128];
  __shared__ float redq[8][8], redk[8][8];
  __shared__ float sab[8][2];
  const int h = blockIdx.x, kh = h >> 1;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int pos = meta[0];

  for (int j = warp; j < 4 * M; j += 8) {
    const int m = j >> 2, sec = j & 3;
    const float* src;
    const uint32_t* sg;
    int gi0;
    float* dst;
    if (sec == 0) { src = qkv_rot + (size_t)m * 8192 + kh * 128; sg = qkv_osign; gi0 = kh * 128; dst = sq[m]; }
    else if (sec == 1) { src = qkv_rot + (size_t)m * 8192 + 2048 + kh * 128; sg = qkv_osign; gi0 = 2048 + kh * 128; dst = sk[m]; }
    else if (sec == 2) { src = qkv_rot + (size_t)m * 8192 + 4096 + h * 128; sg = qkv_osign; gi0 = 4096 + h * 128; dst = sv[m]; }
    else { src = z_rot + (size_t)m * 4096 + h * 128; sg = z_osign; gi0 = h * 128; dst = sz[m]; }
    float4 v = q4c_ld4(src + lane * 4);
    v = q4c_h128_out(v, sg, gi0, lane);
    *reinterpret_cast<float4*>(dst + lane * 4) = v;
  }
  for (int j = warp; j < 2 * M; j += 8) {
    const int m = j >> 1, which = j & 1;
    const uint16_t* w = (which ? wb : wa) + (size_t)h * 2048;
    const float* xm = x + (size_t)m * 2048;
    float acc = 0.f;
    for (int c = lane; c < 256; c += 32) {
      float f[8], xv[8];
      q4c_ldbf8(w + c * 8, f);
      q4c_ld8(xm + c * 8, xv);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc = fmaf(f[i], xv[i], acc);
    }
    acc = q4c_warp_sum(acc);
    if (lane == 0) sab[m][which] = acc;
  }
  __syncthreads();

  float cq[8], ck[8], cv[8];
#pragma unroll
  for (int m = 0; m < 8; ++m) { cq[m] = 0.f; ck[m] = 0.f; cv[m] = 0.f; }
  if (t < 128) {
    const int cq_ch = kh * 128 + t, ck_ch = 2048 + kh * 128 + t, cv_ch = 4096 + h * 128 + t;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < M) {
        float aq = 0.f, ak = 0.f, av = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int idx = m - (3 - k);
          float vq, vk, vv;
          if (idx >= 0) {
            vq = sq[idx][t]; vk = sk[idx][t]; vv = sv[idx][t];
          } else {
            const float* r = ring + (size_t)((pos + idx) & 15) * 8192;
            vq = r[cq_ch]; vk = r[ck_ch]; vv = r[cv_ch];
          }
          aq += q4c_bf16(conv_w, cq_ch * 4 + k) * vq;
          ak += q4c_bf16(conv_w, ck_ch * 4 + k) * vk;
          av += q4c_bf16(conv_w, cv_ch * 4 + k) * vv;
        }
        cq[m] = q4c_silu(aq);
        ck[m] = q4c_silu(ak);
        cv[m] = q4c_silu(av);
      }
    }
    for (int m = 0; m < M; ++m) {
      float* wr = ring + (size_t)((pos + m) & 15) * 8192;
      if ((h & 1) == 0) {
        wr[cq_ch] = sq[m][t];
        wr[ck_ch] = sk[m][t];
      }
      wr[cv_ch] = sv[m][t];
      z_out[(size_t)m * 4096 + h * 128 + t] = sz[m][t];
    }
  }
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const float qw = q4c_warp_sum(cq[m] * cq[m]);
    const float kw = q4c_warp_sum(ck[m] * ck[m]);
    if (lane == 0) { redq[warp][m] = qw; redk[warp][m] = kw; }
  }
  if (t < M) {
    const float a_v = sab[t][0], b_v = sab[t][1];
    const float sp_in = a_v + q4c_bf16(dt_bias, h);
    const float softplus = sp_in > 20.0f ? sp_in : log1pf(expf(sp_in));
    const float g = -expf(q4c_bf16(a_log, h)) * softplus;
    float* cc = cache + ((size_t)t * 32 + h) * 258;
    cc[256] = expf(g);
    cc[257] = q4c_sigmoid(b_v);
  }
  __syncthreads();
  if (t < 128) {
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < M) {
        float qs = 0.f, ks = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) { qs += redq[w][m]; ks += redk[w][m]; }
        const float qv = (cq[m] * (1.0f / sqrtf(qs + Q4L_EPS))) * (1.0f / sqrtf(128.0f));
        const float kv = ck[m] * (1.0f / sqrtf(ks + Q4L_EPS));
        q_out[(size_t)m * 4096 + h * 128 + t] = qv;
        float* cc = cache + ((size_t)m * 32 + h) * 258;
        cc[t] = kv;
        cc[128 + t] = cv[m];
      }
    }
  }
}

// 2단계(rec) 본문: V-차원 128을 8분할(grid=(32,8)=256 CTA, block=32=1워프)해 상태 S(60 MB/30층) DRAM 병렬도 8×. 연산 순서 100% 비트 일치.
// COMMIT이면 마지막 토큰까지 전진한 S를 읽은 위치에 그대로 되쓴다(스레드가 자기 원소만 읽고 쓰므로 경합 없음).
// 상태 갱신 산술(decay → kv FMA 순서 → shfl_xor → d → FMA 갱신)은 qwen4_gdn_replay_f32와 같아 S가 비트 동일하다.
template <bool COMMIT>
__device__ __forceinline__ void q4l_gdn_rec_body(const float* S, float* S_w, const float* __restrict__ q_in,
                                                 const float* __restrict__ cache, float* __restrict__ so_out, int M) {
  __shared__ float sq[8][128], sk[8][128], sv[8][16];
  __shared__ float sdec[8], sbet[8];
  const int h = blockIdx.x, v0 = blockIdx.y * 16;
  const int t = threadIdx.x;
  for (int m = 0; m < M; ++m) {
    const float* qi = q_in + (size_t)m * 4096 + h * 128;
    const float* cc = cache + ((size_t)m * 32 + h) * 258;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sq[m][t + i * 32] = qi[t + i * 32];
      sk[m][t + i * 32] = cc[t + i * 32];
    }
    if (t < 16) sv[m][t] = cc[128 + v0 + t];
    if (t == 0) {
      sdec[m] = cc[256];
      sbet[m] = cc[257];
    }
  }
  __syncwarp();
  const int lvi = t >> 1, vi = v0 + lvi, half = t & 1;
  const float* Sh = S + (size_t)h * 16384;
  float srow[64];
#pragma unroll
  for (int kc = 0; kc < 16; ++kc) {
    const float4 s4 = *reinterpret_cast<const float4*>(Sh + (half * 16 + kc) * 512 + vi * 4);
    srow[kc * 4 + 0] = s4.x; srow[kc * 4 + 1] = s4.y; srow[kc * 4 + 2] = s4.z; srow[kc * 4 + 3] = s4.w;
  }
  for (int m = 0; m < M; ++m) {
    const float decay = sdec[m], beta = sbet[m];
#pragma unroll
    for (int i = 0; i < 64; ++i) srow[i] *= decay;
    float kv = 0.f;
#pragma unroll
    for (int kc = 0; kc < 16; ++kc) {
      const float4 k4 = *reinterpret_cast<const float4*>(&sk[m][(half * 16 + kc) * 4]);
      kv = fmaf(srow[kc * 4 + 0], k4.x, kv);
      kv = fmaf(srow[kc * 4 + 1], k4.y, kv);
      kv = fmaf(srow[kc * 4 + 2], k4.z, kv);
      kv = fmaf(srow[kc * 4 + 3], k4.w, kv);
    }
    kv += __shfl_xor_sync(0xffffffffu, kv, 1);
    const float d = (sv[m][lvi] - kv) * beta;
    float o = 0.f;
#pragma unroll
    for (int kc = 0; kc < 16; ++kc) {
      const float4 k4 = *reinterpret_cast<const float4*>(&sk[m][(half * 16 + kc) * 4]);
      const float4 q4 = *reinterpret_cast<const float4*>(&sq[m][(half * 16 + kc) * 4]);
      float4 n;
      n.x = fmaf(d, k4.x, srow[kc * 4 + 0]);
      n.y = fmaf(d, k4.y, srow[kc * 4 + 1]);
      n.z = fmaf(d, k4.z, srow[kc * 4 + 2]);
      n.w = fmaf(d, k4.w, srow[kc * 4 + 3]);
      o = fmaf(n.x, q4.x, o);
      o = fmaf(n.y, q4.y, o);
      o = fmaf(n.z, q4.z, o);
      o = fmaf(n.w, q4.w, o);
      srow[kc * 4 + 0] = n.x; srow[kc * 4 + 1] = n.y; srow[kc * 4 + 2] = n.z; srow[kc * 4 + 3] = n.w;
    }
    o += __shfl_xor_sync(0xffffffffu, o, 1);
    if (half == 0) so_out[(size_t)m * 4096 + h * 128 + vi] = o;
  }
  if (COMMIT) {
    float* Sw = S_w + (size_t)h * 16384;
#pragma unroll
    for (int kc = 0; kc < 16; ++kc) {
      *reinterpret_cast<float4*>(Sw + (half * 16 + kc) * 512 + vi * 4) =
          make_float4(srow[kc * 4 + 0], srow[kc * 4 + 1], srow[kc * 4 + 2], srow[kc * 4 + 3]);
    }
  }
}

extern "C" __global__ void __launch_bounds__(32)
qwen4_gdn_verify_rec_f32(const float* __restrict__ S, const float* __restrict__ q_in,
                         const float* __restrict__ cache, float* __restrict__ so_out, int M) {
  q4l_gdn_rec_body<false>(S, nullptr, q_in, cache, so_out, M);
}

// AR(M=1) 전용 rec + 제자리 커밋: 출력은 검증 rec와 같고 S는 qwen4_gdn_replay_f32(k=M) 결과와 비트 동일하다.
// AR 그래프의 별도 replay 패스(30층 S 60 MiB 재읽기 + 쓰기, 커널 1개)를 없앤다. S는 읽기·쓰기 겸용이라 __restrict__ 없음.
extern "C" __global__ void __launch_bounds__(32)
qwen4_gdn_ar_rec_commit_f32(float* S, const float* __restrict__ q_in, const float* __restrict__ cache,
                            float* __restrict__ so_out, int M) {
  q4l_gdn_rec_body<true>(S, S, q_in, cache, so_out, M);
}

// 3단계(gate+rot 융합): 헤드별 RMSNorm(16스레드 반워프 shfl, 배리어 0) × sigmoid(z) + S_in·H_in(2048).
// grid = (2, M), block = 256. 기존 `qwen4_rot_in2048_f32` 30회 런치 완전 제거.
extern "C" __global__ void __launch_bounds__(256)
qwen4_gdn_gate_rot_f32(const float* __restrict__ so, const float* __restrict__ z, const uint16_t* __restrict__ norm_w,
                       const uint32_t* __restrict__ sign_bits, float* __restrict__ y) {
  __shared__ float sm[2048];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int base = blockIdx.x * 2048 + warp * 256 + lane * 8;
  const int j0 = (t & 15) * 8;
  const size_t row = (size_t)blockIdx.y * 4096;
  float v[8], zv[8], nw[8];
  q4c_ld8(so + row + base, v);
  q4c_ld8(z + row + base, zv);
  q4c_ldbf8(norm_w + j0, nw);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float inv = 1.0f / sqrtf(ss / 128.0f + Q4L_EPS);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = v[i] * inv * nw[i] * q4c_sigmoid(zv[i]);
  q4c_sign_in8(v, sign_bits, base);
  q4c_wht_block<8>(v, warp, lane, sm, 0);
  const float sc = 1.0f / sqrtf(2048.0f);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] *= sc;
  q4c_st8(y + row + base, v);
}

// 수락 길이 k(커널 스칼라 인자)만큼 모든 GDN 층의 상태 S를 비동기 전진(H2D·호스트 sync 0회).
// grid = (32 헤드, n_layers), block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_gdn_replay_k_f32(float* __restrict__ S_all, const float* __restrict__ cache_all, int kacc) {
  __shared__ float skv[8][256];
  __shared__ float sdb[8][2];
  const int h = blockIdx.x, layer = blockIdx.y;
  const int t = threadIdx.x;
  const float* cache = cache_all + (size_t)layer * 8 * 32 * 258;
  for (int m = 0; m < kacc; ++m) {
    skv[m][t] = cache[((size_t)m * 32 + h) * 258 + t];
    if (t < 2) sdb[m][t] = cache[((size_t)m * 32 + h) * 258 + 256 + t];
  }
  __syncthreads();
  const int vi = t >> 1, half = t & 1;
  float* Sh = S_all + (size_t)layer * 32 * 16384 + (size_t)h * 16384;
  float srow[64];
#pragma unroll
  for (int kc = 0; kc < 16; ++kc) {
    const float4 s4 = *reinterpret_cast<const float4*>(Sh + (half * 16 + kc) * 512 + vi * 4);
    srow[kc * 4 + 0] = s4.x; srow[kc * 4 + 1] = s4.y; srow[kc * 4 + 2] = s4.z; srow[kc * 4 + 3] = s4.w;
  }
  for (int m = 0; m < kacc; ++m) {
    const float decay = sdb[m][0], beta = sdb[m][1];
#pragma unroll
    for (int i = 0; i < 64; ++i) srow[i] *= decay;
    float kv = 0.f;
#pragma unroll
    for (int kc = 0; kc < 16; ++kc) {
      const float4 k4 = *reinterpret_cast<const float4*>(&skv[m][(half * 16 + kc) * 4]);
      kv = fmaf(srow[kc * 4 + 0], k4.x, kv);
      kv = fmaf(srow[kc * 4 + 1], k4.y, kv);
      kv = fmaf(srow[kc * 4 + 2], k4.z, kv);
      kv = fmaf(srow[kc * 4 + 3], k4.w, kv);
    }
    kv += __shfl_xor_sync(0xffffffffu, kv, 1);
    const float d = (skv[m][128 + vi] - kv) * beta;
#pragma unroll
    for (int kc = 0; kc < 16; ++kc) {
      const float4 k4 = *reinterpret_cast<const float4*>(&skv[m][(half * 16 + kc) * 4]);
      srow[kc * 4 + 0] = fmaf(d, k4.x, srow[kc * 4 + 0]);
      srow[kc * 4 + 1] = fmaf(d, k4.y, srow[kc * 4 + 1]);
      srow[kc * 4 + 2] = fmaf(d, k4.z, srow[kc * 4 + 2]);
      srow[kc * 4 + 3] = fmaf(d, k4.w, srow[kc * 4 + 3]);
    }
  }
#pragma unroll
  for (int kc = 0; kc < 16; ++kc) {
    *reinterpret_cast<float4*>(Sh + (half * 16 + kc) * 512 + vi * 4) =
        make_float4(srow[kc * 4 + 0], srow[kc * 4 + 1], srow[kc * 4 + 2], srow[kc * 4 + 3]);
  }
}

// 수락 길이 k(meta[2])만큼 모든 GDN 층의 상태 S를 캐시된 (k, v, decay, β)로 전진시킨다(제자리, 롤백/커밋 겸용).
// grid = (32 헤드, n_layers), block = 256. 연산 순서는 `qwen4_gdn_step_fused_f32`의 상태 갱신과 같다(비트 일치).
extern "C" __global__ void __launch_bounds__(256)
qwen4_gdn_replay_f32(float* __restrict__ S_all, const float* __restrict__ cache_all, const int* __restrict__ meta) {
  __shared__ float skv[8][256];
  __shared__ float sdb[8][2];
  const int h = blockIdx.x, layer = blockIdx.y;
  const int t = threadIdx.x;
  const int kacc = meta[2];
  const float* cache = cache_all + (size_t)layer * 8 * 32 * 258;
  for (int m = 0; m < kacc; ++m) {
    skv[m][t] = cache[((size_t)m * 32 + h) * 258 + t];
    if (t < 2) sdb[m][t] = cache[((size_t)m * 32 + h) * 258 + 256 + t];
  }
  __syncthreads();
  const int vi = t >> 1, half = t & 1;
  float* Sh = S_all + (size_t)layer * 32 * 16384 + (size_t)h * 16384;
  float srow[64];
#pragma unroll
  for (int kc = 0; kc < 16; ++kc) {
    const float4 s4 = *reinterpret_cast<const float4*>(Sh + (half * 16 + kc) * 512 + vi * 4);
    srow[kc * 4 + 0] = s4.x; srow[kc * 4 + 1] = s4.y; srow[kc * 4 + 2] = s4.z; srow[kc * 4 + 3] = s4.w;
  }
  for (int m = 0; m < kacc; ++m) {
    const float decay = sdb[m][0], beta = sdb[m][1];
#pragma unroll
    for (int i = 0; i < 64; ++i) srow[i] *= decay;
    float kv = 0.f;
#pragma unroll
    for (int kc = 0; kc < 16; ++kc) {
      const float4 k4 = *reinterpret_cast<const float4*>(&skv[m][(half * 16 + kc) * 4]);
      kv = fmaf(srow[kc * 4 + 0], k4.x, kv);
      kv = fmaf(srow[kc * 4 + 1], k4.y, kv);
      kv = fmaf(srow[kc * 4 + 2], k4.z, kv);
      kv = fmaf(srow[kc * 4 + 3], k4.w, kv);
    }
    kv += __shfl_xor_sync(0xffffffffu, kv, 1);
    const float d = (skv[m][128 + vi] - kv) * beta;
#pragma unroll
    for (int kc = 0; kc < 16; ++kc) {
      const float4 k4 = *reinterpret_cast<const float4*>(&skv[m][(half * 16 + kc) * 4]);
      srow[kc * 4 + 0] = fmaf(d, k4.x, srow[kc * 4 + 0]);
      srow[kc * 4 + 1] = fmaf(d, k4.y, srow[kc * 4 + 1]);
      srow[kc * 4 + 2] = fmaf(d, k4.z, srow[kc * 4 + 2]);
      srow[kc * 4 + 3] = fmaf(d, k4.w, srow[kc * 4 + 3]);
    }
  }
#pragma unroll
  for (int kc = 0; kc < 16; ++kc) {
    float4 n;
    n.x = srow[kc * 4 + 0]; n.y = srow[kc * 4 + 1]; n.z = srow[kc * 4 + 2]; n.w = srow[kc * 4 + 3];
    *reinterpret_cast<float4*>(Sh + (half * 16 + kc) * 512 + vi * 4) = n;
  }
}

// ───────────────────────────── Full Attention(10층): prep + decode ─────────────────────────────

template <int NT>
__device__ __forceinline__ float q4l_block_max(float v, float* sm) {
  v = q4c_warp_max(v);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) sm[warp] = v;
  __syncthreads();
  float r = sm[0];
#pragma unroll
  for (int w = 1; w < NT / 32; ++w) r = fmaxf(r, sm[w]);
  __syncthreads();
  return r;
}

// neox half-split 부분 RoPE(앞 64차원, θ=1e7). 각도는 CPU 참조와 같이 fp64로 계산한다(스택 프레임 0을 위해
// pow/sincos 대신 exp2 + sincospi(범위 축소 후)를 쓴다: 각도 = pos·θ^(-2i/64), 위상 = 각도/π 를 mod 2로 축소).
__device__ __forceinline__ void q4l_rope64(float* v256, int pos, int t) {
  if (t < 32) {
    const double inv = exp2(-((double)t) * (2.0 / 64.0) * 23.253496664211536);  // 1e7^(-2t/64)
    const double ph = ((double)pos * inv) * 0.3183098861837907;                    // 각도/π
    const double r = ph - 2.0 * rint(ph * 0.5);
    double sd, cd;
    sincospi(r, &sd, &cd);
    const float s = (float)sd, c = (float)cd;
    const float a = v256[t], b = v256[t + 32];
    v256[t] = a * c - b * s;
    v256[t + 32] = b * c + a * s;
  }
}

// q_proj([q256|gate256]×16, 회전 기저) 역회전 → q RMSNorm(1+w)+RoPE → q_out, gate → g_out.
// 블록 16,17은 KV 헤드: k RMSNorm(1+w)+RoPE, v → per-token per-head **32차원 그룹별** absmax INT8로 KV 캐시에 기록(+스케일).
// (헤드 전체 1스케일은 RoPE 후 K의 outlier 때문에 오차가 커서 8그룹 스케일로 세분화. kv_mode 1 = FP16 대조.)
// grid = 18, block = 256. KV 레이아웃: kq[(pos*2+kh)*256 + d] int8, ks[(pos*2+kh)*8 + d/32] fp16.
extern "C" __global__ void __launch_bounds__(256)
qwen4_attn_prep_kv_f32(const float* __restrict__ q_rot, const uint32_t* __restrict__ q_osign,
                       const float* __restrict__ k_raw, const float* __restrict__ v_raw,
                       const uint16_t* __restrict__ q_norm, const uint16_t* __restrict__ k_norm,
                       const int* __restrict__ meta, float* __restrict__ q_out, float* __restrict__ g_out,
                       int8_t* __restrict__ kq, __half* __restrict__ ks, int8_t* __restrict__ vq,
                       __half* __restrict__ vs, int kv_mode) {
  __shared__ float sx[256];
  __shared__ float sg[256];
  __shared__ float red[8];
  const int b = blockIdx.x;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int row = blockIdx.y;  // 검증창 행(토큰 위치 = meta[0] + row)
  const int pos = meta[0] + row;
  q_rot += (size_t)row * 8192;
  k_raw += (size_t)row * 512;
  v_raw += (size_t)row * 512;
  q_out += (size_t)row * 4096;
  g_out += (size_t)row * 4096;
  if (b < 16) {
    if (warp < 4) {
      float4 v = q4c_ld4(q_rot + b * 512 + warp * 128 + lane * 4);
      v = q4c_h128_out(v, q_osign, b * 512 + warp * 128, lane);
      float* dst = (warp < 2) ? &sx[warp * 128 + lane * 4] : &sg[(warp - 2) * 128 + lane * 4];
      *reinterpret_cast<float4*>(dst) = v;
    }
    __syncthreads();
    g_out[b * 256 + t] = sg[t];
    const float x = sx[t];
    const float ss = q4c_block_sum<256>(x * x, red);
    const float inv = 1.0f / sqrtf(ss / 256.0f + Q4L_EPS);
    const float xn = x * inv * (1.0f + q4c_bf16(q_norm, t));
    __syncthreads();
    sx[t] = xn;
    __syncthreads();
    q4l_rope64(sx, pos, t);
    __syncthreads();
    q_out[b * 256 + t] = sx[t];
    return;
  }
  const int kh = b - 16;
  {
    const float x = k_raw[kh * 256 + t];
    const float ss = q4c_block_sum<256>(x * x, red);
    const float inv = 1.0f / sqrtf(ss / 256.0f + Q4L_EPS);
    sx[t] = x * inv * (1.0f + q4c_bf16(k_norm, t));
    __syncthreads();
    q4l_rope64(sx, pos, t);
    __syncthreads();
    const float kval = sx[t];
    if (kv_mode == 1) {
      reinterpret_cast<__half*>(kq)[((size_t)pos * 2 + kh) * 256 + t] = __float2half(kval);
    } else {
      const float amax = q4c_warp_max(fabsf(kval));  // 32차원 그룹(워프)별 absmax
      const float scale = amax > 0.f ? amax / 127.0f : 1.0f;
      int q = __float2int_rn(kval / scale);
      q = max(-127, min(127, q));
      kq[((size_t)pos * 2 + kh) * 256 + t] = (int8_t)q;
      if (lane == 0) ks[((size_t)pos * 2 + kh) * 8 + warp] = __float2half(scale);
    }
    __syncthreads();
  }
  {
    const float vval = v_raw[kh * 256 + t];
    if (kv_mode == 1) {
      reinterpret_cast<__half*>(vq)[((size_t)pos * 2 + kh) * 256 + t] = __float2half(vval);
    } else {
      const float amax = q4c_warp_max(fabsf(vval));
      const float scale = amax > 0.f ? amax / 127.0f : 1.0f;
      int q = __float2int_rn(vval / scale);
      q = max(-127, min(127, q));
      vq[((size_t)pos * 2 + kh) * 256 + t] = (int8_t)q;
      if (lane == 0) vs[((size_t)pos * 2 + kh) * 8 + warp] = __float2half(scale);
    }
  }
}

// 인터리브 3D M-RoPE(mrope_section=[11,11,10], dim=64, 32쌍): t%3==1 → H(11개), t%3==2 → W(10개), 나머지 → T(11개).
// pt==ph==pw일 때는 q4l_rope64와 비트 100% 동일.
__device__ __forceinline__ void q4l_mrope64(float* v256, int pt, int ph, int pw, int t) {
  if (t < 32) {
    const int rem = t % 3;
    const int rpos = (rem == 1) ? ph : ((rem == 2) ? pw : pt);
    q4l_rope64(v256, rpos, t);
  }
}

// M-RoPE 지원 Full-Attn prep+KV 저장 커널(기존 qwen4_attn_prep_kv_f32와 동일 레이아웃, spill 0 B).
// - mrope_pos != nullptr: 프리필용 3D 좌표 [M][3](pt, ph, pw) 적용.
// - mrope_pos == nullptr: 디코드용 1D 좌표 (pos + *rope_delta) 적용(텍스트는 *rope_delta==0으로 기존과 비트 동일).
// FAR = true: 위치 pos ≥ near_cap이면 KV를 Far Pinned RAM 가상 기저(kqf..vsf = Far 층 시작 − near_cap × 토큰 바이트)에 쓴다.
// FAR = false 인스턴스는 기존 커널과 같은 본문이다(SASS 비회귀 게이트로 검증).
template <bool FAR>
__device__ __forceinline__ void q4l_prep_kv_mrope_body(const float* __restrict__ q_rot, const uint32_t* __restrict__ q_osign,
                             const float* __restrict__ k_raw, const float* __restrict__ v_raw,
                             const uint16_t* __restrict__ q_norm, const uint16_t* __restrict__ k_norm,
                             const int* __restrict__ meta, float* __restrict__ q_out, float* __restrict__ g_out,
                             int8_t* __restrict__ kq, __half* __restrict__ ks, int8_t* __restrict__ vq,
                             __half* __restrict__ vs, int kv_mode,
                             const int* __restrict__ mrope_pos, const int* __restrict__ rope_delta,
                             int8_t* kqf, __half* ksf, int8_t* vqf, __half* vsf, int near_cap) {
  __shared__ float sx[256];
  __shared__ float sg[256];
  __shared__ float red[8];
  const int b = blockIdx.x;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int row = blockIdx.y;
  const int pos = meta[0] + row;
  if constexpr (FAR) {
    if (pos >= near_cap) { kq = kqf; ks = ksf; vq = vqf; vs = vsf; }
  }
  int pt, ph, pw;
  if (mrope_pos != nullptr) {
    pt = mrope_pos[row * 3 + 0];
    ph = mrope_pos[row * 3 + 1];
    pw = mrope_pos[row * 3 + 2];
  } else {
    const int rp = pos + (rope_delta != nullptr ? *rope_delta : 0);
    pt = rp;
    ph = rp;
    pw = rp;
  }
  q_rot += (size_t)row * 8192;
  k_raw += (size_t)row * 512;
  v_raw += (size_t)row * 512;
  q_out += (size_t)row * 4096;
  g_out += (size_t)row * 4096;
  if (b < 16) {
    if (warp < 4) {
      float4 v = q4c_ld4(q_rot + b * 512 + warp * 128 + lane * 4);
      v = q4c_h128_out(v, q_osign, b * 512 + warp * 128, lane);
      float* dst = (warp < 2) ? &sx[warp * 128 + lane * 4] : &sg[(warp - 2) * 128 + lane * 4];
      *reinterpret_cast<float4*>(dst) = v;
    }
    __syncthreads();
    g_out[b * 256 + t] = sg[t];
    const float x = sx[t];
    const float ss = q4c_block_sum<256>(x * x, red);
    const float inv = 1.0f / sqrtf(ss / 256.0f + Q4L_EPS);
    const float xn = x * inv * (1.0f + q4c_bf16(q_norm, t));
    __syncthreads();
    sx[t] = xn;
    __syncthreads();
    q4l_mrope64(sx, pt, ph, pw, t);
    __syncthreads();
    q_out[b * 256 + t] = sx[t];
    return;
  }
  const int kh = b - 16;
  {
    const float x = k_raw[kh * 256 + t];
    const float ss = q4c_block_sum<256>(x * x, red);
    const float inv = 1.0f / sqrtf(ss / 256.0f + Q4L_EPS);
    sx[t] = x * inv * (1.0f + q4c_bf16(k_norm, t));
    __syncthreads();
    q4l_mrope64(sx, pt, ph, pw, t);
    __syncthreads();
    const float kval = sx[t];
    if (kv_mode == 1) {
      reinterpret_cast<__half*>(kq)[((size_t)pos * 2 + kh) * 256 + t] = __float2half(kval);
    } else {
      const float amax = q4c_warp_max(fabsf(kval));
      const float scale = amax > 0.f ? amax / 127.0f : 1.0f;
      int q = __float2int_rn(kval / scale);
      q = max(-127, min(127, q));
      kq[((size_t)pos * 2 + kh) * 256 + t] = (int8_t)q;
      if (lane == 0) ks[((size_t)pos * 2 + kh) * 8 + warp] = __float2half(scale);
    }
    __syncthreads();
  }
  {
    const float vval = v_raw[kh * 256 + t];
    if (kv_mode == 1) {
      reinterpret_cast<__half*>(vq)[((size_t)pos * 2 + kh) * 256 + t] = __float2half(vval);
    } else {
      const float amax = q4c_warp_max(fabsf(vval));
      const float scale = amax > 0.f ? amax / 127.0f : 1.0f;
      int q = __float2int_rn(vval / scale);
      q = max(-127, min(127, q));
      vq[((size_t)pos * 2 + kh) * 256 + t] = (int8_t)q;
      if (lane == 0) vs[((size_t)pos * 2 + kh) * 8 + warp] = __float2half(scale);
    }
  }
}

extern "C" __global__ void __launch_bounds__(256)
qwen4_attn_prep_kv_mrope_f32(const float* __restrict__ q_rot, const uint32_t* __restrict__ q_osign,
                             const float* __restrict__ k_raw, const float* __restrict__ v_raw,
                             const uint16_t* __restrict__ q_norm, const uint16_t* __restrict__ k_norm,
                             const int* __restrict__ meta, float* __restrict__ q_out, float* __restrict__ g_out,
                             int8_t* __restrict__ kq, __half* __restrict__ ks, int8_t* __restrict__ vq,
                             __half* __restrict__ vs, int kv_mode,
                             const int* __restrict__ mrope_pos, const int* __restrict__ rope_delta) {
  q4l_prep_kv_mrope_body<false>(q_rot, q_osign, k_raw, v_raw, q_norm, k_norm, meta, q_out, g_out, kq, ks, vq, vs, kv_mode,
                                mrope_pos, rope_delta, nullptr, nullptr, nullptr, nullptr, 0);
}

// C4-P2.5A Far Pinned RAM KV: pos < near_cap → VRAM Near(kq..vs), pos ≥ near_cap → Far 가상 기저(kqf..vsf). INT8 KV 전용.
// mrope_pos == nullptr && rope_delta == nullptr이면 qwen4_attn_prep_kv_f32와 비트 동일(1D 위치 = pos).
extern "C" __global__ void __launch_bounds__(256)
qwen4_attn_prep_kv_mrope_far_f32(const float* __restrict__ q_rot, const uint32_t* __restrict__ q_osign,
                                 const float* __restrict__ k_raw, const float* __restrict__ v_raw,
                                 const uint16_t* __restrict__ q_norm, const uint16_t* __restrict__ k_norm,
                                 const int* __restrict__ meta, float* __restrict__ q_out, float* __restrict__ g_out,
                                 int8_t* kq, __half* ks, int8_t* vq, __half* vs, int kv_mode,
                                 const int* __restrict__ mrope_pos, const int* __restrict__ rope_delta,
                                 int8_t* kqf, __half* ksf, int8_t* vqf, __half* vsf, int near_cap) {
  q4l_prep_kv_mrope_body<true>(q_rot, q_osign, k_raw, v_raw, q_norm, k_norm, meta, q_out, g_out, kq, ks, vq, vs, kv_mode,
                               mrope_pos, rope_delta, kqf, ksf, vqf, vsf, near_cap);
}

// 헤드 h(블록 1개, 워프 8개가 토큰을 나눠 맡는 online-softmax) 디코드 어텐션 + sigmoid(gate). n_kv = pos+1.
// out[h*256 + d] = softmax(q·k/16)·v · sigmoid(gate). grid = 16, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_attn_decode_gate_f32(const float* __restrict__ q_in, const float* __restrict__ g_in,
                           const int8_t* __restrict__ kq, const __half* __restrict__ ks,
                           const int8_t* __restrict__ vq, const __half* __restrict__ vs,
                           const int* __restrict__ meta, float* __restrict__ out, int kv_mode) {
  __shared__ float s_m[8], s_l[8];
  __shared__ float s_acc[8][256];
  const int h = blockIdx.x, kh = h >> 3;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int n = meta[0] + 1;
  float q8[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) q8[i] = q_in[h * 256 + lane * 8 + i];
  float m = -INFINITY, l = 0.f;
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
  for (int tk = warp; tk < n; tk += 8) {
    float kf[8], vf[8];
    float ksc = 1.0f, vsc0 = 1.0f;
    if (kv_mode == 1) {
      const size_t row = ((size_t)tk * 2 + kh) * 256 + lane * 8;
      const uint4 kb = *reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(kq) + row);
      const uint4 vb = *reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(vq) + row);
      const __half2* kh2 = reinterpret_cast<const __half2*>(&kb);
      const __half2* vh2 = reinterpret_cast<const __half2*>(&vb);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 a = __half22float2(kh2[i]);
        const float2 b = __half22float2(vh2[i]);
        kf[2 * i] = a.x; kf[2 * i + 1] = a.y;
        vf[2 * i] = b.x; vf[2 * i + 1] = b.y;
      }
    } else {
      const size_t row = ((size_t)tk * 2 + kh) * 256 + lane * 8;
      const uint2 kb = *reinterpret_cast<const uint2*>(kq + row);
      const uint2 vb = *reinterpret_cast<const uint2*>(vq + row);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint32_t wk = i < 4 ? kb.x : kb.y;
        const uint32_t wv = i < 4 ? vb.x : vb.y;
        kf[i] = (float)(int8_t)((wk >> (8 * (i & 3))) & 0xFFu);
        vf[i] = (float)(int8_t)((wv >> (8 * (i & 3))) & 0xFFu);
      }
      ksc = __half2float(__ldg(ks + ((size_t)tk * 2 + kh) * 8 + (lane >> 2)));
      vsc0 = __half2float(__ldg(vs + ((size_t)tk * 2 + kh) * 8 + (lane >> 2)));
    }
    float dot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) dot = fmaf(q8[i], kf[i], dot);
    dot = q4c_warp_sum(dot * ksc);  // 레인(=32차원 그룹 일부)별 K 스케일을 합 전에 곱한다
    const float s = dot * 0.0625f;
    const float mn = fmaxf(m, s);
    const float a = expf(m - mn);
    const float p = expf(s - mn);
    l = l * a + p;
    const float vsc = vsc0 * p;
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

// 검증창(M≤8 쿼리, FP16 KV 전용): 헤드 h 블록 1개가 쿼리 M개를 같은 K/V 로드로 처리한다(가중치 대신 KV를 1회만 읽음).
// 쿼리 m은 토큰 pos+m 위치이므로 tk ≤ pos+m 만 본다(인과 마스크). 각 쿼리의 토큰 방문 순서·online-softmax 연산은 M=1 커널과 같다.
// out[m][h*256 + d]. grid = 16, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_attn_decode_gate_m_f32(const float* __restrict__ q_in, const float* __restrict__ g_in,
                             const __half* __restrict__ kq, const __half* __restrict__ vq,
                             const int* __restrict__ meta, float* __restrict__ out, int M) {
  __shared__ float s_m[8], s_l[8];
  __shared__ float s_acc[8][256];
  const int h = blockIdx.x, kh = h >> 3;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int pos = meta[0];
  const int nmax = pos + M;
  float q8[8][8];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) q8[m][i] = (m < M) ? q_in[(size_t)m * 4096 + h * 256 + lane * 8 + i] : 0.f;
  }
  float mx[8], l[8], acc[8][8];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    mx[m] = -INFINITY;
    l[m] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[m][i] = 0.f;
  }
  for (int tk = warp; tk < nmax; tk += 8) {
    float kf[8], vf[8];
    const size_t row = ((size_t)tk * 2 + kh) * 256 + lane * 8;
    const uint4 kb = *reinterpret_cast<const uint4*>(kq + row);
    const uint4 vb = *reinterpret_cast<const uint4*>(vq + row);
    const __half2* kh2 = reinterpret_cast<const __half2*>(&kb);
    const __half2* vh2 = reinterpret_cast<const __half2*>(&vb);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 a = __half22float2(kh2[i]);
      const float2 b = __half22float2(vh2[i]);
      kf[2 * i] = a.x; kf[2 * i + 1] = a.y;
      vf[2 * i] = b.x; vf[2 * i + 1] = b.y;
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < M && tk <= pos + m) {
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(q8[m][i], kf[i], dot);
        dot = q4c_warp_sum(dot * 1.0f);
        const float sc = dot * 0.0625f;
        const float mn = fmaxf(mx[m], sc);
        const float a = expf(mx[m] - mn);
        const float p = expf(sc - mn);
        l[m] = l[m] * a + p;
        const float vsc = 1.0f * p;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[m][i] = fmaf(vf[i], vsc, acc[m][i] * a);
        mx[m] = mn;
      }
    }
  }
  for (int m = 0; m < M; ++m) {
    float lm = 0.f, mm = 0.f;
    float am[8];
#pragma unroll
    for (int mi = 0; mi < 8; ++mi) {  // 동적 m으로 레지스터 배열을 읽지 않도록 선택 이동
      if (mi == m) {
        lm = l[mi];
        mm = mx[mi];
#pragma unroll
        for (int i = 0; i < 8; ++i) am[i] = acc[mi][i];
      }
    }
    if (lane == 0) { s_m[warp] = mm; s_l[warp] = lm; }
#pragma unroll
    for (int i = 0; i < 8; ++i) s_acc[warp][lane * 8 + i] = am[i];
    __syncthreads();
    float Mx = s_m[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) Mx = fmaxf(Mx, s_m[w]);
    float L = 0.f, A = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float e = (s_m[w] == -INFINITY) ? 0.f : expf(s_m[w] - Mx);
      L = fmaf(e, s_l[w], L);
      A = fmaf(e, s_acc[w][t], A);
    }
    out[(size_t)m * 4096 + h * 256 + t] = (A / L) * q4c_sigmoid(g_in[(size_t)m * 4096 + h * 256 + t]);
    __syncthreads();
  }
}

// 검증창(M≤8 쿼리, 32차원 그룹별 absmax INT8 KV): `qwen4_attn_decode_gate_m_f32`의 INT8 대칭 커널.
// grid = 16, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_attn_decode_gate_m_i8_f32(const float* __restrict__ q_in, const float* __restrict__ g_in,
                                const int8_t* __restrict__ kq, const __half* __restrict__ ks,
                                const int8_t* __restrict__ vq, const __half* __restrict__ vs,
                                const int* __restrict__ meta, float* __restrict__ out, int M) {
  __shared__ float s_m[8], s_l[8];
  __shared__ float s_acc[8][256];
  const int h = blockIdx.x, kh = h >> 3;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int pos = meta[0];
  const int nmax = pos + M;
  float q8[8][8];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) q8[m][i] = (m < M) ? q_in[(size_t)m * 4096 + h * 256 + lane * 8 + i] : 0.f;
  }
  float mx[8], l[8], acc[8][8];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    mx[m] = -INFINITY;
    l[m] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[m][i] = 0.f;
  }
  for (int tk = warp; tk < nmax; tk += 8) {
    float kf[8], vf[8];
    const size_t tk_h = (size_t)tk * 2 + kh;
    const size_t row = tk_h * 256 + lane * 8;
    const uint2 kb = *reinterpret_cast<const uint2*>(kq + row);
    const uint2 vb = *reinterpret_cast<const uint2*>(vq + row);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t wk = i < 4 ? kb.x : kb.y;
      const uint32_t wv = i < 4 ? vb.x : vb.y;
      kf[i] = (float)(int8_t)((wk >> (8 * (i & 3))) & 0xFFu);
      vf[i] = (float)(int8_t)((wv >> (8 * (i & 3))) & 0xFFu);
    }
    const float ksc = __half2float(__ldg(ks + tk_h * 8 + (lane >> 2)));
    const float vsc0 = __half2float(__ldg(vs + tk_h * 8 + (lane >> 2)));
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < M && tk <= pos + m) {
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(q8[m][i], kf[i], dot);
        dot = q4c_warp_sum(dot * ksc);
        const float sc = dot * 0.0625f;
        const float mn = fmaxf(mx[m], sc);
        const float a = expf(mx[m] - mn);
        const float p = expf(sc - mn);
        l[m] = l[m] * a + p;
        const float vsc = vsc0 * p;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[m][i] = fmaf(vf[i], vsc, acc[m][i] * a);
        mx[m] = mn;
      }
    }
  }
  for (int m = 0; m < M; ++m) {
    float lm = 0.f, mm = 0.f;
    float am[8];
#pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
      if (mi == m) {
        lm = l[mi];
        mm = mx[mi];
#pragma unroll
        for (int i = 0; i < 8; ++i) am[i] = acc[mi][i];
      }
    }
    if (lane == 0) { s_m[warp] = mm; s_l[warp] = lm; }
#pragma unroll
    for (int i = 0; i < 8; ++i) s_acc[warp][lane * 8 + i] = am[i];
    __syncthreads();
    float Mx = s_m[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) Mx = fmaxf(Mx, s_m[w]);
    float L = 0.f, A = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float e = (s_m[w] == -INFINITY) ? 0.f : expf(s_m[w] - Mx);
      L = fmaf(e, s_l[w], L);
      A = fmaf(e, s_acc[w][t], A);
    }
    out[(size_t)m * 4096 + h * 256 + t] = (A / L) * q4c_sigmoid(g_in[(size_t)m * 4096 + h * 256 + t]);
    __syncthreads();
  }
}

// ───────────────────────────── PLE(layers.1.ple, 1층만) ─────────────────────────────

// key_proj/value_proj(plain8, 회전 기저) 출력의 H_out·S_out 역회전 → 그룹 RMSNorm(key/query) → 스트림별 부호 sqrt-sigmoid 게이트
// → value·gate → norm_conv → 확장(dilation 3, k=4) conv 히스토리(링 32: M≤8 검증창+과거 9토큰) + SiLU → res += gated + silu(conv).
// 단일 블록 1024스레드(스레드당 연속 8원소). 행 = blockIdx.y(토큰 위치 = meta[0] + 행).
//   mode 0: 융합(M=1) / 1: 앞단(norm_conv 결과를 히스토리에 기록하고 gated를 스크래치에 저장) / 2: 뒷단(히스토리 conv + res 갱신).
//   M>1 검증창은 같은 창의 앞선 토큰 히스토리가 필요하므로 앞단·뒷단을 별도 런치로 나눈다(커널 경계 = 전역 가시성).
extern "C" __global__ void __launch_bounds__(1024)
qwen4_ple_fused_f32(float* __restrict__ res, const float* __restrict__ key_rot, const float* __restrict__ val_rot,
                    const uint32_t* __restrict__ key_osign, const uint32_t* __restrict__ val_osign,
                    const uint16_t* __restrict__ norm_key, const uint16_t* __restrict__ norm_query,
                    const uint16_t* __restrict__ norm_conv, const uint16_t* __restrict__ conv_w, float* hist,
                    const int* __restrict__ meta, float* gated_scratch, int mode) {
  __shared__ float skey[8192];
  __shared__ float sval[2048];
  __shared__ float red[32];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = t >> 8;
  const int e0 = t * 8, j0 = (t & 255) * 8;
  const int pos = meta[0] + blockIdx.y;
  res += (size_t)blockIdx.y * 8192;
  key_rot += (size_t)blockIdx.y * 8192;
  val_rot += (size_t)blockIdx.y * 2048;
  gated_scratch += (size_t)blockIdx.y * 8192;
  float rs[8], gated[8], normed[8];
  q4c_ld8(res + e0, rs);

  if (mode != 2) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int c = warp + r * 32;
      float4 v = q4c_ld4(key_rot + c * 128 + lane * 4);
      v = q4c_h128_out(v, key_osign, c * 128, lane);
      *reinterpret_cast<float4*>(&skey[c * 128 + lane * 4]) = v;
    }
    if (warp < 16) {
      float4 v = q4c_ld4(val_rot + warp * 128 + lane * 4);
      v = q4c_h128_out(v, val_osign, warp * 128, lane);
      *reinterpret_cast<float4*>(&sval[warp * 128 + lane * 4]) = v;
    }
    __syncthreads();

    float key[8], nw[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) key[i] = skey[e0 + i];

    // 그룹(스트림) 합: 워프 8개씩
    auto gsum = [&](float v) -> float {
      v = q4c_warp_sum(v);
      if (lane == 0) red[warp] = v;
      __syncthreads();
      float r = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) r += red[g * 8 + w];
      __syncthreads();
      return r;
    };

    float kn[8], qn[8];
    {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += key[i] * key[i];
      const float inv = 1.0f / sqrtf(gsum(ss) / 2048.0f + Q4L_EPS);
      q4c_ldbf8(norm_key + e0, nw);
#pragma unroll
      for (int i = 0; i < 8; ++i) kn[i] = key[i] * inv * (1.0f + nw[i]);
    }
    {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += rs[i] * rs[i];
      const float inv = 1.0f / sqrtf(gsum(ss) / 2048.0f + Q4L_EPS);
      q4c_ldbf8(norm_query + e0, nw);
#pragma unroll
      for (int i = 0; i < 8; ++i) qn[i] = rs[i] * inv * (1.0f + nw[i]);
    }
    float part = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) part += kn[i] * qn[i];
    const float sc = gsum(part) / sqrtf(2048.0f);
    const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    const float sgn = sc > 0.f ? mag : (sc < 0.f ? -mag : 0.f);
    const float gate = q4c_sigmoid(sgn);
#pragma unroll
    for (int i = 0; i < 8; ++i) gated[i] = sval[j0 + i] * gate;
    {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += gated[i] * gated[i];
      const float inv = 1.0f / sqrtf(gsum(ss) / 2048.0f + Q4L_EPS);
      q4c_ldbf8(norm_conv + e0, nw);
#pragma unroll
      for (int i = 0; i < 8; ++i) normed[i] = gated[i] * inv * (1.0f + nw[i]);
    }
    float* hw = hist + (size_t)(pos & 31) * 8192 + e0;
#pragma unroll
    for (int i = 0; i < 8; ++i) hw[i] = normed[i];  // back>=3 슬롯과 겹치지 않으므로 conv 읽기 전에 써도 안전
    if (mode == 1) {
      q4c_st8(gated_scratch + e0, gated);
      return;
    }
  } else {
    q4c_ld8(gated_scratch + e0, gated);
    q4c_ld8(hist + (size_t)(pos & 31) * 8192 + e0, normed);  // 앞단 런치가 기록한 현재 토큰의 norm_conv 결과
  }

  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int back = (3 - k) * 3;
    if (pos >= back) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float v = (back == 0) ? normed[i] : hist[(size_t)((pos - back) & 31) * 8192 + e0 + i];
        acc[i] += q4c_bf16(conv_w, (e0 + i) * 4 + k) * v;
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) rs[i] += gated[i] + q4c_silu(acc[i]);
  q4c_st8(res + e0, rs);
}

// ───────────────────────────── argmax ─────────────────────────────

// 1단계: 256블록이 로짓을 훑어 (값, 최소 인덱스)를 구한다. grid = 256, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_argmax_part_f32(const float* __restrict__ logits, int n, float* __restrict__ pv, int* __restrict__ pi) {
  __shared__ float wv[8];
  __shared__ int wi[8];
  logits += (size_t)blockIdx.y * n;  // 행(blockIdx.y)별
  pv += blockIdx.y * 256;
  pi += blockIdx.y * 256;
  float bv = -INFINITY;
  int bi = 0x7FFFFFFF;
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
    const float v = logits[i];
    if (v > bv) { bv = v; bi = i; }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float cv = wv[0];
    int ci = wi[0];
    for (int w = 1; w < 8; ++w) {
      if (wv[w] > cv || (wv[w] == cv && wi[w] < ci)) { cv = wv[w]; ci = wi[w]; }
    }
    pv[blockIdx.x] = cv;
    pi[blockIdx.x] = ci;
  }
}

// 2단계: 256개 부분 결과 → next_token(int 1개). grid = 1, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_argmax_final_f32(const float* __restrict__ pv, const int* __restrict__ pi, int* __restrict__ next_tok) {
  __shared__ float wv[8];
  __shared__ int wi[8];
  pv += blockIdx.x * 256;
  pi += blockIdx.x * 256;
  next_tok += blockIdx.x;
  float bv = pv[threadIdx.x];
  int bi = pi[threadIdx.x];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float cv = wv[0];
    int ci = wi[0];
    for (int w = 1; w < 8; ++w) {
      if (wv[w] > cv || (wv[w] == cv && wi[w] < ci)) { cv = wv[w]; ci = wi[w]; }
    }
    next_tok[0] = ci;
  }
}

// ───────────────────────────── Phase Q1: GPU Top-K 로짓 추출 + 페널티 ─────────────────────────────

// 반복/존재 페널티를 로짓에 in-place 적용한다(요청당 페널티 활성 시에만 호출).
// grid = ceil(n_ids/256), block = 256. logits: [rows][vocab].
extern "C" __global__ void __launch_bounds__(256)
qwen4_penalty_repeat_f32(float* __restrict__ logits, int rows, int vocab, const int* __restrict__ ids,
                         int n_ids, float repeat_penalty) {
  const int li = blockIdx.x * 256 + threadIdx.x;
  if (li >= n_ids) return;
  const int tok = ids[li];
  if (tok < 0 || tok >= vocab) return;
  for (int r = 0; r < rows; ++r) {
    float* p = logits + (size_t)r * vocab + tok;
    const float v = *p;
    *p = (v > 0.f) ? (v / repeat_penalty) : (v * repeat_penalty);
  }
}

extern "C" __global__ void __launch_bounds__(256)
qwen4_penalty_presence_f32(float* __restrict__ logits, int rows, int vocab, const int* __restrict__ ids,
                           int n_ids, float presence_penalty) {
  const int li = blockIdx.x * 256 + threadIdx.x;
  if (li >= n_ids) return;
  const int tok = ids[li];
  if (tok < 0 || tok >= vocab) return;
  for (int r = 0; r < rows; ++r) logits[(size_t)r * vocab + tok] -= presence_penalty;
}

// 행별 추가(창 접두) 토큰 페널티. extra_rep/gen: [rows][8], *_n: [rows]. grid = rows, block = 32.
extern "C" __global__ void __launch_bounds__(32)
qwen4_penalty_extra_f32(float* __restrict__ logits, int rows, int vocab, const int* __restrict__ extra_rep,
                        const int* __restrict__ extra_rep_n, const int* __restrict__ extra_gen,
                        const int* __restrict__ extra_gen_n, float repeat_penalty, float presence_penalty) {
  const int r = blockIdx.x;
  if (r >= rows || threadIdx.x != 0) return;
  float* row = logits + (size_t)r * vocab;
  const int nr = extra_rep_n[r];
  for (int i = 0; i < nr; ++i) {
    const int tok = extra_rep[r * 8 + i];
    if (tok < 0 || tok >= vocab) continue;
    const float v = row[tok];
    row[tok] = (v > 0.f) ? (v / repeat_penalty) : (v * repeat_penalty);
  }
  const int ng = extra_gen_n[r];
  for (int i = 0; i < ng; ++i) {
    const int tok = extra_gen[r * 8 + i];
    if (tok < 0 || tok >= vocab) continue;
    row[tok] -= presence_penalty;
  }
}

__device__ __forceinline__ unsigned int q4t_key(float v) {
  if (v != v) return 0x007FFFFFu;  // NaN은 -inf과 동일 취급
  if (v == 0.f) v = 0.f;            // -0/+0 정규화
  const unsigned int b = __float_as_uint(v);
  return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

__device__ __forceinline__ float q4t_unkey(unsigned int k) {
  return (k < 0x80000000u) ? __uint_as_float(~k) : __uint_as_float(k ^ 0x80000000u);
}

#define Q4T_BLOCKS 16
#define Q4T_KMAX 256

// ── Phase Q1 초고속 정확 Top-K (2커널): 블록별 로컬 Top-K → 전역 Top-K ──
// 각 블록이 자기 어휘 구간(약 15.5K)에서 shared radix 3패스로 로컬 Top-K를 뽑는다.
// 전역 Top-K ⊆ 블록별 로컬 Top-K 합집합이므로(16*K 후보) 항상 정확하며 문턱/오버플로가 없다.
// K≤256일 때 16*K≤4096. LSE는 블록별 (max, sum_exp)를 마지막 커널에서 log-sum-exp로 합산한다.

// grid = (16, rows), block = 256.
// local_val/idx: [rows][16][K], block_max/block_sum: [rows][16].
extern "C" __global__ void __launch_bounds__(256)
qwen4_topk_local_f32(const float* __restrict__ logits, int rows, int vocab, int K, float inv_temp,
                     float* __restrict__ local_val, int* __restrict__ local_idx,
                     float* __restrict__ block_max, double* __restrict__ block_sum) {
  __shared__ unsigned int hist[2048];
  __shared__ unsigned int red_u[8];
  __shared__ double red_d[8];
  __shared__ int red_i[8];
  __shared__ float s_bmax;
  __shared__ unsigned int s_prefix, s_mask;
  __shared__ int s_remaining;
  __shared__ unsigned int s_out_cnt;
  __shared__ int s_last;

  const int row = blockIdx.y;
  if (row >= rows) return;
  const int tid = threadIdx.x, nt = blockDim.x, lane = tid & 31, warp = tid >> 5;
  const float* lg = logits + (size_t)row * vocab;
  const int start = blockIdx.x * nt;
  const int stride = gridDim.x * nt;

  for (int b = tid; b < 2048; b += nt) hist[b] = 0u;
  __syncthreads();
  unsigned int kmax = 0u;
  for (int i = start + tid; i < vocab; i += stride) {
    const unsigned int key = q4t_key(lg[i]);
    if (key > kmax) kmax = key;
    atomicAdd(&hist[key >> 21], 1u);
  }
  for (int o = 16; o > 0; o >>= 1) {
    const unsigned int ov = __shfl_xor_sync(0xffffffffu, kmax, o);
    if (ov > kmax) kmax = ov;
  }
  if (lane == 0) red_u[warp] = kmax;
  __syncthreads();
  if (tid == 0) {
    unsigned int m = red_u[0];
    for (int w = 1; w < 8; ++w) if (red_u[w] > m) m = red_u[w];
    s_bmax = q4t_unkey(m);
    block_max[row * Q4T_BLOCKS + blockIdx.x] = s_bmax;
    s_prefix = 0u;
    s_mask = 0u;
    s_remaining = K;
  }
  __syncthreads();
  // pass 0 선택(상위 11비트)
  if (tid == 0) {
    unsigned int cum = 0u;
    int chosen = 0;
    for (int b = 2047; b >= 0; --b) {
      const unsigned int c = hist[b];
      if (cum + c >= (unsigned int)s_remaining) { chosen = b; break; }
      cum += c;
    }
    s_prefix |= ((unsigned int)chosen << 21);
    s_mask |= (0x7FFu << 21);
    s_remaining -= (int)cum;
  }
  __syncthreads();

  // pass 1: 중간 11비트 + 블록 LSE 합
  for (int b = tid; b < 2048; b += nt) hist[b] = 0u;
  __syncthreads();
  double lsum = 0.0;
  const float bmax_scaled = s_bmax * inv_temp;
  {
    const unsigned int pref = s_prefix, msk = s_mask;
    for (int i = start + tid; i < vocab; i += stride) {
      const float v = lg[i];
      const unsigned int key = q4t_key(v);
      if ((key & msk) == pref) atomicAdd(&hist[(key >> 10) & 2047u], 1u);
      const float sc = (v == v) ? (v * inv_temp) : -INFINITY;
      lsum += (double)expf(sc - bmax_scaled);
    }
  }
  for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
  if (lane == 0) red_d[warp] = lsum;
  __syncthreads();
  if (tid == 0) {
    double s = red_d[0];
    for (int w = 1; w < 8; ++w) s += red_d[w];
    block_sum[row * Q4T_BLOCKS + blockIdx.x] = s;
    unsigned int cum = 0u;
    int chosen = 0;
    for (int b = 2047; b >= 0; --b) {
      const unsigned int c = hist[b];
      if (cum + c >= (unsigned int)s_remaining) { chosen = b; break; }
      cum += c;
    }
    s_prefix |= ((unsigned int)chosen << 10);
    s_mask |= (0x7FFu << 10);
    s_remaining -= (int)cum;
  }
  __syncthreads();

  // pass 2: 하위 10비트
  for (int b = tid; b < 1024; b += nt) hist[b] = 0u;
  __syncthreads();
  {
    const unsigned int pref = s_prefix, msk = s_mask;
    for (int i = start + tid; i < vocab; i += stride) {
      const unsigned int key = q4t_key(lg[i]);
      if ((key & msk) == pref) atomicAdd(&hist[key & 1023u], 1u);
    }
  }
  __syncthreads();
  if (tid == 0) {
    unsigned int cum = 0u;
    int chosen = 0;
    for (int b = 1023; b >= 0; --b) {
      const unsigned int c = hist[b];
      if (cum + c >= (unsigned int)s_remaining) { chosen = b; break; }
      cum += c;
    }
    s_prefix |= (unsigned int)chosen;
    s_remaining -= (int)cum;
    s_out_cnt = 0u;
  }
  __syncthreads();

  const unsigned int prefix = s_prefix;
  const int rem = s_remaining;
  float* lv = local_val + ((size_t)row * Q4T_BLOCKS + blockIdx.x) * K;
  int* li = local_idx + ((size_t)row * Q4T_BLOCKS + blockIdx.x) * K;
  // key == prefix 동치군 수를 세어 K 경계 상에 tie가 있는지 판정한다.
  __shared__ unsigned int s_eqcnt;
  if (tid == 0) s_eqcnt = 0u;
  __syncthreads();
  for (int i = start + tid; i < vocab; i += stride) {
    const unsigned int key = q4t_key(lg[i]);
    if (key == prefix) atomicAdd(&s_eqcnt, 1u);
  }
  __syncthreads();
  const bool all_eq = ((int)s_eqcnt == rem);
  for (int i = start + tid; i < vocab; i += stride) {
    const float v = lg[i];
    const unsigned int key = q4t_key(v);
    if (key > prefix || (all_eq && key == prefix)) {
      const unsigned int pos = atomicAdd(&s_out_cnt, 1u);
      if (pos < (unsigned int)K) {
        lv[pos] = v;
        li[pos] = i;
      }
    }
  }
  if (!all_eq) {
    __syncthreads();
    const int base = K - rem;
    int last = -1;
    for (int rep = 0; rep < rem; ++rep) {
      int best = 0x7fffffff;
      for (int i = start + tid; i < vocab; i += stride) {
        if (i > last && i < best && q4t_key(lg[i]) == prefix) best = i;
      }
      for (int o = 16; o > 0; o >>= 1) {
        const int ov = __shfl_xor_sync(0xffffffffu, best, o);
        if (ov < best) best = ov;
      }
      if (lane == 0) red_i[warp] = best;
      __syncthreads();
      if (tid == 0) {
        int m = red_i[0];
        for (int w = 1; w < 8; ++w) if (red_i[w] < m) m = red_i[w];
        s_last = m;
        const int pos = base + rep;
        if (m >= 0 && m < vocab && pos < K) {
          lv[pos] = lg[m];
          li[pos] = m;
        }
      }
      __syncthreads();
      last = s_last;
    }
  }
}

// 256스레드 병렬 히스토그램 내림차순 선택(2048/1024 스텝 직렬 스캔 → 48스텝, 42× 단축, 비트 100% 일치).
template <int NBINS>
__device__ __forceinline__ void q4t_select_bin(const unsigned int* __restrict__ hist, unsigned int* __restrict__ lsum,
                                               unsigned int* __restrict__ wsum, int rem, unsigned int& out_chosen,
                                               unsigned int& out_cum) {
  constexpr int BPT = NBINS / 256;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int b0 = NBINS - 1 - tid * BPT;
  unsigned int s = 0u;
#pragma unroll
  for (int i = 0; i < BPT; ++i) s += hist[b0 - i];
  lsum[tid] = s;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (lane == 0) wsum[warp] = s;
  __syncthreads();
  if (tid == 0) {
    unsigned int cum = 0u;
    int tw = 7;
    for (int w = 0; w < 8; ++w) {
      if (cum + wsum[w] >= (unsigned int)rem) { tw = w; break; }
      cum += wsum[w];
    }
    int tl = 31;
    for (int l = 0; l < 32; ++l) {
      const unsigned int c = lsum[tw * 32 + l];
      if (cum + c >= (unsigned int)rem) { tl = l; break; }
      cum += c;
    }
    const int bstart = NBINS - 1 - (tw * 32 + tl) * BPT;
    int chosen = 0;
    for (int i = 0; i < BPT; ++i) {
      const unsigned int c = hist[bstart - i];
      if (cum + c >= (unsigned int)rem) { chosen = bstart - i; break; }
      cum += c;
    }
    out_chosen = (unsigned int)chosen;
    out_cum = cum;
  }
}

// 고속 1-pass 레지스터 로컬 Top-K (K ≤ 64, vocab ≤ 64*256*16 = 262,144).
// logits[row]를 단 1회 GMEM에서 레지스터 rv[16]로 읽고, LSE·3-pass radix·후보 추출을 100% 레지스터/SMEM으로 처리한다.
// grid = (64, rows), block = 256. local_val/idx: [rows][64][K] (64*K ≤ 4096 = 기존 버퍼 100% 재사용, VRAM 추가 0 B).
#define Q4T_FAST_BLOCKS 64
extern "C" __global__ void __launch_bounds__(256)
qwen4_topk_local_fast_f32(const float* __restrict__ logits, int rows, int vocab, int K, float inv_temp,
                          float* __restrict__ local_val, int* __restrict__ local_idx,
                          float* __restrict__ block_max, double* __restrict__ block_sum) {
  __shared__ unsigned int hist[2048];
  __shared__ unsigned int lsum_s[256];
  __shared__ unsigned int wsum_s[8];
  __shared__ unsigned int red_u[8];
  __shared__ double red_d[8];
  __shared__ int red_i[8];
  __shared__ float s_bmax;
  __shared__ unsigned int s_prefix, s_mask;
  __shared__ int s_remaining;
  __shared__ unsigned int s_out_cnt;
  __shared__ int s_last;
  __shared__ unsigned int s_eqcnt;

  const int row = blockIdx.y;
  if (row >= rows) return;
  const int tid = threadIdx.x, nt = blockDim.x, lane = tid & 31, warp = tid >> 5;
  const float* lg = logits + (size_t)row * vocab;
  const int base = (int)blockIdx.x * 256 + tid;
  const int stride = Q4T_FAST_BLOCKS * 256;

  // 단 1회 GMEM 로드 → 레지스터 rv[16] + 블록 최댓값 kmax
  float rv[16];
  unsigned int kmax = 0u;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int idx = base + j * stride;
    if (idx < vocab) {
      const float v = __ldg(lg + idx);
      rv[j] = v;
      const unsigned int k = q4t_key(v);
      if (k > kmax) kmax = k;
    } else {
      rv[j] = -INFINITY;
    }
  }
  for (int b = tid; b < 2048; b += nt) hist[b] = 0u;
  for (int o = 16; o > 0; o >>= 1) {
    const unsigned int ov = __shfl_xor_sync(0xffffffffu, kmax, o);
    if (ov > kmax) kmax = ov;
  }
  if (lane == 0) red_u[warp] = kmax;
  __syncthreads();
  if (tid == 0) {
    unsigned int m = red_u[0];
    for (int w = 1; w < 8; ++w) if (red_u[w] > m) m = red_u[w];
    s_bmax = q4t_unkey(m);
    block_max[row * Q4T_FAST_BLOCKS + blockIdx.x] = s_bmax;
    s_prefix = 0u;
    s_mask = 0u;
    s_remaining = K;
  }
  __syncthreads();

  // Pass 0 (상위 11비트) + 블록 LSE 합 (전부 레지스터 rv[16], GMEM 읽기 0회!)
  double lsum = 0.0;
  const float bmax_scaled = s_bmax * inv_temp;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int idx = base + j * stride;
    if (idx < vocab) {
      const float v = rv[j];
      const unsigned int key = q4t_key(v);
      atomicAdd(&hist[key >> 21], 1u);
      const float sc = (v == v) ? (v * inv_temp) : -INFINITY;
      lsum += (double)expf(sc - bmax_scaled);
    }
  }
  for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
  if (lane == 0) red_d[warp] = lsum;
  __syncthreads();
  if (tid == 0) {
    double s = red_d[0];
    for (int w = 1; w < 8; ++w) s += red_d[w];
    block_sum[row * Q4T_FAST_BLOCKS + blockIdx.x] = s;
  }
  {
    unsigned int ch = 0u, cm = 0u;
    q4t_select_bin<2048>(hist, lsum_s, wsum_s, s_remaining, ch, cm);
    if (tid == 0) {
      s_prefix |= (ch << 21);
      s_mask |= (0x7FFu << 21);
      s_remaining -= (int)cm;
    }
  }
  __syncthreads();

  // Pass 1 (중간 11비트, 레지스터 전용)
  for (int b = tid; b < 2048; b += nt) hist[b] = 0u;
  __syncthreads();
  {
    const unsigned int pref = s_prefix, msk = s_mask;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      if (base + j * stride < vocab) {
        const unsigned int key = q4t_key(rv[j]);
        if ((key & msk) == pref) atomicAdd(&hist[(key >> 10) & 2047u], 1u);
      }
    }
  }
  __syncthreads();
  {
    unsigned int ch = 0u, cm = 0u;
    q4t_select_bin<2048>(hist, lsum_s, wsum_s, s_remaining, ch, cm);
    if (tid == 0) {
      s_prefix |= (ch << 10);
      s_mask |= (0x7FFu << 10);
      s_remaining -= (int)cm;
    }
  }
  __syncthreads();

  // Pass 2 (하위 10비트, 레지스터 전용)
  for (int b = tid; b < 1024; b += nt) hist[b] = 0u;
  __syncthreads();
  {
    const unsigned int pref = s_prefix, msk = s_mask;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      if (base + j * stride < vocab) {
        const unsigned int key = q4t_key(rv[j]);
        if ((key & msk) == pref) atomicAdd(&hist[key & 1023u], 1u);
      }
    }
  }
  __syncthreads();
  {
    unsigned int ch = 0u, cm = 0u;
    q4t_select_bin<1024>(hist, lsum_s, wsum_s, s_remaining, ch, cm);
    if (tid == 0) {
      s_prefix |= ch;
      s_remaining -= (int)cm;
      s_out_cnt = 0u;
      s_eqcnt = 0u;
    }
  }
  __syncthreads();

  const unsigned int prefix = s_prefix;
  const int rem = s_remaining;
  float* lv = local_val + ((size_t)row * Q4T_FAST_BLOCKS + blockIdx.x) * K;
  int* li = local_idx + ((size_t)row * Q4T_FAST_BLOCKS + blockIdx.x) * K;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    if (base + j * stride < vocab && q4t_key(rv[j]) == prefix) atomicAdd(&s_eqcnt, 1u);
  }
  __syncthreads();
  const bool all_eq = ((int)s_eqcnt == rem);
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int idx = base + j * stride;
    if (idx < vocab) {
      const float v = rv[j];
      const unsigned int key = q4t_key(v);
      if (key > prefix || (all_eq && key == prefix)) {
        const unsigned int pos = atomicAdd(&s_out_cnt, 1u);
        if (pos < (unsigned int)K) {
          lv[pos] = v;
          li[pos] = idx;
        }
      }
    }
  }
  if (!all_eq) {
    __syncthreads();
    const int base_pos = K - rem;
    int last = -1;
    for (int rep = 0; rep < rem; ++rep) {
      int best = 0x7fffffff;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int idx = base + j * stride;
        if (idx < vocab && idx > last && idx < best && q4t_key(rv[j]) == prefix) best = idx;
      }
      for (int o = 16; o > 0; o >>= 1) {
        const int ov = __shfl_xor_sync(0xffffffffu, best, o);
        if (ov < best) best = ov;
      }
      if (lane == 0) red_i[warp] = best;
      __syncthreads();
      if (tid == 0) {
        int m = red_i[0];
        for (int w = 1; w < 8; ++w) if (red_i[w] < m) m = red_i[w];
        s_last = m;
        const int pos = base_pos + rep;
        if (m >= 0 && m < vocab && pos < K) {
          lv[pos] = lg[m];
          li[pos] = m;
        }
      }
      __syncthreads();
      last = s_last;
    }
  }
}

// grid = rows, block = 256. 로컬 후보 nblocks*K에서 전역 Top-K + LSE 결합.
extern "C" __global__ void __launch_bounds__(256)
qwen4_topk_final_f32(int rows, int nblocks, int K, float inv_temp, const float* __restrict__ local_val,
                     const int* __restrict__ local_idx, const float* __restrict__ block_max,
                     const double* __restrict__ block_sum, float* __restrict__ out_val,
                     int* __restrict__ out_idx, float* __restrict__ out_stats) {
  __shared__ unsigned int hist[2048];
  __shared__ unsigned int lsum_s[256];
  __shared__ unsigned int wsum_s[8];
  __shared__ int red_i[8];
  __shared__ unsigned int s_prefix, s_mask;
  __shared__ int s_remaining;
  __shared__ unsigned int s_out_cnt;
  __shared__ int s_last;

  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x, nt = blockDim.x, lane = tid & 31, warp = tid >> 5;
  const int n = nblocks * K;
  const float* lv = local_val + (size_t)row * nblocks * K;
  const int* li = local_idx + (size_t)row * nblocks * K;

  if (tid == 0) {
    float gmax = block_max[row * nblocks];
    for (int b = 1; b < nblocks; ++b) {
      const float m = block_max[row * nblocks + b];
      if (m > gmax) gmax = m;
    }
    double gsum = 0.0;
    for (int b = 0; b < nblocks; ++b) {
      const float bm = block_max[row * nblocks + b];
      gsum += block_sum[row * nblocks + b] * exp((double)(bm - gmax) * (double)inv_temp);
    }
    out_stats[row * 4] = gmax;
    out_stats[row * 4 + 1] = (gsum > 0.0)
        ? (gmax * inv_temp + logf((float)gsum)) : -INFINITY;
    out_stats[row * 4 + 2] = 0.0f;
    out_stats[row * 4 + 3] = (float)n;
    s_prefix = 0u;
    s_mask = 0u;
    s_remaining = K;
    s_out_cnt = 0u;
  }
  for (int b = tid; b < 2048; b += nt) hist[b] = 0u;
  __syncthreads();
  for (int j = tid; j < n; j += nt) {
    const unsigned int key = q4t_key(lv[j]);
    atomicAdd(&hist[key >> 21], 1u);
  }
  __syncthreads();
  {
    unsigned int ch = 0u, cm = 0u;
    q4t_select_bin<2048>(hist, lsum_s, wsum_s, s_remaining, ch, cm);
    if (tid == 0) {
      s_prefix |= (ch << 21);
      s_mask |= (0x7FFu << 21);
      s_remaining = K - (int)cm;
    }
  }
  __syncthreads();
  // pass 1
  for (int b = tid; b < 2048; b += nt) hist[b] = 0u;
  __syncthreads();
  {
    const unsigned int pref = s_prefix, msk = s_mask;
    for (int j = tid; j < n; j += nt) {
      const unsigned int key = q4t_key(lv[j]);
      if ((key & msk) == pref) atomicAdd(&hist[(key >> 10) & 2047u], 1u);
    }
  }
  __syncthreads();
  {
    unsigned int ch = 0u, cm = 0u;
    q4t_select_bin<2048>(hist, lsum_s, wsum_s, s_remaining, ch, cm);
    if (tid == 0) {
      s_prefix |= (ch << 10);
      s_mask |= (0x7FFu << 10);
      s_remaining -= (int)cm;
    }
  }
  __syncthreads();
  // pass 2
  for (int b = tid; b < 1024; b += nt) hist[b] = 0u;
  __syncthreads();
  {
    const unsigned int pref = s_prefix, msk = s_mask;
    for (int j = tid; j < n; j += nt) {
      const unsigned int key = q4t_key(lv[j]);
      if ((key & msk) == pref) atomicAdd(&hist[key & 1023u], 1u);
    }
  }
  __syncthreads();
  {
    unsigned int ch = 0u, cm = 0u;
    q4t_select_bin<1024>(hist, lsum_s, wsum_s, s_remaining, ch, cm);
    if (tid == 0) {
      s_prefix |= ch;
      s_remaining -= (int)cm;
    }
  }
  __syncthreads();
  const unsigned int prefix = s_prefix;
  const int rem = s_remaining;
  __shared__ unsigned int s_eqcnt;
  if (tid == 0) s_eqcnt = 0u;
  __syncthreads();
  for (int j = tid; j < n; j += nt) {
    if (q4t_key(lv[j]) == prefix) atomicAdd(&s_eqcnt, 1u);
  }
  __syncthreads();
  const bool all_eq = ((int)s_eqcnt == rem);
  for (int j = tid; j < n; j += nt) {
    const float v = lv[j];
    const unsigned int key = q4t_key(v);
    if (key > prefix || (all_eq && key == prefix)) {
      const unsigned int pos = atomicAdd(&s_out_cnt, 1u);
      if (pos < (unsigned int)K) {
        out_val[(size_t)row * K + pos] = v;
        out_idx[(size_t)row * K + pos] = li[j];
      }
    }
  }
  if (!all_eq) {
    __syncthreads();
    const int base = K - rem;
    int last = -1;
    for (int rep = 0; rep < rem; ++rep) {
      int best = 0x7fffffff;
      for (int j = tid; j < n; j += nt) {
        const int id = li[j];
        if (id > last && id < best && q4t_key(lv[j]) == prefix) best = id;
      }
      for (int o = 16; o > 0; o >>= 1) {
        const int ov = __shfl_xor_sync(0xffffffffu, best, o);
        if (ov < best) best = ov;
      }
      if (lane == 0) red_i[warp] = best;
      __syncthreads();
      if (tid == 0) {
        int m = red_i[0];
        for (int w = 1; w < 8; ++w) if (red_i[w] < m) m = red_i[w];
        s_last = m;
        const int pos = base + rep;
        if (pos < K) {
          // 로컬 후보에서 해당 ID를 찾는다(희귀 tie 경로).
          for (int j = 0; j < n; ++j) {
            if (li[j] == m) {
              out_val[(size_t)row * K + pos] = lv[j];
              out_idx[(size_t)row * K + pos] = m;
              break;
            }
          }
        }
      }
      __syncthreads();
      last = s_last;
    }
  }
}

// ═════════════════════════════════════════════════════════════════════════════
// Phase B: M≤16 트리 검증창 비선형·상태 커널 (GDN·PLE·FullAttn KV·HC inject + 커밋)
// tree_meta 레이아웃: [0]=pos, [1]=M, [2..18)=parent[16], [18..34)=depth[16],
//   [34..50)=anc_mask[16], [50..66)=snap_load[16], [66..82)=snap_save[16].
// path_meta 레이아웃: [0]=pos, [1]=k_acc(1..8), [2..10)=path[0..8].
// ═════════════════════════════════════════════════════════════════════════════

// 1) HC block_inject M≤16 (inj_w 1회 로드 → 최대 16토큰 dot). grid = 4, block = 512.
extern "C" __global__ void __launch_bounds__(512)
qwen4_hc_inject_m16_f32(const float* __restrict__ xn, const uint16_t* __restrict__ inj_w, float* __restrict__ inj_out,
                        int M) {
  __shared__ float red[16][16];
  const int s = blockIdx.x;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int e0 = t * 16;
  const uint16_t* wp = inj_w + (size_t)s * 8192 + e0;
  float w0[8], w1[8];
  q4c_ldbf8(wp, w0);
  q4c_ldbf8(wp + 8, w1);
  for (int m = 0; m < M; ++m) {
    const float* xp = xn + (size_t)m * 8192 + e0;
    float x0[8], x1[8];
    q4c_ld8(xp, x0);
    q4c_ld8(xp + 8, x1);
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      a = fmaf(w0[i], x0[i], a);
      a = fmaf(w1[i], x1[i], a);
    }
    a = q4c_warp_sum(a);
    if (lane == 0) red[warp][m] = a;
  }
  __syncthreads();
  if (t < M) {
    float a = 0.f;
#pragma unroll
    for (int w = 0; w < 16; ++w) a += red[w][t];
    inj_out[t * 4 + s] = a;
  }
}

// 2) PLE 트리 검증 (layer 1). mode=1: ple_tmp[row][8192]에 norm_conv 저장(hist 미수정), mode=2: parent 따라 dilation-3 conv.
// grid = (1, M), block = 1024.
extern "C" __global__ void __launch_bounds__(1024)
qwen4_ple_fused_tree_f32(float* __restrict__ res, const float* __restrict__ key_rot, const float* __restrict__ val_rot,
                         const uint32_t* __restrict__ key_osign, const uint32_t* __restrict__ val_osign,
                         const uint16_t* __restrict__ norm_key, const uint16_t* __restrict__ norm_query,
                         const uint16_t* __restrict__ norm_conv, const uint16_t* __restrict__ conv_w,
                         const float* __restrict__ hist, float* __restrict__ ple_tmp,
                         const int* __restrict__ tmeta, float* __restrict__ gated_scratch, int mode) {
  __shared__ float skey[8192];
  __shared__ float sval[2048];
  __shared__ float red[32];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = t >> 8;
  const int e0 = t * 8, j0 = (t & 255) * 8;
  const int row = blockIdx.y;
  const int pos0 = tmeta[0];
  const int dep = tmeta[18 + row];
  const int pos = pos0 + dep;
  res += (size_t)row * 8192;
  key_rot += (size_t)row * 8192;
  val_rot += (size_t)row * 2048;
  gated_scratch += (size_t)row * 8192;
  float rs[8], gated[8], normed[8];
  q4c_ld8(res + e0, rs);
  if (mode == 1) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int c = warp + r * 32;
      float4 v = q4c_ld4(key_rot + c * 128 + lane * 4);
      v = q4c_h128_out(v, key_osign, c * 128, lane);
      *reinterpret_cast<float4*>(&skey[c * 128 + lane * 4]) = v;
    }
    if (warp < 16) {
      float4 v = q4c_ld4(val_rot + warp * 128 + lane * 4);
      v = q4c_h128_out(v, val_osign, warp * 128, lane);
      *reinterpret_cast<float4*>(&sval[warp * 128 + lane * 4]) = v;
    }
    __syncthreads();
    float key[8], nw[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) key[i] = skey[e0 + i];
    auto gsum = [&](float v) -> float {
      v = q4c_warp_sum(v);
      if (lane == 0) red[warp] = v;
      __syncthreads();
      float r = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) r += red[g * 8 + w];
      __syncthreads();
      return r;
    };
    float kn[8], qn[8];
    {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += key[i] * key[i];
      const float inv = 1.0f / sqrtf(gsum(ss) / 2048.0f + Q4L_EPS);
      q4c_ldbf8(norm_key + e0, nw);
#pragma unroll
      for (int i = 0; i < 8; ++i) kn[i] = key[i] * inv * (1.0f + nw[i]);
    }
    {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += rs[i] * rs[i];
      const float inv = 1.0f / sqrtf(gsum(ss) / 2048.0f + Q4L_EPS);
      q4c_ldbf8(norm_query + e0, nw);
#pragma unroll
      for (int i = 0; i < 8; ++i) qn[i] = rs[i] * inv * (1.0f + nw[i]);
    }
    float part = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) part += kn[i] * qn[i];
    const float sc = gsum(part) / sqrtf(2048.0f);
    const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    const float sgn = sc > 0.f ? mag : (sc < 0.f ? -mag : 0.f);
    const float gate = q4c_sigmoid(sgn);
#pragma unroll
    for (int i = 0; i < 8; ++i) gated[i] = sval[j0 + i] * gate;
    {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += gated[i] * gated[i];
      const float inv = 1.0f / sqrtf(gsum(ss) / 2048.0f + Q4L_EPS);
      q4c_ldbf8(norm_conv + e0, nw);
#pragma unroll
      for (int i = 0; i < 8; ++i) normed[i] = gated[i] * inv * (1.0f + nw[i]);
    }
    q4c_st8(ple_tmp + (size_t)row * 8192 + e0, normed);
    q4c_st8(gated_scratch + e0, gated);
    return;
  }
  q4c_ld8(gated_scratch + e0, gated);
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int back = (3 - k) * 3;
    if (pos >= back) {
      int node = row;
      int rem = back;
      while (rem > 0 && node >= 0) { node = tmeta[2 + node]; --rem; }
      const float* src = (node >= 0)
                             ? (ple_tmp + (size_t)node * 8192 + e0)
                             : (hist + (size_t)((pos0 - (rem + 1)) & 31) * 8192 + e0);
      float vv[8];
      q4c_ld8(src, vv);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] += q4c_bf16(conv_w, (e0 + i) * 4 + k) * vv[i];
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) rs[i] += gated[i] + q4c_silu(acc[i]);
  q4c_st8(res + e0, rs);
}

// PLE 트리 수락 경로 커밋: ple_tmp[path[d]] → ple_hist[(pos+d)&31]. grid = 8, block = 1024.
extern "C" __global__ void __launch_bounds__(1024)
qwen4_ple_commit_tree_f32(const float* __restrict__ ple_tmp, float* __restrict__ hist, const int* __restrict__ pmeta) {
  const int d = blockIdx.x;
  const int kacc = pmeta[1];
  if (d >= kacc) return;
  const int pos = pmeta[0] + d;
  const int node = pmeta[2 + d];
  const int e0 = threadIdx.x * 8;
  float v[8];
  q4c_ld8(ple_tmp + (size_t)node * 8192 + e0, v);
  q4c_st8(hist + (size_t)(pos & 31) * 8192 + e0, v);
}

// 3) GDN 트리 검증 1단계(prep): 16노드 역회전 + a/b + parent 기반 4-tap conv(ring 무오염, raw_tree 기록) + L2norm.
// grid = 32, block = 256. SMEM = 25 KiB, spill 0 B.
extern "C" __global__ void __launch_bounds__(256)
qwen4_gdn_verify_prep_tree_f32(const float* __restrict__ qkv_rot, const float* __restrict__ z_rot,
                               const float* __restrict__ x, const uint32_t* __restrict__ qkv_osign,
                               const uint32_t* __restrict__ z_osign, const uint16_t* __restrict__ wa,
                               const uint16_t* __restrict__ wb, const uint16_t* __restrict__ conv_w,
                               const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias,
                               const float* __restrict__ ring, float* __restrict__ raw_tree,
                               const int* __restrict__ tmeta, float* __restrict__ q_out,
                               float* __restrict__ z_out, float* __restrict__ cache, int M) {
  __shared__ float sq[16][128], sk[16][128], sv[16][128];
  __shared__ float redq[8], redk[8];
  __shared__ float sab[16][2];
  __shared__ int s_par[16];
  const int h = blockIdx.x, kh = h >> 1;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int pos0 = tmeta[0];
  if (t < 16) s_par[t] = tmeta[2 + t];
  for (int j = warp; j < 4 * M; j += 8) {
    const int m = j >> 2, sec = j & 3;
    const float* src;
    const uint32_t* sg;
    int gi0;
    float* dst;
    if (sec == 0) { src = qkv_rot + (size_t)m * 8192 + kh * 128; sg = qkv_osign; gi0 = kh * 128; dst = sq[m]; }
    else if (sec == 1) { src = qkv_rot + (size_t)m * 8192 + 2048 + kh * 128; sg = qkv_osign; gi0 = 2048 + kh * 128; dst = sk[m]; }
    else if (sec == 2) { src = qkv_rot + (size_t)m * 8192 + 4096 + h * 128; sg = qkv_osign; gi0 = 4096 + h * 128; dst = sv[m]; }
    else { src = z_rot + (size_t)m * 4096 + h * 128; sg = z_osign; gi0 = h * 128; dst = z_out + (size_t)m * 4096 + h * 128; }
    float4 v = q4c_ld4(src + lane * 4);
    v = q4c_h128_out(v, sg, gi0, lane);
    *reinterpret_cast<float4*>(dst + lane * 4) = v;
  }
  for (int j = warp; j < 2 * M; j += 8) {
    const int m = j >> 1, which = j & 1;
    const uint16_t* w = (which ? wb : wa) + (size_t)h * 2048;
    const float* xm = x + (size_t)m * 2048;
    float acc = 0.f;
    for (int c = lane; c < 256; c += 32) {
      float f[8], xv[8];
      q4c_ldbf8(w + c * 8, f);
      q4c_ld8(xm + c * 8, xv);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc = fmaf(f[i], xv[i], acc);
    }
    acc = q4c_warp_sum(acc);
    if (lane == 0) sab[m][which] = acc;
  }
  __syncthreads();
  const int cq_ch = kh * 128 + t, ck_ch = 2048 + kh * 128 + t, cv_ch = 4096 + h * 128 + t;
  if (t < M) {
    const float a_v = sab[t][0], b_v = sab[t][1];
    const float sp_in = a_v + q4c_bf16(dt_bias, h);
    const float softplus = sp_in > 20.0f ? sp_in : log1pf(expf(sp_in));
    const float g = -expf(q4c_bf16(a_log, h)) * softplus;
    float* cc = cache + ((size_t)t * 32 + h) * 258;
    cc[256] = expf(g);
    cc[257] = q4c_sigmoid(b_v);
  }
  for (int m = 0; m < M; ++m) {
    float cqv = 0.f, ckv = 0.f, cvv = 0.f;
    if (t < 128) {
      int anc[4];
      int cur = m;
      int past = 0;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        if (cur >= 0) { anc[3 - b] = cur; cur = s_par[cur]; }
        else { ++past; anc[3 - b] = -past; }
      }
      float aq = 0.f, ak = 0.f, av = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int idx = anc[k];
        float vq, vk, vv;
        if (idx >= 0) {
          vq = sq[idx][t]; vk = sk[idx][t]; vv = sv[idx][t];
        } else {
          const float* r = ring + (size_t)((pos0 + idx) & 15) * 8192;
          vq = r[cq_ch]; vk = r[ck_ch]; vv = r[cv_ch];
        }
        aq += q4c_bf16(conv_w, cq_ch * 4 + k) * vq;
        ak += q4c_bf16(conv_w, ck_ch * 4 + k) * vk;
        av += q4c_bf16(conv_w, cv_ch * 4 + k) * vv;
      }
      cqv = q4c_silu(aq);
      ckv = q4c_silu(ak);
      cvv = q4c_silu(av);
      float* wr = raw_tree + (size_t)m * 8192;
      if ((h & 1) == 0) { wr[cq_ch] = sq[m][t]; wr[ck_ch] = sk[m][t]; }
      wr[cv_ch] = sv[m][t];
    }
    const float qw = q4c_warp_sum(cqv * cqv);
    const float kw = q4c_warp_sum(ckv * ckv);
    if (lane == 0) { redq[warp] = qw; redk[warp] = kw; }
    __syncthreads();
    if (t < 128) {
      float qs = 0.f, ks = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) { qs += redq[w]; ks += redk[w]; }
      q_out[(size_t)m * 4096 + h * 128 + t] = (cqv * (1.0f / sqrtf(qs + Q4L_EPS))) * (1.0f / sqrtf(128.0f));
      float* cc = cache + ((size_t)m * 32 + h) * 258;
      cc[t] = ckv * (1.0f / sqrtf(ks + Q4L_EPS));
      cc[128 + t] = cvv;
    }
    __syncthreads();
  }
}

// 4) GDN 트리 검증 2단계(rec): 위상 순서 m=0..M-1, 분기점만 8슬롯 스냅샷(30층 공유 16 MiB)으로 저장/복원.
// grid = (32, 8), block = 32. SMEM = 17.1 KiB, srow[64] 그대로(spill 0 B).
extern "C" __global__ void __launch_bounds__(32)
qwen4_gdn_verify_rec_tree_f32(const float* __restrict__ S, float* __restrict__ S_snap,
                              const float* __restrict__ q_in, const float* __restrict__ cache,
                              const int* __restrict__ tmeta, float* __restrict__ so_out, int M) {
  __shared__ float sq[16][128], sk[16][128], sv[16][16];
  __shared__ float sdec[16], sbet[16];
  const int h = blockIdx.x, v0 = blockIdx.y * 16;
  const int t = threadIdx.x;
  for (int m = 0; m < M; ++m) {
    const float* qi = q_in + (size_t)m * 4096 + h * 128;
    const float* cc = cache + ((size_t)m * 32 + h) * 258;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sq[m][t + i * 32] = qi[t + i * 32];
      sk[m][t + i * 32] = cc[t + i * 32];
    }
    if (t < 16) sv[m][t] = cc[128 + v0 + t];
    if (t == 0) { sdec[m] = cc[256]; sbet[m] = cc[257]; }
  }
  __syncwarp();
  const int lvi = t >> 1, vi = v0 + lvi, half = t & 1;
  const float* Sh = S + (size_t)h * 16384;
  float srow[64];
  for (int m = 0; m < M; ++m) {
    const int ld = tmeta[50 + m];
    if (ld == -2) {
#pragma unroll
      for (int kc = 0; kc < 16; ++kc) {
        const float4 s4 = *reinterpret_cast<const float4*>(Sh + (half * 16 + kc) * 512 + vi * 4);
        srow[kc * 4 + 0] = s4.x; srow[kc * 4 + 1] = s4.y; srow[kc * 4 + 2] = s4.z; srow[kc * 4 + 3] = s4.w;
      }
    } else if (ld >= 0) {
      const float* Sn = S_snap + ((size_t)ld * 32 + h) * 16384;
#pragma unroll
      for (int kc = 0; kc < 16; ++kc) {
        const float4 s4 = *reinterpret_cast<const float4*>(Sn + (half * 16 + kc) * 512 + vi * 4);
        srow[kc * 4 + 0] = s4.x; srow[kc * 4 + 1] = s4.y; srow[kc * 4 + 2] = s4.z; srow[kc * 4 + 3] = s4.w;
      }
    }
    const float decay = sdec[m], beta = sbet[m];
#pragma unroll
    for (int i = 0; i < 64; ++i) srow[i] *= decay;
    float kv = 0.f;
#pragma unroll
    for (int kc = 0; kc < 16; ++kc) {
      const float4 k4 = *reinterpret_cast<const float4*>(&sk[m][(half * 16 + kc) * 4]);
      kv = fmaf(srow[kc * 4 + 0], k4.x, kv);
      kv = fmaf(srow[kc * 4 + 1], k4.y, kv);
      kv = fmaf(srow[kc * 4 + 2], k4.z, kv);
      kv = fmaf(srow[kc * 4 + 3], k4.w, kv);
    }
    kv += __shfl_xor_sync(0xffffffffu, kv, 1);
    const float d = (sv[m][lvi] - kv) * beta;
    float o = 0.f;
#pragma unroll
    for (int kc = 0; kc < 16; ++kc) {
      const float4 k4 = *reinterpret_cast<const float4*>(&sk[m][(half * 16 + kc) * 4]);
      const float4 q4 = *reinterpret_cast<const float4*>(&sq[m][(half * 16 + kc) * 4]);
      float4 n;
      n.x = fmaf(d, k4.x, srow[kc * 4 + 0]);
      n.y = fmaf(d, k4.y, srow[kc * 4 + 1]);
      n.z = fmaf(d, k4.z, srow[kc * 4 + 2]);
      n.w = fmaf(d, k4.w, srow[kc * 4 + 3]);
      o = fmaf(n.x, q4.x, o); o = fmaf(n.y, q4.y, o);
      o = fmaf(n.z, q4.z, o); o = fmaf(n.w, q4.w, o);
      srow[kc * 4 + 0] = n.x; srow[kc * 4 + 1] = n.y; srow[kc * 4 + 2] = n.z; srow[kc * 4 + 3] = n.w;
    }
    o += __shfl_xor_sync(0xffffffffu, o, 1);
    if (half == 0) so_out[(size_t)m * 4096 + h * 128 + vi] = o;
    const int sv_slot = tmeta[66 + m];
    if (sv_slot >= 0) {
      float* Sn = S_snap + ((size_t)sv_slot * 32 + h) * 16384;
#pragma unroll
      for (int kc = 0; kc < 16; ++kc) {
        *reinterpret_cast<float4*>(Sn + (half * 16 + kc) * 512 + vi * 4) =
            make_float4(srow[kc * 4 + 0], srow[kc * 4 + 1], srow[kc * 4 + 2], srow[kc * 4 + 3]);
      }
    }
  }
}

// 5) GDN 트리 수락 경로 커밋: 수락 경로 path[0..kacc]의 상태 S 재생 + conv 링 기록. grid = (32, n_gdn), block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_gdn_commit_tree_f32(float* __restrict__ S_all, const float* __restrict__ cache_all,
                          float* __restrict__ ring_all, const float* __restrict__ raw_tree_all,
                          const int* __restrict__ pmeta, int max_m) {
  __shared__ float skv[8][256];
  __shared__ float sdb[8][2];
  const int h = blockIdx.x, layer = blockIdx.y;
  const int t = threadIdx.x;
  const int pos0 = pmeta[0];
  const int kacc = pmeta[1];
  const float* cache = cache_all + (size_t)layer * max_m * 32 * 258;
  for (int d = 0; d < kacc; ++d) {
    const int node = pmeta[2 + d];
    skv[d][t] = cache[((size_t)node * 32 + h) * 258 + t];
    if (t < 2) sdb[d][t] = cache[((size_t)node * 32 + h) * 258 + 256 + t];
  }
  if (t < 128) {
    const int kh = h >> 1;
    const int cq_ch = kh * 128 + t, ck_ch = 2048 + kh * 128 + t, cv_ch = 4096 + h * 128 + t;
    float* ring = ring_all + (size_t)layer * 16 * 8192;
    const float* raw = raw_tree_all + (size_t)layer * max_m * 8192;
    for (int d = 0; d < kacc; ++d) {
      const int node = pmeta[2 + d];
      float* dst = ring + (size_t)((pos0 + d) & 15) * 8192;
      const float* src = raw + (size_t)node * 8192;
      if ((h & 1) == 0) { dst[cq_ch] = src[cq_ch]; dst[ck_ch] = src[ck_ch]; }
      dst[cv_ch] = src[cv_ch];
    }
  }
  __syncthreads();
  const int vi = t >> 1, half = t & 1;
  float* Sh = S_all + (size_t)layer * 32 * 16384 + (size_t)h * 16384;
  float srow[64];
#pragma unroll
  for (int kc = 0; kc < 16; ++kc) {
    const float4 s4 = *reinterpret_cast<const float4*>(Sh + (half * 16 + kc) * 512 + vi * 4);
    srow[kc * 4 + 0] = s4.x; srow[kc * 4 + 1] = s4.y; srow[kc * 4 + 2] = s4.z; srow[kc * 4 + 3] = s4.w;
  }
  for (int d = 0; d < kacc; ++d) {
    const float decay = sdb[d][0], beta = sdb[d][1];
#pragma unroll
    for (int i = 0; i < 64; ++i) srow[i] *= decay;
    float kv = 0.f;
#pragma unroll
    for (int kc = 0; kc < 16; ++kc) {
      const float4 k4 = *reinterpret_cast<const float4*>(&skv[d][(half * 16 + kc) * 4]);
      kv = fmaf(srow[kc * 4 + 0], k4.x, kv);
      kv = fmaf(srow[kc * 4 + 1], k4.y, kv);
      kv = fmaf(srow[kc * 4 + 2], k4.z, kv);
      kv = fmaf(srow[kc * 4 + 3], k4.w, kv);
    }
    kv += __shfl_xor_sync(0xffffffffu, kv, 1);
    const float dd = (skv[d][128 + vi] - kv) * beta;
#pragma unroll
    for (int kc = 0; kc < 16; ++kc) {
      const float4 k4 = *reinterpret_cast<const float4*>(&skv[d][(half * 16 + kc) * 4]);
      srow[kc * 4 + 0] = fmaf(dd, k4.x, srow[kc * 4 + 0]);
      srow[kc * 4 + 1] = fmaf(dd, k4.y, srow[kc * 4 + 1]);
      srow[kc * 4 + 2] = fmaf(dd, k4.z, srow[kc * 4 + 2]);
      srow[kc * 4 + 3] = fmaf(dd, k4.w, srow[kc * 4 + 3]);
    }
  }
#pragma unroll
  for (int kc = 0; kc < 16; ++kc) {
    *reinterpret_cast<float4*>(Sh + (half * 16 + kc) * 512 + vi * 4) =
        make_float4(srow[kc * 4 + 0], srow[kc * 4 + 1], srow[kc * 4 + 2], srow[kc * 4 + 3]);
  }
}

// 6) FullAttn 트리 KV 준비: RoPE 위치 = pos0 + depth[row], K/V는 임시 16행 스크래치(tmp_kq/ks/vq/vs)에 저장(정규 KV 무오염).
// grid = (18, M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_attn_prep_kv_tree_f32(const float* __restrict__ q_rot, const uint32_t* __restrict__ q_osign,
                            const float* __restrict__ k_raw, const float* __restrict__ v_raw,
                            const uint16_t* __restrict__ q_norm, const uint16_t* __restrict__ k_norm,
                            const int* __restrict__ tmeta, float* __restrict__ q_out, float* __restrict__ g_out,
                            int8_t* __restrict__ tmp_kq, __half* __restrict__ tmp_ks,
                            int8_t* __restrict__ tmp_vq, __half* __restrict__ tmp_vs, int kv_mode) {
  __shared__ float sx[256];
  __shared__ float sg[256];
  __shared__ float red[8];
  const int b = blockIdx.x, row = blockIdx.y;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int pos = tmeta[0] + tmeta[18 + row];
  q_rot += (size_t)row * 8192;
  k_raw += (size_t)row * 512;
  v_raw += (size_t)row * 512;
  q_out += (size_t)row * 4096;
  g_out += (size_t)row * 4096;
  if (b < 16) {
    if (warp < 4) {
      float4 v = q4c_ld4(q_rot + b * 512 + warp * 128 + lane * 4);
      v = q4c_h128_out(v, q_osign, b * 512 + warp * 128, lane);
      float* dst = (warp < 2) ? &sx[warp * 128 + lane * 4] : &sg[(warp - 2) * 128 + lane * 4];
      *reinterpret_cast<float4*>(dst) = v;
    }
    __syncthreads();
    g_out[b * 256 + t] = sg[t];
    const float x = sx[t];
    const float ss = q4c_block_sum<256>(x * x, red);
    const float inv = 1.0f / sqrtf(ss / 256.0f + Q4L_EPS);
    sx[t] = x * inv * (1.0f + q4c_bf16(q_norm, t));
    __syncthreads();
    q4l_rope64(sx, pos, t);
    __syncthreads();
    q_out[b * 256 + t] = sx[t];
    return;
  }
  const int kh = b - 16;
  {
    const float x = k_raw[kh * 256 + t];
    const float ss = q4c_block_sum<256>(x * x, red);
    const float inv = 1.0f / sqrtf(ss / 256.0f + Q4L_EPS);
    sx[t] = x * inv * (1.0f + q4c_bf16(k_norm, t));
    __syncthreads();
    q4l_rope64(sx, pos, t);
    __syncthreads();
    const float kval = sx[t];
    if (kv_mode == 1) {
      reinterpret_cast<__half*>(tmp_kq)[((size_t)row * 2 + kh) * 256 + t] = __float2half(kval);
    } else {
      const float amax = q4c_warp_max(fabsf(kval));
      const float scale = amax > 0.f ? amax / 127.0f : 1.0f;
      int q = max(-127, min(127, __float2int_rn(kval / scale)));
      tmp_kq[((size_t)row * 2 + kh) * 256 + t] = (int8_t)q;
      if (lane == 0) tmp_ks[((size_t)row * 2 + kh) * 8 + warp] = __float2half(scale);
    }
    __syncthreads();
  }
  {
    const float vval = v_raw[kh * 256 + t];
    if (kv_mode == 1) {
      reinterpret_cast<__half*>(tmp_vq)[((size_t)row * 2 + kh) * 256 + t] = __float2half(vval);
    } else {
      const float amax = q4c_warp_max(fabsf(vval));
      const float scale = amax > 0.f ? amax / 127.0f : 1.0f;
      int q = max(-127, min(127, __float2int_rn(vval / scale)));
      tmp_vq[((size_t)row * 2 + kh) * 256 + t] = (int8_t)q;
      if (lane == 0) tmp_vs[((size_t)row * 2 + kh) * 8 + warp] = __float2half(scale);
    }
  }
}

// 7) FullAttn 트리 KV 커밋: 10층 × 수락 경로 path[0..kacc]의 tmp KV → 정규 KV 위치 pos..pos+kacc-1 복사.
// grid = (n_attn, 8), block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_attn_kv_commit_tree_f32(const int8_t* __restrict__ tmp_kq, const __half* __restrict__ tmp_ks,
                              const int8_t* __restrict__ tmp_vq, const __half* __restrict__ tmp_vs,
                              int8_t* __restrict__ kq, __half* __restrict__ ks,
                              int8_t* __restrict__ vq, __half* __restrict__ vs,
                              const int* __restrict__ pmeta, int max_ctx, int kv_mode) {
  const int ai = blockIdx.x, d = blockIdx.y, t = threadIdx.x;
  const int kacc = pmeta[1];
  if (d >= kacc) return;
  const int pos = pmeta[0] + d;
  const int node = pmeta[2 + d];
  if (kv_mode == 1) {
    const __half* sk = reinterpret_cast<const __half*>(tmp_kq) + ((size_t)ai * 16 + node) * 512;
    const __half* sv = reinterpret_cast<const __half*>(tmp_vq) + ((size_t)ai * 16 + node) * 512;
    __half* dk = reinterpret_cast<__half*>(kq) + ((size_t)ai * max_ctx + pos) * 512;
    __half* dv = reinterpret_cast<__half*>(vq) + ((size_t)ai * max_ctx + pos) * 512;
    dk[t] = sk[t]; dk[t + 256] = sk[t + 256];
    dv[t] = sv[t]; dv[t + 256] = sv[t + 256];
  } else {
    const int8_t* sk = tmp_kq + ((size_t)ai * 16 + node) * 512;
    const int8_t* sv = tmp_vq + ((size_t)ai * 16 + node) * 512;
    int8_t* dk = kq + ((size_t)ai * max_ctx + pos) * 512;
    int8_t* dv = vq + ((size_t)ai * max_ctx + pos) * 512;
    dk[t] = sk[t]; dk[t + 256] = sk[t + 256];
    dv[t] = sv[t]; dv[t + 256] = sv[t + 256];
    if (t < 16) {
      ks[((size_t)ai * max_ctx + pos) * 16 + t] = tmp_ks[((size_t)ai * 16 + node) * 16 + t];
      vs[((size_t)ai * max_ctx + pos) * 16 + t] = tmp_vs[((size_t)ai * 16 + node) * 16 + t];
    }
  }
}

// 8) DFlash2 수락 경로 탭 수집: taps_src[path[d]][10240] → cstage[d][10240]. grid = (40, 8), block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_gather_taps_path_f32(const float* __restrict__ taps_src, float* __restrict__ cstage,
                           const int* __restrict__ pmeta) {
  const int blk = blockIdx.x, d = blockIdx.y, t = threadIdx.x;
  if (d >= pmeta[1]) return;
  const int node = pmeta[2 + d];
  const int off = blk * 256 + t;
  cstage[(size_t)d * 10240 + off] = taps_src[(size_t)node * 10240 + off];
}

// ═════════════════════════════════════════════════════════════════════════════
// C4 동시성: 4슬롯 고정 파티션 배치 AR(M = B ≤ 4). 행 r = 슬롯 slot[r]의 위치 pos[r] 단일 토큰.
// 배치 메타 bm(i32[16]): [0..4) pos, [4..8) slot, [8..12) pbase = pos − row, [12] rows (`qwen4_slots.rs`와 일치).
// 본문은 기존 커널을 그대로 복제(M=1 고정)하거나 기존 템플릿 본문을 재사용해 슬롯 단독 AR M=1과 같은 연산 순서를 유지한다.
// 기존 커널 함수는 한 줄도 바꾸지 않는다(SASS 동일).
// ═════════════════════════════════════════════════════════════════════════════
#define Q4B_POS 0
#define Q4B_SLOT 4
#define Q4B_PBASE 8

// 슬롯 구간 시작 = 종류별 할당 시작 + slot × stride(바이트, 256 B 정렬).
template <typename T>
__device__ __forceinline__ T* q4b_slot_ptr(T* base, int slot, unsigned long long stride) {
  return reinterpret_cast<T*>(reinterpret_cast<uintptr_t>(base) + (uintptr_t)slot * (uintptr_t)stride);
}

// GDN prep 배치: `qwen4_gdn_verify_prep_f32` 본문 복제(M=1). 행 r의 conv 링 = 슬롯 slot[r] 구간. grid = (32, B), block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_gdn_prep_batch_slot_f32(const float* __restrict__ qkv_rot, const float* __restrict__ z_rot, const float* __restrict__ x,
                              const uint32_t* __restrict__ qkv_osign, const uint32_t* __restrict__ z_osign,
                              const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
                              const uint16_t* __restrict__ conv_w, const uint16_t* __restrict__ a_log,
                              const uint16_t* __restrict__ dt_bias, float* ring_base, unsigned long long ring_stride,
                              const int* __restrict__ bm, float* __restrict__ q_out, float* __restrict__ z_out,
                              float* __restrict__ cache) {
  __shared__ float sq[8][128], sk[8][128], sv[8][128], sz[8][128];
  __shared__ float redq[8][8], redk[8][8];
  __shared__ float sab[8][2];
  const int h = blockIdx.x, kh = h >> 1;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int row = blockIdx.y, M = 1;
  const int pos = bm[Q4B_POS + row];
  float* ring = q4b_slot_ptr(ring_base, bm[Q4B_SLOT + row], ring_stride);
  qkv_rot += (size_t)row * 8192;
  z_rot += (size_t)row * 4096;
  x += (size_t)row * 2048;
  q_out += (size_t)row * 4096;
  z_out += (size_t)row * 4096;
  cache += (size_t)row * 32 * 258;

  for (int j = warp; j < 4 * M; j += 8) {
    const int m = j >> 2, sec = j & 3;
    const float* src;
    const uint32_t* sg;
    int gi0;
    float* dst;
    if (sec == 0) { src = qkv_rot + (size_t)m * 8192 + kh * 128; sg = qkv_osign; gi0 = kh * 128; dst = sq[m]; }
    else if (sec == 1) { src = qkv_rot + (size_t)m * 8192 + 2048 + kh * 128; sg = qkv_osign; gi0 = 2048 + kh * 128; dst = sk[m]; }
    else if (sec == 2) { src = qkv_rot + (size_t)m * 8192 + 4096 + h * 128; sg = qkv_osign; gi0 = 4096 + h * 128; dst = sv[m]; }
    else { src = z_rot + (size_t)m * 4096 + h * 128; sg = z_osign; gi0 = h * 128; dst = sz[m]; }
    float4 v = q4c_ld4(src + lane * 4);
    v = q4c_h128_out(v, sg, gi0, lane);
    *reinterpret_cast<float4*>(dst + lane * 4) = v;
  }
  for (int j = warp; j < 2 * M; j += 8) {
    const int m = j >> 1, which = j & 1;
    const uint16_t* w = (which ? wb : wa) + (size_t)h * 2048;
    const float* xm = x + (size_t)m * 2048;
    float acc = 0.f;
    for (int c = lane; c < 256; c += 32) {
      float f[8], xv[8];
      q4c_ldbf8(w + c * 8, f);
      q4c_ld8(xm + c * 8, xv);
#pragma unroll
      for (int i = 0; i < 8; ++i) acc = fmaf(f[i], xv[i], acc);
    }
    acc = q4c_warp_sum(acc);
    if (lane == 0) sab[m][which] = acc;
  }
  __syncthreads();

  float cq[8], ck[8], cv[8];
#pragma unroll
  for (int m = 0; m < 8; ++m) { cq[m] = 0.f; ck[m] = 0.f; cv[m] = 0.f; }
  if (t < 128) {
    const int cq_ch = kh * 128 + t, ck_ch = 2048 + kh * 128 + t, cv_ch = 4096 + h * 128 + t;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < M) {
        float aq = 0.f, ak = 0.f, av = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int idx = m - (3 - k);
          float vq, vk, vv;
          if (idx >= 0) {
            vq = sq[idx][t]; vk = sk[idx][t]; vv = sv[idx][t];
          } else {
            const float* r = ring + (size_t)((pos + idx) & 15) * 8192;
            vq = r[cq_ch]; vk = r[ck_ch]; vv = r[cv_ch];
          }
          aq += q4c_bf16(conv_w, cq_ch * 4 + k) * vq;
          ak += q4c_bf16(conv_w, ck_ch * 4 + k) * vk;
          av += q4c_bf16(conv_w, cv_ch * 4 + k) * vv;
        }
        cq[m] = q4c_silu(aq);
        ck[m] = q4c_silu(ak);
        cv[m] = q4c_silu(av);
      }
    }
    for (int m = 0; m < M; ++m) {
      float* wr = ring + (size_t)((pos + m) & 15) * 8192;
      if ((h & 1) == 0) {
        wr[cq_ch] = sq[m][t];
        wr[ck_ch] = sk[m][t];
      }
      wr[cv_ch] = sv[m][t];
      z_out[(size_t)m * 4096 + h * 128 + t] = sz[m][t];
    }
  }
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const float qw = q4c_warp_sum(cq[m] * cq[m]);
    const float kw = q4c_warp_sum(ck[m] * ck[m]);
    if (lane == 0) { redq[warp][m] = qw; redk[warp][m] = kw; }
  }
  if (t < M) {
    const float a_v = sab[t][0], b_v = sab[t][1];
    const float sp_in = a_v + q4c_bf16(dt_bias, h);
    const float softplus = sp_in > 20.0f ? sp_in : log1pf(expf(sp_in));
    const float g = -expf(q4c_bf16(a_log, h)) * softplus;
    float* cc = cache + ((size_t)t * 32 + h) * 258;
    cc[256] = expf(g);
    cc[257] = q4c_sigmoid(b_v);
  }
  __syncthreads();
  if (t < 128) {
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < M) {
        float qs = 0.f, ks = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) { qs += redq[w][m]; ks += redk[w][m]; }
        const float qv = (cq[m] * (1.0f / sqrtf(qs + Q4L_EPS))) * (1.0f / sqrtf(128.0f));
        const float kv = ck[m] * (1.0f / sqrtf(ks + Q4L_EPS));
        q_out[(size_t)m * 4096 + h * 128 + t] = qv;
        float* cc = cache + ((size_t)m * 32 + h) * 258;
        cc[t] = kv;
        cc[128 + t] = cv[m];
      }
    }
  }
}

// GDN rec + 제자리 커밋 배치: `q4l_gdn_rec_body<true>` 재사용(AR M=1 `qwen4_gdn_ar_rec_commit_f32`와 같은 산술).
// 행 r의 S = 슬롯 slot[r] 구간. grid = (32, 8, B), block = 32.
extern "C" __global__ void __launch_bounds__(32)
qwen4_gdn_rec_commit_batch_slot_f32(float* S_base, unsigned long long s_stride, const float* __restrict__ q_in,
                                    const float* __restrict__ cache, float* __restrict__ so_out,
                                    const int* __restrict__ bm) {
  const int row = blockIdx.z;
  float* S = q4b_slot_ptr(S_base, bm[Q4B_SLOT + row], s_stride);
  q4l_gdn_rec_body<true>(S, S, q_in + (size_t)row * 4096, cache + (size_t)row * 32 * 258, so_out + (size_t)row * 4096, 1);
}

// FullAttn prep + KV append 배치: `qwen4_attn_prep_kv_mrope_f32` 디코드(1D, pos + rope_delta[slot]) 본문 복제.
// 행 r의 KV·스케일 = 슬롯 slot[r] 구간, RoPE 델타 = 슬롯당 16 B 칸. grid = (18, B), block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_attn_prep_kv_batch_slot_f32(const float* __restrict__ q_rot, const uint32_t* __restrict__ q_osign,
                                  const float* __restrict__ k_raw, const float* __restrict__ v_raw,
                                  const uint16_t* __restrict__ q_norm, const uint16_t* __restrict__ k_norm,
                                  const int* __restrict__ bm, float* __restrict__ q_out, float* __restrict__ g_out,
                                  int8_t* kq_base, __half* ks_base, int8_t* vq_base, __half* vs_base,
                                  unsigned long long kv_stride, unsigned long long sc_stride, int kv_mode,
                                  const int* __restrict__ rope_delta) {
  __shared__ float sx[256];
  __shared__ float sg[256];
  __shared__ float red[8];
  const int b = blockIdx.x;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int row = blockIdx.y;
  const int pos = bm[Q4B_POS + row];
  const int slot = bm[Q4B_SLOT + row];
  int8_t* __restrict__ kq = q4b_slot_ptr(kq_base, slot, kv_stride);
  int8_t* __restrict__ vq = q4b_slot_ptr(vq_base, slot, kv_stride);
  __half* __restrict__ ks = q4b_slot_ptr(ks_base, slot, sc_stride);
  __half* __restrict__ vs = q4b_slot_ptr(vs_base, slot, sc_stride);
  const int rp = pos + rope_delta[slot * 4];
  const int pt = rp, ph = rp, pw = rp;
  q_rot += (size_t)row * 8192;
  k_raw += (size_t)row * 512;
  v_raw += (size_t)row * 512;
  q_out += (size_t)row * 4096;
  g_out += (size_t)row * 4096;
  if (b < 16) {
    if (warp < 4) {
      float4 v = q4c_ld4(q_rot + b * 512 + warp * 128 + lane * 4);
      v = q4c_h128_out(v, q_osign, b * 512 + warp * 128, lane);
      float* dst = (warp < 2) ? &sx[warp * 128 + lane * 4] : &sg[(warp - 2) * 128 + lane * 4];
      *reinterpret_cast<float4*>(dst) = v;
    }
    __syncthreads();
    g_out[b * 256 + t] = sg[t];
    const float x = sx[t];
    const float ss = q4c_block_sum<256>(x * x, red);
    const float inv = 1.0f / sqrtf(ss / 256.0f + Q4L_EPS);
    const float xn = x * inv * (1.0f + q4c_bf16(q_norm, t));
    __syncthreads();
    sx[t] = xn;
    __syncthreads();
    q4l_mrope64(sx, pt, ph, pw, t);
    __syncthreads();
    q_out[b * 256 + t] = sx[t];
    return;
  }
  const int kh = b - 16;
  {
    const float x = k_raw[kh * 256 + t];
    const float ss = q4c_block_sum<256>(x * x, red);
    const float inv = 1.0f / sqrtf(ss / 256.0f + Q4L_EPS);
    sx[t] = x * inv * (1.0f + q4c_bf16(k_norm, t));
    __syncthreads();
    q4l_mrope64(sx, pt, ph, pw, t);
    __syncthreads();
    const float kval = sx[t];
    if (kv_mode == 1) {
      reinterpret_cast<__half*>(kq)[((size_t)pos * 2 + kh) * 256 + t] = __float2half(kval);
    } else {
      const float amax = q4c_warp_max(fabsf(kval));
      const float scale = amax > 0.f ? amax / 127.0f : 1.0f;
      int q = __float2int_rn(kval / scale);
      q = max(-127, min(127, q));
      kq[((size_t)pos * 2 + kh) * 256 + t] = (int8_t)q;
      if (lane == 0) ks[((size_t)pos * 2 + kh) * 8 + warp] = __float2half(scale);
    }
    __syncthreads();
  }
  {
    const float vval = v_raw[kh * 256 + t];
    if (kv_mode == 1) {
      reinterpret_cast<__half*>(vq)[((size_t)pos * 2 + kh) * 256 + t] = __float2half(vval);
    } else {
      const float amax = q4c_warp_max(fabsf(vval));
      const float scale = amax > 0.f ? amax / 127.0f : 1.0f;
      int q = __float2int_rn(vval / scale);
      q = max(-127, min(127, q));
      vq[((size_t)pos * 2 + kh) * 256 + t] = (int8_t)q;
      if (lane == 0) vs[((size_t)pos * 2 + kh) * 8 + warp] = __float2half(scale);
    }
  }
}


// C4-P2.5A 배치 Far: `q4l_prep_kv_mrope_body<true>` 재사용(meta = &pbase[row] → 본문의 `meta[0] + row` = pos[row],
// RoPE 델타 = 슬롯 slot[row]의 16 B 칸 → 기존 배치 커널과 같은 산술). 행 r의 Near = 슬롯 구간, Far = 슬롯 0 가상 기저 + slot × far_stride.
extern "C" __global__ void __launch_bounds__(256)
qwen4_attn_prep_kv_batch_slot_far_f32(const float* __restrict__ q_rot, const uint32_t* __restrict__ q_osign,
                                      const float* __restrict__ k_raw, const float* __restrict__ v_raw,
                                      const uint16_t* __restrict__ q_norm, const uint16_t* __restrict__ k_norm,
                                      const int* __restrict__ bm, float* __restrict__ q_out, float* __restrict__ g_out,
                                      int8_t* kq_base, __half* ks_base, int8_t* vq_base, __half* vs_base,
                                      unsigned long long kv_stride, unsigned long long sc_stride, int kv_mode,
                                      const int* __restrict__ rope_delta,
                                      int8_t* kqf_base, __half* ksf_base, int8_t* vqf_base, __half* vsf_base,
                                      unsigned long long far_stride, int near_cap) {
  const int slot = bm[Q4B_SLOT + blockIdx.y];
  q4l_prep_kv_mrope_body<true>(q_rot, q_osign, k_raw, v_raw, q_norm, k_norm, bm + Q4B_PBASE + blockIdx.y, q_out, g_out,
                               q4b_slot_ptr(kq_base, slot, kv_stride), q4b_slot_ptr(ks_base, slot, sc_stride),
                               q4b_slot_ptr(vq_base, slot, kv_stride), q4b_slot_ptr(vs_base, slot, sc_stride), kv_mode,
                               nullptr, rope_delta + slot * 4,
                               q4b_slot_ptr(kqf_base, slot, far_stride), q4b_slot_ptr(ksf_base, slot, far_stride),
                               q4b_slot_ptr(vqf_base, slot, far_stride), q4b_slot_ptr(vsf_base, slot, far_stride), near_cap);
}
// PLE 배치: `qwen4_ple_fused_f32` 본문 복제(mode 1 앞단 / 2 뒷단, AR M=1과 같은 2런치). 행 r의 conv 히스토리 = 슬롯 slot[r] 구간.
// grid = (1, B), block = 1024.
extern "C" __global__ void __launch_bounds__(1024)
qwen4_ple_fused_batch_slot_f32(float* __restrict__ res, const float* __restrict__ key_rot, const float* __restrict__ val_rot,
                               const uint32_t* __restrict__ key_osign, const uint32_t* __restrict__ val_osign,
                               const uint16_t* __restrict__ norm_key, const uint16_t* __restrict__ norm_query,
                               const uint16_t* __restrict__ norm_conv, const uint16_t* __restrict__ conv_w,
                               float* hist_base, unsigned long long hist_stride, const int* __restrict__ bm,
                               float* gated_scratch, int mode) {
  __shared__ float skey[8192];
  __shared__ float sval[2048];
  __shared__ float red[32];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = t >> 8;
  const int e0 = t * 8, j0 = (t & 255) * 8;
  const int pos = bm[Q4B_POS + blockIdx.y];
  float* hist = q4b_slot_ptr(hist_base, bm[Q4B_SLOT + blockIdx.y], hist_stride);
  res += (size_t)blockIdx.y * 8192;
  key_rot += (size_t)blockIdx.y * 8192;
  val_rot += (size_t)blockIdx.y * 2048;
  gated_scratch += (size_t)blockIdx.y * 8192;
  float rs[8], gated[8], normed[8];
  q4c_ld8(res + e0, rs);

  if (mode != 2) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int c = warp + r * 32;
      float4 v = q4c_ld4(key_rot + c * 128 + lane * 4);
      v = q4c_h128_out(v, key_osign, c * 128, lane);
      *reinterpret_cast<float4*>(&skey[c * 128 + lane * 4]) = v;
    }
    if (warp < 16) {
      float4 v = q4c_ld4(val_rot + warp * 128 + lane * 4);
      v = q4c_h128_out(v, val_osign, warp * 128, lane);
      *reinterpret_cast<float4*>(&sval[warp * 128 + lane * 4]) = v;
    }
    __syncthreads();

    float key[8], nw[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) key[i] = skey[e0 + i];

    // 그룹(스트림) 합: 워프 8개씩
    auto gsum = [&](float v) -> float {
      v = q4c_warp_sum(v);
      if (lane == 0) red[warp] = v;
      __syncthreads();
      float r = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) r += red[g * 8 + w];
      __syncthreads();
      return r;
    };

    float kn[8], qn[8];
    {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += key[i] * key[i];
      const float inv = 1.0f / sqrtf(gsum(ss) / 2048.0f + Q4L_EPS);
      q4c_ldbf8(norm_key + e0, nw);
#pragma unroll
      for (int i = 0; i < 8; ++i) kn[i] = key[i] * inv * (1.0f + nw[i]);
    }
    {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += rs[i] * rs[i];
      const float inv = 1.0f / sqrtf(gsum(ss) / 2048.0f + Q4L_EPS);
      q4c_ldbf8(norm_query + e0, nw);
#pragma unroll
      for (int i = 0; i < 8; ++i) qn[i] = rs[i] * inv * (1.0f + nw[i]);
    }
    float part = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) part += kn[i] * qn[i];
    const float sc = gsum(part) / sqrtf(2048.0f);
    const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    const float sgn = sc > 0.f ? mag : (sc < 0.f ? -mag : 0.f);
    const float gate = q4c_sigmoid(sgn);
#pragma unroll
    for (int i = 0; i < 8; ++i) gated[i] = sval[j0 + i] * gate;
    {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += gated[i] * gated[i];
      const float inv = 1.0f / sqrtf(gsum(ss) / 2048.0f + Q4L_EPS);
      q4c_ldbf8(norm_conv + e0, nw);
#pragma unroll
      for (int i = 0; i < 8; ++i) normed[i] = gated[i] * inv * (1.0f + nw[i]);
    }
    float* hw = hist + (size_t)(pos & 31) * 8192 + e0;
#pragma unroll
    for (int i = 0; i < 8; ++i) hw[i] = normed[i];  // back>=3 슬롯과 겹치지 않으므로 conv 읽기 전에 써도 안전
    if (mode == 1) {
      q4c_st8(gated_scratch + e0, gated);
      return;
    }
  } else {
    q4c_ld8(gated_scratch + e0, gated);
    q4c_ld8(hist + (size_t)(pos & 31) * 8192 + e0, normed);  // 앞단 런치가 기록한 현재 토큰의 norm_conv 결과
  }

  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int back = (3 - k) * 3;
    if (pos >= back) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float v = (back == 0) ? normed[i] : hist[(size_t)((pos - back) & 31) * 8192 + e0 + i];
        acc[i] += q4c_bf16(conv_w, (e0 + i) * 4 + k) * v;
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) rs[i] += gated[i] + q4c_silu(acc[i]);
  q4c_st8(res + e0, rs);
}
