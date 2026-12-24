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

// res[s*2048 + j] += blk[j] · 2·sigmoid(inj[s]/4). grid = 32, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_hc_combine_f32(float* __restrict__ res, const float* __restrict__ blk, const float* __restrict__ inj) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < 8192) {
    const float w = 2.0f * q4c_sigmoid(inj[i >> 11] / 4.0f);
    res[i] += blk[i & 2047] * w;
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
                     float* __restrict__ blk_in, float* __restrict__ xrot) {
  __shared__ float sm[8192];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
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
                   float* __restrict__ lo_rot, int abl, long long* dbg) {
  __shared__ float sm[8192];
  __shared__ float sblk[2048];
  __shared__ float red[32];
  __shared__ float red2[32];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = t >> 8;
  const int e0 = t * 8;
  const bool lead = blockIdx.x == 0;
  long long c0 = 0;
  if (dbg != nullptr) c0 = clock64();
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
  long long c1 = dbg != nullptr ? clock64() : 0;
  // ── 2) 지연 combine
  if (has_pend && !(abl & 1)) {
    if (warp < 16) {
      if (pend_osign != nullptr) pv = q4c_h128_out_w(pv, pw, pgi, lane);
      *reinterpret_cast<float4*>(&sblk[pgi]) = pv;
    }
    __syncthreads();
    const float w = 2.0f * q4c_sigmoid(pinj / 4.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] += sblk[(e0 & 2047) + i] * w;
  }
  long long c2 = dbg != nullptr ? clock64() : 0;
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
  long long c3 = dbg != nullptr ? clock64() : 0;
  // ── 4) S_in·H_in(8192) 회전 (스케일 1/√8192는 dot 결과에 곱한다)
  if (!(abl & 4)) {
    q4c_sign_in8_w(xn, sgw, e0);
    q4c_wht256(xn, lane);
  }
  q4c_st8(sm + e0, xn);
  __syncthreads();
  if (t < 256 && !(abl & 4)) {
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
  long long c4 = dbg != nullptr ? clock64() : 0;
  // ── 5) down GEMV: 워프 8개가 행 1개(워프당 1 KiB), 블록 = 행 4개
  float f[16];
  float a = 0.f;
  const float* xs = sm + 16 * ((warp & 7) * 64 + lane);
  if (!(abl & 8)) {
    q4c_unpack_u8x16(w0, f);
    a = q4c_dot16(f, xs, a);
    q4c_unpack_u8x16(w1, f);
    a = q4c_dot16(f, xs + 16 * 32, a);
  } else {
    a = __uint_as_float(w0.x ^ w1.w);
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
  if (dbg != nullptr && t == 0 && blockIdx.x == 0) {
    const long long c5 = clock64();
    dbg[0] = c1 - c0; dbg[1] = c2 - c1; dbg[2] = c3 - c2; dbg[3] = c4 - c3; dbg[4] = c5 - c4; dbg[5] = c5 - c0;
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
    q4c_st8(x2 + lane * 8, u);
  }
  __syncthreads();
  float f[16];
  q4c_unpack_u8x16(w, f);
  float a = q4c_dot16(f, x2 + 16 * (lane & 15), 0.f);
  a += __shfl_xor_sync(0xffffffffu, a, 8);
  a += __shfl_xor_sync(0xffffffffu, a, 4);
  a += __shfl_xor_sync(0xffffffffu, a, 2);
  a += __shfl_xor_sync(0xffffffffu, a, 1);
  if ((lane & 15) == 0) gate_rot[row0] = a * srow;
}

// ───────────────────────────── L2 선행 로드(prefetch) ─────────────────────────────

// 다음 HC가 쓸 가중치(hc_norm·inject·down·up·부호·스케일)를 보조 스트림에서 미리 L2로 끌어온다.
// 실측: 작은 의존 커널은 첫 전역 로드의 TLB 미스+DRAM 지연(~2.4 µs)이 지배해서, 임계 경로 밖에서 번역·적재를 선행하면 이를 숨긴다.
// tbl[r] = {ptr, bytes}. delay 사이클만큼 스핀한 뒤(소비 시점에 맞춰 L2 잔류 시간을 줄이기 위함) 라인(128 B)마다 prefetch.
// grid = 16, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_l2_prefetch_f32(const ulonglong2* __restrict__ tbl, int n, long long delay) {
  if (delay > 0) {
    const long long t0 = clock64();
    while (clock64() - t0 < delay) {
    }
  }
  for (int r = 0; r < n; ++r) {
    const ulonglong2 e = tbl[r];
    const char* p = reinterpret_cast<const char*>(e.x);
    const size_t nb = (size_t)e.y;
    for (size_t o = ((size_t)blockIdx.x * 256 + threadIdx.x) * 128; o < nb; o += (size_t)gridDim.x * 256 * 128)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(p + o));
  }
}

// ───────────────────────────── 입력 회전(2048) ─────────────────────────────

// y[b*2048 + i] = S_in·H_in(2048)·x / √2048 (블록 b가 K 방향 2048 구간 1개). grid = K/2048, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_rot_in2048_f32(const float* __restrict__ x, const uint32_t* __restrict__ sign_bits, float* __restrict__ y) {
  __shared__ float sm[2048];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int base = blockIdx.x * 2048 + warp * 256 + lane * 8;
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
// conv 링버퍼: ring[(pos & 3)][8192] = 해당 위치의 conv 입력(원 채널값). pos-1..pos-3 슬롯만 읽고 pos 슬롯에 쓰므로
// K헤드를 공유하는 형제 블록(h, h^1)과 경합이 없다. grid = 32, block = 256.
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
        const float* r = ring + (size_t)((pos - back) & 3) * 8192;
        vq = r[cq_ch]; vk = r[ck_ch]; vv = r[cv_ch];
      }
      aq += q4c_bf16(conv_w, cq_ch * 4 + k) * vq;
      ak += q4c_bf16(conv_w, ck_ch * 4 + k) * vk;
      av += q4c_bf16(conv_w, cv_ch * 4 + k) * vv;
    }
    cq = q4c_silu(aq);
    ck = q4c_silu(ak);
    cv = q4c_silu(av);
    float* wr = ring + (size_t)(pos & 3) * 8192;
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
// grid = 18, block = 256. KV 레이아웃: kq[(pos*2+kh)*256 + d] int8, ks[(pos*2+kh)*8 + d/32] fp32.
extern "C" __global__ void __launch_bounds__(256)
qwen4_attn_prep_kv_f32(const float* __restrict__ q_rot, const uint32_t* __restrict__ q_osign,
                       const float* __restrict__ k_raw, const float* __restrict__ v_raw,
                       const uint16_t* __restrict__ q_norm, const uint16_t* __restrict__ k_norm,
                       const int* __restrict__ meta, float* __restrict__ q_out, float* __restrict__ g_out,
                       int8_t* __restrict__ kq, float* __restrict__ ks, int8_t* __restrict__ vq,
                       float* __restrict__ vs, int kv_mode) {
  __shared__ float sx[256];
  __shared__ float sg[256];
  __shared__ float red[8];
  const int b = blockIdx.x;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int pos = meta[0];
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
      if (lane == 0) ks[((size_t)pos * 2 + kh) * 8 + warp] = scale;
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
      if (lane == 0) vs[((size_t)pos * 2 + kh) * 8 + warp] = scale;
    }
  }
}

// 헤드 h(블록 1개, 워프 8개가 토큰을 나눠 맡는 online-softmax) 디코드 어텐션 + sigmoid(gate). n_kv = pos+1.
// out[h*256 + d] = softmax(q·k/16)·v · sigmoid(gate). grid = 16, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_attn_decode_gate_f32(const float* __restrict__ q_in, const float* __restrict__ g_in,
                           const int8_t* __restrict__ kq, const float* __restrict__ ks,
                           const int8_t* __restrict__ vq, const float* __restrict__ vs,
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
      ksc = ks[((size_t)tk * 2 + kh) * 8 + (lane >> 2)];
      vsc0 = vs[((size_t)tk * 2 + kh) * 8 + (lane >> 2)];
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

// ───────────────────────────── PLE(layers.1.ple, 1층만) ─────────────────────────────

// key_proj/value_proj(plain8, 회전 기저) 출력의 H_out·S_out 역회전 → 그룹 RMSNorm(key/query) → 스트림별 부호 sqrt-sigmoid 게이트
// → value·gate → norm_conv → 확장(dilation 3, k=4) conv 히스토리(링 10) + SiLU → res += gated + silu(conv).
// 단일 블록 1024스레드(스레드당 연속 8원소).
extern "C" __global__ void __launch_bounds__(1024)
qwen4_ple_fused_f32(float* __restrict__ res, const float* __restrict__ key_rot, const float* __restrict__ val_rot,
                    const uint32_t* __restrict__ key_osign, const uint32_t* __restrict__ val_osign,
                    const uint16_t* __restrict__ norm_key, const uint16_t* __restrict__ norm_query,
                    const uint16_t* __restrict__ norm_conv, const uint16_t* __restrict__ conv_w, float* hist,
                    const int* __restrict__ meta) {
  __shared__ float skey[8192];
  __shared__ float sval[2048];
  __shared__ float red[32];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = t >> 8;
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
  const int e0 = t * 8, j0 = (t & 255) * 8;
  const int pos = meta[0];

  float key[8], rs[8], nw[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) key[i] = skey[e0 + i];
  q4c_ld8(res + e0, rs);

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
  float gated[8], normed[8];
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
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int back = (3 - k) * 3;
    if (pos >= back) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float v = (back == 0) ? normed[i] : hist[(size_t)((pos - back) % 10) * 8192 + e0 + i];
        acc[i] += q4c_bf16(conv_w, (e0 + i) * 4 + k) * v;
      }
    }
  }
  float* hw = hist + (size_t)(pos % 10) * 8192 + e0;
#pragma unroll
  for (int i = 0; i < 8; ++i) hw[i] = normed[i];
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
