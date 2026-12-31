// `qwen4_fitq_misc_sm86` — Qwen4 라우터·SwiGLU·BF16 GEMV·HC·KO gate·RHT 등 나머지.
// qwen4_fitq_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 qwen4_fitq_common.cuh.
// 호스트는 `cubin_registry::SPLIT_GROUPS`로 `qwen4_fitq_sm86` 그룹의 모듈 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "qwen4_fitq_common.cuh"

// BF16 두 개(한 워드) → f16x2(정밀 손실 없음: BF16 7비트 가수 < f16 10비트).
__device__ __forceinline__ uint32_t q4_tc_bf16x2_f16x2(uint32_t w) {
  const float lo = __uint_as_float((w & 0xFFFFu) << 16);
  const float hi = __uint_as_float(w & 0xFFFF0000u);
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// ───────────────────────────── FWHT 회전 ─────────────────────────────

// y[r, blk*rot + i] = scale * H_rot( sign[blk*rot + i] * x[r, blk*rot + i] )   (rot == 1이면 단순 복사)
// grid = (K/rot, M), block = max(32, min(1024, rot/2)), 동적 smem = rot*4 바이트(<= 32 KiB).
extern "C" __global__ void __launch_bounds__(1024)
qwen4_rht_in_f32(const float* __restrict__ x, const uint32_t* __restrict__ sign_bits,
                 float* __restrict__ y, int K, int rot, float scale) {
  extern __shared__ float q4_sm[];
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  const size_t off = (size_t)blockIdx.y * K + (size_t)blockIdx.x * rot;
  const int gbase = blockIdx.x * rot;
  if (rot == 1) {
    if (tid == 0) y[off] = x[off];
    return;
  }
  for (int i = tid; i < rot; i += nt) {
    const float v = x[off + i];
    const int gi = gbase + i;
    const uint32_t neg = (__ldg(sign_bits + (gi >> 5)) >> (gi & 31)) & 1u;
    q4_sm[i] = neg ? -v : v;
  }
  __syncthreads();
  for (int h = 1; h < rot; h <<= 1) {
    for (int p = tid; p < (rot >> 1); p += nt) {
      const int i = ((p & ~(h - 1)) << 1) | (p & (h - 1));
      const float a = q4_sm[i];
      const float b = q4_sm[i + h];
      q4_sm[i] = a + b;
      q4_sm[i + h] = a - b;
    }
    __syncthreads();
  }
  for (int i = tid; i < rot; i += nt) y[off + i] = q4_sm[i] * scale;
}

// y[r, blk*rot + i] = sign_out[blk*rot + i] * scale * H_rot( x[r, blk*rot + ..] ), rot == 128 전용(그 외 1은 복사).
// 워프 1개가 128 블록 1개를 처리(레인당 4원소, 레인 간 butterfly는 shfl_xor, 동기화 불필요).
// grid = ceil(M*(N/128)/4), block = 128.
extern "C" __global__ void __launch_bounds__(128)
qwen4_rht_out_f32(const float* __restrict__ x, const uint32_t* __restrict__ sign_bits,
                  float* __restrict__ y, int N, int M, int rot, float scale) {
  const int lane = threadIdx.x & 31;
  const int wid = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (rot == 1) {
    const int total = M * N;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) y[i] = x[i];
    return;
  }
  const int nb = N >> 7;  // 행당 128 블록 수
  if (wid >= M * nb) return;
  const int row = wid / nb;
  const int blk = wid - row * nb;
  const size_t off = (size_t)row * N + (size_t)blk * 128 + 4 * lane;
  float4 v4 = __ldg(reinterpret_cast<const float4*>(x + off));
  float v0 = v4.x, v1 = v4.y, v2 = v4.z, v3 = v4.w;
  // h = 1, 2 : 레인 내부
  float a, b;
  a = v0; b = v1; v0 = a + b; v1 = a - b;
  a = v2; b = v3; v2 = a + b; v3 = a - b;
  a = v0; b = v2; v0 = a + b; v2 = a - b;
  a = v1; b = v3; v1 = a + b; v3 = a - b;
  // h = 4..64 : 레인 비트 0..4
#pragma unroll
  for (int s = 0; s < 5; ++s) {
    const bool upper = (lane >> s) & 1;
    const float o0 = __shfl_xor_sync(0xffffffffu, v0, 1 << s);
    const float o1 = __shfl_xor_sync(0xffffffffu, v1, 1 << s);
    const float o2 = __shfl_xor_sync(0xffffffffu, v2, 1 << s);
    const float o3 = __shfl_xor_sync(0xffffffffu, v3, 1 << s);
    v0 = upper ? (o0 - v0) : (v0 + o0);
    v1 = upper ? (o1 - v1) : (v1 + o1);
    v2 = upper ? (o2 - v2) : (v2 + o2);
    v3 = upper ? (o3 - v3) : (v3 + o3);
  }
  const int gi = blk * 128 + 4 * lane;
  const uint32_t nib = (__ldg(sign_bits + (gi >> 5)) >> (gi & 31)) & 0xFu;
  float4 o;
  o.x = (nib & 1u ? -v0 : v0) * scale;
  o.y = (nib & 2u ? -v1 : v1) * scale;
  o.z = (nib & 4u ? -v2 : v2) * scale;
  o.w = (nib & 8u ? -v3 : v3) * scale;
  *reinterpret_cast<float4*>(y + off) = o;
}

// KO-Gate rank-1 스칼라 vh[m] = alpha * dot(V[0,:], h[m,:]) 1회 선계산. grid = M, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_ko_gate_vh_f32(const float* __restrict__ h, const float* __restrict__ V,
                     float* __restrict__ vh_out, int hidden, float alpha) {
  __shared__ float red[8];
  const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* hm = h + (size_t)m * hidden;
  float p = 0.f;
  for (int k = tid; k < hidden; k += 256) p = fmaf(__ldg(V + k), __ldg(hm + k), p);
  p = q4_warp_sum(p);
  if (lane == 0) red[warp] = p;
  __syncthreads();
  if (tid == 0) {
    float d = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) d += red[w];
    vh_out[m] = alpha * d;
  }
}

// Step 3A: hc_down_reduce_mid + hc.up(plain8 [8192,256]) + H128_out + sigmoid*xn 4스트림 평균 1커널 융합!
// gate_rot(256 KB × 80 = 20.5 MB) GMEM 왕복 및 reduce_mid 80회 런치 완전 제거!
// grid = (16, 1, 1) (c = 128차원 청크 0..15), block = 512 (16워프).
extern "C" __global__ void __launch_bounds__(512)
qwen4_hc_up_mix_tc_m8(const float* __restrict__ part, const __half* __restrict__ s_down,
                      const uint32_t* __restrict__ dosign, const uint32_t* __restrict__ uisign,
                      const uint8_t* __restrict__ wup, const __half* __restrict__ s_up,
                      const uint32_t* __restrict__ uosign, const float* __restrict__ xn,
                      float* __restrict__ blk_in, float* __restrict__ tap, int M, int KS) {
  __shared__ __align__(16) __half xh[8][260];
#if Q4_TC_LO
  __shared__ __align__(16) __half xl[8][260];
#endif
  __shared__ union {
    float mid[8][256];
    float gate[4][8][128];
  } u;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = (int)blockIdx.x;
  const int c128 = c * 128;

  // Phase 1: 워프 0..M-1이 part[KS][M][256] → reduce + s_down + H128_out + SiLU(/4) + WHT256 → xh/xl
  if (warp < 8) {
    const int m = warp;
    if (m < M) {
      const int col0 = lane * 4;
      const int col1 = 128 + lane * 4;
      float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 a1 = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int ks = 0; ks < KS; ++ks) {
        const float* pm = part + ((size_t)ks * M + m) * 256;
        const float4 p0 = q4c_ld4(pm + col0);
        const float4 p1 = q4c_ld4(pm + col1);
        a0.x += p0.x; a0.y += p0.y; a0.z += p0.z; a0.w += p0.w;
        a1.x += p1.x; a1.y += p1.y; a1.z += p1.z; a1.w += p1.w;
      }
      a0.x *= __half2float(__ldg(s_down + col0 + 0));
      a0.y *= __half2float(__ldg(s_down + col0 + 1));
      a0.z *= __half2float(__ldg(s_down + col0 + 2));
      a0.w *= __half2float(__ldg(s_down + col0 + 3));
      a1.x *= __half2float(__ldg(s_down + col1 + 0));
      a1.y *= __half2float(__ldg(s_down + col1 + 1));
      a1.z *= __half2float(__ldg(s_down + col1 + 2));
      a1.w *= __half2float(__ldg(s_down + col1 + 3));
      a0 = q4c_h128_out(a0, dosign, 0, lane);
      a1 = q4c_h128_out(a1, dosign, 128, lane);
      u.mid[m][col0 + 0] = q4c_silu(a0.x / 4.0f);
      u.mid[m][col0 + 1] = q4c_silu(a0.y / 4.0f);
      u.mid[m][col0 + 2] = q4c_silu(a0.z / 4.0f);
      u.mid[m][col0 + 3] = q4c_silu(a0.w / 4.0f);
      u.mid[m][col1 + 0] = q4c_silu(a1.x / 4.0f);
      u.mid[m][col1 + 1] = q4c_silu(a1.y / 4.0f);
      u.mid[m][col1 + 2] = q4c_silu(a1.z / 4.0f);
      u.mid[m][col1 + 3] = q4c_silu(a1.w / 4.0f);
      __syncwarp();
      float vv[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) vv[i] = u.mid[m][lane * 8 + i];
      if (uisign != nullptr) {
        q4c_sign_in8(vv, uisign, lane * 8);
        q4c_wht256(vv, lane);
        const float sc = 1.0f / 16.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) vv[i] *= sc;
      }
      const float4 v0 = make_float4(vv[0], vv[1], vv[2], vv[3]);
      const float4 v1 = make_float4(vv[4], vv[5], vv[6], vv[7]);
#if Q4_TC_LO
      uint32_t h0, h1, l0, l1;
      q4_tc_hl4(v0, h0, h1, l0, l1);
      *reinterpret_cast<uint2*>(&xh[m][lane * 8]) = make_uint2(h0, h1);
      *reinterpret_cast<uint2*>(&xl[m][lane * 8]) = make_uint2(l0, l1);
      q4_tc_hl4(v1, h0, h1, l0, l1);
      *reinterpret_cast<uint2*>(&xh[m][lane * 8 + 4]) = make_uint2(h0, h1);
      *reinterpret_cast<uint2*>(&xl[m][lane * 8 + 4]) = make_uint2(l0, l1);
#else
      uint32_t h0, h1;
      q4_tc_h4(v0, h0, h1);
      *reinterpret_cast<uint2*>(&xh[m][lane * 8]) = make_uint2(h0, h1);
      q4_tc_h4(v1, h0, h1);
      *reinterpret_cast<uint2*>(&xh[m][lane * 8 + 4]) = make_uint2(h0, h1);
#endif
    } else {
      *reinterpret_cast<uint2*>(&xh[m][lane * 8]) = make_uint2(0u, 0u);
      *reinterpret_cast<uint2*>(&xh[m][lane * 8 + 4]) = make_uint2(0u, 0u);
#if Q4_TC_LO
      *reinterpret_cast<uint2*>(&xl[m][lane * 8]) = make_uint2(0u, 0u);
      *reinterpret_cast<uint2*>(&xl[m][lane * 8 + 4]) = make_uint2(0u, 0u);
#endif
    }
  }
  __syncthreads();

  // Phase 2: 16워프가 4스트림 × 128행 = 512행(워프당 32행 = 2타일) plain8 TC GEMV → u.gate[4][8][128]
  const int g = lane >> 2, t = lane & 3;
  const int st = warp >> 2, sub = warp & 3;
  const int n0 = 2 * t, n1 = n0 + 1;
#pragma unroll
  for (int rt = 0; rt < 2; ++rt) {
    const int rl = sub * 32 + rt * 16;
    const int rA_l = rl + g, rB_l = rA_l + 8;
    const int rA = st * 2048 + c128 + rA_l;
    const int rB = rA + 8;
    const uint8_t* pA = wup + (size_t)rA * 256 + 16 * t;
    const uint8_t* pB = wup + (size_t)rB * 256 + 16 * t;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
      const uint4 wa = __ldg(reinterpret_cast<const uint4*>(pA + ch * 64));
      const uint4 wb = __ldg(reinterpret_cast<const uint4*>(pB + ch * 64));
      const uint32_t wav[4] = {wa.x, wa.y, wa.z, wa.w};
      const uint32_t wbv[4] = {wb.x, wb.y, wb.z, wb.w};
      const int colbase = ch * 64 + 16 * t;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int col = colbase + 4 * s;
        const uint2 bh = *reinterpret_cast<const uint2*>(&xh[g][col]);
        const uint32_t a0 = q4_tc_u8pair_f16(wav[s], 0x5140u);
        const uint32_t a1 = q4_tc_u8pair_f16(wbv[s], 0x5140u);
        const uint32_t a2 = q4_tc_u8pair_f16(wav[s], 0x5342u);
        const uint32_t a3 = q4_tc_u8pair_f16(wbv[s], 0x5342u);
        q4_tc_mma(acc, a0, a1, a2, a3, bh.x, bh.y);
#if Q4_TC_LO
        const uint2 bl = *reinterpret_cast<const uint2*>(&xl[g][col]);
        q4_tc_mma(acc, a0, a1, a2, a3, bl.x, bl.y);
#endif
      }
    }
    const float sa_ = __half2float(__ldg(s_up + rA));
    const float sb_ = __half2float(__ldg(s_up + rB));
    if (n0 < M) {
      u.gate[st][n0][rA_l] = acc[0] * sa_;
      u.gate[st][n0][rB_l] = acc[2] * sb_;
    }
    if (n1 < M) {
      u.gate[st][n1][rA_l] = acc[1] * sa_;
      u.gate[st][n1][rB_l] = acc[3] * sb_;
    }
  }
  __syncthreads();

  // Phase 3: 워프 0..M-1이 4스트림 H128_out + sigmoid*xn 평균 → blk_in(& tap) 직출력!
  if (warp < M) {
    const int m = warp;
    const int col = lane * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    const float* xnm = xn + (size_t)m * 8192 + c128 + col;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float4 gv = *reinterpret_cast<const float4*>(&u.gate[s][m][col]);
      const float4 g0 = q4c_h128_out(gv, uosign, s * 2048 + c128, lane);
      const float4 n0 = q4c_ld4(xnm + s * 2048);
      acc.x += q4c_sigmoid(g0.x) * n0.x;
      acc.y += q4c_sigmoid(g0.y) * n0.y;
      acc.z += q4c_sigmoid(g0.z) * n0.z;
      acc.w += q4c_sigmoid(g0.w) * n0.w;
    }
    acc.x *= 0.25f; acc.y *= 0.25f; acc.z *= 0.25f; acc.w *= 0.25f;
    *reinterpret_cast<float4*>(blk_in + (size_t)m * 2048 + c128 + col) = acc;
    if (tap != nullptr) {
      *reinterpret_cast<float4*>(tap + (size_t)m * 10240 + c128 + col) = acc;
    }
  }
}

// BF16 exact GEMV M≤8 Tensor Core(자연 16×16 타일). 레인 (g,t)가 행 g/g+8의 열 4t..4t+3(BF16 4개=8B)과
// 토큰 g의 같은 열(f32 4개=16B → hi/lo f16)을 mma.m16n8k16으로 곱한다(BF16→f16은 정밀 손실 없음).
template <int NW>
__device__ __forceinline__ void q4_gemv_bf16_tc_body(const float* __restrict__ x, const uint16_t* __restrict__ wt,
                                                     float* __restrict__ y, int N, int K, int M) {
  __shared__ float red[NW][32][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int blk = blockIdx.x;
  const int tc = K >> 4;
  const uint16_t* wA = wt + (size_t)(blk * 16 + g) * K;
  const uint16_t* wB = wt + (size_t)(blk * 16 + g + 8) * K;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const bool active_g = g < M;
  for (int j = warp; j < tc; j += NW) {
    const int col = j * 16 + 4 * t;
    const uint2 wa = __ldg(reinterpret_cast<const uint2*>(wA + col));
    const uint2 wb = __ldg(reinterpret_cast<const uint2*>(wB + col));
    float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (active_g) xv = __ldg(reinterpret_cast<const float4*>(x + (size_t)g * K + col));
    const uint32_t a0 = q4_tc_bf16x2_f16x2(wa.x), a1 = q4_tc_bf16x2_f16x2(wb.x);
    const uint32_t a2 = q4_tc_bf16x2_f16x2(wa.y), a3 = q4_tc_bf16x2_f16x2(wb.y);
#if Q4_TC_LO
    uint32_t bh0, bh1, bl0, bl1;
    q4_tc_hl4(xv, bh0, bh1, bl0, bl1);
    q4_tc_mma(acc, a0, a1, a2, a3, bh0, bh1);
    q4_tc_mma(acc, a0, a1, a2, a3, bl0, bl1);
#else
    uint32_t bh0, bh1;
    q4_tc_h4(xv, bh0, bh1);
    q4_tc_mma(acc, a0, a1, a2, a3, bh0, bh1);
#endif
  }
  if (NW > 1) {
    if (warp > 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) red[warp][lane][i] = acc[i];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int w = 1; w < NW; ++w) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] += red[w][lane][i];
      }
    }
  }
  if (warp == 0) {
    const int ra_ = blk * 16 + g, rb_ = ra_ + 8;
    const int n0 = 2 * t, n1 = n0 + 1;
    if (n0 < M) {
      y[(size_t)n0 * N + ra_] = acc[0];
      y[(size_t)n0 * N + rb_] = acc[2];
    }
    if (n1 < M) {
      y[(size_t)n1 * N + ra_] = acc[1];
      y[(size_t)n1 * N + rb_] = acc[3];
    }
  }
}

#define Q4_BF16_TC_KERNEL(NW)                                                                  \
  extern "C" __global__ void __launch_bounds__((NW) * 32)                                   \
      qwen4_gemv_bf16_tc_m8_w##NW(const float* __restrict__ x, const uint16_t* __restrict__ wt, \
                                  float* __restrict__ y, int N, int K, int M) {               \
    q4_gemv_bf16_tc_body<NW>(x, wt, y, N, K, M);                                              \
  }

Q4_BF16_TC_KERNEL(4)

Q4_BF16_TC_KERNEL(8)

Q4_BF16_TC_KERNEL(16)

// 공유 전문가 gate/up(BF16 [512,2048] 2개) + SwiGLU M≤8 Tensor Core, NW=4(블록=128, grid=N/16=32).
extern "C" __global__ void __launch_bounds__(128)
qwen4_shared_gu_swiglu_tc_bf16_m(const float* __restrict__ x, const uint16_t* __restrict__ wg,
                                 const uint16_t* __restrict__ wu, float* __restrict__ h, int M) {
  constexpr int NW = 4;
  __shared__ float red[NW][32][8];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int blk = blockIdx.x;
  const int col0 = (blk * 16 + g) * 2048;
  const int K = 2048, tc = K >> 4;
  float ag[4] = {0.f, 0.f, 0.f, 0.f}, au[4] = {0.f, 0.f, 0.f, 0.f};
  const bool active_g = g < M;
  for (int j = warp; j < tc; j += NW) {
    const int col = j * 16 + 4 * t;
    const uint2 wga = __ldg(reinterpret_cast<const uint2*>(wg + col0 + col));
    const uint2 wgb = __ldg(reinterpret_cast<const uint2*>(wg + col0 + 8 * 2048 + col));
    const uint2 wua = __ldg(reinterpret_cast<const uint2*>(wu + col0 + col));
    const uint2 wub = __ldg(reinterpret_cast<const uint2*>(wu + col0 + 8 * 2048 + col));
    float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (active_g) xv = __ldg(reinterpret_cast<const float4*>(x + (size_t)g * 2048 + col));
    const uint32_t ga0 = q4_tc_bf16x2_f16x2(wga.x), ga1 = q4_tc_bf16x2_f16x2(wgb.x);
    const uint32_t ga2 = q4_tc_bf16x2_f16x2(wga.y), ga3 = q4_tc_bf16x2_f16x2(wgb.y);
    const uint32_t ua0 = q4_tc_bf16x2_f16x2(wua.x), ua1 = q4_tc_bf16x2_f16x2(wub.x);
    const uint32_t ua2 = q4_tc_bf16x2_f16x2(wua.y), ua3 = q4_tc_bf16x2_f16x2(wub.y);
#if Q4_TC_LO
    uint32_t bh0, bh1, bl0, bl1;
    q4_tc_hl4(xv, bh0, bh1, bl0, bl1);
    q4_tc_mma(ag, ga0, ga1, ga2, ga3, bh0, bh1);
    q4_tc_mma(ag, ga0, ga1, ga2, ga3, bl0, bl1);
    q4_tc_mma(au, ua0, ua1, ua2, ua3, bh0, bh1);
    q4_tc_mma(au, ua0, ua1, ua2, ua3, bl0, bl1);
#else
    uint32_t bh0, bh1;
    q4_tc_h4(xv, bh0, bh1);
    q4_tc_mma(ag, ga0, ga1, ga2, ga3, bh0, bh1);
    q4_tc_mma(au, ua0, ua1, ua2, ua3, bh0, bh1);
#endif
  }
  if (warp > 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      red[warp][lane][i] = ag[i];
      red[warp][lane][4 + i] = au[i];
    }
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int w = 1; w < NW; ++w) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        ag[i] += red[w][lane][i];
        au[i] += red[w][lane][4 + i];
      }
    }
    const int ra_ = blk * 16 + g, rb_ = ra_ + 8;
    const int n0 = 2 * t, n1 = n0 + 1;
    if (n0 < M) {
      h[(size_t)n0 * 512 + ra_] = q4c_silu(ag[0]) * au[0];
      h[(size_t)n0 * 512 + rb_] = q4c_silu(ag[2]) * au[2];
    }
    if (n1 < M) {
      h[(size_t)n1 * 512 + ra_] = q4c_silu(ag[1]) * au[1];
      h[(size_t)n1 * 512 + rb_] = q4c_silu(ag[3]) * au[3];
    }
  }
}

// ───────────────────────────── KO-Gate ─────────────────────────────

// logits[m, i] += alpha * sum_r U[r, i] * dot(V[r, :], h[m, :])   (rank-r; 블록마다 dot을 재계산)
// grid = (ceil(vocab/256), M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_apply_ko_gate_f32(const float* __restrict__ h, const float* __restrict__ V,
                        const float* __restrict__ U, float* __restrict__ logits, int hidden,
                        int vocab, int rank, float alpha) {
  __shared__ float red[8];
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int i = blockIdx.x * 256 + tid;
  const float* hm = h + (size_t)m * hidden;
  float add = 0.f;
  for (int r = 0; r < rank; ++r) {
    const float* vr = V + (size_t)r * hidden;
    float p = 0.f;
    for (int k = tid; k < hidden; k += 256) p = fmaf(__ldg(vr + k), __ldg(hm + k), p);
    p = q4_warp_sum(p);
    if (lane == 0) red[warp] = p;
    __syncthreads();
    float d = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) d += red[w];
    __syncthreads();
    if (i < vocab) add = fmaf(alpha * d, __ldg(U + (size_t)r * vocab + i), add);
  }
  if (i < vocab) logits[(size_t)m * vocab + i] += add;
}

// ═════════════════════════════════════════════════════════════════════════════
// Phase 1B-2b: D2H 0회 Grouped MoE (top-8 라우팅 → 전문가 8개 동시 GEMV → SwiGLU+회전 → down → 가중 합)
// 모든 커널은 CUDA Graph 캡처 가능(호스트 동기·가변 인자 없음). 전문가 번호는 GPU 버퍼 `top_ids`에서 읽는다.
// ═════════════════════════════════════════════════════════════════════════════

// 라우터: mlp.gate [256,2048] BF16 GEMV → softmax → top-8 → 합 1 재정규화를 한 커널에서 끝낸다.
// 블록 b(0..31)의 워프 w가 전문가 8b+w 행을 처리하고, 마지막으로 도착한 블록이 top-8을 확정한다(결정적).
// block 0 워프 0은 공유 전문가 게이트 `sigmoid(shared_expert_gate · x)`도 `sg_out[0]`에 쓴다.
// 카운터는 마지막 블록이 0으로 되돌린다(재실행·그래프 반복 안전). grid = 32, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_moe_router_top8_f32(const float* __restrict__ x, const uint16_t* __restrict__ wr,
                          const uint16_t* __restrict__ wsg, float* logits, unsigned int* counter,
                          int* top_ids, float* top_w, float* sg_out) {
  __shared__ int is_last;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int e = blockIdx.x * 8 + warp;
  {
    float acc = 0.f;
    const uint4* row = reinterpret_cast<const uint4*>(wr + (size_t)e * 2048);
    for (int c = lane; c < 256; c += 32) {
      const uint4 w = __ldg(row + c);
      const float4 xa = q4c_ld4(x + c * 8), xb = q4c_ld4(x + c * 8 + 4);
      acc = fmaf(q4c_bf_lo(w.x), xa.x, acc); acc = fmaf(q4c_bf_hi(w.x), xa.y, acc);
      acc = fmaf(q4c_bf_lo(w.y), xa.z, acc); acc = fmaf(q4c_bf_hi(w.y), xa.w, acc);
      acc = fmaf(q4c_bf_lo(w.z), xb.x, acc); acc = fmaf(q4c_bf_hi(w.z), xb.y, acc);
      acc = fmaf(q4c_bf_lo(w.w), xb.z, acc); acc = fmaf(q4c_bf_hi(w.w), xb.w, acc);
    }
    acc = q4c_warp_sum(acc);
    if (lane == 0) logits[e] = acc;
  }
  if (blockIdx.x == 0 && warp == 0) {
    float acc = 0.f;
    const uint4* row = reinterpret_cast<const uint4*>(wsg);
    for (int c = lane; c < 256; c += 32) {
      const uint4 w = __ldg(row + c);
      const float4 xa = q4c_ld4(x + c * 8), xb = q4c_ld4(x + c * 8 + 4);
      acc = fmaf(q4c_bf_lo(w.x), xa.x, acc); acc = fmaf(q4c_bf_hi(w.x), xa.y, acc);
      acc = fmaf(q4c_bf_lo(w.y), xa.z, acc); acc = fmaf(q4c_bf_hi(w.y), xa.w, acc);
      acc = fmaf(q4c_bf_lo(w.z), xb.x, acc); acc = fmaf(q4c_bf_hi(w.z), xb.y, acc);
      acc = fmaf(q4c_bf_lo(w.w), xb.z, acc); acc = fmaf(q4c_bf_hi(w.w), xb.w, acc);
    }
    acc = q4c_warp_sum(acc);
    if (lane == 0) sg_out[0] = q4c_sigmoid(acc);
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned int prev = atomicAdd(counter, 1u);
    is_last = (prev == gridDim.x - 1) ? 1 : 0;
  }
  __syncthreads();
  if (!is_last || warp != 0) return;
  __threadfence();
  // 워프 0 하나가 softmax + top-8을 끝낸다(블록 배리어 없음). 레인 l은 전문가 8l..8l+7을 담당하고
  // 확률은 smem(sp)에 두어 선택된 항목을 -1로 지운다(동적 인덱스 → 스택 프레임 0 유지).
  __shared__ float sp[256];
  float mx = -INFINITY;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = __ldcg(logits + lane * 8 + i);
    sp[lane * 8 + i] = v;
    mx = fmaxf(mx, v);
  }
  mx = q4c_warp_max(mx);
  float ex = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float e = expf(sp[lane * 8 + i] - mx);
    sp[lane * 8 + i] = e;
    ex += e;
  }
  const float sum = q4c_warp_sum(ex);
#pragma unroll
  for (int i = 0; i < 8; ++i) sp[lane * 8 + i] = sp[lane * 8 + i] / sum;
  __syncwarp();
  float sel_p = 0.f, tot = 0.f;
  int sel_i = 0;
  for (int r = 0; r < 8; ++r) {
    float bv = sp[lane * 8];
    int bi = lane * 8;
#pragma unroll
    for (int i = 1; i < 8; ++i) {
      const float c = sp[lane * 8 + i];
      if (c > bv) { bv = c; bi = lane * 8 + i; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((bi >> 3) == lane) sp[bi] = -1.0f;
    __syncwarp();
    if (lane == r) { sel_p = bv; sel_i = bi; }
    tot += bv;  // 모든 레인이 같은 순서(r=0..7)로 누적
  }
  tot = fmaxf(tot, 6.1035156e-5f);
  if (lane < 8) {
    top_ids[lane] = sel_i;
    top_w[lane] = sel_p / tot;
  }
  if (lane == 0) *counter = 0u;
}

// gate_up 출력(회전 기저)의 H_out(128)·S_out 역회전 + SwiGLU + down 입력 회전(S_in·H_in(256))을 슬롯별로 한 번에.
// y_gu[8][1024] → xdn[8][512]. grid = 8 슬롯, block = 256(워프 8개).
extern "C" __global__ void __launch_bounds__(256)
qwen4_moe_swiglu_rht_f32(const float* __restrict__ y_gu, const int* __restrict__ ids,
                         const uint64_t* __restrict__ tb_gu_osign, const uint64_t* __restrict__ tb_dn_sin,
                         float* __restrict__ xdn) {
  __shared__ float yv[1024];
  const int slot = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  ids += blockIdx.y * 8;  // 토큰(행) 오프셋
  y_gu += (size_t)blockIdx.y * 8 * 1024;
  xdn += (size_t)blockIdx.y * 8 * 512;
  const int e = ids[slot];
  const uint32_t* osg = reinterpret_cast<const uint32_t*>(tb_gu_osign[e]);
  {
    const float4 v = q4c_ld4(y_gu + (size_t)slot * 1024 + warp * 128 + lane * 4);
    const float4 o = q4c_h128_out(v, osg, warp * 128, lane);
    *reinterpret_cast<float4*>(&yv[warp * 128 + lane * 4]) = o;
  }
  __syncthreads();
  if (warp < 2) {
    const uint32_t* sin_ = reinterpret_cast<const uint32_t*>(tb_dn_sin[e]);
    float v[8];
    const int base = warp * 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = q4c_silu(yv[base + i]) * yv[512 + base + i];
    q4c_sign_in8(v, sin_, base);
    q4c_wht256(v, lane);
    const float sc = 1.0f / sqrtf(256.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= sc;
    q4c_st8(xdn + (size_t)slot * 512 + base, v);
  }
}

// down 출력 8슬롯의 H_out(128)·S_out 역회전 + 라우팅 가중 합(슬롯 순서 고정) + 게이트된 공유 전문가 합산.
// y_dn[8][2048], y_sh[2048], sg(스칼라) → blk_out[2048]. grid = 16(128열 블록), block = 256(워프 = 슬롯).
extern "C" __global__ void __launch_bounds__(256)
qwen4_moe_down_reduce_f32(const float* __restrict__ y_dn, const int* __restrict__ ids,
                          const float* __restrict__ w8, const uint64_t* __restrict__ tb_dn_osign,
                          const float* __restrict__ y_sh, const float* __restrict__ sg, float* __restrict__ blk_out) {
  __shared__ float part[8][128];
  const int blk = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int slot = threadIdx.x >> 5;
  ids += blockIdx.y * 8;  // 토큰(행) 오프셋
  w8 += blockIdx.y * 8;
  y_dn += (size_t)blockIdx.y * 8 * 2048;
  y_sh += (size_t)blockIdx.y * 2048;
  sg += blockIdx.y;
  blk_out += (size_t)blockIdx.y * 2048;
  const int e = ids[slot];
  const uint32_t* osg = reinterpret_cast<const uint32_t*>(tb_dn_osign[e]);
  const float4 v = q4c_ld4(y_dn + (size_t)slot * 2048 + blk * 128 + lane * 4);
  const float4 o = q4c_h128_out(v, osg, blk * 128, lane);
  *reinterpret_cast<float4*>(&part[slot][lane * 4]) = o;
  __syncthreads();
  if (threadIdx.x < 128) {
    const int j = threadIdx.x;
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) acc += w8[s] * part[s][j];
    acc += sg[0] * __ldg(y_sh + blk * 128 + j);
    blk_out[blk * 128 + j] = acc;
  }
}

// 공유 전문가 gate/up(BF16 [512,2048] 2개) + SwiGLU: h[i] = silu(g_i)·u_i. 워프당 행 1개, grid = 64, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_shared_gu_swiglu_bf16(const float* __restrict__ x, const uint16_t* __restrict__ wg,
                            const uint16_t* __restrict__ wu, float* __restrict__ h) {
  const int lane = threadIdx.x & 31;
  const int i = blockIdx.x * 8 + (threadIdx.x >> 5);
  float ag = 0.f, au = 0.f;
  const uint4* rg = reinterpret_cast<const uint4*>(wg + (size_t)i * 2048);
  const uint4* ru = reinterpret_cast<const uint4*>(wu + (size_t)i * 2048);
  for (int c = lane; c < 256; c += 32) {
    const uint4 a = __ldg(rg + c), b = __ldg(ru + c);
    const float4 xa = q4c_ld4(x + c * 8), xb = q4c_ld4(x + c * 8 + 4);
    ag = fmaf(q4c_bf_lo(a.x), xa.x, ag); ag = fmaf(q4c_bf_hi(a.x), xa.y, ag);
    ag = fmaf(q4c_bf_lo(a.y), xa.z, ag); ag = fmaf(q4c_bf_hi(a.y), xa.w, ag);
    ag = fmaf(q4c_bf_lo(a.z), xb.x, ag); ag = fmaf(q4c_bf_hi(a.z), xb.y, ag);
    ag = fmaf(q4c_bf_lo(a.w), xb.z, ag); ag = fmaf(q4c_bf_hi(a.w), xb.w, ag);
    au = fmaf(q4c_bf_lo(b.x), xa.x, au); au = fmaf(q4c_bf_hi(b.x), xa.y, au);
    au = fmaf(q4c_bf_lo(b.y), xa.z, au); au = fmaf(q4c_bf_hi(b.y), xa.w, au);
    au = fmaf(q4c_bf_lo(b.z), xb.x, au); au = fmaf(q4c_bf_hi(b.z), xb.y, au);
    au = fmaf(q4c_bf_lo(b.w), xb.z, au); au = fmaf(q4c_bf_hi(b.w), xb.w, au);
  }
  ag = q4c_warp_sum(ag);
  au = q4c_warp_sum(au);
  if (lane == 0) h[i] = q4c_silu(ag) * au;
}

// ═════════════════════════════════════════════════════════════════════════════
// 검증창(M≤8 토큰) MoE: 라우터(M행) + 중복 전문가 제거 계획 + 전문가당 가중치 1회 로드(Weight-Stationary)
// ═════════════════════════════════════════════════════════════════════════════

// 라우터 M행: 워프가 전문가 행 하나(BF16 2048)를 한 번 읽어 M개 토큰 dot을 동시에 낸다. 마지막 도착 블록이 토큰마다 워프 1개로
// softmax+top-8(M=1 커널과 같은 코드)을 끝내고, 이어서 토큰들의 전문가 합집합을 압축한다:
//   uids[u] = 고유 전문가 번호, umask[u] = 그 전문가를 고른 토큰 비트마스크, n_uniq[0] = 고유 개수.
// grid = 32, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_moe_router_m_f32(const float* __restrict__ x, const uint16_t* __restrict__ wr, const uint16_t* __restrict__ wsg,
                       float* logits, unsigned int* counter, int* top_ids, float* top_w, float* sg_out,
                       int* uids, unsigned int* umask, int* n_uniq, int M) {
  __shared__ int is_last;
  __shared__ float sp[8][256];
  __shared__ int sel[8][8];
  __shared__ int wcnt_s[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int e = blockIdx.x * 8 + warp;
  {
    float acc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.f;
    const uint4* row = reinterpret_cast<const uint4*>(wr + (size_t)e * 2048);
    for (int c = lane; c < 256; c += 32) {
      const uint4 w = __ldg(row + c);
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        if (m < M) {
          const float4 xa = q4c_ld4(x + (size_t)m * 2048 + c * 8), xb = q4c_ld4(x + (size_t)m * 2048 + c * 8 + 4);
          float a = acc[m];
          a = fmaf(q4c_bf_lo(w.x), xa.x, a); a = fmaf(q4c_bf_hi(w.x), xa.y, a);
          a = fmaf(q4c_bf_lo(w.y), xa.z, a); a = fmaf(q4c_bf_hi(w.y), xa.w, a);
          a = fmaf(q4c_bf_lo(w.z), xb.x, a); a = fmaf(q4c_bf_hi(w.z), xb.y, a);
          a = fmaf(q4c_bf_lo(w.w), xb.z, a); a = fmaf(q4c_bf_hi(w.w), xb.w, a);
          acc[m] = a;
        }
      }
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < M) {
        const float r = q4c_warp_sum(acc[m]);
        if (lane == 0) logits[(size_t)m * 256 + e] = r;
      }
    }
  }
  if (blockIdx.x == 0 && warp == 0) {
    float acc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.f;
    const uint4* row = reinterpret_cast<const uint4*>(wsg);
    for (int c = lane; c < 256; c += 32) {
      const uint4 w = __ldg(row + c);
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        if (m < M) {
          const float4 xa = q4c_ld4(x + (size_t)m * 2048 + c * 8), xb = q4c_ld4(x + (size_t)m * 2048 + c * 8 + 4);
          float a = acc[m];
          a = fmaf(q4c_bf_lo(w.x), xa.x, a); a = fmaf(q4c_bf_hi(w.x), xa.y, a);
          a = fmaf(q4c_bf_lo(w.y), xa.z, a); a = fmaf(q4c_bf_hi(w.y), xa.w, a);
          a = fmaf(q4c_bf_lo(w.z), xb.x, a); a = fmaf(q4c_bf_hi(w.z), xb.y, a);
          a = fmaf(q4c_bf_lo(w.w), xb.z, a); a = fmaf(q4c_bf_hi(w.w), xb.w, a);
          acc[m] = a;
        }
      }
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < M) {
        const float r = q4c_warp_sum(acc[m]);
        if (lane == 0) sg_out[m] = q4c_sigmoid(r);
      }
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned int prev = atomicAdd(counter, 1u);
    is_last = (prev == gridDim.x - 1) ? 1 : 0;
  }
  __syncthreads();
  if (!is_last) return;
  __threadfence();
  if (warp < M) {  // 토큰 warp의 softmax + top-8 (M=1 라우터와 같은 연산)
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float v = __ldcg(logits + (size_t)warp * 256 + lane * 8 + i);
      sp[warp][lane * 8 + i] = v;
      mx = fmaxf(mx, v);
    }
    mx = q4c_warp_max(mx);
    float ex = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float ee = expf(sp[warp][lane * 8 + i] - mx);
      sp[warp][lane * 8 + i] = ee;
      ex += ee;
    }
    const float sum = q4c_warp_sum(ex);
#pragma unroll
    for (int i = 0; i < 8; ++i) sp[warp][lane * 8 + i] = sp[warp][lane * 8 + i] / sum;
    __syncwarp();
    float sel_p = 0.f, tot = 0.f;
    int sel_i = 0;
    for (int r = 0; r < 8; ++r) {
      float bv = sp[warp][lane * 8];
      int bi = lane * 8;
#pragma unroll
      for (int i = 1; i < 8; ++i) {
        const float c = sp[warp][lane * 8 + i];
        if (c > bv) { bv = c; bi = lane * 8 + i; }
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      if ((bi >> 3) == lane) sp[warp][bi] = -1.0f;
      __syncwarp();
      if (lane == r) { sel_p = bv; sel_i = bi; }
      tot += bv;
    }
    tot = fmaxf(tot, 6.1035156e-5f);
    if (lane < 8) {
      top_ids[warp * 8 + lane] = sel_i;
      top_w[warp * 8 + lane] = sel_p / tot;
      sel[warp][lane] = sel_i;
    }
  }
  __syncthreads();
  {  // 전문가 합집합 압축(스레드 = 전문가 번호)
    const int t = threadIdx.x;
    unsigned int mk = 0;
    for (int m = 0; m < M; ++m) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (sel[m][k] == t) mk |= 1u << m;
      }
    }
    const bool has = mk != 0;
    const unsigned int bal = __ballot_sync(0xffffffffu, has);
    const int wpos = __popc(bal & ((1u << lane) - 1u));
    if (lane == 0) wcnt_s[warp] = __popc(bal);
    __syncthreads();
    int base = 0, total = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) base += wcnt_s[w];
      total += wcnt_s[w];
    }
    if (has) {
      uids[base + wpos] = t;
      umask[base + wpos] = mk;
    }
    if (t == 0) {
      *n_uniq = total;
      *counter = 0u;
    }
  }
}

// 공유 전문가 gate/up(BF16 [512,2048] 2개) + SwiGLU, M행: 워프당 행 1개, 가중치 1회 로드로 M개 토큰 dot. grid = 64, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_shared_gu_swiglu_bf16_m(const float* __restrict__ x, const uint16_t* __restrict__ wg,
                              const uint16_t* __restrict__ wu, float* __restrict__ h, int M) {
  const int lane = threadIdx.x & 31;
  const int i = blockIdx.x * 8 + (threadIdx.x >> 5);
  float ag[8], au[8];
#pragma unroll
  for (int m = 0; m < 8; ++m) { ag[m] = 0.f; au[m] = 0.f; }
  const uint4* rg = reinterpret_cast<const uint4*>(wg + (size_t)i * 2048);
  const uint4* ru = reinterpret_cast<const uint4*>(wu + (size_t)i * 2048);
  for (int c = lane; c < 256; c += 32) {
    const uint4 a = __ldg(rg + c), b = __ldg(ru + c);
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < M) {
        const float4 xa = q4c_ld4(x + (size_t)m * 2048 + c * 8), xb = q4c_ld4(x + (size_t)m * 2048 + c * 8 + 4);
        float g = ag[m], u = au[m];
        g = fmaf(q4c_bf_lo(a.x), xa.x, g); g = fmaf(q4c_bf_hi(a.x), xa.y, g);
        g = fmaf(q4c_bf_lo(a.y), xa.z, g); g = fmaf(q4c_bf_hi(a.y), xa.w, g);
        g = fmaf(q4c_bf_lo(a.z), xb.x, g); g = fmaf(q4c_bf_hi(a.z), xb.y, g);
        g = fmaf(q4c_bf_lo(a.w), xb.z, g); g = fmaf(q4c_bf_hi(a.w), xb.w, g);
        u = fmaf(q4c_bf_lo(b.x), xa.x, u); u = fmaf(q4c_bf_hi(b.x), xa.y, u);
        u = fmaf(q4c_bf_lo(b.y), xa.z, u); u = fmaf(q4c_bf_hi(b.y), xa.w, u);
        u = fmaf(q4c_bf_lo(b.z), xb.x, u); u = fmaf(q4c_bf_hi(b.z), xb.y, u);
        u = fmaf(q4c_bf_lo(b.w), xb.z, u); u = fmaf(q4c_bf_hi(b.w), xb.w, u);
        ag[m] = g; au[m] = u;
      }
    }
  }
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    if (m < M) {
      const float g = q4c_warp_sum(ag[m]);
      const float u = q4c_warp_sum(au[m]);
      if (lane == 0) h[(size_t)m * 512 + i] = q4c_silu(g) * u;
    }
  }
}

// 라우터 top-8 + 고유 전문가 합집합 압축 + 공유 전문가 게이트(sigmoid) — 로짓은 BF16 TC 커널이 먼저 계산한다.
// grid = 1, block = 256. 워프(0..M-1)가 레지스터 v[8]로 softmax+top-8(SMEM 8 KiB 제거), wsg 로드는 커널 선두 선발행.
extern "C" __global__ void __launch_bounds__(256)
qwen4_moe_router_top8_m_f32(const float* __restrict__ x, const uint16_t* __restrict__ wsg,
                            const float* __restrict__ logits, int* __restrict__ top_ids, float* __restrict__ top_w,
                            float* __restrict__ sg_out, int* __restrict__ uids, unsigned int* __restrict__ umask,
                            int* __restrict__ n_uniq, int M) {
  __shared__ int sel[8][8];
  __shared__ int wcnt_s[8];
  __shared__ float sgr[8][8];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int e0 = tid * 8;
  // wsg(BF16 4 KiB) 선두 선발행: softmax/top-8/합집합 계산 동안 L2 지연 은닉
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wsg + e0));
  if (warp < M) {
    const float* lg = logits + (size_t)warp * 256 + lane * 8;
    const float4 l0 = __ldcg(reinterpret_cast<const float4*>(lg));
    const float4 l1 = __ldcg(reinterpret_cast<const float4*>(lg + 4));
    float v[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
    float mx = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])), fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
    mx = q4c_warp_max(mx);
    float ex = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = expf(v[i] - mx);
      ex += v[i];
    }
    const float inv_sum = 1.0f / q4c_warp_sum(ex);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv_sum;
    float sel_p = 0.f, tot = 0.f;
    int sel_i = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      float bv = v[0];
      int bi = lane * 8;
#pragma unroll
      for (int i = 1; i < 8; ++i) {
        if (v[i] > bv) { bv = v[i]; bi = lane * 8 + i; }
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      if ((bi >> 3) == lane) {
        const int wi = bi & 7;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (i == wi) v[i] = -1.0f;
        }
      }
      if (lane == r) { sel_p = bv; sel_i = bi; }
      tot += bv;
    }
    tot = fmaxf(tot, 6.1035156e-5f);
    if (lane < 8) {
      top_ids[warp * 8 + lane] = sel_i;
      top_w[warp * 8 + lane] = sel_p / tot;
      sel[warp][lane] = sel_i;
    }
  }
  __syncthreads();
  {  // 전문가 합집합 압축(스레드 = 전문가 번호)
    unsigned int mk = 0;
    for (int m = 0; m < M; ++m) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (sel[m][k] == tid) mk |= 1u << m;
      }
    }
    const bool has = mk != 0;
    const unsigned int bal = __ballot_sync(0xffffffffu, has);
    const int wpos = __popc(bal & ((1u << lane) - 1u));
    if (lane == 0) wcnt_s[warp] = __popc(bal);
    __syncthreads();
    int base = 0, total = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) base += wcnt_s[w];
      total += wcnt_s[w];
    }
    if (has) {
      uids[base + wpos] = tid;
      umask[base + wpos] = mk;
    }
    if (tid == 0) *n_uniq = total;
  }
  {  // 공유 전문가 게이트 dot: sg_out[m] = sigmoid(wsg · x[m])
    float wf[8];
    q4c_unpack_bf8(wv, wf);
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < M) {
        const float4 xa = __ldg(reinterpret_cast<const float4*>(x + (size_t)m * 2048 + e0));
        const float4 xb = __ldg(reinterpret_cast<const float4*>(x + (size_t)m * 2048 + e0 + 4));
        float a = 0.f;
        a = fmaf(wf[0], xa.x, fmaf(wf[1], xa.y, fmaf(wf[2], xa.z, fmaf(wf[3], xa.w, a))));
        a = fmaf(wf[4], xb.x, fmaf(wf[5], xb.y, fmaf(wf[6], xb.z, fmaf(wf[7], xb.w, a))));
        const float v = q4c_warp_sum(a);
        if (lane == 0) sgr[warp][m] = v;
      }
    }
    __syncthreads();
    if (tid < M) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) s += sgr[w][tid];
      sg_out[tid] = q4c_sigmoid(s);
    }
  }
}

// 3) BF16 exact Tensor Core M≤16 (가중치 1회 로드 → acc0 + acc1).
template <int NW>
__device__ __forceinline__ void q4_gemv_bf16_tc_m16_body(const float* __restrict__ x, const uint16_t* __restrict__ wt,
                                                         float* __restrict__ y, int N, int K, int M) {
  __shared__ float red[NW][32][8];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int blk = blockIdx.x;
  const int tc = K >> 4;
  const uint16_t* wA = wt + (size_t)(blk * 16 + g) * K;
  const uint16_t* wB = wt + (size_t)(blk * 16 + g + 8) * K;
  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};
  const bool act0 = g < M, act1 = (g + 8) < M;
  for (int j = warp; j < tc; j += NW) {
    const int col = j * 16 + 4 * t;
    const uint2 wa = __ldg(reinterpret_cast<const uint2*>(wA + col));
    const uint2 wb = __ldg(reinterpret_cast<const uint2*>(wB + col));
    const uint32_t a0 = q4_tc_bf16x2_f16x2(wa.x), a1 = q4_tc_bf16x2_f16x2(wb.x);
    const uint32_t a2 = q4_tc_bf16x2_f16x2(wa.y), a3 = q4_tc_bf16x2_f16x2(wb.y);
    float4 xv0 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (act0) xv0 = __ldg(reinterpret_cast<const float4*>(x + (size_t)g * K + col));
    uint32_t bh0, bh1, bl0, bl1;
    q4_tc_hl4(xv0, bh0, bh1, bl0, bl1);
    q4_tc_mma(acc0, a0, a1, a2, a3, bh0, bh1);
    q4_tc_mma(acc0, a0, a1, a2, a3, bl0, bl1);
    if (M > 8) {
      float4 xv1 = make_float4(0.f, 0.f, 0.f, 0.f);
      if (act1) xv1 = __ldg(reinterpret_cast<const float4*>(x + (size_t)(g + 8) * K + col));
      q4_tc_hl4(xv1, bh0, bh1, bl0, bl1);
      q4_tc_mma(acc1, a0, a1, a2, a3, bh0, bh1);
      q4_tc_mma(acc1, a0, a1, a2, a3, bl0, bl1);
    }
  }
  if (NW > 1) {
    if (warp > 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) { red[warp][lane][i] = acc0[i]; red[warp][lane][4 + i] = acc1[i]; }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int w = 1; w < NW; ++w) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc0[i] += red[w][lane][i]; acc1[i] += red[w][lane][4 + i]; }
      }
    }
  }
  if (warp == 0) {
    const int ra_ = blk * 16 + g, rb_ = ra_ + 8;
    const int n0 = 2 * t, n1 = n0 + 1;
    if (n0 < M) { y[(size_t)n0 * N + ra_] = acc0[0]; y[(size_t)n0 * N + rb_] = acc0[2]; }
    if (n1 < M) { y[(size_t)n1 * N + ra_] = acc0[1]; y[(size_t)n1 * N + rb_] = acc0[3]; }
    if (n0 + 8 < M) { y[(size_t)(n0 + 8) * N + ra_] = acc1[0]; y[(size_t)(n0 + 8) * N + rb_] = acc1[2]; }
    if (n1 + 8 < M) { y[(size_t)(n1 + 8) * N + ra_] = acc1[1]; y[(size_t)(n1 + 8) * N + rb_] = acc1[3]; }
  }
}

extern "C" __global__ void __launch_bounds__(128)
qwen4_gemv_bf16_tc_m16_w4(const float* __restrict__ x, const uint16_t* __restrict__ wt, float* __restrict__ y,
                          int N, int K, int M) { q4_gemv_bf16_tc_m16_body<4>(x, wt, y, N, K, M); }

extern "C" __global__ void __launch_bounds__(512)
qwen4_gemv_bf16_tc_m16_w16(const float* __restrict__ x, const uint16_t* __restrict__ wt, float* __restrict__ y,
                           int N, int K, int M) { q4_gemv_bf16_tc_m16_body<16>(x, wt, y, N, K, M); }

// 4) 공유 전문가 gate/up + SwiGLU M≤16 Tensor Core (가중치 1회 로드 → 2패스). grid = 32, block = 128.
extern "C" __global__ void __launch_bounds__(128)
qwen4_shared_gu_swiglu_tc_bf16_m16(const float* __restrict__ x, const uint16_t* __restrict__ wg,
                                   const uint16_t* __restrict__ wu, float* __restrict__ h, int M) {
  constexpr int NW = 4;
  __shared__ float red[NW][32][16];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int blk = blockIdx.x;
  const int col0 = (blk * 16 + g) * 2048;
  const int tc = 2048 >> 4;
  float ag0[4] = {0.f, 0.f, 0.f, 0.f}, au0[4] = {0.f, 0.f, 0.f, 0.f};
  float ag1[4] = {0.f, 0.f, 0.f, 0.f}, au1[4] = {0.f, 0.f, 0.f, 0.f};
  const bool act0 = g < M, act1 = (g + 8) < M;
  for (int j = warp; j < tc; j += NW) {
    const int col = j * 16 + 4 * t;
    const uint2 wga = __ldg(reinterpret_cast<const uint2*>(wg + col0 + col));
    const uint2 wgb = __ldg(reinterpret_cast<const uint2*>(wg + col0 + 8 * 2048 + col));
    const uint2 wua = __ldg(reinterpret_cast<const uint2*>(wu + col0 + col));
    const uint2 wub = __ldg(reinterpret_cast<const uint2*>(wu + col0 + 8 * 2048 + col));
    const uint32_t ga0 = q4_tc_bf16x2_f16x2(wga.x), ga1 = q4_tc_bf16x2_f16x2(wgb.x);
    const uint32_t ga2 = q4_tc_bf16x2_f16x2(wga.y), ga3 = q4_tc_bf16x2_f16x2(wgb.y);
    const uint32_t ua0 = q4_tc_bf16x2_f16x2(wua.x), ua1 = q4_tc_bf16x2_f16x2(wub.x);
    const uint32_t ua2 = q4_tc_bf16x2_f16x2(wua.y), ua3 = q4_tc_bf16x2_f16x2(wub.y);
    float4 xv0 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (act0) xv0 = __ldg(reinterpret_cast<const float4*>(x + (size_t)g * 2048 + col));
    uint32_t bh0, bh1, bl0, bl1;
    q4_tc_hl4(xv0, bh0, bh1, bl0, bl1);
    q4_tc_mma(ag0, ga0, ga1, ga2, ga3, bh0, bh1); q4_tc_mma(ag0, ga0, ga1, ga2, ga3, bl0, bl1);
    q4_tc_mma(au0, ua0, ua1, ua2, ua3, bh0, bh1); q4_tc_mma(au0, ua0, ua1, ua2, ua3, bl0, bl1);
    if (M > 8) {
      float4 xv1 = make_float4(0.f, 0.f, 0.f, 0.f);
      if (act1) xv1 = __ldg(reinterpret_cast<const float4*>(x + (size_t)(g + 8) * 2048 + col));
      q4_tc_hl4(xv1, bh0, bh1, bl0, bl1);
      q4_tc_mma(ag1, ga0, ga1, ga2, ga3, bh0, bh1); q4_tc_mma(ag1, ga0, ga1, ga2, ga3, bl0, bl1);
      q4_tc_mma(au1, ua0, ua1, ua2, ua3, bh0, bh1); q4_tc_mma(au1, ua0, ua1, ua2, ua3, bl0, bl1);
    }
  }
  if (warp > 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      red[warp][lane][i] = ag0[i]; red[warp][lane][4 + i] = au0[i];
      red[warp][lane][8 + i] = ag1[i]; red[warp][lane][12 + i] = au1[i];
    }
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int w = 1; w < NW; ++w) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        ag0[i] += red[w][lane][i]; au0[i] += red[w][lane][4 + i];
        ag1[i] += red[w][lane][8 + i]; au1[i] += red[w][lane][12 + i];
      }
    }
    const int ra_ = blk * 16 + g, rb_ = ra_ + 8;
    const int n0 = 2 * t, n1 = n0 + 1;
    if (n0 < M) { h[(size_t)n0 * 512 + ra_] = q4c_silu(ag0[0]) * au0[0]; h[(size_t)n0 * 512 + rb_] = q4c_silu(ag0[2]) * au0[2]; }
    if (n1 < M) { h[(size_t)n1 * 512 + ra_] = q4c_silu(ag0[1]) * au0[1]; h[(size_t)n1 * 512 + rb_] = q4c_silu(ag0[3]) * au0[3]; }
    if (n0 + 8 < M) { h[(size_t)(n0 + 8) * 512 + ra_] = q4c_silu(ag1[0]) * au1[0]; h[(size_t)(n0 + 8) * 512 + rb_] = q4c_silu(ag1[2]) * au1[2]; }
    if (n1 + 8 < M) { h[(size_t)(n1 + 8) * 512 + ra_] = q4c_silu(ag1[1]) * au1[1]; h[(size_t)(n1 + 8) * 512 + rb_] = q4c_silu(ag1[3]) * au1[3]; }
  }
}

// 5) MoE 라우터 top-8 + 합집합(16비트 마스크) + 공유 게이트 (M≤16). grid = 1, block = 256.
extern "C" __global__ void __launch_bounds__(256)
qwen4_moe_router_top8_m16_f32(const float* __restrict__ x, const uint16_t* __restrict__ wsg,
                              const float* __restrict__ logits, int* __restrict__ top_ids, float* __restrict__ top_w,
                              float* __restrict__ sg_out, int* __restrict__ uids, unsigned int* __restrict__ umask,
                              int* __restrict__ n_uniq, int M) {
  __shared__ int sel[16][8];
  __shared__ int wcnt_s[8];
  __shared__ float sgr[8][16];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int e0 = tid * 8;
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wsg + e0));
  for (int pass = 0; pass < 2; ++pass) {
    const int m = pass * 8 + warp;
    if (m < M) {
      const float* lg = logits + (size_t)m * 256 + lane * 8;
      const float4 l0 = __ldcg(reinterpret_cast<const float4*>(lg));
      const float4 l1 = __ldcg(reinterpret_cast<const float4*>(lg + 4));
      float v[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
      float mx = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])), fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
      mx = q4c_warp_max(mx);
      float ex = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { v[i] = expf(v[i] - mx); ex += v[i]; }
      const float inv_sum = 1.0f / q4c_warp_sum(ex);
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] *= inv_sum;
      float sel_p = 0.f, tot = 0.f;
      int sel_i = 0;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        float bv = v[0]; int bi = lane * 8;
#pragma unroll
        for (int i = 1; i < 8; ++i) if (v[i] > bv) { bv = v[i]; bi = lane * 8 + i; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
          const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
          if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((bi >> 3) == lane) {
          const int wi = bi & 7;
#pragma unroll
          for (int i = 0; i < 8; ++i) if (i == wi) v[i] = -1.0f;
        }
        if (lane == r) { sel_p = bv; sel_i = bi; }
        tot += bv;
      }
      tot = fmaxf(tot, 6.1035156e-5f);
      if (lane < 8) {
        top_ids[m * 8 + lane] = sel_i;
        top_w[m * 8 + lane] = sel_p / tot;
        sel[m][lane] = sel_i;
      }
    }
  }
  __syncthreads();
  {
    unsigned int mk = 0;
    for (int m = 0; m < M; ++m) {
#pragma unroll
      for (int k = 0; k < 8; ++k) if (sel[m][k] == tid) mk |= 1u << m;
    }
    const bool has = mk != 0;
    const unsigned int bal = __ballot_sync(0xffffffffu, has);
    const int wpos = __popc(bal & ((1u << lane) - 1u));
    if (lane == 0) wcnt_s[warp] = __popc(bal);
    __syncthreads();
    int base = 0, total = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) { if (w < warp) base += wcnt_s[w]; total += wcnt_s[w]; }
    if (has) { uids[base + wpos] = tid; umask[base + wpos] = mk; }
    if (tid == 0) *n_uniq = total;
  }
  {
    float wf[8];
    q4c_unpack_bf8(wv, wf);
    for (int m = 0; m < M; ++m) {
      const float4 xa = __ldg(reinterpret_cast<const float4*>(x + (size_t)m * 2048 + e0));
      const float4 xb = __ldg(reinterpret_cast<const float4*>(x + (size_t)m * 2048 + e0 + 4));
      float a = 0.f;
      a = fmaf(wf[0], xa.x, fmaf(wf[1], xa.y, fmaf(wf[2], xa.z, fmaf(wf[3], xa.w, a))));
      a = fmaf(wf[4], xb.x, fmaf(wf[5], xb.y, fmaf(wf[6], xb.z, fmaf(wf[7], xb.w, a))));
      const float v = q4c_warp_sum(a);
      if (lane == 0) sgr[warp][m] = v;
    }
    __syncthreads();
    if (tid < M) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) s += sgr[w][tid];
      sg_out[tid] = q4c_sigmoid(s);
    }
  }
}
