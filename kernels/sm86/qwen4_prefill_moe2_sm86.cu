// `qwen4_prefill_moe2_sm86` — Qwen4 프리필 MoE int8 r2·SwiGLU/다운 축약.
// qwen4_prefill_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 qwen4_prefill_common.cuh.
// 호스트는 `cubin_registry::SPLIT_GROUPS`로 `qwen4_prefill_sm86` 그룹의 모듈 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "qwen4_prefill_common.cuh"

// MoE FP16 에필로그(RT=2 전용): y_gu / y_dn DRAM 트래픽을 절반(384→192 MiB/층)으로 줄인다.
template <int KIND>
__device__ __forceinline__ void pf_moe_epi_f16(const int (&acc)[2][PF_NT][4], int rowtile0, int N, __half* __restrict__ y,
                                               const int* out_s, int cnt, const __half* __restrict__ s_row, float unit,
                                               float* sOut, const float* tsx, const float* tcq) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  constexpr int RS = 132;
  const float corr = pf_i8_corr<KIND>();
  __syncthreads();
  const int nnt = (cnt + 7) >> 3;
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int rl = warp * 32 + rr * 16 + g;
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
  const int row0 = (rowtile0 - warp * 2) * 16;
  for (int i = warp; i < cnt; i += 4) {
    const float4 v = *reinterpret_cast<const float4*>(&sOut[i * RS + lane * 4]);
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h0);
    u.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(y + (size_t)out_s[i] * N + row0 + lane * 4) = u;
  }
}

// MoE 그룹 INT8 GEMM (RT=2, FP16 직출력 버전: y_gu/y_dn 트래픽 50% 절감).
extern "C" __global__ void __launch_bounds__(128, 1) pf_gemm_moe_i8r2_f16(
    const int8_t* __restrict__ xq, const float* __restrict__ sx, const float* __restrict__ sq,
    const uint64_t* __restrict__ tb_streams, const uint64_t* __restrict__ tb_srow,
    const uint32_t* __restrict__ tb_tier, const float* __restrict__ tb_unit, const int4* __restrict__ wl,
    const int* __restrict__ nwl, const int* __restrict__ sorted_slot, __half* __restrict__ y, int N, int K,
    int gu_mode) {
  __shared__ int xrow_s[PF_TB];
  __shared__ int out_s[PF_TB];
  __shared__ float tsx[PF_TB], tcq[PF_TB];
  __shared__ __align__(16) uint8_t smem[PF_I8_NST * PF_RA8 + PF_I8_NST * 4 * 2 * 1536];
  uint8_t* sA = smem;
  uint8_t* sW = smem + PF_I8_NST * PF_RA8;
  const int w = blockIdx.y;
  if (w >= *nwl) return;
  const int4 it = wl[w];
  const int e = it.x, cnt = it.z;
  for (int i = threadIdx.x; i < PF_TB; i += 128) {
    const int slot = sorted_slot[it.y + min(i, cnt - 1)];
    const int xr = gu_mode ? (slot >> 3) : slot;
    xrow_s[i] = xr;
    out_s[i] = slot;
    tsx[i] = __ldg(sx + xr);
    tcq[i] = __ldg(sq + xr);
  }
  __syncthreads();
  const int rowtile = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
  const int nnt = (cnt + 7) >> 3;
  int acc[2][PF_NT][4];
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int a = 0; a < PF_NT; ++a) { acc[r][a][0] = acc[r][a][1] = acc[r][a][2] = acc[r][a][3] = 0; }
  const void* wp = reinterpret_cast<const void*>(tb_streams[e]);
  const __half* sr = reinterpret_cast<const __half*>(tb_srow[e]);
  const float unit = tb_unit[e];
#define PF_MOEI8_F16_CASE(T)                                                                                       \
  case T:                                                                                                          \
    pf_warp_gemm_i8<T, 2>(wp, rowtile, K, xq, xrow_s, sA, sW, acc, nnt);                                           \
    pf_moe_epi_f16<T>(acc, rowtile, N, y, out_s, cnt, sr, unit, reinterpret_cast<float*>(smem), tsx, tcq);         \
    break;
  switch (tb_tier[e]) {
    PF_MOEI8_F16_CASE(0) PF_MOEI8_F16_CASE(1) PF_MOEI8_F16_CASE(2) PF_MOEI8_F16_CASE(3) PF_MOEI8_F16_CASE(4)
    PF_MOEI8_F16_CASE(5)
    default:
      pf_warp_gemm_i8<6, 2>(wp, rowtile, K, xq, xrow_s, sA, sW, acc, nnt);
      pf_moe_epi_f16<6>(acc, rowtile, N, y, out_s, cnt, sr, unit, reinterpret_cast<float*>(smem), tsx, tcq);
      break;
  }
#undef PF_MOEI8_F16_CASE
}

PF_MOE_I8(pf_gemm_moe_i8r2, 2, 1)

// 4) pf_moe_swiglu_rht_i8: qwen4_moe_swiglu_rht_f32 + pf_quant_i8(512) 단일 융합(xdn f32 32MB 왕복 + 40회 런치 제거).
//    grid = (8, M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_moe_swiglu_rht_i8(const float* __restrict__ y_gu, const int* __restrict__ ids,
                     const uint64_t* __restrict__ tb_gu_osign, const uint64_t* __restrict__ tb_dn_sin,
                     int8_t* __restrict__ xdn_q, float* __restrict__ sx_dn, float* __restrict__ sq_dn) {
  __shared__ float yv[1024];
  __shared__ float red[2];
  const int slot = blockIdx.x;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const size_t row = blockIdx.y;
  ids += row * 8;
  y_gu += row * 8 * 1024;
  const size_t gslot = row * 8 + slot;
  xdn_q += gslot * 512;
  const int e = ids[slot];
  const uint32_t* osg = reinterpret_cast<const uint32_t*>(tb_gu_osign[e]);
  {
    const float4 v = q4c_ld4(y_gu + (size_t)slot * 1024 + warp * 128 + lane * 4);
    const float4 o = q4c_h128_out(v, osg, warp * 128, lane);
    *reinterpret_cast<float4*>(&yv[warp * 128 + lane * 4]) = o;
  }
  __syncthreads();
  float v[8];
  if (warp < 2) {
    const uint32_t* sin_ = reinterpret_cast<const uint32_t*>(tb_dn_sin[e]);
    const int base = warp * 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = q4c_silu(yv[base + i]) * yv[512 + base + i];
    q4c_sign_in8(v, sin_, base);
    q4c_wht256(v, lane);
    const float sc = 1.0f / sqrtf(256.0f);
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] *= sc; am = fmaxf(am, fabsf(v[i])); }
    am = q4c_warp_max(am);
    if (lane == 0) red[warp] = am;
  }
  __syncthreads();
  const float am = fmaxf(red[0], red[1]);
  __syncthreads();
  if (warp < 2) {
    const int base = warp * 256 + lane * 8;
    const float invq = am > 0.f ? 127.0f / am : 0.f;
    int qi[8], qs = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { qi[i] = __float2int_rn(v[i] * invq); qs += qi[i]; }
    const uint32_t w0 = (uint32_t)(qi[0] & 255) | ((uint32_t)(qi[1] & 255) << 8) | ((uint32_t)(qi[2] & 255) << 16) | ((uint32_t)(qi[3] & 255) << 24);
    const uint32_t w1 = (uint32_t)(qi[4] & 255) | ((uint32_t)(qi[5] & 255) << 8) | ((uint32_t)(qi[6] & 255) << 16) | ((uint32_t)(qi[7] & 255) << 24);
    *reinterpret_cast<uint32_t*>(xdn_q + (base & ~31) + pf_i8_pos(base & 31)) = w0;
    *reinterpret_cast<uint32_t*>(xdn_q + (base & ~31) + pf_i8_pos((base + 4) & 31)) = w1;
    const float ws = q4c_warp_sum((float)qs);
    if (lane == 0) red[warp] = ws;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    sx_dn[gslot] = am / 127.0f;
    sq_dn[gslot] = red[0] + red[1];
  }
}

// 4b) pf_moe_swiglu_rht_i8_f16: FP16 y_gu 입력(DRAM 읽기 절반!) → H128 + SwiGLU + WHT256 + INT8 양자화.
//     grid = (8, M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_moe_swiglu_rht_i8_f16(const __half* __restrict__ y_gu, const int* __restrict__ ids,
                         const uint64_t* __restrict__ tb_gu_osign, const uint64_t* __restrict__ tb_dn_sin,
                         int8_t* __restrict__ xdn_q, float* __restrict__ sx_dn, float* __restrict__ sq_dn) {
  __shared__ float yv[1024];
  __shared__ float red[2];
  const int slot = blockIdx.x;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const size_t row = blockIdx.y;
  ids += row * 8;
  y_gu += row * 8 * 1024;
  const size_t gslot = row * 8 + slot;
  xdn_q += gslot * 512;
  const int e = ids[slot];
  const uint32_t* osg = reinterpret_cast<const uint32_t*>(tb_gu_osign[e]);
  {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(y_gu + (size_t)slot * 1024 + warp * 128 + lane * 4));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    const float4 v = make_float4(f0.x, f0.y, f1.x, f1.y);
    const float4 o = q4c_h128_out(v, osg, warp * 128, lane);
    *reinterpret_cast<float4*>(&yv[warp * 128 + lane * 4]) = o;
  }
  __syncthreads();
  float v[8];
  if (warp < 2) {
    const uint32_t* sin_ = reinterpret_cast<const uint32_t*>(tb_dn_sin[e]);
    const int base = warp * 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = q4c_silu(yv[base + i]) * yv[512 + base + i];
    q4c_sign_in8(v, sin_, base);
    q4c_wht256(v, lane);
    const float sc = 1.0f / sqrtf(256.0f);
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] *= sc; am = fmaxf(am, fabsf(v[i])); }
    am = q4c_warp_max(am);
    if (lane == 0) red[warp] = am;
  }
  __syncthreads();
  const float am = fmaxf(red[0], red[1]);
  __syncthreads();
  if (warp < 2) {
    const int base = warp * 256 + lane * 8;
    const float invq = am > 0.f ? 127.0f / am : 0.f;
    int qi[8], qs = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { qi[i] = __float2int_rn(v[i] * invq); qs += qi[i]; }
    const uint32_t w0 = (uint32_t)(qi[0] & 255) | ((uint32_t)(qi[1] & 255) << 8) | ((uint32_t)(qi[2] & 255) << 16) | ((uint32_t)(qi[3] & 255) << 24);
    const uint32_t w1 = (uint32_t)(qi[4] & 255) | ((uint32_t)(qi[5] & 255) << 8) | ((uint32_t)(qi[6] & 255) << 16) | ((uint32_t)(qi[7] & 255) << 24);
    *reinterpret_cast<uint32_t*>(xdn_q + (base & ~31) + pf_i8_pos(base & 31)) = w0;
    *reinterpret_cast<uint32_t*>(xdn_q + (base & ~31) + pf_i8_pos((base + 4) & 31)) = w1;
    const float ws = q4c_warp_sum((float)qs);
    if (lane == 0) red[warp] = ws;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    sx_dn[gslot] = am / 127.0f;
    sq_dn[gslot] = red[0] + red[1];
  }
}

// 4c) pf_moe_down_reduce_f16: FP16 y_dn 입력(256→128 MiB/층 절반!) → H128 + 가중합 + 공유 전문가 합산 → blk_out.
//     grid = (16, M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_moe_down_reduce_f16(const __half* __restrict__ y_dn, const int* __restrict__ ids,
                       const float* __restrict__ w8, const uint64_t* __restrict__ tb_dn_osign,
                       const float* __restrict__ y_sh, const float* __restrict__ sg, float* __restrict__ blk_out) {
  __shared__ float part[8][128];
  const int blk = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int slot = threadIdx.x >> 5;
  ids += blockIdx.y * 8;
  w8 += blockIdx.y * 8;
  y_dn += (size_t)blockIdx.y * 8 * 2048;
  y_sh += (size_t)blockIdx.y * 2048;
  sg += blockIdx.y;
  blk_out += (size_t)blockIdx.y * 2048;
  const int e = ids[slot];
  const uint32_t* osg = reinterpret_cast<const uint32_t*>(tb_dn_osign[e]);
  const uint2 u = __ldg(reinterpret_cast<const uint2*>(y_dn + (size_t)slot * 2048 + blk * 128 + lane * 4));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  const float4 v = make_float4(f0.x, f0.y, f1.x, f1.y);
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
