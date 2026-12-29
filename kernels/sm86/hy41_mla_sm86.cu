// Hy4.1-flash, sm_86. 모든 행은 독립적이며 grid의 M과 무관하게 같은 순서로 합산한다.
// 별도 표시가 없는 텐서는 연속 FP32, 위치와 선택 인덱스는 int32이다.
#include "qwen4_common.cuh"
#include <cuda_bf16.h>
#include <math_constants.h>

namespace {
constexpr int D = 3072, F = 4 * D;

// 입력은 CTA가 공유하고, 256레인별 누적과 8개 워프 합산 순서는 독립 RMSNorm과 같다.
__device__ __forceinline__ float ihc_inv(const float* v) {
  __shared__ float red[8];
  int t = threadIdx.x;
  __syncthreads();
  if (t < 256) {
    float ss = 0;
#pragma unroll
    for (int i = t; i < D; i += 256) ss += v[i] * v[i];
    ss = q4c_warp_sum(ss);
    if (!(t & 31)) red[t >> 5] = ss;
  }
  __syncthreads();
  float total = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) total += red[i];
  return rsqrtf(total / D + 1e-5f);
}
} // namespace

// grid=(N+1,M), block=1024. N개 내적과 제곱합을 서로 다른 SM으로 분산한다.
// 원래의 스레드별 12개 값과 워프별 32개 부분합 순서를 유지한다.
extern "C" __global__ void hy41_ihc_dot_kernel(
    const float* streams, const float* fn, float* dots) {
  int m = blockIdx.y, j = blockIdx.x, t = threadIdx.x;
  const float* x = streams + m * F;
  const float* w = j + 1 == gridDim.x ? x : fn + j * F;
  float v = 0;
#pragma unroll
  for (int i = t; i < F; i += 1024) v += x[i] * w[i];
  __shared__ float red[32];
  v = q4c_warp_sum(v);
  if (!(t & 31)) red[t >> 5] = v;
  __syncthreads();
  if (!t) {
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) sum += red[i];
    dots[m * gridDim.x + j] = sum;
  }
}

namespace {
template<int N>
__device__ __forceinline__ void ihc(const float* streams, const float* dots,
                                    const float* base, const float* scale,
                                    float* out, float* post, const void* norm, int bf) {
  __shared__ float pre[4], collapsed[D];
  int m = blockIdx.x, t = threadIdx.x;
  streams += m * F;
  dots += m * (N + 1);
  if (t < N) {
    float mix = dots[t] * rsqrtf(dots[N] / F + 1e-5f);
    float s = q4c_sigmoid(__fmul_rn(mix, scale[t / 4]) + base[t]);
    if (t < 4) pre[t] = s + 1e-6f;
    else post[m * 4 + t - 4] = 2.f * s + 1e-6f;
  }
  __syncthreads();
#pragma unroll
  for (int d = t; d < D; d += 1024) {
    float y = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) y += __fmul_rn(pre[i], streams[i * D + d]);
    collapsed[d] = y;
  }
  float inv = ihc_inv(collapsed);
#pragma unroll
  for (int d = t; d < D; d += 1024) {
    float w = bf ? q4c_bf16((const uint16_t*)norm, d) : ((const float*)norm)[d];
    out[m * D + d] = collapsed[d] * inv * w;
  }
}
} // namespace

// grid=M, block=1024. streams[M,4,3072], dots[M,9], base[8], scale[2].
extern "C" __global__ void hy41_ihc_pre_kernel(
    const float* streams, const float* dots, const float* hc_base, const float* hc_scale,
    float* collapsed, float* post_w, const void* norm, int bf) {
  ihc<8>(streams, dots, hc_base, hc_scale, collapsed, post_w, norm, bf);
}

// grid=M, block=1024. 선택적 공유 전문가 합산 → RMSNorm → 4개 잔차 갱신.
extern "C" __global__ void hy41_ihc_post_kernel(
    float* streams, const float* sub_out, const float* post_w,
    const void* norm, int bf, const float* shared) {
  __shared__ float v[D];
  int m = blockIdx.x, t = threadIdx.x;
#pragma unroll
  for (int d = t; d < D; d += 1024) {
    int idx = m * D + d;
    v[d] = shared ? sub_out[idx] + shared[idx] : sub_out[idx];
  }
  float inv = ihc_inv(v);
#pragma unroll
  for (int d = t; d < D; d += 1024) {
    float w = bf ? q4c_bf16((const uint16_t*)norm, d) : ((const float*)norm)[d];
    float y = v[d] * inv * w;
#pragma unroll
    for (int h = 0; h < 4; ++h)
      streams[m * F + h * D + d] += __fmul_rn(post_w[4 * m + h], y);
  }
}

// grid=M, block=1024. dots[M,5], base[4], scale[1].
extern "C" __global__ void hy41_ihc_head_collapse_kernel(
    const float* streams, const float* dots, const float* base, const float* scale,
    float* out, const void* norm, int bf) {
  ihc<4>(streams, dots, base, scale, out, nullptr, norm, bf);
}

// grid=M, block=256. x와 out은 같은 주소도 허용한다.
extern "C" __global__ void hy41_rmsnorm_f32_kernel(
    const float* x, const void* weight, float* out, int width, int w_is_bf16, float eps) {
  __shared__ float red[8];
  int offset = blockIdx.x * width;
  float ss = 0;
  for (int d = threadIdx.x; d < width; d += 256) {
    float v = x[offset + d];
    ss += v * v;
  }
  float inv = rsqrtf(q4c_block_sum<256>(ss, red) / width + eps);
  for (int d = threadIdx.x; d < width; d += 256) {
    float w = w_is_bf16 ? q4c_bf16((const uint16_t*)weight, d) : ((const float*)weight)[d];
    out[offset + d] = x[offset + d] * inv * w;
  }
}

// 대배치 프리필: kv_a[M,576] → latent[M,512](RMSNorm) + pe[M,64]. grid=M, block=256.
// 행별 memcpy 2회 + hy41_rmsnorm_f32_kernel(width=512)과 같은 연산·같은 합산 순서(비트 동일).
extern "C" __global__ void hy41_kv_split_norm_kernel(
    const float* kv_a, const void* weight, float* latent, float* pe, int w_is_bf16, float eps) {
  __shared__ float red[8];
  const float* x = kv_a + blockIdx.x * 576;
  float ss = 0;
  for (int d = threadIdx.x; d < 512; d += 256) {
    float v = x[d];
    ss += v * v;
  }
  float inv = rsqrtf(q4c_block_sum<256>(ss, red) / 512 + eps);
  for (int d = threadIdx.x; d < 512; d += 256) {
    float w = w_is_bf16 ? q4c_bf16((const uint16_t*)weight, d) : ((const float*)weight)[d];
    latent[blockIdx.x * 512 + d] = x[d] * inv * w;
  }
  if (threadIdx.x < 64) pe[blockIdx.x * 64 + threadIdx.x] = x[512 + threadIdx.x];
}

// grid=(H + (k_rope != nullptr), M), block=32. q[M,H,width=256 또는 128], k_rope[M,64].
// pos[M] 또는 pos[M,3]. 인터리브 [12,10,10]은 THW 10회 뒤 TT.
// _common.py와 같이 FP32 양의 지수 거듭제곱의 역수를 먼저 구한 후 위치를 곱한다.
extern "C" __global__ void hy41_gptj_rope_f32_kernel(
    float* q, float* k_rope, const int* pos, int heads, int width, float base, int is_3d,
    const float2* freqs_cis) {
  int m = blockIdx.y, h = blockIdx.x, i = threadIdx.x;
  int p = is_3d ? pos[m * 3 + (i < 30 ? i % 3 : 0)] : pos[m];
  float* dst = h < heads ? q + (m * heads + h + 1) * width - 64 : k_rope + m * 64;
  // 참조와 동일한 복소수 표 [위치,32]가 있으면 그 값을 그대로 사용한다.
  float s, c;
  if (freqs_cis) {
    float2 z = freqs_cis[p * 32 + i];
    c = z.x;
    s = z.y;
  } else {
    float angle = p * (1.f / powf(base, i / 32.f));
    double sd, cd;
    sincospi(double(angle) / CUDART_PI, &sd, &cd);
    s = float(sd);
    c = float(cd);
  }
  float a = dst[2 * i], b = dst[2 * i + 1];
  dst[2 * i] = a * c - b * s;
  dst[2 * i + 1] = a * s + b * c;
}

// grid=(18,M), block=32. cache[행,576], scales[행,18]은 INT8에서만 필요하다.
// kv_mode 0=INT8, 1=FP16, 2=BF16, 3=FP32(참조). ring 0=절대 위치, 512=SWA, -1=검증창 임시 행.
// 검증창은 별도 버퍼에 기록하고 채택한 행만 링에 반영해야 이전 511토큰이 보존된다.
extern "C" __global__ void hy41_mla_kv_append_i8_kernel(
    const float* latent, const float* k_rope, const int* pos, void* cache, __half* scales,
    int kv_mode, int ring) {
  int m = blockIdx.y, d = blockIdx.x * 32 + threadIdx.x;
  int slot = ring < 0 ? m : (ring ? pos[m] % ring : pos[m]);
  int j = slot * 576 + d;
  float x = d < 512 ? latent[m * 512 + d] : k_rope[m * 64 + d - 512];
  if (kv_mode == 0) {
    float peak = q4c_warp_max(fabsf(x));
    // 양자화와 복원 모두 저장된 FP16 스케일을 사용한다. 영 블록은 (0,0).
    __half scale = __float2half_rn(peak == 0.f ? 0.f : fmaxf(peak / 127.f, 0x1p-24f));
    if (!threadIdx.x) scales[j / 32] = scale;
    int v = peak == 0.f ? 0 : __float2int_rn(x / __half2float(scale));
    ((int8_t*)cache)[j] = max(-127, min(127, v));
  } else if (kv_mode == 1) (( __half*)cache)[j] = __float2half_rn(x);
  else if (kv_mode == 2) ((__nv_bfloat16*)cache)[j] = __float2bfloat16_rn(x);
  else ((float*)cache)[j] = x;
}

namespace {
__device__ __forceinline__ float read_kv(const void* cache, const __half* scales,
                                        int mode, int j) {
  if (mode == 0) return ((const int8_t*)cache)[j] * __half2float(scales[j >> 5]);
  if (mode == 1) return __half2float(((const __half*)cache)[j]);
  if (mode == 2) return q4c_bf16((const uint16_t*)cache, j);
  return ((const float*)cache)[j];
}
// 모드를 컴파일타임으로 고정해 행 단위로 한 번만 분기한다. 원소별 런타임 분기는 로드가 직렬화돼
// 위치당 ~1.1 us씩 늘었다(18개 로드가 각자 DRAM 지연을 기다림).
template <int MODE>
__device__ __forceinline__ float row_dot(const float* aq, const void* src, const __half* sc,
                                         int j, int lane) {
  float dot = 0;
#pragma unroll
  for (int d = 0; d < 576; d += 32) dot += aq[d + lane] * read_kv(src, sc, MODE, j + d + lane);
  return dot;
}
__device__ __forceinline__ float row_dot_any(const float* aq, const void* src, const __half* sc,
                                             int mode, int j, int lane) {
  switch (mode) {
    case 0: return row_dot<0>(aq, src, sc, j, lane);
    case 1: return row_dot<1>(aq, src, sc, j, lane);
    case 2: return row_dot<2>(aq, src, sc, j, lane);
    default: return row_dot<3>(aq, src, sc, j, lane);
  }
}
template <int MODE>
__device__ __forceinline__ void row_acc(float* acc, float pr, const void* src, const __half* sc,
                                        int j) {
#pragma unroll
  for (int c = 0; c < 16; ++c) acc[c] = fmaf(pr, read_kv(src, sc, MODE, j + 32 * c), acc[c]);
}
__device__ __forceinline__ void row_acc_any(float* acc, float pr, const void* src,
                                            const __half* sc, int mode, int j) {
  switch (mode) {
    case 0: row_acc<0>(acc, pr, src, sc, j); break;
    case 1: row_acc<1>(acc, pr, src, sc, j); break;
    case 2: row_acc<2>(acc, pr, src, sc, j); break;
    default: row_acc<3>(acc, pr, src, sc, j); break;
  }
}
} // namespace

// c_kv의 128열마다 정규 직교 회전. 4워프가 한 행을 맡으며 k_pe는 읽지 않는다.
extern "C" __global__ void hy41_kvb_rotate_kernel(float* x, const unsigned* sign) {
  int t = threadIdx.x;
  float4* p = reinterpret_cast<float4*>(x) + blockIdx.x * 128 + t;
  float4 v = *p;
  unsigned s = sign[t / 8] >> (4 * (t % 8));
  float a = s & 1 ? -v.x : v.x, b = s & 2 ? -v.y : v.y;
  float c = s & 4 ? -v.z : v.z, d = s & 8 ? -v.w : v.w;
  float z[4] = {(a+b)+(c+d), (a-b)+(c-d), (a+b)-(c+d), (a-b)-(c-d)};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 1; j < 32; j *= 2) {
      float y = __shfl_xor_sync(0xffffffff, z[i], j);
      z[i] = (t & j) ? y - z[i] : y + z[i];
    }
    z[i] *= 0.08838834764831844f;
  }
  *p = make_float4(z[0], z[1], z[2], z[3]);
}

// fq5 한 레인 = 연속 16열 × 두 행. 원본 40워드 링의 coarse 2개와 fine 3개를
// 워프 단위로 모았다. 첫 스텝의 상위 24비트는 직전 행(0행이면 같은 타일의 15행).
template<int I>
__device__ __forceinline__ unsigned kvb_quad(unsigned prev, unsigned cur, unsigned f) {
  constexpr unsigned k0[] = {0xa4b0a0d3u,0x56a38bfbu,0x67bc822du,0xed744423u};
  constexpr unsigned k1[] = {0xca260199u,0xe0a3bae7u,0x30541ca5u,0x6764aa37u};
  unsigned s = __funnelshift_r(cur, prev, 24 - 8*I);
  unsigned a = s*k0[I], b = s*k1[I];
  unsigned coarse = a - 15u*((a >> 4) & 0x0f0f0f0fu) + (b & 0x0f0f0f0fu);
  return 4u*coarse + 7u*(f & 0x07070707u);
}

__device__ __forceinline__ uint4 kvb_load(const unsigned* w, int pair, int lane) {
  return __ldg(reinterpret_cast<const uint4*>(w + pair*160) + lane);
}

__device__ __forceinline__ void kvb_pair(const unsigned* w, int pair, int lane, unsigned prev,
                                        uint4 a, unsigned (&q)[8]) {
  unsigned u = a.z, v = a.w, r = __ldg(w + pair*160 + 128 + lane);
  q[0] = kvb_quad<0>(prev, a.x, u);
  q[1] = kvb_quad<1>(prev, a.x, u >> 3);
  q[2] = kvb_quad<2>(prev, a.x, v);
  q[3] = kvb_quad<3>(prev, a.x, v >> 3);
  q[4] = kvb_quad<0>(a.x, a.y, r);
  q[5] = kvb_quad<1>(a.x, a.y, r >> 3);
  q[6] = kvb_quad<2>(a.x, a.y, ((u >> 6) & 0x03030303u) | ((v >> 4) & 0x04040404u));
  q[7] = kvb_quad<3>(a.x, a.y, ((v >> 7) & 0x01010101u) | ((r >> 5) & 0x06060606u));
}

__device__ __forceinline__ float kvb_value(unsigned quad, int j) {
  return float((quad >> (8*j)) & 255) - 114.5f;
}

// 프리필은 현재 층만 BF16으로 복원해 cuBLAS와 기존 타일 경로에서 공유한다.
extern "C" __global__ void hy41_kvb_unpack_kernel(const unsigned* w, __nv_bfloat16* dst, int rows) {
  int pair = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
  const float* sc = reinterpret_cast<const float*>(w + rows*80);
  unsigned q[8];
  kvb_pair(w, pair, lane, kvb_load(w, (pair & ~7) | ((pair+7) & 7), lane).y,
           kvb_load(w, pair, lane), q);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    int row = 2*pair+i;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      uint4 out;
      auto* y = reinterpret_cast<__nv_bfloat16*>(&out);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        y[j] = __float2bfloat16_rn((kvb_value(q[4*i + 2*k + j/4], j%4) * sc[rows]) * sc[row]);
      reinterpret_cast<uint4*>(dst)[row*64 + 2*lane + k] = out;
    }
  }
}

// grid=(H,M), block=256. q/gate/out[M,H,256], kv_b[H,448,512] FP32, sink[H].
// q_nope·(B_k c) = (q_nope B_k)·c, Σ p B_v c = B_v(Σ p c). 576열 캐시만 유지한다.
// SWA는 ring=512, DSA는 0. staged!=nullptr이면 연속 pos[0..M)에 해당하는 임시 캐시를 우선한다.
// DSA는 pos<2048이면 밀집, 그 뒤에는 점수순 sel[M,512] 중 과거 511풀 + 현재 풀의 인과 구간.
// kv_mode&16(DFly): 앵커 a=pos[0]의 직전 행 a-1 기준 — a-1<2048이면 밀집, 아니면 sel(a-1)의 511풀 +
// [pool(a-1) 시작 .. p] 연속 꼬리(공식 "타깃 a-1행 선택 ∪ 블록 a..a+j"). 키 수 최대 2044+11=2055.
#define HY41_DEC_KEYS 2056
extern "C" __global__ void hy41_gated_mla_decode_kernel(
    const float* q, const float* gate, const float* kv_b, const float* sink,
    const void* cache, const __half* scales, const void* staged, const __half* staged_scales,
    const int* pos, const int* sel, float* out, int kv_mode, int ring) {
  __shared__ float aq[576], red[8];
  __shared__ __align__(16) float weighted[512];
  // vpart[8][512]는 슬롯 기록 전·값 합산 뒤에만 써서 scores+slots와 공간을 공유한다.
  // SM당 2→3 CTA: 검증창 M=3(64헤드×3=192 CTA)이 1.17웨이브 꼬리 없이 1웨이브에 들어간다.
  __shared__ __align__(16) float sbuf[2 * HY41_DEC_KEYS];
  float* scores = sbuf;
  int* slots = reinterpret_cast<int*>(sbuf + HY41_DEC_KEYS);
  float (*vpart)[512] = reinterpret_cast<float (*)[512]>(sbuf);
  int t = threadIdx.x, lane = t & 31, warp = t >> 5, m = blockIdx.y, h = blockIdx.x;
  int offset = (m * gridDim.x + h) * 256, p = pos[m];
  bool kvb_bf16 = (kv_mode & 8) != 0, dfly = (kv_mode & 16) != 0;
  int mode = kv_mode & 7;
  const float* b = kv_b + h * 448 * 512;
  const uint16_t* b16 = reinterpret_cast<const uint16_t*>(kv_b) + h * 448 * 512;
  auto ld_b = [&](int idx) -> float {
    return kvb_bf16 ? __uint_as_float(uint32_t(b16[idx]) << 16) : b[idx];
  };
  q += offset;
  bool sparse = !ring && (dfly ? pos[0] - 1 >= 2048 : p >= 2048);
  int tail0 = dfly ? ((pos[0] - 1) & ~3) : (p & ~3);
  int n = ring ? min(p + 1, 512) : (sparse ? 2045 + (p - tail0) : p + 1);
  bool kvb_fq = (kv_mode & 32) != 0;
  const unsigned* fq = reinterpret_cast<const unsigned*>(kv_b) + h*448*80;
  const float* sc = kv_b + gridDim.x*448*80 + h*448;
  float unit = kvb_fq ? kv_b[gridDim.x*448*81] : 0.f;
  if (kvb_fq) {
    // 워프당 24행, 레인당 16열. K의 행 스케일은 질의에 한 번만 곱한다.
    float a[16] = {};
    unsigned prev = 0;
#pragma unroll 2
    for (int i = 0; i < 12; ++i) {
      int pair = warp*12 + i;
      uint4 p2 = kvb_load(fq, pair, lane);
      if (!i || !(pair & 7)) prev = kvb_load(fq, (pair & ~7) | ((pair+7) & 7), lane).y;
      unsigned quad[8];
      kvb_pair(fq, pair, lane, prev, p2, quad);
      prev = p2.y;
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        int row = 2*pair + r;
        float x = q[row] * (sc[row] * unit);
#pragma unroll
        for (int j = 0; j < 16; ++j)
          a[j] = fmaf(x, kvb_value(quad[4*r + j/4], j%4), a[j]);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
      reinterpret_cast<float4*>(vpart[warp])[4*lane+i] = make_float4(a[4*i],a[4*i+1],a[4*i+2],a[4*i+3]);
    __syncthreads();
    float x = 0, y = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      x += vpart[i][t];
      y += vpart[i][t+256];
    }
    aq[t] = x;
    aq[t+256] = y;
    __syncthreads(); // vpart 읽기 완료 후 slots 기록
  } else if (kvb_bf16) {
    // BF16 kv_b: 16B(8열) 병합 로드. 4개 행 그룹(48행씩) 부분합을 scores에 임시 저장 후 고정 순서로 합산.
    const int cg = t & 63, rg = t >> 6;
    const uint4* bv = reinterpret_cast<const uint4*>(b16);
    float acc[8] = {};
#pragma unroll 16
    for (int d = rg * 48; d < rg * 48 + 48; ++d) {
      uint4 w = __ldg(bv + d * 64 + cg);
      float qd = q[d];
      acc[0] = fmaf(qd, __uint_as_float(w.x << 16), acc[0]);
      acc[1] = fmaf(qd, __uint_as_float(w.x & 0xffff0000u), acc[1]);
      acc[2] = fmaf(qd, __uint_as_float(w.y << 16), acc[2]);
      acc[3] = fmaf(qd, __uint_as_float(w.y & 0xffff0000u), acc[3]);
      acc[4] = fmaf(qd, __uint_as_float(w.z << 16), acc[4]);
      acc[5] = fmaf(qd, __uint_as_float(w.z & 0xffff0000u), acc[5]);
      acc[6] = fmaf(qd, __uint_as_float(w.w << 16), acc[6]);
      acc[7] = fmaf(qd, __uint_as_float(w.w & 0xffff0000u), acc[7]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) scores[rg * 512 + 8 * cg + j] = acc[j];
    __syncthreads();
    aq[t] = scores[t] + scores[512 + t] + scores[1024 + t] + scores[1536 + t];
    aq[t + 256] = scores[256 + t] + scores[768 + t] + scores[1280 + t] + scores[1792 + t];
  } else {
    float a0 = 0, a1 = 0;
#pragma unroll 4
    for (int d = 0; d < 192; ++d) {
      a0 += q[d] * ld_b(d * 512 + t);
      a1 += q[d] * ld_b(d * 512 + t + 256);
    }
    aq[t] = a0;
    aq[t + 256] = a1;
  }
  for (int i = t; i < n; i += 256) {
    int k = p + 1 - n + i;
    if (sparse && i < 511 * 4) k = 4 * sel[m * 512 + i / 4] + i % 4;
    // 음수는 검증창 내부 슬롯의 비트 반전이다.
    slots[i] = staged && k >= pos[0] ? ~(k - pos[0]) : (ring ? k % ring : k);
  }
  if (t < 64) aq[512 + t] = q[192 + t];
  __syncthreads();

  float mx = sink[h];
  for (int i = warp; i < n; i += 8) {
    int slot = slots[i];
    const void* src = slot < 0 ? staged : cache;
    const __half* sc = slot < 0 ? staged_scales : scales;
    int j = (slot < 0 ? ~slot : slot) * 576;
    float dot = row_dot_any(aq, src, sc, mode, j, lane);
    float score = q4c_warp_sum(dot) * (1.f / 16.f);
    if (!lane) scores[i] = score;
    mx = fmaxf(mx, score);
  }
  if (!lane) red[warp] = mx;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < 8; ++w) mx = fmaxf(mx, red[w]);
  __syncthreads();
  float sum = 0;
  for (int i = t; i < n; i += 256) {
    float ex = expf(scores[i] - mx);
    scores[i] = ex;
    sum += ex;
  }
  float denom = q4c_block_sum<256>(sum, red) + expf(sink[h] - mx);
  for (int i = t; i < n; i += 256) scores[i] /= denom;
  __syncthreads();
  // 값 합산: 워프가 i ≡ warp (mod 8) 위치, 레인이 lane+32j(j<16) 열을 맡아 독립 로드 16개를 겹친다
  // (이전: 모든 스레드가 n개 위치를 직렬 순회해 위치당 ~1.1 us 증가). 워프 부분합은 고정 순서로 합산.
  float acc[16] = {};
  for (int i = warp; i < n; i += 8) {
    int slot = slots[i];
    const void* src = slot < 0 ? staged : cache;
    const __half* sc = slot < 0 ? staged_scales : scales;
    int j = (slot < 0 ? ~slot : slot) * 576 + lane;
    row_acc_any(acc, scores[i], src, sc, mode, j);
  }
  __syncthreads();  // 모든 워프의 scores/slots 읽기 종료 후 같은 자리에 vpart 기록
#pragma unroll
  for (int c = 0; c < 16; ++c) vpart[warp][lane + 32 * c] = acc[c];
  __syncthreads();
  {
    float v0 = 0, v1 = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      v0 += vpart[w][t];
      v1 += vpart[w][t + 256];
    }
    weighted[t] = v0;
    weighted[t + 256] = v1;
  }
  __syncthreads();
  if (kvb_fq) {
    // 워프당 32행. V의 행 스케일은 내적 후에 한 번만 곱한다.
    float4 x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      x[j] = reinterpret_cast<const float4*>(weighted)[4*lane+j];
    unsigned prev = 0;
#pragma unroll 2
    for (int i = 0; i < 16; ++i) {
      int pair = 96 + warp*16 + i;
      uint4 p2 = kvb_load(fq, pair, lane);
      if (!(i & 7)) prev = kvb_load(fq, pair+7, lane).y;
      unsigned quad[8];
      kvb_pair(fq, pair, lane, prev, p2, quad);
      prev = p2.y;
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        float y = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          unsigned z = quad[4*r+j];
          y = fmaf(x[j].x, kvb_value(z,0), y);
          y = fmaf(x[j].y, kvb_value(z,1), y);
          y = fmaf(x[j].z, kvb_value(z,2), y);
          y = fmaf(x[j].w, kvb_value(z,3), y);
        }
        int row = 2*pair+r, o = offset + row-192;
        y = q4c_warp_sum(y);
        if (!lane) out[o] = y * (sc[row] * unit) * q4c_sigmoid(gate[o]);
      }
    }
    return;
  }
  // 각 레인이 재사용할 가중합 16개를 레지스터에 올린다.
  float4 vals[4];
  if (kvb_bf16) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      vals[j] = reinterpret_cast<const float4*>(weighted)[(j / 2) * 64 + 2 * lane + j % 2];
  }
#pragma unroll 16
  for (int d = warp; d < 256; d += 8) {
    float y = 0;
    if (kvb_bf16) {
      const uint4* row = reinterpret_cast<const uint4*>(b16 + (192 + d) * 512);
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        uint4 w = __ldg(row + p * 32 + lane);
        float4 lo = vals[2 * p], hi = vals[2 * p + 1];
        y = fmaf(lo.x, __uint_as_float(w.x << 16), y);
        y = fmaf(lo.y, __uint_as_float(w.x & 0xffff0000u), y);
        y = fmaf(lo.z, __uint_as_float(w.y << 16), y);
        y = fmaf(lo.w, __uint_as_float(w.y & 0xffff0000u), y);
        y = fmaf(hi.x, __uint_as_float(w.z << 16), y);
        y = fmaf(hi.y, __uint_as_float(w.z & 0xffff0000u), y);
        y = fmaf(hi.z, __uint_as_float(w.w << 16), y);
        y = fmaf(hi.w, __uint_as_float(w.w & 0xffff0000u), y);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 512; i += 32)
        y += weighted[i + lane] * ld_b((192 + d) * 512 + i + lane);
    }
    y = q4c_warp_sum(y);
    if (!lane) out[offset + d] = y * q4c_sigmoid(gate[offset + d]);
  }
}

// ───────── 대배치 프리필 어텐션(밀집 구간 전용: SWA ring=512 또는 DSA pos<2048) ─────────
// 디코드 커널은 (헤드, 토큰)마다 kv_b(448×512)와 창 전체 KV 행을 다시 읽는다. 프리필은 연속 16토큰이
// 같은 헤드의 kv_b·KV 행을 공유하므로 CTA 하나가 16토큰을 맡아 한 번만 읽는다(온라인 softmax, KC행 청크).
// 점수 내적·워프 합산 순서는 디코드와 같고, softmax/값 합산은 청크 재스케일로 순서만 다르다(FP32 근사 동일).
namespace {
template <int MODE>
__device__ __forceinline__ float kv_at(const void* cache, const __half* scales, const float* staged,
                                       int slot, int j) {
  return slot < 0 ? staged[(~slot) * 576 + j] : read_kv(cache, scales, MODE, slot * 576 + j);
}
constexpr int PF_TQ = 16, PF_KC = 128;
struct PfSmem {
  float aq[PF_TQ][576];  // q 스테이징 → aq → weighted[TQ][512]로 재사용
  float pr[PF_KC][PF_TQ];  // 키 우선(값 단계 float4 브로드캐스트)
  float mrun[PF_TQ], lrun[PF_TQ], alpha[PF_TQ];
};
// 레인별 32개 부분합을 31회 셔플로 reduce-scatter: 종료 시 레인 L이 인덱스 L의 워프 합을 갖는다.
template <int S>
__device__ __forceinline__ void rs_step(float (&v)[32], int lane) {
  const bool up = lane & S;
#pragma unroll
  for (int i = 0; i < S; ++i) {
    const float send = up ? v[i] : v[i + S];
    const float keep = up ? v[i + S] : v[i];
    v[i] = keep + __shfl_xor_sync(0xffffffffu, send, S);
  }
}
__device__ __forceinline__ float warp_reduce_scatter32(float (&v)[32]) {
  const int lane = threadIdx.x & 31;
  rs_step<16>(v, lane);
  rs_step<8>(v, lane);
  rs_step<4>(v, lane);
  rs_step<2>(v, lane);
  rs_step<1>(v, lane);
  return v[0];
}
// SP=false(밀집): CTA = (헤드 1, 연속 토큰 16), 행 = 토큰. SP=true(DSA 희소, 전 토큰 pos>=2048):
// CTA = (헤드 16, 토큰 1), 행 = 헤드 — 같은 토큰의 16헤드가 선택 풀 KV 2048행을 공유해 읽는다.
template <int MODE, bool SP>
__device__ __forceinline__ void mla_prefill(
    PfSmem& sm, const float* q, const float* gate, const float* kv_b, const float* sink,
    const void* cache, const __half* scales, const float* staged, const int* sel,
    const int* pos, float* out, int M, int kv_mode, int ring) {
  constexpr int TQ = PF_TQ, KC = PF_KC;
  auto& aq = sm.aq;
  auto& pr = sm.pr;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  // 밀집은 grid=(타일, H): 같은 헤드의 타일들이 동시에 돌아 kv_b 헤드 슬라이스를 L2에서 공유한다.
  const int H = SP ? gridDim.x * TQ : gridDim.y;
  const int r0 = SP ? blockIdx.y : blockIdx.x * TQ, mg = SP ? TQ : min(TQ, M - r0);
  const bool kvb_bf16 = (kv_mode & 8) != 0;
  auto head = [&](int r) { return SP ? blockIdx.x * TQ + r : blockIdx.y; };
  const float* b = kv_b + head(0) * 448 * 512;
  const uint16_t* b16 = reinterpret_cast<const uint16_t*>(kv_b) + head(0) * 448 * 512;
  auto ld_b = [&](int idx) -> float {
    return kvb_bf16 ? __uint_as_float(uint32_t(b16[idx]) << 16) : b[idx];
  };
  auto row = [&](int r) {
    return SP ? (r0 * H + head(r)) * 256 : (min(r0 + r, M - 1) * H + head(0)) * 256;
  };
  // 1) q[r][0..256) 스테이징 후 aq[r][c] = Σ_d q[r][d]·B[d][c] (c<512), aq[r][512+j] = q[r][192+j]
  for (int i = t; i < TQ * 256; i += 256) aq[i >> 8][i & 255] = __ldg(q + row(i >> 8) + (i & 255));
  if (t < TQ) {
    sm.mrun[t] = sink[head(t)];
    sm.lrun[t] = 0.f;
  }
  __syncthreads();
  {
    float a0[TQ], a1[TQ];
#pragma unroll
    for (int r = 0; r < TQ; ++r) a0[r] = a1[r] = 0.f;
    if constexpr (SP) {
      // 행마다 헤드(kv_b 슬라이스)가 다르다: 행 r의 B_k는 h=head(r)에서 오프셋 r·448·512.
#pragma unroll
      for (int r = 0; r < TQ; ++r) {
        const int hb = r * 448 * 512;
#pragma unroll 4
        for (int d = 0; d < 192; ++d) {
          const float qd = aq[r][d];
          a0[r] = fmaf(qd, ld_b(hb + d * 512 + t), a0[r]);
          a1[r] = fmaf(qd, ld_b(hb + d * 512 + t + 256), a1[r]);
        }
      }
    } else {
#pragma unroll 2
      for (int d = 0; d < 192; ++d) {
        const float w0 = ld_b(d * 512 + t), w1 = ld_b(d * 512 + t + 256);
#pragma unroll
        for (int r = 0; r < TQ; ++r) {
          const float qd = aq[r][d];
          a0[r] = fmaf(qd, w0, a0[r]);
          a1[r] = fmaf(qd, w1, a1[r]);
        }
      }
    }
    float rp[TQ];
#pragma unroll
    for (int r = 0; r < TQ; ++r) rp[r] = t < 64 ? aq[r][192 + t] : 0.f;
    __syncthreads();
#pragma unroll
    for (int r = 0; r < TQ; ++r) {
      aq[r][t] = a0[r];
      aq[r][t + 256] = a1[r];
      if (t < 64) aq[r][512 + t] = rp[r];
    }
  }
  __syncthreads();
  const int p0 = pos[0], pfirst = pos[r0], plast = pos[r0 + mg - 1];
  const int klo = ring ? max(0, pfirst - (ring - 1)) : 0;
  // 키 열거: 밀집은 [klo, plast] 연속, 희소는 디코드와 같은 순서(선택 풀 511개 ×4 + 현재 풀 인과 구간).
  const int nkeys = SP ? 2045 + (pfirst & 3) : plast - klo + 1;
  const int* srow = sel + (SP ? r0 * 512 : 0);
  auto key_of = [&](int i) {
    if constexpr (SP) return i < 511 * 4 ? 4 * srow[i >> 2] + (i & 3) : pfirst + 1 - nkeys + i;
    else return klo + i;
  };
  auto slot_of = [&](int k) {
    if constexpr (SP) return k;
    else return staged && k >= p0 ? ~(k - p0) : (ring ? k % ring : k);
  };
  float acc0[TQ], acc1[TQ];
#pragma unroll
  for (int r = 0; r < TQ; ++r) acc0[r] = acc1[r] = 0.f;
  for (int kc = 0; kc < nkeys; kc += KC) {
    const int kn = min(KC, nkeys - kc);
    // 2) 점수: 워프가 키 2개 행을 레지스터에 올려 16토큰 aq와 내적(aq 1회 읽기당 FMA 2회).
#pragma unroll 1
    for (int jb = warp * 2; jb < KC; jb += 16) {
      float v[2][18];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const bool in = jb + e < kn;
        const int slot = in ? slot_of(key_of(kc + jb + e)) : 0;
#pragma unroll
        for (int d = 0; d < 18; ++d)
          v[e][d] = in ? kv_at<MODE>(cache, scales, staged, slot, d * 32 + lane) : 0.f;
      }
      float part[32];
#pragma unroll
      for (int r = 0; r < TQ; ++r) {
        float d0 = 0, d1 = 0;
#pragma unroll
        for (int d = 0; d < 18; ++d) {
          const float a = aq[r][d * 32 + lane];
          d0 = fmaf(a, v[0][d], d0);
          d1 = fmaf(a, v[1][d], d1);
        }
        part[2 * r] = d0;
        part[2 * r + 1] = d1;
      }
      const float sc = warp_reduce_scatter32(part) * (1.f / 16.f);
      const int r = lane >> 1, j = jb + (lane & 1);
      bool ok = j < kn;
      if constexpr (!SP) {
        const int k = key_of(kc + j), pk = pos[r0 + min(r, mg - 1)];
        ok = ok && r < mg && k <= pk && (!ring || k > pk - ring);
      }
      pr[j][r] = ok ? sc : -INFINITY;
    }
    __syncthreads();
    // 3) 온라인 softmax(토큰별 러닝 max·합, sink로 초기화)
    for (int r = warp; r < TQ; r += 8) {
      float mx = -INFINITY;
      for (int j = lane; j < KC; j += 32) mx = fmaxf(mx, pr[j][r]);
#pragma unroll
      for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      const float mo = sm.mrun[r], mn = fmaxf(mo, mx);
      float sum = 0;
      for (int j = lane; j < KC; j += 32) {
        const float e = expf(pr[j][r] - mn);
        pr[j][r] = e;
        sum += e;
      }
      sum = q4c_warp_sum(sum);
      if (!lane) {
        const float al = expf(mo - mn);
        sm.alpha[r] = al;
        sm.lrun[r] = sm.lrun[r] * al + sum;
        sm.mrun[r] = mn;
      }
    }
    __syncthreads();
    // 4) 값: 스레드가 열 t, t+256을 16토큰 누적(키당 확률 float4 4회 브로드캐스트)
#pragma unroll
    for (int r = 0; r < TQ; ++r) {
      acc0[r] *= sm.alpha[r];
      acc1[r] *= sm.alpha[r];
    }
#pragma unroll 2
    for (int j = 0; j < kn; ++j) {
      const int slot = slot_of(key_of(kc + j));
      const float v0 = kv_at<MODE>(cache, scales, staged, slot, t);
      const float v1 = kv_at<MODE>(cache, scales, staged, slot, t + 256);
      const float4* p4 = reinterpret_cast<const float4*>(pr[j]);
#pragma unroll
      for (int g = 0; g < TQ / 4; ++g) {
        const float4 p = p4[g];
        acc0[4 * g] = fmaf(p.x, v0, acc0[4 * g]);
        acc1[4 * g] = fmaf(p.x, v1, acc1[4 * g]);
        acc0[4 * g + 1] = fmaf(p.y, v0, acc0[4 * g + 1]);
        acc1[4 * g + 1] = fmaf(p.y, v1, acc1[4 * g + 1]);
        acc0[4 * g + 2] = fmaf(p.z, v0, acc0[4 * g + 2]);
        acc1[4 * g + 2] = fmaf(p.z, v1, acc1[4 * g + 2]);
        acc0[4 * g + 3] = fmaf(p.w, v0, acc0[4 * g + 3]);
        acc1[4 * g + 3] = fmaf(p.w, v1, acc1[4 * g + 3]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < TQ; ++r) {
    const float inv = 1.f / (sm.lrun[r] + expf(sink[head(r)] - sm.mrun[r]));
    aq[r][t] = acc0[r] * inv;
    aq[r][t + 256] = acc1[r] * inv;
  }
  __syncthreads();
  if constexpr (SP) {
    // 5') 희소: 행(헤드)마다 B_v가 다르다. 워프 w가 출력 32차원(32w..)을 맡아 32개 부분합 reduce-scatter.
#pragma unroll 1
    for (int r = 0; r < TQ; ++r) {
      const int hb = r * 448 * 512 + (192 + 32 * warp) * 512;
      float a[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) a[i] = aq[r][i * 32 + lane];
      float part[32];
#pragma unroll
      for (int dd = 0; dd < 32; ++dd) {
        float y = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) y = fmaf(a[i], ld_b(hb + dd * 512 + i * 32 + lane), y);
        part[dd] = y;
      }
      const float y = warp_reduce_scatter32(part);
      const int o = row(r) + 32 * warp + lane;
      out[o] = y * q4c_sigmoid(gate[o]);
    }
  } else {
    // 5) 출력 B_v: 워프가 행 2개(d, d+8)를 맡아 16토큰 부분합 32개를 reduce-scatter.
#pragma unroll 1
    for (int d = warp; d < 256; d += 16) {
      float w0[16], w1[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        w0[i] = ld_b((192 + d) * 512 + i * 32 + lane);
        w1[i] = ld_b((200 + d) * 512 + i * 32 + lane);
      }
      float part[32];
#pragma unroll
      for (int r = 0; r < TQ; ++r) {
        float y0 = 0, y1 = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const float a = aq[r][i * 32 + lane];
          y0 = fmaf(a, w0[i], y0);
          y1 = fmaf(a, w1[i], y1);
        }
        part[2 * r] = y0;
        part[2 * r + 1] = y1;
      }
      const float y = warp_reduce_scatter32(part);
      const int r = lane >> 1, dd = d + 8 * (lane & 1);
      if (r < mg) {
        const int o = row(r) + dd;
        out[o] = y * q4c_sigmoid(gate[o]);
      }
    }
  }
}
} // namespace

// grid=(ceil(M/16), H), block=256. q/gate/out[M,H,256], pos[M] 연속. staged[M,576] FP32는 pos[0]..pos[0]+M-1
// 위치의 이번 타일 행(SWA). DSA(ring=0)는 staged=nullptr이고 모든 pos<2048(밀집)이어야 한다.
extern "C" __global__ void __launch_bounds__(256, 1) hy41_gated_mla_prefill_kernel(
    const float* q, const float* gate, const float* kv_b, const float* sink,
    const void* cache, const __half* scales, const float* staged,
    const int* pos, float* out, int M, int kv_mode, int ring) {
  __shared__ __align__(16) PfSmem sm;
  switch (kv_mode & 7) {
    case 0: mla_prefill<0, false>(sm, q, gate, kv_b, sink, cache, scales, staged, nullptr, pos, out, M, kv_mode, ring); break;
    case 1: mla_prefill<1, false>(sm, q, gate, kv_b, sink, cache, scales, staged, nullptr, pos, out, M, kv_mode, ring); break;
    case 2: mla_prefill<2, false>(sm, q, gate, kv_b, sink, cache, scales, staged, nullptr, pos, out, M, kv_mode, ring); break;
    default: mla_prefill<3, false>(sm, q, gate, kv_b, sink, cache, scales, staged, nullptr, pos, out, M, kv_mode, ring); break;
  }
}

// grid=(H/16, M), block=256. DSA 희소 구간(모든 pos>=2048, ring=0) 프리필: sel[M,512]는 인덱서 선택 풀.
// KV(타일 행 포함)는 실행 전에 캐시에 기록돼 있어야 한다(디코드 커널 staged=0 경로와 같은 키 집합).
extern "C" __global__ void __launch_bounds__(256, 1) hy41_gated_mla_sparse_prefill_kernel(
    const float* q, const float* gate, const float* kv_b, const float* sink,
    const void* cache, const __half* scales, const int* pos, const int* sel, float* out,
    int M, int kv_mode) {
  __shared__ __align__(16) PfSmem sm;
  switch (kv_mode & 7) {
    case 0: mla_prefill<0, true>(sm, q, gate, kv_b, sink, cache, scales, nullptr, sel, pos, out, M, kv_mode, 0); break;
    case 1: mla_prefill<1, true>(sm, q, gate, kv_b, sink, cache, scales, nullptr, sel, pos, out, M, kv_mode, 0); break;
    case 2: mla_prefill<2, true>(sm, q, gate, kv_b, sink, cache, scales, nullptr, sel, pos, out, M, kv_mode, 0); break;
    default: mla_prefill<3, true>(sm, q, gate, kv_b, sink, cache, scales, nullptr, sel, pos, out, M, kv_mode, 0); break;
  }
}

// DFly fuse012: grid=(ceil(n/256), rows), block=256. x[r,i] += g[r,i]*f[i] (곱·합 각각 반올림, 호스트 f32와 비트 동일).
extern "C" __global__ void hy41_dfly_gate_add_kernel(float* x, const float* g, const float* f, int n) {
  int i = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
  if (i < n) x[r * n + i] = __fadd_rn(x[r * n + i], __fmul_rn(g[r * n + i], f[i]));
}

// DFly logit_correction slot_scale: y[i] *= s[0] (호스트 f32 곱과 비트 동일). grid=ceil(n/256), block=256.
extern "C" __global__ void hy41_scale_f32_kernel(float* y, const float* s, int n) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) y[i] = __fmul_rn(y[i], s[0]);
}

// grid=ceil(n/256), block=256. n은 전체 원소 수. 공유 전문가와 L0는 limit<=0.
extern "C" __global__ void hy41_swiglu_clamped_kernel(
    const float* gate, const float* up, float* out, int n, float limit) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n) return;
  float g = gate[i], u = up[i];
  if (limit > 0) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
  }
  out[i] = (g / (1.f + expf(-g))) * u;
}

// grid=M, block=512. 보정 편향은 선택에만 쓰고 원래 sigmoid 값을 정규화한다.
// Cache-Aware Routing: resident_mask[512](층별 VRAM 상주 1/0, nullable)인 전문가에 cache_bias를
// 선택 점수에만 더한다. 출력 가중치는 원본 sigmoid 정규화 그대로(가중치 왜곡 0).
// resident_mask==nullptr 또는 cache_bias==0이면 기존과 비트 동일.
extern "C" __global__ void hy41_router_topk16_kernel(
    const float* logits, const float* bias, int* top_ids, float* top_w,
    const uint8_t* resident_mask, float cache_bias) {
  __shared__ float peaks[16], val[16];
  __shared__ int ids[16];
  int m = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
  float score = q4c_sigmoid(logits[m * 512 + t]);
  float choice = score + bias[t];
  if (resident_mask && cache_bias != 0.0f && resident_mask[t]) choice += cache_bias;
  for (int k = 0; k < 16; ++k) {
    float peak = q4c_warp_max(choice);
    int id = __reduce_min_sync(0xffffffffu, choice == peak ? t : 512);
    if (!lane) {
      peaks[warp] = peak;
      ids[warp] = id;
    }
    __syncthreads();
    float best = q4c_warp_max(lane < 16 ? peaks[lane] : -CUDART_INF_F);
    int winner = __reduce_min_sync(0xffffffffu, lane < 16 && peaks[lane] == best ? ids[lane] : 512);
    __syncthreads();
    if (t == winner) {
      top_ids[m * 16 + k] = t;
      val[k] = score;
      choice = -CUDART_INF_F;
    }
  }
  __syncthreads();
  if (!warp) {
    float v = t < 16 ? val[t] : 0.f;
    float sum = q4c_warp_sum(v);
    if (t < 16) top_w[m * 16 + t] = v / (sum + 1e-20f) * 3.998f;
  }
}

// grid=(M, 4), block=256. Engram 4L(L1/11/21/31) 어텐션 직전 스트림 잔차 주입.
// keys[4,M,3072], val[M,3072]는 plain8 선형 결과(바이어스 미포함). BF16 바이어스·정규화·게이트를 1커널 융합.
extern "C" __global__ void hy41_engram_apply_kernel(
    float* streams,
    const float* keys,
    const float* val,
    const __nv_bfloat16* key_bias,
    const __nv_bfloat16* val_bias,
    const __nv_bfloat16* norm_key,
    const __nv_bfloat16* norm_query,
    const __nv_bfloat16* pre_gamma,
    const __nv_bfloat16* hc_scales,
    const unsigned char* keep,
    int m) {
  const int tok = blockIdx.x, s = blockIdx.y, t = threadIdx.x;
  if (keep && keep[tok] == 0) return;

  __shared__ float red[3][8];
  const int lane = t & 31, warp = t >> 5;
  float* st_row = streams + ((tok * 4 + s) * D);
  const float* k_row = keys + ((s * m + tok) * D);
  const float* v_row = val + (tok * D);
  const __nv_bfloat16* kb = key_bias + (s * D);
  const __nv_bfloat16* nk = norm_key + (s * D);
  const __nv_bfloat16* nq = norm_query + (s * D);
  const __nv_bfloat16* hs = hc_scales + (s * D);

  constexpr float eps = 1.1920929e-7f;
  float k_sq = 0.f, q_sq = 0.f, v_sq = 0.f;
  for (int i = t; i < D; i += 256) {
    float kv = k_row[i] + __bfloat162float(kb[i]);
    float qv = st_row[i];
    float vv = v_row[i] + __bfloat162float(val_bias[i]);
    k_sq += kv * kv;
    q_sq += qv * qv;
    v_sq += vv * vv;
  }
  k_sq = q4c_warp_sum(k_sq);
  q_sq = q4c_warp_sum(q_sq);
  v_sq = q4c_warp_sum(v_sq);
  if (!lane) {
    red[0][warp] = k_sq;
    red[1][warp] = q_sq;
    red[2][warp] = v_sq;
  }
  __syncthreads();
  float tk = 0.f, tq = 0.f, tv = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    tk += red[0][w];
    tq += red[1][w];
    tv += red[2][w];
  }
  const float k_inv = rsqrtf(tk * (1.f / 3072.f) + eps);
  const float q_inv = rsqrtf(tq * (1.f / 3072.f) + eps);
  const float v_inv = rsqrtf(tv * (1.f / 3072.f) + eps);

  float dot = 0.f;
  for (int i = t; i < D; i += 256) {
    float kn = (k_row[i] + __bfloat162float(kb[i])) * k_inv * __bfloat162float(nk[i]);
    float qn = st_row[i] * q_inv * __bfloat162float(nq[i]);
    dot += qn * kn;
  }
  dot = q4c_warp_sum(dot);
  if (!lane) red[0][warp] = dot;
  __syncthreads();
  float dsum = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) dsum += red[0][w];
  const float scaled = dsum * rsqrtf(3072.f);
  const float sroot = copysignf(sqrtf(fmaxf(fabsf(scaled), 1e-6f)), scaled);
  const float gate = q4c_sigmoid(sroot);

  for (int i = t; i < D; i += 256) {
    float sig = (v_row[i] + __bfloat162float(val_bias[i])) * v_inv * __bfloat162float(pre_gamma[i]);
    st_row[i] += (gate + __bfloat162float(hs[i])) * sig;
  }
}

namespace {
// 대배치 전용. B_k/B_v는 cuBLAS로 분리하고 16행 × 32키의 온라인 softmax만 여기서 수행한다.
// 8개 워프 = 8키씩 4개 그룹 × 채널 전반/후반. 같은 KV 타일을 QK와 PV가 공유한다.
using Bf = __nv_bfloat16;
__device__ __forceinline__ unsigned pf_pair(float x, float y) {
  unsigned v;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(v) : "f"(x), "f"(y));
  return v;
}
__device__ __forceinline__ void pf_mma(float* c, const uint4 a, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
template<bool TRANS>
__device__ __forceinline__ uint4 pf_ld4(const Bf* ptr) {
  uint4 v;
  unsigned a = __cvta_generic_to_shared(ptr);
  if constexpr (TRANS)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
struct PfTcSmem {
  Bf kv[32][584];
  float score[2][16][34];
  Bf prob[16][40];
  float alpha[16], inv[16];
};
template<int MODE>
__device__ __forceinline__ uint4 pf_load8(const void* cache, const __half* sc, const float* stage,
                                         int slot, int d) {
  int i = slot * 576 + d;
  uint4 v;
  if constexpr (MODE == 0) {
    const uint2 b = *reinterpret_cast<const uint2*>(static_cast<const int8_t*>(cache) + i);
    const float s = __half2float(sc[i / 32]);
    auto cv = [=](unsigned x) {
      return pf_pair(float(int8_t(x)) * s, float(int8_t(x >> 8)) * s);
    };
    v = make_uint4(cv(b.x), cv(b.x >> 16), cv(b.y), cv(b.y >> 16));
  } else {
    const float* p = slot < 0 ? stage + (~slot) * 576 + d : static_cast<const float*>(cache) + i;
    const float4 u = *reinterpret_cast<const float4*>(p);
    const float4 w = *reinterpret_cast<const float4*>(p + 4);
    v = make_uint4(pf_pair(u.x,u.y), pf_pair(u.z,u.w), pf_pair(w.x,w.y), pf_pair(w.z,w.w));
  }
  return v;
}

template<int MODE, bool SP, bool PRE = false>
__device__ __forceinline__ void pf_tc(
    PfTcSmem& sm, const float* aq, float* q, const float* sink, const void* cache,
    const __half* sc, const float* stage, const int* pos, const int* sel,
    int m, int h, int nh, int ring) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int half = w >> 2, g = w & 3, r = lane / 4, c = lane % 4;
  const int m0 = SP ? blockIdx.y : blockIdx.x * 16;
  const int h0 = SP ? blockIdx.x * 16 : blockIdx.y;
  auto row = [&](int a, int stride) {
    return SP ? m0 * stride + h0 + a : min(m0 + a, m - 1) * stride + h0;
  };
  const int first = pos[m0], start = pos[0];
  const int lo = ring ? max(0, first - ring + 1) : 0;
  const int nk = SP ? 2045 + (first & 3) : pos[min(m0 + 15,m - 1)] - lo + 1;
  // R0..R7/8..15의 MMA A 조각. 모든 q 로드는 같은 CTA의 최종 latent 쓰기 전에 끝난다.
  uint4 a[20];
#pragma unroll
  for (int j = 0; j < 20; ++j) {
    if (j >= 16 && !half) break;
    auto get = [&](int y, int x) {
      const float* p = j < 16 ? aq + row(y, nh) * 512 + half * 256 + j * 16
                             : q + row(y, h) * 256 + 192 + (j - 16) * 16;
      const float2 z = *reinterpret_cast<const float2*>(p + 2 * c + x);
      return pf_pair(z.x, z.y);
    };
    a[j] = make_uint4(get(r,0), get(r+8,0), get(r,8), get(r+8,8));
  }
  float acc[8][4] = {};
  float mx[2], denom[2] = {};
#pragma unroll
  for (int y = 0; y < 2; ++y) mx[y] = sink[h0 + (SP ? w + 8*y : 0)];
  // MODE 0(int8 KV): 다음 32키 타일의 원시 int8·스케일을 레지스터로 선행 로드해 gather 지연을
  // 현재 타일의 QK/softmax/PV 뒤로 숨긴다. 변환식(float(int8)·s → RN bf16)은 pf_load8<0>과 같다(비트 동일).
  auto slot_of = [&](int j) {
    if constexpr (SP) {
      return j < 2044 ? (sel[m0 * 512 + j / 4] * 4 + j % 4) : (first + 1 - nk + j);
    } else {
      int p = lo + j;
      return ring ? (p >= start ? ~(p - start) : p % ring) : p;
    }
  };
  uint2 pre_b[10];
  float pre_s[10];
  auto fetch = [&](int k) {
#pragma unroll
    for (int e = 0; e < 10; ++e) {
      if (e >= 8 && !half) break;
      const int key = e < 8 ? g * 8 + e : g * 8 + (e - 8) * 4 + lane / 8;
      const int d = e < 8 ? half * 256 + lane * 8 : 512 + lane % 8 * 8;
      const int j = k + key;
      if (j < nk) {
        const int i = slot_of(j) * 576 + d;
        pre_b[e] = *reinterpret_cast<const uint2*>(static_cast<const int8_t*>(cache) + i);
        pre_s[e] = __half2float(sc[i / 32]);
      } else {
        pre_b[e] = make_uint2(0, 0);
        pre_s[e] = 0.f;
      }
    }
  };
  if constexpr (MODE == 0 && PRE) fetch(0);
#pragma unroll 1
  for (int k = 0; k < nk; k += 32) {
    // 전반 워프는 KV 0..255, 후반은 256..511과 RoPE. 8원소 연속 벡터 로드.
    if constexpr (MODE == 0 && PRE) {
#pragma unroll
      for (int e = 0; e < 10; ++e) {
        if (e >= 8 && !half) break;
        const int key = e < 8 ? g * 8 + e : g * 8 + (e - 8) * 4 + lane / 8;
        const int d = e < 8 ? half * 256 + lane * 8 : 512 + lane % 8 * 8;
        const uint2 b = pre_b[e];
        const float s = pre_s[e];
        auto cv = [=](unsigned x) {
          return pf_pair(float(int8_t(x)) * s, float(int8_t(x >> 8)) * s);
        };
        *reinterpret_cast<uint4*>(&sm.kv[key][d]) =
            k + key < nk ? make_uint4(cv(b.x), cv(b.x >> 16), cv(b.y), cv(b.y >> 16)) : make_uint4(0,0,0,0);
      }
      if (k + 32 < nk) fetch(k + 32);
    } else {
    auto load = [&](int key, int d) {
      int j = k + key, slot = slot_of(j);
      *reinterpret_cast<uint4*>(&sm.kv[key][d]) = j < nk ? pf_load8<MODE>(cache,sc,stage,slot,d)
                                                        : make_uint4(0,0,0,0);
    };
#pragma unroll
    for (int j = 0; j < 8; ++j) load(g * 8 + j, half * 256 + lane * 8);
    if (half) {
      load(g * 8 + lane / 8, 512 + lane % 8 * 8);
      load(g * 8 + 4 + lane / 8, 512 + lane % 8 * 8);
    }
    }
    __syncwarp();
    float s[4] = {};
#pragma unroll
    for (int j = 0; j < 10; ++j) {
      if (j >= 8 && !half) break;
      uint4 b = pf_ld4<false>(&sm.kv[g * 8 + lane % 8][half * 256 + 32 * j + lane / 8 * 8]);
      pf_mma(s, a[j * 2], b.x, b.y);
      pf_mma(s, a[j * 2 + 1], b.z, b.w);
    }
#pragma unroll
    for (int y = 0; y < 2; ++y)
      *reinterpret_cast<float2*>(&sm.score[half][r + 8*y][g*8 + c*2]) = make_float2(s[y*2], s[y*2+1]);
    __syncthreads();
#pragma unroll
    for (int y = 0; y < 2; ++y) {
      const int u = w + y * 8;
      float z = (sm.score[0][u][lane] + sm.score[1][u][lane]) * (1.f/16.f);
      bool valid = k + lane < nk;
      if constexpr (!SP) {
        int p = pos[min(m0 + u, m - 1)], key = lo + k + lane;
        valid = valid && m0 + u < m && key <= p && (!ring || key > p - ring);
      }
      if (!valid) z = -CUDART_INF_F;
      float next = fmaxf(mx[y], q4c_warp_max(z));
      float alpha = __expf(mx[y] - next), e = __expf(z - next);
      denom[y] = denom[y] * alpha + q4c_warp_sum(e);
      mx[y] = next;
      if (!lane) sm.alpha[u] = alpha;
      sm.prob[u][lane] = __float2bfloat16_rn(e);
    }
    __syncthreads();
    const float a0 = sm.alpha[r], a1 = sm.alpha[r+8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[j][0] *= a0; acc[j][1] *= a0;
      acc[j][2] *= a1; acc[j][3] *= a1;
    }
#pragma unroll
    for (int b = 0; b < 32; b += 16) {
      uint4 p = pf_ld4<false>(&sm.prob[lane % 16][b + lane / 16 * 8]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint4 v = pf_ld4<true>(&sm.kv[b + lane % 16][w * 64 + j * 16 + lane / 16 * 8]);
        pf_mma(acc[j*2], p, v.x, v.y);
        pf_mma(acc[j*2+1], p, v.z, v.w);
      }
    }
    __syncthreads();
  }
  if (!lane) {
#pragma unroll
    for (int y = 0; y < 2; ++y) {
      int u = w + y*8;
      sm.inv[u] = 1.f / (denom[y] + __expf(sink[h0 + (SP ? u : 0)] - mx[y]));
    }
  }
  __syncthreads();
#pragma unroll
  for (int y = 0; y < 2; ++y) {
    const int u = r + 8*y;
    if (!SP && m0 + u >= m) continue;
    unsigned* dst = reinterpret_cast<unsigned*>(q) + row(u,h) * 256 + w * 32 + c;
    const float inv = sm.inv[u];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      dst[j*4] = pf_pair(acc[j][y*2] * inv, acc[j][y*2+1] * inv);
  }
}
} // namespace

extern "C" __global__ void __launch_bounds__(256, 1) hy41_pf_tc_kernel(
    const float* aq, float* q, const float* sink, const void* cache, const __half* sc,
    const float* stage, const int* pos, const int* sel, int m, int h, int nh, int ring, int mode) {
  __shared__ __align__(16) PfTcSmem sm;
#define PF_RUN(md,sp) pf_tc<md,sp>(sm,aq,q,sink,cache,sc,stage,pos,sel,m,h,nh,ring)
  if (sel) {
    if (mode == 0) PF_RUN(0,true);
    else PF_RUN(3,true);
  } else {
    if (mode == 0) PF_RUN(0,false);
    else PF_RUN(3,false);
  }
#undef PF_RUN
}

// hy41_pf_tc_kernel과 같은 인자·비트. MODE 0(int8 KV)에서 다음 타일 gather를 레지스터로 선행 로드한다.
extern "C" __global__ void __launch_bounds__(256, 1) hy41_pf_tc_pre_kernel(
    const float* aq, float* q, const float* sink, const void* cache, const __half* sc,
    const float* stage, const int* pos, const int* sel, int m, int h, int nh, int ring, int mode) {
  __shared__ __align__(16) PfTcSmem sm;
#define PF_RUN(md,sp) pf_tc<md,sp,true>(sm,aq,q,sink,cache,sc,stage,pos,sel,m,h,nh,ring)
  if (sel) {
    if (mode == 0) PF_RUN(0,true);
    else PF_RUN(3,true);
  } else {
    if (mode == 0) PF_RUN(0,false);
    else PF_RUN(3,false);
  }
#undef PF_RUN
}

// ───────── SWA 밀집 프리필: BF16 창 + cp.async 2단 파이프라인 ─────────
// 창 [wbase, wbase+rows)를 한 번 BF16 연속 버퍼로 바꾼다. 값은 pf_load8<3>의 RN 변환과 비트 동일.
// grid=rows, block=72(행 576원소를 8개씩).
extern "C" __global__ void hy41_pf_win_bf16_kernel(
    const float* stage, const float* ring_cache, Bf* win, int wbase, int start, int ring) {
  const int r = blockIdx.x, c = threadIdx.x, p = wbase + r;
  const float* src = p >= start ? stage + (p - start) * 576 : ring_cache + (p % ring) * 576;
  const float4 u = reinterpret_cast<const float4*>(src)[2 * c];
  const float4 w = reinterpret_cast<const float4*>(src)[2 * c + 1];
  reinterpret_cast<uint4*>(win + r * 576)[c] =
      make_uint4(pf_pair(u.x, u.y), pf_pair(u.z, u.w), pf_pair(w.x, w.y), pf_pair(w.z, w.w));
}

namespace {
struct PfWinSmem {
  Bf kv[2][32][584];
  float score[2][16][34];
  Bf prob[16][40];
  float alpha[16], inv[16];
};
} // namespace

// hy41_pf_tc_kernel(밀집, MODE 3)과 같은 수식·누적 순서. KV 타일만 BF16 창에서 cp.async로
// 다음 타일을 미리 받아 L2 지연을 QK/softmax/PV 뒤로 숨긴다. 동적 smem = sizeof(PfWinSmem).
extern "C" __global__ void __launch_bounds__(256, 1) hy41_pf_tc_win_kernel(
    const float* aq, float* q, const float* sink, const Bf* win, const int* pos,
    int m, int h, int nh, int ring, int wbase) {
  extern __shared__ __align__(16) unsigned char pf_dyn[];
  PfWinSmem& sm = *reinterpret_cast<PfWinSmem*>(pf_dyn);
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int half = w >> 2, g = w & 3, r = lane / 4, c = lane % 4;
  const int m0 = blockIdx.x * 16, h0 = blockIdx.y;
  auto row = [&](int a, int stride) { return min(m0 + a, m - 1) * stride + h0; };
  const int first = pos[m0];
  const int lo = max(0, first - ring + 1);
  const int nk = pos[min(m0 + 15, m - 1)] - lo + 1;
  auto issue = [&](int k, int b) {
#pragma unroll
    for (int i = threadIdx.x; i < 32 * 72; i += 256) {
      const int key = i / 72, ch = i - key * 72, j = k + key;
      const bool ok = j < nk;
      const Bf* src = win + (ok ? (lo + j - wbase) * 576 + ch * 8 : 0);
      const unsigned s = __cvta_generic_to_shared(&sm.kv[b][key][ch * 8]);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s), "l"(src), "r"(ok ? 16 : 0));
    }
    asm volatile("cp.async.commit_group;");
  };
  issue(0, 0);
  uint4 a[20];
#pragma unroll
  for (int j = 0; j < 20; ++j) {
    if (j >= 16 && !half) break;
    auto get = [&](int y, int x) {
      const float* p = j < 16 ? aq + row(y, nh) * 512 + half * 256 + j * 16
                             : q + row(y, h) * 256 + 192 + (j - 16) * 16;
      const float2 z = *reinterpret_cast<const float2*>(p + 2 * c + x);
      return pf_pair(z.x, z.y);
    };
    a[j] = make_uint4(get(r,0), get(r+8,0), get(r,8), get(r+8,8));
  }
  float acc[8][4] = {};
  float mx[2], denom[2] = {};
#pragma unroll
  for (int y = 0; y < 2; ++y) mx[y] = sink[h0];
  int b = 0;
#pragma unroll 1
  for (int k = 0; k < nk; k += 32, b ^= 1) {
    if (k + 32 < nk) {
      issue(k + 32, b ^ 1);
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncthreads();
    float s[4] = {};
#pragma unroll
    for (int j = 0; j < 10; ++j) {
      if (j >= 8 && !half) break;
      uint4 bb = pf_ld4<false>(&sm.kv[b][g * 8 + lane % 8][half * 256 + 32 * j + lane / 8 * 8]);
      pf_mma(s, a[j * 2], bb.x, bb.y);
      pf_mma(s, a[j * 2 + 1], bb.z, bb.w);
    }
#pragma unroll
    for (int y = 0; y < 2; ++y)
      *reinterpret_cast<float2*>(&sm.score[half][r + 8*y][g*8 + c*2]) = make_float2(s[y*2], s[y*2+1]);
    __syncthreads();
#pragma unroll
    for (int y = 0; y < 2; ++y) {
      const int u = w + y * 8;
      float z = (sm.score[0][u][lane] + sm.score[1][u][lane]) * (1.f/16.f);
      const int p = pos[min(m0 + u, m - 1)], key = lo + k + lane;
      const bool valid = k + lane < nk && m0 + u < m && key <= p && key > p - ring;
      if (!valid) z = -CUDART_INF_F;
      float next = fmaxf(mx[y], q4c_warp_max(z));
      float alpha = __expf(mx[y] - next), e = __expf(z - next);
      denom[y] = denom[y] * alpha + q4c_warp_sum(e);
      mx[y] = next;
      if (!lane) sm.alpha[u] = alpha;
      sm.prob[u][lane] = __float2bfloat16_rn(e);
    }
    __syncthreads();
    const float a0 = sm.alpha[r], a1 = sm.alpha[r+8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[j][0] *= a0; acc[j][1] *= a0;
      acc[j][2] *= a1; acc[j][3] *= a1;
    }
#pragma unroll
    for (int bk = 0; bk < 32; bk += 16) {
      uint4 p = pf_ld4<false>(&sm.prob[lane % 16][bk + lane / 16 * 8]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint4 v = pf_ld4<true>(&sm.kv[b][bk + lane % 16][w * 64 + j * 16 + lane / 16 * 8]);
        pf_mma(acc[j*2], p, v.x, v.y);
        pf_mma(acc[j*2+1], p, v.z, v.w);
      }
    }
    __syncthreads();
  }
  if (!lane) {
#pragma unroll
    for (int y = 0; y < 2; ++y) {
      int u = w + y*8;
      sm.inv[u] = 1.f / (denom[y] + __expf(sink[h0] - mx[y]));
    }
  }
  __syncthreads();
#pragma unroll
  for (int y = 0; y < 2; ++y) {
    const int u = r + 8*y;
    if (m0 + u >= m) continue;
    unsigned* dst = reinterpret_cast<unsigned*>(q) + row(u,h) * 256 + w * 32 + c;
    const float inv = sm.inv[u];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      dst[j*4] = pf_pair(acc[j][y*2] * inv, acc[j][y*2+1] * inv);
  }
}

extern "C" __global__ void hy41_pf_apply_gate_kernel(float* out, const float* gate, int n) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) out[t] *= q4c_sigmoid(gate[t]);
}
