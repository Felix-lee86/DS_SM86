// Hy4.1-flash DSA 압축 인덱서. q_idx는 hy41_gptj_rope_f32_kernel(width=128) 적용 후 입력한다.
#include "qwen4_common.cuh"
#include <math_constants.h>

// grid=완성된 풀 수, block=128. value/gate[풀 수,4,128], ape[4,128], norm[128].
// freqs_cis[위치,32]는 _common.precompute_freqs_cis의 복소수 표이다.
// 풀의 첫 토큰 위치를 사용한다. 3D에서는 pos3[풀 수,3]에 첫 토큰의 THW 좌표를 전달한다.
extern "C" __global__ void hy41_idx_pool_key_kernel(
    const float* value, const float* gate, const float* ape, const float* norm,
    const float2* freqs_cis, const int* pos3, void* pooled_keys, int first_pool, int fp16) {
  __shared__ float red[4];
  int t = threadIdx.x, r = blockIdx.x, pool = first_pool + r;
  float g[4], peak = -CUDART_INF_F;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    g[i] = gate[r * 512 + i * 128 + t] + ape[i * 128 + t];
    peak = fmaxf(peak, g[i]);
  }
  float den = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    g[i] = expf(g[i] - peak);
    den += g[i];
  }
  float v = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) v += __fmul_rn(g[i] / den, value[r * 512 + i * 128 + t]);
  float ss = q4c_block_sum<128>(v * v, red);
  v = v * rsqrtf(ss / 128.f + 1e-5f) * norm[t];
  if (t >= 64) {
    int i = (t - 64) / 2;
    int p = pos3 ? pos3[r * 3 + (i < 30 ? i % 3 : 0)] : pool * 4;
    float2 z = freqs_cis[p * 32 + i];
    float peer = __shfl_xor_sync(0xffffffffu, v, 1);
    v = (t & 1) ? peer * z.y + v * z.x : v * z.x - peer * z.y;
  }
  int j = pool * 128 + t;
  if (fp16) ((__half*)pooled_keys)[j] = __float2half_rn(v);
  else ((float*)pooled_keys)[j] = v;
}

namespace {
// 부호 있는 점수의 크기와 동점 시 낮은 풀 번호를 하나의 정렬 키로 만든다.
using Key = unsigned long long;
__device__ __forceinline__ Key order_key(float score, int p) {
  unsigned u = score == 0.f ? 0u : __float_as_uint(score);
  u ^= (u >> 31) ? 0xffffffffu : 0x80000000u;
  return (Key(u) << 32) | ~unsigned(p);
}
} // namespace

// grid=M, block=512. q_idx[M,16,128], head_w[M,16]은 스케일 적용 전 값.
// scores[M,n_pools]은 FP32 작업 공간 겸 출력. sel_pools[M,512]는 점수 내림차순, 부족분 -1.
// hy_v4_flash.py select_mask는 이 중 511개만 쓰고 현재 풀은 원 토큰으로 처리한다.
extern "C" __global__ void hy41_idx_score_select_kernel(
    const float* q_idx, const void* pooled_keys, const float* head_w, const int* pos,
    float* scores, int* sel_pools, int n_pools, int fp16) {
  __shared__ float q[16 * 128];
  __shared__ Key top[512], threshold;
  __shared__ int hist[256], count;
  int t = threadIdx.x, lane = t & 31, warp = t >> 5, m = blockIdx.x;
  int visible = min(pos[m] / 4, n_pools);
  scores += m * n_pools;
  sel_pools += m * 512;
  for (int i = t; i < 2048; i += 512) q[i] = q_idx[m * 2048 + i];
  for (int i = visible + t; i < n_pools; i += 512) scores[i] = -CUDART_INF_F;
  top[t] = 0;
  if (!t) {
    threshold = 0;
    count = 512;
  }
  __syncthreads();
  for (int p = warp; p < visible; p += 16) {
    float k[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int i = p * 128 + j * 32 + lane;
      k[j] = fp16 ? __half2float(((const __half*)pooled_keys)[i]) : ((const float*)pooled_keys)[i];
    }
    float score = 0;
#pragma unroll 4
    for (int h = 0; h < 16; ++h) {
      float dot = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) dot += q[h * 128 + j * 32 + lane] * k[j];
      score += (head_w[m * 16 + h] * 0.25f) * fmaxf(q4c_warp_sum(dot) * 0.08838834764831845f, 0.f);
    }
    if (!lane) scores[p] = score;
  }
  __syncthreads();

  // 512번째 키를 상위 바이트부터 결정한다. 원자 연산은 정수 빈도와 임시 슬롯 배정에만 쓴다.
  if (visible > 512) {
    Key mask = 0;
    for (int shift = 56; shift >= 0; shift -= 8) {
      if (t < 256) hist[t] = 0;
      __syncthreads();
      Key prefix = threshold;
      for (int p = t; p < visible; p += 512) {
        Key k = order_key(scores[p], p);
        if ((k & mask) == prefix) atomicAdd(hist + ((k >> shift) & 255), 1);
      }
      __syncthreads();
      if (!t) {
        int rank = count, d = 255;
        while (d && rank > hist[d]) rank -= hist[d--];
        threshold = prefix | (Key(d) << shift);
        count = rank;
      }
      mask |= Key(255) << shift;
      __syncthreads();
    }
  }
  if (!t) count = 0;
  __syncthreads();
  for (int p = t; p < visible; p += 512) {
    Key k = order_key(scores[p], p);
    if (k >= threshold) top[atomicAdd(&count, 1)] = k;
  }
  __syncthreads();

  // 고정 정렬망으로 실행 순서에 관계없이 같은 출력과 어텐션 합산 순서를 보장한다.
  for (int size = 2; size <= 512; size *= 2) {
    for (int step = size / 2; step; step /= 2) {
      int peer = t ^ step;
      if (peer > t) {
        Key a = top[t], b = top[peer];
        if ((t & size) ? a > b : a < b) {
          top[t] = b;
          top[peer] = a;
        }
      }
      __syncthreads();
    }
  }
  sel_pools[t] = top[t] ? int(~unsigned(top[t])) : -1;
}
