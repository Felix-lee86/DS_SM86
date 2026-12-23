// Muse-Glimmer 비전 ViT(50층) + 프로젝터 sm_86 보조 커널.
//
// GEMM은 cuBLAS(BF16, FP32 누산)가 담당하고, 이 파일은 그 사이의 원소 단위 연산만 둔다.
// residual `x`는 항상 FP32. 모든 커널은 로컬 메모리 spill/stack 0 B를 목표로 한다.
#include <cuda_bf16.h>
#include <stdint.h>

#define VIS_HEAD_DIM 96
#define VIS_HEADS 16
#define VIS_HIDDEN 1536

__device__ __forceinline__ float vis_bf(const __nv_bfloat16 v) { return __bfloat162float(v); }

// ---------------------------------------------------------------- LayerNorm
// 행당 1 블록(256 스레드), 스레드당 6원소(cols = 1536 고정). FP32 2-pass.
template <typename OutT>
__device__ __forceinline__ void vis_layernorm_body(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b, OutT* __restrict__ out, float eps) {
  __shared__ float red[8];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float* xr = x + (size_t)row * VIS_HIDDEN;
  float v[6];
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    v[i] = xr[tid + i * 256];
    s += v[i];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if ((tid & 31) == 0) red[tid >> 5] = s;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) tot += red[i];
  const float mean = tot * (1.0f / VIS_HIDDEN);
  __syncthreads();
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const float d = v[i] - mean;
    q += d * d;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
  if ((tid & 31) == 0) red[tid >> 5] = q;
  __syncthreads();
  float qt = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) qt += red[i];
  const float rstd = rsqrtf(qt * (1.0f / VIS_HIDDEN) + eps);
  OutT* orow = out + (size_t)row * VIS_HIDDEN;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const int c = tid + i * 256;
    const float y = (v[i] - mean) * rstd * vis_bf(w[c]) + vis_bf(b[c]);
    if constexpr (sizeof(OutT) == 4) {
      orow[c] = y;
    } else {
      orow[c] = __float2bfloat16_rn(y);
    }
  }
}

extern "C" __global__ void vision_layernorm_f32_to_bf16_kernel(
    const float* x, const __nv_bfloat16* w, const __nv_bfloat16* b, __nv_bfloat16* out,
    float eps) {
  vis_layernorm_body<__nv_bfloat16>(x, w, b, out, eps);
}

// ln_pre 전용: FP32 → FP32(residual 스트림 시작값).
extern "C" __global__ void vision_layernorm_f32_to_f32_kernel(
    const float* x, const __nv_bfloat16* w, const __nv_bfloat16* b, float* out, float eps) {
  vis_layernorm_body<float>(x, w, b, out, eps);
}

// ------------------------------------------------------------ 바이어스/residual
// x[r,c] = bf16(x) + bias[c]  (BF16 in-place, cols 임의)
extern "C" __global__ void vision_add_bias_bf16_kernel(
    __nv_bfloat16* x, const __nv_bfloat16* bias, int rows, int cols) {
  const size_t total = (size_t)rows * cols;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (size_t)gridDim.x * blockDim.x) {
    const int c = (int)(i % cols);
    x[i] = __float2bfloat16_rn(vis_bf(x[i]) + vis_bf(bias[c]));
  }
}

// x_f32[r,c] += y_f32[r,c] + (bias ? bias[c] : 0)   (residual 가산, FP32)
extern "C" __global__ void vision_add_bias_residual_f32_kernel(
    float* x, const float* y, const __nv_bfloat16* bias, int rows, int cols) {
  const size_t total = (size_t)rows * cols;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (size_t)gridDim.x * blockDim.x) {
    float add = y[i];
    if (bias != nullptr) add += vis_bf(bias[(int)(i % cols)]);
    x[i] += add;
  }
}

// x_bf16 = gelu_erf(x_bf16 + bias)   (bias == nullptr 허용, BF16 in-place)
extern "C" __global__ void vision_add_bias_gelu_erf_bf16_kernel(
    __nv_bfloat16* x, const __nv_bfloat16* bias, int rows, int cols) {
  const size_t total = (size_t)rows * cols;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (size_t)gridDim.x * blockDim.x) {
    float v = vis_bf(x[i]);
    if (bias != nullptr) v += vis_bf(bias[(int)(i % cols)]);
    const float g = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
    x[i] = __float2bfloat16_rn(g);
  }
}

// -------------------------------------------------------------------- RoPE
// qkv[n, 3*1536] (BF16) 의 q, k 구간에 2D RoPE(rotate_half, 짝 (i, i+48))를 in-place 적용.
// i in 0..24: pos_w * inv_freq[i], i in 24..48: pos_h * inv_freq[i-24]. pos는 1-indexed.
extern "C" __global__ void vision_rope_2d_bf16_kernel(
    __nv_bfloat16* qkv, const int* pos_w, const int* pos_h, int n) {
  const int total = n * VIS_HEADS * 48 * 2;  // (row, head, i, q/k)
  for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < total; t += gridDim.x * blockDim.x) {
    const int i = t % 48;
    const int head = (t / 48) % VIS_HEADS;
    const int row = (t / (48 * VIS_HEADS)) / 2;
    const int which = (t / (48 * VIS_HEADS)) & 1;  // 0=q, 1=k
    const int k = i < 24 ? i : i - 24;
    const float inv_freq = 1.0f / powf(10000.0f, (float)(2 * k) / 48.0f);
    const float pos = (float)(i < 24 ? pos_w[row] : pos_h[row]);
    // 각도(≤ 수백 rad)를 Cody-Waite로 [-π,π]에 환산 후 __sincosf(slow path/stack 회피).
    const float ang = pos * inv_freq;
    const float kq = rintf(ang * 0.15915494309189535f);
    float rr = fmaf(-kq, 6.28318548202514648f, ang);
    rr = fmaf(-kq, -1.7484556000744883e-07f, rr);
    float sn, cs;
    __sincosf(rr, &sn, &cs);
    __nv_bfloat16* p = qkv + (size_t)row * (3 * VIS_HIDDEN) + which * VIS_HIDDEN +
                       head * VIS_HEAD_DIM;
    const float a = vis_bf(p[i]);
    const float b = vis_bf(p[i + 48]);
    p[i] = __float2bfloat16_rn(a * cs - b * sn);
    p[i + 48] = __float2bfloat16_rn(b * cs + a * sn);
  }
}

// --------------------------------------------------------------- Attention
// 워프 1개 = (쿼리 행, 헤드) 1개. 키 32개씩 타일: lane j가 키 j의 전체 96차원 내적을 계산하고,
// 워프 shuffle로 online softmax(FP32) 후 P·V는 lane이 출력 3차원(lane, lane+32, lane+64)을 담당.
// row_range[r] = {key_start, key_end}(sp 정렬 기준, window는 연속 슬라이스).
// qkv: [n, 4608] BF16 (q|k|v), out: [n, 1536] BF16.
extern "C" __global__ void vision_attn_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int2* __restrict__ row_range,
    __nv_bfloat16* __restrict__ out, int n, float scale_log2e) {
  __shared__ __align__(16) float qs[4][VIS_HEAD_DIM];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int item = blockIdx.x * 4 + warp;
  if (item >= n * VIS_HEADS) return;  // 워프 단위 균일 분기(__syncwarp만 사용)
  const int row = item / VIS_HEADS;
  const int head = item % VIS_HEADS;
  const int2 rg = row_range[row];
  const size_t stride = 3 * VIS_HIDDEN;
  const __nv_bfloat16* qp = qkv + (size_t)row * stride + head * VIS_HEAD_DIM;
  for (int d = lane; d < VIS_HEAD_DIM; d += 32) qs[warp][d] = vis_bf(qp[d]) * scale_log2e;
  __syncwarp();

  float m = -INFINITY, l = 0.f;
  float a0 = 0.f, a1 = 0.f, a2 = 0.f;
  for (int t0 = rg.x; t0 < rg.y; t0 += 32) {
    const int kj = t0 + lane;
    float s = -INFINITY;
    if (kj < rg.y) {
      const uint4* kp = reinterpret_cast<const uint4*>(qkv + (size_t)kj * stride + VIS_HIDDEN +
                                                       head * VIS_HEAD_DIM);
      float acc = 0.f;
#pragma unroll
      for (int c = 0; c < VIS_HEAD_DIM / 8; ++c) {
        const uint4 u = kp[c];
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&u);
        const float4 qa = *reinterpret_cast<const float4*>(&qs[warp][c * 8]);
        const float4 qb = *reinterpret_cast<const float4*>(&qs[warp][c * 8 + 4]);
        const float2 f0 = __bfloat1622float2(h2[0]);
        const float2 f1 = __bfloat1622float2(h2[1]);
        const float2 f2 = __bfloat1622float2(h2[2]);
        const float2 f3 = __bfloat1622float2(h2[3]);
        acc += f0.x * qa.x + f0.y * qa.y + f1.x * qa.z + f1.y * qa.w;
        acc += f2.x * qb.x + f2.y * qb.y + f3.x * qb.z + f3.y * qb.w;
      }
      s = acc;
    }
    float tm = s;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
    const float m_new = fmaxf(m, tm);
    const float corr = exp2f(m - m_new);
    const float p = (kj < rg.y) ? exp2f(s - m_new) : 0.f;
    float ps = p;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);
    l = l * corr + ps;
    a0 *= corr;
    a1 *= corr;
    a2 *= corr;
    m = m_new;
    const int cnt = min(32, rg.y - t0);
    const __nv_bfloat16* vbase = qkv + 2 * VIS_HIDDEN + head * VIS_HEAD_DIM;
    for (int j = 0; j < cnt; ++j) {
      const float pj = __shfl_sync(0xffffffffu, p, j);
      const __nv_bfloat16* vp = vbase + (size_t)(t0 + j) * stride;
      a0 += pj * vis_bf(vp[lane]);
      a1 += pj * vis_bf(vp[lane + 32]);
      a2 += pj * vis_bf(vp[lane + 64]);
    }
  }
  const float inv = 1.0f / l;
  __nv_bfloat16* op = out + (size_t)row * VIS_HIDDEN + head * VIS_HEAD_DIM;
  op[lane] = __float2bfloat16_rn(a0 * inv);
  op[lane + 32] = __float2bfloat16_rn(a1 * inv);
  op[lane + 64] = __float2bfloat16_rn(a2 * inv);
}

// ---------------------------------------------------------------- 재배열
// dst[r, :] = src[idx[r], :]  (FP32, cols 임의)
extern "C" __global__ void vision_gather_rows_f32_kernel(
    const float* src, const int* idx, float* dst, int rows, int cols) {
  const size_t total = (size_t)rows * cols;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (size_t)gridDim.x * blockDim.x) {
    const int r = (int)(i / cols);
    const int c = (int)(i % cols);
    dst[i] = src[(size_t)idx[r] * cols + c];
  }
}

// out[o, 4*c + s] = x[ds_perm[o*4 + s], c]   (x: [n,1536] BF16 → out: [n_out, 6144] BF16)
extern "C" __global__ void vision_pixel_shuffle_bf16_kernel(
    const __nv_bfloat16* x, const int* ds_perm, __nv_bfloat16* out, int n_out) {
  const size_t total = (size_t)n_out * 4 * VIS_HIDDEN;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (size_t)gridDim.x * blockDim.x) {
    const int o = (int)(i / (4 * VIS_HIDDEN));
    const int rem = (int)(i % (4 * VIS_HIDDEN));
    const int c = rem >> 2;
    const int s = rem & 3;
    out[i] = x[(size_t)ds_perm[o * 4 + s] * VIS_HIDDEN + c];
  }
}

// scaleless RMSNorm in-place (FP32). 행당 1 블록(256 스레드).
extern "C" __global__ void vision_rmsnorm_f32_inplace_kernel(float* x, int cols, float eps) {
  __shared__ float red[8];
  float* xr = x + (size_t)blockIdx.x * cols;
  float s = 0.f;
  for (int c = threadIdx.x; c < cols; c += 256) {
    const float v = xr[c];
    s += v * v;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) tot += red[i];
  const float r = rsqrtf(tot / (float)cols + eps);
  for (int c = threadIdx.x; c < cols; c += 256) xr[c] *= r;
}
