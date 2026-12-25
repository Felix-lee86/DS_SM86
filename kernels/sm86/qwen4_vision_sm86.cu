// Qwen4-35B-A3B Zero-VRAM ViT (depth=27, hidden=1152, heads=16, hd=72, patch=16, merge=2, out=2048) CUDA 커널(sm_86).
// 기존 Muse vision_sm86.cu 및 qwen4 텍스트 커널과 완전 분리된 독립 cubin(`qwen4_vision_sm86`).
// 모든 커널은 stack frame 0 B / spill 0 B를 유지한다.

#include <cuda_fp16.h>
#include <stdint.h>
#include "qwen4_common.cuh"

// 1) int8row 가중치(u8 [N, K], scale_f16 [N]) → FP16 [N, K] 역양자화 (cuBLAS FP16 GEMM 입력용).
//    grid = ceil(N*K / 256), block = 256.
extern "C" __global__ void __launch_bounds__(256)
q4v_dequant_int8row_f16(const uint8_t* __restrict__ u8_w, const __half* __restrict__ scale,
                        __half* __restrict__ out, int N, int K) {
  const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
  const size_t total = (size_t)N * (size_t)K;
  if (idx >= total) return;
  const int row = (int)(idx / (size_t)K);
  const float sc = __half2float(__ldg(scale + row));
  const float v = ((int)__ldg(u8_w + idx) - 128) * sc;
  out[idx] = __float2half_rn(v);
}

// 2) BF16 배열 → FP16 배열 변환 (patch_embed.proj.weight 등). grid = ceil(total / 256), block = 256.
extern "C" __global__ void __launch_bounds__(256)
q4v_bf16_to_f16(const uint16_t* __restrict__ src, __half* __restrict__ dst, int total) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= total) return;
  dst[idx] = __float2half_rn(q4c_bf16(src, idx));
}

// 3) FP32 배열 → FP16 배열 변환 (패치 픽셀 입력 등). grid = ceil(total / 256), block = 256.
extern "C" __global__ void __launch_bounds__(256)
q4v_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int total) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= total) return;
  dst[idx] = __float2half_rn(src[idx]);
}

// 4) patch_embed 출력 [S, D] f32 += bias_bf16 [D] + pos_emb [S, D] f32. grid = ceil(S*D / 256), block = 256.
extern "C" __global__ void __launch_bounds__(256)
q4v_add_bias_pos_f32(float* __restrict__ hidden, const uint16_t* __restrict__ bias,
                     const float* __restrict__ pos_emb, int S, int D) {
  const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
  const size_t total = (size_t)S * (size_t)D;
  if (idx >= total) return;
  const int d = (int)(idx % (size_t)D);
  hidden[idx] = hidden[idx] + q4c_bf16(bias, d) + pos_emb[idx];
}

// 5) 정확한 LayerNorm(eps=1e-6, D=1152): x [S, D] f32 → out [S, D] half.
//    grid = S, block = 256. (2패스: 평균 → 분산, 수치 안정성 확보)
extern "C" __global__ void __launch_bounds__(256)
q4v_layernorm_f16(const float* __restrict__ x, const uint16_t* __restrict__ w,
                  const uint16_t* __restrict__ b, __half* __restrict__ out, int D) {
  __shared__ float red[8];
  const size_t row = blockIdx.x;
  const int t = threadIdx.x;
  x += row * (size_t)D;
  out += row * (size_t)D;
  float sum = 0.f;
  for (int i = t; i < D; i += 256) sum += x[i];
  const float mean = q4c_block_sum<256>(sum, red) / (float)D;
  float vs = 0.f;
  for (int i = t; i < D; i += 256) {
    const float diff = x[i] - mean;
    vs = fmaf(diff, diff, vs);
  }
  const float inv = rsqrtf(q4c_block_sum<256>(vs, red) / (float)D + 1e-6f);
  for (int i = t; i < D; i += 256) {
    const float y = (x[i] - mean) * inv * q4c_bf16(w, i) + q4c_bf16(b, i);
    out[i] = __float2half_rn(y);
  }
}

// 6) QKV([S, 3456] = [S, 3, 16, 72]) + bias_bf16[3456] → Q, K (2D RoPE hd=72 적용), V → [16, S, 72] half.
//    cos/sin: [S, 36] f32 (emb = cat(freqs, freqs)이므로 앞 36개 == 뒤 36개).
//    grid = (16, S), block = 64 (스레드 0..35만 쌍 (d, d+36) 처리).
extern "C" __global__ void __launch_bounds__(64)
q4v_qkv_rope_f16(const float* __restrict__ qkv, const uint16_t* __restrict__ bias,
                 const float* __restrict__ cos_t, const float* __restrict__ sin_t,
                 __half* __restrict__ Q, __half* __restrict__ K, __half* __restrict__ V, int S) {
  const int h = blockIdx.x;
  const int s = blockIdx.y;
  const int d = threadIdx.x;
  if (d >= 36) return;
  const size_t qkv_base = (size_t)s * 3456;
  const int off_q = h * 72 + d;
  const int off_k = 1152 + h * 72 + d;
  const int off_v = 2304 + h * 72 + d;
  const float q0 = qkv[qkv_base + off_q] + q4c_bf16(bias, off_q);
  const float q1 = qkv[qkv_base + off_q + 36] + q4c_bf16(bias, off_q + 36);
  const float k0 = qkv[qkv_base + off_k] + q4c_bf16(bias, off_k);
  const float k1 = qkv[qkv_base + off_k + 36] + q4c_bf16(bias, off_k + 36);
  const float v0 = qkv[qkv_base + off_v] + q4c_bf16(bias, off_v);
  const float v1 = qkv[qkv_base + off_v + 36] + q4c_bf16(bias, off_v + 36);
  const float c = cos_t[(size_t)s * 36 + d];
  const float sn = sin_t[(size_t)s * 36 + d];
  const size_t dst = ((size_t)h * (size_t)S + (size_t)s) * 72 + d;
  Q[dst] = __float2half_rn(q0 * c - q1 * sn);
  Q[dst + 36] = __float2half_rn(q1 * c + q0 * sn);
  K[dst] = __float2half_rn(k0 * c - k1 * sn);
  K[dst + 36] = __float2half_rn(k1 * c + k0 * sn);
  V[dst] = __float2half_rn(v0);
  V[dst + 36] = __float2half_rn(v1);
}

// 7) 비-인과 Full Self-Attention (16헤드, hd=72, scale=1/√72): Q, K, V [16, S, 72] half → out [S, 1152] half.
//    4워프(128스레드)가 키 j=warp..S step 4를 분담해 온라인 소프트맥스 수행 후 SMEM에서 병합.
//    grid = (16, S), block = 128.
extern "C" __global__ void __launch_bounds__(128)
q4v_attn_hd72_f16(const __half* __restrict__ Q, const __half* __restrict__ K,
                  const __half* __restrict__ V, __half* __restrict__ out, int S) {
  __shared__ float sQ[72];
  __shared__ float sM[4];
  __shared__ float sL[4];
  __shared__ float sAcc[4][72];
  const int h = blockIdx.x;
  const int s = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const size_t head_base = (size_t)h * (size_t)S * 72;
  if (tid < 72) sQ[tid] = __half2float(__ldg(Q + head_base + (size_t)s * 72 + tid));
  __syncthreads();
  const float q0 = sQ[lane];
  const float q1 = sQ[lane + 32];
  const float q2 = (lane < 8) ? sQ[lane + 64] : 0.f;
  float m = -INFINITY, l = 0.f;
  float a0 = 0.f, a1 = 0.f, a2 = 0.f;
  const float scale = 0.11785113019775793f;  // 1 / sqrt(72)
  for (int j = warp; j < S; j += 4) {
    const __half* kp = K + head_base + (size_t)j * 72;
    const __half* vp = V + head_base + (size_t)j * 72;
    const float k0 = __half2float(__ldg(kp + lane));
    const float k1 = __half2float(__ldg(kp + lane + 32));
    const float k2 = (lane < 8) ? __half2float(__ldg(kp + lane + 64)) : 0.f;
    float dot = fmaf(q0, k0, fmaf(q1, k1, q2 * k2));
    dot = q4c_warp_sum(dot) * scale;
    const float mn = fmaxf(m, dot);
    const float alpha = (m == -INFINITY) ? 0.f : expf(m - mn);
    const float pr = expf(dot - mn);
    l = l * alpha + pr;
    const float v0 = __half2float(__ldg(vp + lane));
    const float v1 = __half2float(__ldg(vp + lane + 32));
    const float v2 = (lane < 8) ? __half2float(__ldg(vp + lane + 64)) : 0.f;
    a0 = fmaf(v0, pr, a0 * alpha);
    a1 = fmaf(v1, pr, a1 * alpha);
    a2 = fmaf(v2, pr, a2 * alpha);
    m = mn;
  }
  if (lane == 0) { sM[warp] = m; sL[warp] = l; }
  sAcc[warp][lane] = a0;
  sAcc[warp][lane + 32] = a1;
  if (lane < 8) sAcc[warp][lane + 64] = a2;
  __syncthreads();
  if (tid < 72) {
    float M = fmaxf(fmaxf(sM[0], sM[1]), fmaxf(sM[2], sM[3]));
    float L = 0.f, A = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float e = (sM[w] == -INFINITY) ? 0.f : expf(sM[w] - M);
      L = fmaf(e, sL[w], L);
      A = fmaf(e, sAcc[w][tid], A);
    }
    out[(size_t)s * 1152 + h * 72 + tid] = __float2half_rn(A / L);
  }
}

// 8) bias_bf16 + GELU → FP16. mode=0: gelu_pytorch_tanh (ViT MLP), mode=1: exact GELU erf (PatchMerger).
//    grid = ceil(S*D / 256), block = 256.
extern "C" __global__ void __launch_bounds__(256)
q4v_bias_gelu_f16(const float* __restrict__ x, const uint16_t* __restrict__ bias,
                  __half* __restrict__ out, int S, int D, int mode) {
  const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
  const size_t total = (size_t)S * (size_t)D;
  if (idx >= total) return;
  const int d = (int)(idx % (size_t)D);
  const float v = x[idx] + q4c_bf16(bias, d);
  float g;
  if (mode == 0) {
    g = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
  } else {
    g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
  }
  out[idx] = __float2half_rn(g);
}

// 9) 잔차 합산 + bias_bf16: dst [S, D] f32 += y [S, D] f32 + bias_bf16 [D]. add_dst=0이면 대입(merger 출력용).
//    grid = ceil(S*D / 256), block = 256.
extern "C" __global__ void __launch_bounds__(256)
q4v_res_add_bias_f32(float* __restrict__ dst, const float* __restrict__ y,
                     const uint16_t* __restrict__ bias, int S, int D, int add_dst) {
  const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
  const size_t total = (size_t)S * (size_t)D;
  if (idx >= total) return;
  const int d = (int)(idx % (size_t)D);
  const float v = y[idx] + q4c_bf16(bias, d);
  dst[idx] = add_dst ? (dst[idx] + v) : v;
}
