// `qwen4_prefill_gdn_sm86` — Qwen4 프리필 GDN(conv/rec/wy/chunk).
// qwen4_prefill_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 qwen4_prefill_common.cuh.
// 호스트는 `cubin_registry::SPLIT_GROUPS`로 `qwen4_prefill_sm86` 그룹의 모듈 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "qwen4_prefill_common.cuh"

// ───────────────────────────── GDN 청크 ─────────────────────────────

// conv1d(k=4, 인과) + SiLU. 입력 qkv(역회전된 원 입력) [M][8192], 청크 앞 3토큰은 링(위치&15 슬롯)에서 읽는다.
// grid = (ceil(M/64), 32), block = 256(스레드 = 채널, 64토큰 구간을 순차 처리).
extern "C" __global__ void __launch_bounds__(256)
pf_gdn_conv(const float* __restrict__ qkv, const float* __restrict__ ring, const uint16_t* __restrict__ conv_w,
            const int* __restrict__ meta, float* __restrict__ out, int M) {
  const int c = blockIdx.y * 256 + threadIdx.x;
  const int m0 = blockIdx.x * 64, m1 = min(M, m0 + 64);
  const int pos = meta[0];
  float h[3];
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    const int idx = m0 - 3 + r;
    h[r] = idx >= 0 ? qkv[(size_t)idx * 8192 + c] : ring[(size_t)((pos + idx) & 15) * 8192 + c];
  }
  const float w0 = q4c_bf16(conv_w, c * 4), w1 = q4c_bf16(conv_w, c * 4 + 1), w2 = q4c_bf16(conv_w, c * 4 + 2),
              w3 = q4c_bf16(conv_w, c * 4 + 3);
  for (int m = m0; m < m1; ++m) {
    const float cur = qkv[(size_t)m * 8192 + c];
    float a = 0.f;
    a = fmaf(w0, h[0], a);
    a = fmaf(w1, h[1], a);
    a = fmaf(w2, h[2], a);
    a = fmaf(w3, cur, a);
    out[(size_t)m * 8192 + c] = q4c_silu(a);
    h[0] = h[1];
    h[1] = h[2];
    h[2] = cur;
  }
}

// 청크 마지막 ≤3토큰의 원 입력을 링에 기록한다(conv 커널이 모두 끝난 뒤). grid = (32, 3), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_gdn_ring_commit(const float* __restrict__ qkv, float* __restrict__ ring, const int* __restrict__ meta, int M) {
  const int m = M - 1 - (int)blockIdx.y;
  if (m < 0) return;
  const int c = blockIdx.x * 256 + threadIdx.x;
  ring[(size_t)((meta[0] + m) & 15) * 8192 + c] = qkv[(size_t)m * 8192 + c];
}

// q/k L2 정규화(+q 1/√128). conv 출력을 제자리 갱신. grid = (16 키헤드, M), block = 128. 기존 verify 커널과 같은 연산 순서.
extern "C" __global__ void __launch_bounds__(128)
pf_gdn_norm(float* __restrict__ cv) {
  __shared__ float red[4];
  const int kh = blockIdx.x, t = threadIdx.x;
  float* qp = cv + (size_t)blockIdx.y * 8192 + kh * 128 + t;
  float* kp = qp + 2048;
  float q = *qp, k = *kp;
  const float qs = q4c_block_sum<128>(q * q, red);
  const float ks = q4c_block_sum<128>(k * k, red);
  q = q * (1.0f / sqrtf(qs + PF_EPS));
  q = q * (1.0f / sqrtf(128.0f));
  k = k * (1.0f / sqrtf(ks + PF_EPS));
  *qp = q;
  *kp = k;
}

// 델타 규칙 점화식. V-헤드 h 블록 1개(256스레드)가 청크 전체 토큰을 16개씩 smem에 올려 순차 처리한다(상태 S는 레지스터).
// 상태 S(전역)는 청크 끝 상태로 제자리 갱신한다. o 출력 [M][4096]. grid = 32, block = 256.
#define PF_GT 16

extern "C" __global__ void __launch_bounds__(256)
pf_gdn_rec(const float* __restrict__ cv, const float* __restrict__ ab_a, const float* __restrict__ ab_b,
           const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias, float* __restrict__ S,
           float* __restrict__ o_out, int M) {
  __shared__ __align__(16) float sq[PF_GT][128], sk[PF_GT][128], sv[PF_GT][128], so[PF_GT][128];
  __shared__ float sdec[PF_GT], sbet[PF_GT];
  const int h = blockIdx.x, kh = h >> 1;
  const int t = threadIdx.x;
  const int vi = t >> 1, half = t & 1;
  float* Sh = S + (size_t)h * 16384;
  float srow[64];
#pragma unroll
  for (int kc = 0; kc < 16; ++kc) {
    const float4 s4 = *reinterpret_cast<const float4*>(Sh + (half * 16 + kc) * 512 + vi * 4);
    srow[kc * 4 + 0] = s4.x; srow[kc * 4 + 1] = s4.y; srow[kc * 4 + 2] = s4.z; srow[kc * 4 + 3] = s4.w;
  }
  const float alog = q4c_bf16(a_log, h), dtb = q4c_bf16(dt_bias, h);
  for (int m0 = 0; m0 < M; m0 += PF_GT) {
    const int tn = min(PF_GT, M - m0);
    __syncthreads();
    for (int idx = t; idx < tn * 128; idx += 256) {
      const int m = idx >> 7, d = idx & 127;
      const float* row = cv + (size_t)(m0 + m) * 8192;
      sq[m][d] = row[kh * 128 + d];
      sk[m][d] = row[2048 + kh * 128 + d];
      sv[m][d] = row[4096 + h * 128 + d];
    }
    if (t < tn) {
      const float a_v = ab_a[(size_t)(m0 + t) * 32 + h], b_v = ab_b[(size_t)(m0 + t) * 32 + h];
      const float sp_in = a_v + dtb;
      const float softplus = sp_in > 20.0f ? sp_in : log1pf(expf(sp_in));
      const float g = -expf(alog) * softplus;
      sdec[t] = expf(g);
      sbet[t] = q4c_sigmoid(b_v);
    }
    __syncthreads();
    for (int m = 0; m < tn; ++m) {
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
    for (int idx = t; idx < tn * 128; idx += 256) {
      const int m = idx >> 7, d = idx & 127;
      o_out[(size_t)(m0 + m) * 4096 + h * 128 + d] = so[m][d];
    }
  }
#pragma unroll
  for (int kc = 0; kc < 16; ++kc) {
    float4 n;
    n.x = srow[kc * 4 + 0]; n.y = srow[kc * 4 + 1]; n.z = srow[kc * 4 + 2]; n.w = srow[kc * 4 + 3];
    *reinterpret_cast<float4*>(Sh + (half * 16 + kc) * 512 + vi * 4) = n;
  }
}

// 게이트 RMSNorm × sigmoid(z). grid = (32, M), block = 128.
extern "C" __global__ void __launch_bounds__(128)
pf_gdn_gate(const float* __restrict__ o_in, const float* __restrict__ z, const uint16_t* __restrict__ norm_w,
            float* __restrict__ gated) {
  __shared__ float red[4];
  const int h = blockIdx.x, vi = threadIdx.x;
  const size_t i = (size_t)blockIdx.y * 4096 + h * 128 + vi;
  const float ov = o_in[i];
  const float ss = q4c_block_sum<128>(ov * ov, red);
  const float inv = 1.0f / sqrtf(ss / 128.0f + PF_EPS);
  gated[i] = ov * inv * q4c_bf16(norm_w, vi) * q4c_sigmoid(z[i]);
}

// ───────────────────────────── GDN 점화식 v2: v 차원 4분할 + 다음 타일 레지스터 선읽기 ─────────────────────────────
// 상태 열(v)은 서로 독립이므로 헤드당 블록 4개가 v 32열씩 맡는다(레인 8개 = k 128행을 16행씩 → shfl xor 1,2,4 리덕션).
// 다음 16토큰 타일의 q/k/v/ab를 현재 타일 계산 동안 레지스터로 미리 읽어 전역 지연을 숨긴다. 상태 레이아웃은 v1과 동일(S[k>>2][v][k&3]).
// grid = 128 (= 헤드 32 × v분할 4), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_gdn_rec2(const float* __restrict__ cv, const float* __restrict__ ab_a, const float* __restrict__ ab_b,
            const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias, float* __restrict__ S,
            float* __restrict__ o_out, int M) {
  __shared__ __align__(16) float sq[PF_GT][160], sk[PF_GT][160], sv[PF_GT][32], so[PF_GT][32];  // 16 float마다 4 패딩: 레인 8개 float4 읽기 충돌 없음
  __shared__ float sdec[PF_GT], sbet[PF_GT];
  const int h = blockIdx.x >> 2, vs = blockIdx.x & 3, kh = h >> 1;
  const int t = threadIdx.x, vl = t >> 3, part = t & 7, vi = vs * 32 + vl;
  float* Sh = S + (size_t)h * 16384;
  float srow[16];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const float4 s4 = *reinterpret_cast<const float4*>(Sh + (4 * part + c) * 512 + vi * 4);
    srow[c * 4 + 0] = s4.x; srow[c * 4 + 1] = s4.y; srow[c * 4 + 2] = s4.z; srow[c * 4 + 3] = s4.w;
  }
  const float alog = q4c_bf16(a_log, h), dtb = q4c_bf16(dt_bias, h);
  float rq[8], rk[8], rv[2], ra = 0.f, rb = 0.f;
  auto load_tile = [&](int m0) {
    const int tn = min(PF_GT, M - m0);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = t + 256 * i, m = idx >> 7, d = idx & 127;
      rq[i] = 0.f; rk[i] = 0.f;
      if (m < tn) {
        const float* row = cv + (size_t)(m0 + m) * 8192;
        rq[i] = row[kh * 128 + d];
        rk[i] = row[2048 + kh * 128 + d];
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = t + 256 * i, m = idx >> 5, d = idx & 31;
      rv[i] = (m < tn) ? cv[(size_t)(m0 + m) * 8192 + 4096 + h * 128 + vs * 32 + d] : 0.f;
    }
    if (t < tn) { ra = ab_a[(size_t)(m0 + t) * 32 + h]; rb = ab_b[(size_t)(m0 + t) * 32 + h]; }
  };
  load_tile(0);
  for (int m0 = 0; m0 < M; m0 += PF_GT) {
    const int tn = min(PF_GT, M - m0);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = t + 256 * i;
      sq[idx >> 7][(idx & 127) + (((idx & 127) >> 4) << 2)] = rq[i];
      sk[idx >> 7][(idx & 127) + (((idx & 127) >> 4) << 2)] = rk[i];
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = t + 256 * i;
      sv[idx >> 5][idx & 31] = rv[i];
    }
    if (t < tn) {
      const float sp_in = ra + dtb;
      const float softplus = sp_in > 20.0f ? sp_in : log1pf(expf(sp_in));
      sdec[t] = expf(-expf(alog) * softplus);
      sbet[t] = q4c_sigmoid(rb);
    }
    __syncthreads();
    if (m0 + PF_GT < M) load_tile(m0 + PF_GT);
    for (int m = 0; m < tn; ++m) {
      const float decay = sdec[m], beta = sbet[m];
#pragma unroll
      for (int i = 0; i < 16; ++i) srow[i] *= decay;
      float kv0 = 0.f, kv1 = 0.f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float4 k4 = *reinterpret_cast<const float4*>(&sk[m][(4 * part + c) * 4 + (part << 2)]);
        kv0 = fmaf(srow[c * 4 + 0], k4.x, kv0);
        kv1 = fmaf(srow[c * 4 + 1], k4.y, kv1);
        kv0 = fmaf(srow[c * 4 + 2], k4.z, kv0);
        kv1 = fmaf(srow[c * 4 + 3], k4.w, kv1);
      }
      float kv = kv0 + kv1;
      kv += __shfl_xor_sync(0xffffffffu, kv, 1);
      kv += __shfl_xor_sync(0xffffffffu, kv, 2);
      kv += __shfl_xor_sync(0xffffffffu, kv, 4);
      const float d = (sv[m][vl] - kv) * beta;
      float o0 = 0.f, o1 = 0.f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float4 k4 = *reinterpret_cast<const float4*>(&sk[m][(4 * part + c) * 4 + (part << 2)]);
        const float4 q4 = *reinterpret_cast<const float4*>(&sq[m][(4 * part + c) * 4 + (part << 2)]);
        float4 n;
        n.x = fmaf(d, k4.x, srow[c * 4 + 0]);
        n.y = fmaf(d, k4.y, srow[c * 4 + 1]);
        n.z = fmaf(d, k4.z, srow[c * 4 + 2]);
        n.w = fmaf(d, k4.w, srow[c * 4 + 3]);
        o0 = fmaf(n.x, q4.x, o0);
        o1 = fmaf(n.y, q4.y, o1);
        o0 = fmaf(n.z, q4.z, o0);
        o1 = fmaf(n.w, q4.w, o1);
        srow[c * 4 + 0] = n.x; srow[c * 4 + 1] = n.y; srow[c * 4 + 2] = n.z; srow[c * 4 + 3] = n.w;
      }
      float o = o0 + o1;
      o += __shfl_xor_sync(0xffffffffu, o, 1);
      o += __shfl_xor_sync(0xffffffffu, o, 2);
      o += __shfl_xor_sync(0xffffffffu, o, 4);
      if (part == 0) so[m][vl] = o;
    }
    __syncthreads();
    for (int idx = t; idx < tn * 32; idx += 256) {
      const int m = idx >> 5, d = idx & 31;
      o_out[(size_t)(m0 + m) * 4096 + h * 128 + vs * 32 + d] = so[m][d];
    }
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    float4 n;
    n.x = srow[c * 4 + 0]; n.y = srow[c * 4 + 1]; n.z = srow[c * 4 + 2]; n.w = srow[c * 4 + 3];
    *reinterpret_cast<float4*>(Sh + (4 * part + c) * 512 + vi * 4) = n;
  }
}

// ───────────────────────────── Phase 2B-4: GDN chunkwise(WY) 점화식 ─────────────────────────────
// 게이트 델타 규칙 S_t = α_t S_{t−1} + β_t (v_t − α_t S_{t−1} k_t) k_tᵀ, o_t = S_t q_t (S = [v][k])를 64토큰 서브청크로 푼다.
// 서브청크 안에서 g_t = Σ_{s≤t} log α_s, γ_t = e^{g_t}, A[t][s] = β_t e^{g_t−g_s} (k_t·k_s) (s<t):
//   Ũ = (I+A)⁻¹ diag(β) V,  W = (I+A)⁻¹ diag(βγ) K                       (K1 pf_gdn_wy, 헤드×서브청크 병렬)
//   U = Ũ − W S₀ᵀ,  O = diag(γ) Q S₀ᵀ + tril(e^{g_t−g_s} Q Kᵀ) U,  S_C = γ_C S₀ + Uᵀ diag(e^{g_C−g_t}) K   (K2 pf_gdn_chunk, 서브청크 순차)
// 스크래치: ut/wt [32][MS][128], aqk [32][nch][64 s][64 t](= Aqkᵀ, s>t는 0), gl [32][MS] (MS = 청크 용량 행).
#define PF_WC 64

__device__ __forceinline__ uint32_t pf_tf32(float x) {
  uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ void pf_mma_tf32(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// K1. grid = (32 헤드, ceil(M/64)), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_gdn_wy(const float* __restrict__ cv, const float* __restrict__ ab_a, const float* __restrict__ ab_b,
          const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias, float* __restrict__ ut,
          float* __restrict__ wt, float* __restrict__ aqk, float* __restrict__ gl, int M, int MS) {
  __shared__ __align__(16) float sK[PF_WC * 36], sQ[PF_WC * 36];
  __shared__ __align__(16) float sAT[PF_WC][68];  // Aᵀ: sAT[s][t] = A[t][s]
  __shared__ float sg[PF_WC], sb[PF_WC];
  const int h = blockIdx.x, c = blockIdx.y, kh = h >> 1, tid = threadIdx.x;
  const int m0 = c * PF_WC, tn = min(PF_WC, M - m0);
  if (tid < PF_WC) {
    float lg = 0.f, bt = 0.f;
    if (tid < tn) {
      const float alog = q4c_bf16(a_log, h), dtb = q4c_bf16(dt_bias, h);
      const float sp_in = ab_a[(size_t)(m0 + tid) * 32 + h] + dtb;
      const float softplus = sp_in > 20.0f ? sp_in : log1pf(expf(sp_in));
      lg = -expf(alog) * softplus;
      bt = q4c_sigmoid(ab_b[(size_t)(m0 + tid) * 32 + h]);
    }
    sg[tid] = lg;
    sb[tid] = bt;
  }
  __syncthreads();
  if (tid == 0) {
    float a = 0.f;
    for (int i = 0; i < PF_WC; ++i) { a += sg[i]; sg[i] = a; }
  }
  // KKᵀ[t][s] = K_t·K_s 와 QKᵀ[t][s] = Q_t·K_s 를 TF32 텐서코어로(워프 w: 행 타일 w&3 × s 타일 4개(w>>2), k 32 조각 4개).
  const int lane = tid & 31, warp = tid >> 5, mg = lane >> 2, mt4 = lane & 3, mtile = warp & 3, nhalf = warp >> 2;
  float kk[4][4], kq[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) { kk[i][j] = 0.f; kq[i][j] = 0.f; }
  for (int ks = 0; ks < 4; ++ks) {
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = tid + 256 * i, r = idx >> 5, kc = idx & 31;
      float kv = 0.f, qv = 0.f;
      if (r < tn) {
        const float* row = cv + (size_t)(m0 + r) * 8192 + kh * 128 + ks * 32 + kc;
        qv = row[0];
        kv = row[2048];
      }
      sK[r * 36 + kc] = __uint_as_float(pf_tf32(kv));
      sQ[r * 36 + kc] = __uint_as_float(pf_tf32(qv));
    }
    __syncthreads();
#pragma unroll
    for (int k8 = 0; k8 < 4; ++k8) {
      const int kc = k8 * 8 + mt4, r0 = 16 * mtile + mg;
      const uint32_t k0 = __float_as_uint(sK[r0 * 36 + kc]), k1 = __float_as_uint(sK[(r0 + 8) * 36 + kc]);
      const uint32_t k2 = __float_as_uint(sK[r0 * 36 + kc + 4]), k3 = __float_as_uint(sK[(r0 + 8) * 36 + kc + 4]);
      const uint32_t q0 = __float_as_uint(sQ[r0 * 36 + kc]), q1 = __float_as_uint(sQ[(r0 + 8) * 36 + kc]);
      const uint32_t q2 = __float_as_uint(sQ[r0 * 36 + kc + 4]), q3 = __float_as_uint(sQ[(r0 + 8) * 36 + kc + 4]);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int sr = (nhalf * 4 + nt) * 8 + mg;
        const uint32_t b0 = __float_as_uint(sK[sr * 36 + kc]), b1 = __float_as_uint(sK[sr * 36 + kc + 4]);
        pf_mma_tf32(kk[nt], k0, k1, k2, k3, b0, b1);
        pf_mma_tf32(kq[nt], q0, q1, q2, q3, b0, b1);
      }
    }
  }
  float* aq = aqk + ((size_t)h * gridDim.y + c) * (PF_WC * PF_WC);
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int tr = 16 * mtile + mg + 8 * rr, sc = (nhalf * 4 + nt) * 8 + 2 * mt4;
      float2 ao;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int sj = sc + e;
        // A[t=tr][s=sj] (s<t) → sAT[s][t];  Aqk[t][s] (s≤t)
        sAT[sj][tr] = (sj < tr) ? sb[tr] * expf(sg[tr] - sg[sj]) * kk[nt][2 * rr + e] : 0.f;
        (e == 0 ? ao.x : ao.y) = (sj <= tr) ? expf(sg[tr] - sg[sj]) * kq[nt][2 * rr + e] : 0.f;
      }
      *reinterpret_cast<float2*>(aq + tr * PF_WC + sc) = ao;
    }
  }
  __syncthreads();
  // 전진 대입: 스레드 = 우변 열 1개(0..127 Ũ, 128..255 W). x는 레지스터(완전 언롤).
  const int j = tid & 127;
  const bool isw = tid >= 128;
  float x[PF_WC];
#pragma unroll
  for (int t = 0; t < PF_WC; ++t) {
    float v = 0.f;
    if (t < tn) {
      const float* row = cv + (size_t)(m0 + t) * 8192;
      v = isw ? sb[t] * expf(sg[t]) * row[2048 + kh * 128 + j] : sb[t] * row[4096 + h * 128 + j];
    }
    x[t] = v;
  }
  // 열 방향(right-looking): x[s] 확정 후 x[t>s] −= A[t][s]·x[s] — t끼리 독립이라 FMA 사슬 지연이 겹친다.
#pragma unroll
  for (int s = 0; s < PF_WC - 1; ++s) {
    const float xs = x[s];
#pragma unroll
    for (int t4 = (s + 1) & ~3; t4 < PF_WC; t4 += 4) {
      const float4 av = *reinterpret_cast<const float4*>(&sAT[s][t4]);
      if (t4 + 0 > s) x[t4 + 0] = fmaf(-av.x, xs, x[t4 + 0]);
      if (t4 + 1 > s) x[t4 + 1] = fmaf(-av.y, xs, x[t4 + 1]);
      if (t4 + 2 > s) x[t4 + 2] = fmaf(-av.z, xs, x[t4 + 2]);
      if (t4 + 3 > s) x[t4 + 3] = fmaf(-av.w, xs, x[t4 + 3]);
    }
  }
  float* dst = (isw ? wt : ut) + ((size_t)h * MS + m0) * 128 + j;
#pragma unroll
  for (int t = 0; t < PF_WC; ++t)
    if (t < tn) dst[(size_t)t * 128] = x[t];
  if (tid < tn) gl[(size_t)h * MS + m0 + tid] = sg[tid];
}

// K2(TF32 텐서코어). 블록 = (헤드 h, v 32열 조각 vs), 워프 8개. 서브청크마다 상태 S[v][k](32×128)를 워프별 f32 누산 레지스터에 두고
//   AB : [W;Q·e^g](128행) · Sᵀ  → 워프 w = 행 타일 w(16행) × v 타일 4개 × k 16스텝(m16n8k8 tf32). w<4: U = Ũ − (W Sᵀ) → sUT[v][t], w≥4: O 누산 시작.
//   C  : O += Aqk(t,s) · U (워프 4-7, s ≤ 타일 끝까지 인과 스텝만)
//   D  : S = e^{g_C} S + Uᵀ · (K·e^{g_C−g_t})  (전 워프, 워프 w = k 열 16개 × v 타일 2개 × t 8스텝)
// 피연산자는 smem에 쓰는 시점에 cvt.rna.tf32로 반올림(mma는 하위 13비트 무시). S 원본은 f32 레지스터라 반올림 오차가 누적되지 않는다.
// smem 배치(전부 k-연속 + 행 stride ≡ 4/8 mod 32 → 프래그먼트 LDS 무충돌): sS[v][132], sX[128][36] | Aqk[64][68] | K[32][136], sUT[v][68].
__device__ __forceinline__ float4 pf_tf32x4(float4 v, float sc) {
  float4 r;
  r.x = __uint_as_float(pf_tf32(v.x * sc));
  r.y = __uint_as_float(pf_tf32(v.y * sc));
  r.z = __uint_as_float(pf_tf32(v.z * sc));
  r.w = __uint_as_float(pf_tf32(v.w * sc));
  return r;
}

extern "C" __global__ void __launch_bounds__(256)
pf_gdn_chunk(const float* __restrict__ cv, const float* __restrict__ ut, const float* __restrict__ wt,
             const float* __restrict__ aqk, const float* __restrict__ gl, float* __restrict__ S,
             float* __restrict__ o_out, int M, int MS) {
  __shared__ __align__(16) float sS[32 * 132];
  __shared__ __align__(16) float sX[128 * 36];
  __shared__ __align__(16) float sUT[32 * 68];
  __shared__ float sg[PF_WC];
  const int h = blockIdx.x >> 2, vs = blockIdx.x & 3, kh = h >> 1, tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  float* Sh = S + (size_t)h * 16384;
  // 상태 레지스터: S[mt][nt2][4] = (v = mt·16 + g(+8), k = 16·warp + nt2·8 + 2t(+1))
  float sr[2][2][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int n2 = 0; n2 < 2; ++n2) {
      const int k = 16 * warp + n2 * 8 + 2 * t;
      const int va = vs * 32 + mt * 16 + g, vb = va + 8;
      const float2 x0 = *reinterpret_cast<const float2*>(Sh + (k >> 2) * 512 + va * 4 + (k & 3));
      const float2 x1 = *reinterpret_cast<const float2*>(Sh + (k >> 2) * 512 + vb * 4 + (k & 3));
      sr[mt][n2][0] = x0.x; sr[mt][n2][1] = x0.y; sr[mt][n2][2] = x1.x; sr[mt][n2][3] = x1.y;
    }
  auto write_sS = [&]() {
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int n2 = 0; n2 < 2; ++n2) {
        const int k = 16 * warp + n2 * 8 + 2 * t, va = mt * 16 + g;
        *reinterpret_cast<float2*>(&sS[va * 132 + k]) = make_float2(__uint_as_float(pf_tf32(sr[mt][n2][0])), __uint_as_float(pf_tf32(sr[mt][n2][1])));
        *reinterpret_cast<float2*>(&sS[(va + 8) * 132 + k]) = make_float2(__uint_as_float(pf_tf32(sr[mt][n2][2])), __uint_as_float(pf_tf32(sr[mt][n2][3])));
      }
  };
  write_sS();
  const int nch = (M + PF_WC - 1) / PF_WC;
  const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 pre[4];
  float2 uu[2][4];
  float gpre = 0.f;
  auto fetch = [&](int c, int j) {
    const int m0 = c * PF_WC, tn = min(PF_WC, M - m0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + 256 * i;
      if (j < 4) {
        const int r = idx >> 3, k4 = idx & 7;
        if (r < PF_WC) pre[i] = r < tn ? *reinterpret_cast<const float4*>(wt + ((size_t)h * MS + m0 + r) * 128 + j * 32 + k4 * 4) : z4;
        else pre[i] = (r - PF_WC) < tn ? *reinterpret_cast<const float4*>(cv + (size_t)(m0 + r - PF_WC) * 8192 + kh * 128 + j * 32 + k4 * 4) : z4;
      } else if (j == 4) {
        pre[i] = reinterpret_cast<const float4*>(aqk + ((size_t)h * nch + c) * (PF_WC * PF_WC))[idx];
      } else {
        const int r = idx >> 5, k4 = idx & 31, tt = (j - 5) * 32 + r;
        pre[i] = tt < tn ? *reinterpret_cast<const float4*>(cv + (size_t)(m0 + tt) * 8192 + 2048 + kh * 128 + k4 * 4) : z4;
      }
    }
    if (j == 0) {
      if (warp < 4) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr)
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int tr = 16 * warp + g + 8 * rr;
            uu[rr][nt] = tr < tn ? *reinterpret_cast<const float2*>(ut + ((size_t)h * MS + m0 + tr) * 128 + vs * 32 + nt * 8 + 2 * t) : make_float2(0.f, 0.f);
          }
      }
      gpre = tid < tn ? gl[(size_t)h * MS + m0 + tid] : 0.f;
    }
  };
  auto stash = [&](int j, int tn) {
    const float gC = sg[tn - 1];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + 256 * i;
      if (j < 4) {
        const int r = idx >> 3, k4 = idx & 7;
        const float sc = r >= PF_WC ? expf(sg[r - PF_WC]) : 1.f;
        *reinterpret_cast<float4*>(&sX[r * 36 + k4 * 4]) = pf_tf32x4(pre[i], sc);
      } else if (j == 4) {
        *reinterpret_cast<float4*>(&sX[(idx >> 4) * 68 + (idx & 15) * 4]) = pf_tf32x4(pre[i], 1.f);
      } else {
        const int r = idx >> 5, k4 = idx & 31, tt = (j - 5) * 32 + r;
        const float sc = tt < tn ? expf(gC - sg[tt]) : 0.f;
        *reinterpret_cast<float4*>(&sX[r * 136 + k4 * 4]) = pf_tf32x4(pre[i], sc);
      }
    }
  };
  fetch(0, 0);
  for (int c = 0; c < nch; ++c) {
    const int m0 = c * PF_WC, tn = min(PF_WC, M - m0);
    __syncthreads();
    if (tid < PF_WC) sg[tid] = gpre;
    __syncthreads();
    // ── AB
    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f; }
    for (int ks = 0; ks < 4; ++ks) {
      if (ks > 0) __syncthreads();
      stash(ks, tn);
      __syncthreads();
      fetch(c, ks + 1);
#pragma unroll
      for (int k8 = 0; k8 < 4; ++k8) {
        const int kk = k8 * 8;
        const uint32_t a0 = __float_as_uint(sX[(16 * warp + g) * 36 + kk + t]), a1 = __float_as_uint(sX[(16 * warp + g + 8) * 36 + kk + t]);
        const uint32_t a2 = __float_as_uint(sX[(16 * warp + g) * 36 + kk + t + 4]), a3 = __float_as_uint(sX[(16 * warp + g + 8) * 36 + kk + t + 4]);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float* bp = &sS[(nt * 8 + g) * 132 + ks * 32 + kk + t];
          pf_mma_tf32(acc[nt], a0, a1, a2, a3, __float_as_uint(bp[0]), __float_as_uint(bp[4]));
        }
      }
    }
    if (warp < 4) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int v = nt * 8 + 2 * t, tr = 16 * warp + g;
        sUT[v * 68 + tr] = __uint_as_float(pf_tf32(uu[0][nt].x - acc[nt][0]));
        sUT[(v + 1) * 68 + tr] = __uint_as_float(pf_tf32(uu[0][nt].y - acc[nt][1]));
        sUT[v * 68 + tr + 8] = __uint_as_float(pf_tf32(uu[1][nt].x - acc[nt][2]));
        sUT[(v + 1) * 68 + tr + 8] = __uint_as_float(pf_tf32(uu[1][nt].y - acc[nt][3]));
      }
    }
    __syncthreads();
    // ── C: O += Aqk·U (warp 4..7: 행 타일 mt = warp−4)
    stash(4, tn);
    __syncthreads();
    fetch(c, 5);
    if (warp >= 4) {
      const int mt = warp - 4;
      for (int s8 = 0; s8 < 2 * mt + 2; ++s8) {
        const int s0 = s8 * 8;
        const uint32_t a0 = __float_as_uint(sX[(16 * mt + g) * 68 + s0 + t]), a1 = __float_as_uint(sX[(16 * mt + g + 8) * 68 + s0 + t]);
        const uint32_t a2 = __float_as_uint(sX[(16 * mt + g) * 68 + s0 + t + 4]), a3 = __float_as_uint(sX[(16 * mt + g + 8) * 68 + s0 + t + 4]);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float* bp = &sUT[(nt * 8 + g) * 68 + s0 + t];
          pf_mma_tf32(acc[nt], a0, a1, a2, a3, __float_as_uint(bp[0]), __float_as_uint(bp[4]));
        }
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int tr = 16 * mt + g, v = nt * 8 + 2 * t;
        if (tr < tn) *reinterpret_cast<float2*>(o_out + (size_t)(m0 + tr) * 4096 + h * 128 + vs * 32 + v) = make_float2(acc[nt][0], acc[nt][1]);
        if (tr + 8 < tn) *reinterpret_cast<float2*>(o_out + (size_t)(m0 + tr + 8) * 4096 + h * 128 + vs * 32 + v) = make_float2(acc[nt][2], acc[nt][3]);
      }
    }
    __syncthreads();
    // ── D: S = e^{g_C} S + Uᵀ (K e^{g_C−g_t})
    const float eg = expf(sg[tn - 1]);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int n2 = 0; n2 < 2; ++n2)
#pragma unroll
        for (int e = 0; e < 4; ++e) sr[mt][n2][e] *= eg;
    for (int ts = 0; ts < 2; ++ts) {
      if (ts > 0) __syncthreads();
      stash(5 + ts, tn);
      __syncthreads();
      if (ts == 0) fetch(c, 6);
      else if (c + 1 < nch) fetch(c + 1, 0);
#pragma unroll
      for (int k8 = 0; k8 < 4; ++k8) {
        const int t0 = ts * 32 + k8 * 8;
        uint32_t b0[2], b1[2];
#pragma unroll
        for (int n2 = 0; n2 < 2; ++n2) {
          b0[n2] = __float_as_uint(sX[(k8 * 8 + t) * 136 + 16 * warp + n2 * 8 + g]);
          b1[n2] = __float_as_uint(sX[(k8 * 8 + t + 4) * 136 + 16 * warp + n2 * 8 + g]);
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          const uint32_t a0 = __float_as_uint(sUT[(mt * 16 + g) * 68 + t0 + t]), a1 = __float_as_uint(sUT[(mt * 16 + g + 8) * 68 + t0 + t]);
          const uint32_t a2 = __float_as_uint(sUT[(mt * 16 + g) * 68 + t0 + t + 4]), a3 = __float_as_uint(sUT[(mt * 16 + g + 8) * 68 + t0 + t + 4]);
#pragma unroll
          for (int n2 = 0; n2 < 2; ++n2) pf_mma_tf32(sr[mt][n2], a0, a1, a2, a3, b0[n2], b1[n2]);
        }
      }
    }
    write_sS();
  }
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int n2 = 0; n2 < 2; ++n2) {
      const int k = 16 * warp + n2 * 8 + 2 * t;
      const int va = vs * 32 + mt * 16 + g, vb = va + 8;
      *reinterpret_cast<float2*>(Sh + (k >> 2) * 512 + va * 4 + (k & 3)) = make_float2(sr[mt][n2][0], sr[mt][n2][1]);
      *reinterpret_cast<float2*>(Sh + (k >> 2) * 512 + vb * 4 + (k & 3)) = make_float2(sr[mt][n2][2], sr[mt][n2][3]);
    }
}

// ───────────────────────────── Q2 Step 2C-2: GDN WY/Chunk FP16 텐서코어(mma.m16n8k16, S 원본 FP32 유지) ─────────────────────────────
// sm_86에서 FP16 TC(142 TFLOPS, k=16)는 TF32 TC(71 TFLOPS, k=8)의 2배 처리량 + SMEM 절반.
// 상태 S 원본은 FP32 레지스터(sr[2][2][4])에 그대로 유지해 청크 간 누적 오차를 차단한다.
__device__ __forceinline__ uint2 pf_f4_to_h2x2(float4 v, float sc) {
  const __half2 h0 = __floats2half2_rn(v.x * sc, v.y * sc);
  const __half2 h1 = __floats2half2_rn(v.z * sc, v.w * sc);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

// K1 FP16: KKᵀ·QKᵀ를 mma.m16n8k16(FP16, FP32 누산)으로 2배 가속, 전진 대입은 FP32 유지. grid = (32, ceil(M/64)), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_gdn_wy_f16(const float* __restrict__ cv, const float* __restrict__ ab_a, const float* __restrict__ ab_b,
              const uint16_t* __restrict__ a_log, const uint16_t* __restrict__ dt_bias, float* __restrict__ ut,
              float* __restrict__ wt, float* __restrict__ aqk, float* __restrict__ gl, int M, int MS) {
  __shared__ __align__(16) uint16_t sK[PF_WC * 72], sQ[PF_WC * 72];
  __shared__ __align__(16) float sAT[PF_WC][68];
  __shared__ float sg[PF_WC], sb[PF_WC];
  const int h = blockIdx.x, c = blockIdx.y, kh = h >> 1, tid = threadIdx.x;
  const int m0 = c * PF_WC, tn = min(PF_WC, M - m0);
  if (tid < PF_WC) {
    float lg = 0.f, bt = 0.f;
    if (tid < tn) {
      const float alog = q4c_bf16(a_log, h), dtb = q4c_bf16(dt_bias, h);
      const float sp_in = ab_a[(size_t)(m0 + tid) * 32 + h] + dtb;
      const float softplus = sp_in > 20.0f ? sp_in : log1pf(expf(sp_in));
      lg = -expf(alog) * softplus;
      bt = q4c_sigmoid(ab_b[(size_t)(m0 + tid) * 32 + h]);
    }
    sg[tid] = lg;
    sb[tid] = bt;
  }
  __syncthreads();
  if (tid == 0) {
    float a = 0.f;
    for (int i = 0; i < PF_WC; ++i) { a += sg[i]; sg[i] = a; }
  }
  const int lane = tid & 31, warp = tid >> 5, mg = lane >> 2, mt4 = lane & 3, mtile = warp & 3, nhalf = warp >> 2;
  float kk[4][4], kq[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) { kk[i][j] = 0.f; kq[i][j] = 0.f; }
  const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int ks = 0; ks < 2; ++ks) {
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + 256 * i, r = idx >> 4, c4 = idx & 15;
      float4 qv = z4, kv = z4;
      if (r < tn) {
        const float* row = cv + (size_t)(m0 + r) * 8192 + kh * 128 + ks * 64 + c4 * 4;
        qv = *reinterpret_cast<const float4*>(row);
        kv = *reinterpret_cast<const float4*>(row + 2048);
      }
      *reinterpret_cast<uint2*>(&sQ[r * 72 + c4 * 4]) = pf_f4_to_h2x2(qv, 1.f);
      *reinterpret_cast<uint2*>(&sK[r * 72 + c4 * 4]) = pf_f4_to_h2x2(kv, 1.f);
    }
    __syncthreads();
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      const int kc = k16 * 16 + 4 * mt4, r0 = 16 * mtile + mg;
      const uint2 ka = *reinterpret_cast<const uint2*>(&sK[r0 * 72 + kc]);
      const uint2 kb = *reinterpret_cast<const uint2*>(&sK[(r0 + 8) * 72 + kc]);
      const uint2 qa = *reinterpret_cast<const uint2*>(&sQ[r0 * 72 + kc]);
      const uint2 qb = *reinterpret_cast<const uint2*>(&sQ[(r0 + 8) * 72 + kc]);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int sr = (nhalf * 4 + nt) * 8 + mg;
        const uint2 bk = *reinterpret_cast<const uint2*>(&sK[sr * 72 + kc]);
        pf_mma16(kk[nt], ka.x, kb.x, ka.y, kb.y, bk.x, bk.y);
        pf_mma16(kq[nt], qa.x, qb.x, qa.y, qb.y, bk.x, bk.y);
      }
    }
  }
  float* aq = aqk + ((size_t)h * gridDim.y + c) * (PF_WC * PF_WC);
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int tr = 16 * mtile + mg + 8 * rr, sc = (nhalf * 4 + nt) * 8 + 2 * mt4;
      float2 ao;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int sj = sc + e;
        sAT[sj][tr] = (sj < tr) ? sb[tr] * expf(sg[tr] - sg[sj]) * kk[nt][2 * rr + e] : 0.f;
        (e == 0 ? ao.x : ao.y) = (sj <= tr) ? expf(sg[tr] - sg[sj]) * kq[nt][2 * rr + e] : 0.f;
      }
      *reinterpret_cast<float2*>(aq + tr * PF_WC + sc) = ao;
    }
  }
  __syncthreads();
  const int j = tid & 127;
  const bool isw = tid >= 128;
  float x[PF_WC];
#pragma unroll
  for (int t = 0; t < PF_WC; ++t) {
    float v = 0.f;
    if (t < tn) {
      const float* row = cv + (size_t)(m0 + t) * 8192;
      v = isw ? sb[t] * expf(sg[t]) * row[2048 + kh * 128 + j] : sb[t] * row[4096 + h * 128 + j];
    }
    x[t] = v;
  }
#pragma unroll
  for (int s = 0; s < PF_WC - 1; ++s) {
    const float xs = x[s];
#pragma unroll
    for (int t4 = (s + 1) & ~3; t4 < PF_WC; t4 += 4) {
      const float4 av = *reinterpret_cast<const float4*>(&sAT[s][t4]);
      if (t4 + 0 > s) x[t4 + 0] = fmaf(-av.x, xs, x[t4 + 0]);
      if (t4 + 1 > s) x[t4 + 1] = fmaf(-av.y, xs, x[t4 + 1]);
      if (t4 + 2 > s) x[t4 + 2] = fmaf(-av.z, xs, x[t4 + 2]);
      if (t4 + 3 > s) x[t4 + 3] = fmaf(-av.w, xs, x[t4 + 3]);
    }
  }
  float* dst = (isw ? wt : ut) + ((size_t)h * MS + m0) * 128 + j;
#pragma unroll
  for (int t = 0; t < PF_WC; ++t)
    if (t < tn) dst[(size_t)t * 128] = x[t];
  if (tid < tn) gl[(size_t)h * MS + m0 + tid] = sg[tid];
}

// K2 FP16 + 소프트웨어 프리페치 파이프라인: AB·C·D 모두 mma.m16n8k16(FP16, FP32 누산), S 원본 sr[2][2][4]는 FP32 레지스터 유지.
// 현재 슬라이스 mma 동안 다음 슬라이스 글로벌 메모리를 pre[4]로 선읽기해 DRAM 지연을 은폐한다. SMEM 27 KB. grid = 128, block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_gdn_chunk_f16(const float* __restrict__ cv, const float* __restrict__ ut, const float* __restrict__ wt,
                 const float* __restrict__ aqk, const float* __restrict__ gl, float* __restrict__ S,
                 float* __restrict__ o_out, int M, int MS) {
  __shared__ __align__(16) uint16_t sS[32 * 136];
  __shared__ __align__(16) uint16_t sX[128 * 72];  // AB: [128][36]×2(또는 40), C: [64][72], D: Kᵀ[128][72]
  __shared__ __align__(16) uint16_t sUT[32 * 72];
  __shared__ float sg[PF_WC];
  const int h = blockIdx.x >> 2, vs = blockIdx.x & 3, kh = h >> 1, tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  float* Sh = S + (size_t)h * 16384;
  float sr[2][2][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int n2 = 0; n2 < 2; ++n2) {
      const int k = 16 * warp + n2 * 8 + 2 * t;
      const int va = vs * 32 + mt * 16 + g, vb = va + 8;
      const float2 x0 = *reinterpret_cast<const float2*>(Sh + (k >> 2) * 512 + va * 4 + (k & 3));
      const float2 x1 = *reinterpret_cast<const float2*>(Sh + (k >> 2) * 512 + vb * 4 + (k & 3));
      sr[mt][n2][0] = x0.x; sr[mt][n2][1] = x0.y; sr[mt][n2][2] = x1.x; sr[mt][n2][3] = x1.y;
    }
  auto write_sS = [&]() {
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int n2 = 0; n2 < 2; ++n2) {
        const int k = 16 * warp + n2 * 8 + 2 * t, va = mt * 16 + g;
        const __half2 h0 = __floats2half2_rn(sr[mt][n2][0], sr[mt][n2][1]);
        const __half2 h1 = __floats2half2_rn(sr[mt][n2][2], sr[mt][n2][3]);
        *reinterpret_cast<uint32_t*>(&sS[va * 136 + k]) = *reinterpret_cast<const uint32_t*>(&h0);
        *reinterpret_cast<uint32_t*>(&sS[(va + 8) * 136 + k]) = *reinterpret_cast<const uint32_t*>(&h1);
      }
  };
  write_sS();
  const int nch = (M + PF_WC - 1) / PF_WC;
  const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 pre[4];
  float2 uu[2][4];
  float gpre = 0.f;
  // j = 0..3: AB k-슬라이스(32차원씩 4회), j = 4: Aqk(64×64), j = 5..6: K(32토큰씩 2회)
  auto fetch = [&](int c, int j) {
    const int m0 = c * PF_WC, tn = min(PF_WC, M - m0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + 256 * i;
      if (j < 4) {
        const int r = idx >> 3, k4 = idx & 7;
        if (r < PF_WC) pre[i] = r < tn ? *reinterpret_cast<const float4*>(wt + ((size_t)h * MS + m0 + r) * 128 + j * 32 + k4 * 4) : z4;
        else pre[i] = (r - PF_WC) < tn ? *reinterpret_cast<const float4*>(cv + (size_t)(m0 + r - PF_WC) * 8192 + kh * 128 + j * 32 + k4 * 4) : z4;
      } else if (j == 4) {
        pre[i] = reinterpret_cast<const float4*>(aqk + ((size_t)h * nch + c) * (PF_WC * PF_WC))[idx];
      } else {
        const int r = idx >> 5, k4 = idx & 31, tt = (j - 5) * 32 + r;
        pre[i] = tt < tn ? *reinterpret_cast<const float4*>(cv + (size_t)(m0 + tt) * 8192 + 2048 + kh * 128 + k4 * 4) : z4;
      }
    }
    if (j == 0) {
      if (warp < 4) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr)
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int tr = 16 * warp + g + 8 * rr;
            uu[rr][nt] = tr < tn ? *reinterpret_cast<const float2*>(ut + ((size_t)h * MS + m0 + tr) * 128 + vs * 32 + nt * 8 + 2 * t) : make_float2(0.f, 0.f);
          }
      }
      gpre = tid < tn ? gl[(size_t)h * MS + m0 + tid] : 0.f;
    }
  };
  auto stash = [&](int j, int tn) {
    const float gC = sg[tn - 1];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + 256 * i;
      if (j < 4) {
        const int r = idx >> 3, k4 = idx & 7;
        const float sc = r >= PF_WC ? expf(sg[r - PF_WC]) : 1.f;
        *reinterpret_cast<uint2*>(&sX[r * 40 + k4 * 4]) = pf_f4_to_h2x2(pre[i], sc);
      } else if (j == 4) {
        *reinterpret_cast<uint2*>(&sX[(idx >> 4) * 72 + (idx & 15) * 4]) = pf_f4_to_h2x2(pre[i], 1.f);
      } else {
        const int r = idx >> 5, k4 = idx & 31, tt = (j - 5) * 32 + r;
        const float sc = tt < tn ? expf(gC - sg[tt]) : 0.f;
        const __half h0 = __float2half_rn(pre[i].x * sc), h1 = __float2half_rn(pre[i].y * sc);
        const __half h2 = __float2half_rn(pre[i].z * sc), h3 = __float2half_rn(pre[i].w * sc);
        sX[(k4 * 4 + 0) * 40 + r] = *reinterpret_cast<const uint16_t*>(&h0);
        sX[(k4 * 4 + 1) * 40 + r] = *reinterpret_cast<const uint16_t*>(&h1);
        sX[(k4 * 4 + 2) * 40 + r] = *reinterpret_cast<const uint16_t*>(&h2);
        sX[(k4 * 4 + 3) * 40 + r] = *reinterpret_cast<const uint16_t*>(&h3);
      }
    }
  };
  fetch(0, 0);
  for (int c = 0; c < nch; ++c) {
    const int m0 = c * PF_WC, tn = min(PF_WC, M - m0);
    __syncthreads();
    if (tid < PF_WC) sg[tid] = gpre;
    __syncthreads();
    // ── AB: 32차원씩 4슬라이스(각 2스텝 mma16) + 프리페치
    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f; }
    for (int ks = 0; ks < 4; ++ks) {
      if (ks > 0) __syncthreads();
      stash(ks, tn);
      __syncthreads();
      fetch(c, ks + 1);
#pragma unroll
      for (int k16 = 0; k16 < 2; ++k16) {
        const int kc = k16 * 16 + 4 * t;
        const uint2 a02 = *reinterpret_cast<const uint2*>(&sX[(16 * warp + g) * 40 + kc]);
        const uint2 a13 = *reinterpret_cast<const uint2*>(&sX[(16 * warp + g + 8) * 40 + kc]);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const uint2 b01 = *reinterpret_cast<const uint2*>(&sS[(nt * 8 + g) * 136 + ks * 32 + kc]);
          pf_mma16(acc[nt], a02.x, a13.x, a02.y, a13.y, b01.x, b01.y);
        }
      }
    }
    if (warp < 4) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int v = nt * 8 + 2 * t, tr = 16 * warp + g;
        const __half u0 = __float2half_rn(uu[0][nt].x - acc[nt][0]);
        const __half u1 = __float2half_rn(uu[0][nt].y - acc[nt][1]);
        const __half u2 = __float2half_rn(uu[1][nt].x - acc[nt][2]);
        const __half u3 = __float2half_rn(uu[1][nt].y - acc[nt][3]);
        sUT[v * 72 + tr] = *reinterpret_cast<const uint16_t*>(&u0);
        sUT[(v + 1) * 72 + tr] = *reinterpret_cast<const uint16_t*>(&u1);
        sUT[v * 72 + tr + 8] = *reinterpret_cast<const uint16_t*>(&u2);
        sUT[(v + 1) * 72 + tr + 8] = *reinterpret_cast<const uint16_t*>(&u3);
      }
    }
    __syncthreads();
    // ── C: O += Aqk · U (warp 4..7) + K 전반(j=5) 프리페치
    stash(4, tn);
    __syncthreads();
    fetch(c, 5);
    if (warp >= 4) {
      const int mt = warp - 4;
      for (int s16 = 0; s16 <= mt; ++s16) {
        const int sc = s16 * 16 + 4 * t;
        const uint2 a02 = *reinterpret_cast<const uint2*>(&sX[(16 * mt + g) * 72 + sc]);
        const uint2 a13 = *reinterpret_cast<const uint2*>(&sX[(16 * mt + g + 8) * 72 + sc]);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const uint2 b01 = *reinterpret_cast<const uint2*>(&sUT[(nt * 8 + g) * 72 + sc]);
          pf_mma16(acc[nt], a02.x, a13.x, a02.y, a13.y, b01.x, b01.y);
        }
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int tr = 16 * mt + g, v = vs * 32 + nt * 8 + 2 * t;
        if (tr < tn) *reinterpret_cast<float2*>(o_out + (size_t)(m0 + tr) * 4096 + h * 128 + v) = make_float2(acc[nt][0], acc[nt][1]);
        if (tr + 8 < tn) *reinterpret_cast<float2*>(o_out + (size_t)(m0 + tr + 8) * 4096 + h * 128 + v) = make_float2(acc[nt][2], acc[nt][3]);
      }
    }
    // ── D: 32토큰씩 2슬라이스(각 2스텝 mma16) + 다음 슬라이스/다음 청크 프리페치
    const float gC = sg[tn - 1];
    const float eg = expf(gC);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int n2 = 0; n2 < 2; ++n2)
#pragma unroll
        for (int e = 0; e < 4; ++e) sr[mt][n2][e] *= eg;
    for (int ts = 0; ts < 2; ++ts) {
      __syncthreads();
      stash(5 + ts, tn);
      __syncthreads();
      if (ts == 0) fetch(c, 6);
      else if (c + 1 < nch) fetch(c + 1, 0);
#pragma unroll
      for (int k16 = 0; k16 < 2; ++k16) {
        const int lc = k16 * 16 + 4 * t;
        const int tc = ts * 32 + lc;
        uint2 b01[2];
#pragma unroll
        for (int n2 = 0; n2 < 2; ++n2) b01[n2] = *reinterpret_cast<const uint2*>(&sX[(16 * warp + n2 * 8 + g) * 40 + lc]);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          const uint2 a02 = *reinterpret_cast<const uint2*>(&sUT[(mt * 16 + g) * 72 + tc]);
          const uint2 a13 = *reinterpret_cast<const uint2*>(&sUT[(mt * 16 + g + 8) * 72 + tc]);
#pragma unroll
          for (int n2 = 0; n2 < 2; ++n2) pf_mma16(sr[mt][n2], a02.x, a13.x, a02.y, a13.y, b01[n2].x, b01[n2].y);
        }
      }
    }
    write_sS();
  }
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int n2 = 0; n2 < 2; ++n2) {
      const int k = 16 * warp + n2 * 8 + 2 * t;
      const int va = vs * 32 + mt * 16 + g, vb = va + 8;
      *reinterpret_cast<float2*>(Sh + (k >> 2) * 512 + va * 4 + (k & 3)) = make_float2(sr[mt][n2][0], sr[mt][n2][1]);
      *reinterpret_cast<float2*>(Sh + (k >> 2) * 512 + vb * 4 + (k & 3)) = make_float2(sr[mt][n2][2], sr[mt][n2][3]);
    }
}

// 6) pf_gdn_conv_norm: pf_gdn_conv + pf_gdn_norm 단일 융합(cvb 64MB 읽기+쓰기 왕복 및 30회 런치 제거).
//    blockIdx.y < 16(Q/K)은 블록 256스레드가 128차원 헤드 2개를 정확히 커버해 conv 직후 즉시 L2 정규화(+Q 1/√128).
//    grid = (ceil(M/64), 32), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_gdn_conv_norm(const float* __restrict__ qkv, const float* __restrict__ ring, const uint16_t* __restrict__ conv_w,
                 const int* __restrict__ meta, float* __restrict__ out, int M) {
  __shared__ float red[2][4];
  const int tid = threadIdx.x, lane = tid & 31;
  const int sub_h = tid >> 7, sub_w = (tid >> 5) & 3;
  const int by = blockIdx.y;
  const int c = by * 256 + tid;
  const int m0 = blockIdx.x * 64, m1 = min(M, m0 + 64);
  const int pos = meta[0];
  float h[3];
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    const int idx = m0 - 3 + r;
    h[r] = idx >= 0 ? qkv[(size_t)idx * 8192 + c] : ring[(size_t)((pos + idx) & 15) * 8192 + c];
  }
  const float w0 = q4c_bf16(conv_w, c * 4), w1 = q4c_bf16(conv_w, c * 4 + 1), w2 = q4c_bf16(conv_w, c * 4 + 2),
              w3 = q4c_bf16(conv_w, c * 4 + 3);
  const bool do_norm = (by < 16);
  const float qscale = (by < 8) ? (1.0f / sqrtf(128.0f)) : 1.0f;
  for (int m = m0; m < m1; ++m) {
    const float cur = qkv[(size_t)m * 8192 + c];
    float a = fmaf(w3, cur, fmaf(w2, h[2], fmaf(w1, h[1], w0 * h[0])));
    float val = q4c_silu(a);
    if (do_norm) {
      float ss = q4c_warp_sum(val * val);
      if (lane == 0) red[sub_h][sub_w] = ss;
      __syncthreads();
      const float gs = red[sub_h][0] + red[sub_h][1] + red[sub_h][2] + red[sub_h][3];
      val = val * (1.0f / sqrtf(gs + PF_EPS)) * qscale;
      __syncthreads();
    }
    out[(size_t)m * 8192 + c] = val;
    h[0] = h[1];
    h[1] = h[2];
    h[2] = cur;
  }
}

// 7) pf_gdn_gate_rot_i8: pf_gdn_gate(o, z → RMSNorm×sigmoid) + pf_rot_in2048_i8_4k(WHT2048 → s8+sx+sq) 단일 융합!
//    반워프(16스레드 × 8원소 = 128차원 헤드 1개) 셔플로 배리어·SMEM 없이 RMSNorm을 끝내고 즉시 레지스터에서 WHT+INT8 직출력.
//    gated 64MB 왕복 + 30회 런치 완전 제거. grid = (1, M), block = 256.
__device__ __forceinline__ float pf_halfwarp_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

extern "C" __global__ void __launch_bounds__(256)
pf_gdn_gate_rot_i8(const float* __restrict__ o_in, const float* __restrict__ z_in, const uint16_t* __restrict__ norm_w,
                   const uint32_t* __restrict__ sign_bits, int8_t* __restrict__ xq_out,
                   float* __restrict__ sx_out, float* __restrict__ sq_out) {
  __shared__ float sm[2048];
  __shared__ float red[8];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int nbase = (lane & 15) * 8;  // 128차원 헤드 내 오프셋(반워프 16스레드 × 8원소 = 128)
  const size_t r = blockIdx.y;
  o_in += r * 4096;
  z_in += r * 4096;
  xq_out += r * 4096;
  const int base = warp * 256 + lane * 8;
  const float sc = 1.0f / sqrtf(2048.0f);
  float nw[8];
  q4c_ldbf8(norm_w + nbase, nw);
  float v0[8], v1[8];
  // 블록 0 (0..2047)
  {
    float z0[8];
    q4c_ld8(o_in + base, v0);
    q4c_ld8(z_in + base, z0);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(v0[i], v0[i], ss);
    const float inv = 1.0f / sqrtf(pf_halfwarp_sum(ss) / 128.0f + PF_EPS);
#pragma unroll
    for (int i = 0; i < 8; ++i) v0[i] = v0[i] * inv * nw[i] * q4c_sigmoid(z0[i]);
    q4c_sign_in8(v0, sign_bits, base);
    q4c_wht_block<8>(v0, warp, lane, sm, 1);
  }
  // 블록 1 (2048..4095)
  const int base1 = 2048 + base;
  {
    float z1[8];
    q4c_ld8(o_in + base1, v1);
    q4c_ld8(z_in + base1, z1);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(v1[i], v1[i], ss);
    const float inv = 1.0f / sqrtf(pf_halfwarp_sum(ss) / 128.0f + PF_EPS);
#pragma unroll
    for (int i = 0; i < 8; ++i) v1[i] = v1[i] * inv * nw[i] * q4c_sigmoid(z1[i]);
    q4c_sign_in8(v1, sign_bits, base1);
    q4c_wht_block<8>(v1, warp, lane, sm, 1);
  }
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
