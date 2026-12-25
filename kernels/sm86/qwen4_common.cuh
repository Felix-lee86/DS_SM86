// Qwen4 sm_86 커널 공통 헬퍼(헤더 전용, 자체 cubin 없음). `qwen4_fitq_sm86.cu`, `qwen4_layers_sm86.cu`가 include 한다.
// Muse-Glimmer 커널과 이름이 겹치지 않도록 전부 `q4c_` 접두사를 쓴다.
#pragma once
#include <cuda_fp16.h>
#include <stdint.h>

// ───────────── 스칼라 ─────────────

__device__ __forceinline__ float q4c_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float q4c_silu(float x) { return x * q4c_sigmoid(x); }
__device__ __forceinline__ float q4c_bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float q4c_bf_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ float q4c_bf16(const uint16_t* p, int i) { return __uint_as_float(((uint32_t)__ldg(p + i)) << 16); }

__device__ __forceinline__ float q4c_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float q4c_warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

__device__ __forceinline__ float4 q4c_ld4(const float* p) { return __ldg(reinterpret_cast<const float4*>(p)); }
__device__ __forceinline__ void q4c_ld8(const float* p, float (&v)[8]) {
  const float4 a = __ldg(reinterpret_cast<const float4*>(p));
  const float4 b = __ldg(reinterpret_cast<const float4*>(p + 4));
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}
__device__ __forceinline__ void q4c_st8(float* p, const float (&v)[8]) {
  *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
  *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
}
// bf16 8개(16 B) -> fp32
__device__ __forceinline__ void q4c_ldbf8(const uint16_t* p, float (&f)[8]) {
  const uint4 w = __ldg(reinterpret_cast<const uint4*>(p));
  f[0] = q4c_bf_lo(w.x); f[1] = q4c_bf_hi(w.x); f[2] = q4c_bf_lo(w.y); f[3] = q4c_bf_hi(w.y);
  f[4] = q4c_bf_lo(w.z); f[5] = q4c_bf_hi(w.z); f[6] = q4c_bf_lo(w.w); f[7] = q4c_bf_hi(w.w);
}

__device__ __forceinline__ void q4c_unpack_bf8(const uint4 w, float (&f)[8]) {
  f[0] = q4c_bf_lo(w.x); f[1] = q4c_bf_hi(w.x); f[2] = q4c_bf_lo(w.y); f[3] = q4c_bf_hi(w.y);
  f[4] = q4c_bf_lo(w.z); f[5] = q4c_bf_hi(w.z); f[6] = q4c_bf_lo(w.w); f[7] = q4c_bf_hi(w.w);
}


// 바이트 k(0..3)를 정확한 fp32 값 u(0..255)로 변환(매직 넘버 2^23 | u 에서 2^23 을 뺀다).
template <int K>
__device__ __forceinline__ float q4c_byte_f32(uint32_t w) {
  return __int_as_float(__byte_perm(w, 0x4B000000u, 0x7440 | K)) - 8388608.0f;
}

// plain8(u8, 중심 128) 16개 → fp32 중심화 값.
__device__ __forceinline__ void q4c_unpack_u8x16(const uint4 w, float (&f)[16]) {
  f[0] = q4c_byte_f32<0>(w.x) - 128.0f;  f[1] = q4c_byte_f32<1>(w.x) - 128.0f;
  f[2] = q4c_byte_f32<2>(w.x) - 128.0f;  f[3] = q4c_byte_f32<3>(w.x) - 128.0f;
  f[4] = q4c_byte_f32<0>(w.y) - 128.0f;  f[5] = q4c_byte_f32<1>(w.y) - 128.0f;
  f[6] = q4c_byte_f32<2>(w.y) - 128.0f;  f[7] = q4c_byte_f32<3>(w.y) - 128.0f;
  f[8] = q4c_byte_f32<0>(w.z) - 128.0f;  f[9] = q4c_byte_f32<1>(w.z) - 128.0f;
  f[10] = q4c_byte_f32<2>(w.z) - 128.0f; f[11] = q4c_byte_f32<3>(w.z) - 128.0f;
  f[12] = q4c_byte_f32<0>(w.w) - 128.0f; f[13] = q4c_byte_f32<1>(w.w) - 128.0f;
  f[14] = q4c_byte_f32<2>(w.w) - 128.0f; f[15] = q4c_byte_f32<3>(w.w) - 128.0f;
}

// 16원소 dot(plain8 청크 1개) — plain8 GEMV 커널과 같은 FMA 순서.
__device__ __forceinline__ float q4c_dot16(const float (&f)[16], const float* __restrict__ x, float a) {
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float4 xv = *reinterpret_cast<const float4*>(x + 4 * q);
    a = fmaf(f[4 * q], xv.x, fmaf(f[4 * q + 1], xv.y, fmaf(f[4 * q + 2], xv.z, fmaf(f[4 * q + 3], xv.w, a))));
  }
  return a;
}


// 16원소 청크(=float4 4개)의 스위즐: 슬롯 s ← (s + (chunk>>1)) & 3. 레인이 연속 청크를 float4로 읽을 때(레인 간격 64 B)
// 8레인이 서로 다른 8개 뱅크 그룹에 떨어져 smem 충돌이 없다(스위즐 없이는 4-way 충돌).
__device__ __forceinline__ int q4c_swz16(int e) {
  const int c = e >> 4, s = (e >> 2) & 3;
  return c * 16 + (((s + (c >> 1)) & 3) << 2) + (e & 3);
}

// 스위즐된 x(청크 `c`의 시작 `xc` = x + 16*c)와 plain8 청크 16원소의 dot (FMA 순서는 q4c_dot16과 같다).
__device__ __forceinline__ float q4c_dot16_swz(const float (&f)[16], const float* __restrict__ xc, int c, float a) {
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float4 xv = *reinterpret_cast<const float4*>(xc + (((q + (c >> 1)) & 3) << 2));
    a = fmaf(f[4 * q], xv.x, fmaf(f[4 * q + 1], xv.y, fmaf(f[4 * q + 2], xv.z, fmaf(f[4 * q + 3], xv.w, a))));
  }
  return a;
}

// 블록 동기화: id 0이면 __syncthreads, 아니면 이름 붙은 배리어(워프 부분집합용).
template <int NW>
__device__ __forceinline__ void q4c_bar(int id) {
  if (id == 0) __syncthreads();
  else asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(NW * 32) : "memory");
}

// ───────────── Walsh-Hadamard ─────────────

// 워프 1개 = 256점 WHT(비정규). 레인 l은 연속 원소 8*l..8*l+7을 가진다(레지스터 3단 + shfl 5단).
__device__ __forceinline__ void q4c_wht256(float (&v)[8], int lane) {
#pragma unroll
  for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (!(i & h)) {
        const float a = v[i], b = v[i + h];
        v[i] = a + b;
        v[i + h] = a - b;
      }
    }
  }
#pragma unroll
  for (int s = 0; s < 5; ++s) {
    const float sg = ((lane >> s) & 1) ? -1.0f : 1.0f;  // 상위 레인: o - v, 하위: v + o  ≡ o + sg·v (±1 곱은 정확)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float o = __shfl_xor_sync(0xffffffffu, v[i], 1 << s);
      v[i] = fmaf(sg, v[i], o);
    }
  }
}

// NW개 워프(블록 일부 또는 전체)가 256*NW점 WHT(비정규)를 수행한다.
// 원소 인덱스 = warp*256 + lane*8 + i. 워프 간 단계는 smem(`sm`, 256*NW float)로 교환한다.
// 호출하는 NW개 워프 전원이 호출해야 한다(`barid` 0 = 전체 블록 NW*32 스레드, 그 외 = 이름 붙은 배리어).
template <int NW>
__device__ __forceinline__ void q4c_wht_block(float (&v)[8], int warp, int lane, float* __restrict__ sm, int barid) {
  q4c_wht256(v, lane);
  if (NW > 1) {
    float* mine = sm + (warp * 32 + lane) * 8;
#pragma unroll
    for (int st = 1; st < NW; st <<= 1) {
      *reinterpret_cast<float4*>(mine) = make_float4(v[0], v[1], v[2], v[3]);
      *reinterpret_cast<float4*>(mine + 4) = make_float4(v[4], v[5], v[6], v[7]);
      q4c_bar<NW>(barid);
      const float* other = sm + ((warp ^ st) * 32 + lane) * 8;
      const float4 a = *reinterpret_cast<const float4*>(other);
      const float4 b = *reinterpret_cast<const float4*>(other + 4);
      const float o[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
      const bool upper = (warp & st) != 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = upper ? (o[i] - v[i]) : (v[i] + o[i]);
      q4c_bar<NW>(barid);
    }
  }
}

// 128점 블록 1개 = 워프 1개(레인당 4원소). 출력 = S_out · H_128(x) / sqrt(128). `gi` = 이 레인 4원소의 전역 행 시작,
// `sword` = 부호 비트 워드 sg[gi >> 5](미리 로드해 두어 지연을 숨긴다).
__device__ __forceinline__ float4 q4c_h128_out_w(float4 in, uint32_t sword, int gi, int lane) {
  float v0 = in.x, v1 = in.y, v2 = in.z, v3 = in.w, a, b;
  a = v0; b = v1; v0 = a + b; v1 = a - b;
  a = v2; b = v3; v2 = a + b; v3 = a - b;
  a = v0; b = v2; v0 = a + b; v2 = a - b;
  a = v1; b = v3; v1 = a + b; v3 = a - b;
#pragma unroll
  for (int s = 0; s < 5; ++s) {
    const float sg = ((lane >> s) & 1) ? -1.0f : 1.0f;
    const float o0 = __shfl_xor_sync(0xffffffffu, v0, 1 << s);
    const float o1 = __shfl_xor_sync(0xffffffffu, v1, 1 << s);
    const float o2 = __shfl_xor_sync(0xffffffffu, v2, 1 << s);
    const float o3 = __shfl_xor_sync(0xffffffffu, v3, 1 << s);
    v0 = fmaf(sg, v0, o0);
    v1 = fmaf(sg, v1, o1);
    v2 = fmaf(sg, v2, o2);
    v3 = fmaf(sg, v3, o3);
  }
  const float scale = 1.0f / sqrtf(128.0f);
  const uint32_t nib = (sword >> (gi & 31)) & 0xFu;
  float4 o;
  o.x = (nib & 1u ? -v0 : v0) * scale;
  o.y = (nib & 2u ? -v1 : v1) * scale;
  o.z = (nib & 4u ? -v2 : v2) * scale;
  o.w = (nib & 8u ? -v3 : v3) * scale;
  return o;
}

// `gi0` = 블록의 전역 행 시작. sg == nullptr 이면 부호/역회전을 하지 않고 입력을 그대로 돌려준다.
__device__ __forceinline__ float4 q4c_h128_out(float4 in, const uint32_t* __restrict__ sg, int gi0, int lane) {
  if (sg == nullptr) return in;
  const int gi = gi0 + 4 * lane;
  return q4c_h128_out_w(in, __ldg(sg + (gi >> 5)), gi, lane);
}

// 입력 부호(전역 원소 e0..e0+7, e0는 8의 배수). `sword` = sg[e0 >> 5] 미리 로드한 워드.
__device__ __forceinline__ void q4c_sign_in8_w(float (&v)[8], uint32_t sword, int e0) {
  const uint32_t byte = (sword >> (e0 & 31)) & 0xFFu;
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = ((byte >> i) & 1u) ? -v[i] : v[i];
}

// 입력 부호(전역 원소 e0..e0+7, e0는 8의 배수)를 v에 곱한다.
__device__ __forceinline__ void q4c_sign_in8(float (&v)[8], const uint32_t* __restrict__ sg, int e0) {
  q4c_sign_in8_w(v, __ldg(sg + (e0 >> 5)), e0);
}

// 블록 전체 합(고정 순서, 결정적). `sm`은 NT/32 float 이상. 반환값은 모든 스레드가 같다.
template <int NT>
__device__ __forceinline__ float q4c_block_sum(float v, float* sm) {
  v = q4c_warp_sum(v);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) sm[warp] = v;
  __syncthreads();
  float r = 0.f;
#pragma unroll
  for (int w = 0; w < NT / 32; ++w) r += sm[w];
  __syncthreads();
  return r;
}
