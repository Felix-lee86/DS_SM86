#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

// E4M3 바이트를 분기 없는 비트 연산으로 IEEE f32 비트로 디코드한다.
// OCP E4M3(FN): 1 sign + 4 exp(bias 7) + 3 mantissa, exp=15/man=7만 NaN.
__device__ __forceinline__ float e4m3_decode_f32_branchless(uint32_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0x0Fu;
    const uint32_t m = b & 0x07u;

    // 노멀: (8 + m) * 2^(e - 10) -> f32 exp field = e + 120, mantissa = m << 20.
    const uint32_t normal_bits = ((e + 120u) << 23) | (m << 20);

    // 서브노멀(e=0): m * 2^-9. m의 최상위 비트 위치로 정규화한다.
    const uint32_t m_safe = m | 1u;
    const uint32_t msb = 31u - static_cast<uint32_t>(__clz(static_cast<int>(m_safe)));
    const uint32_t nz_mask = 0u - static_cast<uint32_t>(m != 0u);
    const uint32_t sub_bits =
        (((118u + msb) << 23) | ((m << (23u - msb)) & 0x7FFFFFu)) & nz_mask;

    const uint32_t sub_mask = 0u - static_cast<uint32_t>(e == 0u);
    uint32_t mag = (normal_bits & ~sub_mask) | (sub_bits & sub_mask);

    // exp=15/man=7은 canonical qNaN으로 치환(분기 없음).
    const uint32_t nan_mask = 0u - static_cast<uint32_t>((e == 15u) && (m == 7u));
    mag = (mag & ~nan_mask) | (0x7FC00000u & nan_mask);

    return __uint_as_float((sign << 31) | mag);
}

// E2M1(sign 1 + exp 2 bias 1 + man 1) 4-bit 코드를 분기 없는 비트 연산으로 디코드한다.
// 양수 값: 0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0.
__device__ __forceinline__ float e2m1_decode_f32_branchless(uint32_t code) {
    const uint32_t sign = (code >> 3) & 1u;
    const uint32_t e = (code >> 1) & 0x03u;
    const uint32_t m = code & 0x01u;

    // 노멀(e>=1): 1.m * 2^(e - 1) -> f32 exp field = 126 + e, mantissa = m << 22.
    const uint32_t normal_bits = ((126u + e) << 23) | (m << 22);
    // 서브노멀(e=0): m * 0.5 (m=1일 때 0x3F000000, m=0일 때 0).
    const uint32_t sub_bits = 0x3F000000u & (0u - m);
    const uint32_t sub_mask = 0u - static_cast<uint32_t>(e == 0u);
    const uint32_t mag = (normal_bits & ~sub_mask) | (sub_bits & sub_mask);

    return __uint_as_float((sign << 31) | mag);
}

// E2M1 4-bit 코드를 BF16 16-bit 비트 패턴으로 직접 디코드한다(오차 0).
// 0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6 열여섯 값 모두 정확히 표현된다.
__device__ __forceinline__ uint16_t e2m1_decode_bf16_branchless(uint32_t code) {
    const uint32_t sign = (code >> 3) & 1u;
    const uint32_t e = (code >> 1) & 0x03u;
    const uint32_t m = code & 0x01u;

    // BF16 노멀: 1.m * 2^(e - 1), exp field = 126 + e, mantissa 7bit 중 상위 1bit.
    const uint32_t normal_bits = ((126u + e) << 7) | (m << 6);
    // BF16 서브노멀(e=0): m * 0.5 -> 0x3F00.
    const uint32_t sub_bits = 0x3F00u & (0u - m);
    const uint32_t sub_mask = 0u - static_cast<uint32_t>(e == 0u);
    const uint32_t mag = (normal_bits & ~sub_mask) | (sub_bits & sub_mask);

    return static_cast<uint16_t>((sign << 15) | mag);
}

// BF16 비트 두 개를 `__nv_bfloat162`로 조립한다(짝수/홀수 코드 순서 보존).
__device__ __forceinline__ __nv_bfloat162 bf16_pair_from_bits(uint16_t lo, uint16_t hi) {
    return __halves2bfloat162(__ushort_as_bfloat16(lo), __ushort_as_bfloat16(hi));
}

// E2M1 두 개의 곱셈 전 값을 한 번에 읽는다. 유한 E4M3 × E2M1은
// BF16으로 정확히 표현되므로 BF16 쌍을 곱한 후 FP32에서 누산한다.
__device__ __forceinline__ void init_pairs(__nv_bfloat162* pairs, __nv_bfloat162* scale) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        pairs[i] = bf16_pair_from_bits(
            e2m1_decode_bf16_branchless(i & 15),
            e2m1_decode_bf16_branchless(i >> 4));
        if (i < 128) scale[i] = __float2bfloat162_rn(e4m3_decode_f32_branchless(i));
    }
    __syncthreads();
}

// LM-head 로짓 소프트캡: `20 * tanh(raw * 0.1961161345 / 20)`.
__device__ __forceinline__ float lm_head_softcap(float y) {
    return 20.f * tanhf(y * 0.1961161345f / 20.f);
}

__device__ __forceinline__ float dot8(unsigned w, uint4 a, __nv_bfloat162 scale,
                                      const __nv_bfloat162* pairs) {
    const unsigned x[] = {a.x, a.y, a.z, a.w};
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 d = __bfloat1622float2(__hmul2(pairs[(w >> (8*i)) & 255], scale));
        sum = fmaf(d.x, __uint_as_float(x[i] << 16), sum);
        sum = fmaf(d.y, __uint_as_float(x[i] & 0xffff0000u), sum);
    }
    return sum;
}

template<bool Head>
__device__ __forceinline__ void nvfp4_dot(
    const uint8_t* packed, const uint8_t* scales, const __nv_bfloat16* x,
    float* out, int n_rows, int k, float tensor_scale
) {
    __shared__ __nv_bfloat162 pairs[256], scale[128];
    init_pairs(pairs, scale);
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (k <= 0 || (k & 31)) return;
    extern __shared__ uint4 cache[];
    const uint4* w = reinterpret_cast<const uint4*>(packed) + (n < n_rows ? n : 0) * (k >> 5);
    const uint16_t* s = reinterpret_cast<const uint16_t*>(scales) + (n < n_rows ? n : 0) * (k >> 5);
    const uint4* a = reinterpret_cast<const uint4*>(x);
    float acc = 0.f;
    for (int base = 0; base < (k >> 5); base += 128) {
        const int count = min(128, (k >> 5) - base);
        // 32원소 그룹을 8원소씩 교차 배치해 LDS.128의 뱅크 충돌을 피한다.
        for (int j = threadIdx.x; j < 4*count; j += blockDim.x)
            cache[j ^ ((j >> 3) & 3)] = __ldg(a + 4*base + j);
        __syncthreads();
        if (n < n_rows) {
#pragma unroll 2
            for (int i = lane; i < count; i += 32) {
                const uint4 v = __ldg(w + base + i);
                const uint16_t b = __ldg(s + base + i);
                const __nv_bfloat162 lo = scale[b & 127], hi = scale[(b >> 8) & 127];
                const int j = 4*i ^ ((i >> 1) & 3);
                acc += dot8(v.x, cache[j], lo, pairs);
                acc += dot8(v.y, cache[j^1], lo, pairs);
                acc += dot8(v.z, cache[j^2], hi, pairs);
                acc += dot8(v.w, cache[j^3], hi, pairs);
            }
        }
        if (base + 128 < (k >> 5)) __syncthreads();
    }
    if (n >= n_rows) return;
#pragma unroll
    for (int i = 16; i; i >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, i);
    if (!lane) {
        const float y = acc * tensor_scale;
        out[n] = Head ? lm_head_softcap(y) : y;
    }
}
