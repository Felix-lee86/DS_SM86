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

// NVFP4 E2M1 4코드(16-bit)를 BF16x2 두 쌍으로 레지스터 디코드한다(prmt, SMEM LUT 0).
// 기존 pairs[byte] LUT의 low/high nibble 순서와 100% 비트 일치한다.
__device__ __forceinline__ void dequant_e2m1x4_bf16x2(
    uint32_t w16, uint32_t& pair01, uint32_t& pair23
) {
    constexpr uint32_t H0 = 0x3F3F3F00u; // high bytes for magnitude 0..3
    constexpr uint32_t H1 = 0x40404040u; // high bytes for magnitude 4..7
    constexpr uint32_t L0 = 0xC0800000u; // low bytes for magnitude 0..3
    constexpr uint32_t L1 = 0xC0804000u; // low bytes for magnitude 4..7
    const uint32_t hi = __byte_perm(H0, H1, w16);
    const uint32_t lo = __byte_perm(L0, L1, w16);
    uint32_t p01 = __byte_perm(hi, lo, 0x1504u);
    uint32_t p23 = __byte_perm(hi, lo, 0x3726u);
    // 부호비트 4개를 곱셈 한 번으로 BF16 sign 위치(bit15/31)에 확산한다.
    const uint32_t sign01 = ((w16 & 0x0088u) * 0x01001000u) & 0x80008000u;
    const uint32_t sign23 = ((w16 & 0x8800u) * 0x00010010u) & 0x80008000u;
    pair01 = p01 | sign01;
    pair23 = p23 | sign23;
}

// E4M3 magnitude 7bit(0..127)을 BF16x2(both halves same) 비트로 디코드한다.
// 기존 scale[128] LUT(__float2bfloat162_rn 결과)와 128개 전수 비트 일치한다.
__device__ __forceinline__ uint32_t decode_e4m3_bf16x2_bits(uint32_t s7) {
    s7 &= 0x7Fu;
    uint32_t bits;
    if (s7 >= 8u) {
        bits = ((s7 << 4) + 0x3C00u) & 0xFFFFu;
        if (s7 == 127u) {
            bits = 0x7FC0u;
        }
    } else {
        const uint32_t m = s7;
        const uint32_t msb = 31u - static_cast<uint32_t>(__clz(static_cast<int>(m | 1u)));
        bits = (((118u + msb) << 7) | ((m << (7u - msb)) & 0x7Fu)) &
               (0u - static_cast<uint32_t>(m != 0u)) & 0xFFFFu;
    }
    return bits | (bits << 16);
}

__device__ __forceinline__ __nv_bfloat162 decode_e4m3_bf16x2(uint32_t s7) {
    const uint32_t bits = decode_e4m3_bf16x2_bits(s7);
    return __halves2bfloat162(
        __ushort_as_bfloat16(static_cast<uint16_t>(bits & 0xFFFFu)),
        __ushort_as_bfloat16(static_cast<uint16_t>(bits >> 16)));
}

// BF16x2 packed uint32 곱셈(오차 0, 스케일 적용용).
__device__ __forceinline__ uint32_t bf16x2_mul_bits(uint32_t a, uint32_t b) {
    union Bits { uint32_t u; __nv_bfloat162 v; };
    Bits ba, bb, br;
    ba.u = a;
    bb.u = b;
    br.v = __hmul2(ba.v, bb.v);
    return br.u;
}

// LM-head 로짓 소프트캡: `20 * tanh(raw * 0.1961161345 / 20)`.
__device__ __forceinline__ float lm_head_softcap(float y) {
    return 20.f * tanhf(y * 0.1961161345f / 20.f);
}

__device__ __forceinline__ float dot8_prmt(unsigned w, uint32_t sc, uint4 a) {
    uint32_t p01, p23, p45, p67;
    dequant_e2m1x4_bf16x2(w, p01, p23);
    dequant_e2m1x4_bf16x2(w >> 16, p45, p67);
    const uint32_t wp[4] = {
        bf16x2_mul_bits(p01, sc), bf16x2_mul_bits(p23, sc),
        bf16x2_mul_bits(p45, sc), bf16x2_mul_bits(p67, sc),
    };
    const unsigned xw[4] = {a.x, a.y, a.z, a.w};
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sum = fmaf(__uint_as_float(wp[i] << 16), __uint_as_float(xw[i] << 16), sum);
        sum = fmaf(__uint_as_float(wp[i] & 0xFFFF0000u),
                   __uint_as_float(xw[i] & 0xFFFF0000u), sum);
    }
    return sum;
}

template<bool Head>
__device__ __forceinline__ void nvfp4_dot(
    const uint8_t* packed, const uint8_t* scales, const __nv_bfloat16* x,
    float* out, int n_rows, int k, float tensor_scale
) {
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
            int i = lane;
            for (; i + 32 < count; i += 64) {
                const uint4 v0 = __ldg(w + base + i);
                const uint4 v1 = __ldg(w + base + i + 32);
                const uint16_t b0 = __ldg(s + base + i);
                const uint16_t b1 = __ldg(s + base + i + 32);
                const uint32_t lo0 = decode_e4m3_bf16x2_bits(b0 & 0xFFu);
                const uint32_t hi0 = decode_e4m3_bf16x2_bits(b0 >> 8);
                const uint32_t lo1 = decode_e4m3_bf16x2_bits(b1 & 0xFFu);
                const uint32_t hi1 = decode_e4m3_bf16x2_bits(b1 >> 8);
                const int j0 = 4*i ^ ((i >> 1) & 3);
                acc += dot8_prmt(v0.x, lo0, cache[j0]);
                acc += dot8_prmt(v0.y, lo0, cache[j0^1]);
                acc += dot8_prmt(v0.z, hi0, cache[j0^2]);
                acc += dot8_prmt(v0.w, hi0, cache[j0^3]);
                const int i1 = i + 32;
                const int j1 = 4*i1 ^ ((i1 >> 1) & 3);
                acc += dot8_prmt(v1.x, lo1, cache[j1]);
                acc += dot8_prmt(v1.y, lo1, cache[j1^1]);
                acc += dot8_prmt(v1.z, hi1, cache[j1^2]);
                acc += dot8_prmt(v1.w, hi1, cache[j1^3]);
            }
            if (i < count) {
                const uint4 v = __ldg(w + base + i);
                const uint16_t b = __ldg(s + base + i);
                const uint32_t lo = decode_e4m3_bf16x2_bits(b & 0xFFu);
                const uint32_t hi = decode_e4m3_bf16x2_bits(b >> 8);
                const int j = 4*i ^ ((i >> 1) & 3);
                acc += dot8_prmt(v.x, lo, cache[j]);
                acc += dot8_prmt(v.y, lo, cache[j^1]);
                acc += dot8_prmt(v.z, hi, cache[j^2]);
                acc += dot8_prmt(v.w, hi, cache[j^3]);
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
