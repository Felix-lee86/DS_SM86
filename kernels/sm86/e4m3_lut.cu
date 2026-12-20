//! sm_86 Phase 0 검증용 첫 커널: 256-entry Shared E4M3 LUT 변환.
//!
//! OCP FP8 E4M3(FN): 1 sign + 4 exp(bias 7) + 3 mantissa, exp=15/man=7은 NaN,
//! 무한대 없음. `sm_86`에 없는 네이티브 FP8 변환 내장함수를 핫 루프에서 쓰지 않고,
//! 블록 시작 시 256-entry LUT을 공유 메모리에 1회 초기화한 뒤 비분기 LDS로 변환한다.
//!
//! 컴파일: nvcc -O3 -arch=sm_86 -cubin e4m3_lut.cu -o e4m3_lut.cubin

#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

#ifdef E4M3_LUT_HOST_SELFTEST
#include <cstdio>
#endif

__host__ __device__ __forceinline__ float e4m3_lut_decode_f32(uint8_t b) {
    const uint32_t sign = (static_cast<uint32_t>(b) >> 7) & 1u;
    const uint32_t exp = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
    const uint32_t man = static_cast<uint32_t>(b) & 0x07u;
    if (exp == 15u && man == 7u) {
        union { uint32_t u; float f; } qnan;
        qnan.u = 0x7fc00000u; // canonical qNaN
        return qnan.f;
    }
    float magnitude;
    if (exp == 0u) {
        // 서브노멀: man * 2^-9
        magnitude = ldexpf(static_cast<float>(man), -9);
    } else {
        // 노멀: (8 + man) * 2^(exp - 10)
        magnitude = ldexpf(static_cast<float>(8u + man), static_cast<int>(exp) - 10);
    }
    return (sign != 0u) ? -magnitude : magnitude;
}

#ifdef __CUDACC__
__device__ __forceinline__ __half e4m3_lut_decode_half(uint8_t b) {
    return __float2half(e4m3_lut_decode_f32(b));
}
#endif

#ifdef __CUDACC__
// LUT을 전역 `uint16_t[256]`(__half 비트)으로 생성한다(호스트 검증/디버그용).
// LUT 내용은 하드웨어 변환식에 의존하지 않는 순수 산술 디코드다.
extern "C" __global__ void e4m3_lut_build(uint16_t* __restrict__ out_lut) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 256u) {
        __half h = e4m3_lut_decode_half(static_cast<uint8_t>(i));
        out_lut[i] = __half_as_ushort(h);
    }
}

// 256-entry Shared LUT을 초기화하고 E4M3 바이트 열을 스케일 적용 __half 열로 변환.
extern "C" __global__ void e4m3_lut_row_convert(
    const uint8_t* __restrict__ src,
    __half* __restrict__ dst,
    int n,
    float scale
) {
    __shared__ __half lut[256];
    const uint32_t tid = threadIdx.x;
    if (tid < 256u) {
        lut[tid] = e4m3_lut_decode_half(static_cast<uint8_t>(tid));
    }
    __syncthreads();

    const __half hscale = __float2half(scale);
    const uint32_t idx = blockIdx.x * blockDim.x + tid;
    if (idx < static_cast<uint32_t>(n)) {
        const uint8_t q = src[idx];
        dst[idx] = __hmul(lut[q], hscale);
    }
}
#endif

#ifdef E4M3_LUT_HOST_SELFTEST
// 호스트 검증 하네스: `g++ -DE4M3_LUT_HOST_SELFTEST e4m3_lut.cu`로 실행 가능.
int main() {
    struct Case { uint8_t b; float expect; };
    const Case cases[] = {
        {0x00, 0.0f}, {0x38, 1.0f}, {0x39, 1.125f}, {0xB8, -1.0f},
        {0x7E, 448.0f}, {0xFE, -448.0f}, {0x01, 0.001953125f},
    };
    for (const Case& c : cases) {
        float got = e4m3_lut_decode_f32(c.b);
        if (got != c.expect) {
            std::printf("FAIL byte=0x%02x got=%g expect=%g\n", c.b, got, c.expect);
            return 1;
        }
    }
    float nan_pos = e4m3_lut_decode_f32(0x7F);
    float nan_neg = e4m3_lut_decode_f32(0xFF);
    if (!std::isnan(nan_pos) || !std::isnan(nan_neg)) {
        std::printf("FAIL NaN entries\n");
        return 1;
    }
    std::printf("PASS e4m3_lut host self-test (256-entry LUT rules)\n");
    return 0;
}
#endif
