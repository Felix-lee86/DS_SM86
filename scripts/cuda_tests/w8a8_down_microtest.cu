// Muse Down 투영의 이상치와 16행 패딩 경계를 실제 CUDA 커널로 검증한다.
// nvcc -O3 -arch=sm_86 -I kernels/sm86 scripts/cuda_tests/w8a8_down_microtest.cu -lcublas -o /tmp/w8a8_down
#include "rmsnorm_rope.cu"
#include "swiglu_nvfp4.cu"
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>

#define REQUIRE(cond) do { if (!(cond)) { fprintf(stderr, "%d행 실패: %s\n", __LINE__, #cond); exit(1); } } while (0)
#define CHECK(call) REQUIRE((call) == 0)

template<class T> T* buffer(int n) {
    T* p;
    CHECK(cudaMallocManaged(&p, n * sizeof(T)));
    CHECK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

int main() {
    constexpr int rows = 33, pad = 48, n = 32, k = 4096;
    auto x = buffer<__nv_bfloat16>(rows * k);
    auto a = buffer<int8_t>(2 * pad * k);
    auto sa = buffer<float>(rows);
    auto packed = buffer<uint8_t>(n * k / 2);
    auto scales = buffer<uint8_t>(n * k / 16);
    auto w = buffer<int8_t>(n * k);
    auto sw = buffer<float>(n);
    auto c = buffer<int32_t>(2 * pad * n);
    auto y = buffer<float>(rows * n);
    CHECK(cudaDeviceSynchronize());

    // 첫 행은 전부 0이다. 나머지 행의 큰 값과 작은 값의 비율은 508:1이다.
    for (int r = 1; r < rows; ++r) {
        x[r*k] = __float2bfloat16_rn(127.f);
        x[r*k + k - 1] = __float2bfloat16_rn(r % 2 ? -0.25f : 0.25f);
    }
    // 모든 부호와 크기를 순회하고 16개마다 E4M3 스케일 1과 0.5를 교대한다.
    for (int i = 0; i < n*k/2; ++i) packed[i] = (2*i % 16) | ((2*i % 16 + 1) << 4);
    for (int i = 0; i < n*k/16; ++i) scales[i] = i % 2 ? 0x30 : 0x38;
    nvfp4_to_i8_lut_rowwise_kernel<<<n,256>>>(packed, scales, w, sw, n, k);
    quant_bf16_to_i8_kernel<<<rows,256>>>(x, a, sa, rows, k, a + pad*k);
    cublasHandle_t handle;
    CHECK(cublasCreate(&handle));
    const int one = 1, zero = 0;
    CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, 2*pad, n, k,
                       &one, a, CUDA_R_8I, k, w, CUDA_R_8I, k, &zero,
                       c, CUDA_R_32I, 2*pad, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
    w8a8_dequant_f32_kernel<<<dim3(2,1),256>>>(c, sa, sw, y, rows, n, 2*pad, 1.f, pad);
    CHECK(cudaDeviceSynchronize());
    const float mag[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (int i = 0; i < n*k; ++i) {
        const float val = mag[i % 8] * ((i & 8) ? -1.f : 1.f) * ((i & 16) ? .5f : 1.f);
        REQUIRE(w[i] == nearbyintf(val * (127.f / 6.f)));
    }
    for (int r = 0; r < rows; ++r) {
        // 주 INT8 항은 소실되고 잔차만으로 ±0.75가 복원되어야 한다.
        REQUIRE(a[r*k + k - 1] == 0);
        const float expected = r == 0 ? 0.f : (r % 2 ? .75f : -.75f);
        for (int col = 0; col < n; ++col) {
            REQUIRE(fabsf(y[r*n + col] - expected) < .02f);
        }
    }
    CHECK(cublasDestroy(handle));
    puts("W8A8 가중치 변환·Down 잔차·패딩 검증 통과");
}
