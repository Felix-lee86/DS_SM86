// sm_86 샘플러의 순위와 동점 처리를 CPU 정렬과 대조한다.
// nvcc -O3 -arch=sm_86 -I kernels/sm86 scripts/cuda_tests/sample_topk_microtest.cu -o /tmp/test_topk
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>
#include "embed_lmhead.cu"

#define CHECK(call) do { cudaError_t err = (call); if (err != cudaSuccess) { \
    fprintf(stderr, "%d행 CUDA 오류 %s\n", __LINE__, cudaGetErrorString(err)); return 2; } } while (0)

__global__ void select_test(const float* x, int n, int k, unsigned* ids, float* values) {
    extern __shared__ unsigned test_bits[];
    __shared__ float scores[64];
    __shared__ unsigned tokens[64];
    sample_select_topk(x, n, k, 1.0f / 0.6f, test_bits, scores, tokens);
    if (threadIdx.x < k) {
        ids[threadIdx.x] = tokens[threadIdx.x];
        values[threadIdx.x] = scores[threadIdx.x];
    }
}

int main() {
    constexpr int vocab = 202112;
    float *x, *values;
    unsigned* ids;
    CHECK(cudaMallocManaged(&x, vocab * sizeof(float)));
    CHECK(cudaMallocManaged(&values, 64 * sizeof(float)));
    CHECK(cudaMallocManaged(&ids, 64 * sizeof(unsigned)));
    int cases = 0;
    for (int n : {1, 31, 257, 16385, vocab}) {
        for (int mode = 0; mode < 4; ++mode) {
            for (int i = 0; i < n; ++i) {
                // ID가 256의 배수인 후보를 몰아 같은 스레드의 반복 재탐색을 유도한다.
                x[i] = mode == 0 ? float((i * 997) % 1231)
                     : mode == 1 ? (i % 256 == 0 ? float(i) : -1.f)
                     : mode == 2 ? (i % 17 ? NAN : INFINITY) : -INFINITY;
            }
            std::vector<unsigned> order(n);
            std::iota(order.begin(), order.end(), 0u);
            auto score = [&](unsigned i) { return std::isnan(x[i]) ? -INFINITY : x[i] * (1.f / 0.6f); };
            std::partial_sort(order.begin(), order.begin() + std::min(64, n), order.end(),
                [&](unsigned a, unsigned b) {
                    return score(a) == score(b) ? a < b : score(a) > score(b);
                });
            for (int k : {1, 4, 5, 40, 64}) {
                if (k > n) continue;
                select_test<<<1, 256, ((n + 31) / 32) * 4>>>(x, n, k, ids, values);
                CHECK(cudaDeviceSynchronize());
                for (int j = 0; j < k; ++j) {
                    if (ids[j] != order[j] || values[j] != score(order[j])) {
                        fprintf(stderr, "불일치 n=%d mode=%d k=%d j=%d id=%u 기대=%u\n",
                                n, mode, k, j, ids[j], order[j]);
                        return 1;
                    }
                }
                ++cases;
            }
        }
    }
    CHECK(cudaFree(ids));
    CHECK(cudaFree(values));
    CHECK(cudaFree(x));
    printf("Top-K %d건 일치\n", cases);
}
