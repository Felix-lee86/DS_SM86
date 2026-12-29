//! sm_86 공용 소형 커널 팩(C4-P26-1).
//!
//! 기존 19개 커널 소스와 분리해 기존 cubin을 BYTE-SAME으로 유지한다.
//!
//! - `ds_l2_discard_128b`: 128B 정렬 주소 `[base_addr, base_addr + n_lines*128)`의 L2 라인을
//!   PTX `discard.global.L2 [a], 128;`(sm_80+, PTX ISA 7.4)로 무효화한다.
//!   다시 읽지 않을 dead scratch의 dirty 라인이 DRAM으로 write-back되는 것을 막는다.
//!   호출자는 반드시 버퍼 내부로 내림/올림 정렬된 범위만 넘긴다(`crates/ds-cuda/src/l2_discard.rs`).

#include <stdint.h>

extern "C" __global__ void __launch_bounds__(256)
ds_l2_discard_128b(uint64_t base_addr, uint64_t n_lines) {
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_lines; i += stride) {
        const uint64_t p = base_addr + (i << 7);
        asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(p) : "memory");
    }
}

// 유한 로짓 내림차순, 동점은 작은 ID 우선. ±0은 같은 값으로 정규화한다.
__device__ __forceinline__ unsigned long long ds_rank_key(float x, unsigned id) {
    unsigned u = x == 0.f ? 0 : __float_as_uint(x);
    unsigned hi = u ^ ((u >> 31) ? ~0u : 0x80000000u);
    return (static_cast<unsigned long long>(hi) << 32) | ~id;
}

struct DsTopRow {
    uint2 pair[128];
    float maximum, z;
};
static_assert(sizeof(DsTopRow) == 1032, "DsTopRow ABI");

// 행당 CTA 하나. 상위 128개가 포함된 구간이 256개 이하가 될 때까지만
// 기수 선택을 진행한다. 동점이 많으면 ID까지 비교하므로 항상 종료한다.
extern "C" __global__ void __launch_bounds__(256)
ds_row_topk_f32(const float* __restrict__ logits, unsigned stride, unsigned vocab,
                const float* __restrict__ temps, DsTopRow* __restrict__ out) {
    using Key = unsigned long long;
    const unsigned t = threadIdx.x, row = blockIdx.x;
    const float temp = temps[row];
    if (!(temp > 0.01f)) return; // 블록 전체가 같은 분기
    const float* x = logits + (size_t)row * stride;
    __shared__ unsigned hist[256], count, digit, upper, bucket;
    __shared__ Key best[256];
    __shared__ float mx[256];
    __shared__ double sums[256];
    float maximum = -INFINITY;
    Key prefix = 0, mask = 0;
    unsigned above = 0;
    for (int shift = 56; shift >= 0; shift -= 8) {
        hist[t] = 0;
        __syncthreads();
        for (unsigned i = t; i < vocab; i += 256) {
            float v = x[i];
            if (!isfinite(v)) continue;
            if (shift == 56) maximum = fmaxf(maximum, v);
            Key key = ds_rank_key(v, i);
            if ((key & mask) == prefix) {
                unsigned d = (key >> shift) & 255;
                unsigned peers = __match_any_sync(__activemask(), d);
                if ((t & 31) == __ffs(peers) - 1) atomicAdd(hist + d, __popc(peers));
            }
        }
        __syncthreads();
        if (!t) {
            unsigned n = above;
            for (int j = 255; j >= 0; --j) {
                if (n + hist[j] >= 128 || j == 0) {
                    digit = j;
                    upper = n;
                    bucket = hist[j];
                    break;
                }
                n += hist[j];
            }
        }
        __syncthreads();
        prefix |= Key(digit) << shift;
        mask |= Key(255) << shift;
        above = upper;
        if (above + bucket <= 256) break;
        __syncthreads();
    }
    mx[t] = maximum;
    best[t] = 0;
    if (!t) count = 0;
    __syncthreads();
    for (int d = 128; d; d >>= 1) {
        if (t < d) mx[t] = fmaxf(mx[t], mx[t + d]);
        __syncthreads();
    }
    maximum = mx[0];
    double z = 0.;
    for (unsigned i = t; i < vocab; i += 256) {
        float v = x[i];
        if (!isfinite(v)) continue;
        Key key = ds_rank_key(v, i);
        if (key >= prefix) best[atomicAdd(&count, 1u)] = key;
        z += expf((v - maximum) / temp);
    }
    sums[t] = z;
    __syncthreads();
    for (int d = 128; d; d >>= 1) {
        if (t < d) sums[t] += sums[t + d];
        __syncthreads();
    }
    if (!t) {
        out[row].maximum = maximum;
        out[row].z = (float)sums[0];
    }
    // 비토닉 정렬. 각 단계에서 서로 겹치지 않는 128쌍만 교환한다.
    for (unsigned len = 2; len <= 256; len <<= 1) {
        for (unsigned d = len >> 1; d; d >>= 1) {
            if (t < 128) {
                unsigned a = t + (t & ~(d - 1)), b = a + d;
                Key u = best[a], v = best[b];
                if ((a & len) ? u > v : u < v) { best[a] = v; best[b] = u; }
            }
            __syncthreads();
        }
    }
    if (t < 128) {
        unsigned id = ~unsigned(best[t]);
        out[row].pair[t] = make_uint2(id, best[t] ? __float_as_uint(x[id]) : 0);
    }
}
