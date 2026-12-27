// Hy4.1 LatentMoE. AR과 검증창은 12개 K 블록을 항상 같은 순서로 누적한다.
#include "fitq2_sm86.cuh"

namespace hy41 {
using fq2::u32;
constexpr int D = 1536;
constexpr float norm128 = 0.08838834764831844f;

// 각 투영의 SoA 6열. 활성 전문가 순서는 호스트가 정한 ID 오름차순이다.
struct Table {
    const unsigned long long* p;
    int count;
    int e;
    template<class T> FQ2_INLINE const T* ptr(int col) const {
        return reinterpret_cast<const T*>(p[col * count + e]);
    }
    FQ2_INLINE u32 val(int col) const { return u32(p[col * count + e]); }
};

FQ2_INLINE float inverse(float x, const u32* signs, int i) {
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        float y = __shfl_xor_sync(0xffffffffu, x, d);
        x = (threadIdx.x & d) ? y - x : x + y;
    }
    return ((signs[i >> 5] >> (i & 31)) & 1 ? -x : x) * norm128;
}

FQ2_INLINE void pair(float& a, float& b) {
    float x = a;
    a = x + b;
    b = x - b;
}

// m16n8k32의 A는 활성값, B는 8행 가중치. 한 번 푼 타일을 16토큰이 공유한다.
FQ2_INLINE void mma(int4& d, u32 a, u32 b, u32 c, u32 e, u32 f, u32 g) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
                 : "r"(a), "r"(b), "r"(c), "r"(e), "r"(f), "r"(g));
}

union Shared {
    alignas(16) u32 packed[2][8 * (8 * 44 + 4)];
    float ep[16][128];
};

template<int C>
FQ2_INLINE void project(Table tab, const int8_t* a, const float* scales, const int* sums,
                        float* out, int m, int n, Shared& sm) {
    constexpr int W = fq2_words(C), stride = 8 * W + 4;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int start = blockIdx.x * 128;
    auto issue = [&](int b) {
        const u32* src = tab.ptr<u32>(0) + ((8*b + warp) * (n/16) + start/16)*W;
        u32* dst = sm.packed[b&1] + warp*stride;
        if constexpr (W % 4 == 0) {
            #pragma unroll
            for (int i = lane*4; i < W*8; i += 128) {
                u32 s = __cvta_generic_to_shared(dst + i);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(src+i));
            }
        } else {
            // W=14(fq1p75) 등 8B 정렬 코덱: 8B cp.async.ca로 안전 비동기 복사.
            #pragma unroll
            for (int i = lane*2; i < W*8; i += 64) {
                u32 s = __cvta_generic_to_shared(dst + i);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(s), "l"(src+i));
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    float4 v[2] = {};
    issue(0);
    #pragma unroll 1
    for (int b = 0; b < 12; ++b) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (b < 11) issue(b+1);
        int4 d[2] = {};
        #pragma unroll
        for (int j = t; j < 8; j += 4) {
            const uint4* x = reinterpret_cast<const uint4*>(a) + b*8 + j;
            uint4 lo = g < m ? x[g*96] : uint4{};
            uint4 hi = g+8 < m ? x[(g+8)*96] : uint4{};
            const u32* tile = sm.packed[b&1] + j*stride + warp*W;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint4 w = fq2::tile_row<C>(tile, g+8*h);
                mma(d[h], lo.x, hi.x, lo.y, hi.y, w.x, w.y);
                mma(d[h], lo.z, hi.z, lo.w, hi.w, w.z, w.w);
            }
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (g < m) {
                int i = g*12 + b;
                float bias = fq2_centre_s8(C) * sums[i];
                v[h].x = fmaf(scales[i], float(d[h].x)-bias, v[h].x);
                v[h].y = fmaf(scales[i], float(d[h].y)-bias, v[h].y);
            }
            if (g+8 < m) {
                int i = (g+8)*12 + b;
                float bias = fq2_centre_s8(C) * sums[i];
                v[h].z = fmaf(scales[i], float(d[h].z)-bias, v[h].z);
                v[h].w = fmaf(scales[i], float(d[h].w)-bias, v[h].w);
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        int col = warp*16 + 2*t + 8*h;
        sm.ep[g][col] = v[h].x;
        sm.ep[g][col+1] = v[h].y;
        sm.ep[g+8][col] = v[h].z;
        sm.ep[g+8][col+1] = v[h].w;
    }
    __syncthreads();
    int i = start + lane*4;
    float4 r = *reinterpret_cast<const float4*>(tab.ptr<float>(1)+i);
    float unit = __uint_as_float(tab.val(5));
    for (int tok = warp; tok < m; tok += 8) {
        float4 x = reinterpret_cast<float4*>(sm.ep[tok])[lane];
        x.x *= r.x * unit; x.y *= r.y * unit;
        x.z *= r.z * unit; x.w *= r.w * unit;
        pair(x.x,x.y); pair(x.z,x.w); pair(x.x,x.z); pair(x.y,x.w);
        const u32* s = tab.ptr<u32>(2);
        x.x = inverse(x.x,s,i);   x.y = inverse(x.y,s,i+1);
        x.z = inverse(x.z,s,i+2); x.w = inverse(x.w,s,i+3);
        *reinterpret_cast<float4*>(out+tok*n+i) = x;
    }
}
} // namespace hy41

// grid=(N/128,활성 수), block=256. 입력 gate_up A8은 층 공용, down A8은 전문가별.
extern "C" __global__ void hy41_moe_project_kernel(
    const unsigned long long* table, const int8_t* a, const float* scales, const int* sums,
    float* out, int m, int n) {
    using namespace hy41;
    __shared__ Shared sm;
    int e = blockIdx.y, offset = n == D ? e*m : 0;
    Table tab{table, int(gridDim.y), e};
    #define RUN(C) case C: project<C>(tab, a+offset*D, scales+offset*12, sums+offset*12, out+e*m*n, m, n, sm); break
    switch (tab.val(4)) {
        RUN(5); RUN(6); RUN(7); RUN(8); RUN(9); RUN(10); RUN(11); RUN(12); RUN(13);
    }
    #undef RUN
}

// grid=(12,M,활성 수), block=128. 1 CTA가 128개 채널을 양자화한다.
extern "C" __global__ void hy41_moe_mid_kernel(
    const unsigned long long* down, const float* gu, int8_t* a, float* scales, int* sums) {
    using namespace hy41;
    int r = blockIdx.z*gridDim.y + blockIdx.y, j = blockIdx.x*128 + threadIdx.x;
    int i = r*D+j;
    Table tab{down, int(gridDim.z), int(blockIdx.z)};
    float g = fminf(10.f, gu[2*r*D+j]);
    float u = fminf(10.f, fmaxf(-10.f, gu[2*r*D+D+j]));
    float x = (g / (1.f+expf(-g))) * u;
    if ((tab.ptr<u32>(3)[j>>5] >> (j&31)) & 1) x = -x;
    int tid = threadIdx.x;
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        float y = __shfl_xor_sync(0xffffffffu,x,d);
        x = tid & d ? y-x : x+y;
    }
    __shared__ float tmp[128];
    tmp[tid] = x;
    __syncthreads();
    int lane = tid&31;
    float p = tmp[lane], q = tmp[lane+32], s = tmp[lane+64], t = tmp[lane+96];
    pair(p,q); pair(s,t); pair(p,s); pair(q,t);
    x = (tid < 64 ? (tid < 32 ? p : q) : (tid < 96 ? s : t))*norm128;
    float peak = fmaxf(fmaxf(fabsf(p),fabsf(q)),fmaxf(fabsf(s),fabsf(t)))*norm128;
    #pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,d));
    peak = fmaxf(peak,1e-8f);
    int val = max(-127,min(127,__float2int_rn(x*__fdiv_rn(127.f,peak))));
    a[i] = int8_t(val);
    __shared__ int parts[4];
    int sum = __reduce_add_sync(0xffffffffu,val);
    if (!lane) parts[tid>>5] = sum;
    __syncthreads();
    if (!tid) {
        scales[i/128] = __fdiv_rn(peak,127.f);
        sums[i/128] = parts[0]+parts[1]+parts[2]+parts[3];
    }
}

extern "C" __global__ void hy41_moe_reduce_kernel(
    const float* down, const float* weights, float* hit, int count) {
    int m = gridDim.y, tok = blockIdx.y;
    int i = tok*1536 + blockIdx.x*128 + threadIdx.x;
    float sum = 0;
    for (int e = 0; e < count; ++e) {
        float w = weights[e*m+tok];
        if (w != 0.f) sum += __fmul_rn(down[e*m*1536+i],w);
    }
    hit[i] = sum;
}

extern "C" __global__ void hy41_moe_finish_kernel(
    const float* hit, const float* miss, const float* residual, float* y) {
    int i = blockIdx.x*128 + threadIdx.x;
    float v = hit[i] + (miss ? miss[i] : 0.f);
    y[i] = residual ? v+residual[i] : v;
}
