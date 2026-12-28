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
        // 출력 부호가 없으면 rot_out=1이다. 입력 부호는 독립적으로 유지한다.
        if (const u32* s = tab.ptr<u32>(2)) {
            pair(x.x,x.y); pair(x.z,x.w); pair(x.x,x.z); pair(x.y,x.w);
            x.x = inverse(x.x,s,i);   x.y = inverse(x.y,s,i+1);
            x.z = inverse(x.z,s,i+2); x.w = inverse(x.w,s,i+3);
        }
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

// 두 경로가 동일한 순서로 클램프·부호·FWHT·A8 양자화를 수행한다.
namespace hy41 {
FQ2_INLINE void quant_mid(Table tab, int r, int j, const float* gu, int8_t* a, float* scales, int* sums) {
    int i = r*D+j;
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

} // namespace hy41

// grid=(12,M,활성 수), block=128. 1 CTA가 128개 채널을 양자화한다.
extern "C" __global__ void hy41_moe_mid_kernel(
    const unsigned long long* down, const float* gu, int8_t* a, float* scales, int* sums) {
    using namespace hy41;
    int r = blockIdx.z*gridDim.y + blockIdx.y, j = blockIdx.x*128 + threadIdx.x;
    quant_mid({down, int(gridDim.z), int(blockIdx.z)}, r, j, gu, a, scales, sums);
}

// 행마다 원래 그룹의 A8·scale·sum 주소를 찾아 16바이트씩 모은다.
// gate_up 투영이 끝난 뒤 같은 공간을 down 입력으로 재사용한다.
extern "C" __global__ void hy41_pf_moe_gather_a8(
    const unsigned long long* src, const int2* assign, int4* a, int4* sc, int4* su) {
    int row = blockIdx.x, tok = assign[row].x, lane = threadIdx.x;
    src += 3*(tok/16);
    int r = tok%16;
    if (lane < 96) a[row*96+lane] = reinterpret_cast<const int4*>(src[0])[r*96+lane];
    if (lane < 3) {
        sc[row*3+lane] = reinterpret_cast<const int4*>(src[1])[r*3+lane];
        su[row*3+lane] = reinterpret_cast<const int4*>(src[2])[r*3+lane];
    }
}

// 타일마다 (전문가, 첫 행, 유효 행 수)를 지정한다. 마지막 타일도 패딩 없이 저장한다.
extern "C" __global__ void hy41_pf_moe_gemm_grouped(
    const unsigned long long* table, int count, const int3* tiles, const int8_t* a,
    const float* scales, const int* sums, float* out, int n) {
    using namespace hy41;
    __shared__ Shared sm;
    int3 work = tiles[blockIdx.y];
    Table tab{table, count, work.x};
    int off = work.y;
    #define RUN(C) case C: project<C>(tab, a+off*D, scales+off*12, sums+off*12, out+off*n, work.z, n, sm); break
    switch (tab.val(4)) {
        RUN(5); RUN(6); RUN(7); RUN(8); RUN(9); RUN(10); RUN(11); RUN(12); RUN(13);
    }
    #undef RUN
}

// 대배치 프리필 전용 다행 타일(16·TM 토큰 × 128행). 한 번 푼 가중치 행 2개(w0,w1)를 TM개 16토큰 그룹이
// 레지스터에서 재사용한다 → 전문가당 16행마다 반복되던 언팩(ALU, 8K 병목)이 1/TM로 준다.
// 토큰·행별 정수 내적은 정확하고 b 순서 fmaf 누산도 project<C>와 같아 비트 동일(16행 타일과 0 차이).
namespace hy41 {
template<int TM>
union SharedW {
    alignas(16) u32 packed[2][8 * (8 * 44 + 4)];
    float ep[16 * TM][128];
};

template<int C, int TM>
FQ2_INLINE void project_w(Table tab, const int8_t* a, const float* scales, const int* sums,
                          float* out, int m, int n, SharedW<TM>& sm) {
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
            #pragma unroll
            for (int i = lane*2; i < W*8; i += 64) {
                u32 s = __cvta_generic_to_shared(dst + i);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(s), "l"(src+i));
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    const int groups = (m + 15) >> 4;   // CTA 균일 → 워프 분기 0
    float4 v[TM][2] = {};
    issue(0);
    #pragma unroll 1
    for (int b = 0; b < 12; ++b) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (b < 11) issue(b+1);
        int4 d[TM][2] = {};
        #pragma unroll
        for (int j = t; j < 8; j += 4) {
            const uint4* x = reinterpret_cast<const uint4*>(a) + b*8 + j;
            const u32* tile = sm.packed[b&1] + j*stride + warp*W;
            uint4 w0 = fq2::tile_row<C>(tile, g);
            uint4 w1 = fq2::tile_row<C>(tile, g+8);
            #pragma unroll
            for (int q = 0; q < TM; ++q) {
                if (q < groups) {
                    int r0 = q*16 + g, r1 = r0 + 8;
                    uint4 lo = r0 < m ? x[r0*96] : uint4{};
                    uint4 hi = r1 < m ? x[r1*96] : uint4{};
                    mma(d[q][0], lo.x, hi.x, lo.y, hi.y, w0.x, w0.y);
                    mma(d[q][0], lo.z, hi.z, lo.w, hi.w, w0.z, w0.w);
                    mma(d[q][1], lo.x, hi.x, lo.y, hi.y, w1.x, w1.y);
                    mma(d[q][1], lo.z, hi.z, lo.w, hi.w, w1.z, w1.w);
                }
            }
        }
        #pragma unroll
        for (int q = 0; q < TM; ++q) {
            int r0 = q*16 + g, r1 = r0 + 8;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (r0 < m) {
                    int i = r0*12 + b;
                    float bias = fq2_centre_s8(C) * sums[i];
                    v[q][h].x = fmaf(scales[i], float(d[q][h].x)-bias, v[q][h].x);
                    v[q][h].y = fmaf(scales[i], float(d[q][h].y)-bias, v[q][h].y);
                }
                if (r1 < m) {
                    int i = r1*12 + b;
                    float bias = fq2_centre_s8(C) * sums[i];
                    v[q][h].z = fmaf(scales[i], float(d[q][h].z)-bias, v[q][h].z);
                    v[q][h].w = fmaf(scales[i], float(d[q][h].w)-bias, v[q][h].w);
                }
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int q = 0; q < TM; ++q) {
        if (q < groups) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                int col = warp*16 + 2*t + 8*h;
                sm.ep[q*16+g][col] = v[q][h].x;
                sm.ep[q*16+g][col+1] = v[q][h].y;
                sm.ep[q*16+g+8][col] = v[q][h].z;
                sm.ep[q*16+g+8][col+1] = v[q][h].w;
            }
        }
    }
    __syncthreads();
    int i = start + lane*4;
    float4 r = *reinterpret_cast<const float4*>(tab.ptr<float>(1)+i);
    float unit = __uint_as_float(tab.val(5));
    for (int tok = warp; tok < m; tok += 8) {
        float4 x = reinterpret_cast<float4*>(sm.ep[tok])[lane];
        x.x *= r.x * unit; x.y *= r.y * unit;
        x.z *= r.z * unit; x.w *= r.w * unit;
        if (const u32* s = tab.ptr<u32>(2)) {
            pair(x.x,x.y); pair(x.z,x.w); pair(x.x,x.z); pair(x.y,x.w);
            x.x = inverse(x.x,s,i);   x.y = inverse(x.y,s,i+1);
            x.z = inverse(x.z,s,i+2); x.w = inverse(x.w,s,i+3);
        }
        *reinterpret_cast<float4*>(out+tok*n+i) = x;
    }
}

template<int TM>
FQ2_INLINE void grouped_w(const unsigned long long* table, int count, const int3* tiles, const int8_t* a,
                          const float* scales, const int* sums, float* out, int n, SharedW<TM>& sm) {
    int3 work = tiles[blockIdx.y];
    Table tab{table, count, work.x};
    int off = work.y;
    #define RUN(C) case C: project_w<C, TM>(tab, a+off*D, scales+off*12, sums+off*12, out+off*n, work.z, n, sm); break
    switch (tab.val(4)) {
        RUN(5); RUN(6); RUN(7); RUN(8); RUN(9); RUN(10); RUN(11); RUN(12); RUN(13);
    }
    #undef RUN
}
} // namespace hy41

// 타일 = (전문가, 첫 행, 유효 행 수 ≤ 32). SM당 2블록.
extern "C" __global__ void __launch_bounds__(256, 2) hy41_pf_moe_gemm_grouped_m32(
    const unsigned long long* table, int count, const int3* tiles, const int8_t* a,
    const float* scales, const int* sums, float* out, int n) {
    __shared__ hy41::SharedW<2> sm;
    hy41::grouped_w<2>(table, count, tiles, a, scales, sums, out, n, sm);
}

// 타일 = (전문가, 첫 행, 유효 행 수 ≤ 64). SM당 1블록(누산기 64 레지스터).
extern "C" __global__ void __launch_bounds__(256, 1) hy41_pf_moe_gemm_grouped_m64(
    const unsigned long long* table, int count, const int3* tiles, const int8_t* a,
    const float* scales, const int* sums, float* out, int n) {
    __shared__ hy41::SharedW<4> sm;
    hy41::grouped_w<4>(table, count, tiles, a, scales, sums, out, n, sm);
}

extern "C" __global__ void hy41_pf_moe_mid_grouped(
    const unsigned long long* down, int count, const int2* assign,
    const float* gu, int8_t* a, float* scales, int* sums) {
    int r = blockIdx.y;
    hy41::quant_mid({down, count, assign[r].y}, r, blockIdx.x*128+threadIdx.x, gu, a, scales, sums);
}

// CSR 항목은 패스 내 원래 순서다. 분할된 패스는 마지막 배치에서만 이전 패스에 더한다.
extern "C" __global__ void hy41_pf_moe_finish_batch(
    const float* down, const int* offsets, const int2* entries, float* partial,
    float* y, int first, int last, int accumulate) {
    int tok = blockIdx.y, j = blockIdx.x*128+threadIdx.x, i = tok*1536+j;
    float sum = first ? 0.f : partial[i];
    for (int k = offsets[tok]; k < offsets[tok+1]; ++k) {
        int2 e = entries[k];
        sum += __fmul_rn(down[e.x*1536+j], __int_as_float(e.y));
    }
    if (!last) partial[i] = sum;
    else y[i] = (sum + 0.f) + (accumulate ? y[i] : 0.f);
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

// plain8 [N,K] 행우선 디코드 GEMV 부분합(M=1..16 공용). grid(N/32, S), block 256.
// 8레인이 한 행의 128-K 블록(128 B)을 병합 로드하고 한 번 읽은 가중치를 M토큰이 공유한다.
// 블록 내 정수 내적은 정확하고 블록·청크 합산 순서가 M과 무관해 AR==Spec 비트 동일.
// part[(m*S+s)*N + r] → fitq2_gemv_splitk_finish_kernel이 rows·unit·역회전을 적용한다.
// 단일 토큰은 누산기 하나만 사용하고 내부 M 루프와 분기를 완전히 제거한다.
template<int M, int Blocks = 0>
__device__ __forceinline__ void plain8_partial(
    const uint4* w, const int8_t* a, const float* scales, const int* sums, float* part,
    int n, int k, int m, int s_count, int s) {
    using hy41::u32;
    constexpr u32 flip = 0x80808080u;
    int t = threadIdx.x, sub = t & 7;
    int r = (blockIdx.x * blockDim.x + t) >> 3;
    int nb = k >> 7, per = (nb + s_count - 1) / s_count, b0 = s * per, b1 = min(nb, b0 + per);
    if constexpr (Blocks > 0) {
        b0 = s * Blocks;
        b1 = b0 + Blocks;
    }
    const uint4* row = w + size_t(r) * (k >> 4);
    float v[M];
    #pragma unroll
    for (int i = 0; i < M; ++i) v[i] = 0.f;
    #pragma unroll 1
    for (int b = b0; b < b1; b += 4) {
        uint4 q[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u)
            q[u] = b + u < b1 ? __ldg(row + 8 * (b + u) + sub) : uint4{};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (b + u >= b1) break;
            int bb = b + u;
            #pragma unroll
            for (int i = 0; i < M; ++i) {
                if constexpr (M > 1) if (i >= m) break;
                int4 x = reinterpret_cast<const int4*>(a + size_t(i) * k)[8 * bb + sub];
                int dot = __dp4a(int(q[u].x ^ flip), x.x, 0);
                dot = __dp4a(int(q[u].y ^ flip), x.y, dot);
                dot = __dp4a(int(q[u].z ^ flip), x.z, dot);
                dot = __dp4a(int(q[u].w ^ flip), x.w, dot);
                dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                // plain8 centre=0: fq2 accumulate(v,dot,scale,0,sum)와 같은 식.
                v[i] = fmaf(scales[i * nb + bb], float(dot), v[i]);
            }
        }
    }
    (void)sums;
    if (sub == 0) {
        #pragma unroll
        for (int i = 0; i < M; ++i)
            if (i < m) part[(size_t(i) * s_count + s) * n + r] = v[i];
    }
}

extern "C" __global__ void __launch_bounds__(256) hy41_plain8_gemv_partial_kernel(
    const uint4* w, const int8_t* a, const float* scales, const int* sums, float* part,
    int n, int k, int m, int s_count) {
    plain8_partial<16>(w, a, scales, sums, part, n, k, m, s_count, blockIdx.y);
}

// M=1 전용으로 레지스터 점유를 분리한다. 같은 부호의 gate/up은 A8을 공유한다.
extern "C" __global__ void __launch_bounds__(256) hy41_plain8_single_kernel(
    const uint4* w, const uint4* up, const int8_t* a, const float* scales, float* part,
    int n, int k, int splits) {
    int s = blockIdx.y;
    if (s >= splits) {
        w = up;
        part += n * splits;
        s -= splits;
    }
    if (k == 512 * splits)
        plain8_partial<1, 4>(w, a, scales, nullptr, part, n, k, 1, splits, s);
    else
        plain8_partial<1>(w, a, scales, nullptr, part, n, k, 1, splits, s);
}

namespace hy41 {
// 워프 하나가 128행을 역회전한다. 같은 타일의 4개 행은 레지스터에서 변환한다.
FQ2_INLINE float4 finish(const float4* part, const float4* rows, const u32* signs,
                         int n4, int splits, int r) {
    float4 x = {};
    #pragma unroll 3
    for (int s = 0; s < splits; ++s) {
        float4 f = part[s * n4 + r];
        x.x += f.x; x.y += f.y; x.z += f.z; x.w += f.w;
    }
    float4 w = rows[r];
    // 기존 공유 메모리 저장 시점의 반올림을 유지한다. 첫 나비 연산과 FFMA 결합 금지.
    x.x = __fmul_rn(x.x, w.x); x.y = __fmul_rn(x.y, w.y);
    x.z = __fmul_rn(x.z, w.z); x.w = __fmul_rn(x.w, w.w);
    pair(x.x,x.y); pair(x.z,x.w); pair(x.x,x.z); pair(x.y,x.w);
    x.x = inverse(x.x, signs, 4*r);   x.y = inverse(x.y, signs, 4*r+1);
    x.z = inverse(x.z, signs, 4*r+2); x.w = inverse(x.w, signs, 4*r+3);
    return x;
}
} // namespace hy41

// grid=(N/128), block=32. 두 투영이 들어오면 공유 전문가의 무제한 SwiGLU까지 완료한다.
// M=1, splits=1 전용: 128행을 CTA 하나(256스레드=8워프)에서 계산 후 공유메모리로 바로 역회전(ws 왕복 0).
extern "C" __global__ void __launch_bounds__(256) hy41_plain8_s1_fused_kernel(
    const uint4* w, const int8_t* a, const float* scales,
    const float4* rows, const uint32_t* signs, float4* out, int k) {
    using hy41::u32;
    constexpr u32 flip = 0x80808080u;
    __shared__ float sm[128];
    int t = threadIdx.x, sub = t & 7, row32 = t >> 3;
    int nb = k >> 7;
    int base_r = blockIdx.x * 128;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int r = base_r + p * 32 + row32;
        const uint4* row = w + size_t(r) * (k >> 4);
        float v = 0.f;
        #pragma unroll 1
        for (int b = 0; b < nb; b += 4) {
            uint4 q[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u)
                q[u] = b + u < nb ? __ldg(row + 8 * (b + u) + sub) : uint4{};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (b + u >= nb) break;
                int bb = b + u;
                int4 x = reinterpret_cast<const int4*>(a)[8 * bb + sub];
                int dot = __dp4a(int(q[u].x ^ flip), x.x, 0);
                dot = __dp4a(int(q[u].y ^ flip), x.y, dot);
                dot = __dp4a(int(q[u].z ^ flip), x.z, dot);
                dot = __dp4a(int(q[u].w ^ flip), x.w, dot);
                dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                v = fmaf(scales[bb], float(dot), v);
            }
        }
        if (sub == 0) sm[p * 32 + row32] = v;
    }
    __syncthreads();
    if (t < 32) {
        int r4 = blockIdx.x * 32 + t;
        float4 x = reinterpret_cast<const float4*>(sm)[t];
        float4 rw = rows[r4];
        x.x = __fmul_rn(x.x, rw.x); x.y = __fmul_rn(x.y, rw.y);
        x.z = __fmul_rn(x.z, rw.z); x.w = __fmul_rn(x.w, rw.w);
        hy41::pair(x.x, x.y); hy41::pair(x.z, x.w);
        hy41::pair(x.x, x.z); hy41::pair(x.y, x.w);
        x.x = hy41::inverse(x.x, signs, 4 * r4);
        x.y = hy41::inverse(x.y, signs, 4 * r4 + 1);
        x.z = hy41::inverse(x.z, signs, 4 * r4 + 2);
        x.w = hy41::inverse(x.w, signs, 4 * r4 + 3);
        out[r4] = x;
    }
}

extern "C" __global__ void hy41_plain8_finish_kernel(
    const float4* part, const float4* rows, const uint32_t* signs,
    const float4* up_rows, const uint32_t* up_signs, float4* out, int splits) {
    int r = blockIdx.x * 32 + threadIdx.x, n4 = gridDim.x * 32;
    float4 x = hy41::finish(part, rows, signs, n4, splits, r);
    if (up_rows) {
        float4 u = hy41::finish(part + splits*n4, up_rows, up_signs, n4, splits, r);
        x.x = (x.x / (1.f + expf(-x.x))) * u.x;
        x.y = (x.y / (1.f + expf(-x.y))) * u.y;
        x.z = (x.z / (1.f + expf(-x.z))) * u.z;
        x.w = (x.w / (1.f + expf(-x.w))) * u.w;
    }
    out[r] = x;
}
