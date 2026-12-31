// `fitq2_moe_sm86` — FITQ2 MoE(q4d_moe2/8, q4_moe_b128/small).
// fitq2_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 fitq2_common.cuh.
// 호스트는 `cubin_registry::SPLIT_GROUPS`로 `fitq2_sm86` 그룹의 모듈 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "fitq2_common.cuh"

#define FQ2_UNROLL_MOE _Pragma(FQ2_STR(unroll FQ2_UNR_MOE))

// M=1..8 공용 고속 128행 MoE MMA + 인라인 rot_out=128 역-FHT.
// grid = (N/128, min(64, M*8), 1), block = 512 (8워프 × 16행 × K 2슬라이스). 슬라이스 합산은 고정 순서(s0+s1)라
// M=1과 M=8 누적 순서 100% 비트 일치.
// 전문가 1개의 본문. CODE는 전문가별 단일 코드라 j 루프 안 switch가 없다.
template<int C>
FQ2_INLINE void moe_b128_body(
    const void* streams, const float* rows, const u32* out_signs, const int8_t* a,
    const float* scales, const int* sums, float* y, u32 N, u32 K, u32 rot_out, u32 route,
    float unit, const int* slot, float* tile, float4* red) {
    using namespace fq2;
    u32 tid = threadIdx.x;
    u32 warp = (tid >> 5) & 7, ks = tid >> 8, lane = tid & 31, g = lane >> 2, t = lane & 3;
    u32 start = blockIdx.x * 128;
    u32 r = start + warp * 16 + g, B = K / 128;
    int sl_g = slot[g];
    u32 xrow = route ? u32(max(sl_g, 0)) : g;
    bool active = sl_g >= 0;
    u32 m = 2 * t;
    int s0_id = slot[m];
    int s1_id = slot[m + 1];
    u32 x0 = route ? u32(max(s0_id, 0)) : m;
    u32 x1 = route ? u32(max(s1_id, 0)) : (m + 1);
    constexpr float centre = fq2_centre_s8(C);
    float4 v = make_float4(0, 0, 0, 0);
    u32 b0 = ks * B / 2, b1 = (ks + 1) * B / 2;
    for (u32 b = b0; b < b1; ++b) {
        int4 d = make_int4(0, 0, 0, 0);
FQ2_UNROLL_MOE
        for (u32 j = 0; j < 4; ++j) {
            u32 k = b * 128 + 32 * j;
            uint4 w = load_row_t<C>(streams, N, K, r + 8 * (t & 1), (k >> 4) + (t >> 1));
            int a0 = active ? *reinterpret_cast<const int*>(a + size_t(xrow) * K + k + 4 * t) : 0;
            int a1 = active ? *reinterpret_cast<const int*>(a + size_t(xrow) * K + k + 4 * t + 16) : 0;
            mma(d, w, a0, a1);
        }
        if (s0_id >= 0) {
            size_t i = size_t(x0) * B + b;
            v.x = accumulate(v.x, d.x, scales[i], centre, sums[i]);
            v.z = accumulate(v.z, d.z, scales[i], centre, sums[i]);
        }
        if (s1_id >= 0) {
            size_t j = size_t(x1) * B + b;
            v.y = accumulate(v.y, d.y, scales[j], centre, sums[j]);
            v.w = accumulate(v.w, d.w, scales[j], centre, sums[j]);
        }
    }
    if (ks) red[tid & 255] = v;
    __syncthreads();
    if (!ks) {
        float4 p = red[tid];
        v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
    }
    float rs0 = rows[r] * unit, rs1 = rows[r + 8] * unit;
    if (rot_out == 0) {
        if (ks) return;
        if (s0_id >= 0) {
            size_t o = size_t(s0_id) * N + r;
            y[o] = v.x * rs0; y[o + 8] = v.z * rs1;
        }
        if (s1_id >= 0) {
            size_t o = size_t(s1_id) * N + r;
            y[o] = v.y * rs0; y[o + 8] = v.w * rs1;
        }
        return;
    }
    u32 idx0 = m * 128 + warp * 16 + g;
    if (!ks) {
        if (s0_id >= 0) { tile[idx0] = v.x * rs0; tile[idx0 + 8] = v.z * rs1; }
        if (s1_id >= 0) { tile[idx0 + 128] = v.y * rs0; tile[idx0 + 136] = v.w * rs1; }
    }
    __syncthreads();
    int sw = slot[warp];
    if (!ks && sw >= 0) {
        inverse(tile + warp * 128, y + size_t(sw) * N, out_signs, start);
    }
}

// M=1..8 공용 고속 128행 MoE MMA + 인라인 rot_out=128 역-FHT.
// grid = (N/128, min(64, M*8), 1), block = 512 (8워프 × 16행 × K 2슬라이스). 슬라이스 합산은 고정 순서(s0+s1)라
// M=1과 M=8 누적 순서 100% 비트 일치. 전문가 코드는 CTA당 1개라 진입 시 1회만 분기한다.
extern "C" __global__ void __launch_bounds__(512, FQ2_MB_MOE) fitq2_q4_moe_b128_kernel(
    const uint64_t* table, const u32* ids, const u32* uids, const u32* umask, const u32* n_uniq,
    const int8_t* a, const float* scales, const int* sums, float* y,
    u32 N, u32 K, u32 E, u32 rot_out, u32 route) {
    if (blockIdx.y >= *n_uniq) return;
    u32 e = uids[blockIdx.y];
    if (e >= E) return;
    __shared__ int slot[8];
    __shared__ float tile[8 * 128];
    __shared__ float4 red[256];
    u32 tid = threadIdx.x;
    if (tid < 8) {
        u32 mask = umask[blockIdx.y];
        int sl = -1;
        if ((mask >> tid) & 1u) {
            for (u32 k = 0; k < 8; ++k) {
                if (ids[tid * 8 + k] == e) { sl = int(tid * 8 + k); break; }
            }
        }
        slot[tid] = sl;
    }
    __syncthreads();
    const void* streams = reinterpret_cast<const void*>(table[e]);
    const float* rows = reinterpret_cast<const float*>(table[E + e]);
    const u32* out_signs = reinterpret_cast<const u32*>(table[2 * E + e]);
    const u32* codes = reinterpret_cast<const u32*>(table + 4 * E);
    const float* units = reinterpret_cast<const float*>(codes + E);
    u32 code = codes[e];
    float unit = units[e];
    FQ2_DISPATCH(code, moe_b128_body, streams, rows, out_signs, a, scales, sums, y, N, K, rot_out, route,
                 unit, slot, tile, red);
}

// M=1..8 고유 전문가 합집합(uids/umask/n_uniq) 기반 MoE MMA (호환 유지, __launch_bounds__ 적용).
extern "C" __global__ void __launch_bounds__(256, 4) fitq2_q4_moe_small_kernel(
    const uint64_t* table, const u32* ids, const u32* uids, const u32* umask, const u32* n_uniq,
    const int8_t* a, const float* scales, const int* sums, float* y,
    u32 N, u32 K, u32 E, u32 route) {
    using namespace fq2;
    if (blockIdx.y >= *n_uniq) return;
    u32 e = uids[blockIdx.y];
    if (e >= E) return;
    u32 mask = umask[blockIdx.y];
    extern __shared__ int4 dots[];
    u32 warp = threadIdx.x/32, lane = threadIdx.x%32, g = lane/4, t = lane%4;
    int sl = -1;
    if ((mask >> g) & 1u) {
        for (u32 k = 0; k < 8; ++k) {
            if (ids[g*8 + k] == e) { sl = int(g*8 + k); break; }
        }
    }
    const void* streams = reinterpret_cast<const void*>(table[e]);
    const float* rows = reinterpret_cast<const float*>(table[E + e]);
    const u32* codes = reinterpret_cast<const u32*>(table + 4*E);
    const float* units = reinterpret_cast<const float*>(codes + E);
    u32 code = codes[e];
    float unit = units[e];
    u32 r = blockIdx.x*16 + g, B = K/128;
    u32 xrow = route ? u32(max(sl, 0)) : g;
    bool active = sl >= 0;
    for (u32 b = warp; b < B; b += blockDim.x/32) {
        int4 d = make_int4(0,0,0,0);
#pragma unroll 1
        for (u32 j = 0; j < 4; ++j) {
            u32 k = b*128 + 32*j;
            uint4 w = load_row(streams, N, K, r + 8*(t&1), k/16 + (t>>1), code);
            int a0 = active ? *reinterpret_cast<const int*>(a + size_t(xrow)*K + k + 4*t) : 0;
            int a1 = active ? *reinterpret_cast<const int*>(a + size_t(xrow)*K + k + 4*t + 16) : 0;
            mma(d, w, a0, a1);
        }
        dots[b*32 + lane] = d;
    }
    __syncthreads();
    if (warp) return;
    u32 m = 2*t;
    int s0_id = __shfl_sync(full, sl, m*4);
    int s1_id = __shfl_sync(full, sl, (m+1)*4);
    if (s0_id < 0 && s1_id < 0) return;
    u32 x0 = route ? u32(max(s0_id, 0)) : m;
    u32 x1 = route ? u32(max(s1_id, 0)) : (m+1);
    float centre = fq2_centre_s8(code);
    float4 v = make_float4(0,0,0,0);
#pragma unroll 1
    for (u32 b = 0; b < B; ++b) {
        int4 d = dots[b*32 + lane];
        if (s0_id >= 0) {
            size_t i = size_t(x0)*B + b;
            v.x = accumulate(v.x, d.x, scales[i], centre, sums[i]);
            v.z = accumulate(v.z, d.z, scales[i], centre, sums[i]);
        }
        if (s1_id >= 0) {
            size_t j = size_t(x1)*B + b;
            v.y = accumulate(v.y, d.y, scales[j], centre, sums[j]);
            v.w = accumulate(v.w, d.w, scales[j], centre, sums[j]);
        }
    }
    float rs0 = rows[r]*unit, rs1 = rows[r+8]*unit;
    if (s0_id >= 0) {
        size_t o = size_t(s0_id)*N + r;
        y[o] = v.x*rs0; y[o+8] = v.z*rs1;
    }
    if (s1_id >= 0) {
        size_t o = size_t(s1_id)*N + r;
        y[o] = v.y*rs0; y[o+8] = v.w*rs1;
    }
}

// grid(N/128, min(64, 8M)), block 256 — rot=128(gate_up) 전용 8워프 판.
extern "C" __global__ void __launch_bounds__(256, 2) fitq2_q4d_moe8_kernel(
    const uint64_t* table, const u32* ids, const u32* uids, const u32* umask, const u32* n_uniq,
    const int8_t* a, const float* scales, const int* sums, float* y, u32 N, u32 K, u32 E, u32 rot_out, u32 route) {
    __shared__ alignas(16) u32 smem[fq2::Q4dS<FQ2_CODE_FQ6, 8>::NST * fq2::Q4dS<FQ2_CODE_FQ6, 8>::CSTAGE];
    __shared__ int slot[8];
    u32 e;
    if (!fq2::q4d_moe_slots(ids, uids, umask, n_uniq, E, e, slot)) return;
    const u32 code = reinterpret_cast<const u32*>(table + 4 * E)[e];
    FQ2_DISPATCH(code, fq2::q4d_moe8, table, e, slot, a, scales, sums, y, N, K, E, rot_out, route, smem);
}

// grid(N/32, min(64, 8M)), block 64 — rot=0(down) 전용 2워프 판.
extern "C" __global__ void __launch_bounds__(64) fitq2_q4d_moe2_kernel(
    const uint64_t* table, const u32* ids, const u32* uids, const u32* umask, const u32* n_uniq,
    const int8_t* a, const float* scales, const int* sums, float* y, u32 N, u32 K, u32 E, u32 rot_out, u32 route) {
    __shared__ alignas(16) u32 smem[fq2::Q4dS<FQ2_CODE_FQ6, 2>::NST * fq2::Q4dS<FQ2_CODE_FQ6, 2>::CSTAGE];
    __shared__ int slot[8];
    u32 e;
    if (!fq2::q4d_moe_slots(ids, uids, umask, n_uniq, E, e, slot)) return;
    const u32 code = reinterpret_cast<const u32*>(table + 4 * E)[e];
    FQ2_DISPATCH(code, fq2::q4d_moe2, table, e, slot, a, scales, sums, y, N, K, E, rot_out, route, smem);
}
