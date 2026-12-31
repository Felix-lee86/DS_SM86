// `fitq_mma_sm86` — FITQ1 packed/plain8 MMA·디코드→int8.
// fitq_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 fitq_common.cuh.
// 호스트는 `cubin_registry::SPLIT_GROUPS`로 `fitq_sm86` 그룹의 모듈 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "fitq_common.cuh"

// t3: 타일당 24 u32(768비트), 스텝당 12비트(kS=12, L=32). 스텝 t의 32비트 창은
// 비트 (12t - 20) mod 768에서 시작한다(FORMAT.md §6.2/§6.6). start는 항상 4의 배수.
// 창 추출 후 t2와 같은 SyAv 디코더(fitq_dec_t2_chunk)를 쓴다. 반환 바이트 = q - 128(signed int8).
__device__ __forceinline__ uint32_t fitq_t3_window(const uint32_t* tile, int t) {
    int start = 12 * t + 748;            // (12t - 20 + 768), t in [0,63]
    start -= (start >= 768) ? 768 : 0;
    const int wi = start >> 5;
    const int bo = start & 31;
    const uint32_t a = tile[wi];
    const uint32_t b = tile[(wi == 23) ? 0 : wi + 1];
    return __funnelshift_l(b, a, bo);    // bo==0이면 a
}

__device__ __forceinline__ uint32_t fitq_smem_u32(const void* p) {
    uint32_t addr;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }"
        : "=r"(addr) : "l"(p));
    return addr;
}

__device__ __forceinline__ void fitq_cp_async16_addr(uint32_t da, const void* src, uint32_t bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(da), "l"(src), "r"(bytes));
}

__device__ __forceinline__ void fitq_cp_commit() {
    asm volatile("cp.async.commit_group;");
}

template <int N>
__device__ __forceinline__ void fitq_cp_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N));
}

template <int MODE, int STAGES>
struct FitqPackedSmem {
    static constexpr int RAW_WORDS = (MODE == 0) ? 512 : ((MODE == 3) ? 384 : 256);
    union U {
        struct P {
            alignas(16) uint32_t raw[STAGES][RAW_WORDS];
            alignas(16) int8_t B[128 * FITQ_B_ROW_BYTES];
            alignas(16) int8_t A[STAGES][16 * FITQ_A_ROW_BYTES];
        } p;
        alignas(16) float C[16 * 128];
    } u;
    float srow[128];
    float scale[16];
    int32_t suma[16];
};

template <int STAGES>
struct FitqPlainSmem {
    union U {
        struct P {
            alignas(16) int8_t B[STAGES][128 * FITQ_B_ROW_BYTES];
            alignas(16) int8_t A[STAGES][16 * FITQ_A_ROW_BYTES];
        } p;
        alignas(16) float C[16 * 128];
    } u;
    float srow[128];
    float scale[16];
    int32_t suma[16];
};

// plain8 K128 스테이징: 한 행 128B(+16B 패딩)를 8스레드가 16B씩 코얼레싱 적재
struct FitqPlain128Smem {
    static constexpr int B_ROW_BYTES = 144;   // 128B 데이터 + 16B 패딩(36 words)
    static constexpr int A_ROW_BYTES = 208;   // 4x48B 세그먼트 + 16B 행 패딩(52 words)
    static constexpr int A_SEG_BYTES = 48;
    static constexpr int B_STAGE_BYTES = 128 * B_ROW_BYTES;
    static constexpr int A_STAGE_BYTES = 16 * A_ROW_BYTES;
    union U {
        struct P {
            alignas(16) int8_t B[2][128 * B_ROW_BYTES];
            alignas(16) int8_t A[2][16 * A_ROW_BYTES];
        } p;
        alignas(16) float C[16 * 128];
    } u;
    float srow[128];
    float scale[16];
    int32_t suma[16];
    int is_last;
};

__device__ __forceinline__ uint32_t fitq_dec_t4_chunk(uint32_t x, uint32_t wf, int c) {
    const uint32_t A = x * FITQ_K0[c];
    const uint32_t B = x * FITQ_K1[c];
    const uint32_t coarse =
        (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
    const uint32_t fine = (wf >> (2 * c)) & 0x03030303u;
    return coarse + (fine << 2);
}

__device__ __forceinline__ uint32_t fitq_dec_t2_chunk(uint32_t x, int c) {
    const uint32_t r1 = x * FITQ_SYAV_K[c];
    return ((r1 & 0x87878787u) * 0x11u + r1) ^ 0x80808080u;
}

template <int MODE>
__device__ __forceinline__ void fitq_packed_decode(
    const uint32_t* __restrict__ raw, int8_t* __restrict__ B, int tid
) {
    const int W = (MODE == 0) ? 32 : ((MODE == 3) ? 24 : 16);
    const int tl = tid >> 4;       // 16개 (16N x 16K) 타일
    const int r = tid & 15;        // 타일 내 16행 중 1행
    const uint32_t* tile = raw + tl * W;
    uint4 o;
    if (MODE == 3) {
        o.x = fitq_dec_t2_chunk(fitq_t3_window(tile, 4 * r + 0), 0);
        o.y = fitq_dec_t2_chunk(fitq_t3_window(tile, 4 * r + 1), 1);
        o.z = fitq_dec_t2_chunk(fitq_t3_window(tile, 4 * r + 2), 2);
        o.w = fitq_dec_t2_chunk(fitq_t3_window(tile, 4 * r + 3), 3);
        const int brow3 = (tl >> 1) * 16 + r;
        const int bcol3 = (tl & 1) * 16;
        *reinterpret_cast<uint4*>(B + brow3 * FITQ_B_ROW_BYTES + bcol3) = o;
        return;
    }
    const uint32_t wprev = tile[(r + 15) & 15];
    const uint32_t wcur = tile[r];
    const uint32_t x0 = (wprev << 8) | (wcur >> 24);
    const uint32_t x1 = (wprev << 16) | (wcur >> 16);
    const uint32_t x2 = (wprev << 24) | (wcur >> 8);
    if (MODE == 0) {
        const uint32_t wf = tile[16 + r];
        o.x = fitq_dec_t4_chunk(x0, wf, 0);
        o.y = fitq_dec_t4_chunk(x1, wf, 1);
        o.z = fitq_dec_t4_chunk(x2, wf, 2);
        o.w = fitq_dec_t4_chunk(wcur, wf, 3);
    } else {
        o.x = fitq_dec_t2_chunk(x0, 0);
        o.y = fitq_dec_t2_chunk(x1, 1);
        o.z = fitq_dec_t2_chunk(x2, 2);
        o.w = fitq_dec_t2_chunk(wcur, 3);
    }
    const int brow = (tl >> 1) * 16 + r;
    const int bcol = (tl & 1) * 16;
    *reinterpret_cast<uint4*>(B + brow * FITQ_B_ROW_BYTES + bcol) = o;
}

__device__ __forceinline__ void fitq_mma_k32(
    int32_t acc[2][4], const int8_t* __restrict__ Ap, const int8_t* __restrict__ Bp,
    int warp, int g, int t
) {
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(Ap + g * FITQ_A_ROW_BYTES + 4 * t);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(Ap + (g + 8) * FITQ_A_ROW_BYTES + 4 * t);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(Ap + g * FITQ_A_ROW_BYTES + 16 + 4 * t);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(Ap + (g + 8) * FITQ_A_ROW_BYTES + 16 + 4 * t);
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int ncol = warp * 16 + nt * 8;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(Bp + (ncol + g) * FITQ_B_ROW_BYTES + 4 * t);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(Bp + (ncol + g) * FITQ_B_ROW_BYTES + 16 + 4 * t);
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(acc[nt][0]), "+r"(acc[nt][1]), "+r"(acc[nt][2]), "+r"(acc[nt][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
}

__device__ __forceinline__ void fitq_mma_k32_k128(
    int32_t acc[2][4], const int8_t* __restrict__ Ap, const int8_t* __restrict__ Bp,
    int seg, int warp, int g, int t
) {
    const int8_t* Aseg = Ap + seg * FitqPlain128Smem::A_SEG_BYTES;
    const int8_t* Bseg = Bp + seg * 32;
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(
        Aseg + g * FitqPlain128Smem::A_ROW_BYTES + 4 * t);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(
        Aseg + (g + 8) * FitqPlain128Smem::A_ROW_BYTES + 4 * t);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(
        Aseg + g * FitqPlain128Smem::A_ROW_BYTES + 16 + 4 * t);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(
        Aseg + (g + 8) * FitqPlain128Smem::A_ROW_BYTES + 16 + 4 * t);
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int ncol = warp * 16 + nt * 8;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
            Bseg + (ncol + g) * FitqPlain128Smem::B_ROW_BYTES + 4 * t);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(
            Bseg + (ncol + g) * FitqPlain128Smem::B_ROW_BYTES + 16 + 4 * t);
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(acc[nt][0]), "+r"(acc[nt][1]), "+r"(acc[nt][2]), "+r"(acc[nt][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
}

__device__ __forceinline__ void fitq_epilogue(
    const int32_t acc[2][4], float* __restrict__ C,
    const float* __restrict__ scale, const int32_t* __restrict__ suma,
    const float* __restrict__ srow, const uint32_t* __restrict__ out_signs,
    float* __restrict__ out, int M, int N, int m0, int n0, int c256_eff, int rot_out,
    int tid_ep, bool active
) {
    const int tid = tid_ep;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const float c256f = (float)c256_eff;

    if (active) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int ncol = warp * 16 + nt * 8 + 2 * t;
            const int r0 = g, r1 = g + 8;
            const float sc0 = scale[r0], sc1 = scale[r1];
            const float su0 = (float)suma[r0], su1 = (float)suma[r1];
            const float sr0 = srow[ncol], sr1 = srow[ncol + 1];
            C[r0 * 128 + ncol] = (256.0f * (float)acc[nt][0] - c256f * su0) * sc0 * sr0;
            C[r0 * 128 + ncol + 1] = (256.0f * (float)acc[nt][1] - c256f * su0) * sc0 * sr1;
            C[r1 * 128 + ncol] = (256.0f * (float)acc[nt][2] - c256f * su1) * sc1 * sr0;
            C[r1 * 128 + ncol + 1] = (256.0f * (float)acc[nt][3] - c256f * su1) * sc1 * sr1;
        }
    }
    __syncthreads();

    const float inv = (rot_out > 1) ? fitq_inv_sqrt_block(rot_out) : 1.0f;
#pragma unroll
    for (int rr = 0; rr < 2 && active; ++rr) {
        const int row = warp * 2 + rr;
        const int gm = m0 + row;
        const float4 v = reinterpret_cast<const float4*>(&C[row * 128])[lane];
        float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
        if (rot_out >= 2) {
            const float u0 = v0, u1 = v1;
            v0 = u0 + u1; v1 = u0 - u1;
            const float u2 = v2, u3 = v3;
            v2 = u2 + u3; v3 = u2 - u3;
        }
        if (rot_out >= 4) {
            const float u0 = v0, u2 = v2;
            v0 = u0 + u2; v2 = u0 - u2;
            const float u1 = v1, u3 = v3;
            v1 = u1 + u3; v3 = u1 - u3;
        }
        if (rot_out >= 8) fitq_fht_warp_stage<1>(v0, v1, v2, v3, lane);
        if (rot_out >= 16) fitq_fht_warp_stage<2>(v0, v1, v2, v3, lane);
        if (rot_out >= 32) fitq_fht_warp_stage<4>(v0, v1, v2, v3, lane);
        if (rot_out >= 64) fitq_fht_warp_stage<8>(v0, v1, v2, v3, lane);
        if (rot_out >= 128) fitq_fht_warp_stage<16>(v0, v1, v2, v3, lane);
        v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;

        const int col0 = n0 + 4 * lane;
        if (rot_out > 1 && out_signs && col0 < N) {
            const uint32_t sb = out_signs[col0 >> 5];
            const int sh = col0 & 31;
            if ((sb >> (sh + 0)) & 1u) v0 = -v0;
            if ((sb >> (sh + 1)) & 1u) v1 = -v1;
            if ((sb >> (sh + 2)) & 1u) v2 = -v2;
            if ((sb >> (sh + 3)) & 1u) v3 = -v3;
        }
        if (gm < M) {
            const size_t base = (size_t)gm * N + col0;
            if ((N & 3) == 0 && col0 + 3 < N) {
                *reinterpret_cast<float4*>(out + base) = make_float4(v0, v1, v2, v3);
            } else {
                const float vals[4] = {v0, v1, v2, v3};
                for (int j = 0; j < 4; ++j) {
                    if (col0 + j < N) out[base + j] = vals[j];
                }
            }
        }
    }
}

template <int MODE, bool ALIGNED>
__device__ __forceinline__ void fitq_packed_gemm_main(
    FitqPackedSmem<MODE, 4>& sm,
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const void* __restrict__ weights,
    const uint16_t* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float* __restrict__ out, int M, int N, int K, float unit, int rot_out
) {
    constexpr int STAGES = 4;
    constexpr int RING = STAGES - 1;
    constexpr int RAW_WORDS = (MODE == 0) ? 512 : ((MODE == 3) ? 384 : 256);
    constexpr int W = (MODE == 0) ? 32 : ((MODE == 3) ? 24 : 16);
    constexpr int c256_eff = (MODE == 0) ? 7296 : ((MODE == 1 || MODE == 3) ? -421 : 0);
    const float eff_unit = (MODE == 2) ? 1.0f : unit;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = blockIdx.x * 128;
    const int m0 = blockIdx.y * 16;
    const int num = (K + 31) >> 5;

    if (tid < 16) {
        const int r = m0 + tid;
        if (r < M) {
            sm.scale[tid] = (amax[r] / 127.0f) * eff_unit / 256.0f;
            sm.suma[tid] = sum_a[r];
        } else {
            sm.scale[tid] = 0.0f;
            sm.suma[tid] = 0;
        }
    }
    if (tid < 128) {
        const int gn = n0 + tid;
        sm.srow[tid] = (gn < N) ? __half2float(__ushort_as_half(s_row[gn])) : 0.0f;
    }

    const uint32_t* streams = reinterpret_cast<const uint32_t*>(weights);
    const int Ktiles = K >> 4;
    const bool b_active = (MODE == 0) ? (tid < 128) : ((MODE == 3) ? (tid < 96) : (tid < 64));
    const int tl = (MODE == 0) ? (tid >> 3) : ((MODE == 3) ? (tid / 6) : (tid >> 2));
    const int chunk = (MODE == 0) ? (tid & 7) : ((MODE == 3) ? (tid % 6) : (tid & 3));
    const int gg = tl >> 1;
    const int tj = tl & 1;
    const int grow = n0 + (gg << 4);
    const bool b_tile_ok = grow < N;
    const uint32_t* b_src0 = streams +
        ((b_tile_ok ? ((size_t)(grow >> 4) * Ktiles + tj) * W : 0) + (chunk << 2));
    const uint32_t* b_src = b_src0;
    int b_rem = K - (tj << 4);
    const uint32_t b_dst_base =
        fitq_smem_u32(&sm.u.p.raw[0][0]) + (uint32_t)((tl * W + (chunk << 2)) * 4);

    const int a_row = tid >> 1;
    const int a_half = tid & 1;
    const bool a_active = tid < 32;
    const bool a_tile_ok = a_active && (m0 + a_row < M);
    const int8_t* a_src_base = a_tile_ok
        ? a + (size_t)(m0 + a_row) * K + (a_half << 4) : a;
    const int8_t* a_src = a_src_base;
    int a_rem = K - (a_half << 4);
    const uint32_t a_dst_base =
        fitq_smem_u32(&sm.u.p.A[0][0]) + (uint32_t)(a_row * FITQ_A_ROW_BYTES + (a_half << 4));

    int issue_s = 0;
    auto issue_next = [&]() {
        const int slot = issue_s & (STAGES - 1);
        if (ALIGNED) {
            if (b_active) {
                fitq_cp_async16_addr(
                    b_dst_base + (uint32_t)(slot * (RAW_WORDS * 4)), b_src, 16u);
                b_src += (2 * W);
            }
            if (a_active && a_tile_ok) {
                fitq_cp_async16_addr(
                    a_dst_base + (uint32_t)(slot * FITQ_A_STAGE_BYTES), a_src, 16u);
                a_src += 32;
            }
        } else {
            if (b_active) {
                const uint32_t bytes = (b_tile_ok && b_rem >= 16) ? 16u : 0u;
                const uint32_t da = b_dst_base + (uint32_t)(slot * (RAW_WORDS * 4));
                const void* src = bytes ? (const void*)b_src : (const void*)streams;
                fitq_cp_async16_addr(da, src, bytes);
                if (b_tile_ok) b_src += (2 * W);
            }
            if (a_active) {
                const uint32_t bytesA = (a_tile_ok && a_rem >= 16) ? 16u : 0u;
                const uint32_t da = a_dst_base + (uint32_t)(slot * FITQ_A_STAGE_BYTES);
                const void* srcA = bytesA ? (const void*)a_src : (const void*)a;
                fitq_cp_async16_addr(da, srcA, bytesA);
                if (a_tile_ok) a_src += 32;
            }
        }
        fitq_cp_commit();
        issue_s++;
        if (!ALIGNED) {
            b_rem -= 32;
            a_rem -= 32;
        }
    };

    const int pre = (num < RING) ? num : RING;
    for (int s = 0; s < pre; ++s) issue_next();

    int32_t acc[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0;

    for (int it = 0; it < num; ++it) {
        if (it + RING < num) fitq_cp_wait<RING - 1>();
        else fitq_cp_wait<0>();
        __syncthreads();
        if (it + RING < num) issue_next();
        const int slot = it & (STAGES - 1);
        fitq_packed_decode<MODE>(&sm.u.p.raw[slot][0], &sm.u.p.B[0], tid);
        asm volatile("" ::: "memory");
        fitq_mma_k32(acc, &sm.u.p.A[slot][0], &sm.u.p.B[0], warp, g, t);
    }
    __syncthreads();
    fitq_epilogue(acc, sm.u.C, sm.scale, sm.suma, sm.srow, out_signs, out,
                  M, N, m0, n0, c256_eff, rot_out, threadIdx.x, true);
}

template <bool KFAST>
__device__ __forceinline__ void fitq_plain8_gemm_main(
    FitqPlainSmem<4>& sm,
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint8_t* __restrict__ u8,
    const uint16_t* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float* __restrict__ out, int M, int N, int K, int rot_out
) {
    constexpr int STAGES = 4;
    constexpr int RING = STAGES - 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = blockIdx.x * 128;
    const int m0 = blockIdx.y * 16;
    const int num = (K + 31) >> 5;

    if (tid < 16) {
        const int r = m0 + tid;
        if (r < M) {
            sm.scale[tid] = (amax[r] / 127.0f) / 256.0f;
            sm.suma[tid] = sum_a[r];
        } else {
            sm.scale[tid] = 0.0f;
            sm.suma[tid] = 0;
        }
    }
    if (tid < 128) {
        const int gn = n0 + tid;
        sm.srow[tid] = (gn < N) ? __half2float(__ushort_as_half(s_row[gn])) : 0.0f;
    }

    const int row = tid >> 1;
    const int half = tid & 1;
    const int grow = n0 + row;
    const bool b_tile_ok = grow < N;
    const uint8_t* u_src = b_tile_ok
        ? u8 + (size_t)grow * K + (half << 4) : u8;
    int b_rem = K - (half << 4);
    const uint32_t b_dst_base = fitq_smem_u32(&sm.u.p.B[0][0]) +
        (uint32_t)(row * FITQ_B_ROW_BYTES + (half << 4));

    const int a_row = tid >> 1;
    const int a_half = tid & 1;
    const bool a_active = tid < 32;
    const bool a_tile_ok = a_active && (m0 + a_row < M);
    const int8_t* a_src = a_tile_ok
        ? a + (size_t)(m0 + a_row) * K + (a_half << 4) : a;
    int a_rem = K - (a_half << 4);
    const uint32_t a_dst_base =
        fitq_smem_u32(&sm.u.p.A[0][0]) + (uint32_t)(a_row * FITQ_A_ROW_BYTES + (a_half << 4));

    int issue_s = 0;
    auto issue_next = [&]() {
        const int slot = issue_s & (STAGES - 1);
        if (KFAST) {
            const uint32_t bytes = b_tile_ok ? 16u : 0u;
            const void* src = b_tile_ok ? (const void*)u_src : (const void*)u8;
            fitq_cp_async16_addr(
                b_dst_base + (uint32_t)(slot * (128 * FITQ_B_ROW_BYTES)), src, bytes);
            if (b_tile_ok) u_src += 32;
            if (a_active && a_tile_ok) {
                fitq_cp_async16_addr(
                    a_dst_base + (uint32_t)(slot * FITQ_A_STAGE_BYTES), a_src, 16u);
                a_src += 32;
            }
        } else {
            const uint32_t bytes = (b_tile_ok && b_rem >= 16) ? 16u : 0u;
            const void* src = bytes ? (const void*)u_src : (const void*)u8;
            fitq_cp_async16_addr(
                b_dst_base + (uint32_t)(slot * (128 * FITQ_B_ROW_BYTES)), src, bytes);
            if (b_tile_ok) u_src += 32;
            if (a_active) {
                const uint32_t bytesA = (a_tile_ok && a_rem >= 16) ? 16u : 0u;
                const void* srcA = bytesA ? (const void*)a_src : (const void*)a;
                fitq_cp_async16_addr(
                    a_dst_base + (uint32_t)(slot * FITQ_A_STAGE_BYTES), srcA, bytesA);
                if (a_tile_ok) a_src += 32;
            }
        }
        fitq_cp_commit();
        issue_s++;
        if (!KFAST) {
            b_rem -= 32;
            a_rem -= 32;
        }
    };

    const int pre = (num < RING) ? num : RING;
    for (int s = 0; s < pre; ++s) issue_next();

    int32_t acc[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0;

    for (int it = 0; it < num; ++it) {
        if (it + RING < num) fitq_cp_wait<RING - 1>();
        else fitq_cp_wait<0>();
        __syncthreads();
        if (it + RING < num) issue_next();
        const int slot = it & (STAGES - 1);
        uint4* bp = reinterpret_cast<uint4*>(
            &sm.u.p.B[slot][row * FITQ_B_ROW_BYTES + (half << 4)]);
        uint4 bv = *bp;
        bv.x ^= 0x80808080u; bv.y ^= 0x80808080u;
        bv.z ^= 0x80808080u; bv.w ^= 0x80808080u;
        *bp = bv;
        asm volatile("" ::: "memory");
        fitq_mma_k32(acc, &sm.u.p.A[slot][0], &sm.u.p.B[slot][0], warp, g, t);
    }
    __syncthreads();
    fitq_epilogue(acc, sm.u.C, sm.scale, sm.suma, sm.srow, out_signs, out,
                         M, N, m0, n0, 0, rot_out, threadIdx.x, true);
}

template <int MODE, int STAGES>
struct FitqPacked128Smem {
    static constexpr int RAW_WORDS = MODE == 0 ? 2048 : (MODE == 3 ? 1536 : 1024);
    static constexpr int A_STAGE_BYTES = 16 * 128;
    union U {
        struct P {
            alignas(16) uint32_t raw[STAGES][RAW_WORDS];
            alignas(16) int8_t A[4][A_STAGE_BYTES];
#if FITQ_T4_LUT
            uint32_t lut[MODE == 0 ? 1024 : 1];
#endif
        } p;
        struct End {
            alignas(16) float C[16 * 128];
            float srow[128];
            float scale[16];
            int32_t suma[16];
            int is_last;
        } end;
    } u;
};

template <int MODE, int STAGES>
__device__ __forceinline__ void fitq_mma_direct(
    int32_t acc[2][4], const FitqPacked128Smem<MODE, STAGES>& sm, int slot, int aslot,
    int warp, int g, int t
) {
    constexpr int stride = MODE == 0 ? 128 : 64;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint32_t* raw = sm.u.p.raw[slot] + (warp * 2 + h) * stride + t * 8;
        const int off = g * 128 + ((h ^ (g & 1)) * 64 + t * 16);
        const uint4 a = *reinterpret_cast<const uint4*>(sm.u.p.A[aslot] + off);
        const uint4 b = *reinterpret_cast<const uint4*>(sm.u.p.A[aslot] + off + 1024);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int r = n * 8 + g, prev = (r + 15) & 15;
            uint32_t q[4];
            if (MODE == 3) {
                // t3: 타일 t(=K 16열 묶음)는 raw에 24워드 연속 배치(first*24). 행 r의 4창을 직접 추출.
                const uint32_t* tile3 = sm.u.p.raw[slot] + ((warp * 2 + h) * 4 + t) * 24;
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    q[c] = fitq_dec_t2_chunk(fitq_t3_window(tile3, 4 * r + c), c);
            } else {
            uint32_t x = raw[n * 32 + g], y = raw[(prev >> 3) * 32 + (prev & 7)];
            const uint32_t wf = MODE == 0 ? raw[64 + n * 32 + g] : 0;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t v = c == 3 ? x : __funnelshift_l(x, y, 8 * (c + 1));
#if FITQ_T4_LUT
                if (MODE == 0) {
                    const uint32_t f = wf >> (2*c);
                    const int lo = (f & 3) | ((f >> 6) & 12);
                    const int hi = ((f >> 16) & 3) | ((f >> 22) & 12);
                    const uint32_t* table = sm.u.p.lut + (threadIdx.x & 31);
                    q[c] = fitq_dec_t4_chunk(v, 0, c) + table[lo*32] + table[512+hi*32];
                } else
#endif
                q[c] = MODE == 0 ? fitq_dec_t4_chunk(v, wf, c) : fitq_dec_t2_chunk(v, c);
            }
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(acc[n][0]), "+r"(acc[n][1]), "+r"(acc[n][2]), "+r"(acc[n][3])
                    : "r"(i ? a.z : a.x), "r"(i ? b.z : b.x), "r"(i ? a.w : a.y),
                      "r"(i ? b.w : b.y), "r"(q[i*2]), "r"(q[i*2+1]));
            }
        }
    }
}

// LM-head 융합 에필로그 인자(plain8/t4 공용). out/block_max는 nullptr이면 생략한다.
struct FitqLmArgs {
    float* block_max_v;
    uint32_t* block_max_i;
    int vocab;
    float logit_scale;
    float logit_cap;
};

// 누산기 -> (256*acc - c256_eff*sum_a)*scale*s_row -> logit_scale/softcap -> 로짓 기록 + 블록별 argmax.
// C는 16x128 float 공유 버퍼. 호출 전에 scale/suma/srow가 채워져 있고 __syncthreads()가 끝나 있어야 한다.
__device__ __forceinline__ void fitq_lmhead_epilogue(
    const int32_t acc[2][4], float* __restrict__ C,
    const float* __restrict__ scale, const int32_t* __restrict__ suma,
    const float* __restrict__ srow, int c256_eff,
    float* __restrict__ out, const FitqLmArgs lm, int M, int N, int m0, int n0
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const float c256f = (float)c256_eff;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int ncol = warp * 16 + nt * 8 + 2 * t;
        const int r0 = g, r1 = g + 8;
        const float sc0 = scale[r0], sc1 = scale[r1];
        const float su0 = (float)suma[r0], su1 = (float)suma[r1];
        const float sr0 = srow[ncol], sr1 = srow[ncol + 1];
        C[r0 * 128 + ncol] = (256.0f * (float)acc[nt][0] - c256f * su0) * sc0 * sr0;
        C[r0 * 128 + ncol + 1] = (256.0f * (float)acc[nt][1] - c256f * su0) * sc0 * sr1;
        C[r1 * 128 + ncol] = (256.0f * (float)acc[nt][2] - c256f * su1) * sc1 * sr0;
        C[r1 * 128 + ncol + 1] = (256.0f * (float)acc[nt][3] - c256f * su1) * sc1 * sr1;
    }
    __syncthreads();
    const float logit_cap = lm.logit_cap;
    const float inv_cap = (logit_cap > 0.0f) ? (1.0f / logit_cap) : 0.0f;
    const float neg_inf = __int_as_float(0xff800000);
    const int col0 = n0 + 4 * lane;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int row = warp * 2 + rr;
        const int gm = m0 + row;
        if (gm >= M) continue;
        const float4 fv = reinterpret_cast<const float4*>(&C[row * 128])[lane];
        float vals[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float y = vals[q] * lm.logit_scale;
            vals[q] = (logit_cap > 0.0f) ? (logit_cap * tanhf(y * inv_cap)) : y;
        }
        if (out != nullptr) {
            const size_t base = (size_t)gm * N + col0;
            if ((N & 3) == 0 && col0 + 3 < N) {
                *reinterpret_cast<float4*>(out + base) = make_float4(vals[0], vals[1], vals[2], vals[3]);
            } else {
                for (int q = 0; q < 4; ++q) if (col0 + q < N) out[base + q] = vals[q];
            }
        }
        if (lm.block_max_v != nullptr && lm.block_max_i != nullptr) {
            float bv = neg_inf;
            uint32_t bi = 0xFFFFFFFFu;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int cid = col0 + q;
                if (cid < lm.vocab) {
                    const float vv = (vals[q] != vals[q]) ? neg_inf : vals[q];
                    if (vv > bv || (vv == bv && (uint32_t)cid < bi)) { bv = vv; bi = (uint32_t)cid; }
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, o);
                const uint32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                const size_t idx = (size_t)gm * gridDim.x + blockIdx.x;
                lm.block_max_v[idx] = bv;
                lm.block_max_i[idx] = bi;
            }
        }
    }
}

template <int MODE, int STAGES, bool WSPLIT, bool LMHEAD = false>
__device__ __forceinline__ void fitq_packed_gemm_main_k128(
    FitqPacked128Smem<MODE, STAGES>& sm,
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const void* __restrict__ weights,
    const uint16_t* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float* __restrict__ out, int M, int N, int K, float unit, int rot_out,
    int32_t* __restrict__ workspace, uint32_t* __restrict__ counters,
    int n_tile, int tile_id, const FitqLmArgs lm = FitqLmArgs()
) {
    constexpr int W = (MODE == 0) ? 32 : ((MODE == 3) ? 24 : 16);
    constexpr int RAW_WORDS = FitqPacked128Smem<MODE, STAGES>::RAW_WORDS;
#if FITQ_T4_LUT
    if (MODE == 0) {
#pragma unroll
        for (int i = threadIdx.x; i < 1024; i += 256) {
            const int pair = i >> 5;
            sm.u.p.lut[i] = (((pair & 3u) << 2) | ((pair & 12u) << 8)) << ((pair >> 4) * 16);
        }
    }
#endif
    constexpr int c256_eff = (MODE == 0) ? 7296 : ((MODE == 1 || MODE == 3) ? -421 : 0);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = n_tile * 128;
    const int m0 = blockIdx.y * 16;
    const int total_stages = K >> 7;
    int stage_begin = 0;
    int num = total_stages;
    if (WSPLIT) {
        const int splits = gridDim.z;
        stage_begin = total_stages * (int)blockIdx.z / splits;
        const int stage_end = total_stages * ((int)blockIdx.z + 1) / splits;
        num = stage_end - stage_begin;
    }

    const uint32_t* streams = reinterpret_cast<const uint32_t*>(weights);
    const int Ktiles = K >> 4;
    // 4타일의 같은 종류 8행씩을 32뱅크에 분산한다.
    // t3: 타일(96B=6x16B)당 복사 6건. B는 워프 전용이므로 워프가 자기 8타일(48건)만 적재한다
    // (lane 0..31 + lane 0..15가 두 번째 건). 홀수 단계는 __syncwarp만 쓰기 때문.
    const int chunk = (MODE == 3) ? (lane % 6) : (tid % (W / 4));
    const int tile = (MODE == 3) ? (warp * 8 + lane / 6) : (tid / (W / 4));
    const int first = MODE == 0 ? (tile / 4) * 8 + tile % 4 : tile;
    const uint32_t* bsrc0 = streams + (((size_t)(n0 >> 4) * Ktiles +
        (first >> 3) * Ktiles + (first & 7) + stage_begin * 8) * W + chunk * 4);
    const uint32_t bdst0 = fitq_smem_u32(sm.u.p.raw[0]) + 4 * (MODE == 3
        ? (first * 24 + chunk * 4)
        : ((first >> 2) * 4 * W + (chunk >> 1) * 32 + (first & 3) * 8 + (chunk & 1) * 4));
    // t3 두 번째 복사 건: idx = lane + 32 (< 48 <=> lane < 16)
    const int idx2 = lane + 32;
    const int chunk2 = idx2 % 6;
    const int first2 = warp * 8 + idx2 / 6;
    const bool has2 = (MODE == 3) && (lane < 16);
    const uint32_t* bsrc1 = streams + (((size_t)(n0 >> 4) * Ktiles +
        (first2 >> 3) * Ktiles + (first2 & 7) + stage_begin * 8) * W + chunk2 * 4);
    const uint32_t bdst1 = fitq_smem_u32(sm.u.p.raw[0]) + 4 * (first2 * 24 + chunk2 * 4);
    // LM-head: N이 128의 배수가 아니면 마지막 블록의 범위 밖 타일 행은 0으로 채운다.
    const bool b_ok = !LMHEAD || (n0 + (first >> 3) * 16 < N);
    const int arow = (tid >> 3) & 15;
    const int achunk = tid & 7;
    const bool valid = m0 + arow < M;
    const int8_t* ax = a + (valid ? m0 + arow : 0)*K + achunk*16 + stage_begin*128;
    const uint32_t ad = fitq_smem_u32(sm.u.p.A) + (arow * 128 + ((achunk ^ ((arow & 1) * 4)) << 4));
    // B는 워프 전용이다. A는 짝수 단계에서 2개씩 발행하고 다음 짝수
    // 단계의 블록 장벽에서 가시성을 보장한다. 홀수 단계는 워프 동기화만 필요하다.
    auto pair_a = [&](int i) {
        const int j = i + (tid >> 7);
        if (j < num) fitq_cp_async16_addr(ad + (j & 3)*FitqPacked128Smem<MODE, STAGES>::A_STAGE_BYTES,
                                         ax + j*128, valid ? 16u : 0u);
    };
    pair_a(0);
    int issue_s = 0;
    auto issue_next = [&]() {
        const int slot = issue_s & (STAGES - 1);
        const uint32_t bstage = (uint32_t)(slot * (RAW_WORDS * 4));
        if (MODE == 0) {
            const uint32_t nb = b_ok ? 16u : 0u;
            const uint32_t* s0 = b_ok ? bsrc0 : streams;
            fitq_cp_async16_addr(bdst0 + bstage, s0, nb);
            fitq_cp_async16_addr(bdst0 + 4 * W * 4 + bstage, b_ok ? bsrc0 + 4 * W : streams, nb);
            bsrc0 += 8 * W;
        } else if (MODE == 3) {
            fitq_cp_async16_addr(bdst0 + bstage, bsrc0, 16u);
            bsrc0 += 8 * W;
            if (has2) {
                fitq_cp_async16_addr(bdst1 + bstage, bsrc1, 16u);
            }
            bsrc1 += 8 * W;
        } else {
            fitq_cp_async16_addr(bdst0 + bstage, bsrc0, 16u);
            bsrc0 += 8 * W;
        }
        fitq_cp_commit();
        issue_s++;
    };

    int32_t acc[2][4] = {};
    if (num) issue_next();
    for (int it = 0; it < num; ++it) {
        fitq_cp_wait<0>();
        if ((it & 1) == 0) {
            __syncthreads();
            pair_a(it + 2);
        } else __syncwarp();
        if (it + 1 < num) issue_next();
        fitq_mma_direct(acc, sm, it & (STAGES-1), it & 3, warp, g, t);
    }
    // 24 KiB 한도 안에서 4 CTA를 유지하기 위해 에필로그가 복사 버퍼를 재사용한다.
    __syncthreads();
    if (tid < 16) {
        const int r = m0 + tid;
        if (r < M) {
            sm.u.end.scale[tid] = (amax[r] / 127.0f) * unit / 256.0f;
            sm.u.end.suma[tid] = sum_a[r];
        } else {
            sm.u.end.scale[tid] = 0.0f;
            sm.u.end.suma[tid] = 0;
        }
    }
    if (tid < 128) {
        const int gn = n0 + tid;
        sm.u.end.srow[tid] = (gn < N) ? __half2float(__ushort_as_half(s_row[gn])) : 0.0f;
    }

    if (!WSPLIT) {
        __syncthreads();
        if (LMHEAD) {
            fitq_lmhead_epilogue(acc, sm.u.end.C, sm.u.end.scale, sm.u.end.suma, sm.u.end.srow,
                                 c256_eff, out, lm, M, N, m0, n0);
            return;
        }
        fitq_epilogue(acc, sm.u.end.C, sm.u.end.scale, sm.u.end.suma, sm.u.end.srow, out_signs, out,
                             M, N, m0, n0, c256_eff, rot_out, threadIdx.x, true);
        return;
    }
    // CTA의 쓰기는 블록 배리어로 모으고 카운터 한 곳에서만 GPU 범위로 공개한다.
    // 마지막 CTA는 자신의 누산기를 유지하고 다른 분할만 읽는다.
    const int splits = gridDim.z, self = blockIdx.z;
    const int ltid = threadIdx.x;
    // 카운터가 마지막 도착 시 0으로 돌아간다. 흔한 2·3분할은 루프 없이 읽는다.
    int4* ws = reinterpret_cast<int4*>(workspace) + (size_t)tile_id * splits * 512 + ltid;
#pragma unroll
    for (int n = 0; n < 2; ++n)
        ws[self * 512 + n * 256] = make_int4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
    __syncthreads();
    if (!ltid) {
        uint32_t old;
        asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
            : "=r"(old) : "l"(counters + tile_id), "r"(splits - 1) : "memory");
        sm.u.end.is_last = old == (uint32_t)(splits - 1);
    }
    __syncthreads();
    if (!sm.u.end.is_last) return;
    auto add = [&](int sp) {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int4 v = __ldcg(ws + sp * 512 + n * 256);
            acc[n][0] += v.x; acc[n][1] += v.y; acc[n][2] += v.z; acc[n][3] += v.w;
        }
    };
    if (splits == 2) add(1-self);
    else if (splits == 3) {
        add(self == 0 ? 2 : 0);
        add(self == 1 ? 2 : 1);
    } else {
#pragma unroll 2
        for (int i = 0; i < splits - 1; ++i) add(i < self ? i : i + 1);
    }
    fitq_epilogue(acc, sm.u.end.C, sm.u.end.scale, sm.u.end.suma, sm.u.end.srow, out_signs, out,
                         M, N, m0, n0, c256_eff, rot_out, ltid, true);
}

template <bool WSPLIT>
__device__ __forceinline__ void fitq_plain8_gemm_main_k128(
    FitqPlain128Smem& sm,
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint8_t* __restrict__ u8,
    const uint16_t* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float* __restrict__ out, int M, int N, int K, int rot_out,
    int32_t* __restrict__ workspace, uint32_t* __restrict__ counters
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = blockIdx.x * 128;
    const int m0 = blockIdx.y * 16;
    int stage_begin = 0;
    int num = K >> 7;
    if (WSPLIT) {
        const int total_stages = K >> 7;
        const int splits = gridDim.z;
        stage_begin = (int)(((long long)total_stages * blockIdx.z) / splits);
        const int stage_end = (int)(((long long)total_stages * (blockIdx.z + 1)) / splits);
        num = stage_end - stage_begin;
    }

    if (tid < 16) {
        const int r = m0 + tid;
        if (r < M) {
            sm.scale[tid] = (amax[r] / 127.0f) / 256.0f;
            sm.suma[tid] = sum_a[r];
        } else {
            sm.scale[tid] = 0.0f;
            sm.suma[tid] = 0;
        }
    }
    if (tid < 128) {
        const int gn = n0 + tid;
        sm.srow[tid] = (gn < N) ? __half2float(__ushort_as_half(s_row[gn])) : 0.0f;
    }

    const int chunk = lane & 7;
    const int lane_row = lane >> 3;
    const int brow0 = warp * 16 + lane_row;
    const uint8_t* bsrc0 = u8;
    const uint8_t* bsrc1 = u8;
    const uint8_t* bsrc2 = u8;
    const uint8_t* bsrc3 = u8;
    bool bvalid0 = (n0 + brow0 < N);
    bool bvalid1 = (n0 + brow0 + 4 < N);
    bool bvalid2 = (n0 + brow0 + 8 < N);
    bool bvalid3 = (n0 + brow0 + 12 < N);
    const size_t kofs = (size_t)stage_begin * 128;
    if (bvalid0) bsrc0 = u8 + (size_t)(n0 + brow0) * K + (chunk << 4) + kofs;
    if (bvalid1) bsrc1 = u8 + (size_t)(n0 + brow0 + 4) * K + (chunk << 4) + kofs;
    if (bvalid2) bsrc2 = u8 + (size_t)(n0 + brow0 + 8) * K + (chunk << 4) + kofs;
    if (bvalid3) bsrc3 = u8 + (size_t)(n0 + brow0 + 12) * K + (chunk << 4) + kofs;
    const uint32_t bdst0 = fitq_smem_u32(&sm.u.p.B[0][(brow0 + 0) * FitqPlain128Smem::B_ROW_BYTES + (chunk << 4)]);
    const uint32_t bdst1 = fitq_smem_u32(&sm.u.p.B[0][(brow0 + 4) * FitqPlain128Smem::B_ROW_BYTES + (chunk << 4)]);
    const uint32_t bdst2 = fitq_smem_u32(&sm.u.p.B[0][(brow0 + 8) * FitqPlain128Smem::B_ROW_BYTES + (chunk << 4)]);
    const uint32_t bdst3 = fitq_smem_u32(&sm.u.p.B[0][(brow0 + 12) * FitqPlain128Smem::B_ROW_BYTES + (chunk << 4)]);

    const bool a_active = tid < 128;
    const int arow = tid >> 3;
    const int achunk = tid & 7;
    const bool a_tile_ok = a_active && (m0 + arow < M);
    const int8_t* a_src = a_tile_ok
        ? a + (size_t)(m0 + arow) * K + (achunk << 4) + kofs : a;
    const uint32_t a_dst_base = fitq_smem_u32(&sm.u.p.A[0][0]) +
        (uint32_t)(arow * FitqPlain128Smem::A_ROW_BYTES +
                   (achunk >> 1) * FitqPlain128Smem::A_SEG_BYTES +
                   (achunk & 1) * 16);

    int issue_s = 0;
    auto issue_next = [&]() {
        const int slot = issue_s & 1;
        const uint32_t bstage = (uint32_t)(slot * FitqPlain128Smem::B_STAGE_BYTES);
        fitq_cp_async16_addr(bdst0 + bstage, bvalid0 ? (const void*)bsrc0 : (const void*)u8, bvalid0 ? 16u : 0u);
        fitq_cp_async16_addr(bdst1 + bstage, bvalid1 ? (const void*)bsrc1 : (const void*)u8, bvalid1 ? 16u : 0u);
        fitq_cp_async16_addr(bdst2 + bstage, bvalid2 ? (const void*)bsrc2 : (const void*)u8, bvalid2 ? 16u : 0u);
        fitq_cp_async16_addr(bdst3 + bstage, bvalid3 ? (const void*)bsrc3 : (const void*)u8, bvalid3 ? 16u : 0u);
        if (bvalid0) bsrc0 += 128;
        if (bvalid1) bsrc1 += 128;
        if (bvalid2) bsrc2 += 128;
        if (bvalid3) bsrc3 += 128;
        if (a_active) {
            fitq_cp_async16_addr(
                a_dst_base + (uint32_t)(slot * FitqPlain128Smem::A_STAGE_BYTES),
                a_tile_ok ? (const void*)a_src : (const void*)a,
                a_tile_ok ? 16u : 0u);
            if (a_tile_ok) a_src += 128;
        }
        fitq_cp_commit();
        issue_s++;
    };

    if (num > 0) issue_next();
    int32_t acc[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0;

    for (int it = 0; it < num; ++it) {
        fitq_cp_wait<0>();
        __syncthreads();
        if (it + 1 < num) issue_next();
        const int slot = it & 1;
        // 워프가 소유한 16개 B행을 제자리 ^0x80
        const int xr0 = warp * 16 + lane_row;
        uint4* p0 = reinterpret_cast<uint4*>(&sm.u.p.B[slot][(xr0 + 0) * FitqPlain128Smem::B_ROW_BYTES + (chunk << 4)]);
        uint4* p1 = reinterpret_cast<uint4*>(&sm.u.p.B[slot][(xr0 + 4) * FitqPlain128Smem::B_ROW_BYTES + (chunk << 4)]);
        uint4* p2 = reinterpret_cast<uint4*>(&sm.u.p.B[slot][(xr0 + 8) * FitqPlain128Smem::B_ROW_BYTES + (chunk << 4)]);
        uint4* p3 = reinterpret_cast<uint4*>(&sm.u.p.B[slot][(xr0 + 12) * FitqPlain128Smem::B_ROW_BYTES + (chunk << 4)]);
        uint4 v0 = *p0, v1 = *p1, v2 = *p2, v3 = *p3;
        v0.x ^= 0x80808080u; v0.y ^= 0x80808080u; v0.z ^= 0x80808080u; v0.w ^= 0x80808080u;
        v1.x ^= 0x80808080u; v1.y ^= 0x80808080u; v1.z ^= 0x80808080u; v1.w ^= 0x80808080u;
        v2.x ^= 0x80808080u; v2.y ^= 0x80808080u; v2.z ^= 0x80808080u; v2.w ^= 0x80808080u;
        v3.x ^= 0x80808080u; v3.y ^= 0x80808080u; v3.z ^= 0x80808080u; v3.w ^= 0x80808080u;
        *p0 = v0; *p1 = v1; *p2 = v2; *p3 = v3;
        asm volatile("" ::: "memory");
        const int8_t* Ap = &sm.u.p.A[slot][0];
        const int8_t* Bp = &sm.u.p.B[slot][0];
#pragma unroll
        for (int seg = 0; seg < 4; ++seg)
            fitq_mma_k32_k128(acc, Ap, Bp, seg, warp, g, t);
    }
    if (WSPLIT) {
        // split-K: 패킹 경로와 같은 워크스페이스 규약(타일당 splits×2048 int32).
        int32_t* accf = reinterpret_cast<int32_t*>(acc);
        const int tile_id = blockIdx.y * gridDim.x + blockIdx.x;
        const int splits = gridDim.z;
        int32_t* ws_tile = workspace + (size_t)tile_id * ((size_t)splits * 2048);
        int4* ws4 = reinterpret_cast<int4*>(ws_tile + (size_t)blockIdx.z * 2048);
        ws4[tid] = make_int4(accf[0], accf[1], accf[2], accf[3]);
        ws4[256 + tid] = make_int4(accf[4], accf[5], accf[6], accf[7]);
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const uint32_t old = atomicAdd(&counters[tile_id], 1u);
            sm.is_last = (old == (uint32_t)(splits - 1)) ? 1 : 0;
        }
        __syncthreads();
        if (!sm.is_last) return;
        if (tid == 0) counters[tile_id] = 0u;
        int4 sum0 = make_int4(0, 0, 0, 0), sum1 = make_int4(0, 0, 0, 0);
        for (int sp = 0; sp < splits; ++sp) {
            const int4* s4 = reinterpret_cast<const int4*>(ws_tile + (size_t)sp * 2048);
            const int4 x = __ldcg(&s4[tid]);
            const int4 y = __ldcg(&s4[256 + tid]);
            sum0.x += x.x; sum0.y += x.y; sum0.z += x.z; sum0.w += x.w;
            sum1.x += y.x; sum1.y += y.y; sum1.z += y.z; sum1.w += y.w;
        }
        accf[0] = sum0.x; accf[1] = sum0.y; accf[2] = sum0.z; accf[3] = sum0.w;
        accf[4] = sum1.x; accf[5] = sum1.y; accf[6] = sum1.z; accf[7] = sum1.w;
    }
    __syncthreads();
    fitq_epilogue(acc, sm.u.C, sm.scale, sm.suma, sm.srow, out_signs, out,
                         M, N, m0, n0, 0, rot_out, threadIdx.x, true);
}

extern "C" __global__ void fitq_packed_t4_mma_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float* __restrict__ out, int M, int N, int K, float unit, int rot_out
) {
    union AnySmem { FitqPacked128Smem<0, 2> k128; FitqPackedSmem<0, 4> k32; };
    __shared__ AnySmem sm;
    if (((K & 127) | (N & 127)) == 0)
        fitq_packed_gemm_main_k128<0, 2, false>(sm.k128, a, amax, sum_a, streams, s_row, out_signs, out, M, N, K, unit, rot_out, nullptr, nullptr,
            (int)blockIdx.x, 0);
    else if (((K & 31) | (N & 127)) == 0)
        fitq_packed_gemm_main<0, true>(sm.k32, a, amax, sum_a, streams, s_row, out_signs, out, M, N, K, unit, rot_out);
    else
        fitq_packed_gemm_main<0, false>(sm.k32, a, amax, sum_a, streams, s_row, out_signs, out, M, N, K, unit, rot_out);
}

extern "C" __global__ void fitq_packed_t2_mma_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float* __restrict__ out, int M, int N, int K, float unit, int rot_out
) {
    union AnySmem { FitqPacked128Smem<1, 2> k128; FitqPackedSmem<1, 4> k32; };
    __shared__ AnySmem sm;
    if (((K & 127) | (N & 127)) == 0)
        fitq_packed_gemm_main_k128<1, 2, false>(sm.k128, a, amax, sum_a, streams, s_row, out_signs, out, M, N, K, unit, rot_out, nullptr, nullptr,
            (int)blockIdx.x, 0);
    else if (((K & 31) | (N & 127)) == 0)
        fitq_packed_gemm_main<1, true>(sm.k32, a, amax, sum_a, streams, s_row, out_signs, out, M, N, K, unit, rot_out);
    else
        fitq_packed_gemm_main<1, false>(sm.k32, a, amax, sum_a, streams, s_row, out_signs, out, M, N, K, unit, rot_out);
}

extern "C" __global__ void fitq_packed_t3_mma_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float* __restrict__ out, int M, int N, int K, float unit, int rot_out
) {
    union AnySmem { FitqPacked128Smem<3, 2> k128; FitqPackedSmem<3, 4> k32; };
    __shared__ AnySmem sm;
    if (((K & 127) | (N & 127)) == 0)
        fitq_packed_gemm_main_k128<3, 2, false>(sm.k128, a, amax, sum_a, streams, s_row, out_signs, out, M, N, K, unit, rot_out, nullptr, nullptr,
            (int)blockIdx.x, 0);
    else if (((K & 31) | (N & 127)) == 0)
        fitq_packed_gemm_main<3, true>(sm.k32, a, amax, sum_a, streams, s_row, out_signs, out, M, N, K, unit, rot_out);
    else
        fitq_packed_gemm_main<3, false>(sm.k32, a, amax, sum_a, streams, s_row, out_signs, out, M, N, K, unit, rot_out);
}

extern "C" __global__ void fitq_packed_t3_mma_splitws_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float* __restrict__ out, int M, int N, int K, float unit, int rot_out,
    int32_t* __restrict__ workspace, uint32_t* __restrict__ counters
) {
    __shared__ FitqPacked128Smem<3, 2> sm;
    fitq_packed_gemm_main_k128<3, 2, true>(sm, a, amax, sum_a, streams, s_row, out_signs,
                                           out, M, N, K, unit, rot_out, workspace, counters,
                                           (int)blockIdx.x, (int)(blockIdx.y * gridDim.x + blockIdx.x));
}

// t4 LM-head(rot_out==1, K%128==0): plain8 lmhead와 같은 출력(softcap+블록 argmax) + t4 디코드.
// N%128 != 0(vocab 202048)이면 마지막 블록의 범위 밖 타일 행은 0 채움.
extern "C" __global__ void fitq_packed_t4_mma_lmhead_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row,
    float* __restrict__ out,
    float* __restrict__ block_max_v,
    uint32_t* __restrict__ block_max_i,
    int M, int N, int K, int vocab,
    float logit_scale, float logit_cap, float unit
) {
    __shared__ FitqPacked128Smem<0, 2> sm;
    FitqLmArgs lm;
    lm.block_max_v = block_max_v;
    lm.block_max_i = block_max_i;
    lm.vocab = vocab;
    lm.logit_scale = logit_scale;
    lm.logit_cap = logit_cap;
    fitq_packed_gemm_main_k128<0, 2, false, true>(sm, a, amax, sum_a, streams, s_row, nullptr, out,
                                                  M, N, K, unit, 1, nullptr, nullptr,
                                                  (int)blockIdx.x, 0, lm);
}

extern "C" __global__ void fitq_packed_t4_mma_splitws_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float* __restrict__ out, int M, int N, int K, float unit, int rot_out,
    int32_t* __restrict__ workspace, uint32_t* __restrict__ counters
) {
    __shared__ FitqPacked128Smem<0, 2> sm;
    fitq_packed_gemm_main_k128<0, 2, true>(sm, a, amax, sum_a, streams, s_row, out_signs,
                                           out, M, N, K, unit, rot_out, workspace, counters,
                                           (int)blockIdx.x, (int)(blockIdx.y * gridDim.x + blockIdx.x));
}

extern "C" __global__ void fitq_packed_t2_mma_splitws_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float* __restrict__ out, int M, int N, int K, float unit, int rot_out,
    int32_t* __restrict__ workspace, uint32_t* __restrict__ counters
) {
    __shared__ FitqPacked128Smem<1, 2> sm;
    fitq_packed_gemm_main_k128<1, 2, true>(sm, a, amax, sum_a, streams, s_row, out_signs,
                                           out, M, N, K, unit, rot_out, workspace, counters,
                                           (int)blockIdx.x, (int)(blockIdx.y * gridDim.x + blockIdx.x));
}

// 같은 입력 A(동일 K·동일 FHT 양자화)를 공유하는 T4 투영 최대 4개를 1회 launch로
// 처리한다(q+gate+k+v, gate+up). blockIdx.x를 텐서별 타일 구간으로 나눠
// 텐서마다 기존 k128 본체를 그대로 실행하므로 타일 단위 연산은 동일하고,
// int32 누산은 분할 수와 무관하게 정확해 출력이 비트 동일하다.
struct FitqGroupDesc {
    const uint32_t* streams;
    const uint16_t* s_row;
    const uint32_t* out_signs;
    float* out;
    int n;
    int tile_begin;
    float unit;
    int rot_out;
};

struct FitqGroupArgs {
    const int8_t* a;
    const float* amax;
    const int32_t* sum_a;
    int32_t* workspace;
    uint32_t* counters;
    int M;
    int K;
    int count;
    int slot_rows;  // 본체는 0, 드래프터는 투영마다 독립적인 입력 행 묶음
    FitqGroupDesc d[4];
};

template <int MODE, int STAGES, bool WSPLIT, bool DRAFT>
__device__ __forceinline__ void fitq_group_main(const FitqGroupArgs& p) {
    __shared__ FitqPacked128Smem<MODE, STAGES> sm;
    const int bx = (int)blockIdx.x;
    FitqGroupDesc d = p.d[0];
    int row = 0;
#pragma unroll
    for (int j = 1; j < (DRAFT ? 3 : 4); ++j) {
        if (j < p.count && bx >= p.d[j].tile_begin) {
            d = p.d[j];
            if (DRAFT) row = j * p.slot_rows;
        }
    }
    fitq_packed_gemm_main_k128<MODE, STAGES, WSPLIT>(
        sm, p.a + row*p.K, p.amax + row, p.sum_a + row, d.streams, d.s_row, d.out_signs, d.out,
        p.M, d.n, p.K, d.unit, d.rot_out, p.workspace, p.counters,
        bx - d.tile_begin, (int)(blockIdx.y * gridDim.x + blockIdx.x));
}

extern "C" __global__ void fitq_packed_t4_group_kernel(const FitqGroupArgs p) {
    fitq_group_main<0, 2, false, false>(p);
}

extern "C" __global__ void fitq_packed_t4_group_splitws_kernel(const FitqGroupArgs p) {
    fitq_group_main<0, 2, true, false>(p);
}

extern "C" __global__ void fitq_packed_t3_group_kernel(const FitqGroupArgs p) {
    fitq_group_main<3, 2, false, false>(p);
}

extern "C" __global__ void fitq_packed_t3_group_splitws_kernel(const FitqGroupArgs p) {
    fitq_group_main<3, 2, true, false>(p);
}

extern "C" __global__ void fitq_packed_t4_draft_gu_kernel(const FitqGroupArgs p) {
    fitq_group_main<0, 2, false, true>(p);
}

extern "C" __global__ void fitq_packed_t2_draft_gu_kernel(const FitqGroupArgs p) {
    fitq_group_main<1, 2, false, true>(p);
}

extern "C" __global__ void fitq_packed_t4_draft_qkv_kernel(const FitqGroupArgs p) {
    fitq_group_main<0, 2, true, true>(p);
}

extern "C" __global__ void fitq_packed_t2_draft_qkv_kernel(const FitqGroupArgs p) {
    fitq_group_main<1, 2, true, true>(p);
}

extern "C" __global__ void fitq_plain8_mma_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint8_t* __restrict__ u8,
    const uint16_t* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float* __restrict__ out, int M, int N, int K, int rot_out
) {
    union PlainAnySmem {
        FitqPlain128Smem k128;
        FitqPlainSmem<4> k32;
    };
    __shared__ PlainAnySmem sm;
    if ((K & 127) == 0)
        fitq_plain8_gemm_main_k128<false>(sm.k128, a, amax, sum_a, u8, s_row, out_signs, out, M, N, K, rot_out,
                                          nullptr, nullptr);
    else if ((K & 31) == 0)
        fitq_plain8_gemm_main<true>(sm.k32, a, amax, sum_a, u8, s_row, out_signs, out, M, N, K, rot_out);
    else
        fitq_plain8_gemm_main<false>(sm.k32, a, amax, sum_a, u8, s_row, out_signs, out, M, N, K, rot_out);
}

// plain8 split-K(K%128==0 전용): 타일 수가 적은 드래프터 conv 투영(N=1664 → 13블록)용.
extern "C" __global__ void fitq_plain8_mma_splitws_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint8_t* __restrict__ u8,
    const uint16_t* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float* __restrict__ out, int M, int N, int K, int rot_out,
    int32_t* __restrict__ workspace, uint32_t* __restrict__ counters
) {
    __shared__ FitqPlain128Smem sm;
    fitq_plain8_gemm_main_k128<true>(sm, a, amax, sum_a, u8, s_row, out_signs, out, M, N, K, rot_out,
                                     workspace, counters);
}

// plain8 LM-head + 에필로그 scale/softcap + 선택적 블록별 argmax 직결 융합 커널 (K%128==0, rot_out=1).
// - out != nullptr이면 softcap 적용 완료된 로짓을 1회만 기록(fitq_logit_scale_softcap_kernel 25.8MB 왕복 제거).
// - block_max_v/i != nullptr이면 각 128열 블록의 (최댓값, ID)를 워프 셔플로 바로 기록하며,
//   out == nullptr인 Greedy(T=0)에서는 12.9MB 로짓 쓰기와 전체 로짓 argmax 읽기를 모두 생략한다.
extern "C" __global__ void fitq_plain8_mma_lmhead_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint8_t* __restrict__ u8,
    const uint16_t* __restrict__ s_row,
    float* __restrict__ out,
    float* __restrict__ block_max_v,
    uint32_t* __restrict__ block_max_i,
    int M, int N, int K, int vocab,
    float logit_scale, float logit_cap
) {
    __shared__ FitqPlain128Smem sm;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = blockIdx.x * 128;
    const int m0 = blockIdx.y * 16;
    const int num = K >> 7;

    if (tid < 16) {
        const int r = m0 + tid;
        if (r < M) {
            sm.scale[tid] = (amax[r] / 127.0f) / 256.0f;
            sm.suma[tid] = sum_a[r];
        } else {
            sm.scale[tid] = 0.0f;
            sm.suma[tid] = 0;
        }
    }
    if (tid < 128) {
        const int gn = n0 + tid;
        sm.srow[tid] = (gn < N) ? __half2float(__ushort_as_half(s_row[gn])) : 0.0f;
    }

    const int chunk = lane & 7;
    const int lane_row = lane >> 3;
    const int brow0 = warp * 16 + lane_row;
    const bool bvalid0 = (n0 + brow0 < N);
    const bool bvalid1 = (n0 + brow0 + 4 < N);
    const bool bvalid2 = (n0 + brow0 + 8 < N);
    const bool bvalid3 = (n0 + brow0 + 12 < N);
    const uint8_t* bsrc0 = bvalid0 ? u8 + (size_t)(n0 + brow0) * K + (chunk << 4) : u8;
    const uint8_t* bsrc1 = bvalid1 ? u8 + (size_t)(n0 + brow0 + 4) * K + (chunk << 4) : u8;
    const uint8_t* bsrc2 = bvalid2 ? u8 + (size_t)(n0 + brow0 + 8) * K + (chunk << 4) : u8;
    const uint8_t* bsrc3 = bvalid3 ? u8 + (size_t)(n0 + brow0 + 12) * K + (chunk << 4) : u8;
    const uint32_t bdst0 = fitq_smem_u32(&sm.u.p.B[0][(brow0 + 0) * FitqPlain128Smem::B_ROW_BYTES + (chunk << 4)]);
    const uint32_t bdst1 = fitq_smem_u32(&sm.u.p.B[0][(brow0 + 4) * FitqPlain128Smem::B_ROW_BYTES + (chunk << 4)]);
    const uint32_t bdst2 = fitq_smem_u32(&sm.u.p.B[0][(brow0 + 8) * FitqPlain128Smem::B_ROW_BYTES + (chunk << 4)]);
    const uint32_t bdst3 = fitq_smem_u32(&sm.u.p.B[0][(brow0 + 12) * FitqPlain128Smem::B_ROW_BYTES + (chunk << 4)]);

    const bool a_active = tid < 128;
    const int arow = tid >> 3;
    const int achunk = tid & 7;
    const bool a_tile_ok = a_active && (m0 + arow < M);
    const int8_t* a_src = a_tile_ok ? a + (size_t)(m0 + arow) * K + (achunk << 4) : a;
    const uint32_t a_dst_base = fitq_smem_u32(&sm.u.p.A[0][0]) +
        (uint32_t)(arow * FitqPlain128Smem::A_ROW_BYTES +
                   (achunk >> 1) * FitqPlain128Smem::A_SEG_BYTES +
                   (achunk & 1) * 16);

    int issue_s = 0;
    auto issue_next = [&]() {
        const int slot = issue_s & 1;
        const uint32_t bstage = (uint32_t)(slot * FitqPlain128Smem::B_STAGE_BYTES);
        fitq_cp_async16_addr(bdst0 + bstage, bvalid0 ? (const void*)bsrc0 : (const void*)u8, bvalid0 ? 16u : 0u);
        fitq_cp_async16_addr(bdst1 + bstage, bvalid1 ? (const void*)bsrc1 : (const void*)u8, bvalid1 ? 16u : 0u);
        fitq_cp_async16_addr(bdst2 + bstage, bvalid2 ? (const void*)bsrc2 : (const void*)u8, bvalid2 ? 16u : 0u);
        fitq_cp_async16_addr(bdst3 + bstage, bvalid3 ? (const void*)bsrc3 : (const void*)u8, bvalid3 ? 16u : 0u);
        if (bvalid0) bsrc0 += 128;
        if (bvalid1) bsrc1 += 128;
        if (bvalid2) bsrc2 += 128;
        if (bvalid3) bsrc3 += 128;
        if (a_active) {
            fitq_cp_async16_addr(
                a_dst_base + (uint32_t)(slot * FitqPlain128Smem::A_STAGE_BYTES),
                a_tile_ok ? (const void*)a_src : (const void*)a,
                a_tile_ok ? 16u : 0u);
            if (a_tile_ok) a_src += 128;
        }
        fitq_cp_commit();
        issue_s++;
    };

    if (num > 0) issue_next();
    int32_t acc[2][4] = {};
    for (int it = 0; it < num; ++it) {
        fitq_cp_wait<0>();
        __syncthreads();
        if (it + 1 < num) issue_next();
        const int slot = it & 1;
        const int xr0 = warp * 16 + lane_row;
        uint4* p0 = reinterpret_cast<uint4*>(&sm.u.p.B[slot][(xr0 + 0) * FitqPlain128Smem::B_ROW_BYTES + (chunk << 4)]);
        uint4* p1 = reinterpret_cast<uint4*>(&sm.u.p.B[slot][(xr0 + 4) * FitqPlain128Smem::B_ROW_BYTES + (chunk << 4)]);
        uint4* p2 = reinterpret_cast<uint4*>(&sm.u.p.B[slot][(xr0 + 8) * FitqPlain128Smem::B_ROW_BYTES + (chunk << 4)]);
        uint4* p3 = reinterpret_cast<uint4*>(&sm.u.p.B[slot][(xr0 + 12) * FitqPlain128Smem::B_ROW_BYTES + (chunk << 4)]);
        uint4 v0 = *p0, v1 = *p1, v2 = *p2, v3 = *p3;
        v0.x ^= 0x80808080u; v0.y ^= 0x80808080u; v0.z ^= 0x80808080u; v0.w ^= 0x80808080u;
        v1.x ^= 0x80808080u; v1.y ^= 0x80808080u; v1.z ^= 0x80808080u; v1.w ^= 0x80808080u;
        v2.x ^= 0x80808080u; v2.y ^= 0x80808080u; v2.z ^= 0x80808080u; v2.w ^= 0x80808080u;
        v3.x ^= 0x80808080u; v3.y ^= 0x80808080u; v3.z ^= 0x80808080u; v3.w ^= 0x80808080u;
        *p0 = v0; *p1 = v1; *p2 = v2; *p3 = v3;
        __syncwarp();
        const int8_t* Ap = &sm.u.p.A[slot][0];
        const int8_t* Bp = &sm.u.p.B[slot][0];
#pragma unroll
        for (int seg = 0; seg < 4; ++seg)
            fitq_mma_k32_k128(acc, Ap, Bp, seg, warp, g, t);
    }
    __syncthreads();
    FitqLmArgs lm;
    lm.block_max_v = block_max_v;
    lm.block_max_i = block_max_i;
    lm.vocab = vocab;
    lm.logit_scale = logit_scale;
    lm.logit_cap = logit_cap;
    fitq_lmhead_epilogue(acc, sm.u.C, sm.scale, sm.suma, sm.srow, 0, out, lm, M, N, m0, n0);
}

// ---------------------------------------------------------------------------
// 대형 배치 프리필용 FITQ-t4 고속 디코드 + cuBLAS INT8 IMMA 에필로그
// - fitq_decode_t4_to_i8_kernel: 압축 스트림 [N/16, K/16, 32 u32] -> row-major int8_t [N, K].
//   half-warp(16스레드)가 16x16 타일 1개를 읽어 __shfl_sync로 wprev를 공유한 뒤
//   2.3KiB SMEM 패딩 타일(sh[16][9])을 거쳐 128B 연속 풀-버스트 코얼레싱 저장.
// - fitq_i32_epilogue_kernel: cuBLAS INT8 GEMM 결과 c_i32 [M, N] -> FITQ FP32 out [M, N].
//   워프당 4행을 처리해 s_row·out_signs를 레지스터에 1회만 로드하고 재사용.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) fitq_decode_t4_to_i8_kernel(
    const uint32_t* __restrict__ streams,
    int8_t* __restrict__ w_i8,
    int N,
    int K
) {
    __shared__ uint4 sh[16][9];
    const int nb = blockIdx.y;
    const int kb0 = blockIdx.x * 8;
    const int tid = threadIdx.x;
    const int tl = tid >> 4;
    const int r = tid & 15;
    const int kb = kb0 + tl;
    const int Ktiles = K >> 4;
    const int row = (nb << 4) + r;
    const bool ok = (row < N) && (kb < Ktiles);
    uint32_t wcur = 0u;
    uint32_t wf = 0u;
    if (ok) {
        const uint32_t* tile = streams + ((size_t)nb * Ktiles + kb) * 32;
        wcur = __ldg(tile + r);
        wf = __ldg(tile + 16 + r);
    }
    const int src_lane = (tid & 16) | ((r + 15) & 15);
    const uint32_t wprev = __shfl_sync(0xffffffffu, wcur, src_lane);
    if (ok) {
        const uint32_t x0 = (wprev << 8) | (wcur >> 24);
        const uint32_t x1 = (wprev << 16) | (wcur >> 16);
        const uint32_t x2 = (wprev << 24) | (wcur >> 8);
        uint4 o;
        o.x = fitq_dec_t4_chunk(x0, wf, 0);
        o.y = fitq_dec_t4_chunk(x1, wf, 1);
        o.z = fitq_dec_t4_chunk(x2, wf, 2);
        o.w = fitq_dec_t4_chunk(wcur, wf, 3);
        sh[r][tl] = o;
    }
    __syncthreads();
    const int wr = tid >> 3;
    const int wc = tid & 7;
    const int wrow = (nb << 4) + wr;
    const int wkb = kb0 + wc;
    if (wrow < N && wkb < Ktiles) {
        *reinterpret_cast<uint4*>(w_i8 + (size_t)wrow * K + (wkb << 4)) = sh[wr][wc];
    }
}

// t3 -> row-major int8 [N, K] (바이트 = q - 128). fitq_decode_t4_to_i8_kernel과 같은 격자/SMEM 코얼레싱.
// 타일(96B)을 스레드가 직접 4창 추출(L1 적중)하여 디코드한다.
extern "C" __global__ void __launch_bounds__(128) fitq_decode_t3_to_i8_kernel(
    const uint32_t* __restrict__ streams,
    int8_t* __restrict__ w_i8,
    int N,
    int K
) {
    __shared__ uint4 sh[16][9];
    const int nb = blockIdx.y;
    const int kb0 = blockIdx.x * 8;
    const int tid = threadIdx.x;
    const int tl = tid >> 4;
    const int r = tid & 15;
    const int kb = kb0 + tl;
    const int Ktiles = K >> 4;
    const int row = (nb << 4) + r;
    if (row < N && kb < Ktiles) {
        const uint32_t* tile = streams + ((size_t)nb * Ktiles + kb) * 24;
        uint4 o;
        o.x = fitq_dec_t2_chunk(fitq_t3_window(tile, 4 * r + 0), 0);
        o.y = fitq_dec_t2_chunk(fitq_t3_window(tile, 4 * r + 1), 1);
        o.z = fitq_dec_t2_chunk(fitq_t3_window(tile, 4 * r + 2), 2);
        o.w = fitq_dec_t2_chunk(fitq_t3_window(tile, 4 * r + 3), 3);
        sh[r][tl] = o;
    }
    __syncthreads();
    const int wr = tid >> 3;
    const int wc = tid & 7;
    const int wrow = (nb << 4) + wr;
    const int wkb = kb0 + wc;
    if (wrow < N && wkb < Ktiles) {
        *reinterpret_cast<uint4*>(w_i8 + (size_t)wrow * K + (wkb << 4)) = sh[wr][wc];
    }
}
