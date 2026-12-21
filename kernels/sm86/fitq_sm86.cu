// sm_86 FITQ 커널 팩: FHT+부호+INT8 양자화(융합 포함) + FITQ t4/t2/plain8 INT8 MMA GEMM.
//
// - fitq_fht_quant_i8_kernel: BF16 입력 -> 입력 부호 -> 블록 Hadamard(rot_in=512/4096)
//   -> 행별 absmax 기반 동적 대칭 INT8 양자화(amax 출력).
// - fitq_rmsnorm_fht_quant_i8_kernel: RMSNorm + 위 파이프라인 융합.
// - fitq_swiglu_fht_quant_i8_kernel: SiLU(gate)*up + 위 파이프라인 융합.
// - fitq_packed_t4_mma_kernel / fitq_packed_t2_mma_kernel: FORMAT.md 규범 디코딩
//   + mma.sync.m16n8k32.s8 + rot_out 역-FHT(128)/패스스루(1), M=1/16/32 지원.
// - fitq_plain8_mma_kernel: plain8(u8^0x80) + 동일 MMA/에필로그.
// - fitq_i8_row_sum_kernel: GEMM 에필로그용 Σa(행 합) 계산 헬퍼.
//
// 컴파일: nvcc -O3 -arch=sm_86 -cubin fitq_sm86.cu -o fitq_sm86.cubin

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// FITQ 상수 (FORMAT.md §6.2 / §6.3)
// ---------------------------------------------------------------------------
static __device__ __constant__ uint32_t FITQ_SYAV_K[4] = {
    0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
static __device__ __constant__ uint32_t FITQ_K0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static __device__ __constant__ uint32_t FITQ_K1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

// t4: 16 coarse + 16 fine words (W=32). q ∈ [0,57] → 부호 있는 int8로 그대로 표현 가능.
// 반환 u32의 각 바이트가 signed int8 q(0..57)이다.
__device__ __forceinline__ uint32_t fitq_t4_step_s8_word(const uint32_t* tile, int t) {
    const uint32_t* w = tile;
    const uint32_t* wf = tile + 16;
    const int s = (t - 3) & 63;   // L=32, kS=8: window start step = t-3 (mod 64)
    const int qi = s >> 2;
    const int sh = (s & 3) * 8;
    const uint32_t a = w[qi];
    const uint32_t b = w[(qi + 1) & 15];
    const uint32_t x = sh ? ((a << sh) | (b >> (32 - sh))) : a;
    const uint32_t A = x * FITQ_K0[t & 3];
    const uint32_t B = x * FITQ_K1[t & 3];
    const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
    const uint32_t f = (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    return c + 4u * f;
}

// t2: monolithic SyAv, 16 words. 반환 u32 각 바이트 = i8(q ^ 0x80) = q - 128 (signed int8).
__device__ __forceinline__ uint32_t fitq_t2_step_s8_word(const uint32_t* tile, int t) {
    const int s = (t - 3) & 63;
    const int qi = s >> 2;
    const int sh = (s & 3) * 8;
    const uint32_t a = tile[qi];
    const uint32_t b = tile[(qi + 1) & 15];
    const uint32_t x = sh ? ((a << sh) | (b >> (32 - sh))) : a;
    const uint32_t r1 = x * FITQ_SYAV_K[t & 3];
    const uint32_t r = (r1 & 0x87878787u) * 0x11u + r1;
    return r ^ 0x80808080u;
}

// ---------------------------------------------------------------------------
// 블록 환원/부호 유틸
// ---------------------------------------------------------------------------
__device__ __forceinline__ float fitq_warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float fitq_warp_reduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}
__device__ __forceinline__ float fitq_block_reduce_sum(float v, float* red) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    v = fitq_warp_reduce_sum(v);
    if (lane == 0) red[wid] = v;
    __syncthreads();
    float r = (threadIdx.x < nwarps) ? red[threadIdx.x] : 0.0f;
    if (wid == 0) {
        r = fitq_warp_reduce_sum(r);
        if (threadIdx.x == 0) red[0] = r;
    }
    __syncthreads();
    return red[0];
}
__device__ __forceinline__ float fitq_block_reduce_max(float v, float* red) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    v = fitq_warp_reduce_max(v);
    if (lane == 0) red[wid] = v;
    __syncthreads();
    float r = (threadIdx.x < nwarps) ? red[threadIdx.x] : 0.0f;
    if (wid == 0) {
        r = fitq_warp_reduce_max(r);
        if (threadIdx.x == 0) red[0] = r;
    }
    __syncthreads();
    return red[0];
}
__device__ __forceinline__ float fitq_apply_sign(float v, const uint32_t* sign_bits, int col) {
    if (sign_bits) {
        const uint32_t bit = (sign_bits[col >> 5] >> (col & 31)) & 1u;
        if (bit) v = -v;
    }
    return v;
}
__device__ __forceinline__ float fitq_inv_sqrt_block(int b) {
    if (b == 512) return 0.04419417382415922f;   // fl32(1/sqrt(512))
    if (b == 4096) return 0.015625f;             // 1/64
    if (b == 128) return 0.08838834764831845f;   // fl32(1/sqrt(128))
    return (float)(1.0 / sqrt((double)b));
}

// 블록 크기 b(2의 거듭제곱) FHT를 공유 메모리에서 제자리 수행한다.
__device__ __forceinline__ void fitq_fht_inplace(float* buf, int b) {
    for (int len = 1; len < b; len <<= 1) {
        const int half = b >> 1;
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            const int idx = ((i & ~(len - 1)) << 1) | (i & (len - 1));
            const int j = idx + len;
            const float u = buf[idx], v = buf[j];
            buf[idx] = u + v;
            buf[j] = u - v;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// FHT + 부호 + 행별 동적 INT8 양자화 커널
// ---------------------------------------------------------------------------
extern "C" __global__ void fitq_fht_quant_i8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ sign_bits,
    int8_t* __restrict__ a,
    float* __restrict__ amax_out,
    int M, int K, int rot_in
) {
    __shared__ float sh[4096];
    __shared__ float red[32];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const float inv = fitq_inv_sqrt_block(rot_in);
    const __nv_bfloat16* xr = x + (size_t)row * K;

    float lmax = 0.0f;
    for (int blk = 0; blk < K; blk += rot_in) {
        for (int j = tid; j < rot_in; j += blockDim.x) {
            const int col = blk + j;
            sh[j] = fitq_apply_sign(__bfloat162float(xr[col]), sign_bits, col);
        }
        __syncthreads();
        fitq_fht_inplace(sh, rot_in);
        for (int j = tid; j < rot_in; j += blockDim.x) lmax = fmaxf(lmax, fabsf(sh[j] * inv));
        __syncthreads();
    }
    float amax = fitq_block_reduce_max(lmax, red);
    amax = fmaxf(amax, 1e-8f);
    if (tid == 0) amax_out[row] = amax;
    const float qscale = 127.0f / amax;

    for (int blk = 0; blk < K; blk += rot_in) {
        for (int j = tid; j < rot_in; j += blockDim.x) {
            const int col = blk + j;
            sh[j] = fitq_apply_sign(__bfloat162float(xr[col]), sign_bits, col);
        }
        __syncthreads();
        fitq_fht_inplace(sh, rot_in);
        for (int j = tid; j < rot_in; j += blockDim.x) {
            const int col = blk + j;
            int q = __float2int_rn((sh[j] * inv) * qscale);
            q = max(-127, min(127, q));
            a[(size_t)row * K + col] = (int8_t)q;
        }
        __syncthreads();
    }
}

extern "C" __global__ void fitq_rmsnorm_fht_quant_i8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    float eps,
    const uint32_t* __restrict__ sign_bits,
    int8_t* __restrict__ a,
    float* __restrict__ amax_out,
    int M, int K, int rot_in
) {
    __shared__ float sh[4096];
    __shared__ float red[32];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)row * K;

    float ssum = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        const float v = __bfloat162float(xr[i]);
        ssum = fmaf(v, v, ssum);
    }
    ssum = fitq_block_reduce_sum(ssum, red);
    const float inv_rms = rsqrtf(ssum / (float)K + eps);
    const float inv = fitq_inv_sqrt_block(rot_in);

    float lmax = 0.0f;
    for (int blk = 0; blk < K; blk += rot_in) {
        for (int j = tid; j < rot_in; j += blockDim.x) {
            const int col = blk + j;
            float v = __bfloat162float(xr[col]) * inv_rms * __bfloat162float(weight[col]);
            sh[j] = fitq_apply_sign(v, sign_bits, col);
        }
        __syncthreads();
        fitq_fht_inplace(sh, rot_in);
        for (int j = tid; j < rot_in; j += blockDim.x) lmax = fmaxf(lmax, fabsf(sh[j] * inv));
        __syncthreads();
    }
    float amax = fitq_block_reduce_max(lmax, red);
    amax = fmaxf(amax, 1e-8f);
    if (tid == 0) amax_out[row] = amax;
    const float qscale = 127.0f / amax;

    for (int blk = 0; blk < K; blk += rot_in) {
        for (int j = tid; j < rot_in; j += blockDim.x) {
            const int col = blk + j;
            float v = __bfloat162float(xr[col]) * inv_rms * __bfloat162float(weight[col]);
            sh[j] = fitq_apply_sign(v, sign_bits, col);
        }
        __syncthreads();
        fitq_fht_inplace(sh, rot_in);
        for (int j = tid; j < rot_in; j += blockDim.x) {
            const int col = blk + j;
            int q = __float2int_rn((sh[j] * inv) * qscale);
            q = max(-127, min(127, q));
            a[(size_t)row * K + col] = (int8_t)q;
        }
        __syncthreads();
    }
}

extern "C" __global__ void fitq_swiglu_fht_quant_i8_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    const uint32_t* __restrict__ sign_bits,
    int8_t* __restrict__ a,
    float* __restrict__ amax_out,
    int M, int K, int rot_in
) {
    __shared__ float sh[4096];
    __shared__ float red[32];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* gr = gate + (size_t)row * K;
    const __nv_bfloat16* ur = up + (size_t)row * K;
    const float inv = fitq_inv_sqrt_block(rot_in);

    float lmax = 0.0f;
    for (int blk = 0; blk < K; blk += rot_in) {
        for (int j = tid; j < rot_in; j += blockDim.x) {
            const int col = blk + j;
            const float g = __bfloat162float(gr[col]);
            const float u = __bfloat162float(ur[col]);
            const float v = (g / (1.0f + expf(-g))) * u;
            sh[j] = fitq_apply_sign(v, sign_bits, col);
        }
        __syncthreads();
        fitq_fht_inplace(sh, rot_in);
        for (int j = tid; j < rot_in; j += blockDim.x) lmax = fmaxf(lmax, fabsf(sh[j] * inv));
        __syncthreads();
    }
    float amax = fitq_block_reduce_max(lmax, red);
    amax = fmaxf(amax, 1e-8f);
    if (tid == 0) amax_out[row] = amax;
    const float qscale = 127.0f / amax;

    for (int blk = 0; blk < K; blk += rot_in) {
        for (int j = tid; j < rot_in; j += blockDim.x) {
            const int col = blk + j;
            const float g = __bfloat162float(gr[col]);
            const float u = __bfloat162float(ur[col]);
            const float v = (g / (1.0f + expf(-g))) * u;
            sh[j] = fitq_apply_sign(v, sign_bits, col);
        }
        __syncthreads();
        fitq_fht_inplace(sh, rot_in);
        for (int j = tid; j < rot_in; j += blockDim.x) {
            const int col = blk + j;
            int q = __float2int_rn((sh[j] * inv) * qscale);
            q = max(-127, min(127, q));
            a[(size_t)row * K + col] = (int8_t)q;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// GEMM 에필로그용 INT8 행 합(Σa)
// ---------------------------------------------------------------------------
extern "C" __global__ void fitq_i8_row_sum_kernel(
    const int8_t* __restrict__ a, int32_t* __restrict__ sum_a, int M, int K
) {
    __shared__ float red[32];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    int32_t s = 0;
    const int8_t* ar = a + (size_t)row * K;
    for (int i = tid; i < K; i += blockDim.x) s += (int32_t)ar[i];
    // int 합을 float으로 환원한 뒤 int32로 복원(정확: |합| < 2^24).
    float sf = fitq_block_reduce_sum((float)s, red);
    if (tid == 0) sum_a[row] = (int32_t)sf;
}

// ---------------------------------------------------------------------------
// FITQ INT8 MMA GEMM (M=1/16/32, rot_out=1 또는 128 역-FHT)
// ---------------------------------------------------------------------------
struct FitqSharedTile {
    int8_t A[16][32];
    int8_t B[128][32];
    float C[16][128];
    float amax[16];
    int32_t suma[16];
    float scale[16];
    float srow[128];
};

// MODE: 0 = t4, 1 = t2, 2 = plain8
template <int MODE>
__device__ __forceinline__ void fitq_mma_body(
    const int8_t* __restrict__ a,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const void* __restrict__ weights,
    const uint16_t* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs,
    float* __restrict__ out,
    int M, int N, int K, float unit, int rot_out,
    FitqSharedTile* sm
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;    // 0..7
    const int t = lane & 3;     // 0..3
    const int n0 = blockIdx.x * 128;
    const int m0 = blockIdx.y * 16;

    const int c256_eff = (MODE == 0) ? 7296 : ((MODE == 1) ? -421 : 0);
    const float eff_unit = (MODE == 2) ? 1.0f : unit;

    if (tid < 16) {
        const int r = m0 + tid;
        if (r < M) {
            const float am = amax[r];
            sm->amax[tid] = am;
            sm->suma[tid] = sum_a[r];
            sm->scale[tid] = (am / 127.0f) * eff_unit / 256.0f;
        } else {
            sm->amax[tid] = 0.0f;
            sm->suma[tid] = 0;
            sm->scale[tid] = 0.0f;
        }
    }
    if (tid < 128) {
        const int gn = n0 + tid;
        sm->srow[tid] = (gn < N) ? __half2float(__ushort_as_half(s_row[gn])) : 0.0f;
    }
    __syncthreads();

    int32_t acc[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0;

    const int Ktiles = K >> 4;
    const int sub = tid & 15;
    const int tile_id = tid >> 4;   // 0..15
    const int ti = tile_id >> 1;    // 0..7
    const int tj = tile_id & 1;     // 0..1

    for (int k0 = 0; k0 < K; k0 += 32) {
        // A 타일 [16][32] 적재 (int8, 128스레드가 u32 하나씩)
        if (tid < 128) {
            const int row = tid >> 3;
            const int c4 = (tid & 7) * 4;
            const int gr = m0 + row;
            uint32_t v = 0;
            if (gr < M && k0 + c4 + 3 < K) {
                v = *reinterpret_cast<const uint32_t*>(a + (size_t)gr * K + k0 + c4);
            }
            *reinterpret_cast<uint32_t*>(&sm->A[row][c4]) = v;
        }

        // B 타일 [128][32] 디코딩 적재
        if (MODE == 2) {
            const uint8_t* u8 = reinterpret_cast<const uint8_t*>(weights);
            const int lr = ti * 16 + sub;
            const int grow = n0 + lr;
            const int gcol = k0 + tj * 16;
            uint32_t* dst = reinterpret_cast<uint32_t*>(&sm->B[lr][tj * 16]);
            if (grow < N) {
                const uint8_t* src = u8 + (size_t)grow * K + gcol;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    dst[u] = (*reinterpret_cast<const uint32_t*>(src + u * 4)) ^ 0x80808080u;
                }
            } else {
#pragma unroll
                for (int u = 0; u < 4; ++u) dst[u] = 0;
            }
        } else {
            const uint32_t* streams = reinterpret_cast<const uint32_t*>(weights);
            const int W = (MODE == 0) ? 32 : 16;
            const int grow = n0 + ti * 16;
            const int jtile = (k0 >> 4) + tj;
            const bool valid = (grow < N);
            const uint32_t* tile =
                valid ? streams + ((size_t)(grow >> 4) * Ktiles + jtile) * W : nullptr;
            const int lr = ti * 16 + (0);  // 아래에서 step별 row 계산
            (void)lr;
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int tstep = sub + it * 16;   // 0..63
                uint32_t rw = 0;
                if (valid) {
                    rw = (MODE == 0) ? fitq_t4_step_s8_word(tile, tstep)
                                     : fitq_t2_step_s8_word(tile, tstep);
                }
                const int lrow = ti * 16 + (tstep >> 2);
                const int lcol = tj * 16 + (tstep & 3) * 4;
                *reinterpret_cast<uint32_t*>(&sm->B[lrow][lcol]) = rw;
            }
        }
        __syncthreads();

        const uint32_t a0 = *reinterpret_cast<uint32_t*>(&sm->A[g][4 * t]);
        const uint32_t a1 = *reinterpret_cast<uint32_t*>(&sm->A[g + 8][4 * t]);
        const uint32_t a2 = *reinterpret_cast<uint32_t*>(&sm->A[g][16 + 4 * t]);
        const uint32_t a3 = *reinterpret_cast<uint32_t*>(&sm->A[g + 8][16 + 4 * t]);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int ncol = warp * 16 + nt * 8;
            const uint32_t b0 = *reinterpret_cast<uint32_t*>(&sm->B[ncol + g][4 * t]);
            const uint32_t b1 = *reinterpret_cast<uint32_t*>(&sm->B[ncol + g][16 + 4 * t]);
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+r"(acc[nt][0]), "+r"(acc[nt][1]), "+r"(acc[nt][2]), "+r"(acc[nt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        __syncthreads();
    }

    // C 타일 저장 (rotated-basis ỹ)
    {
        const float c256f = (float)c256_eff;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int ncol = warp * 16 + nt * 8 + 2 * t;
            const int r0 = g, r1 = g + 8;
            const float sc0 = sm->scale[r0];
            const float sc1 = sm->scale[r1];
            const float su0 = (float)sm->suma[r0];
            const float su1 = (float)sm->suma[r1];
            const float sr0 = sm->srow[ncol];
            const float sr1 = sm->srow[ncol + 1];
            sm->C[r0][ncol] = (256.0f * (float)acc[nt][0] - c256f * su0) * sc0 * sr0;
            sm->C[r0][ncol + 1] = (256.0f * (float)acc[nt][1] - c256f * su0) * sc0 * sr1;
            sm->C[r1][ncol] = (256.0f * (float)acc[nt][2] - c256f * su1) * sc1 * sr0;
            sm->C[r1][ncol + 1] = (256.0f * (float)acc[nt][3] - c256f * su1) * sc1 * sr1;
        }
    }
    __syncthreads();

    float inv = 1.0f;
    if (rot_out > 1) {
        // 128열 타일 안의 각 rot_out 블록에 역-Hadamard 수행 (rot_out=128/64/.../2 지원)
        const int half = rot_out >> 1;
        for (int len = 1; len < rot_out; len <<= 1) {
            for (int p = tid; p < 1024; p += blockDim.x) {
                const int row = p >> 6;
                const int i = p & 63;
                const int subb = i / half;
                const int within = i - subb * half;
                const int idx = subb * rot_out + (((within & ~(len - 1)) << 1) | (within & (len - 1)));
                const int j = idx + len;
                const float u = sm->C[row][idx], v = sm->C[row][j];
                sm->C[row][idx] = u + v;
                sm->C[row][j] = u - v;
            }
            __syncthreads();
        }
        inv = fitq_inv_sqrt_block(rot_out);
    }

    for (int idx = tid; idx < 16 * 128; idx += blockDim.x) {
        const int row = idx >> 7;
        const int col = idx & 127;
        const int gr = m0 + row;
        const int gn = n0 + col;
        if (gr < M && gn < N) {
            float v = sm->C[row][col] * inv;
            if (rot_out > 1 && out_signs) {
                const uint32_t bit = (out_signs[gn >> 5] >> (gn & 31)) & 1u;
                if (bit) v = -v;
            }
            out[(size_t)gr * N + gn] = v;
        }
    }
}

extern "C" __global__ void fitq_packed_t4_mma_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float* __restrict__ out, int M, int N, int K, float unit, int rot_out
) {
    __shared__ FitqSharedTile sm;
    fitq_mma_body<0>(a, amax, sum_a, streams, s_row, out_signs, out, M, N, K, unit, rot_out, &sm);
}

extern "C" __global__ void fitq_packed_t2_mma_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float* __restrict__ out, int M, int N, int K, float unit, int rot_out
) {
    __shared__ FitqSharedTile sm;
    fitq_mma_body<1>(a, amax, sum_a, streams, s_row, out_signs, out, M, N, K, unit, rot_out, &sm);
}

extern "C" __global__ void fitq_plain8_mma_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint8_t* __restrict__ u8,
    const uint16_t* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float* __restrict__ out, int M, int N, int K, int rot_out
) {
    __shared__ FitqSharedTile sm;
    fitq_mma_body<2>(a, amax, sum_a, u8, s_row, out_signs, out, M, N, K, 1.0f, rot_out, &sm);
}
