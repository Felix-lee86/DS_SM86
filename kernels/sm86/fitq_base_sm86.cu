// `fitq_base_sm86` — FITQ1 FHT 양자화·i32 에필로그·argmax·SwiGLU 등 나머지.
// fitq_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 fitq_common.cuh.
// 호스트는 `cubin_registry::SPLIT_GROUPS`로 `fitq_sm86` 그룹의 모듈 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "fitq_common.cuh"

__device__ __forceinline__ float fitq_apply_sign(float v, const uint32_t* sign_bits, int col) {
    if (sign_bits) {
        const uint32_t bit = (sign_bits[col >> 5] >> (col & 31)) & 1u;
        if (bit) v = -v;
    }
    return v;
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

// Attn Combine + O-proj 입력 융합: attn_gate_bf16_kernel(attn*sigmoid(gate)→BF16)과
// fitq_fast_fht4096_quant_i8_kernel을 1회 launch로 합친다(같은 식·같은 반올림 → 비트 동일).
extern "C" __global__ void __launch_bounds__(256) fitq_gate_fht4096_quant_i8_kernel(
    const float* __restrict__ attn, const float* __restrict__ gate,
    const uint32_t* __restrict__ sign_bits, int8_t* __restrict__ a,
    float* __restrict__ amax_out, int32_t* __restrict__ sum_a, int M
) {
    fitq_fht4096_quant_body<3, float>(attn, gate, sign_bits, a, amax_out, sum_a, M);
}

// Attn split-KV 병합 + AttnGate + O-proj 입력 FHT4096+INT8 융합(attn_mma 경로 전용).
// attn_splitkv_reduce_kernel → fitq_gate_fht4096_quant_i8_kernel 2회 launch와 비트 동일.
extern "C" __global__ void __launch_bounds__(256) fitq_combine_gate_fht4096_quant_i8_kernel(
    const float* __restrict__ partials, const float* __restrict__ gate,
    const uint32_t* __restrict__ sign_bits, int8_t* __restrict__ a,
    float* __restrict__ amax_out, int32_t* __restrict__ sum_a, int M
) {
    fitq_fht4096_quant_body<4, float>(partials, gate, sign_bits, a, amax_out, sum_a, M);
}

// PostNorm + Residual + 다음 Attention/MLP RMSNorm + FHT + INT8 융합(K=6656, 행당 512스레드 1블록).
// 잔차는 다음 층과 DFlash 탭을 위해 FP32로 기록한다. 재입력용 BF16은 공유 메모리만 쓴다.
extern "C" __global__ void __launch_bounds__(FITQ_FAST_THREADS) fitq_postnorm_rmsnorm_quant_kernel(
    float* __restrict__ residual, const float* __restrict__ branch,
    const __nv_bfloat16* __restrict__ post_w, float post_eps,
    const __nv_bfloat16* __restrict__ norm_w, float eps,
    const uint32_t* __restrict__ sign_bits, int8_t* __restrict__ a,
    float* __restrict__ amax_out, int32_t* __restrict__ sum_a, int M, int K, int rot_in
) {
    __shared__ float sums[8], red[32];
    __shared__ __align__(16) __nv_bfloat16 values[6656];
    const int row = blockIdx.x;
    if (row >= M || K != 6656) return;
    const int tid = threadIdx.x;
    float v[26];
    float total = 0.0f;
    if (tid < 256) {
        const int base = row * 6656 + tid;
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < 26; ++i) {
            v[i] = branch[base + 256 * i];
            sum = fmaf(v[i], v[i], sum);
        }
        sum = fitq_warp_reduce_sum(sum);
        if (!(tid & 31)) sums[tid >> 5] = sum;
    }
    __syncthreads();
    if (tid < 256) {
        total = fitq_warp_reduce_sum((tid & 31) < 8 ? sums[tid & 31] : 0.f);
        const float inv = 1.f / sqrtf(total / 6656.f + post_eps);
        const int base = row * 6656 + tid;
#pragma unroll
        for (int i = 0; i < 26; ++i) {
            const int j = base + 256 * i;
            const float w = 1.0f + __bfloat162float(post_w[tid + 256 * i]);
            const float y = fmaf(v[i] * inv, w, residual[j]);
            residual[j] = y;
            values[tid + 256 * i] = __float2bfloat16_rn(y);
        }
    }
    __syncthreads();
    float ss = 0.f;
    if (tid < 416) {
        float x[16];
        fitq_load16_bf16(values + tid * 16, x);
#pragma unroll
        for (int e = 0; e < 16; ++e) ss = fmaf(x[e], x[e], ss);
    }
    // 모든 워프가 같은 순서로 두 번째 축소를 수행해 결과 재배포 장벽을 없앤다.
    const int lane = tid & 31;
    ss = fitq_warp_reduce_sum(ss);
    if (!lane) red[tid >> 5] = ss;
    __syncthreads();
    ss = fitq_warp_reduce_sum(lane < 16 ? red[lane] : 0.f);
    const float rms = rsqrtf(ss / 6656.f + eps);
    fitq_register_quant<1,13,16>(values, norm_w, rms, sign_bits, a, amax_out, sum_a, rot_in);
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

// fitq_plain8_mma_lmhead_kernel이 남긴 블록별 최댓값 [rows, nblocks]을 최종 argmax로 축소(~3us).
extern "C" __global__ void __launch_bounds__(256) fitq_lmhead_argmax_reduce_kernel(
    const float* __restrict__ block_max_v,
    const uint32_t* __restrict__ block_max_i,
    int32_t rows,
    int32_t nblocks,
    uint32_t* __restrict__ out_ids
) {
    __shared__ float wv[8];
    __shared__ uint32_t wi[8];
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const float neg_inf = __int_as_float(0xff800000);
    const float* rv = block_max_v + (size_t)row * nblocks;
    const uint32_t* ri = block_max_i + (size_t)row * nblocks;
    float bv = neg_inf;
    uint32_t bi = 0xFFFFFFFFu;
    for (int i = tid; i < nblocks; i += 256) {
        const float vv = rv[i];
        const uint32_t ii = ri[i];
        if (vv > bv || (vv == bv && ii < bi)) { bv = vv; bi = ii; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const uint32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        float fv = (lane < 8) ? wv[lane] : neg_inf;
        uint32_t fi = (lane < 8) ? wi[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, fv, o);
            const uint32_t oi = __shfl_down_sync(0xffffffffu, fi, o);
            if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
        }
        if (lane == 0) out_ids[row] = (fi == 0xFFFFFFFFu) ? 0u : fi;
    }
}

// FITQ 경로에서 쓰는 BF16 SwiGLU 및 gated-attention 출력 게이트 커널.
extern "C" __global__ void swiglu_bf16_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int32_t n
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(n)) return;
    const float g = gate[idx];
    const float u = up[idx];
    const float silu = g / (1.0f + expf(-g));
    out[idx] = __float2bfloat16_rn(silu * u);
}

extern "C" __global__ void attn_gate_bf16_kernel(
    const float* __restrict__ attn,
    const float* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int32_t n
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(n)) return;
    const float a = attn[idx];
    const float g = gate[idx];
    const float sig = 1.0f / (1.0f + expf(-g));
    out[idx] = __float2bfloat16_rn(a * sig);
}

extern "C" __global__ void __launch_bounds__(128) fitq_i32_epilogue_kernel(
    const int32_t* __restrict__ c_i32,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const uint16_t* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs,
    float* __restrict__ out,
    int M,
    int N,
    float unit,
    int c256_eff,
    int rot_out
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gm0 = blockIdx.y * 16 + warp * 4;
    const int n0 = blockIdx.x * 128;
    if (gm0 >= M) return;
    const int col0 = n0 + 4 * lane;
    const bool col_ok = (col0 + 3 < N);
    float sr0 = 0.0f, sr1 = 0.0f, sr2f = 0.0f, sr3 = 0.0f;
    if (col_ok) {
        const uint2 sr2 = *reinterpret_cast<const uint2*>(s_row + col0);
        sr0 = __half2float(__ushort_as_half(sr2.x & 0xFFFFu));
        sr1 = __half2float(__ushort_as_half(sr2.x >> 16));
        sr2f = __half2float(__ushort_as_half(sr2.y & 0xFFFFu));
        sr3 = __half2float(__ushort_as_half(sr2.y >> 16));
    }
    const float c256f = (float)c256_eff;
    const float inv = (rot_out > 1) ? fitq_inv_sqrt_block(rot_out) : 1.0f;
    uint32_t sbits = 0u;
    if (rot_out > 1 && out_signs && col0 < N) {
        sbits = (out_signs[col0 >> 5] >> (col0 & 31)) & 0xFu;
    }
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int gm = gm0 + rr;
        if (gm >= M) break;
        const float sc = (amax[gm] / 127.0f) * unit / 256.0f;
        const float su = (float)sum_a[gm];
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (col_ok) {
            const int4 ci = *reinterpret_cast<const int4*>(c_i32 + (size_t)gm * N + col0);
            v0 = (256.0f * (float)ci.x - c256f * su) * sc * sr0;
            v1 = (256.0f * (float)ci.y - c256f * su) * sc * sr1;
            v2 = (256.0f * (float)ci.z - c256f * su) * sc * sr2f;
            v3 = (256.0f * (float)ci.w - c256f * su) * sc * sr3;
        }
        if (rot_out > 1) {
            if (rot_out >= 2) {
                const float u0 = v0, u1 = v1; v0 = u0 + u1; v1 = u0 - u1;
                const float u2 = v2, u3 = v3; v2 = u2 + u3; v3 = u2 - u3;
            }
            if (rot_out >= 4) {
                const float u0 = v0, u2 = v2; v0 = u0 + u2; v2 = u0 - u2;
                const float u1 = v1, u3 = v3; v1 = u1 + u3; v3 = u1 - u3;
            }
            if (rot_out >= 8) fitq_fht_warp_stage<1>(v0, v1, v2, v3, lane);
            if (rot_out >= 16) fitq_fht_warp_stage<2>(v0, v1, v2, v3, lane);
            if (rot_out >= 32) fitq_fht_warp_stage<4>(v0, v1, v2, v3, lane);
            if (rot_out >= 64) fitq_fht_warp_stage<8>(v0, v1, v2, v3, lane);
            if (rot_out >= 128) fitq_fht_warp_stage<16>(v0, v1, v2, v3, lane);
            v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
            if (sbits & 1u) v0 = -v0;
            if (sbits & 2u) v1 = -v1;
            if (sbits & 4u) v2 = -v2;
            if (sbits & 8u) v3 = -v3;
        }
        if (col_ok) {
            *reinterpret_cast<float4*>(out + (size_t)gm * N + col0) = make_float4(v0, v1, v2, v3);
        }
    }
}

// 대형 프리필 O/Down c_i32 직결 1-Pass 융합 커널 (K=6656, rot_out=128, 512스레드=16워프 풀가동):
// c_i32 역스케일 + H128 역회전 + PostNorm + Residual Add + 다음 RMSNorm + FHT + INT8 Quant.
// fitq_i32_epilogue_kernel + FP32 브랜치 VRAM 쓰기·읽기(90 GiB/32K)를 0 B로 제거한다.
extern "C" __global__ void __launch_bounds__(FITQ_FAST_THREADS) fitq_i32_postnorm_rmsnorm_quant_kernel(
    float* __restrict__ residual,
    const int32_t* __restrict__ c_i32,
    const uint16_t* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs,
    float unit,
    int c256_eff,
    const __nv_bfloat16* __restrict__ post_w,
    float post_eps,
    const __nv_bfloat16* __restrict__ norm_w,
    float eps,
    const uint32_t* __restrict__ sign_bits,
    int8_t* __restrict__ a,
    float* __restrict__ amax_io,
    int32_t* __restrict__ sum_a_io,
    int M,
    int rot_in
) {
    __shared__ float sums[16], red[32];
    __shared__ __align__(16) __nv_bfloat16 values[6656];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 기존 O/Down 입력 amax/sum_a를 __syncthreads() 이전에 레지스터로 선적재(후반 덮어쓰기와 무충돌).
    const float sc = (amax_io[row] / 127.0f) * unit / 256.0f;
    const float su = (float)sum_a_io[row];
    const float c256f = (float)c256_eff;
    const float inv_h = fitq_inv_sqrt_block(128);

    float vv[4][4];
    float sum_sq = 0.0f;
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int blk = warp + bi * 16;
        if (blk >= 52) break;
        const int col0 = blk * 128 + 4 * lane;
        const int4 ci = *reinterpret_cast<const int4*>(c_i32 + (size_t)row * 6656 + col0);
        const uint2 sr2 = *reinterpret_cast<const uint2*>(s_row + col0);
        const float sr0 = __half2float(__ushort_as_half(sr2.x & 0xFFFFu));
        const float sr1 = __half2float(__ushort_as_half(sr2.x >> 16));
        const float sr2f = __half2float(__ushort_as_half(sr2.y & 0xFFFFu));
        const float sr3 = __half2float(__ushort_as_half(sr2.y >> 16));
        float v0 = (256.0f * (float)ci.x - c256f * su) * sc * sr0;
        float v1 = (256.0f * (float)ci.y - c256f * su) * sc * sr1;
        float v2 = (256.0f * (float)ci.z - c256f * su) * sc * sr2f;
        float v3 = (256.0f * (float)ci.w - c256f * su) * sc * sr3;
        {
            const float u0 = v0, u1 = v1; v0 = u0 + u1; v1 = u0 - u1;
            const float u2 = v2, u3 = v3; v2 = u2 + u3; v3 = u2 - u3;
        }
        {
            const float u0 = v0, u2 = v2; v0 = u0 + u2; v2 = u0 - u2;
            const float u1 = v1, u3 = v3; v1 = u1 + u3; v3 = u1 - u3;
        }
        fitq_fht_warp_stage<1>(v0, v1, v2, v3, lane);
        fitq_fht_warp_stage<2>(v0, v1, v2, v3, lane);
        fitq_fht_warp_stage<4>(v0, v1, v2, v3, lane);
        fitq_fht_warp_stage<8>(v0, v1, v2, v3, lane);
        fitq_fht_warp_stage<16>(v0, v1, v2, v3, lane);
        v0 *= inv_h; v1 *= inv_h; v2 *= inv_h; v3 *= inv_h;
        if (out_signs) {
            const uint32_t sb = (out_signs[col0 >> 5] >> (col0 & 31)) & 0xFu;
            if (sb & 1u) v0 = -v0;
            if (sb & 2u) v1 = -v1;
            if (sb & 4u) v2 = -v2;
            if (sb & 8u) v3 = -v3;
        }
        vv[bi][0] = v0; vv[bi][1] = v1; vv[bi][2] = v2; vv[bi][3] = v3;
        sum_sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, sum_sq))));
    }
    sum_sq = fitq_warp_reduce_sum(sum_sq);
    if (lane == 0) sums[warp] = sum_sq;
    __syncthreads();

    const float total = fitq_warp_reduce_sum(lane < 16 ? sums[lane] : 0.0f);
    const float inv_post = rsqrtf(total / 6656.0f + post_eps);
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int blk = warp + bi * 16;
        if (blk >= 52) break;
        const int col0 = blk * 128 + 4 * lane;
        const float4 res = *reinterpret_cast<const float4*>(residual + (size_t)row * 6656 + col0);
        const uint2 pw2 = *reinterpret_cast<const uint2*>(post_w + col0);
        const float pw0 = 1.0f + __bfloat162float(__ushort_as_bfloat16(pw2.x & 0xFFFFu));
        const float pw1 = 1.0f + __bfloat162float(__ushort_as_bfloat16(pw2.x >> 16));
        const float pw2f = 1.0f + __bfloat162float(__ushort_as_bfloat16(pw2.y & 0xFFFFu));
        const float pw3 = 1.0f + __bfloat162float(__ushort_as_bfloat16(pw2.y >> 16));
        const float y0 = fmaf(vv[bi][0] * inv_post, pw0, res.x);
        const float y1 = fmaf(vv[bi][1] * inv_post, pw1, res.y);
        const float y2 = fmaf(vv[bi][2] * inv_post, pw2f, res.z);
        const float y3 = fmaf(vv[bi][3] * inv_post, pw3, res.w);
        *reinterpret_cast<float4*>(residual + (size_t)row * 6656 + col0) = make_float4(y0, y1, y2, y3);
        const uint16_t b0 = __bfloat16_as_ushort(__float2bfloat16_rn(y0));
        const uint16_t b1 = __bfloat16_as_ushort(__float2bfloat16_rn(y1));
        const uint16_t b2 = __bfloat16_as_ushort(__float2bfloat16_rn(y2));
        const uint16_t b3 = __bfloat16_as_ushort(__float2bfloat16_rn(y3));
        *reinterpret_cast<uint2*>(values + col0) = make_uint2(
            static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
            static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16));
    }
    __syncthreads();

    float ss = 0.0f;
    if (tid < 416) {
        float x[16];
        fitq_load16_bf16(values + tid * 16, x);
#pragma unroll
        for (int e = 0; e < 16; ++e) ss = fmaf(x[e], x[e], ss);
    }
    ss = fitq_warp_reduce_sum(ss);
    if (!lane) red[warp] = ss;
    __syncthreads();
    ss = fitq_warp_reduce_sum(lane < 16 ? red[lane] : 0.0f);
    const float rms = rsqrtf(ss / 6656.0f + eps);
    fitq_register_quant<1,13,16>(values, norm_w, rms, sign_bits, a, amax_io, sum_a_io, rot_in);
}

// 융합 Q+AttnGate+K+V [8704 x 6656] cuBLAS INT8 GEMM 결과 c_i32 [M, 8704]를
// 1회 런치로 Q(4096)/AttnGate(4096)/K(256)/V(256) 4개 FP32 출력으로 역회전·기록한다.
extern "C" __global__ void __launch_bounds__(128) fitq_i32_qgkv_epilogue_kernel(
    const int32_t* __restrict__ c_i32,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const uint16_t* __restrict__ sr_q, const uint32_t* __restrict__ os_q, float* __restrict__ out_q, float unit_q,
    const uint16_t* __restrict__ sr_g, const uint32_t* __restrict__ os_g, float* __restrict__ out_g, float unit_g,
    const uint16_t* __restrict__ sr_k, const uint32_t* __restrict__ os_k, float* __restrict__ out_k, float unit_k,
    const uint16_t* __restrict__ sr_v, const uint32_t* __restrict__ os_v, float* __restrict__ out_v, float unit_v,
    int M,
    int c256_eff
) {
    constexpr int N_TOTAL = 8704; // 4096 + 4096 + 256 + 256 (모두 128의 배수)
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gm0 = blockIdx.y * 16 + warp * 4;
    const int n0 = blockIdx.x * 128;
    if (gm0 >= M || n0 >= N_TOTAL) return;

    const uint16_t* s_row;
    const uint32_t* out_signs;
    float* out;
    float unit;
    int local_n, out_stride;
    if (n0 < 4096) {
        s_row = sr_q; out_signs = os_q; out = out_q; unit = unit_q;
        local_n = n0; out_stride = 4096;
    } else if (n0 < 8192) {
        s_row = sr_g; out_signs = os_g; out = out_g; unit = unit_g;
        local_n = n0 - 4096; out_stride = 4096;
    } else if (n0 < 8448) {
        s_row = sr_k; out_signs = os_k; out = out_k; unit = unit_k;
        local_n = n0 - 8192; out_stride = 256;
    } else {
        s_row = sr_v; out_signs = os_v; out = out_v; unit = unit_v;
        local_n = n0 - 8448; out_stride = 256;
    }

    const int col_c = n0 + 4 * lane;
    const int col_o = local_n + 4 * lane;
    const uint2 sr2 = *reinterpret_cast<const uint2*>(s_row + col_o);
    const float sr0 = __half2float(__ushort_as_half(sr2.x & 0xFFFFu));
    const float sr1 = __half2float(__ushort_as_half(sr2.x >> 16));
    const float sr2f = __half2float(__ushort_as_half(sr2.y & 0xFFFFu));
    const float sr3 = __half2float(__ushort_as_half(sr2.y >> 16));
    const float c256f = (float)c256_eff;
    const float inv = fitq_inv_sqrt_block(128);
    const uint32_t sbits = out_signs ? ((out_signs[col_o >> 5] >> (col_o & 31)) & 0xFu) : 0u;

#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int gm = gm0 + rr;
        if (gm >= M) break;
        const float sc = (amax[gm] / 127.0f) * unit / 256.0f;
        const float su = (float)sum_a[gm];
        const int4 ci = *reinterpret_cast<const int4*>(c_i32 + (size_t)gm * N_TOTAL + col_c);
        float v0 = (256.0f * (float)ci.x - c256f * su) * sc * sr0;
        float v1 = (256.0f * (float)ci.y - c256f * su) * sc * sr1;
        float v2 = (256.0f * (float)ci.z - c256f * su) * sc * sr2f;
        float v3 = (256.0f * (float)ci.w - c256f * su) * sc * sr3;
        {
            const float u0 = v0, u1 = v1; v0 = u0 + u1; v1 = u0 - u1;
            const float u2 = v2, u3 = v3; v2 = u2 + u3; v3 = u2 - u3;
        }
        {
            const float u0 = v0, u2 = v2; v0 = u0 + u2; v2 = u0 - u2;
            const float u1 = v1, u3 = v3; v1 = u1 + u3; v3 = u1 - u3;
        }
        fitq_fht_warp_stage<1>(v0, v1, v2, v3, lane);
        fitq_fht_warp_stage<2>(v0, v1, v2, v3, lane);
        fitq_fht_warp_stage<4>(v0, v1, v2, v3, lane);
        fitq_fht_warp_stage<8>(v0, v1, v2, v3, lane);
        fitq_fht_warp_stage<16>(v0, v1, v2, v3, lane);
        v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
        if (sbits & 1u) v0 = -v0;
        if (sbits & 2u) v1 = -v1;
        if (sbits & 4u) v2 = -v2;
        if (sbits & 8u) v3 = -v3;
        *reinterpret_cast<float4*>(out + (size_t)gm * out_stride + col_o) = make_float4(v0, v1, v2, v3);
    }
}

// H128 역회전 + out_signs까지 적용한 한 행의 4열(한 레인) FP32 값을 읽는다.
__device__ __forceinline__ float4 fitq_qgkv_load_rot_row(
    const int32_t* __restrict__ c_i32,
    int gm,
    int col_c,
    float sc,
    float su,
    float c256f,
    float sr0,
    float sr1,
    float sr2,
    float sr3,
    float inv,
    uint32_t sbits,
    int lane
) {
    const int4 ci = *reinterpret_cast<const int4*>(c_i32 + (size_t)gm * 8704 + col_c);
    float v0 = (256.0f * (float)ci.x - c256f * su) * sc * sr0;
    float v1 = (256.0f * (float)ci.y - c256f * su) * sc * sr1;
    float v2 = (256.0f * (float)ci.z - c256f * su) * sc * sr2;
    float v3 = (256.0f * (float)ci.w - c256f * su) * sc * sr3;
    {
        const float u0 = v0, u1 = v1; v0 = u0 + u1; v1 = u0 - u1;
        const float u2 = v2, u3 = v3; v2 = u2 + u3; v3 = u2 - u3;
    }
    {
        const float u0 = v0, u2 = v2; v0 = u0 + u2; v2 = u0 - u2;
        const float u1 = v1, u3 = v3; v1 = u1 + u3; v3 = u1 - u3;
    }
    fitq_fht_warp_stage<1>(v0, v1, v2, v3, lane);
    fitq_fht_warp_stage<2>(v0, v1, v2, v3, lane);
    fitq_fht_warp_stage<4>(v0, v1, v2, v3, lane);
    fitq_fht_warp_stage<8>(v0, v1, v2, v3, lane);
    fitq_fht_warp_stage<16>(v0, v1, v2, v3, lane);
    v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
    if (sbits & 1u) v0 = -v0;
    if (sbits & 2u) v1 = -v1;
    if (sbits & 4u) v2 = -v2;
    if (sbits & 8u) v3 = -v3;
    return make_float4(v0, v1, v2, v3);
}

// 4개 값을 kv_store_head와 동일한 대칭 INT8 코드로 패킹한다.
__device__ __forceinline__ uint32_t fitq_qgkv_pack_i8x4(
    float v0, float v1, float v2, float v3, float inv
) {
    int32_t q0 = __float2int_rn(v0 * inv);
    int32_t q1 = __float2int_rn(v1 * inv);
    int32_t q2 = __float2int_rn(v2 * inv);
    int32_t q3 = __float2int_rn(v3 * inv);
    q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
    q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
    q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
    q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
    return (static_cast<uint32_t>(q0 & 0xFF))
        | (static_cast<uint32_t>(q1 & 0xFF) << 8)
        | (static_cast<uint32_t>(q2 & 0xFF) << 16)
        | (static_cast<uint32_t>(q3 & 0xFF) << 24);
}

// QGKV 융합 GEMM 결과 c_i32 [M, 8704]를 H128 역회전·out_signs 후
// Q(q_rope_out)·AttnGate(attn_gate_out)를 기록하고 K/V를 KV 스크래치 셀에
// K-Norm/RoPE + INT8 양자화까지 1-Pass로 직결한다.
extern "C" __global__ void __launch_bounds__(128) fitq_i32_qgkv_prep_append_kernel(
    const int32_t* __restrict__ c_i32,
    const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a,
    const uint16_t* __restrict__ sr_q, const uint32_t* __restrict__ os_q, float* __restrict__ out_q, float unit_q,
    const uint16_t* __restrict__ sr_g, const uint32_t* __restrict__ os_g, float* __restrict__ out_g, float unit_g,
    const uint16_t* __restrict__ sr_k, const uint32_t* __restrict__ os_k, float unit_k,
    const uint16_t* __restrict__ sr_v, const uint32_t* __restrict__ os_v, float unit_v,
    const float2* __restrict__ rope_table,
    uint8_t* __restrict__ kv_scratch,
    float theta,
    float q_scale,
    int M,
    int c256_eff,
    int cell_bytes
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gm0 = blockIdx.y * 16 + warp * 4;
    const int n0 = blockIdx.x * 128;
    if (gm0 >= M || n0 >= 8704) return;
    const float c256f = (float)c256_eff;
    const float inv = fitq_inv_sqrt_block(128);
    const int col_c = n0 + 4 * lane;

    if (n0 < 4096) {
        const int col_o = n0 + 4 * lane;
        const uint2 sr2 = *reinterpret_cast<const uint2*>(sr_q + col_o);
        const float sr0 = __half2float(__ushort_as_half(sr2.x & 0xFFFFu));
        const float sr1 = __half2float(__ushort_as_half(sr2.x >> 16));
        const float sr2f = __half2float(__ushort_as_half(sr2.y & 0xFFFFu));
        const float sr3 = __half2float(__ushort_as_half(sr2.y >> 16));
        const uint32_t sbits = os_q ? ((os_q[col_o >> 5] >> (col_o & 31)) & 0xFu) : 0u;
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int gm = gm0 + rr;
            if (gm >= M) break;
            const float sc = (amax[gm] / 127.0f) * unit_q / 256.0f;
            const float su = (float)sum_a[gm];
            const float4 v = fitq_qgkv_load_rot_row(
                c_i32, gm, col_c, sc, su, c256f, sr0, sr1, sr2f, sr3, inv, sbits, lane);
            const float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            const float f = q_scale / sqrtf(fitq_warp_reduce_sum(ss) / 128.0f + 1.0e-5f);
            const float vals[4] = {v.x, v.y, v.z, v.w};
            float y[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float a = vals[j] * f;
                float outv = a;
                if (theta > 0.0f) {
                    const float b = __shfl_xor_sync(0xffffffffu, a, 16);
                    const int d = (4 * lane + j) & 63;
                    const float2 rotation = rope_table[gm * 64 + d];
                    outv = a * rotation.x + (4 * lane < 64 ? -b : b) * rotation.y;
                }
                y[j] = outv;
            }
            *reinterpret_cast<float4*>(out_q + (size_t)gm * 4096 + col_o) =
                make_float4(y[0], y[1], y[2], y[3]);
        }
        return;
    }

    if (n0 < 8192) {
        const int col_o = n0 - 4096 + 4 * lane;
        const uint2 sr2 = *reinterpret_cast<const uint2*>(sr_g + col_o);
        const float sr0 = __half2float(__ushort_as_half(sr2.x & 0xFFFFu));
        const float sr1 = __half2float(__ushort_as_half(sr2.x >> 16));
        const float sr2f = __half2float(__ushort_as_half(sr2.y & 0xFFFFu));
        const float sr3 = __half2float(__ushort_as_half(sr2.y >> 16));
        const uint32_t sbits = os_g ? ((os_g[col_o >> 5] >> (col_o & 31)) & 0xFu) : 0u;
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int gm = gm0 + rr;
            if (gm >= M) break;
            const float sc = (amax[gm] / 127.0f) * unit_g / 256.0f;
            const float su = (float)sum_a[gm];
            const float4 v = fitq_qgkv_load_rot_row(
                c_i32, gm, col_c, sc, su, c256f, sr0, sr1, sr2f, sr3, inv, sbits, lane);
            *reinterpret_cast<float4*>(out_g + (size_t)gm * 4096 + col_o) = v;
        }
        return;
    }

    if (n0 < 8448) {
        const int kh = (n0 - 8192) >> 7;
        const int col_o = n0 - 8192 + 4 * lane;
        const uint2 sr2 = *reinterpret_cast<const uint2*>(sr_k + col_o);
        const float sr0 = __half2float(__ushort_as_half(sr2.x & 0xFFFFu));
        const float sr1 = __half2float(__ushort_as_half(sr2.x >> 16));
        const float sr2f = __half2float(__ushort_as_half(sr2.y & 0xFFFFu));
        const float sr3 = __half2float(__ushort_as_half(sr2.y >> 16));
        const uint32_t sbits = os_k ? ((os_k[col_o >> 5] >> (col_o & 31)) & 0xFu) : 0u;
        const int grp = lane >> 4;
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int gm = gm0 + rr;
            if (gm >= M) break;
            const float sc = (amax[gm] / 127.0f) * unit_k / 256.0f;
            const float su = (float)sum_a[gm];
            const float4 v = fitq_qgkv_load_rot_row(
                c_i32, gm, col_c, sc, su, c256f, sr0, sr1, sr2f, sr3, inv, sbits, lane);
            const float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            const float f = 1.0f / sqrtf(fitq_warp_reduce_sum(ss) / 128.0f + 1.0e-5f);
            const float vals[4] = {v.x, v.y, v.z, v.w};
            float y[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float a = vals[j] * f;
                float outv = a;
                if (theta > 0.0f) {
                    const float b = __shfl_xor_sync(0xffffffffu, a, 16);
                    const int d = (4 * lane + j) & 63;
                    const float2 rotation = rope_table[gm * 64 + d];
                    outv = a * rotation.x + (4 * lane < 64 ? -b : b) * rotation.y;
                }
                y[j] = outv;
            }
            float maxval = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
            maxval = fmaxf(maxval, __shfl_xor_sync(0xffffffffu, maxval, 1));
            maxval = fmaxf(maxval, __shfl_xor_sync(0xffffffffu, maxval, 2));
            maxval = fmaxf(maxval, __shfl_xor_sync(0xffffffffu, maxval, 4));
            maxval = fmaxf(maxval, __shfl_xor_sync(0xffffffffu, maxval, 8));
            const __half scale = __float2half_rn(maxval / 127.0f);
            __half* scales = reinterpret_cast<__half*>(kv_scratch + (size_t)gm * cell_bytes);
            int8_t* codes = reinterpret_cast<int8_t*>(scales + 8);
            if ((lane & 15) == 0) scales[2 * kh + grp] = scale;
            const float sd = __half2float(scale);
            const float qinv = sd > 0.f ? 1.f / sd : 0.f;
            *reinterpret_cast<uint32_t*>(codes + kh * 128 + 4 * lane) =
                fitq_qgkv_pack_i8x4(y[0], y[1], y[2], y[3], qinv);
        }
        return;
    }

    {
        const int kh = (n0 - 8448) >> 7;
        const int col_o = n0 - 8448 + 4 * lane;
        const uint2 sr2 = *reinterpret_cast<const uint2*>(sr_v + col_o);
        const float sr0 = __half2float(__ushort_as_half(sr2.x & 0xFFFFu));
        const float sr1 = __half2float(__ushort_as_half(sr2.x >> 16));
        const float sr2f = __half2float(__ushort_as_half(sr2.y & 0xFFFFu));
        const float sr3 = __half2float(__ushort_as_half(sr2.y >> 16));
        const uint32_t sbits = os_v ? ((os_v[col_o >> 5] >> (col_o & 31)) & 0xFu) : 0u;
        const int grp = lane >> 4;
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int gm = gm0 + rr;
            if (gm >= M) break;
            const float sc = (amax[gm] / 127.0f) * unit_v / 256.0f;
            const float su = (float)sum_a[gm];
            const float4 v = fitq_qgkv_load_rot_row(
                c_i32, gm, col_c, sc, su, c256f, sr0, sr1, sr2f, sr3, inv, sbits, lane);
            float maxval = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            maxval = fmaxf(maxval, __shfl_xor_sync(0xffffffffu, maxval, 1));
            maxval = fmaxf(maxval, __shfl_xor_sync(0xffffffffu, maxval, 2));
            maxval = fmaxf(maxval, __shfl_xor_sync(0xffffffffu, maxval, 4));
            maxval = fmaxf(maxval, __shfl_xor_sync(0xffffffffu, maxval, 8));
            const __half scale = __float2half_rn(maxval / 127.0f);
            __half* scales = reinterpret_cast<__half*>(kv_scratch + (size_t)gm * cell_bytes);
            int8_t* codes = reinterpret_cast<int8_t*>(scales + 8);
            if ((lane & 15) == 0) scales[2 * (2 + kh) + grp] = scale;
            const float sd = __half2float(scale);
            const float qinv = sd > 0.f ? 1.f / sd : 0.f;
            *reinterpret_cast<uint32_t*>(codes + (2 + kh) * 128 + 4 * lane) =
                fitq_qgkv_pack_i8x4(v.x, v.y, v.z, v.w, qinv);
        }
    }
}

__device__ __forceinline__ void fitq_epilogue_block128_i32(
    const int32_t* __restrict__ c_row,
    const uint16_t* __restrict__ s_row,
    const uint32_t* __restrict__ out_signs,
    float sc,
    float su,
    float c256f,
    int col0,
    int lane,
    float out_v[16]
) {
    const float inv128 = 0.08838834764831845f; // 1/sqrt(128)
    const int4* c4 = reinterpret_cast<const int4*>(c_row + col0);
    const uint2* s2 = reinterpret_cast<const uint2*>(s_row + col0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int4 ci = __ldg(c4 + i);
        const uint2 sr = __ldg(s2 + i);
        const float sr0 = __half2float(__ushort_as_half(sr.x & 0xFFFFu));
        const float sr1 = __half2float(__ushort_as_half(sr.x >> 16));
        const float sr2 = __half2float(__ushort_as_half(sr.y & 0xFFFFu));
        const float sr3 = __half2float(__ushort_as_half(sr.y >> 16));
        out_v[4 * i + 0] = (256.0f * (float)ci.x - c256f * su) * sc * sr0;
        out_v[4 * i + 1] = (256.0f * (float)ci.y - c256f * su) * sc * sr1;
        out_v[4 * i + 2] = (256.0f * (float)ci.z - c256f * su) * sc * sr2;
        out_v[4 * i + 3] = (256.0f * (float)ci.w - c256f * su) * sc * sr3;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int len = 1 << s;
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            if ((e & len) == 0) {
                const float a = out_v[e], b = out_v[e + len];
                out_v[e] = a + b;
                out_v[e + len] = a - b;
            }
        }
    }
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        const int lm = 1 << s;
        const bool upper = (lane & lm) != 0;
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            const float o = __shfl_xor_sync(0xffffffffu, out_v[e], lm);
            out_v[e] = upper ? (o - out_v[e]) : (out_v[e] + o);
        }
    }
    const uint32_t sbits = out_signs ? ((out_signs[col0 >> 5] >> (col0 & 31)) & 0xFFFFu) : 0u;
#pragma unroll
    for (int e = 0; e < 16; ++e) {
        float y = out_v[e] * inv128;
        if ((sbits >> e) & 1u) y = -y;
        out_v[e] = __bfloat162float(__float2bfloat16_rn(y));
    }
}

// 대형 프리필 FFN 직결 커널: Gate/Up c_i32 -> 128-역FHT -> SiLU*Up -> 512-순FHT -> Down INT8 A.
// Gate/Up epilogue 2회와 FP32 중간 VRAM 왕복(33 GB/청크)을 완전 제거한다(0 B stack / 0 B spill).
extern "C" __global__ void __launch_bounds__(640) fitq_i32_swiglu_down_quant_kernel(
    const int32_t* __restrict__ c_gate,
    const int32_t* __restrict__ c_up,
    const float* __restrict__ in_amax,
    const int32_t* __restrict__ in_sum_a,
    const uint16_t* __restrict__ srow_gate,
    const uint32_t* __restrict__ osign_gate,
    float unit_gate,
    const uint16_t* __restrict__ srow_up,
    const uint32_t* __restrict__ osign_up,
    float unit_up,
    const uint32_t* __restrict__ down_signs,
    int8_t* __restrict__ out_a,
    float* __restrict__ out_amax,
    int32_t* __restrict__ out_sum_a,
    int M,
    int K,
    int c256_eff
) {
    constexpr int CHUNKS = 39;
    constexpr int WARPS = 20;
    constexpr int ROUNDS = 2;
    if (blockIdx.x >= M || K != 19968) return;

    __shared__ float red_m[32];
    __shared__ int red_s[32];
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float am_in = in_amax[row];
    const float sc_g = (am_in / 127.0f) * unit_gate / 256.0f;
    const float sc_u = (am_in / 127.0f) * unit_up / 256.0f;
    const float su = (float)in_sum_a[row];
    const float c256f = (float)c256_eff;
    const float inv512 = fitq_inv_sqrt_block(512);
    const int32_t* cg_row = c_gate + (size_t)row * K;
    const int32_t* cu_row = c_up + (size_t)row * K;

    float v[ROUNDS][16];
    float peak = 0.0f;
#pragma unroll
    for (int i = 0; i < ROUNDS; ++i) {
        const int c = warp + i * WARPS;
        if (c < CHUNKS) {
            const int col0 = c * 512 + lane * 16;
            float g[16], u[16];
            fitq_epilogue_block128_i32(cg_row, srow_gate, osign_gate, sc_g, su, c256f, col0, lane, g);
            fitq_epilogue_block128_i32(cu_row, srow_up, osign_up, sc_u, su, c256f, col0, lane, u);
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                v[i][e] = (g[e] / (1.0f + expf(-g[e]))) * u[e];
            }
            if (down_signs) {
                const uint32_t sw = (down_signs[col0 >> 5] >> (col0 & 31)) & 0xFFFFu;
#pragma unroll
                for (int e = 0; e < 16; ++e)
                    if ((sw >> e) & 1u) v[i][e] = -v[i][e];
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int len = 1 << s;
#pragma unroll
                for (int e = 0; e < 16; ++e) {
                    if ((e & len) == 0) {
                        const float a = v[i][e], b = v[i][e + len];
                        v[i][e] = a + b;
                        v[i][e + len] = a - b;
                    }
                }
            }
#pragma unroll
            for (int s = 0; s < 5; ++s) {
                const int lm = 1 << s;
                const bool upper = (lane & lm) != 0;
#pragma unroll
                for (int e = 0; e < 16; ++e) {
                    const float o = __shfl_xor_sync(0xffffffffu, v[i][e], lm);
                    v[i][e] = upper ? (o - v[i][e]) : (v[i][e] + o);
                }
            }
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                v[i][e] *= inv512;
                peak = fmaxf(peak, fabsf(v[i][e]));
            }
        }
    }
    const int bits = __reduce_max_sync(0xffffffffu, __float_as_int(peak));
    if (!lane) red_m[warp] = __int_as_float(bits);
    __syncthreads();
    const int max_bits = __reduce_max_sync(0xffffffffu, lane < WARPS ? __float_as_int(red_m[lane]) : 0);
    peak = fmaxf(1.e-8f, __int_as_float(max_bits));
    if (!threadIdx.x) out_amax[row] = peak;
    const float scale = 127.0f / peak;
    int sum = 0;
#pragma unroll
    for (int i = 0; i < ROUNDS; ++i) {
        const int c = warp + i * WARPS;
        if (c < CHUNKS) {
            uint32_t words[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t w = 0;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int q = __float2int_rn(v[i][4 * j + e] * scale);
                    w |= (q & 255u) << (8 * e);
                }
                words[j] = w;
                sum = __dp4a((int)w, 0x01010101, sum);
            }
            *reinterpret_cast<uint4*>(out_a + ((size_t)row * CHUNKS + c) * 512 + lane * 16) =
                make_uint4(words[0], words[1], words[2], words[3]);
        }
    }
    const int warp_sum = __reduce_add_sync(0xffffffffu, sum);
    if (!lane) red_s[warp] = warp_sum;
    __syncthreads();
    if (!warp) {
        const int total = __reduce_add_sync(0xffffffffu, lane < WARPS ? red_s[lane] : 0);
        if (!lane && out_sum_a) out_sum_a[row] = total;
    }
}
