// `fitq_fast_sm86` — FITQ1 fast/split 양자화 커널.
// fitq_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 fitq_common.cuh.
// 호스트는 `cubin_registry::SPLIT_GROUPS`로 `fitq_sm86` 그룹의 모듈 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "fitq_common.cuh"

// 드래프터의 각 투영은 서로 다른 부호와 행 스케일을 가진다.
extern "C" __global__ void __launch_bounds__(416) fitq_fast_multi_quant_kernel(
    const __nv_bfloat16* x, const uint32_t* s0, const uint32_t* s1, const uint32_t* s2,
    int8_t* a, float* amax, int* sum_a
) {
    const int off = blockIdx.y * gridDim.x;
    const uint32_t* signs = blockIdx.y == 0 ? s0 : blockIdx.y == 1 ? s1 : s2;
    fitq_register_quant<0,13,13>(x + blockIdx.x * 6656, x, 1.f, signs,
        a + off * 6656, amax + off, sum_a + off, 512);
}

// 16열 한 그룹을 한 레인이 맡아 두 탭의 합을 BF16으로 반올림한다.
// 다음 FHT도 같은 레인이 같은 16열을 읽으므로 블록 간 임시 버퍼가 필요 없다.
extern "C" __global__ void __launch_bounds__(416) fitq_fast_conv_quant_kernel(
    const float* xn, const float* dyn, const __nv_bfloat16* base,
    const uint32_t* s0, const uint32_t* s1, const uint32_t* s2,
    int8_t* a, float* amax, int* sum_a
) {
    constexpr int H = 6656, G = H/16;
    __shared__ __align__(16) __nv_bfloat16 values[H];
    const int row = blockIdx.x, col = threadIdx.x * 16;
    const float* d = dyn + row * 4*G + threadIdx.x;
    const float* x = xn + row * H + col;
    float w0[16], w1[16];
    fitq_load16_bf16(base + col, w0);
    fitq_load16_bf16(base + H + col, w1);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        // 비융합 커널과 동일하게 현재 탭을 먼저 반올림하고 이전 탭에 FMA를 쓴다.
        float y = __fmul_rn(w0[i] + d[0], x[i]);
        if (row) y = fmaf(w1[i] + d[G], x[i-H], y);
        values[col+i] = __float2bfloat16_rn(y);
    }
    const int off = blockIdx.y * gridDim.x;
    const uint32_t* signs = blockIdx.y == 0 ? s0 : blockIdx.y == 1 ? s1 : s2;
    fitq_register_quant<0,13,13>(values, values, 1.f, signs,
        a + off * H, amax + off, sum_a + off, 512);
}

// 동적 컨볼루션 입력은 회전 없는 plain8이다. 기존 256스레드 RMS 순서와
// BF16 반올림을 지키고, 컨볼루션에 필요한 FP32 출력만 별도로 보관한다.
extern "C" __global__ void __launch_bounds__(256) fitq_fast_draft_norm_kernel(
    const float* x, const __nv_bfloat16* weight, float* xn,
    int8_t* a, float* amax, int* sum_a, float eps
) {
    __shared__ float partial[8];
    __shared__ int red_m[8], red_s[8];
    const int row = blockIdx.x, tid = threadIdx.x, base = row * 6656 + tid;
    float v[26], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 26; ++i) {
        v[i] = x[base + 256*i];
        ss = fmaf(v[i], v[i], ss);
    }
    ss = fitq_warp_reduce_sum(ss);
    if (!(tid & 31)) partial[tid >> 5] = ss;
    __syncthreads();
    float total = 0.f, peak = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) total += partial[i];
    const float inv = rsqrtf(total / 6656.f + eps);
#pragma unroll
    for (int i = 0; i < 26; ++i) {
        const float y = v[i] * inv * __bfloat162float(weight[tid + 256*i]);
        xn[base + 256*i] = y;
        v[i] = __bfloat162float(__float2bfloat16_rn(y));
        peak = fmaxf(peak, fabsf(v[i]));
    }
    const int lane = tid & 31;
    const int bits = __reduce_max_sync(0xffffffffu, __float_as_int(peak));
    if (!lane) red_m[tid >> 5] = bits;
    __syncthreads();
    peak = fmaxf(1.e-8f, __int_as_float(__reduce_max_sync(0xffffffffu, lane < 8 ? red_m[lane] : 0)));
    if (!tid) amax[row] = peak;
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 26; ++i) {
        const int q = __float2int_rn(v[i] * (127.f / peak));
        a[base + 256*i] = (int8_t)q;
        sum += q;
    }
    const int part = __reduce_add_sync(0xffffffffu, sum);
    if (!lane) red_s[tid >> 5] = part;
    __syncthreads();
    if (tid < 32) {
        const int result = __reduce_add_sync(0xffffffffu, lane < 8 ? red_s[lane] : 0);
        if (!lane) sum_a[row] = result;
    }
}

extern "C" __global__ void __launch_bounds__(640) fitq_fast_down_quant_kernel(
    const float* gate, const float* up, const uint32_t* signs, int8_t* a,
    float* amax, int* sum_a, int M, int K, int draft
) {
    if (blockIdx.x >= M || K != 19968) return;
    const size_t offset = (size_t)blockIdx.x * K;
    if (draft)
        fitq_register_quant<5,39,20>(gate + offset, up + offset, 1.f, signs, a, amax, sum_a, 512);
    else
        fitq_register_quant<2,39,20>(gate + offset, up + offset, 1.f, signs, a, amax, sum_a, 512);
}

template <int MODE, typename TX, typename TA>
__device__ __forceinline__ void fitq_fast_quant_body(
    const TX* __restrict__ x, const TA* __restrict__ aux_base,
    float eps, const uint32_t* __restrict__ sign_bits, int8_t* __restrict__ a,
    float* __restrict__ amax_out, int32_t* __restrict__ sum_a, int M, int K, int rot_in
) {
    __shared__ float red_s[32];
    __shared__ float red_m[32];
    __shared__ float red_q[32];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int nchunks = K >> 9;
    const TX* xr = x + (size_t)row * K;
    // RMSNorm 가중치는 행 공용, SwiGLU up은 행별.
    const TA* aux = (MODE == 2) ? aux_base + (size_t)row * K : aux_base;
    float inv_rms = 1.0f;
    if (MODE == 1) {
        float ss = 0.0f;
        for (int c = warp; c < nchunks; c += nwarps) {
            float v[16];
            fitq_load16_bf16(xr + c * 512 + lane * 16, v);
#pragma unroll
            for (int e = 0; e < 16; ++e) ss = fmaf(v[e], v[e], ss);
        }
        ss = fitq_block_reduce_sum(ss, red_s);
        inv_rms = rsqrtf(ss / (float)K + eps);
    }
    const float inv = (rot_in > 1) ? fitq_inv_sqrt_block(rot_in) : 1.0f;
    float lmax = 0.0f;
    for (int c = warp; c < nchunks; c += nwarps) {
        float v[16];
        fitq_fast_chunk<MODE, TX, TA>(v, xr, aux, inv_rms, sign_bits, c * 512 + lane * 16, rot_in, inv, lane);
#pragma unroll
        for (int e = 0; e < 16; ++e) lmax = fmaxf(lmax, fabsf(v[e]));
    }
    float amax = fitq_block_reduce_max(lmax, red_m);
    amax = fmaxf(amax, 1e-8f);
    if (threadIdx.x == 0) amax_out[row] = amax;
    const float qscale = 127.0f / amax;
    int32_t isum = 0;
    for (int c = warp; c < nchunks; c += nwarps) {
        float v[16];
        const int col0 = c * 512 + lane * 16;
        fitq_fast_chunk<MODE, TX, TA>(v, xr, aux, inv_rms, sign_bits, col0, rot_in, inv, lane);
        uint32_t pk[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t word = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int q = __float2int_rn(v[i * 4 + j] * qscale);
                q = max(-127, min(127, q));
                isum += q;
                word |= ((uint32_t)(q & 0xFF)) << (8 * j);
            }
            pk[i] = word;
        }
        *reinterpret_cast<uint4*>(a + (size_t)row * K + col0) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
    }
    if (sum_a) {
        const float sf = fitq_block_reduce_sum((float)isum, red_q);
        if (threadIdx.x == 0) sum_a[row] = (int32_t)sf;
    }
}

extern "C" __global__ void __launch_bounds__(FITQ_FAST_THREADS) fitq_fast_quant_i8_kernel(
    const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ sign_bits,
    int8_t* __restrict__ a, float* __restrict__ amax_out, int32_t* __restrict__ sum_a,
    int M, int K, int rot_in
) {
    fitq_fast_quant_body<0, __nv_bfloat16, __nv_bfloat16>(x, (const __nv_bfloat16*)nullptr, 0.0f, sign_bits, a, amax_out, sum_a, M, K, rot_in);
}

extern "C" __global__ void __launch_bounds__(FITQ_FAST_THREADS) fitq_fast_rmsnorm_quant_i8_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight, float eps,
    const uint32_t* __restrict__ sign_bits, int8_t* __restrict__ a,
    float* __restrict__ amax_out, int32_t* __restrict__ sum_a, int M, int K, int rot_in
) {
    fitq_fast_quant_body<1, __nv_bfloat16, __nv_bfloat16>(x, weight, eps, sign_bits, a, amax_out, sum_a, M, K, rot_in);
}

extern "C" __global__ void __launch_bounds__(FITQ_FAST_THREADS) fitq_fast_swiglu_quant_i8_kernel(
    const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
    const uint32_t* __restrict__ sign_bits, int8_t* __restrict__ a,
    float* __restrict__ amax_out, int32_t* __restrict__ sum_a, int M, int K, int rot_in
) {
    fitq_fast_quant_body<2, __nv_bfloat16, __nv_bfloat16>(gate, up, 0.0f, sign_bits, a, amax_out, sum_a, M, K, rot_in);
}

// f32 입력 직결 변형: 별도 f32→bf16 변환 런치를 제거한다(값은 동일).
extern "C" __global__ void __launch_bounds__(FITQ_FAST_THREADS) fitq_fast_rmsnorm_quant_f32in_kernel(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ weight, float eps,
    const uint32_t* __restrict__ sign_bits, int8_t* __restrict__ a,
    float* __restrict__ amax_out, int32_t* __restrict__ sum_a, int M, int K, int rot_in
) {
    fitq_fast_quant_body<1, float, __nv_bfloat16>(x, weight, eps, sign_bits, a, amax_out, sum_a, M, K, rot_in);
}

extern "C" __global__ void __launch_bounds__(FITQ_FAST_THREADS) fitq_fast_swiglu_quant_f32in_kernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    const uint32_t* __restrict__ sign_bits, int8_t* __restrict__ a,
    float* __restrict__ amax_out, int32_t* __restrict__ sum_a, int M, int K, int rot_in
) {
    fitq_fast_quant_body<2, float, float>(gate, up, 0.0f, sign_bits, a, amax_out, sum_a, M, K, rot_in);
}

template <int MODE, typename TX>
__device__ __forceinline__ void fitq_split_amax_body(
    const TX* __restrict__ x, const TX* __restrict__ aux_base,
    const uint32_t* __restrict__ sign_bits, float* __restrict__ pmax,
    int32_t* __restrict__ sum_a, int M, int K, int rot_in
) {
    __shared__ float red_m[FITQ_SPLIT_WARPS];
    const int row = blockIdx.x, split = blockIdx.y, S = gridDim.y;
    if (row >= M) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int c = split * FITQ_SPLIT_WARPS + warp;
    const int nchunks = K >> 9;
    const TX* xr = x + (size_t)row * K;
    const TX* aux = (MODE == 2) ? aux_base + (size_t)row * K : aux_base;
    const float inv = (rot_in > 1) ? fitq_inv_sqrt_block(rot_in) : 1.0f;
    float lmax = 0.0f;
    if (c < nchunks) {
        float v[16];
        fitq_fast_chunk<MODE, TX, TX>(v, xr, aux, 1.0f, sign_bits, c * 512 + lane * 16, rot_in, inv, lane);
#pragma unroll
        for (int e = 0; e < 16; ++e) lmax = fmaxf(lmax, fabsf(v[e]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    if (lane == 0) red_m[warp] = lmax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = red_m[0];
#pragma unroll
        for (int w = 1; w < FITQ_SPLIT_WARPS; ++w) m = fmaxf(m, red_m[w]);
        pmax[row * S + split] = m;
        if (split == 0 && sum_a) sum_a[row] = 0;
    }
}

template <int MODE, typename TX>
__device__ __forceinline__ void fitq_split_quant_body(
    const TX* __restrict__ x, const TX* __restrict__ aux_base,
    const uint32_t* __restrict__ sign_bits, const float* __restrict__ pmax,
    int8_t* __restrict__ a, float* __restrict__ amax_out, int32_t* __restrict__ sum_a,
    int M, int K, int rot_in
) {
    __shared__ int32_t red_q[FITQ_SPLIT_WARPS];
    const int row = blockIdx.x, split = blockIdx.y, S = gridDim.y;
    if (row >= M) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float amax = 0.0f;
    for (int s = 0; s < S; ++s) amax = fmaxf(amax, pmax[row * S + s]);
    amax = fmaxf(amax, 1e-8f);
    if (split == 0 && threadIdx.x == 0) amax_out[row] = amax;
    const float qscale = 127.0f / amax;
    const int c = split * FITQ_SPLIT_WARPS + warp;
    const int nchunks = K >> 9;
    const TX* xr = x + (size_t)row * K;
    const TX* aux = (MODE == 2) ? aux_base + (size_t)row * K : aux_base;
    const float inv = (rot_in > 1) ? fitq_inv_sqrt_block(rot_in) : 1.0f;
    int32_t isum = 0;
    if (c < nchunks) {
        float v[16];
        const int col0 = c * 512 + lane * 16;
        fitq_fast_chunk<MODE, TX, TX>(v, xr, aux, 1.0f, sign_bits, col0, rot_in, inv, lane);
        uint32_t pk[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t word = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int q = __float2int_rn(v[i * 4 + j] * qscale);
                q = max(-127, min(127, q));
                isum += q;
                word |= ((uint32_t)(q & 0xFF)) << (8 * j);
            }
            pk[i] = word;
        }
        *reinterpret_cast<uint4*>(a + (size_t)row * K + col0) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
    }
    if (sum_a) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) isum += __shfl_xor_sync(0xffffffffu, isum, o);
        if (lane == 0) red_q[warp] = isum;
        __syncthreads();
        if (threadIdx.x == 0) {
            int32_t t = 0;
#pragma unroll
            for (int w = 0; w < FITQ_SPLIT_WARPS; ++w) t += red_q[w];
            atomicAdd(&sum_a[row], t);
        }
    }
}

extern "C" __global__ void __launch_bounds__(FITQ_SPLIT_THREADS) fitq_split_swiglu_amax_f32in_kernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    const uint32_t* __restrict__ sign_bits, float* __restrict__ pmax,
    int32_t* __restrict__ sum_a, int M, int K, int rot_in
) {
    fitq_split_amax_body<2, float>(gate, up, sign_bits, pmax, sum_a, M, K, rot_in);
}

extern "C" __global__ void __launch_bounds__(FITQ_SPLIT_THREADS) fitq_split_swiglu_quant_f32in_kernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    const uint32_t* __restrict__ sign_bits, const float* __restrict__ pmax,
    int8_t* __restrict__ a, float* __restrict__ amax_out, int32_t* __restrict__ sum_a,
    int M, int K, int rot_in
) {
    fitq_split_quant_body<2, float>(gate, up, sign_bits, pmax, a, amax_out, sum_a, M, K, rot_in);
}

extern "C" __global__ void __launch_bounds__(FITQ_SPLIT_THREADS) fitq_split_amax_i8_kernel(
    const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ sign_bits,
    float* __restrict__ pmax, int32_t* __restrict__ sum_a, int M, int K, int rot_in
) {
    fitq_split_amax_body<0, __nv_bfloat16>(x, (const __nv_bfloat16*)nullptr, sign_bits, pmax, sum_a, M, K, rot_in);
}

extern "C" __global__ void __launch_bounds__(FITQ_SPLIT_THREADS) fitq_split_quant_i8_kernel(
    const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ sign_bits,
    const float* __restrict__ pmax, int8_t* __restrict__ a, float* __restrict__ amax_out,
    int32_t* __restrict__ sum_a, int M, int K, int rot_in
) {
    fitq_split_quant_body<0, __nv_bfloat16>(x, (const __nv_bfloat16*)nullptr, sign_bits, pmax, a, amax_out, sum_a, M, K, rot_in);
}

extern "C" __global__ void __launch_bounds__(256) fitq_fast_draft_o_kernel(
    const float* x, const uint32_t* signs, int8_t* a, float* amax, int* sum_a, int M
) {
    fitq_fht4096_quant_body<0, float>(x, nullptr, signs, a, amax, sum_a, M);
}

extern "C" __global__ void __launch_bounds__(256) fitq_fast_fht4096_quant_i8_kernel(
    const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ sign_bits,
    int8_t* __restrict__ a, float* __restrict__ amax_out, int32_t* __restrict__ sum_a, int M
) {
    fitq_fht4096_quant_body<0, __nv_bfloat16>(x, (const __nv_bfloat16*)nullptr, sign_bits, a, amax_out, sum_a, M);
}
