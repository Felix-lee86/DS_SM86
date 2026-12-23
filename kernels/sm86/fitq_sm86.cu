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

// attn_sm86.cu의 split-KV 스크래치 레이아웃(행 32 × q헤드 32 × 청크 16)과 1:1.
#define FITQ_PART_SPLITS 16
#define FITQ_PART_O_FLOATS (32 * 32 * FITQ_PART_SPLITS * 128)  // ATTN_SPLITKV_MAX_ROWS(=32)와 동기
#define FITQ_PART_STATS_FLOATS (32 * 32 * FITQ_PART_SPLITS)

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
// 워프 레지스터 FHT 고속 활성 양자화 (rot_in ≤ 512, K % 512 == 0, 16B 정렬)
// - 512원소 청크 1개를 워프 1개가 담당: 레인 l이 청크[l*16, l*16+16)을 레지스터에 보유.
// - len<16 단계는 레지스터 내부, len≥16 단계는 __shfl_xor로 수행(__syncthreads 0회).
//   버터플라이 단계·쌍·연산 순서가 fitq_fht_inplace와 동일하므로 결과가 비트 단위로 같다.
// - rot_in=1(회전 없음)도 같은 경로로 처리(기존 커널은 원소마다 배리어 2회로 직렬화).
// - 행 합 Σa를 융합해 fitq_i8_row_sum_kernel 런치를 제거한다(sum_a=null이면 생략).
// ---------------------------------------------------------------------------
static constexpr int FITQ_FAST_THREADS = 512;

__device__ __forceinline__ void fitq_load16_bf16(const __nv_bfloat16* p, float* v) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    const uint4 a = q[0], b = q[1];
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[2 * i] = __uint_as_float(w[i] << 16);
        v[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
    }
}

// f32 입력: BF16 RN 반올림 후 사용(별도 f32→bf16 변환 커널 + BF16 로드와 동일한 값).
__device__ __forceinline__ void fitq_load16_bf16(const float* p, float* v) {
    const float4* q = reinterpret_cast<const float4*>(p);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 f = __ldg(q + i);
        v[4 * i] = __bfloat162float(__float2bfloat16_rn(f.x));
        v[4 * i + 1] = __bfloat162float(__float2bfloat16_rn(f.y));
        v[4 * i + 2] = __bfloat162float(__float2bfloat16_rn(f.z));
        v[4 * i + 3] = __bfloat162float(__float2bfloat16_rn(f.w));
    }
}

// MODE 0: x, 1: x*inv_rms*w(RMSNorm), 2: silu(gate)*up,
// 3: bf16(attn*sigmoid(gate))(attn_gate_bf16_kernel과 같은 식, x=attn f32, aux=gate f32).
// 결과에 부호·FHT·1/sqrt(b) 적용.
template <int MODE, typename TX, typename TA>
__device__ __forceinline__ void fitq_fast_chunk(
    float* v, const TX* xr, const TA* aux, float inv_rms,
    const uint32_t* sign_bits, int col0, int rot_in, float inv, int lane
) {
    if (MODE == 4) {
        // split-KV 청크 부분합 병합(attn_splitkv_reduce_kernel과 같은 식·같은 순서)
        // + AttnGate. xr = 부분합 스크래치 베이스, 행 = blockIdx.x, 헤드 = col0/128.
        const float* part = reinterpret_cast<const float*>(xr);
        const int64_t head_base =
            (static_cast<int64_t>(blockIdx.x) * 32 + (col0 >> 7)) * FITQ_PART_SPLITS;
        const float* pm = part + FITQ_PART_O_FLOATS + head_base;
        const float* pl = pm + FITQ_PART_STATS_FLOATS;
        float peak = -INFINITY;
#pragma unroll
        for (int s = 0; s < FITQ_PART_SPLITS; ++s)
            if (pl[s] > 0.0f) peak = fmaxf(peak, pm[s]);
        float acc[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) acc[e] = 0.0f;
        if (peak != -INFINITY) {
            float denom = 0.0f;
#pragma unroll
            for (int s = 0; s < FITQ_PART_SPLITS; ++s) {
                const float ls = pl[s];
                if (ls <= 0.0f) continue;
                const float w = __expf(pm[s] - peak);
                denom += ls * w;
                const float4* o4 = reinterpret_cast<const float4*>(
                    part + (head_base + s) * 128 + (col0 & 127));
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 o = o4[i];
                    acc[4 * i + 0] += o.x * w;
                    acc[4 * i + 1] += o.y * w;
                    acc[4 * i + 2] += o.z * w;
                    acc[4 * i + 3] += o.w * w;
                }
            }
            const float rinv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
#pragma unroll
            for (int e = 0; e < 16; ++e) acc[e] *= rinv;
        }
        const float4* g4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(aux) + col0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 gf = __ldg(g4 + i);
            const float gg[4] = {gf.x, gf.y, gf.z, gf.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float sig = 1.0f / (1.0f + expf(-gg[e]));
                v[4 * i + e] = __bfloat162float(__float2bfloat16_rn(acc[4 * i + e] * sig));
            }
        }
    } else if (MODE == 5) {
        // 드래프터는 FP32에서 SwiGLU를 끝낸 뒤에만 BF16으로 반올림한다.
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 g = reinterpret_cast<const float4*>(xr + col0)[i];
            const float4 u = reinterpret_cast<const float4*>(aux + col0)[i];
            const float gv[4] = {g.x, g.y, g.z, g.w}, uv[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float silu = gv[e] / (1.f + expf(-gv[e]));
                v[4*i+e] = __bfloat162float(__float2bfloat16_rn(silu * uv[e]));
            }
        }
    } else if (MODE == 3) {
        const float4* a4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(xr) + col0);
        const float4* g4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(aux) + col0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 af = __ldg(a4 + i), gf = __ldg(g4 + i);
            const float aa[4] = {af.x, af.y, af.z, af.w}, gg[4] = {gf.x, gf.y, gf.z, gf.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float sig = 1.0f / (1.0f + expf(-gg[e]));
                v[4 * i + e] = __bfloat162float(__float2bfloat16_rn(aa[e] * sig));
            }
        }
    } else {
        fitq_load16_bf16(xr + col0, v);
    }
    if (MODE == 1) {
        float wt[16];
        fitq_load16_bf16(aux + col0, wt);
#pragma unroll
        for (int e = 0; e < 16; ++e) v[e] = v[e] * inv_rms * wt[e];
    } else if (MODE == 2) {
        float u[16];
        fitq_load16_bf16(aux + col0, u);
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            const float g = v[e];
            v[e] = (g / (1.0f + expf(-g))) * u[e];
        }
    }
    if (sign_bits) {
        const uint32_t sw = sign_bits[col0 >> 5] >> (col0 & 31);
#pragma unroll
        for (int e = 0; e < 16; ++e)
            if ((sw >> e) & 1u) v[e] = -v[e];
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int len = 1 << s;
        if (len < rot_in) {
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                if ((e & len) == 0) {
                    const float a = v[e], b = v[e + len];
                    v[e] = a + b;
                    v[e + len] = a - b;
                }
            }
        }
    }
#pragma unroll
    for (int s = 0; s < 5; ++s) {
        const int lm = 1 << s;
        if ((16 << s) < rot_in) {
            const bool upper = (lane & lm) != 0;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const float o = __shfl_xor_sync(0xffffffffu, v[e], lm);
                v[e] = upper ? (o - v[e]) : (v[e] + o);
            }
        }
    }
#pragma unroll
    for (int e = 0; e < 16; ++e) v[e] *= inv;
}

// 행 최대값이 확정될 때까지 변환 결과를 레지스터에 보관한다.
// 6656열은 13워프, 19968열은 20워프 × 최대 2청크로 처리한다.
template <int MODE, int CHUNKS, int WARPS, typename TX, typename TA>
__device__ __forceinline__ void fitq_register_quant(
    const TX* x, const TA* aux, float rms, const uint32_t* signs,
    int8_t* a, float* amax, int* sum_a, int rot
) {
    __shared__ float red_m[32];
    __shared__ int red_s[32];
    constexpr int rounds = (CHUNKS + WARPS - 1) / WARPS;
    const int row = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float inv = fitq_inv_sqrt_block(rot);
    float v[rounds][16], peak = 0.f;
#pragma unroll
    for (int i = 0; i < rounds; ++i) {
        const int c = warp + i * WARPS;
        if (c < CHUNKS) {
            fitq_fast_chunk<MODE>(v[i], x, aux, rms, signs, c * 512 + lane * 16, rot, inv, lane);
#pragma unroll
            for (int e = 0; e < 16; ++e) peak = fmaxf(peak, fabsf(v[i][e]));
        }
    }
    // 절댓값은 0 이상이므로 비트의 정수 순서와 수치 순서가 같다.
    const int bits = __reduce_max_sync(0xffffffffu, __float_as_int(peak));
    if (!lane) red_m[warp] = __int_as_float(bits);
    __syncthreads();
    const int max_bits = __reduce_max_sync(0xffffffffu, lane < WARPS ? __float_as_int(red_m[lane]) : 0);
    peak = fmaxf(1.e-8f, __int_as_float(max_bits));
    if (!threadIdx.x) amax[row] = peak;
    const float scale = 127.f / peak;
    int sum = 0;
#pragma unroll
    for (int i = 0; i < rounds; ++i) {
        const int c = warp + i * WARPS;
        if (c < CHUNKS) {
            uint32_t words[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t w = 0;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int q = __float2int_rn(v[i][4*j+e] * scale);
                    w |= (q & 255u) << (8*e);
                }
                words[j] = w;
                sum = __dp4a((int)w, 0x01010101, sum);
            }
            *reinterpret_cast<uint4*>(a + (row * CHUNKS + c) * 512 + lane * 16) =
                make_uint4(words[0], words[1], words[2], words[3]);
        }
    }
    const int warp_sum = __reduce_add_sync(0xffffffffu, sum);
    if (!lane) red_s[warp] = warp_sum;
    __syncthreads();
    if (!warp) {
        const int total = __reduce_add_sync(0xffffffffu, lane < WARPS ? red_s[lane] : 0);
        if (!lane && sum_a) sum_a[row] = total;
    }
}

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

// ---------------------------------------------------------------------------
// 행 분할 2패스 고속 양자화(MODE 0: x, 2: SwiGLU) — M=16 검증에서 행당 1블록(16블록)
// 직렬 루프를 (행 × 분할) 그리드로 펼친다. 블록 128스레드(워프 4개), 워프 1개 = 512청크 1개.
// - 패스 A: 청크 값의 |v| 최댓값을 pmax[row*S+split]에 기록(+ split 0이 sum_a[row]=0 초기화).
// - 패스 B: pmax S개의 최댓값(순서 무관·정확)으로 동일 양자화, Σa는 정수 atomicAdd.
// 원소 연산은 fitq_fast_chunk 그대로이고 max/정수합은 순서와 무관하므로 단일 블록
// 경로(fitq_fast_quant_body)와 a/amax/sum_a가 비트 단위로 같다.
// ---------------------------------------------------------------------------
static constexpr int FITQ_SPLIT_THREADS = 128;
static constexpr int FITQ_SPLIT_WARPS = FITQ_SPLIT_THREADS / 32;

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

// rot_in=K=4096 전용(o_proj 입력): 워프 8개가 512원소씩 워프 내 FHT(len<512)를 수행한 뒤
// 공유메모리 전치로 워프 간 3단계(len=512/1024/2048)를 레지스터에서 마무리한다.
// 단계 순서·쌍이 fitq_fht_inplace와 동일하므로 결과가 비트 단위로 같다. Σa 융합.
template <int MODE, typename TX>
__device__ __forceinline__ void fitq_fht4096_quant_body(
    const TX* __restrict__ x, const TX* __restrict__ aux, const uint32_t* __restrict__ sign_bits,
    int8_t* __restrict__ a, float* __restrict__ amax_out, int32_t* __restrict__ sum_a, int M
) {
    __shared__ float sh[4096];
    __shared__ int red_m[8];
    __shared__ int red_q[8];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const TX* xr = (MODE == 4) ? x : x + (size_t)row * 4096;
    const TX* auxr = aux ? aux + (size_t)row * 4096 : aux;
    {
        float v[16];
        // 8레인의 float4 쓰기가 서로 다른 32개 뱅크를 사용한다.
        const int col0 = warp * 512 + lane * 16;
        fitq_fast_chunk<MODE, TX, TX>(v, xr, auxr, 1.0f, sign_bits, col0, 512, 1.0f, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            *reinterpret_cast<float4*>(sh + ((col0 + 4*i) ^ ((col0 >> 3) & 12))) = make_float4(
                v[4*i], v[4*i+1], v[4*i+2], v[4*i+3]);
    }
    __syncthreads();
    const float inv = 0.015625f;  // 1/sqrt(4096)
    float r[2][8];
    float lmax = 0.0f;
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
        const int j = threadIdx.x + cc * 256;
#pragma unroll
        for (int w = 0; w < 8; ++w) r[cc][w] = sh[w * 512 + (j ^ ((j >> 3) & 12))];
#pragma unroll
        for (int len = 1; len < 8; len <<= 1) {
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if ((w & len) == 0) {
                    const float p = r[cc][w], q = r[cc][w + len];
                    r[cc][w] = p + q;
                    r[cc][w + len] = p - q;
                }
            }
        }
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            r[cc][w] *= inv;
            lmax = fmaxf(lmax, fabsf(r[cc][w]));
        }
    }
    const int bits = __reduce_max_sync(0xffffffffu, __float_as_int(lmax));
    if (!lane) red_m[warp] = bits;
    __syncthreads();
    const int mx = __reduce_max_sync(0xffffffffu, lane < 8 ? red_m[lane] : 0);
    const float amax = fmaxf(__int_as_float(mx), 1.e-8f);
    if (threadIdx.x == 0) amax_out[row] = amax;
    const float qscale = 127.0f / amax;
    int32_t isum = 0;
    int8_t* ar = a + (size_t)row * 4096;
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
        const int j = threadIdx.x + cc * 256;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            int q = __float2int_rn(r[cc][w] * qscale);
            q = max(-127, min(127, q));
            isum += q;
            ar[w * 512 + j] = (int8_t)q;
        }
    }
    if (sum_a) {
        const int part = __reduce_add_sync(0xffffffffu, isum);
        if (!lane) red_q[warp] = part;
        __syncthreads();
        if (!warp) {
            const int sum = __reduce_add_sync(0xffffffffu, lane < 8 ? red_q[lane] : 0);
            if (!lane) sum_a[row] = sum;
        }
    }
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

// ---------------------------------------------------------------------------
// FITQ INT8 MMA GEMM 고속 경로
// - K128은 A 타일을 한 번만 적재하고 복원한 B는 MMA 레지스터로 바로 전달한다.
// - K32 폴백은 공유메모리 B/A 행 48B(12워드) 패딩을 쓴다.
// - rot_out 역-FHT는 에필로그에서 워프 셔플(레지스터)로 수행
// - split-K는 완료 카운터만 원자적으로 갱신하고 마지막 CTA에서 정수 부분합을 합친다.
// ---------------------------------------------------------------------------
static constexpr int FITQ_B_ROW_BYTES = 48;  // 32B 유효 + 16B 패딩(12 words)
static constexpr int FITQ_A_ROW_BYTES = 48;
static constexpr int FITQ_A_STAGE_BYTES = 16 * FITQ_A_ROW_BYTES;  // 768B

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

template <int OFF>
__device__ __forceinline__ void fitq_fht_warp_stage(
    float& v0, float& v1, float& v2, float& v3, int lane
) {
    const bool lo = (lane & OFF) == 0;
    const float o0 = __shfl_xor_sync(0xffffffffu, v0, OFF);
    const float o1 = __shfl_xor_sync(0xffffffffu, v1, OFF);
    const float o2 = __shfl_xor_sync(0xffffffffu, v2, OFF);
    const float o3 = __shfl_xor_sync(0xffffffffu, v3, OFF);
    v0 = lo ? (v0 + o0) : (o0 - v0);
    v1 = lo ? (v1 + o1) : (o1 - v1);
    v2 = lo ? (v2 + o2) : (o2 - v2);
    v3 = lo ? (v3 + o3) : (o3 - v3);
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


// 워프가 16열을 소유한다. lane=4*g+t는 K 타일 t의 16개 값을 직접 복원한다.
// A와 B 양쪽에 같은 K 순열을 적용하므로 int32 내적과 에필로그는 그대로다.
// 실험용 LUT는 각 lane 전용 뱅크에 2비트 값 두 개의 기여분을 미리 저장한다.
#ifndef FITQ_T4_LUT
#define FITQ_T4_LUT 0
#endif
// MT=1: M<=16 한 타일. MT=2: M<=32 단일 타일(A 32행, 가중치 B는 1회만 읽고 1회만 언팩).
template <int MODE, int STAGES, int MT = 1>
struct FitqPacked128Smem {
    static constexpr int RAW_WORDS = MODE == 0 ? 2048 : (MODE == 3 ? 1536 : 1024);
    static constexpr int A_STAGE_BYTES = 16 * 128 * MT;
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
            float scale[16 * MT];
            int32_t suma[16 * MT];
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

// M=32 단일 타일(MT=2): t4 B를 한 번만 언팩해 q[0..3]을 두 A 타일(행 0..15 / 16..31)에 재사용한다.
// fitq_mma_direct(MT=1)와 B 디코드·K 순열이 같고 acc1만 추가된다(레지스터 +8).
template <int STAGES>
__device__ __forceinline__ void fitq_mma_direct_m32(
    int32_t acc0[2][4], int32_t acc1[2][4], const FitqPacked128Smem<0, STAGES, 2>& sm,
    int slot, int aslot, int warp, int g, int t
) {
    constexpr int stride = 128;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint32_t* raw = sm.u.p.raw[slot] + (warp * 2 + h) * stride + t * 8;
        const int off = g * 128 + ((h ^ (g & 1)) * 64 + t * 16);
        const uint4 a = *reinterpret_cast<const uint4*>(sm.u.p.A[aslot] + off);
        const uint4 b = *reinterpret_cast<const uint4*>(sm.u.p.A[aslot] + off + 1024);
        const uint4 a2 = *reinterpret_cast<const uint4*>(sm.u.p.A[aslot] + 2048 + off);
        const uint4 b2 = *reinterpret_cast<const uint4*>(sm.u.p.A[aslot] + 2048 + off + 1024);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int r = n * 8 + g, prev = (r + 15) & 15;
            uint32_t q[4];
            uint32_t x = raw[n * 32 + g], y = raw[(prev >> 3) * 32 + (prev & 7)];
            const uint32_t wf = raw[64 + n * 32 + g];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t v = c == 3 ? x : __funnelshift_l(x, y, 8 * (c + 1));
                q[c] = fitq_dec_t4_chunk(v, wf, c);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(acc0[n][0]), "+r"(acc0[n][1]), "+r"(acc0[n][2]), "+r"(acc0[n][3])
                    : "r"(i ? a.z : a.x), "r"(i ? b.z : b.x), "r"(i ? a.w : a.y),
                      "r"(i ? b.w : b.y), "r"(q[i*2]), "r"(q[i*2+1]));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(acc1[n][0]), "+r"(acc1[n][1]), "+r"(acc1[n][2]), "+r"(acc1[n][3])
                    : "r"(i ? a2.z : a2.x), "r"(i ? b2.z : b2.x), "r"(i ? a2.w : a2.y),
                      "r"(i ? b2.w : b2.y), "r"(q[i*2]), "r"(q[i*2+1]));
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

template <int MODE, int STAGES, bool WSPLIT, bool LMHEAD = false, int MT = 1>
__device__ __forceinline__ void fitq_packed_gemm_main_k128(
    FitqPacked128Smem<MODE, STAGES, MT>& sm,
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const void* __restrict__ weights,
    const uint16_t* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float* __restrict__ out, int M, int N, int K, float unit, int rot_out,
    int32_t* __restrict__ workspace, uint32_t* __restrict__ counters,
    int n_tile, int tile_id, const FitqLmArgs lm = FitqLmArgs()
) {
    constexpr int W = (MODE == 0) ? 32 : ((MODE == 3) ? 24 : 16);
    constexpr int RAW_WORDS = FitqPacked128Smem<MODE, STAGES, MT>::RAW_WORDS;
    static_assert(MT == 1 || (MT == 2 && MODE == 0 && !FITQ_T4_LUT), "MT=2는 t4(MODE 0) 전용");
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
    const int m0 = blockIdx.y * 16 * MT;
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
    // MT=2: 같은 스레드가 두 번째 타일(행 16..31)도 적재한다(스테이지당 cp.async 1건 추가).
    const bool valid2 = MT == 2 && (m0 + 16 + arow < M);
    const int8_t* ax2 = a + (valid2 ? m0 + 16 + arow : 0)*K + achunk*16 + stage_begin*128;
    // B는 워프 전용이다. A는 짝수 단계에서 2개씩 발행하고 다음 짝수
    // 단계의 블록 장벽에서 가시성을 보장한다. 홀수 단계는 워프 동기화만 필요하다.
    auto pair_a = [&](int i) {
        const int j = i + (tid >> 7);
        if (j < num) {
            fitq_cp_async16_addr(ad + (j & 3)*FitqPacked128Smem<MODE, STAGES, MT>::A_STAGE_BYTES,
                                 ax + j*128, valid ? 16u : 0u);
            if (MT == 2)
                fitq_cp_async16_addr(ad + (j & 3)*FitqPacked128Smem<MODE, STAGES, MT>::A_STAGE_BYTES + 2048,
                                     ax2 + j*128, valid2 ? 16u : 0u);
        }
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
    int32_t acc2[2][4] = {};  // MT=2에서만 사용(MT=1은 소거)
    if (num) issue_next();
    for (int it = 0; it < num; ++it) {
        fitq_cp_wait<0>();
        if ((it & 1) == 0) {
            __syncthreads();
            pair_a(it + 2);
        } else __syncwarp();
        if (it + 1 < num) issue_next();
        if constexpr (MT == 2) {
            if constexpr (MODE == 0) fitq_mma_direct_m32<STAGES>(acc, acc2, sm, it & (STAGES-1), it & 3, warp, g, t);
        } else {
            fitq_mma_direct(acc, sm, it & (STAGES-1), it & 3, warp, g, t);
        }
    }
    // 24 KiB 한도 안에서 4 CTA를 유지하기 위해 에필로그가 복사 버퍼를 재사용한다.
    __syncthreads();
    if (tid < 16 * MT) {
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
            if (MT == 2) {
                // 같은 C 버퍼를 순차 재사용(SMEM 증가 0): 앞선 읽기가 끝난 뒤 두 번째 타일 기록.
                __syncthreads();
                fitq_lmhead_epilogue(acc2, sm.u.end.C, sm.u.end.scale + 16, sm.u.end.suma + 16,
                                     sm.u.end.srow, c256_eff, out, lm, M, N, m0 + 16, n0);
            }
            return;
        }
        fitq_epilogue(acc, sm.u.end.C, sm.u.end.scale, sm.u.end.suma, sm.u.end.srow, out_signs, out,
                             M, N, m0, n0, c256_eff, rot_out, threadIdx.x, true);
        if (MT == 2) {
            __syncthreads();
            fitq_epilogue(acc2, sm.u.end.C, sm.u.end.scale + 16, sm.u.end.suma + 16, sm.u.end.srow,
                          out_signs, out, M, N, m0 + 16, n0, c256_eff, rot_out, threadIdx.x, true);
        }
        return;
    }
    // CTA의 쓰기는 블록 배리어로 모으고 카운터 한 곳에서만 GPU 범위로 공개한다.
    // 마지막 CTA는 자신의 누산기를 유지하고 다른 분할만 읽는다.
    const int splits = gridDim.z, self = blockIdx.z;
    const int ltid = threadIdx.x;
    // 카운터가 마지막 도착 시 0으로 돌아간다. 흔한 2·3분할은 루프 없이 읽는다.
    int4* ws = reinterpret_cast<int4*>(workspace) + (size_t)tile_id * splits * 512 * MT + ltid;
#pragma unroll
    for (int n = 0; n < 2; ++n)
        ws[self * 512 * MT + n * 256] = make_int4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
    if (MT == 2) {
#pragma unroll
        for (int n = 0; n < 2; ++n)
            ws[self * 1024 + 512 + n * 256] = make_int4(acc2[n][0], acc2[n][1], acc2[n][2], acc2[n][3]);
    }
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
            const int4 v = __ldcg(ws + sp * 512 * MT + n * 256);
            acc[n][0] += v.x; acc[n][1] += v.y; acc[n][2] += v.z; acc[n][3] += v.w;
        }
        if (MT == 2) {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int4 v = __ldcg(ws + sp * 1024 + 512 + n * 256);
                acc2[n][0] += v.x; acc2[n][1] += v.y; acc2[n][2] += v.z; acc2[n][3] += v.w;
            }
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
    if (MT == 2) {
        __syncthreads();
        fitq_epilogue(acc2, sm.u.end.C, sm.u.end.scale + 16, sm.u.end.suma + 16, sm.u.end.srow,
                      out_signs, out, M, N, m0 + 16, n0, c256_eff, rot_out, ltid, true);
    }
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

// ---------------------------------------------------------------------------
// M=32 단일 타일(MT=2) plain8: 가중치 B(128행×128B)를 1회만 적재/XOR하고 A 32행에 재사용한다.
// SMEM: B 2스테이지(144B 패딩) + A 2스테이지(32행×144B) <= 48 KiB. A 행 144B(128+16 패딩)는
// 단어 stride 36이라 g(0..7)·t(0..3) 접근이 뱅크 충돌 없다. 기존 MT=1 경로와 코드를 공유하지 않는다.
// ---------------------------------------------------------------------------
struct FitqPlain128SmemM32 {
    static constexpr int B_ROW_BYTES = 144;
    static constexpr int A_ROW_BYTES = 144;
    static constexpr int B_STAGE_BYTES = 128 * B_ROW_BYTES;
    static constexpr int A_STAGE_BYTES = 32 * A_ROW_BYTES;
    union U {
        struct P {
            alignas(16) int8_t B[2][128 * B_ROW_BYTES];
            alignas(16) int8_t A[2][32 * A_ROW_BYTES];
        } p;
        alignas(16) float C[16 * 128];
    } u;
    float srow[128];
    float scale[32];
    int32_t suma[32];
    int is_last;
};

__device__ __forceinline__ void fitq_mma_k32_k128_m32(
    int32_t acc0[2][4], int32_t acc1[2][4], const int8_t* __restrict__ Ap, const int8_t* __restrict__ Bp,
    int seg, int warp, int g, int t
) {
    constexpr int AR = FitqPlain128SmemM32::A_ROW_BYTES;
    constexpr int BR = FitqPlain128SmemM32::B_ROW_BYTES;
    const int8_t* A0 = Ap + seg * 32;
    const int8_t* A1 = A0 + 16 * AR;
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(A0 + g * AR + 4 * t);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(A0 + (g + 8) * AR + 4 * t);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(A0 + g * AR + 16 + 4 * t);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(A0 + (g + 8) * AR + 16 + 4 * t);
    const uint32_t c0 = *reinterpret_cast<const uint32_t*>(A1 + g * AR + 4 * t);
    const uint32_t c1 = *reinterpret_cast<const uint32_t*>(A1 + (g + 8) * AR + 4 * t);
    const uint32_t c2 = *reinterpret_cast<const uint32_t*>(A1 + g * AR + 16 + 4 * t);
    const uint32_t c3 = *reinterpret_cast<const uint32_t*>(A1 + (g + 8) * AR + 16 + 4 * t);
    const int8_t* Bseg = Bp + seg * 32;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int ncol = warp * 16 + nt * 8;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(Bseg + (ncol + g) * BR + 4 * t);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(Bseg + (ncol + g) * BR + 16 + 4 * t);
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(acc0[nt][0]), "+r"(acc0[nt][1]), "+r"(acc0[nt][2]), "+r"(acc0[nt][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(acc1[nt][0]), "+r"(acc1[nt][1]), "+r"(acc1[nt][2]), "+r"(acc1[nt][3])
            : "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(b0), "r"(b1));
    }
}

// plain8 M=32 본체: scale/suma/srow 준비 + K 루프. 호출 뒤 acc0(행 0..15)/acc1(행 16..31)에 부분합이 남는다.
__device__ __forceinline__ void fitq_plain8_m32_mainloop(
    FitqPlain128SmemM32& sm,
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint8_t* __restrict__ u8,
    const uint16_t* __restrict__ s_row, int M, int N, int K,
    int n0, int m0, int stage_begin, int num, int32_t acc0[2][4], int32_t acc1[2][4]
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    if (tid < 32) {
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
    const bool bvalid0 = (n0 + brow0 < N);
    const bool bvalid1 = (n0 + brow0 + 4 < N);
    const bool bvalid2 = (n0 + brow0 + 8 < N);
    const bool bvalid3 = (n0 + brow0 + 12 < N);
    const size_t kofs = (size_t)stage_begin * 128;
    if (bvalid0) bsrc0 = u8 + (size_t)(n0 + brow0) * K + (chunk << 4) + kofs;
    if (bvalid1) bsrc1 = u8 + (size_t)(n0 + brow0 + 4) * K + (chunk << 4) + kofs;
    if (bvalid2) bsrc2 = u8 + (size_t)(n0 + brow0 + 8) * K + (chunk << 4) + kofs;
    if (bvalid3) bsrc3 = u8 + (size_t)(n0 + brow0 + 12) * K + (chunk << 4) + kofs;
    constexpr int BR = FitqPlain128SmemM32::B_ROW_BYTES;
    constexpr int AR = FitqPlain128SmemM32::A_ROW_BYTES;
    const uint32_t bdst0 = fitq_smem_u32(&sm.u.p.B[0][(brow0 + 0) * BR + (chunk << 4)]);
    const uint32_t bdst1 = fitq_smem_u32(&sm.u.p.B[0][(brow0 + 4) * BR + (chunk << 4)]);
    const uint32_t bdst2 = fitq_smem_u32(&sm.u.p.B[0][(brow0 + 8) * BR + (chunk << 4)]);
    const uint32_t bdst3 = fitq_smem_u32(&sm.u.p.B[0][(brow0 + 12) * BR + (chunk << 4)]);
    // A: 256스레드가 32행(스레드 128개씩 16행)을 동시에 적재한다.
    const int arow = tid >> 3;  // 0..31
    const int achunk = tid & 7;
    const bool a_ok = (m0 + arow < M);
    const int8_t* a_src = a_ok ? a + (size_t)(m0 + arow) * K + (achunk << 4) + kofs : a;
    const uint32_t a_dst_base = fitq_smem_u32(&sm.u.p.A[0][0]) + (uint32_t)(arow * AR + (achunk << 4));

    int issue_s = 0;
    auto issue_next = [&]() {
        const int slot = issue_s & 1;
        const uint32_t bstage = (uint32_t)(slot * FitqPlain128SmemM32::B_STAGE_BYTES);
        fitq_cp_async16_addr(bdst0 + bstage, bvalid0 ? (const void*)bsrc0 : (const void*)u8, bvalid0 ? 16u : 0u);
        fitq_cp_async16_addr(bdst1 + bstage, bvalid1 ? (const void*)bsrc1 : (const void*)u8, bvalid1 ? 16u : 0u);
        fitq_cp_async16_addr(bdst2 + bstage, bvalid2 ? (const void*)bsrc2 : (const void*)u8, bvalid2 ? 16u : 0u);
        fitq_cp_async16_addr(bdst3 + bstage, bvalid3 ? (const void*)bsrc3 : (const void*)u8, bvalid3 ? 16u : 0u);
        if (bvalid0) bsrc0 += 128;
        if (bvalid1) bsrc1 += 128;
        if (bvalid2) bsrc2 += 128;
        if (bvalid3) bsrc3 += 128;
        fitq_cp_async16_addr(
            a_dst_base + (uint32_t)(slot * FitqPlain128SmemM32::A_STAGE_BYTES),
            a_ok ? (const void*)a_src : (const void*)a, a_ok ? 16u : 0u);
        if (a_ok) a_src += 128;
        fitq_cp_commit();
        issue_s++;
    };

    if (num > 0) issue_next();
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc0[nt][i] = 0; acc1[nt][i] = 0; }
    for (int it = 0; it < num; ++it) {
        fitq_cp_wait<0>();
        __syncthreads();
        if (it + 1 < num) issue_next();
        const int slot = it & 1;
        const int xr0 = warp * 16 + lane_row;
        uint4* p0 = reinterpret_cast<uint4*>(&sm.u.p.B[slot][(xr0 + 0) * BR + (chunk << 4)]);
        uint4* p1 = reinterpret_cast<uint4*>(&sm.u.p.B[slot][(xr0 + 4) * BR + (chunk << 4)]);
        uint4* p2 = reinterpret_cast<uint4*>(&sm.u.p.B[slot][(xr0 + 8) * BR + (chunk << 4)]);
        uint4* p3 = reinterpret_cast<uint4*>(&sm.u.p.B[slot][(xr0 + 12) * BR + (chunk << 4)]);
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
            fitq_mma_k32_k128_m32(acc0, acc1, Ap, Bp, seg, warp, g, t);
    }
}

template <bool WSPLIT>
__device__ __forceinline__ void fitq_plain8_gemm_main_k128_m32(
    FitqPlain128SmemM32& sm,
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint8_t* __restrict__ u8,
    const uint16_t* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float* __restrict__ out, int M, int N, int K, int rot_out,
    int32_t* __restrict__ workspace, uint32_t* __restrict__ counters
) {
    const int tid = threadIdx.x;
    const int n0 = blockIdx.x * 128;
    const int m0 = blockIdx.y * 32;
    int stage_begin = 0;
    int num = K >> 7;
    if (WSPLIT) {
        const int total_stages = K >> 7;
        const int splits = gridDim.z;
        stage_begin = (int)(((long long)total_stages * blockIdx.z) / splits);
        const int stage_end = (int)(((long long)total_stages * (blockIdx.z + 1)) / splits);
        num = stage_end - stage_begin;
    }
    int32_t acc0[2][4], acc1[2][4];
    fitq_plain8_m32_mainloop(sm, a, amax, sum_a, u8, s_row, M, N, K, n0, m0, stage_begin, num, acc0, acc1);
    if (WSPLIT) {
        // split-K: 타일당 splits×4096 int32(MT=1의 2타일분과 같은 용량).
        int32_t* a0f = reinterpret_cast<int32_t*>(acc0);
        int32_t* a1f = reinterpret_cast<int32_t*>(acc1);
        const int tile_id = blockIdx.y * gridDim.x + blockIdx.x;
        const int splits = gridDim.z;
        int32_t* ws_tile = workspace + (size_t)tile_id * ((size_t)splits * 4096);
        int4* ws4 = reinterpret_cast<int4*>(ws_tile + (size_t)blockIdx.z * 4096);
        ws4[tid] = make_int4(a0f[0], a0f[1], a0f[2], a0f[3]);
        ws4[256 + tid] = make_int4(a0f[4], a0f[5], a0f[6], a0f[7]);
        ws4[512 + tid] = make_int4(a1f[0], a1f[1], a1f[2], a1f[3]);
        ws4[768 + tid] = make_int4(a1f[4], a1f[5], a1f[6], a1f[7]);
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const uint32_t old = atomicAdd(&counters[tile_id], 1u);
            sm.is_last = (old == (uint32_t)(splits - 1)) ? 1 : 0;
        }
        __syncthreads();
        if (!sm.is_last) return;
        if (tid == 0) counters[tile_id] = 0u;
        int4 s0 = make_int4(0, 0, 0, 0), s1 = make_int4(0, 0, 0, 0);
        int4 s2 = make_int4(0, 0, 0, 0), s3 = make_int4(0, 0, 0, 0);
        for (int sp = 0; sp < splits; ++sp) {
            const int4* q4 = reinterpret_cast<const int4*>(ws_tile + (size_t)sp * 4096);
            const int4 x = __ldcg(&q4[tid]);
            const int4 y = __ldcg(&q4[256 + tid]);
            const int4 z = __ldcg(&q4[512 + tid]);
            const int4 w = __ldcg(&q4[768 + tid]);
            s0.x += x.x; s0.y += x.y; s0.z += x.z; s0.w += x.w;
            s1.x += y.x; s1.y += y.y; s1.z += y.z; s1.w += y.w;
            s2.x += z.x; s2.y += z.y; s2.z += z.z; s2.w += z.w;
            s3.x += w.x; s3.y += w.y; s3.z += w.z; s3.w += w.w;
        }
        a0f[0] = s0.x; a0f[1] = s0.y; a0f[2] = s0.z; a0f[3] = s0.w;
        a0f[4] = s1.x; a0f[5] = s1.y; a0f[6] = s1.z; a0f[7] = s1.w;
        a1f[0] = s2.x; a1f[1] = s2.y; a1f[2] = s2.z; a1f[3] = s2.w;
        a1f[4] = s3.x; a1f[5] = s3.y; a1f[6] = s3.z; a1f[7] = s3.w;
    }
    __syncthreads();
    fitq_epilogue(acc0, sm.u.C, sm.scale, sm.suma, sm.srow, out_signs, out,
                  M, N, m0, n0, 0, rot_out, tid, true);
    __syncthreads();
    fitq_epilogue(acc1, sm.u.C, sm.scale + 16, sm.suma + 16, sm.srow, out_signs, out,
                  M, N, m0 + 16, n0, 0, rot_out, tid, true);
}

// ---------------------------------------------------------------------------
// M=32 단일 타일 노출 커널(rows 17..32). rows<=16은 기존 커널을 그대로 쓴다.
// 호스트는 gy=1, K%128==0, N%128==0일 때만 호출한다.
// ---------------------------------------------------------------------------
extern "C" __global__ void fitq_packed_t4_mma_m32_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float* __restrict__ out, int M, int N, int K, float unit, int rot_out
) {
    __shared__ FitqPacked128Smem<0, 2, 2> sm;
    fitq_packed_gemm_main_k128<0, 2, false, false, 2>(sm, a, amax, sum_a, streams, s_row, out_signs,
                                                      out, M, N, K, unit, rot_out, nullptr, nullptr,
                                                      (int)blockIdx.x, 0);
}

extern "C" __global__ void fitq_packed_t4_mma_splitws_m32_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float* __restrict__ out, int M, int N, int K, float unit, int rot_out,
    int32_t* __restrict__ workspace, uint32_t* __restrict__ counters
) {
    __shared__ FitqPacked128Smem<0, 2, 2> sm;
    fitq_packed_gemm_main_k128<0, 2, true, false, 2>(sm, a, amax, sum_a, streams, s_row, out_signs,
                                                     out, M, N, K, unit, rot_out, workspace, counters,
                                                     (int)blockIdx.x, (int)(blockIdx.y * gridDim.x + blockIdx.x));
}

extern "C" __global__ void fitq_packed_t4_mma_lmhead_m32_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row,
    float* __restrict__ out,
    float* __restrict__ block_max_v,
    uint32_t* __restrict__ block_max_i,
    int M, int N, int K, int vocab,
    float logit_scale, float logit_cap, float unit
) {
    __shared__ FitqPacked128Smem<0, 2, 2> sm;
    FitqLmArgs lm;
    lm.block_max_v = block_max_v;
    lm.block_max_i = block_max_i;
    lm.vocab = vocab;
    lm.logit_scale = logit_scale;
    lm.logit_cap = logit_cap;
    fitq_packed_gemm_main_k128<0, 2, false, true, 2>(sm, a, amax, sum_a, streams, s_row, nullptr, out,
                                                     M, N, K, unit, 1, nullptr, nullptr,
                                                     (int)blockIdx.x, 0, lm);
}

extern "C" __global__ void fitq_plain8_mma_m32_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint8_t* __restrict__ u8,
    const uint16_t* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float* __restrict__ out, int M, int N, int K, int rot_out
) {
    __shared__ FitqPlain128SmemM32 sm;
    fitq_plain8_gemm_main_k128_m32<false>(sm, a, amax, sum_a, u8, s_row, out_signs, out, M, N, K, rot_out,
                                          nullptr, nullptr);
}

extern "C" __global__ void fitq_plain8_mma_splitws_m32_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint8_t* __restrict__ u8,
    const uint16_t* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    float* __restrict__ out, int M, int N, int K, int rot_out,
    int32_t* __restrict__ workspace, uint32_t* __restrict__ counters
) {
    __shared__ FitqPlain128SmemM32 sm;
    fitq_plain8_gemm_main_k128_m32<true>(sm, a, amax, sum_a, u8, s_row, out_signs, out, M, N, K, rot_out,
                                         workspace, counters);
}

extern "C" __global__ void fitq_plain8_mma_lmhead_m32_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ amax,
    const int32_t* __restrict__ sum_a, const uint8_t* __restrict__ u8,
    const uint16_t* __restrict__ s_row,
    float* __restrict__ out,
    float* __restrict__ block_max_v,
    uint32_t* __restrict__ block_max_i,
    int M, int N, int K, int vocab,
    float logit_scale, float logit_cap
) {
    __shared__ FitqPlain128SmemM32 sm;
    const int n0 = blockIdx.x * 128;
    const int m0 = blockIdx.y * 32;
    int32_t acc0[2][4], acc1[2][4];
    fitq_plain8_m32_mainloop(sm, a, amax, sum_a, u8, s_row, M, N, K, n0, m0, 0, K >> 7, acc0, acc1);
    __syncthreads();
    FitqLmArgs lm;
    lm.block_max_v = block_max_v;
    lm.block_max_i = block_max_i;
    lm.vocab = vocab;
    lm.logit_scale = logit_scale;
    lm.logit_cap = logit_cap;
    fitq_lmhead_epilogue(acc0, sm.u.C, sm.scale, sm.suma, sm.srow, 0, out, lm, M, N, m0, n0);
    __syncthreads();
    fitq_lmhead_epilogue(acc1, sm.u.C, sm.scale + 16, sm.suma + 16, sm.srow, 0, out, lm, M, N, m0 + 16, n0);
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

template <int MODE, int STAGES, bool WSPLIT, bool DRAFT, int MT = 1>
__device__ __forceinline__ void fitq_group_main(const FitqGroupArgs& p) {
    __shared__ FitqPacked128Smem<MODE, STAGES, MT> sm;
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
    fitq_packed_gemm_main_k128<MODE, STAGES, WSPLIT, false, MT>(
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
// M=32 단일 타일 그룹(rows 17..32, 본체 t4 전용). grid=[tiles, 1, splits].
extern "C" __global__ void fitq_packed_t4_group_m32_kernel(const FitqGroupArgs p) {
    fitq_group_main<0, 2, false, false, 2>(p);
}
extern "C" __global__ void fitq_packed_t4_group_splitws_m32_kernel(const FitqGroupArgs p) {
    fitq_group_main<0, 2, true, false, 2>(p);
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
