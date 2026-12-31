#pragma once
// fitq_sm86.cu 기능별 모듈 분할 — 아래 모듈 .cu가 공유하는 헤더.
// 커널(`__global__`)은 포함하지 않는다: 공용 매크로·헬퍼·구조체·템플릿만 원래 순서대로 둔다.
// 커널 정의는 {fitq_mma_sm86,fitq_fast_sm86,fitq_base_sm86}.cu 에 있다.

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

// attn_sm86.cu의 split-KV 스크래치 레이아웃(행 16 × q헤드 32 × 청크 16)과 1:1.
#define FITQ_PART_SPLITS 16

#define FITQ_PART_O_FLOATS (16 * 32 * FITQ_PART_SPLITS * 128)

#define FITQ_PART_STATS_FLOATS (16 * 32 * FITQ_PART_SPLITS)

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

__device__ __forceinline__ float fitq_inv_sqrt_block(int b) {
    if (b == 512) return 0.04419417382415922f;   // fl32(1/sqrt(512))
    if (b == 4096) return 0.015625f;             // 1/64
    if (b == 128) return 0.08838834764831845f;   // fl32(1/sqrt(128))
    return (float)(1.0 / sqrt((double)b));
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

// 워프가 16열을 소유한다. lane=4*g+t는 K 타일 t의 16개 값을 직접 복원한다.
// A와 B 양쪽에 같은 K 순열을 적용하므로 int32 내적과 에필로그는 그대로다.
// 실험용 LUT는 각 lane 전용 뱅크에 2비트 값 두 개의 기여분을 미리 저장한다.
#ifndef FITQ_T4_LUT

#define FITQ_T4_LUT 0

#endif
