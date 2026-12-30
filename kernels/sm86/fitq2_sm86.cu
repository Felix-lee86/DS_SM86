#include "fitq2_sm86.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#ifndef FQ2_UNR
#define FQ2_UNR 2
#endif
#ifndef FQ2_MB_MOE
#define FQ2_MB_MOE 1
#endif
#ifndef FQ2_UNR_MOE
#define FQ2_UNR_MOE 4
#endif
#define FQ2_STR2(x) #x
#define FQ2_STR(x) FQ2_STR2(x)
#define FQ2_UNROLL _Pragma(FQ2_STR(unroll FQ2_UNR))
#define FQ2_UNROLL_MOE _Pragma(FQ2_STR(unroll FQ2_UNR_MOE))

// 공통 계약: N은 16의 배수, K는 128의 배수(언팩은 16), rot_out=128이면 N도 128의 배수.
// 연속 버퍼의 시작 주소는 16바이트 정렬. 모든 grid/block 설명은 (x,y,z) 순서.
namespace fq2 {
constexpr u32 full = 0xffffffffu;
constexpr float norm128 = 0.08838834764831844f;

FQ2_INLINE void butterfly(float& a, float& b) {
    float x = a;
    a = x + b;
    b = x - b;
}

FQ2_INLINE float step(float x, int d) {
    float y = __shfl_xor_sync(full, x, d);
    return (threadIdx.x & d) ? y - x : x + y;
}

FQ2_INLINE float4 fht128(float4 x) {
    butterfly(x.x,x.y); butterfly(x.z,x.w);
    butterfly(x.x,x.z); butterfly(x.y,x.w);
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        x.x = step(x.x,d); x.y = step(x.y,d);
        x.z = step(x.z,d); x.w = step(x.w,d);
    }
    return x;
}

FQ2_INLINE float4 signs4(float4 x, const u32* bits, u32 i) {
    if (bits) {
        u32 s = bits[i >> 5] >> (i & 31);
        if (s & 1) x.x = -x.x;
        if (s & 2) x.y = -x.y;
        if (s & 4) x.z = -x.z;
        if (s & 8) x.w = -x.w;
    }
    return x;
}

FQ2_INLINE float4 read4(const float* p) { return *reinterpret_cast<const float4*>(p); }
FQ2_INLINE float4 read4(const __nv_bfloat16* p) {
    return make_float4(float(p[0]),float(p[1]),float(p[2]),float(p[3]));
}
FQ2_INLINE int quant(float x, float inv) {
    return max(-127, min(127, __float2int_rn(x * inv)));
}

FQ2_INLINE void quant128(float4 x, float norm, int8_t* a, float* scales, int* sums, size_t i) {
    x.x *= norm; x.y *= norm; x.z *= norm; x.w *= norm;
    float peak = fmaxf(fmaxf(fabsf(x.x),fabsf(x.y)),fmaxf(fabsf(x.z),fabsf(x.w)));
#pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full,peak,d));
    peak = fmaxf(peak, 1e-8f);
    float inv = __fdiv_rn(127.f, peak);
    int p = quant(x.x,inv), q = quant(x.y,inv), r = quant(x.z,inv), s = quant(x.w,inv);
    *reinterpret_cast<char4*>(a+i) = make_char4(p,q,r,s);
    int sum = __reduce_add_sync(full, p+q+r+s);
    if (!(threadIdx.x & 31)) {
        scales[i >> 7] = __fdiv_rn(peak,127.f);
        sums[i >> 7] = sum;
    }
}

template<class T>
FQ2_INLINE void rht(const T* x, const u32* signs, int8_t* a, float* scales, int* sums, u32 K, u32 rot) {
    u32 t = 4*threadIdx.x;
    size_t row = size_t(blockIdx.y)*K;
    if (rot <= 128) {
        u32 i = 128*blockIdx.x + t;
        float4 v = signs4(read4(x+row+i),signs,i);
        if (rot == 128) v = fht128(v);
        quant128(v,rot == 128 ? norm128 : 1.f,a,scales,sums,row+i);
        return;
    }
    extern __shared__ float buf[];
    u32 start = blockIdx.x * rot;
    for (u32 i = t; i < rot; i += 4*blockDim.x) {
        float4 v = signs4(read4(x+row+start+i),signs,start+i);
        *reinterpret_cast<float4*>(buf+i) = fht128(v);
    }
    __syncthreads();
    for (u32 d = 128; d < rot; d *= 2) {
        for (u32 j = threadIdx.x; j < rot/2; j += blockDim.x) {
            u32 i = 2*j - (j & (d-1));
            butterfly(buf[i],buf[i+d]);
        }
        __syncthreads();
    }
    float norm = rot == 256 ? 0.0625f : rot == 512 ? norm128*0.5f : 0.015625f;
    for (u32 i = t; i < rot; i += 4*blockDim.x)
        quant128(read4(buf+i),norm,a,scales,sums,row+start+i);
}

// 한 워프가 연속 128개 출력을 정규화하고 LSB 우선 부호를 복원한다.
FQ2_INLINE void inverse(const float* buf, float* out, const u32* signs, u32 start) {
    u32 i = (threadIdx.x & 31)*4;
    float4 v = signs4(fht128(read4(buf+i)), signs, start+i);
    *reinterpret_cast<float4*>(out+start+i) =
        make_float4(v.x*norm128,v.y*norm128,v.z*norm128,v.w*norm128);
}

FQ2_INLINE float accumulate(float y, int dot, float scale, float centre, int sum) {
    return fmaf(scale, float(dot) - centre*float(sum), y);
}

// 8개 레인이 한 행의 서로 다른 K 타일을 읽고 정수 부분합을 먼저 합친다.
FQ2_INLINE void gemv(const void* streams, const float* rows, const u32* signs,
                     const int8_t* a, const float* scales, const int* sums, float* y,
                     u32 N, u32 K, u32 id, float unit, u32 rot) {
    u32 t = threadIdx.x, start = blockIdx.x*(rot == 1 ? 16 : 128);
    u32 split = rot == 1 ? blockDim.x/128 : 1;
    u32 part = rot == 1 ? t/128 : 0;
    u32 r = start + ((t >> 3) & (rot == 1 ? 15 : 127));
    float centre = fq2_centre_s8(id), v = 0;
    for (u32 b = part; b < K/128; b += split) {
        u32 kb = 8*b + (t & 7);
        uint4 w = load_row(streams,N,K,r,kb,id);
        int4 x = reinterpret_cast<const int4*>(a)[kb];
        int dot = __dp4a(int(w.x),x.x,0);
        dot = __dp4a(int(w.y),x.y,dot);
        dot = __dp4a(int(w.z),x.z,dot);
        dot = __dp4a(int(w.w),x.w,dot);
#pragma unroll
        for (int d = 4; d; d >>= 1) dot += __shfl_down_sync(full,dot,d,8);
        v = accumulate(v,dot,scales[b],centre,sums[b]);
    }
    __shared__ float tile[128];
    if (split == 4) {
        if (!(t & 7)) tile[t >> 3] = v;
        __syncthreads();
        if (t < 16) y[start+t] = (tile[t]+tile[t+16]+tile[t+32]+tile[t+48])*(rows[start+t]*unit);
        return;
    }
    if (!(t & 7)) {
        float z = (rows[r]*unit)*v;
        if (rot != 128) y[r] = z; // 0: 뒤의 융합 커널이 역회전
        else tile[t >> 3] = z;
    }
    if (rot == 128) {
        __syncthreads();
        if (t < 32) inverse(tile,y,signs,start);
    }
}
} // namespace fq2

using fq2::u32;

// rot_in=1/128: grid(K/128,M), block(32), 동적 공유 메모리 0.
// rot_in=256/512/4096: grid(K/rot_in,M), block(256), 동적 공유 메모리 4*rot_in 바이트.
extern "C" __global__ void fitq2_rht_quant_a8_b128_f32_kernel(
    const float* x, const u32* sign_in, int8_t* a, float* scales, int* sums, u32 K, u32 rot_in) {
    fq2::rht(x,sign_in,a,scales,sums,K,rot_in);
}
extern "C" __global__ void fitq2_rht_quant_a8_b128_bf16_kernel(
    const __nv_bfloat16* x, const u32* sign_in, int8_t* a, float* scales, int* sums, u32 K, u32 rot_in) {
    fq2::rht(x,sign_in,a,scales,sums,K,rot_in);
}

// 대형 프리필 cuBLAS INT8 IMMA(284 TOPS) 전용: RHT-128 + Per-Row INT8 양자화 (2-Pass).
// grid(M, 1, 1), block(256, 1, 1), K%128==0, rot_in in {1, 128}.
extern "C" __global__ void __launch_bounds__(256) fitq2_rht_quant_a8_row_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, const u32* __restrict__ sign_in,
    int8_t* __restrict__ a, float* __restrict__ amax_out, int* __restrict__ sum_out,
    u32 K, u32 rot_in) {
    using namespace fq2;
    __shared__ float smax[8];
    __shared__ int ssum[8];
    u32 row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    u32 nb = K >> 7;
    const __nv_bfloat16* xr = x + size_t(row) * K;
    float norm = (rot_in == 128) ? norm128 : 1.0f;

    float peak = 0.0f;
    for (u32 b = warp; b < nb; b += 8) {
        u32 col = b * 128 + lane * 4;
        float4 v = signs4(read4(xr + col), sign_in, col);
        if (rot_in == 128) v = fht128(v);
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full, peak, d));
    if (lane == 0) smax[warp] = peak;
    __syncthreads();
    if (tid == 0) {
        float p = smax[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) p = fmaxf(p, smax[w]);
        float amax = fmaxf(p * norm, 1e-8f);
        smax[0] = amax;
        amax_out[row] = amax;
    }
    __syncthreads();
    float inv = __fdiv_rn(127.0f, smax[0]) * norm;

    int lsum = 0;
    int8_t* ar = a + size_t(row) * K;
    for (u32 b = warp; b < nb; b += 8) {
        u32 col = b * 128 + lane * 4;
        float4 v = signs4(read4(xr + col), sign_in, col);
        if (rot_in == 128) v = fht128(v);
        int p = quant(v.x, inv), q = quant(v.y, inv), r = quant(v.z, inv), s = quant(v.w, inv);
        *reinterpret_cast<char4*>(ar + col) = make_char4(p, q, r, s);
        lsum += p + q + r + s;
    }
    lsum = __reduce_add_sync(full, lsum);
    if (lane == 0) ssum[warp] = lsum;
    __syncthreads();
    if (tid == 0) {
        int tot = ssum[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) tot += ssum[w];
        sum_out[row] = tot;
    }
}

// 대형 프리필 cuBLAS INT8 결과 c_i32 [M, N] → FITQ2 FP32 out [M, N] (+rot_out=128 역-FHT).
// 워프 1개가 128열을 레지스터로 전부 읽은 뒤 변환·기록하므로 c_i32 == y 인플레이스 실행이 100% 안전하다.
// grid(N/128, ceil(M/16), 1), block(128, 1, 1) — 워프당 4행 재사용으로 s_row 1회 로드.
extern "C" __global__ void __launch_bounds__(128) fitq2_i32_epilogue_f32_kernel(
    const int* __restrict__ c_i32, const float* __restrict__ amax, const int* __restrict__ sum_a,
    const float* __restrict__ rows, const u32* __restrict__ out_signs, float* __restrict__ y,
    u32 M, u32 N, u32 code_id, float unit, u32 rot_out) {
    using namespace fq2;
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    u32 col = blockIdx.x * 128 + lane * 4;
    float4 sr = *reinterpret_cast<const float4*>(rows + col);
    sr.x *= unit; sr.y *= unit; sr.z *= unit; sr.w *= unit;
    float centre = fq2_centre_s8(code_id);
    u32 m0 = blockIdx.y * 16 + warp * 4;
#pragma unroll
    for (u32 dm = 0; dm < 4; ++dm) {
        u32 m = m0 + dm;
        if (m >= M) break;
        size_t idx = size_t(m) * N + col;
        int4 ci = *reinterpret_cast<const int4*>(c_i32 + idx);
        float sc = amax[m] * (1.0f / 127.0f);
        float off = centre * float(sum_a[m]);
        float4 v = make_float4(
            (float(ci.x) - off) * sc * sr.x,
            (float(ci.y) - off) * sc * sr.y,
            (float(ci.z) - off) * sc * sr.z,
            (float(ci.w) - off) * sc * sr.w);
        if (rot_out == 128) {
            v = signs4(fht128(v), out_signs, col);
            v.x *= norm128; v.y *= norm128; v.z *= norm128; v.w *= norm128;
        }
        *reinterpret_cast<float4*>(y + idx) = v;
    }
}

namespace fq2 {
template<int C>
FQ2_INLINE void unpack_s8_body(const void* streams, int8_t* q, u32 N, u32 K) {
    u32 r = blockIdx.x * 64 + threadIdx.x / 2;
    u32 kb = blockIdx.y * 2 + (threadIdx.x & 1);
    if (r < N && kb < K / 16)
        reinterpret_cast<uint4*>(q)[size_t(r) * (K / 16) + kb] = load_row_t<C>(streams, N, K, r, kb);
}

// 고속 언팩(읽기+쓰기 모두 100% 병합): 반워프 16스레드가 16×16 타일 1개를 병합 로드해
// 2.3 KiB 패딩 SMEM sh[16][9]에 전치한 뒤, 행당 128B(8×uint4) 풀-버스트 연속 저장.
// grid(K/128, N/16, 1), block(128, 1, 1), N%16==0, K%128==0.
template<int C>
FQ2_INLINE void unpack_s8_fast_body(const void* streams, int8_t* q, u32 N, u32 K, uint4 (*sh)[9]) {
    u32 tid = threadIdx.x;
    u32 tl = tid >> 4;
    u32 r = tid & 15;
    u32 row = blockIdx.y * 16 + r;
    u32 kb = blockIdx.x * 8 + tl;
    sh[r][tl] = load_row_t<C>(streams, N, K, row, kb);
    __syncthreads();
    u32 wr = tid >> 3;
    u32 wk = tid & 7;
    reinterpret_cast<uint4*>(q)[size_t(blockIdx.y * 16 + wr) * (K >> 4) + blockIdx.x * 8 + wk] = sh[wr][wk];
}
} // namespace fq2

// grid(ceil(N/64),ceil(K/32)), block(128). 컴파일타임 코드 디스패치.
extern "C" __global__ void __launch_bounds__(128) fitq2_unpack_s8_kernel(
    const void* streams, int8_t* q, u32 N, u32 K, u32 code_id) {
    FQ2_DISPATCH(code_id, fq2::unpack_s8_body, streams, q, N, K);
}

// grid(K/128, N/16, 1), block(128). SMEM 전치 128B 풀-버스트 언팩(cuBLAS 프리필 전용).
extern "C" __global__ void __launch_bounds__(128) fitq2_unpack_s8_fast_kernel(
    const void* streams, int8_t* q, u32 N, u32 K, u32 code_id) {
    __shared__ uint4 sh[16][9];
    FQ2_DISPATCH(code_id, fq2::unpack_s8_fast_body, streams, q, N, K, sh);
}

// 대형 프리필 Gate+Up c_i32 직결 1-Pass 융합 커널 (K=19968, SMEM 39.9 KiB):
// gate_i32/up_i32 역스케일 → H128 역회전 → SiLU(g)*u → down sign_in + H128 → Per-Row INT8 양자화.
// Gate/Up epilogue 2회 + SwiGLU + quant_row 4커널 및 층당 ~900MB DRAM 왕복 제거.
// grid(M, 1, 1), block(512, 1, 1), K==19968, rot_out==128, d_rot_in in {1, 128}.
extern "C" __global__ void __launch_bounds__(512, 1) fitq2_i32_swiglu_quant_row_kernel(
    const int* __restrict__ gate_i32, const int* __restrict__ up_i32,
    const float* __restrict__ in_amax, const int* __restrict__ in_sum,
    const float* __restrict__ g_rows, const u32* __restrict__ g_osigns, u32 g_code, float g_unit,
    const float* __restrict__ u_rows, const u32* __restrict__ u_osigns, u32 u_code, float u_unit,
    const u32* __restrict__ d_isigns, int8_t* __restrict__ a_out,
    float* __restrict__ amax_out, int* __restrict__ sum_out,
    u32 K, u32 d_rot_in) {
    using namespace fq2;
    __shared__ __nv_bfloat16 rot_buf[19968];
    __shared__ float smax[16];
    __shared__ int ssum[16];
    u32 row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    u32 nb = K >> 7;
    // in_amax/in_sum은 amax_out/sum_out과 동일 버퍼일 수 있으므로 Pass 1 시작 전 레지스터로 선적재.
    float sc_base = in_amax[row] * (1.0f / 127.0f);
    float su_in = float(in_sum[row]);
    float g_sc = sc_base * g_unit;
    float u_sc = sc_base * u_unit;
    float g_off = fq2_centre_s8(g_code) * su_in;
    float u_off = fq2_centre_s8(u_code) * su_in;
    float norm_d = (d_rot_in == 128) ? norm128 : 1.0f;
    size_t row_off = size_t(row) * K;

    float peak = 0.0f;
    for (u32 b = warp; b < nb; b += 16) {
        u32 col = b * 128 + lane * 4;
        int4 cg = *reinterpret_cast<const int4*>(gate_i32 + row_off + col);
        int4 cu = *reinterpret_cast<const int4*>(up_i32 + row_off + col);
        float4 gs = *reinterpret_cast<const float4*>(g_rows + col);
        float4 us = *reinterpret_cast<const float4*>(u_rows + col);
        float4 g = make_float4(
            (float(cg.x) - g_off) * g_sc * gs.x,
            (float(cg.y) - g_off) * g_sc * gs.y,
            (float(cg.z) - g_off) * g_sc * gs.z,
            (float(cg.w) - g_off) * g_sc * gs.w);
        float4 u = make_float4(
            (float(cu.x) - u_off) * u_sc * us.x,
            (float(cu.y) - u_off) * u_sc * us.y,
            (float(cu.z) - u_off) * u_sc * us.z,
            (float(cu.w) - u_off) * u_sc * us.w);
        g = signs4(fht128(g), g_osigns, col);
        u = signs4(fht128(u), u_osigns, col);
        g.x *= norm128; g.y *= norm128; g.z *= norm128; g.w *= norm128;
        u.x *= norm128; u.y *= norm128; u.z *= norm128; u.w *= norm128;
        float4 v = make_float4(
            (g.x / (1.0f + expf(-g.x))) * u.x,
            (g.y / (1.0f + expf(-g.y))) * u.y,
            (g.z / (1.0f + expf(-g.z))) * u.z,
            (g.w / (1.0f + expf(-g.w))) * u.w);
        v = signs4(v, d_isigns, col);
        if (d_rot_in == 128) v = fht128(v);
        v.x *= norm_d; v.y *= norm_d; v.z *= norm_d; v.w *= norm_d;
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        uint16_t b0 = __bfloat16_as_ushort(__float2bfloat16_rn(v.x));
        uint16_t b1 = __bfloat16_as_ushort(__float2bfloat16_rn(v.y));
        uint16_t b2 = __bfloat16_as_ushort(__float2bfloat16_rn(v.z));
        uint16_t b3 = __bfloat16_as_ushort(__float2bfloat16_rn(v.w));
        *reinterpret_cast<uint2*>(rot_buf + col) = make_uint2(
            u32(b0) | (u32(b1) << 16), u32(b2) | (u32(b3) << 16));
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full, peak, d));
    if (lane == 0) smax[warp] = peak;
    __syncthreads();
    if (tid == 0) {
        float p = smax[0];
#pragma unroll
        for (int w = 1; w < 16; ++w) p = fmaxf(p, smax[w]);
        float amax = fmaxf(p, 1e-8f);
        smax[0] = amax;
        amax_out[row] = amax;
    }
    __syncthreads();
    float inv = __fdiv_rn(127.0f, smax[0]);

    int lsum = 0;
    int8_t* ar = a_out + row_off;
    for (u32 b = warp; b < nb; b += 16) {
        u32 col = b * 128 + lane * 4;
        float4 v = read4(rot_buf + col);
        int p = quant(v.x, inv), q = quant(v.y, inv), r = quant(v.z, inv), s = quant(v.w, inv);
        *reinterpret_cast<char4*>(ar + col) = make_char4(p, q, r, s);
        lsum += p + q + r + s;
    }
    lsum = __reduce_add_sync(full, lsum);
    if (lane == 0) ssum[warp] = lsum;
    __syncthreads();
    if (tid == 0) {
        int tot = ssum[0];
#pragma unroll
        for (int w = 1; w < 16; ++w) tot += ssum[w];
        sum_out[row] = tot;
    }
}

// 대형 프리필 Q+AttnGate+K+V [8704 × 6656] 1방 cuBLAS INT8 결과 c_i32 [M, 8704]를
// 1회 런치로 Q(4096)/AttnGate(4096)/K(256)/V(256) 4개 FP32 출력으로 역회전·분배한다.
// 4개 투영이 서로 다른 code_id(예: 3.8bpw 혼합 정밀도)여도 블록별로 정확히 처리.
// grid(68, ceil(M/16), 1), block(128, 1, 1).
extern "C" __global__ void __launch_bounds__(128) fitq2_i32_qgkv_epilogue_f32_kernel(
    const int* __restrict__ c_i32, const float* __restrict__ amax, const int* __restrict__ sum_a,
    const float* __restrict__ q_rows, const u32* __restrict__ q_osigns, u32 q_code, float q_unit, float* __restrict__ q_out,
    const float* __restrict__ g_rows, const u32* __restrict__ g_osigns, u32 g_code, float g_unit, float* __restrict__ g_out,
    const float* __restrict__ k_rows, const u32* __restrict__ k_osigns, u32 k_code, float k_unit, float* __restrict__ k_out,
    const float* __restrict__ v_rows, const u32* __restrict__ v_osigns, u32 v_code, float v_unit, float* __restrict__ v_out,
    u32 M) {
    using namespace fq2;
    u32 bx = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* rows;
    const u32* osigns;
    float* dst;
    u32 code, n_out, local_bx;
    float unit;
    if (bx < 32) {
        rows = q_rows; osigns = q_osigns; dst = q_out; code = q_code; unit = q_unit; n_out = 4096; local_bx = bx;
    } else if (bx < 64) {
        rows = g_rows; osigns = g_osigns; dst = g_out; code = g_code; unit = g_unit; n_out = 4096; local_bx = bx - 32;
    } else if (bx < 66) {
        rows = k_rows; osigns = k_osigns; dst = k_out; code = k_code; unit = k_unit; n_out = 256; local_bx = bx - 64;
    } else {
        rows = v_rows; osigns = v_osigns; dst = v_out; code = v_code; unit = v_unit; n_out = 256; local_bx = bx - 66;
    }
    u32 src_col = bx * 128 + lane * 4;
    u32 dst_col = local_bx * 128 + lane * 4;
    float4 sr = *reinterpret_cast<const float4*>(rows + dst_col);
    sr.x *= unit; sr.y *= unit; sr.z *= unit; sr.w *= unit;
    float centre = fq2_centre_s8(code);
    u32 m0 = blockIdx.y * 16 + warp * 4;
#pragma unroll
    for (u32 dm = 0; dm < 4; ++dm) {
        u32 m = m0 + dm;
        if (m >= M) break;
        int4 ci = *reinterpret_cast<const int4*>(c_i32 + size_t(m) * 8704 + src_col);
        float sc = amax[m] * (1.0f / 127.0f);
        float off = centre * float(sum_a[m]);
        float4 v = make_float4(
            (float(ci.x) - off) * sc * sr.x,
            (float(ci.y) - off) * sc * sr.y,
            (float(ci.z) - off) * sc * sr.z,
            (float(ci.w) - off) * sc * sr.w);
        v = signs4(fht128(v), osigns, dst_col);
        v.x *= norm128; v.y *= norm128; v.z *= norm128; v.w *= norm128;
        *reinterpret_cast<float4*>(dst + size_t(m) * n_out + dst_col) = v;
    }
}

// 대형 프리필 OProj c_i32 [M, 6656] 직결 1-Pass 융합 커널 (FP32 SMEM 26.6 KiB):
// c_i32 역스케일 → H128 역회전 → Centered PostNorm → Residual Add → Centered FfnNorm → Gate RHT-128 + Per-Row INT8.
// O epilogue + residual_add_rmsnorm + rmsnorm + quant_row 4커널 및 FP32/BF16 왕복 제거.
// grid(M, 1, 1), block(512, 1, 1), K==6656, rot_out==128, next_rot_in in {1, 128}.
extern "C" __global__ void __launch_bounds__(512, 1) fitq2_i32_postnorm_rmsnorm_quant_row_kernel(
    float* __restrict__ residual, const int* __restrict__ c_i32,
    const float* __restrict__ in_amax, const int* __restrict__ in_sum,
    const float* __restrict__ o_rows, const u32* __restrict__ o_osigns, u32 o_code, float o_unit,
    const __nv_bfloat16* __restrict__ post_w, float post_eps,
    const __nv_bfloat16* __restrict__ norm_w, float norm_eps,
    const u32* __restrict__ next_isigns, int8_t* __restrict__ a_out,
    float* __restrict__ amax_out, int* __restrict__ sum_out,
    u32 next_rot_in) {
    using namespace fq2;
    __shared__ float vals[6656];
    __shared__ float sred[16];
    __shared__ int ssum[16];
    u32 row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float sc = (in_amax[row] * (1.0f / 127.0f)) * o_unit;
    float off = fq2_centre_s8(o_code) * float(in_sum[row]);
    size_t row_off = size_t(row) * 6656;

    // 1) c_i32 → H128 역회전 → vals(FP32) + post_norm sum_sq
    float sq1 = 0.0f;
    for (u32 b = warp; b < 52; b += 16) {
        u32 col = b * 128 + lane * 4;
        int4 ci = *reinterpret_cast<const int4*>(c_i32 + row_off + col);
        float4 sr = *reinterpret_cast<const float4*>(o_rows + col);
        float4 v = make_float4(
            (float(ci.x) - off) * sc * sr.x,
            (float(ci.y) - off) * sc * sr.y,
            (float(ci.z) - off) * sc * sr.z,
            (float(ci.w) - off) * sc * sr.w);
        v = signs4(fht128(v), o_osigns, col);
        v.x *= norm128; v.y *= norm128; v.z *= norm128; v.w *= norm128;
        *reinterpret_cast<float4*>(vals + col) = v;
        sq1 = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq1))));
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) sq1 += __shfl_xor_sync(full, sq1, d);
    if (lane == 0) sred[warp] = sq1;
    __syncthreads();
    if (tid == 0) {
        float tot = sred[0];
#pragma unroll
        for (int w = 1; w < 16; ++w) tot += sred[w];
        sred[0] = rsqrtf(tot / 6656.0f + post_eps);
    }
    __syncthreads();
    float inv_post = sred[0];

    // 2) Centered PostNorm + Residual Add (in-place) + next RMSNorm sum_sq
    float sq2 = 0.0f;
    for (u32 b = warp; b < 52; b += 16) {
        u32 col = b * 128 + lane * 4;
        float4 v = *reinterpret_cast<const float4*>(vals + col);
        float4 res = *reinterpret_cast<const float4*>(residual + row_off + col);
        float4 pw = read4(post_w + col);
        float4 y = make_float4(
            fmaf(v.x * inv_post, 1.0f + pw.x, res.x),
            fmaf(v.y * inv_post, 1.0f + pw.y, res.y),
            fmaf(v.z * inv_post, 1.0f + pw.z, res.z),
            fmaf(v.w * inv_post, 1.0f + pw.w, res.w));
        *reinterpret_cast<float4*>(residual + row_off + col) = y;
        *reinterpret_cast<float4*>(vals + col) = y;
        sq2 = fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, fmaf(y.w, y.w, sq2))));
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) sq2 += __shfl_xor_sync(full, sq2, d);
    if (lane == 0) sred[warp] = sq2;
    __syncthreads();
    if (tid == 0) {
        float tot = sred[0];
#pragma unroll
        for (int w = 1; w < 16; ++w) tot += sred[w];
        sred[0] = rsqrtf(tot / 6656.0f + norm_eps);
    }
    __syncthreads();
    float inv_norm = sred[0];

    // 3) Centered FfnNorm + sign_in + H128 → vals + peak
    float norm_n = (next_rot_in == 128) ? norm128 : 1.0f;
    float peak = 0.0f;
    for (u32 b = warp; b < 52; b += 16) {
        u32 col = b * 128 + lane * 4;
        float4 y = *reinterpret_cast<const float4*>(vals + col);
        float4 nw = read4(norm_w + col);
        float4 v = make_float4(
            y.x * inv_norm * (1.0f + nw.x),
            y.y * inv_norm * (1.0f + nw.y),
            y.z * inv_norm * (1.0f + nw.z),
            y.w * inv_norm * (1.0f + nw.w));
        v = signs4(v, next_isigns, col);
        if (next_rot_in == 128) v = fht128(v);
        v.x *= norm_n; v.y *= norm_n; v.z *= norm_n; v.w *= norm_n;
        *reinterpret_cast<float4*>(vals + col) = v;
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full, peak, d));
    if (lane == 0) sred[warp] = peak;
    __syncthreads();
    if (tid == 0) {
        float p = sred[0];
#pragma unroll
        for (int w = 1; w < 16; ++w) p = fmaxf(p, sred[w]);
        float amax = fmaxf(p, 1e-8f);
        sred[0] = amax;
        amax_out[row] = amax;
    }
    __syncthreads();
    float inv_q = __fdiv_rn(127.0f, sred[0]);

    // 4) Per-Row INT8 양자화 + sum_a
    int lsum = 0;
    int8_t* ar = a_out + row_off;
    for (u32 b = warp; b < 52; b += 16) {
        u32 col = b * 128 + lane * 4;
        float4 v = *reinterpret_cast<const float4*>(vals + col);
        int p = quant(v.x, inv_q), q = quant(v.y, inv_q), r = quant(v.z, inv_q), s = quant(v.w, inv_q);
        *reinterpret_cast<char4*>(ar + col) = make_char4(p, q, r, s);
        lsum += p + q + r + s;
    }
    lsum = __reduce_add_sync(full, lsum);
    if (lane == 0) ssum[warp] = lsum;
    __syncthreads();
    if (tid == 0) {
        int tot = ssum[0];
#pragma unroll
        for (int w = 1; w < 16; ++w) tot += ssum[w];
        sum_out[row] = tot;
    }
}

// rot_out=1: grid(N/16,M), block(128 또는 512로 K 4분할). rot_out=128: grid(N/128,M), block(1024).
extern "C" __global__ void __launch_bounds__(1024) fitq2_gemv_f32_kernel(
    const void* streams, const float* rows, const u32* out_signs, const int8_t* a,
    const float* scales, const int* sums, float* y, u32 N, u32 K, u32 M,
    u32 code_id, float unit, u32 rot_out) {
    size_t m = blockIdx.y;
    if (m >= M) return;
    fq2::gemv(streams,rows,out_signs,a+m*K,scales+m*(K/128),sums+m*(K/128),
              y+m*N,N,K,code_id,unit,rot_out);
}

namespace fq2 {
// split-K GEMV 본문(코드 C는 컴파일타임). 한 스레드 = 한 출력 행이 128-K 블록의 8개 kb 타일을 모두 읽는다.
// 워프 32레인 = 연속 32행 = 같은 kb의 인접 input_major 타일 2개(연속 구간)라 로드가 병합된다
// (이전: 8레인이 서로 다른 kb로 N/16 타일 간격 점프 + 루프 내 런타임 코드 switch, POSTMORTEM C1·C2).
// 블록 안 정수 내적은 순서와 무관하게 정확하므로 같은 S에서 이전 커널과 비트 동일하다.
template<int C>
FQ2_INLINE void splitk_body(const void* streams, const int8_t* a, const float* scales, const int* sums,
                            float* part, u32 N, u32 K, u32 S) {
    u32 s = blockIdx.y, m = blockIdx.z;
    u32 r = blockIdx.x*128 + threadIdx.x;
    u32 nb = K/128, per = (nb + S - 1)/S, b0 = s*per, b1 = min(nb, b0 + per);
    a += size_t(m)*K; scales += size_t(m)*nb; sums += size_t(m)*nb;
    const int4* x4 = reinterpret_cast<const int4*>(a);
    constexpr float centre = fq2_centre_s8(C);
    float v = 0;
#pragma unroll 1
    for (u32 b = b0; b < b1; ++b) {
        int dot = 0;
#pragma unroll
        for (u32 j = 0; j < 8; ++j) {
            uint4 w = load_row_t<C>(streams,N,K,r,8*b+j);
            int4 x = x4[8*b+j];
            dot = __dp4a(int(w.x),x.x,dot);
            dot = __dp4a(int(w.y),x.y,dot);
            dot = __dp4a(int(w.z),x.z,dot);
            dot = __dp4a(int(w.w),x.w,dot);
        }
        v = accumulate(v,dot,scales[b],centre,sums[b]);
    }
    part[(size_t(m)*S + s)*N + r] = v;
}
} // namespace fq2

// split-K GEMV(디코드 M<=2, N%128==0): 저-N/장-K 투영의 SM 미점유를 없앤다.
// grid(N/128, S, M), block(128). part[(m*S+s)*N + r] = K 청크 s의 부분합(rows·unit·역회전 전).
extern "C" __global__ void __launch_bounds__(128) fitq2_gemv_splitk_partial_kernel(
    const void* streams, const int8_t* a, const float* scales, const int* sums, float* part,
    u32 N, u32 K, u32 M, u32 code_id, u32 S) {
    if (blockIdx.z >= M) return;
    FQ2_DISPATCH(code_id, fq2::splitk_body, streams,a,scales,sums,part,N,K,S);
}

// grid(N/128, M), block(128): S개 부분합 합산 → ×rows·unit → (rot_out=128) 역회전.
extern "C" __global__ void fitq2_gemv_splitk_finish_kernel(
    const float* part, const float* rows, const u32* out_signs, float* y,
    u32 N, u32 M, u32 S, float unit, u32 rot_out) {
    u32 start = blockIdx.x*128, r = start + threadIdx.x, m = blockIdx.y;
    if (m >= M) return;
    float v = 0;
    for (u32 s = 0; s < S; ++s) v += part[(size_t(m)*S + s)*N + r];
    v = (rows[r]*unit)*v;
    y += size_t(m)*N;
    if (rot_out != 128) { y[r] = v; return; }
    __shared__ float tile[128];
    tile[threadIdx.x] = v;
    __syncthreads();
    if (threadIdx.x < 32) fq2::inverse(tile,y,out_signs,start);
}

// GEMV와 같은 x/블록 크기, grid.y=topk, grid.z=M. 출력 [M,topk,N]은 게이트 합산 전이다.
// sign_in은 양자화 때 이미 적용됨. 전문가별 부호가 다르면 a_per_route=1로 [M,topk,K] 전달.
extern "C" __global__ void __launch_bounds__(1024) fitq2_moe_gemv_f32_kernel(
    const uint64_t* table, const u32* ids, const int8_t* a, const float* scales,
    const int* sums, float* y, u32 N, u32 K, u32 M, u32 E, u32 topk, u32 rot_out, u32 a_per_route) {
    if (blockIdx.z >= M) return;
    size_t route = size_t(blockIdx.z)*topk + blockIdx.y;
    u32 e = ids[route];
    if (e >= E) return;
    const u32* codes = reinterpret_cast<const u32*>(table+4*E);
    const float* units = reinterpret_cast<const float*>(codes+E);
    size_t m = a_per_route ? route : blockIdx.z;
    fq2::gemv(reinterpret_cast<const void*>(table[e]), reinterpret_cast<const float*>(table[E+e]),
              reinterpret_cast<const u32*>(table[2*E+e]),a+m*K,scales+m*(K/128),sums+m*(K/128),
              y+route*N,N,K,codes[e],units[e],rot_out);
}

// grid(ceil(N/128),M), block(128). partial은 [K/128,M,N] 순서의 signed INT32.
extern "C" __global__ void fitq2_b128_epilogue_f32_kernel(
    const int* partial, const float* rows, const u32* out_signs, const float* scales,
    const int* sums, float* y, u32 N, u32 K, u32 M, u32 code_id, float unit, u32 rot_out) {
    u32 start = blockIdx.x*128, r = start + threadIdx.x, m = blockIdx.y;
    if (r >= N) return; // rot_out=128이면 꼬리 블록이 없다.
    float v = 0, centre = fq2_centre_s8(code_id);
    for (u32 b = 0; b < K/128; ++b) {
        size_t i = size_t(m)*(K/128)+b;
        v = fq2::accumulate(v,partial[(size_t(b)*M+m)*N+r],scales[i],centre,sums[i]);
    }
    v *= rows[r]*unit;
    y += size_t(m)*N;
    if (rot_out != 128) { y[r] = v; return; }
    __shared__ float tile[128];
    tile[threadIdx.x] = v;
    __syncthreads();
    if (threadIdx.x < 32) fq2::inverse(tile,y,out_signs,start);
}

namespace fq2 {
// 4레인 × 4워드 전치. 두 축의 같은 비트가 다를 때만 이웃과 교환한다.
template<int D>
FQ2_INLINE void exchange(u32& lo, u32& hi) {
    bool upper = threadIdx.x & D;
    u32 other = __shfl_xor_sync(full, upper ? lo : hi, D);
    if (upper) lo = other; else hi = other;
}

FQ2_INLINE int load_a(const int8_t* a, u32 K, u32 m, u32 M, u32 k) {
    return m < M ? *reinterpret_cast<const int*>(a+size_t(m)*K+k) : 0;
}

FQ2_INLINE void mma(int4& d, uint4 w, int a0, int a1) {
    exchange<1>(w.x,w.y); exchange<1>(w.z,w.w);
    exchange<2>(w.x,w.z); exchange<2>(w.y,w.w);
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
        : "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w), "r"(a0), "r"(a1));
}
FQ2_INLINE void mma_raw(int4& d, uint4 w, int a0, int a1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
        : "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w), "r"(a0), "r"(a1));
}
} // namespace fq2

// W[16,32] × A[8,32]^T. grid(N/(rot_out==1 ? 16 : 128),ceil(M/8)), block(256).
// 회전이 없으면 8워프가 K 블록을 분담하고, 회전 시 8개 인접 N 타일을 한 CTA에 모은다.
// KG(rot_out=1 전용): KO-Gate rank-1 에필로그 융합 y = fma(kg_vh[m], kg_u[r], 로짓) — FITQ1 융합 헤드와 같은 식.
template<int C, bool KG = false>
FQ2_INLINE void q4_mma_body(
    const void* streams, const float* rows, const u32* out_signs, const int8_t* a,
    const float* scales, const int* sums, float* y, u32 N, u32 K, u32 M,
    float unit, u32 rot_out, const u32* slots, u32 shift, float* tile,
    const float* kg_vh = nullptr, const float* kg_u = nullptr) {
    using namespace fq2;
    u32 warp = threadIdx.x >> 5, g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
    bool rotate = rot_out != 1;
    u32 start = blockIdx.x*(rotate ? 128 : 16);
    u32 r = start + (rotate ? warp*16 : 0) + g;
    u32 m0 = slots ? 0 : blockIdx.y*8, m = m0 + t*2;
    // 프리필은 전문가별로 정렬한 경로에서 읽고 원래 (토큰, 슬롯)에 기록한다.
    u32 xrow = slots ? (g < M ? slots[g] >> shift : 0) : m0+g;
    u32 y0 = slots ? (m < M ? slots[m] : 0) : m;
    u32 y1 = slots ? (m+1 < M ? slots[m+1] : 0) : m+1;
    u32 B = K/128;
    constexpr float centre = fq2_centre_s8(C);
    float4 v = make_float4(0,0,0,0);
    for (u32 b = rotate ? 0 : warp; b < B; b += rotate ? 1 : 8) {
        int4 d = make_int4(0,0,0,0);
FQ2_UNROLL
        for (u32 j = 0; j < 4; ++j) {
            u32 k = b*128 + 32*j;
            uint4 w = load_row_t<C>(streams,N,K,r + 8*(t & 1),k/16 + (t >> 1));
            mma(d,w,load_a(a,K,xrow,slots ? ~0u : M,k+4*t),load_a(a,K,xrow,slots ? ~0u : M,k+4*t+16));
        }
        size_t i = size_t(y0 >> shift)*B + b;
        size_t j = size_t(y1 >> shift)*B + b;
        if (m < M) {
            v.x = accumulate(v.x,d.x,scales[i],centre,sums[i]);
            v.z = accumulate(v.z,d.z,scales[i],centre,sums[i]);
        }
        if (m+1 < M) {
            v.y = accumulate(v.y,d.y,scales[j],centre,sums[j]);
            v.w = accumulate(v.w,d.w,scales[j],centre,sums[j]);
        }
    }
    if (rot_out == 0) {
        size_t i = size_t(y0)*N+r, j = size_t(y1)*N+r;
        float s0 = rows[r]*unit, s1 = rows[r+8]*unit;
        if (m < M) { y[i] = v.x*s0; y[i+8] = v.z*s1; }
        if (m+1 < M) { y[j] = v.y*s0; y[j+8] = v.w*s1; }
    } else if (rotate) {
        u32 i = t*256 + warp*16 + g;
        float s0 = rows[r]*unit, s1 = rows[r+8]*unit;
        tile[i] = v.x*s0; tile[i+128] = v.y*s0;
        tile[i+8] = v.z*s1; tile[i+136] = v.w*s1;
        __syncthreads();
        if (m0+warp < M)
            inverse(tile+warp*128,y+size_t(slots ? slots[warp] : m0+warp)*N,out_signs,start);
    } else {
        reinterpret_cast<float4*>(tile)[threadIdx.x] = v;
        __syncthreads();
        if (warp) return;
#pragma unroll
        for (int j = 1; j < 8; ++j) {
            float4 p = read4(tile+128*j+threadIdx.x*4);
            v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
        }
        float s0 = rows[r]*unit, s1 = rows[r+8]*unit;
        size_t i = size_t(m)*N+r;
        if constexpr (KG) {
            // U·vh는 분기 안에서 읽어 레지스터 수명을 줄인다(64 레지스터, 스택 0).
            if (m < M) { float h = __ldg(kg_vh+m); y[i] = fmaf(h,__ldg(kg_u+r),v.x*s0); y[i+8] = fmaf(h,__ldg(kg_u+r+8),v.z*s1); }
            if (m+1 < M) { float h = __ldg(kg_vh+m+1); y[i+N] = fmaf(h,__ldg(kg_u+r),v.y*s0); y[i+N+8] = fmaf(h,__ldg(kg_u+r+8),v.w*s1); }
        } else {
            if (m < M) { y[i] = v.x*s0; y[i+8] = v.z*s1; }
            if (m+1 < M) { y[i+N] = v.y*s0; y[i+N+8] = v.w*s1; }
        }
    }
}
template<int C>
FQ2_INLINE void q4_mma_kg(
    const void* streams, const float* rows, const u32* out_signs, const int8_t* a,
    const float* scales, const int* sums, float* y, u32 N, u32 K, u32 M,
    float unit, float* tile, const float* kg_vh, const float* kg_u) {
    q4_mma_body<C, true>(streams,rows,out_signs,a,scales,sums,y,N,K,M,unit,1,nullptr,0,tile,kg_vh,kg_u);
}

extern "C" __global__ void __launch_bounds__(256,4) fitq2_mma_s8_b128_kernel(
    const void* streams, const float* rows, const u32* out_signs, const int8_t* a,
    const float* scales, const int* sums, float* y, u32 N, u32 K, u32 M,
    u32 code_id, float unit, u32 rot_out) {
    __shared__ float tile[8*128];
    FQ2_DISPATCH(code_id, q4_mma_body, streams,rows,out_signs,a,scales,sums,y,N,K,M,unit,rot_out,nullptr,0,tile);
}

// Qwen4 FITQ2 lm_head(rot_out=1) + KO-Gate rank-1 융합(H14). grid(N/16, ceil(M/8)), block(256).
// alpha=0이면 호출하지 않는다(기존 fitq2_mma_s8_b128_kernel 그대로). apply_ko_gate의 로짓 R+W 왕복을 없앤다.
// 코드별 커널(호스트가 lm_head 코드로 선택): 16코드 런타임 분기를 한 함수에 두면 64 레지스터에서 스택이 생긴다.
#define FQ2_KG(C) \
extern "C" __global__ void __launch_bounds__(256,4) fitq2_mma_s8_b128_kg_c##C##_kernel( \
    const void* streams, const float* rows, const u32* out_signs, const int8_t* a, \
    const float* scales, const int* sums, float* y, u32 N, u32 K, u32 M, \
    float unit, const float* kg_vh, const float* kg_u) { \
    __shared__ float tile[8*128]; \
    q4_mma_kg<C>(streams,rows,out_signs,a,scales,sums,y,N,K,M,unit,tile,kg_vh,kg_u); \
}
FQ2_KG(0) FQ2_KG(1) FQ2_KG(2) FQ2_KG(3) FQ2_KG(4) FQ2_KG(5) FQ2_KG(6) FQ2_KG(7)
FQ2_KG(8) FQ2_KG(9) FQ2_KG(10) FQ2_KG(11) FQ2_KG(12) FQ2_KG(13) FQ2_KG(14) FQ2_KG(15)
#undef FQ2_KG

namespace fq2 {
FQ2_INLINE void cp16_cg(void* dst, const void* src) {
    u32 d = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src));
}
FQ2_INLINE void cp16_ca_z(void* dst, const void* src, u32 src_bytes) {
    u32 d = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(src_bytes));
}
FQ2_INLINE void cp_commit() { asm volatile("cp.async.commit_group;"); }
template<int N> FQ2_INLINE void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }

// m16_splitk 전용 고속 타일 디코드: C=9(fq3p5, S=6)와 C=11(fq4p5, S=10)을 3워드 로드+분기 0으로 가속.
// (3.8bpw 416투영의 60% 차지. q4_grouped 등 다른 커널 레지스터 압력에는 영향 0.)
template<int C>
FQ2_INLINE uint4 tile_row_m16(const u32* w, int r) {
    if constexpr (C == 9) {
        constexpr u32 k00 = FQ2_K0[0], k01 = FQ2_K0[1], k02 = FQ2_K0[2], k03 = FQ2_K0[3];
        constexpr u32 pairs = 0x03030303u, mask24 = 0x00ffffffu;
        int bit_end = 24 * (r + 1);
        int i2 = (bit_end - 1) >> 5;
        int i1 = i2 ? i2 - 1 : 11;
        int i0 = i1 ? i1 - 1 : 11;
        u32 sh = ((bit_end - 1) & 31) + 1;
        u32 w2 = w[i2], w1 = w[i1], w0 = w[i0];
        u32 hi = __funnelshift_lc(w2, w1, sh);
        u32 lo = __funnelshift_lc(w1, w0, sh);
        u32 q0 = fold((__funnelshift_rc(hi, lo, 18) & mask24) * k00);
        u32 q1 = fold((__funnelshift_rc(hi, lo, 12) & mask24) * k01);
        u32 q2 = fold((__funnelshift_rc(hi, lo, 6) & mask24) * k02);
        u32 q3 = fold((hi & mask24) * k03);
        u32 v = w[12 + r];
        return make_uint4(
            q0 + 4u * (v & pairs),
            q1 + 4u * ((v >> 2) & pairs),
            q2 + 4u * ((v >> 4) & pairs),
            q3 + 4u * ((v >> 6) & pairs));
    } else if constexpr (C == 11) {
        constexpr u32 k00 = FQ2_K0[0], k01 = FQ2_K0[1], k02 = FQ2_K0[2], k03 = FQ2_K0[3];
        constexpr u32 k10 = FQ2_K1[0], k11 = FQ2_K1[1], k12 = FQ2_K1[2], k13 = FQ2_K1[3];
        constexpr u32 pairs = 0x03030303u, nib = 0x0f0f0f0fu;
        int bit_end = 40 * (r + 1);
        int i2 = (bit_end - 1) >> 5;
        int i1 = i2 ? i2 - 1 : 19;
        int i0 = i1 ? i1 - 1 : 19;
        u32 sh = ((bit_end - 1) & 31) + 1;
        u32 w2 = w[i2], w1 = w[i1], w0 = w[i0];
        u32 hi = __funnelshift_lc(w2, w1, sh);
        u32 lo = __funnelshift_lc(w1, w0, sh);
        u32 s0 = __funnelshift_rc(hi, lo, 30);
        u32 s1 = __funnelshift_rc(hi, lo, 20);
        u32 s2 = __funnelshift_rc(hi, lo, 10);
        u32 s3 = hi;
        u32 q0 = fold(s0 * k00) + ((s0 * k10) & nib);
        u32 q1 = fold(s1 * k01) + ((s1 * k11) & nib);
        u32 q2 = fold(s2 * k02) + ((s2 * k12) & nib);
        u32 q3 = fold(s3 * k03) + ((s3 * k13) & nib);
        u32 v = w[20 + r];
        return make_uint4(
            q0 + 4u * (v & pairs),
            q1 + 4u * ((v >> 2) & pairs),
            q2 + 4u * ((v >> 4) & pairs),
            q3 + 4u * ((v >> 6) & pairs));
    } else {
        return tile_row<C>(w, r);
    }
}

// A=Act[16×32], B=Weight[8×32] 전치 MMA: __shfl_xor_sync 0회!
FQ2_INLINE void mma_act_w(int4& d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 검증창(M=2..16) split-K MMA 부분합 (POSTMORTEM C1·C9·A1).
// 1) W%4==0 주력 코드(fq2..fq6, 3.8bpw 416투영 100%):
//    - 전치 MMA(A=Act[16×32], B=W[8×32])로 __shfl_xor_sync 16회/b → 0회, A uint4 4회 로드, scales/sums 절반!
//    - kb당 +4 u32 패딩(KB_STRIDE=8*W+4)으로 32-bank conflict 0 + 2-stage cp.async.cg 16B 더블버퍼.
//    - C=9(fq3p5)/C=11(fq4p5) 3워드 무분기 디코드.
// 2) 행·토큰별 부분합은 splitk_body(M=1)와 같은 청크·같은 b 순서·같은 accumulate라 같은 S면 비트 동일(AR==Spec).
template<int C>
FQ2_INLINE void m16_splitk_body(const void* streams, const int8_t* a, const float* scales, const int* sums,
                                float* part, u32 N, u32 K, u32 M, u32 S,
                                int (*sa)[16][36], u32 (*spack)[8 * (8 * 48 + 4)]) {
    u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    u32 s = blockIdx.y, r_tile = blockIdx.x * 8 + warp;
    u32 r = r_tile * 16 + g;
    u32 nb = K / 128, per = (nb + S - 1) / S, b0 = s * per, b1 = min(nb, b0 + per);
    u32 m = t * 2;
    bool hi = M > 8;
    constexpr float centre = fq2_centre_s8(C);
    const int* a_i32 = reinterpret_cast<const int*>(a);
    u32 k_ints = K >> 2;
    float4 v0 = make_float4(0, 0, 0, 0), v1 = make_float4(0, 0, 0, 0);

    if constexpr (C == FQ2_CODE_PLAIN8) {
#pragma unroll 1
        for (u32 b = b0; b < b1; ++b) {
            int (*sa_b)[36] = sa[b & 1];
            const int* ab = a_i32 + size_t(b) * 32 + lane;
            sa_b[warp][lane] = (warp < M) ? ab[size_t(warp) * k_ints] : 0;
            sa_b[warp + 8][lane] = (warp + 8 < M) ? ab[size_t(warp + 8) * k_ints] : 0;
            __syncthreads();
            int4 d0 = make_int4(0, 0, 0, 0), d1 = make_int4(0, 0, 0, 0);
#pragma unroll
            for (u32 j = 0; j < 4; ++j) {
                uint4 w = load_row_t<C>(streams, N, K, r + 8 * (t & 1), b * 8 + j * 2 + (t >> 1));
                int x0 = sa_b[g][8 * j + t], x1 = sa_b[g][8 * j + t + 4];
                exchange<1>(w.x, w.y); exchange<1>(w.z, w.w);
                exchange<2>(w.x, w.z); exchange<2>(w.y, w.w);
                mma_raw(d0, w, x0, x1);
                if (hi) mma_raw(d1, w, sa_b[g + 8][8 * j + t], sa_b[g + 8][8 * j + t + 4]);
            }
            if (m < M) {
                float sc = scales[size_t(m) * nb + b]; int su = sums[size_t(m) * nb + b];
                v0.x = accumulate(v0.x, d0.x, sc, centre, su); v0.z = accumulate(v0.z, d0.z, sc, centre, su);
            }
            if (m + 1 < M) {
                float sc = scales[size_t(m + 1) * nb + b]; int su = sums[size_t(m + 1) * nb + b];
                v0.y = accumulate(v0.y, d0.y, sc, centre, su); v0.w = accumulate(v0.w, d0.w, sc, centre, su);
            }
            if (m + 8 < M) {
                float sc = scales[size_t(m + 8) * nb + b]; int su = sums[size_t(m + 8) * nb + b];
                v1.x = accumulate(v1.x, d1.x, sc, centre, su); v1.z = accumulate(v1.z, d1.z, sc, centre, su);
            }
            if (m + 9 < M) {
                float sc = scales[size_t(m + 9) * nb + b]; int su = sums[size_t(m + 9) * nb + b];
                v1.y = accumulate(v1.y, d1.y, sc, centre, su); v1.w = accumulate(v1.w, d1.w, sc, centre, su);
            }
        }
    } else if constexpr (fq2_words(C) % 4 == 0) {
        constexpr u32 W = fq2_words(C);
        constexpr u32 NQ = 8 * (W / 4);          // kb당 연속 8 r_tile의 16B 워드 수 (32..96)
        constexpr u32 KB_STRIDE = 8 * W + 4;     // +4 u32(16B) 뱅크 패딩 → t=0..3 충돌 0
        const size_t stride_kb = size_t(N >> 4) * W;
        const u32* wbase_cta = static_cast<const u32*>(streams) + size_t(blockIdx.x * 8) * W;
        const u32 arow = tid >> 3, achunk = tid & 7;
        const bool a_valid = (tid < 128) && (arow < M);
        const u32 a_src_bytes = a_valid ? 16u : 0u;

        auto issue_b = [&](u32 b_idx, u32 slot) {
            const uint4* src_kb = reinterpret_cast<const uint4*>(
                wbase_cta + size_t(8 * b_idx + warp) * stride_kb);
            uint4* dst_kb = reinterpret_cast<uint4*>(spack[slot] + size_t(warp) * KB_STRIDE);
#pragma unroll
            for (u32 i = lane; i < NQ; i += 32) {
                cp16_cg(dst_kb + i, src_kb + i);
            }
            if (tid < 128) {
                const void* asrc = a_valid
                    ? static_cast<const void*>(a + size_t(arow) * K + size_t(b_idx) * 128 + achunk * 16)
                    : static_cast<const void*>(a);
                cp16_ca_z(reinterpret_cast<uint4*>(sa[slot][arow]) + achunk, asrc, a_src_bytes);
            }
            cp_commit();
        };

        if (b0 < b1) {
            issue_b(b0, 0);
            cp_wait<0>();
            __syncthreads();
        }
#pragma unroll 1
        for (u32 b = b0; b < b1; ++b) {
            u32 slot = (b - b0) & 1;
            if (b + 1 < b1) issue_b(b + 1, slot ^ 1);
            const uint4* sa_lo = reinterpret_cast<const uint4*>(sa[slot][g]);
            const uint4* sa_hi = reinterpret_cast<const uint4*>(sa[slot][g + 8]);
            const u32* sp_b = spack[slot] + warp * W;
            int4 d0 = make_int4(0, 0, 0, 0), d1 = make_int4(0, 0, 0, 0);
#pragma unroll
            for (u32 h = 0; h < 2; ++h) {
                u32 kb_local = 4 * h + t;
                const uint4 al = sa_lo[kb_local];
                const uint4 ah = sa_hi[kb_local];
                const u32* tw = sp_b + kb_local * KB_STRIDE;
                uint4 w0 = tile_row_m16<C>(tw, int(g));
                mma_act_w(d0, al.x, ah.x, al.y, ah.y, w0.x, w0.y);
                mma_act_w(d0, al.z, ah.z, al.w, ah.w, w0.z, w0.w);
                uint4 w1 = tile_row_m16<C>(tw, int(g + 8));
                mma_act_w(d1, al.x, ah.x, al.y, ah.y, w1.x, w1.y);
                mma_act_w(d1, al.z, ah.z, al.w, ah.w, w1.z, w1.w);
            }
            if (g < M) {
                u32 idx = g * nb + b;
                float sc = scales[idx]; int su = sums[idx];
                v0.x = accumulate(v0.x, d0.x, sc, centre, su);
                v0.y = accumulate(v0.y, d0.y, sc, centre, su);
                v1.x = accumulate(v1.x, d1.x, sc, centre, su);
                v1.y = accumulate(v1.y, d1.y, sc, centre, su);
            }
            if (g + 8 < M) {
                u32 idx = (g + 8) * nb + b;
                float sc = scales[idx]; int su = sums[idx];
                v0.z = accumulate(v0.z, d0.z, sc, centre, su);
                v0.w = accumulate(v0.w, d0.w, sc, centre, su);
                v1.z = accumulate(v1.z, d1.z, sc, centre, su);
                v1.w = accumulate(v1.w, d1.w, sc, centre, su);
            }
            if (b + 1 < b1) {
                cp_wait<0>();
                __syncthreads();
            }
        }
        // 전치 MMA 출력 배치: d0=(토큰 g/g+8, 행 c0/c0+1), d1=(토큰 g/g+8, 행 c0+8/c0+9).
        u32 c0 = r_tile * 16 + 2 * t;
        float* p = part + size_t(s) * N + c0;
        size_t ms = size_t(S) * N;
        if (g < M) {
            p[g * ms] = v0.x;     p[g * ms + 1] = v0.y;
            p[g * ms + 8] = v1.x; p[g * ms + 9] = v1.y;
        }
        if (g + 8 < M) {
            p[(g + 8) * ms] = v0.z;     p[(g + 8) * ms + 1] = v0.w;
            p[(g + 8) * ms + 8] = v1.z; p[(g + 8) * ms + 9] = v1.w;
        }
        return;
    } else {
        // W%4!=0 극저비트(fq0p5..fq1p75) 폴백 경로.
        constexpr u32 W = fq2_words(C);
        const size_t stride_kb = size_t(N >> 4) * W;
        const u32* wbase = static_cast<const u32*>(streams) + size_t(r_tile) * W;
#pragma unroll 1
        for (u32 b = b0; b < b1; ++b) {
            int (*sa_b)[36] = sa[b & 1];
            const int* ab = a_i32 + size_t(b) * 32 + lane;
            sa_b[warp][lane] = (warp < M) ? ab[size_t(warp) * k_ints] : 0;
            sa_b[warp + 8][lane] = (warp + 8 < M) ? ab[size_t(warp + 8) * k_ints] : 0;
            __syncthreads();
            int4 d0 = make_int4(0, 0, 0, 0), d1 = make_int4(0, 0, 0, 0);
            u32* tw0 = spack[0] + warp * 96;
            u32* tw1 = tw0 + 48;
#pragma unroll
            for (u32 j = 0; j < 4; ++j) {
                const u32* g0 = wbase + size_t(b * 8 + 2 * j) * stride_kb;
                const u32* g1 = g0 + stride_kb;
                if (lane < W) { tw0[lane] = __ldg(g0 + lane); tw1[lane] = __ldg(g1 + lane); }
                __syncwarp();
                uint4 w = tile_row<C>((t >> 1) ? tw1 : tw0, int(g + 8 * (t & 1)));
                u32 col = 8 * j + t;
                exchange<1>(w.x, w.y); exchange<1>(w.z, w.w);
                exchange<2>(w.x, w.z); exchange<2>(w.y, w.w);
                mma_raw(d0, w, sa_b[g][col], sa_b[g][col + 4]);
                if (hi) mma_raw(d1, w, sa_b[g + 8][col], sa_b[g + 8][col + 4]);
                __syncwarp();
            }
            if (m < M) {
                u32 idx = m * nb + b;
                float sc = scales[idx]; int su = sums[idx];
                v0.x = accumulate(v0.x, d0.x, sc, centre, su); v0.z = accumulate(v0.z, d0.z, sc, centre, su);
            }
            if (m + 1 < M) {
                u32 idx = (m + 1) * nb + b;
                float sc = scales[idx]; int su = sums[idx];
                v0.y = accumulate(v0.y, d0.y, sc, centre, su); v0.w = accumulate(v0.w, d0.w, sc, centre, su);
            }
            if (m + 8 < M) {
                u32 idx = (m + 8) * nb + b;
                float sc = scales[idx]; int su = sums[idx];
                v1.x = accumulate(v1.x, d1.x, sc, centre, su); v1.z = accumulate(v1.z, d1.z, sc, centre, su);
            }
            if (m + 9 < M) {
                u32 idx = (m + 9) * nb + b;
                float sc = scales[idx]; int su = sums[idx];
                v1.y = accumulate(v1.y, d1.y, sc, centre, su); v1.w = accumulate(v1.w, d1.w, sc, centre, su);
            }
        }
    }
    float* p = part + size_t(s) * N + r;
    size_t ms = size_t(S) * N;
    if (m < M)   { p[m * ms] = v0.x;       p[m * ms + 8] = v0.z; }
    if (m + 1 < M) { p[(m + 1) * ms] = v0.y;   p[(m + 1) * ms + 8] = v0.w; }
    if (m + 8 < M) { p[(m + 8) * ms] = v1.x;   p[(m + 8) * ms + 8] = v1.z; }
    if (m + 9 < M) { p[(m + 9) * ms] = v1.y;   p[(m + 9) * ms + 8] = v1.w; }
}
} // namespace fq2

// grid(N/128, S, 1), block(256), M<=16, N%128==0. part 배치는 split-K GEMV와 같다
// ([M,S,N]) → fitq2_gemv_splitk_finish_kernel(grid(N/128,M))로 합산·역회전.
extern "C" __global__ void __launch_bounds__(256, 3) fitq2_mma_m16_splitk_partial_kernel(
    const void* streams, const int8_t* a, const float* scales, const int* sums, float* part,
    u32 N, u32 K, u32 M, u32 code_id, u32 S) {
    __shared__ alignas(16) int sa[2][16][36];
    __shared__ alignas(16) u32 spack[2][8 * (8 * 48 + 4)];
    FQ2_DISPATCH(code_id, fq2::m16_splitk_body, streams, a, scales, sums, part, N, K, M, S, sa, spack);
}

namespace fq2 {
// 융합 m16 (M=1..16 공용, W%4==0): splitk_finish 416회 런치 제거 + S=1 직결 에필로그 + S>=2 counters 고정순서 합산.
// M=1(AR)과 M=2..16(Spec)이 완전히 동일한 커널·S·합산 순서·에필로그를 타므로 AR==Spec 100% 비트 동일 + AR/Spec 동시 가속!
union M16FusedSmem {
    struct {
        alignas(16) int sa[2][16][36];
        alignas(16) u32 spack[2][8 * (8 * 48 + 4)];
    } p;
    struct {
        alignas(16) float ep[16][128];
        u32 is_last;
    } end;
};

template<int C>
FQ2_INLINE void m16_fused_body(
    const void* streams, const float* rows, const u32* out_signs,
    const int8_t* a, const float* scales, const int* sums,
    float* y, float* part, u32* counters,
    u32 N, u32 K, u32 M, float unit, u32 rot_out, u32 S, u32 local_bx, u32 global_bx, M16FusedSmem& sm) {
    if constexpr (C == FQ2_CODE_PLAIN8 || fq2_words(C) % 4 != 0) {
        return;
    } else {
        u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
        u32 s = blockIdx.y, n0 = local_bx * 128;
        u32 nb = K / 128, per = (nb + S - 1) / S, b0 = s * per, b1 = min(nb, b0 + per);
        constexpr float centre = fq2_centre_s8(C);
        constexpr u32 W = fq2_words(C);
        constexpr u32 NQ = 8 * (W / 4);
        constexpr u32 KB_STRIDE = 8 * W + 4;
        const size_t stride_kb = size_t(N >> 4) * W;
        const u32* wbase_cta = static_cast<const u32*>(streams) + size_t(local_bx * 8) * W;
        const u32 arow = tid >> 3, achunk = tid & 7;
        const bool a_valid = (tid < 128) && (arow < M);
        const u32 a_src_bytes = a_valid ? 16u : 0u;

        auto issue_b = [&](u32 b_idx, u32 slot) {
            const uint4* src_kb = reinterpret_cast<const uint4*>(
                wbase_cta + size_t(8 * b_idx + warp) * stride_kb);
            uint4* dst_kb = reinterpret_cast<uint4*>(sm.p.spack[slot] + size_t(warp) * KB_STRIDE);
#pragma unroll
            for (u32 i = lane; i < NQ; i += 32) {
                cp16_cg(dst_kb + i, src_kb + i);
            }
            if (tid < 128) {
                const void* asrc = a_valid
                    ? static_cast<const void*>(a + size_t(arow) * K + size_t(b_idx) * 128 + achunk * 16)
                    : static_cast<const void*>(a);
                cp16_ca_z(reinterpret_cast<uint4*>(sm.p.sa[slot][arow]) + achunk, asrc, a_src_bytes);
            }
            cp_commit();
        };

        float4 v0 = make_float4(0, 0, 0, 0), v1 = make_float4(0, 0, 0, 0);
        if (b0 < b1) {
            issue_b(b0, 0);
            cp_wait<0>();
            __syncthreads();
        }
#pragma unroll 1
        for (u32 b = b0; b < b1; ++b) {
            u32 slot = (b - b0) & 1;
            if (b + 1 < b1) issue_b(b + 1, slot ^ 1);
            const uint4* sa_lo = reinterpret_cast<const uint4*>(sm.p.sa[slot][g]);
            const uint4* sa_hi = reinterpret_cast<const uint4*>(sm.p.sa[slot][g + 8]);
            const u32* sp_b = sm.p.spack[slot] + warp * W;
            int4 d0 = make_int4(0, 0, 0, 0), d1 = make_int4(0, 0, 0, 0);
#pragma unroll
            for (u32 h = 0; h < 2; ++h) {
                u32 kb_local = 4 * h + t;
                const uint4 al = sa_lo[kb_local];
                const uint4 ah = sa_hi[kb_local];
                const u32* tw = sp_b + kb_local * KB_STRIDE;
                uint4 w0 = tile_row_m16<C>(tw, int(g));
                mma_act_w(d0, al.x, ah.x, al.y, ah.y, w0.x, w0.y);
                mma_act_w(d0, al.z, ah.z, al.w, ah.w, w0.z, w0.w);
                uint4 w1 = tile_row_m16<C>(tw, int(g + 8));
                mma_act_w(d1, al.x, ah.x, al.y, ah.y, w1.x, w1.y);
                mma_act_w(d1, al.z, ah.z, al.w, ah.w, w1.z, w1.w);
            }
            if (g < M) {
                u32 idx = g * nb + b;
                float sc = scales[idx]; int su = sums[idx];
                v0.x = accumulate(v0.x, d0.x, sc, centre, su);
                v0.y = accumulate(v0.y, d0.y, sc, centre, su);
                v1.x = accumulate(v1.x, d1.x, sc, centre, su);
                v1.y = accumulate(v1.y, d1.y, sc, centre, su);
            }
            if (g + 8 < M) {
                u32 idx = (g + 8) * nb + b;
                float sc = scales[idx]; int su = sums[idx];
                v0.z = accumulate(v0.z, d0.z, sc, centre, su);
                v0.w = accumulate(v0.w, d0.w, sc, centre, su);
                v1.z = accumulate(v1.z, d1.z, sc, centre, su);
                v1.w = accumulate(v1.w, d1.w, sc, centre, su);
            }
            if (b + 1 < b1) {
                cp_wait<0>();
                __syncthreads();
            }
        }

        u32 c_local = warp * 16 + 2 * t;
        u32 col = lane * 4;
        float4 sr = read4(rows + n0 + col);
        sr.x *= unit; sr.y *= unit; sr.z *= unit; sr.w *= unit;

        if (S == 1) {
            __syncthreads();
            if (g < M) {
                sm.end.ep[g][c_local] = v0.x;     sm.end.ep[g][c_local + 1] = v0.y;
                sm.end.ep[g][c_local + 8] = v1.x; sm.end.ep[g][c_local + 9] = v1.y;
            }
            if (g + 8 < M) {
                sm.end.ep[g + 8][c_local] = v0.z;     sm.end.ep[g + 8][c_local + 1] = v0.w;
                sm.end.ep[g + 8][c_local + 8] = v1.z; sm.end.ep[g + 8][c_local + 9] = v1.w;
            }
            __syncthreads();
            for (u32 m_row = warp; m_row < M; m_row += 8) {
                float4 acc = read4(sm.end.ep[m_row] + col);
                acc.x *= sr.x; acc.y *= sr.y; acc.z *= sr.z; acc.w *= sr.w;
                if (rot_out == 128) {
                    acc = signs4(fht128(acc), out_signs, n0 + col);
                    acc = make_float4(acc.x * norm128, acc.y * norm128, acc.z * norm128, acc.w * norm128);
                }
                *reinterpret_cast<float4*>(y + size_t(m_row) * N + n0 + col) = acc;
            }
            return;
        }

        // S >= 2: 타일별 연속 [S, M, 128] L2 친화 레이아웃에 기록 후 마지막 도착 블록이 sp=0..S-1 고정순서 합산+에필로그.
        float* ws = part + size_t(global_bx) * S * M * 128;
        if (g < M) {
            float* dst0 = ws + (s * M + g) * 128 + c_local;
            dst0[0] = v0.x; dst0[1] = v0.y; dst0[8] = v1.x; dst0[9] = v1.y;
        }
        if (g + 8 < M) {
            float* dst1 = ws + (s * M + g + 8) * 128 + c_local;
            dst1[0] = v0.z; dst1[1] = v0.w; dst1[8] = v1.z; dst1[9] = v1.w;
        }
        __syncthreads();
        if (tid == 0) {
            u32 old;
            asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                : "=r"(old) : "l"(counters + global_bx), "r"(S - 1) : "memory");
            sm.end.is_last = (old == S - 1) ? 1u : 0u;
        }
        __syncthreads();
        if (!sm.end.is_last) return;

        for (u32 m_row = warp; m_row < M; m_row += 8) {
            float4 acc = make_float4(0, 0, 0, 0);
            for (u32 sp = 0; sp < S; ++sp) {
                float4 p = __ldcg(reinterpret_cast<const float4*>(ws + (sp * M + m_row) * 128 + col));
                acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
            }
            acc.x *= sr.x; acc.y *= sr.y; acc.z *= sr.z; acc.w *= sr.w;
            if (rot_out == 128) {
                acc = signs4(fht128(acc), out_signs, n0 + col);
                acc = make_float4(acc.x * norm128, acc.y * norm128, acc.z * norm128, acc.w * norm128);
            }
            *reinterpret_cast<float4*>(y + size_t(m_row) * N + n0 + col) = acc;
        }
    }
}
struct Fitq2GroupDesc {
    const void* streams;
    const float* rows;
    const u32* out_signs;
    float* y;
    u32 N;
    u32 tile_begin;
    u32 code_id;
    float unit;
    u32 rot_out;
    u32 pad;
};

struct Fitq2GroupArgs {
    const int8_t* a;
    const float* scales;
    const int* sums;
    float* part;
    u32* counters;
    u32 K;
    u32 M;
    u32 count;
    u32 S;
    Fitq2GroupDesc d[4];
};
} // namespace fq2

// grid(N/128, S, 1), block(256), M=1..16 공용, W%4==0, N%128==0, K%128==0.
extern "C" __global__ void __launch_bounds__(256, 3) fitq2_mma_m16_fused_kernel(
    const void* streams, const float* rows, const u32* out_signs,
    const int8_t* a, const float* scales, const int* sums,
    float* y, float* part, u32* counters,
    u32 N, u32 K, u32 M, u32 code_id, float unit, u32 rot_out, u32 S) {
    __shared__ fq2::M16FusedSmem sm;
    FQ2_DISPATCH(code_id, fq2::m16_fused_body,
        streams, rows, out_signs, a, scales, sums, y, part, counters, N, K, M, unit, rot_out, S, blockIdx.x, blockIdx.x, sm);
}

// 혼합 비트율 FITQ 2.0 그룹 융합 m16 (Q+G+K+V 4개→1런치, Gate+Up 2개→1런치, M=1..16 공용 → AR==Spec).
// 블록마다 소속 투영의 code_id로 1회 FQ2_DISPATCH → 워프 분기 0, K/V 저-N tail effect 제거.
extern "C" __global__ void __launch_bounds__(256, 3) fitq2_mma_m16_fused_group_kernel(fq2::Fitq2GroupArgs args) {
    __shared__ fq2::M16FusedSmem sm;
    u32 gx = blockIdx.x;
    u32 p = args.count - 1;
    for (u32 i = 0; i + 1 < args.count; ++i) {
        if (gx < args.d[i + 1].tile_begin) { p = i; break; }
    }
    const fq2::Fitq2GroupDesc& desc = args.d[p];
    u32 local_bx = gx - desc.tile_begin;
    FQ2_DISPATCH(desc.code_id, fq2::m16_fused_body,
        desc.streams, desc.rows, desc.out_signs,
        args.a, args.scales, args.sums,
        desc.y, args.part, args.counters,
        desc.N, args.K, args.M, desc.unit, desc.rot_out, args.S, local_bx, gx, sm);
}

// ===== [C4-P26-2A] 인터리빙 소청크 프리필(M=17..64) 패킹 직독 — 기존 함수 무수정 =====
// m16_fused_body와 같은 kb 순서·정수 MMA·accumulate 순서를 행마다 그대로 쓰되, 가중치 타일 디코드(tile_row_m16)
// 1회를 MT개의 16행 활성 타일이 공유한다 → 가중치 바이트 읽기·디코드 1/MT. 행 r의 결과는 같은 S의 m16_fused와 비트 동일.
// ptxas 실측(sm_86, (256,2)=128 레지스터 상한): MT=4는 spill 16 B 저장/104 B 적재(그룹) → 기각, MT=2는 0 spill.
// → M=33..64는 MT=2(m32) 커널을 32행씩 2회(가중치 읽기 m16 대비 1/2). smem(MT=2): sa 9,216 + spack 24,832 = 34,048 B.
namespace fq2 {
template<int MT>
union MxFusedSmem {
    struct {
        alignas(16) int sa[2][16 * MT][36];
        alignas(16) u32 spack[2][8 * (8 * 48 + 4)];
    } p;
    struct {
        alignas(16) float ep[16 * MT][128];
        u32 is_last;
    } end;
};

template<int C, int MT>
FQ2_INLINE void mx_fused_body(
    const void* streams, const float* rows, const u32* out_signs,
    const int8_t* a, const float* scales, const int* sums,
    float* y, float* part, u32* counters,
    u32 N, u32 K, u32 M, float unit, u32 rot_out, u32 S, u32 local_bx, u32 global_bx, MxFusedSmem<MT>& sm) {
    if constexpr (C == FQ2_CODE_PLAIN8 || fq2_words(C) % 4 != 0) {
        return;
    } else {
        u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
        u32 s = blockIdx.y, n0 = local_bx * 128;
        u32 nb = K / 128, per = (nb + S - 1) / S, b0 = s * per, b1 = min(nb, b0 + per);
        constexpr float centre = fq2_centre_s8(C);
        constexpr u32 W = fq2_words(C);
        constexpr u32 NQ = 8 * (W / 4);
        constexpr u32 KB_STRIDE = 8 * W + 4;
        const size_t stride_kb = size_t(N >> 4) * W;
        const u32* wbase_cta = static_cast<const u32*>(streams) + size_t(local_bx * 8) * W;

        auto issue_b = [&](u32 b_idx, u32 slot) {
            const uint4* src_kb = reinterpret_cast<const uint4*>(
                wbase_cta + size_t(8 * b_idx + warp) * stride_kb);
            uint4* dst_kb = reinterpret_cast<uint4*>(sm.p.spack[slot] + size_t(warp) * KB_STRIDE);
#pragma unroll
            for (u32 i = lane; i < NQ; i += 32) {
                cp16_cg(dst_kb + i, src_kb + i);
            }
#pragma unroll
            for (u32 i = tid; i < 128u * MT; i += 256) {
                const u32 arow = i >> 3, achunk = i & 7;
                const bool a_valid = arow < M;
                const void* asrc = a_valid
                    ? static_cast<const void*>(a + size_t(arow) * K + size_t(b_idx) * 128 + achunk * 16)
                    : static_cast<const void*>(a);
                cp16_ca_z(reinterpret_cast<uint4*>(sm.p.sa[slot][arow]) + achunk, asrc, a_valid ? 16u : 0u);
            }
            cp_commit();
        };

        float4 v0[MT], v1[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            v0[mt] = make_float4(0, 0, 0, 0);
            v1[mt] = make_float4(0, 0, 0, 0);
        }
        if (b0 < b1) {
            issue_b(b0, 0);
            cp_wait<0>();
            __syncthreads();
        }
#pragma unroll 1
        for (u32 b = b0; b < b1; ++b) {
            u32 slot = (b - b0) & 1;
            if (b + 1 < b1) issue_b(b + 1, slot ^ 1);
            const u32* sp_b = sm.p.spack[slot] + warp * W;
            int4 d0[MT], d1[MT];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                d0[mt] = make_int4(0, 0, 0, 0);
                d1[mt] = make_int4(0, 0, 0, 0);
            }
#pragma unroll
            for (u32 h = 0; h < 2; ++h) {
                u32 kb_local = 4 * h + t;
                const u32* tw = sp_b + kb_local * KB_STRIDE;
                uint4 w0 = tile_row_m16<C>(tw, int(g));
                uint4 w1 = tile_row_m16<C>(tw, int(g + 8));
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const uint4 al = reinterpret_cast<const uint4*>(sm.p.sa[slot][mt * 16 + g])[kb_local];
                    const uint4 ah = reinterpret_cast<const uint4*>(sm.p.sa[slot][mt * 16 + g + 8])[kb_local];
                    mma_act_w(d0[mt], al.x, ah.x, al.y, ah.y, w0.x, w0.y);
                    mma_act_w(d0[mt], al.z, ah.z, al.w, ah.w, w0.z, w0.w);
                    mma_act_w(d1[mt], al.x, ah.x, al.y, ah.y, w1.x, w1.y);
                    mma_act_w(d1[mt], al.z, ah.z, al.w, ah.w, w1.z, w1.w);
                }
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const u32 lo = mt * 16 + g;
                if (lo < M) {
                    u32 idx = lo * nb + b;
                    float sc = scales[idx]; int su = sums[idx];
                    v0[mt].x = accumulate(v0[mt].x, d0[mt].x, sc, centre, su);
                    v0[mt].y = accumulate(v0[mt].y, d0[mt].y, sc, centre, su);
                    v1[mt].x = accumulate(v1[mt].x, d1[mt].x, sc, centre, su);
                    v1[mt].y = accumulate(v1[mt].y, d1[mt].y, sc, centre, su);
                }
                if (lo + 8 < M) {
                    u32 idx = (lo + 8) * nb + b;
                    float sc = scales[idx]; int su = sums[idx];
                    v0[mt].z = accumulate(v0[mt].z, d0[mt].z, sc, centre, su);
                    v0[mt].w = accumulate(v0[mt].w, d0[mt].w, sc, centre, su);
                    v1[mt].z = accumulate(v1[mt].z, d1[mt].z, sc, centre, su);
                    v1[mt].w = accumulate(v1[mt].w, d1[mt].w, sc, centre, su);
                }
            }
            if (b + 1 < b1) {
                cp_wait<0>();
                __syncthreads();
            }
        }

        u32 c_local = warp * 16 + 2 * t;
        u32 col = lane * 4;
        float4 sr = read4(rows + n0 + col);
        sr.x *= unit; sr.y *= unit; sr.z *= unit; sr.w *= unit;

        if (S == 1) {
            __syncthreads();
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const u32 lo = mt * 16 + g;
                if (lo < M) {
                    sm.end.ep[lo][c_local] = v0[mt].x;     sm.end.ep[lo][c_local + 1] = v0[mt].y;
                    sm.end.ep[lo][c_local + 8] = v1[mt].x; sm.end.ep[lo][c_local + 9] = v1[mt].y;
                }
                if (lo + 8 < M) {
                    sm.end.ep[lo + 8][c_local] = v0[mt].z;     sm.end.ep[lo + 8][c_local + 1] = v0[mt].w;
                    sm.end.ep[lo + 8][c_local + 8] = v1[mt].z; sm.end.ep[lo + 8][c_local + 9] = v1[mt].w;
                }
            }
            __syncthreads();
            for (u32 m_row = warp; m_row < M; m_row += 8) {
                float4 acc = read4(sm.end.ep[m_row] + col);
                acc.x *= sr.x; acc.y *= sr.y; acc.z *= sr.z; acc.w *= sr.w;
                if (rot_out == 128) {
                    acc = signs4(fht128(acc), out_signs, n0 + col);
                    acc = make_float4(acc.x * norm128, acc.y * norm128, acc.z * norm128, acc.w * norm128);
                }
                *reinterpret_cast<float4*>(y + size_t(m_row) * N + n0 + col) = acc;
            }
            return;
        }

        // S >= 2: m16_fused와 같은 [S, M, 128] 타일 레이아웃 + 마지막 도착 블록 sp=0..S-1 고정순서 합산.
        float* ws = part + size_t(global_bx) * S * M * 128;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const u32 lo = mt * 16 + g;
            if (lo < M) {
                float* dst0 = ws + (s * M + lo) * 128 + c_local;
                dst0[0] = v0[mt].x; dst0[1] = v0[mt].y; dst0[8] = v1[mt].x; dst0[9] = v1[mt].y;
            }
            if (lo + 8 < M) {
                float* dst1 = ws + (s * M + lo + 8) * 128 + c_local;
                dst1[0] = v0[mt].z; dst1[1] = v0[mt].w; dst1[8] = v1[mt].z; dst1[9] = v1[mt].w;
            }
        }
        __syncthreads();
        if (tid == 0) {
            u32 old;
            asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                : "=r"(old) : "l"(counters + global_bx), "r"(S - 1) : "memory");
            sm.end.is_last = (old == S - 1) ? 1u : 0u;
        }
        __syncthreads();
        if (!sm.end.is_last) return;

        for (u32 m_row = warp; m_row < M; m_row += 8) {
            float4 acc = make_float4(0, 0, 0, 0);
            for (u32 sp = 0; sp < S; ++sp) {
                float4 p = __ldcg(reinterpret_cast<const float4*>(ws + (sp * M + m_row) * 128 + col));
                acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
            }
            acc.x *= sr.x; acc.y *= sr.y; acc.z *= sr.z; acc.w *= sr.w;
            if (rot_out == 128) {
                acc = signs4(fht128(acc), out_signs, n0 + col);
                acc = make_float4(acc.x * norm128, acc.y * norm128, acc.z * norm128, acc.w * norm128);
            }
            *reinterpret_cast<float4*>(y + size_t(m_row) * N + n0 + col) = acc;
        }
    }
}
template<int C> FQ2_INLINE void m32_fused_body(
    const void* st, const float* rw, const u32* os, const int8_t* a, const float* sc, const int* su,
    float* y, float* part, u32* ctr, u32 N, u32 K, u32 M, float unit, u32 rot, u32 S, u32 lbx, u32 gbx,
    MxFusedSmem<2>& sm) {
    mx_fused_body<C, 2>(st, rw, os, a, sc, su, y, part, ctr, N, K, M, unit, rot, S, lbx, gbx, sm);
}
} // namespace fq2

#define FQ2_MX_FUSED_KERNELS(NAME, MT)                                                              \
extern "C" __global__ void __launch_bounds__(256, 2) fitq2_mma_##NAME##_fused_kernel(               \
    const void* streams, const float* rows, const u32* out_signs,                                   \
    const int8_t* a, const float* scales, const int* sums,                                          \
    float* y, float* part, u32* counters,                                                           \
    u32 N, u32 K, u32 M, u32 code_id, float unit, u32 rot_out, u32 S) {                             \
    __shared__ fq2::MxFusedSmem<MT> sm;                                                             \
    FQ2_DISPATCH(code_id, fq2::NAME##_fused_body,                                                   \
        streams, rows, out_signs, a, scales, sums, y, part, counters, N, K, M, unit, rot_out, S,   \
        blockIdx.x, blockIdx.x, sm);                                                                \
}                                                                                                   \
extern "C" __global__ void __launch_bounds__(256, 2) fitq2_mma_##NAME##_fused_group_kernel(         \
    fq2::Fitq2GroupArgs args) {                                                                     \
    __shared__ fq2::MxFusedSmem<MT> sm;                                                             \
    u32 gx = blockIdx.x;                                                                            \
    u32 p = args.count - 1;                                                                         \
    for (u32 i = 0; i + 1 < args.count; ++i) {                                                      \
        if (gx < args.d[i + 1].tile_begin) { p = i; break; }                                        \
    }                                                                                               \
    const fq2::Fitq2GroupDesc& desc = args.d[p];                                                    \
    FQ2_DISPATCH(desc.code_id, fq2::NAME##_fused_body,                                              \
        desc.streams, desc.rows, desc.out_signs, args.a, args.scales, args.sums,                    \
        desc.y, args.part, args.counters, desc.N, args.K, args.M, desc.unit, desc.rot_out, args.S, \
        gx - desc.tile_begin, gx, sm);                                                              \
}
// grid(N/128, S, 1), block(256). M=17..32(호스트가 M=33..64를 32행씩 2회 런치), W%4==0, N%128==0, K%128==0.
FQ2_MX_FUSED_KERNELS(m32, 2)
#undef FQ2_MX_FUSED_KERNELS

// FITQ 2.0 plain8 LM-head 전용 고속 MMA (M=1..16 공용 → AR==Spec 비트 동일).
// 128행 × M(<=16)토큰, W 1회 읽기 + 2단 cp.async(sb 36KiB + sa 4KiB = 40KiB < 48KiB) +
// block-128 A8 스케일(centre=0, sums 불필요) + s_row F32 + scale/softcap + 선택적 block_argmax 1-Pass 융합.
// out==nullptr && bmax_v!=nullptr이면 12.9MB 로짓 쓰기/읽기 왕복 완전 생략.
// grid(N/128, 1, 1), block(256).
extern "C" __global__ void __launch_bounds__(256, 2) fitq2_plain8_lmhead_m16_kernel(
    const uint8_t* __restrict__ u8, const float* __restrict__ s_row,
    const int8_t* __restrict__ a, const float* __restrict__ scales,
    float* __restrict__ out,
    float* __restrict__ bmax_v, int* __restrict__ bmax_i,
    u32 M, u32 N, u32 K, u32 scan_vocab, float logit_scale, float logit_cap) {
    using namespace fq2;
    constexpr u32 B_STRIDE = 144; // 128B + 16B 패딩 (16B 정렬 유지 + 뱅크 분산)
    constexpr u32 A_STRIDE = 144;
    union LmHeadSmem {
        struct {
            alignas(16) uint8_t sb[2][128 * B_STRIDE];
            alignas(16) int8_t sa[2][16 * A_STRIDE];
        } p;
        struct {
            float v[16][8];
            int i[16][8];
        } red;
    };
    __shared__ LmHeadSmem sm;
    auto& sb = sm.p.sb;
    auto& sa = sm.p.sa;

    u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    u32 g = lane >> 2, t = lane & 3;
    u32 n0 = blockIdx.x * 128;
    u32 r_local = warp * 16 + g;
    u32 r0 = n0 + r_local, r1 = r0 + 8;
    u32 nb = K >> 7;
    u32 m = t * 2;
    bool hi = M > 8;

    // B 16B cp.async 좌표: 워프당 16행, 32레인 = 4행그룹 × 8청크(16B) × 4행반복
    u32 b_chunk = lane & 7, b_lrow = lane >> 3;
    u32 brow0 = warp * 16 + b_lrow;
    const uint8_t* bsrc0 = u8 + size_t(n0 + brow0 + 0) * K + (b_chunk << 4);
    const uint8_t* bsrc1 = u8 + size_t(n0 + brow0 + 4) * K + (b_chunk << 4);
    const uint8_t* bsrc2 = u8 + size_t(n0 + brow0 + 8) * K + (b_chunk << 4);
    const uint8_t* bsrc3 = u8 + size_t(n0 + brow0 + 12) * K + (b_chunk << 4);
    u32 bdst_off0 = (brow0 + 0) * B_STRIDE + (b_chunk << 4);
    u32 bdst_off1 = (brow0 + 4) * B_STRIDE + (b_chunk << 4);
    u32 bdst_off2 = (brow0 + 8) * B_STRIDE + (b_chunk << 4);
    u32 bdst_off3 = (brow0 + 12) * B_STRIDE + (b_chunk << 4);

    // A 16B cp.async 좌표: tid < 128이 16토큰 × 8청크(16B) 로드
    u32 arow = tid >> 3, achunk = tid & 7;
    bool a_valid = (tid < 128) && (arow < M);
    u32 a_src_bytes = a_valid ? 16u : 0u;
    u32 adst_off = arow * A_STRIDE + (achunk << 4);

    auto issue_b = [&](u32 b_idx, u32 slot) {
        u32 koff = b_idx << 7;
        cp16_cg(sb[slot] + bdst_off0, bsrc0 + koff);
        cp16_cg(sb[slot] + bdst_off1, bsrc1 + koff);
        cp16_cg(sb[slot] + bdst_off2, bsrc2 + koff);
        cp16_cg(sb[slot] + bdst_off3, bsrc3 + koff);
        if (tid < 128) {
            const void* asrc = a_valid
                ? static_cast<const void*>(a + size_t(arow) * K + koff + (achunk << 4))
                : static_cast<const void*>(a);
            cp16_ca_z(sa[slot] + adst_off, asrc, a_src_bytes);
        }
        cp_commit();
    };

    float4 v0 = make_float4(0, 0, 0, 0), v1 = make_float4(0, 0, 0, 0);
    if (nb > 0) {
        issue_b(0, 0);
        cp_wait<0>();
        __syncthreads();
    }
#pragma unroll 1
    for (u32 b = 0; b < nb; ++b) {
        u32 slot = b & 1;
        if (b + 1 < nb) issue_b(b + 1, slot ^ 1);
        const uint8_t* bp = sb[slot] + (r_local + 8 * (t & 1)) * B_STRIDE;
        const int8_t* ap0 = sa[slot] + g * A_STRIDE;
        const int8_t* ap1 = sa[slot] + (g + 8) * A_STRIDE;
        int4 d0 = make_int4(0, 0, 0, 0), d1 = make_int4(0, 0, 0, 0);
#pragma unroll
        for (u32 j = 0; j < 4; ++j) {
            uint4 w = *reinterpret_cast<const uint4*>(bp + j * 32 + (t >> 1) * 16);
            w.x ^= 0x80808080u; w.y ^= 0x80808080u; w.z ^= 0x80808080u; w.w ^= 0x80808080u;
            exchange<1>(w.x, w.y); exchange<1>(w.z, w.w);
            exchange<2>(w.x, w.z); exchange<2>(w.y, w.w);
            u32 col = (8 * j + t) * 4;
            int x0 = *reinterpret_cast<const int*>(ap0 + col);
            int x1 = *reinterpret_cast<const int*>(ap0 + col + 16);
            mma_raw(d0, w, x0, x1);
            if (hi) {
                int y0 = *reinterpret_cast<const int*>(ap1 + col);
                int y1 = *reinterpret_cast<const int*>(ap1 + col + 16);
                mma_raw(d1, w, y0, y1);
            }
        }
        if (m < M) {
            float sc = scales[size_t(m) * nb + b];
            v0.x = fmaf(sc, float(d0.x), v0.x); v0.z = fmaf(sc, float(d0.z), v0.z);
        }
        if (m + 1 < M) {
            float sc = scales[size_t(m + 1) * nb + b];
            v0.y = fmaf(sc, float(d0.y), v0.y); v0.w = fmaf(sc, float(d0.w), v0.w);
        }
        if (m + 8 < M) {
            float sc = scales[size_t(m + 8) * nb + b];
            v1.x = fmaf(sc, float(d1.x), v1.x); v1.z = fmaf(sc, float(d1.z), v1.z);
        }
        if (m + 9 < M) {
            float sc = scales[size_t(m + 9) * nb + b];
            v1.y = fmaf(sc, float(d1.y), v1.y); v1.w = fmaf(sc, float(d1.w), v1.w);
        }
        if (b + 1 < nb) {
            cp_wait<0>();
            __syncthreads();
        }
    }

    float s0 = s_row[r0], s1 = s_row[r1];
    auto finalize = [&](float v, float sr) -> float {
        float y = v * sr;
        if (logit_cap > 0.0f) y = logit_cap * tanhf((y * logit_scale) / logit_cap);
        else y *= logit_scale;
        return y;
    };
    float y00 = (m < M) ? finalize(v0.x, s0) : -INFINITY;
    float y01 = (m < M) ? finalize(v0.z, s1) : -INFINITY;
    float y10 = (m + 1 < M) ? finalize(v0.y, s0) : -INFINITY;
    float y11 = (m + 1 < M) ? finalize(v0.w, s1) : -INFINITY;
    float y20 = (m + 8 < M) ? finalize(v1.x, s0) : -INFINITY;
    float y21 = (m + 8 < M) ? finalize(v1.z, s1) : -INFINITY;
    float y30 = (m + 9 < M) ? finalize(v1.y, s0) : -INFINITY;
    float y31 = (m + 9 < M) ? finalize(v1.w, s1) : -INFINITY;
    if (out != nullptr) {
        if (m < M) { out[size_t(m) * N + r0] = y00; out[size_t(m) * N + r1] = y01; }
        if (m + 1 < M) { out[size_t(m + 1) * N + r0] = y10; out[size_t(m + 1) * N + r1] = y11; }
        if (m + 8 < M) { out[size_t(m + 8) * N + r0] = y20; out[size_t(m + 8) * N + r1] = y21; }
        if (m + 9 < M) { out[size_t(m + 9) * N + r0] = y30; out[size_t(m + 9) * N + r1] = y31; }
    }
    if (bmax_v != nullptr) {
        __syncthreads(); // sb/sa 수명 종료 후 union red 안전 사용
        auto reduce_tok = [&](u32 tok, float a0, float a1) {
            // 모든 32레인이 __shfl_xor_sync(0xffffffffu)에 수렴해야 한다(t=lane&3별로 tok이 달라 조기 return 시 SM86 데드락).
            // off=16,8,4는 g(bits 2..4)만 교환해 동일 t(동일 tok) 8레인끼리만 리덕션한다.
            float bv = (tok < M && r0 < scan_vocab) ? a0 : -INFINITY;
            int bi = (tok < M && r0 < scan_vocab) ? int(r0) : 0x7fffffff;
            if (tok < M && r1 < scan_vocab && (a1 > bv || (a1 == bv && int(r1) < bi))) { bv = a1; bi = int(r1); }
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (g == 0 && tok < M) { sm.red.v[tok][warp] = bv; sm.red.i[tok][warp] = bi; }
        };
        reduce_tok(m, y00, y01);
        reduce_tok(m + 1, y10, y11);
        reduce_tok(m + 8, y20, y21);
        reduce_tok(m + 9, y30, y31);
        __syncthreads();
        if (tid < M) {
            float bv = sm.red.v[tid][0];
            int bi = sm.red.i[tid][0];
            #pragma unroll
            for (u32 w = 1; w < 8; ++w) {
                float ov = sm.red.v[tid][w];
                int oi = sm.red.i[tid][w];
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            size_t idx = size_t(tid) * gridDim.x + blockIdx.x;
            bmax_v[idx] = bv;
            bmax_i[idx] = bi;
        }
    }
}


// 16바이트 단위 XOR 배치로 ldmatrix가 읽는 여덟 행의 뱅크를 분산한다.
namespace fq2 {
FQ2_INLINE u32 panel(u32 r, u32 k) { return r*8 + ((r&7)^k); }

FQ2_INLINE uint4 matrix4(const uint4* p, u32 row, u32 col) {
    u32 lane = threadIdx.x & 31;
    u32 addr = __cvta_generic_to_shared(p+panel(row+(lane&15),col+(lane>>4)));
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(addr));
    return v;
}

// 128 출력 × 64 토큰. 전문가 가중치는 64경로에서 한 번만 풀고,
// 일반 선형은 앞서 한 번 풀어 둔 행 우선 INT8을 사용한다.
template<bool Grouped>
FQ2_INLINE void prefill(const void* weights, const float* rows, const u32* signs,
                         const int8_t* a, const float* scales, const int* sums,
                         float* y, u32 N, u32 K, u32 M, u32 code, float unit,
                         u32 rot, const u32* slots, u32 shift) {
    __shared__ uint4 buf[2048];
    __shared__ float scale[64], offset[64];
    u32 tid = threadIdx.x, lane = tid&31, warp = tid/32;
    u32 n0 = blockIdx.x*128, m0 = Grouped ? 0 : blockIdx.y*64;
    u32 nr = (warp%4)*32, mr = (warp/4)*32;
    u32 B = K/128;
    u32 token = tid/8, kb = tid%8;
    u32 x0 = Grouped ? (token<M ? slots[token]>>shift : 0) : min(m0+token,M-1);
    u32 x1 = Grouped ? (token+32<M ? slots[token+32]>>shift : 0) : min(m0+token+32,M-1);
    u32 xs = Grouped ? (tid<M ? slots[tid]>>shift : 0) : min(m0+tid,M-1);
    float4 v[2][4] = {};
    float centre = fq2_centre_s8(code);
    for (u32 b=0; b<B; ++b) {
        if (tid<64) {
            scale[tid] = scales[xs*B+b];
            offset[tid] = centre*float(sums[xs*B+b]);
        }
        const uint4* ax = reinterpret_cast<const uint4*>(a)+8*b+kb;
        buf[1024+panel(token,kb)] = ax[x0*8*B];
        buf[1024+panel(token+32,kb)] = ax[x1*8*B];
#pragma unroll 1
        for (u32 l=0; l<4; ++l) {
            if (Grouped) {
                u32 r = tid%128, k = tid/128+2*l;
                buf[panel(r,k)] = load_row(weights,N,K,n0+r,b*8+k,code);
            } else {
                u32 r = token+32*l;
                buf[panel(r,kb)] = static_cast<const uint4*>(weights)[((n0+r)*B+b)*8+kb];
            }
        }
        __syncthreads();
        int4 d[2][4] = {};
#pragma unroll
        for (int k=0; k<8; k+=2) {
            uint4 w[2] = {matrix4(buf,nr,k),matrix4(buf,nr+16,k)};
#pragma unroll
            for (int j=0; j<4; j+=2) {
                uint4 x = matrix4(buf+1024,mr+8*j,k);
#pragma unroll
                for (int i=0; i<2; ++i) {
                    uint4 p = w[i];
                    int4& h = d[i][j];
                    int4& q = d[i][j+1];
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(h.x),"+r"(h.y),"+r"(h.z),"+r"(h.w)
                        : "r"(p.x),"r"(p.y),"r"(p.z),"r"(p.w),"r"(x.x),"r"(x.z));
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(q.x),"+r"(q.y),"+r"(q.z),"+r"(q.w)
                        : "r"(p.x),"r"(p.y),"r"(p.z),"r"(p.w),"r"(x.y),"r"(x.w));
                }
            }
        }
#pragma unroll
        for (int j=0; j<4; ++j) {
            u32 h = mr+j*8+(lane%4)*2;
#pragma unroll
            for (int i=0; i<2; ++i) {
                int4 p = d[i][j];
                float4& z = v[i][j];
                z.x = fmaf(scale[h],float(p.x)-offset[h],z.x);
                z.y = fmaf(scale[h+1],float(p.y)-offset[h+1],z.y);
                z.z = fmaf(scale[h],float(p.z)-offset[h],z.z);
                z.w = fmaf(scale[h+1],float(p.w)-offset[h+1],z.w);
            }
        }
        __syncthreads();
    }
    float* tile = reinterpret_cast<float*>(buf);
#pragma unroll
    for (int i=0; i<2; ++i) {
        u32 n = nr+i*16+lane/4;
        float s0 = rows[n0+n]*unit, s1 = rows[n0+n+8]*unit;
#pragma unroll
        for (int j=0; j<4; ++j) {
            u32 m = mr+8*j+(lane%4)*2;
            u32 off = panel(m,n/16)*16 + (n&15);
            u32 next = panel(m+1,n/16)*16 + (n&15);
            float4 z = v[i][j];
            tile[off] = z.x*s0; tile[next] = z.y*s0;
            tile[off+8] = z.z*s1; tile[next+8] = z.w*s1;
        }
    }
    __syncthreads();
    for (u32 i=warp; i<64 && m0+i<M; i+=8) {
        u32 out = Grouped ? slots[i] : m0+i;
        u32 col = lane*4;
        float4 z = read4(tile+panel(i,col/16)*16+(col&15));
        if (rot==128) {
            z = signs4(fht128(z),signs,n0+col);
            z = make_float4(z.x*norm128,z.y*norm128,z.z*norm128,z.w*norm128);
        }
        *reinterpret_cast<float4*>(y+size_t(out)*N+n0+col) = z;
    }
}
} // namespace fq2

extern "C" __global__ void __launch_bounds__(256) fitq2_q4_prefill_kernel(
    const int8_t* w, const float* rows, const u32* signs, const int8_t* a,
    const float* scales, const int* sums, float* y, u32 N, u32 K, u32 M,
    u32 code, float unit, u32 rot) {
    fq2::prefill<false>(w,rows,signs,a,scales,sums,y,N,K,M,code,unit,rot,nullptr,0);
}

// 기존 pf_moe_plan의 64슬롯 묶음마다 하나의 CTA가 128개 출력을 담당한다.
extern "C" __global__ void __launch_bounds__(256, 1) fitq2_q4_grouped_kernel(
    const uint64_t* table, const int4* wl, const int* count, const u32* sorted,
    const int8_t* a, const float* scales, const int* sums, float* y, u32 N, u32 K, u32 route) {
    if (blockIdx.y >= *count) return;
    int4 work = wl[blockIdx.y];
    u32 e = work.x;
    const u32* codes = reinterpret_cast<const u32*>(table+4*256);
    const float* units = reinterpret_cast<const float*>(codes+256);
    fq2::prefill<true>(reinterpret_cast<const void*>(table[e]),reinterpret_cast<const float*>(table[256+e]),
                reinterpret_cast<const u32*>(table[512+e]),a,scales,sums,y,N,K,work.z,
                codes[e],units[e],route ? 0 : 128,sorted+work.y,route ? 0 : 3);
}

// Qwen4: gate/up은 이미 역회전됨. down 부호는 토큰별 전문가 ID로 조회한다.
// 공유 전문가(ids=null)는 별도 gate/up 행렬에서 읽고 FP32로 출력한다.
extern "C" __global__ void fitq2_q4_swiglu_kernel(
    const float* gate, const float* up, const u32* ids, const uint64_t* signs,
    float* hidden, int8_t* a, float* scales, int* sums) {
    using namespace fq2;
    u32 i = 128*blockIdx.x + 4*threadIdx.x;
    size_t p = size_t(blockIdx.y)*512+i;
    auto g = read4(gate+(ids ? size_t(blockIdx.y)*1024+i : p));
    auto u = read4(ids ? gate+size_t(blockIdx.y)*1024+i+512 : up+p);
    float4 v = make_float4(g.x/(1+expf(-g.x))*u.x,g.y/(1+expf(-g.y))*u.y,
                           g.z/(1+expf(-g.z))*u.z,g.w/(1+expf(-g.w))*u.w);
    if (!ids) { *reinterpret_cast<float4*>(hidden+p) = v; return; }
    auto bits = reinterpret_cast<const u32*>(signs[ids[blockIdx.y]]);
    quant128(fht128(signs4(v,bits,i)),norm128,a,scales,sums,p);
}

// 비전: 언팩된 fq6을 원본 기저 FP16으로 복원한다. FC2의 K=4304도 H16으로 손실 없이 처리.
extern "C" __global__ void fitq2_q4_vision_f16_kernel(
    const int8_t* q, const float* rows, const u32* signs, half* out,
    u32 K, u32 rot, float unit) {
    using namespace fq2;
    u32 i = blockIdx.x*128 + 4*threadIdx.x;
    size_t p = size_t(blockIdx.y)*K+i;
    float4 v = make_float4(0,0,0,0);
    if (i < K) v = make_float4(q[p]+8.f,q[p+1]+8.f,q[p+2]+8.f,q[p+3]+8.f);
    if (rot == 128) v = fht128(v);
    else {
        butterfly(v.x,v.y); butterfly(v.z,v.w);
        butterfly(v.x,v.z); butterfly(v.y,v.w);
        for (int d=1; d<=2; d*=2) {
            v.x=step(v.x,d); v.y=step(v.y,d); v.z=step(v.z,d); v.w=step(v.w,d);
        }
    }
    if (i < K) {
        v = signs4(v,signs,i);
        float s = rows[blockIdx.y]*unit*(rot==128 ? norm128 : .25f);
        out[p]=__float2half(v.x*s); out[p+1]=__float2half(v.y*s);
        out[p+2]=__float2half(v.z*s); out[p+3]=__float2half(v.w*s);
    }
}

// HC down은 N=256, K=8192 plain8. 256스레드가 각 2개 uint4(32 B)를 읽어 2× MLP·높은 점유율 달성.
template<int M>
FQ2_INLINE void hc_down(const uint4* w, const float* rows, const int4* a,
                       const float* sc, float* y, float unit) {
    using namespace fq2;
    __shared__ int part[M][64];
    u32 t = threadIdx.x, n = blockIdx.x;
    uint4 p0 = w[n*512 + t];
    uint4 p1 = w[n*512 + t + 256];
    constexpr u32 flip = 0x80808080u;
    int q0x = int(p0.x^flip), q0y = int(p0.y^flip), q0z = int(p0.z^flip), q0w = int(p0.w^flip);
    int q1x = int(p1.x^flip), q1y = int(p1.y^flip), q1z = int(p1.z^flip), q1w = int(p1.w^flip);
#pragma unroll
    for (int m=0; m<M; ++m) {
        int4 x0 = a[m*512 + t];
        int4 x1 = a[m*512 + t + 256];
        int d0 = __dp4a(q0x,x0.x,0); d0 = __dp4a(q0y,x0.y,d0);
        d0 = __dp4a(q0z,x0.z,d0);    d0 = __dp4a(q0w,x0.w,d0);
        int d1 = __dp4a(q1x,x1.x,0); d1 = __dp4a(q1y,x1.y,d1);
        d1 = __dp4a(q1z,x1.z,d1);    d1 = __dp4a(q1w,x1.w,d1);
#pragma unroll
        for (int j=4; j; j>>=1) {
            d0 += __shfl_down_sync(full,d0,j,8);
            d1 += __shfl_down_sync(full,d1,j,8);
        }
        if (!(t&7)) {
            part[m][t/8] = d0;
            part[m][t/8 + 32] = d1;
        }
    }
    __syncthreads();
    if (t < M) {
        float v = 0;
#pragma unroll 4
        for (int b=0; b<64; ++b) v = fmaf(sc[t*64+b],float(part[t][b]),v);
        y[t*256+n] = v*(rows[n]*unit);
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) fitq2_q4_hc_down_kernel(
    const uint4* w, const float* rows, const int4* a, const float* sc, float* y, float unit, u32 M) {
    if (M == 1) hc_down<1>(w,rows,a,sc,y,unit);
    else if (M == 8) hc_down<8>(w,rows,a,sc,y,unit);
    else {
        using namespace fq2;
        __shared__ int part[8][64];
        u32 t = threadIdx.x, n = blockIdx.x;
        uint4 p0 = w[n*512 + t];
        uint4 p1 = w[n*512 + t + 256];
        constexpr u32 flip = 0x80808080u;
        int q0x = int(p0.x^flip), q0y = int(p0.y^flip), q0z = int(p0.z^flip), q0w = int(p0.w^flip);
        int q1x = int(p1.x^flip), q1y = int(p1.y^flip), q1z = int(p1.z^flip), q1w = int(p1.w^flip);
        for (u32 m=0; m<M; ++m) {
            int4 x0 = a[m*512 + t];
            int4 x1 = a[m*512 + t + 256];
            int d0 = __dp4a(q0x,x0.x,0); d0 = __dp4a(q0y,x0.y,d0);
            d0 = __dp4a(q0z,x0.z,d0);    d0 = __dp4a(q0w,x0.w,d0);
            int d1 = __dp4a(q1x,x1.x,0); d1 = __dp4a(q1y,x1.y,d1);
            d1 = __dp4a(q1z,x1.z,d1);    d1 = __dp4a(q1w,x1.w,d1);
#pragma unroll
            for (int j=4; j; j>>=1) {
                d0 += __shfl_down_sync(full,d0,j,8);
                d1 += __shfl_down_sync(full,d1,j,8);
            }
            if (!(t&7)) {
                part[m][t/8] = d0;
                part[m][t/8 + 32] = d1;
            }
        }
        __syncthreads();
        if (t < M) {
            float v = 0;
#pragma unroll 4
            for (int b=0; b<64; ++b) v = fmaf(sc[t*64+b],float(part[t][b]),v);
            y[t*256+n] = v*(rows[n]*unit);
        }
    }
}

// HC-1 융합: [지연 combine] + 스트림별 RMSNorm + hc.down용 RHT128+A8 양자화.
// grid = (4, M, 1), block = 256 (8워프). SMEM 32 B만 사용, 4× SM 가동 + quant 80회 제거.
extern "C" __global__ void __launch_bounds__(256, 4) fitq2_hc_norm_quant_kernel(
    float* __restrict__ res, const float* __restrict__ pend_blk, const float* __restrict__ pend_inj,
    const u32* __restrict__ pend_osign, const uint16_t* __restrict__ hc_norm,
    const u32* __restrict__ dn_sign, float* __restrict__ xn_out,
    int8_t* __restrict__ a_dn, float* __restrict__ sc_dn, int* __restrict__ sum_dn) {
    using namespace fq2;
    __shared__ float red[8];
    u32 s = blockIdx.x, r = blockIdx.y;
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    u32 soff = s * 2048;
    u32 p0 = warp * 256 + lane * 4;
    u32 p1 = p0 + 128;
    float* res_s = res + size_t(r) * 8192 + soff;
    float* xn_s = xn_out + size_t(r) * 8192 + soff;
    float4 x0 = read4(res_s + p0);
    float4 x1 = read4(res_s + p1);
    if (pend_blk != nullptr) {
        const float* pb = pend_blk + size_t(r) * 2048;
        float4 b0 = read4(pb + p0);
        float4 b1 = read4(pb + p1);
        if (pend_osign != nullptr) {
            b0 = signs4(fht128(b0), pend_osign, p0);
            b0.x *= norm128; b0.y *= norm128; b0.z *= norm128; b0.w *= norm128;
            b1 = signs4(fht128(b1), pend_osign, p1);
            b1.x *= norm128; b1.y *= norm128; b1.z *= norm128; b1.w *= norm128;
        }
        float w = 2.0f / (1.0f + expf(-(pend_inj[r * 4 + s] * 0.25f)));
        x0.x += b0.x * w; x0.y += b0.y * w; x0.z += b0.z * w; x0.w += b0.w * w;
        x1.x += b1.x * w; x1.y += b1.y * w; x1.z += b1.z * w; x1.w += b1.w * w;
        *reinterpret_cast<float4*>(res_s + p0) = x0;
        *reinterpret_cast<float4*>(res_s + p1) = x1;
    }
    float ss = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x0.z, x0.z, x0.w * x0.w)));
    ss = fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, fmaf(x1.z, x1.z, fmaf(x1.w, x1.w, ss))));
#pragma unroll
    for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(full, ss, d);
    if (!lane) red[warp] = ss;
    __syncthreads();
    float gs = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    float inv = 1.0f / sqrtf(gs / 2048.0f + 1e-6f);
    auto ld_bf4 = [](const uint16_t* p) -> float4 {
        uint2 u = *reinterpret_cast<const uint2*>(p);
        return make_float4(
            __uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u),
            __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u));
    };
    float4 g0 = ld_bf4(hc_norm + soff + p0);
    float4 g1 = ld_bf4(hc_norm + soff + p1);
    x0.x = x0.x * inv * (1.0f + g0.x); x0.y = x0.y * inv * (1.0f + g0.y);
    x0.z = x0.z * inv * (1.0f + g0.z); x0.w = x0.w * inv * (1.0f + g0.w);
    x1.x = x1.x * inv * (1.0f + g1.x); x1.y = x1.y * inv * (1.0f + g1.y);
    x1.z = x1.z * inv * (1.0f + g1.z); x1.w = x1.w * inv * (1.0f + g1.w);
    *reinterpret_cast<float4*>(xn_s + p0) = x0;
    *reinterpret_cast<float4*>(xn_s + p1) = x1;
    size_t row_off = size_t(r) * 8192 + soff;
    quant128(fht128(signs4(x0, dn_sign, soff + p0)), norm128, a_dn, sc_dn, sum_dn, row_off + p0);
    quant128(fht128(signs4(x1, dn_sign, soff + p1)), norm128, a_dn, sc_dn, sum_dn, row_off + p1);
}

// HC-2b: lo_rot(256) 역-FHT128 + SiLU(/4) + hc.up용 RHT128+A8 양자화(워프 1개 = 128열 구간 1개).
FQ2_INLINE void hc_mid_quant128(
    const float* __restrict__ lo_rot, const u32* __restrict__ dn_osign, const u32* __restrict__ up_sign,
    int8_t* a_up, float* sc_up, int* sum_up, u32 r, u32 half, u32 lane) {
    using namespace fq2;
    u32 col = half * 128 + lane * 4;
    size_t off = size_t(r) * 256 + col;
    float4 v = signs4(fht128(read4(lo_rot + off)), dn_osign, col);
    v.x *= norm128 * 0.25f; v.y *= norm128 * 0.25f; v.z *= norm128 * 0.25f; v.w *= norm128 * 0.25f;
    v.x = v.x / (1.0f + expf(-v.x));
    v.y = v.y / (1.0f + expf(-v.y));
    v.z = v.z / (1.0f + expf(-v.z));
    v.w = v.w / (1.0f + expf(-v.w));
    quant128(fht128(signs4(v, up_sign, col)), norm128, a_up, sc_up, sum_up, off);
}

// HC-3: [mid 양자화를 CTA마다 SMEM에서 직접 계산] + hc.up(plain8 [8192,256]) + 역-FHT128 + sigmoid*xn 4스트림 평균
// + tap + 후속 blk_in A8 양자화 융합. 스트림 분할 판(Phase 2B): grid(16, 4) = (128열 구간 c, 스트림 s), block 256(8워프 = 16행 타일 8개).
// 기존 판(16 CTA)은 CTA마다 W 128 KB를 mid 양자화 뒤에야 읽기 시작했다. 여기서는 스트림 s의 128행(32 KB)과 xn을
// mid 계산 전에 레지스터로 선행 로드하고, 행·토큰별 MMA·누산·역-FHT·sigmoid·xn 곱을 기존과 같은 연산으로 마친 뒤
// 스크래치 ws[c][s][m][128]에 둔다. 열 구간 c의 CTA 4개 중 마지막 도착 CTA가 ((g0+g1)+g2)+g3 평균·tap·다음 blk_in A8을
// 기록한다(이전 16 CTA 판과 같은 합산 순서·비트 동일). cnt[16]은 inc 랩으로 런치마다 0으로 돌아온다.
extern "C" __global__ void __launch_bounds__(256) fitq2_hc_up_mix4_kernel(
    const uint4* __restrict__ wup, const float* __restrict__ s_up, const u32* __restrict__ up_osign,
    const float* __restrict__ lo_rot, const u32* __restrict__ dn_osign, const u32* __restrict__ up_sign,
    const float* __restrict__ xn, float* __restrict__ blk_in, float* __restrict__ tap,
    const u32* __restrict__ rot_sign, int8_t* __restrict__ a_out, float* __restrict__ sc_out,
    int* __restrict__ sum_out, float unit, u32 M, float* __restrict__ ws, u32* __restrict__ cnt) {
    using namespace fq2;
    __shared__ int8_t sa[8 * 256];
    __shared__ float ssc[8 * 2];
    __shared__ int ssum[8 * 2];
    __shared__ float gate[8][128];
    __shared__ u32 last;
    const u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const u32 c = blockIdx.x, s = blockIdx.y, c128 = c * 128, m = 2 * t;
    constexpr u32 flip = 0x80808080u;
    // 1) W(16행 타일 warp, K 256) 8 uint4 + 행 스케일 + xn을 선행 로드.
    const u32 rl = warp * 16 + g, r = s * 2048 + c128 + rl, rw = r + 8 * (t & 1);
    uint4 w[2][4];
#pragma unroll
    for (u32 b = 0; b < 2; ++b)
#pragma unroll
        for (u32 j = 0; j < 4; ++j) w[b][j] = __ldg(wup + size_t(rw) * 16 + ((b * 128 + 32 * j) >> 4) + (t >> 1));
    const float rs0 = s_up[r] * unit, rs1 = s_up[r + 8] * unit;
    const u32 gi = s * 2048 + c128 + lane * 4;
    float4 xv = make_float4(0, 0, 0, 0);
    if (warp < M) xv = __ldg(reinterpret_cast<const float4*>(xn + size_t(warp) * 8192 + gi));
    // 2) mid 양자화(기존과 같은 연산). 쌍 p = 행*2 + 절반, M 이상 행은 0.
    for (u32 p = warp; p < 16; p += 8) {
        if ((p >> 1) < M) {
            hc_mid_quant128(lo_rot, dn_osign, up_sign, sa, ssc, ssum, p >> 1, p & 1, lane);
        } else {
            reinterpret_cast<int*>(sa)[p * 32 + lane] = 0;
            if (!lane) ssc[p] = 0.f;
        }
    }
    __syncthreads();
    // 3) hc.up MMA: 행 r(+8)·토큰 m(+1), 블록 b=0,1 순차 누산(기존과 같은 순서).
    float4 v = make_float4(0, 0, 0, 0);
#pragma unroll
    for (u32 b = 0; b < 2; ++b) {
        int4 d = make_int4(0, 0, 0, 0);
#pragma unroll
        for (u32 j = 0; j < 4; ++j) {
            const u32 k = b * 128 + 32 * j;
            uint4 x = w[b][j];
            x.x ^= flip; x.y ^= flip; x.z ^= flip; x.w ^= flip;
            const int a0 = *reinterpret_cast<const int*>(sa + g * 256 + k + 4 * t);
            const int a1 = *reinterpret_cast<const int*>(sa + g * 256 + k + 4 * t + 16);
            mma(d, x, a0, a1);
        }
        const float sc0 = ssc[m * 2 + b], sc1 = ssc[(m + 1) * 2 + b];
        v.x = fmaf(sc0, float(d.x), v.x);
        v.z = fmaf(sc0, float(d.z), v.z);
        v.y = fmaf(sc1, float(d.y), v.y);
        v.w = fmaf(sc1, float(d.w), v.w);
    }
    if (m < M) { gate[m][rl] = v.x * rs0; gate[m][rl + 8] = v.z * rs1; }
    if (m + 1 < M) { gate[m + 1][rl] = v.y * rs0; gate[m + 1][rl + 8] = v.w * rs1; }
    __syncthreads();
    // 4) 토큰 warp: 역-FHT128·부호·sigmoid·xn → 스크래치.
    float* wsc = ws + (size_t(c) * 4 + s) * 8 * 128;
    if (warp < M) {
        float4 u = signs4(fht128(read4(&gate[warp][lane * 4])), up_osign, gi);
        u.x *= norm128; u.y *= norm128; u.z *= norm128; u.w *= norm128;
        const float4 o = make_float4(xv.x / (1.0f + expf(-u.x)), xv.y / (1.0f + expf(-u.y)),
                                     xv.z / (1.0f + expf(-u.z)), xv.w / (1.0f + expf(-u.w)));
        __stcg(reinterpret_cast<float4*>(wsc + warp * 128 + lane * 4), o);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        u32 old;
        asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], 3;" : "=r"(old) : "l"(cnt + c) : "memory");
        last = old == 3;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    // 5) 마지막 CTA: 4스트림 평균(기존 순서) + blk_in·tap·다음 A8.
    if (warp < M) {
        const float* base = ws + size_t(c) * 4 * 8 * 128 + warp * 128 + lane * 4;
        const float4 g0 = __ldcg(reinterpret_cast<const float4*>(base));
        const float4 g1 = __ldcg(reinterpret_cast<const float4*>(base + 1 * 8 * 128));
        const float4 g2 = __ldcg(reinterpret_cast<const float4*>(base + 2 * 8 * 128));
        const float4 g3 = __ldcg(reinterpret_cast<const float4*>(base + 3 * 8 * 128));
        const u32 col = c128 + lane * 4;
        const float4 out = make_float4(((g0.x + g1.x) + g2.x + g3.x) * 0.25f, ((g0.y + g1.y) + g2.y + g3.y) * 0.25f,
                                       ((g0.z + g1.z) + g2.z + g3.z) * 0.25f, ((g0.w + g1.w) + g2.w + g3.w) * 0.25f);
        *reinterpret_cast<float4*>(blk_in + size_t(warp) * 2048 + col) = out;
        if (tap != nullptr) *reinterpret_cast<float4*>(tap + size_t(warp) * 10240 + col) = out;
        if (a_out != nullptr) {
            quant128(fht128(signs4(out, rot_sign, col)), norm128, a_out, sc_out, sum_out, size_t(warp) * 2048 + col);
        }
    }
}

// 공유 전문가 SwiGLU + 역회전(gate/up) + down 입력 RHT128+A8 양자화 1커널 융합 (120회 런치 제거).
// grid = (4, M, 1), block = 32.
extern "C" __global__ void __launch_bounds__(32, 16) fitq2_q4_shared_swiglu_quant_kernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    const u32* __restrict__ g_osign, const u32* __restrict__ u_osign, const u32* __restrict__ d_isign,
    int8_t* __restrict__ a, float* __restrict__ scales, int* __restrict__ sums) {
    using namespace fq2;
    u32 i = 128 * blockIdx.x + 4 * threadIdx.x;
    size_t p = size_t(blockIdx.y) * 512 + i;
    float4 g = read4(gate + p);
    float4 u = read4(up + p);
    if (g_osign != nullptr) {
        g = signs4(fht128(g), g_osign, i);
        g.x *= norm128; g.y *= norm128; g.z *= norm128; g.w *= norm128;
    }
    if (u_osign != nullptr) {
        u = signs4(fht128(u), u_osign, i);
        u.x *= norm128; u.y *= norm128; u.z *= norm128; u.w *= norm128;
    }
    float4 v = make_float4(
        g.x / (1.0f + expf(-g.x)) * u.x, g.y / (1.0f + expf(-g.y)) * u.y,
        g.z / (1.0f + expf(-g.z)) * u.z, g.w / (1.0f + expf(-g.w)) * u.w);
    quant128(fht128(signs4(v, d_isign, i)), norm128, a, scales, sums, p);
}

extern "C" __global__ void fitq2_q4_inverse_kernel(float* y, const u32* signs, u32 N) {
    u32 start = blockIdx.x*128;
    y += size_t(blockIdx.y)*N;
    fq2::inverse(y+start,y,signs,start);
}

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

// ───────────── Qwen4 디코드 Dense(M=1..8) 워프 스트리밍 커널 (Phase 2A) ─────────────
// 행·토큰별 FP 누산 순서를 이전 b64/small/(mma_s8+inverse)와 같게 둬 출력이 비트 동일하다.
//  nsl=4: K를 4개 블록 슬라이스로 나눠 슬라이스 안 순차 누산 후 ((s0+s1)+s2)+s3 (b64),
//  nsl=1: 블록 0..B-1 순차 누산 (small·mma_s8). 블록 안 정수 내적은 순서와 무관하게 정확하다.
// 같은 A8 입력·코드·K를 쓰는 투영 1~4개를 1런치로 묶는다(qkv+z, q+k+v+idx, gate+up, PLE key+value).
// 코드별 커널이라 런타임 코드 분기가 없다. 스트리밍은 kb마다 CTA의 연속 타일 구간을 워프들이 나눠 복사해
// DRAM에 연속 구간으로 보이게 하고(워프별 176 B 조각 대비 행 버퍼 효율), 블록당 배리어는 1회다.
// CTA 크기: rot=128(CTA 안 128행 역회전)은 8워프(stream), 그 밖의 대형 N은 2워프(stream2, SM 부하 균형).
namespace fq2 {
struct Q4dDesc {
    const void* w;
    const float* rows;
    const u32* osign;
    float* y;
    u32 n, cta_begin, rot, nsl;
    float unit;
    u32 pad;
};
struct Q4dArgs {
    const int8_t* a;
    const float* scales;
    const int* sums;
    u32 k, m, count, pad;
    Q4dDesc d[4];
};

template<int C> struct Q4d {
    static constexpr bool P8 = C == FQ2_CODE_PLAIN8;
    static constexpr u32 W = P8 ? 64 : fq2_words(C);      // 16×16 타일 u32 수(plain8: 16행 × 16 B)
    static constexpr u32 STAGE = 8 * W;                    // 워프 16행 × 128 K 블록의 u32 수(분할 커널 단)
    static constexpr u32 CH = P8 || W % 4 == 0 ? 4 : 2;    // cp.async 단위(u32): 16 B, 아니면 8 B
};

// 스트리밍 단 배치: CTA = WPC개 16행 타일. kb 한 줄 = WPC타일 연속(+4 u32 뱅크 패딩), 단 = 128 K 블록.
template<int C, int WPC> struct Q4dS {
    using G = Q4d<C>;
    static constexpr u32 KBS = WPC * G::W + 4;
    static constexpr u32 CSTAGE = G::P8 ? WPC * G::STAGE : 8 * KBS;
    static constexpr u32 NST = 3;                          // 단 수(실측 최적, CTA 48 KiB 이내)
};

FQ2_INLINE void cp8_ca(void* dst, const void* src) {
    u32 d = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(d), "l"(src));
}

// 블록 b(kb 8b..8b+7)의 16행 타일 rt를 워프 전용 단으로 비동기 복사한다.
// plain8은 행 r의 16 B 청크 c를 (r, c ^ 4(r&1))에 둬 LDS.128 읽기 뱅크 충돌을 없앤다.
template<int C>
FQ2_INLINE void q4d_issue(const void* w, u32 n, u32 k, u32 rt, u32 b, u32* dst) {
    using G = Q4d<C>;
    u32 lane = threadIdx.x & 31;
    if constexpr (G::P8) {
        const char* src = static_cast<const char*>(w) + size_t(rt) * 16 * k + size_t(b) * 128;
#pragma unroll
        for (u32 i = lane; i < 128; i += 32) {
            u32 r = i >> 3, c = i & 7;
            cp16_cg(dst + (r * 8 + (c ^ ((r & 1) << 2))) * 4, src + size_t(r) * k + c * 16);
        }
    } else {
        constexpr u32 Q = G::W / G::CH;
        const u32* src = static_cast<const u32*>(w) + (size_t(8 * b) * (n >> 4) + rt) * G::W;
        const size_t kbs = size_t(n >> 4) * G::W;
#pragma unroll
        for (u32 i = lane; i < 8 * Q; i += 32) {
            u32 kb = i / Q, c = i - kb * Q;
            if constexpr (G::CH == 4) cp16_cg(dst + kb * G::W + c * 4, src + kb * kbs + c * 4);
            else cp8_ca(dst + kb * G::W + c * 2, src + kb * kbs + c * 2);
        }
    }
    cp_commit();
}

// 스트리밍 단: 워프 w가 kb 8b+w, 8b+w+WPC, …의 WPC타일 연속 구간을 복사한다. plain8은 워프 자기 16행.
template<int C, int WPC>
FQ2_INLINE void q4d_issue_cta(const void* w, u32 n, u32 k, u32 cta, u32 b, u32* stage) {
    using G = Q4d<C>;
    using L = Q4dS<C, WPC>;
    const u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if constexpr (G::P8) {
        q4d_issue<C>(w, n, k, cta * WPC + warp, b, stage + warp * G::STAGE);
    } else {
        constexpr u32 Q = WPC * G::W / G::CH;  // kb 한 줄의 청크 수
#pragma unroll
        for (u32 kb = warp; kb < 8; kb += WPC) {
            const u32* src = static_cast<const u32*>(w) + (size_t(8 * b + kb) * (n >> 4) + cta * WPC) * G::W;
            u32* dst = stage + kb * L::KBS;
#pragma unroll
            for (u32 i = lane; i < Q; i += 32) {
                if constexpr (G::CH == 4) cp16_cg(dst + i * 4, src + i * 4);
                else cp8_ca(dst + i * 2, src + i * 2);
            }
        }
        cp_commit();
    }
}

// 타일 행 r 디코드(tile_row<C>와 같은 값). fq5p5(C=13)는 coarse 24비트 창 4개를 3워드 1회 로드로
// 뽑는다(C=9 경로와 같은 창, 결합은 fold(s·K0) + (s·K1 & 0x0f)). 나머지는 tile_row_m16.
template<int C>
FQ2_INLINE uint4 q4d_tile_row(const u32* w, int r) {
    if constexpr (C == FQ2_CODE_FQ5P5) {
        constexpr u32 k00 = FQ2_K0[0], k01 = FQ2_K0[1], k02 = FQ2_K0[2], k03 = FQ2_K0[3];
        constexpr u32 k10 = FQ2_K1[0], k11 = FQ2_K1[1], k12 = FQ2_K1[2], k13 = FQ2_K1[3];
        constexpr u32 nib = 0x0f0f0f0fu, mask24 = 0x00ffffffu, bias = 0x80808080u;
        int bit_end = 24 * (r + 1);
        int i2 = (bit_end - 1) >> 5;
        int i1 = i2 ? i2 - 1 : 11;
        int i0 = i1 ? i1 - 1 : 11;
        u32 sh = ((bit_end - 1) & 31) + 1;
        u32 w2 = w[i2], w1 = w[i1], w0 = w[i0];
        u32 hi = __funnelshift_lc(w2, w1, sh);
        u32 lo = __funnelshift_lc(w1, w0, sh);
        u32 s0 = __funnelshift_rc(hi, lo, 18) & mask24;
        u32 s1 = __funnelshift_rc(hi, lo, 12) & mask24;
        u32 s2 = __funnelshift_rc(hi, lo, 6) & mask24;
        u32 s3 = hi & mask24;
        u32 q0 = fold(s0 * k00) + ((s0 * k10) & nib);
        u32 q1 = fold(s1 * k01) + ((s1 * k11) & nib);
        u32 q2 = fold(s2 * k02) + ((s2 * k12) & nib);
        u32 q3 = fold(s3 * k03) + ((s3 * k13) & nib);
        u32 a = w[12 + 2 * r], b = w[13 + 2 * r];
        return make_uint4((3u * q0 + 4u * (a & nib)) ^ bias, (3u * q1 + 4u * ((a >> 4) & nib)) ^ bias,
                          (3u * q2 + 4u * (b & nib)) ^ bias, (3u * q3 + 4u * ((b >> 4) & nib)) ^ bias);
    } else {
        return tile_row_m16<C>(w, r);
    }
}

// sp = 워프 16행 타일의 kb 0 위치, KST = kb 간격(u32). plain8은 (행, 청크 ^ 4(행&1)) 배치.
template<int C, u32 KST>
FQ2_INLINE uint4 q4d_row(const u32* sp, u32 kb, u32 r) {
    if constexpr (Q4d<C>::P8) {
        uint4 v = reinterpret_cast<const uint4*>(sp)[r * 8 + (kb ^ ((r & 1) << 2))];
        constexpr u32 bias = 0x80808080u;
        return make_uint4(v.x ^ bias, v.y ^ bias, v.z ^ bias, v.w ^ bias);
    } else {
        return q4d_tile_row<C>(sp + kb * KST, int(r));
    }
}

// 워프 16행 × 128 K. a0/a1 = 토큰 g의 kb t·4+t 16 B. d0 = 행 2t·2t+1, d1 = 행 8+2t·9+2t (토큰 g).
template<int C, u32 KST>
FQ2_INLINE void q4d_mma(const u32* sp, uint4 a0, uint4 a1, int4& d0, int4& d1) {
    u32 lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    d0 = make_int4(0, 0, 0, 0);
    d1 = d0;
    uint4 w0 = q4d_row<C, KST>(sp, t, g), w1 = q4d_row<C, KST>(sp, t, g + 8);
    mma_act_w(d0, a0.x, 0u, a0.y, 0u, w0.x, w0.y);
    mma_act_w(d0, a0.z, 0u, a0.w, 0u, w0.z, w0.w);
    mma_act_w(d1, a0.x, 0u, a0.y, 0u, w1.x, w1.y);
    mma_act_w(d1, a0.z, 0u, a0.w, 0u, w1.z, w1.w);
    w0 = q4d_row<C, KST>(sp, 4 + t, g);
    w1 = q4d_row<C, KST>(sp, 4 + t, g + 8);
    mma_act_w(d0, a1.x, 0u, a1.y, 0u, w0.x, w0.y);
    mma_act_w(d0, a1.z, 0u, a1.w, 0u, w0.z, w0.w);
    mma_act_w(d1, a1.x, 0u, a1.y, 0u, w1.x, w1.y);
    mma_act_w(d1, a1.z, 0u, a1.w, 0u, w1.z, w1.w);
}

// 슬라이스 누산: 슬라이스 ks = 블록 [ks·B/nsl, (ks+1)·B/nsl)(b64와 같은 경계). 슬라이스가 끝나면
// tot에 고정 순서로 합친다(첫 슬라이스는 대입, 빈 슬라이스는 +0 — b64와 같은 연산).
struct Q4dChain {
    float4 v, tot;
    u32 ks, bnd, nsl, B;
    FQ2_INLINE Q4dChain(u32 nsl_, u32 B_) : v(make_float4(0, 0, 0, 0)), tot(v), ks(0), bnd(B_ / nsl_), nsl(nsl_), B(B_) {
        close(0);
    }
    FQ2_INLINE void add(int d0, int d1, int d2, int d3, float sc, float centre, int su) {
        v.x = accumulate(v.x, d0, sc, centre, su);
        v.y = accumulate(v.y, d1, sc, centre, su);
        v.z = accumulate(v.z, d2, sc, centre, su);
        v.w = accumulate(v.w, d3, sc, centre, su);
    }
    // 처리한 블록 수 done에서 끝나는 슬라이스를 모두 닫는다.
    FQ2_INLINE void close(u32 done) {
        while (ks < nsl && bnd == done) {
            if (ks == 0) {
                tot = v;
            } else {
                tot.x = tot.x + v.x; tot.y = tot.y + v.y; tot.z = tot.z + v.z; tot.w = tot.w + v.w;
            }
            v = make_float4(0, 0, 0, 0);
            ++ks;
            bnd = (ks + 1) * B / nsl;
        }
    }
    FQ2_INLINE void end(u32 b) { close(b + 1); }
};

FQ2_INLINE const Q4dDesc& q4d_desc(const Q4dArgs& A, u32& cta) {
    u32 bx = blockIdx.x, p = 0;
    if (A.count > 1 && bx >= A.d[1].cta_begin) p = 1;
    if (A.count > 2 && bx >= A.d[2].cta_begin) p = 2;
    if (A.count > 3 && bx >= A.d[3].cta_begin) p = 3;
    cta = bx - A.d[p].cta_begin;
    return A.d[p];
}

// tot × (rows·unit). 행 r0 = rt·16 + 2t (+1, +8, +9).
FQ2_INLINE float4 q4d_scale(const Q4dDesc& D, u32 r0, float4 tot) {
    const float u = D.unit;
    return make_float4(tot.x * (D.rows[r0] * u), tot.y * (D.rows[r0 + 1] * u),
                       tot.z * (D.rows[r0 + 8] * u), tot.w * (D.rows[r0 + 9] * u));
}

FQ2_INLINE void q4d_store(const Q4dDesc& D, u32 g, u32 r0, float4 o) {
    float* y = D.y + size_t(g) * D.n + r0;
    *reinterpret_cast<float2*>(y) = make_float2(o.x, o.y);
    *reinterpret_cast<float2*>(y + 8) = make_float2(o.z, o.w);
}

// 스트리밍: CTA = WPC개 16행 타일(워프마다 1개), K 전체를 NST단 협력 cp.async로 흘린다(블록당 배리어 1회).
// grid(Σ N/(16·WPC)), block 32·WPC. rot=128(WPC=8 전용)이면 CTA 128행 역회전까지 마친다(이전 inverse와 같은 연산).
template<int C, int WPC>
FQ2_INLINE void q4d_stream(const Q4dArgs& A, u32* smem) {
    using G = Q4d<C>;
    using L = Q4dS<C, WPC>;
    constexpr u32 NST = L::NST, KST = G::P8 ? 0 : L::KBS;
    constexpr float centre = fq2_centre_s8(C);
    u32 cta;
    const Q4dDesc& D = q4d_desc(A, cta);
    const u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const u32 rt = cta * WPC + warp, K = A.k, B = K >> 7, M = A.m, n = D.n;
    const void* w = D.w;
    const u32 wofs = G::P8 ? warp * G::STAGE : warp * G::W;  // 단 안 워프 16행 타일의 kb 0 위치
#pragma unroll
    for (u32 s = 0; s + 1 < NST; ++s) {
        if (s < B) q4d_issue_cta<C, WPC>(w, n, K, cta, s, smem + s * L::CSTAGE);
        else cp_commit();
    }
    const bool act = g < M;
    const u32 gm = act ? g : 0;
    const int8_t* ag = A.a + size_t(gm) * K + t * 16;
    const float* sg = A.scales + size_t(gm) * B;
    const int* ug = A.sums + size_t(gm) * B;
    uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0;
    float sc = 0.f;
    int su = 0;
    if (act) {
        a0 = __ldg(reinterpret_cast<const uint4*>(ag));
        a1 = __ldg(reinterpret_cast<const uint4*>(ag + 64));
        sc = sg[0];
        su = ug[0];
    }
    Q4dChain ch(D.nsl, B);
    u32 slot = 0;
#pragma unroll 1
    for (u32 b = 0; b < B; ++b) {
        uint4 n0 = make_uint4(0, 0, 0, 0), n1 = n0;
        float nsc = 0.f;
        int nsu = 0;
        if (act && b + 1 < B) {
            n0 = __ldg(reinterpret_cast<const uint4*>(ag + (b + 1) * 128));
            n1 = __ldg(reinterpret_cast<const uint4*>(ag + (b + 1) * 128 + 64));
            nsc = sg[b + 1];
            nsu = ug[b + 1];
        }
        cp_wait<NST - 2>();
        __syncthreads();  // 블록 b 전원 도착 + 블록 b-1 소비 완료 → 그 단에 b+NST-1 발행
        const u32 nb = b + NST - 1;
        if (nb < B) q4d_issue_cta<C, WPC>(w, n, K, cta, nb, smem + (slot == 0 ? NST - 1 : slot - 1) * L::CSTAGE);
        else cp_commit();
        int4 d0, d1;
        q4d_mma<C, KST>(smem + slot * L::CSTAGE + wofs, a0, a1, d0, d1);
        if (act) ch.add(d0.x, d0.y, d1.x, d1.y, sc, centre, su);
        ch.end(b);
        a0 = n0; a1 = n1; sc = nsc; su = nsu;
        slot = slot + 1 == NST ? 0 : slot + 1;
    }
    cp_wait<0>();
    const u32 r0 = rt * 16 + 2 * t;
    const float4 o = q4d_scale(D, r0, ch.tot);
    if (WPC != 8 || D.rot != 128) {
        if (act) q4d_store(D, g, r0, o);
        return;
    }
    __syncthreads();
    float* ep = reinterpret_cast<float*>(smem);  // [토큰 8][행 128]
    if (act) {
        float* e = ep + g * 128 + warp * 16 + 2 * t;
        e[0] = o.x; e[1] = o.y; e[8] = o.z; e[9] = o.w;
    }
    __syncthreads();
    if (warp < M) inverse(ep + warp * 128, D.y + size_t(warp) * n, D.osign, cta * 128);
}

// K 분할: CTA = 16행 타일 1개, 8워프가 B/8 블록씩 2단 cp.async로 정수 내적을 만들고
// 워프 0이 블록 0..B-1 순서로 부동소수 누산한다(rot=0, B%8==0, B<=32). grid(Σ N/16), block 256.
template<int C>
FQ2_INLINE void q4d_split(const Q4dArgs& A, u32* smem) {
    using G = Q4d<C>;
    constexpr float centre = fq2_centre_s8(C);
    u32 cta;
    const Q4dDesc& D = q4d_desc(A, cta);
    const u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const u32 rt = cta, K = A.k, B = K >> 7, M = A.m, n = D.n;
    const u32 per8 = B >> 3, b0 = warp * per8;
    const void* w = D.w;
    u32* st = smem + warp * (2 * G::STAGE);
    int4* dots = reinterpret_cast<int4*>(smem + 16 * G::STAGE);  // [B][32]
    q4d_issue<C>(w, n, K, rt, b0, st);
    if (per8 > 1) q4d_issue<C>(w, n, K, rt, b0 + 1, st + G::STAGE);
    else cp_commit();
    const bool act = g < M;
    const int8_t* ag = A.a + size_t(act ? g : 0) * K + t * 16;
#pragma unroll 1
    for (u32 i = 0; i < per8; ++i) {
        const u32 b = b0 + i;
        uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0;
        if (act) {
            a0 = __ldg(reinterpret_cast<const uint4*>(ag + b * 128));
            a1 = __ldg(reinterpret_cast<const uint4*>(ag + b * 128 + 64));
        }
        cp_wait<1>();
        __syncwarp();
        int4 d0, d1;
        q4d_mma<C, G::W>(st + (i & 1) * G::STAGE, a0, a1, d0, d1);
        dots[b * 32 + lane] = make_int4(d0.x, d0.y, d1.x, d1.y);
        __syncwarp();
        if (i + 2 < per8) q4d_issue<C>(w, n, K, rt, b + 2, st + (i & 1) * G::STAGE);
        else cp_commit();
    }
    cp_wait<0>();
    __syncthreads();
    if (warp || !act) return;
    const float* sg = A.scales + size_t(g) * B;
    const int* ug = A.sums + size_t(g) * B;
    Q4dChain ch(D.nsl, B);
#pragma unroll 4
    for (u32 b = 0; b < B; ++b) {
        int4 d = dots[b * 32 + lane];
        ch.add(d.x, d.y, d.z, d.w, sg[b], centre, ug[b]);
        ch.end(b);
    }
    const u32 r0 = rt * 16 + 2 * t;
    q4d_store(D, g, r0, q4d_scale(D, r0, ch.tot));
}
} // namespace fq2

#define FQ2_Q4D(C) \
extern "C" __global__ void __launch_bounds__(256, 2) fitq2_q4d_stream_c##C##_kernel(const fq2::Q4dArgs args) { \
    __shared__ alignas(16) u32 smem[fq2::Q4dS<C, 8>::NST * fq2::Q4dS<C, 8>::CSTAGE > 1024 ? \
                                    fq2::Q4dS<C, 8>::NST * fq2::Q4dS<C, 8>::CSTAGE : 1024]; \
    fq2::q4d_stream<C, 8>(args, smem); \
} \
extern "C" __global__ void __launch_bounds__(64) fitq2_q4d_stream2_c##C##_kernel(const fq2::Q4dArgs args) { \
    __shared__ alignas(16) u32 smem[fq2::Q4dS<C, 2>::NST * fq2::Q4dS<C, 2>::CSTAGE]; \
    fq2::q4d_stream<C, 2>(args, smem); \
} \
extern "C" __global__ void __launch_bounds__(256, 2) fitq2_q4d_split_c##C##_kernel(const fq2::Q4dArgs args) { \
    __shared__ alignas(16) u32 smem[16 * fq2::Q4d<C>::STAGE + 32 * 32 * 4]; \
    fq2::q4d_split<C>(args, smem); \
}
FQ2_Q4D(0) FQ2_Q4D(1) FQ2_Q4D(2) FQ2_Q4D(3) FQ2_Q4D(4) FQ2_Q4D(5) FQ2_Q4D(6) FQ2_Q4D(7)
FQ2_Q4D(8) FQ2_Q4D(9) FQ2_Q4D(10) FQ2_Q4D(11) FQ2_Q4D(12) FQ2_Q4D(13) FQ2_Q4D(14) FQ2_Q4D(15)
#undef FQ2_Q4D

// ───────────── Qwen4 디코드 MoE(M=1..8, 고유 전문가 합집합) 워프 스트리밍 커널 (Phase 2B) ─────────────
// fitq2_q4_moe_b128과 같은 (전문가, 토큰 슬롯) 대응·A 행(route 0 = 토큰, 1 = 슬롯)·K 2분할 누산((s0)+s1)·출력 위치라
// 출력이 비트 동일하다. CTA = (고유 전문가 슬롯 blockIdx.y, 출력 타일 blockIdx.x), 전문가 코드는 CTA 진입에서 1회 분기.
// 가중치는 q4d 스트리밍과 같은 kb행 협력 cp.async 3단. rot=128(gate_up)은 8워프 CTA(128행 역회전), rot=0(down)은 2워프 CTA.
namespace fq2 {
template<int C, int WPC>
FQ2_INLINE void q4d_moe_body(const uint64_t* table, u32 e, const int* slot, const int8_t* a, const float* scales,
                             const int* sums, float* y, u32 N, u32 K, u32 E, u32 rot_out, u32 route, u32* smem) {
    using G = Q4d<C>;
    using L = Q4dS<C, WPC>;
    constexpr u32 NST = L::NST, KST = G::P8 ? 0 : L::KBS;
    constexpr float centre = fq2_centre_s8(C);
    const void* w = reinterpret_cast<const void*>(table[e]);
    const float* rows = reinterpret_cast<const float*>(table[E + e]);
    const u32* osign = reinterpret_cast<const u32*>(table[2 * E + e]);
    const float unit = reinterpret_cast<const float*>(reinterpret_cast<const u32*>(table + 4 * E) + E)[e];
    const u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const u32 cta = blockIdx.x, rt = cta * WPC + warp, B = K >> 7;
    const u32 wofs = G::P8 ? warp * G::STAGE : warp * G::W;
#pragma unroll
    for (u32 s = 0; s + 1 < NST; ++s) {
        if (s < B) q4d_issue_cta<C, WPC>(w, N, K, cta, s, smem + s * L::CSTAGE);
        else cp_commit();
    }
    const int sl = slot[g];
    const bool act = sl >= 0;
    const u32 arow = act ? (route ? u32(sl) : g) : 0;
    const int8_t* ag = a + size_t(arow) * K + t * 16;
    const float* sg = scales + size_t(arow) * B;
    const int* ug = sums + size_t(arow) * B;
    uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0;
    float sc = 0.f;
    int su = 0;
    if (act) {
        a0 = __ldg(reinterpret_cast<const uint4*>(ag));
        a1 = __ldg(reinterpret_cast<const uint4*>(ag + 64));
        sc = sg[0];
        su = ug[0];
    }
    Q4dChain ch(2, B);
    u32 slot_i = 0;
#pragma unroll 1
    for (u32 b = 0; b < B; ++b) {
        uint4 n0 = make_uint4(0, 0, 0, 0), n1 = n0;
        float nsc = 0.f;
        int nsu = 0;
        if (act && b + 1 < B) {
            n0 = __ldg(reinterpret_cast<const uint4*>(ag + (b + 1) * 128));
            n1 = __ldg(reinterpret_cast<const uint4*>(ag + (b + 1) * 128 + 64));
            nsc = sg[b + 1];
            nsu = ug[b + 1];
        }
        cp_wait<NST - 2>();
        __syncthreads();
        const u32 nb = b + NST - 1;
        if (nb < B) q4d_issue_cta<C, WPC>(w, N, K, cta, nb, smem + (slot_i == 0 ? NST - 1 : slot_i - 1) * L::CSTAGE);
        else cp_commit();
        int4 d0, d1;
        q4d_mma<C, KST>(smem + slot_i * L::CSTAGE + wofs, a0, a1, d0, d1);
        if (act) ch.add(d0.x, d0.y, d1.x, d1.y, sc, centre, su);
        ch.end(b);
        a0 = n0; a1 = n1; sc = nsc; su = nsu;
        slot_i = slot_i + 1 == NST ? 0 : slot_i + 1;
    }
    cp_wait<0>();
    const u32 r0 = rt * 16 + 2 * t;
    const float4 o = make_float4(ch.tot.x * (rows[r0] * unit), ch.tot.y * (rows[r0 + 1] * unit),
                                 ch.tot.z * (rows[r0 + 8] * unit), ch.tot.w * (rows[r0 + 9] * unit));
    if (WPC != 8 || rot_out != 128) {
        if (act) {
            float* yo = y + size_t(sl) * N + r0;
            *reinterpret_cast<float2*>(yo) = make_float2(o.x, o.y);
            *reinterpret_cast<float2*>(yo + 8) = make_float2(o.z, o.w);
        }
        return;
    }
    __syncthreads();
    float* ep = reinterpret_cast<float*>(smem);  // [토큰 8][행 128]
    if (act) {
        float* q = ep + g * 128 + warp * 16 + 2 * t;
        q[0] = o.x; q[1] = o.y; q[8] = o.z; q[9] = o.w;
    }
    __syncthreads();
    if (slot[warp] >= 0) inverse(ep + warp * 128, y + size_t(slot[warp]) * N, osign, cta * 128);
}
// FITQ2 전문가에는 plain8이 없다(호스트가 plain8 전문가가 있으면 fitq2_q4_moe_b128_kernel로 보낸다).
template<int C> FQ2_INLINE void q4d_moe8(const uint64_t* tb, u32 e, const int* sl, const int8_t* a, const float* sc,
    const int* su, float* y, u32 N, u32 K, u32 E, u32 ro, u32 rt, u32* sm) {
    if constexpr (C != FQ2_CODE_PLAIN8) q4d_moe_body<C, 8>(tb, e, sl, a, sc, su, y, N, K, E, ro, rt, sm);
}
template<int C> FQ2_INLINE void q4d_moe2(const uint64_t* tb, u32 e, const int* sl, const int8_t* a, const float* sc,
    const int* su, float* y, u32 N, u32 K, u32 E, u32 ro, u32 rt, u32* sm) {
    if constexpr (C != FQ2_CODE_PLAIN8) q4d_moe_body<C, 2>(tb, e, sl, a, sc, su, y, N, K, E, ro, rt, sm);
}

// 슬롯 표(토큰 t → t*8+k 또는 -1)는 moe_b128과 같은 규칙으로 만든다.
FQ2_INLINE bool q4d_moe_slots(const u32* ids, const u32* uids, const u32* umask, const u32* n_uniq, u32 E,
                              u32& e, int* slot) {
    if (blockIdx.y >= *n_uniq) return false;
    e = uids[blockIdx.y];
    if (e >= E) return false;
    if (threadIdx.x < 8) {
        const u32 tid = threadIdx.x, mask = umask[blockIdx.y];
        int sl = -1;
        if ((mask >> tid) & 1u) {
            for (u32 k = 0; k < 8; ++k) {
                if (ids[tid * 8 + k] == e) { sl = int(tid * 8 + k); break; }
            }
        }
        slot[tid] = sl;
    }
    __syncthreads();
    return true;
}
} // namespace fq2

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
