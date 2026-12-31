// `fitq2_misc_sm86` — FITQ2 양자화·에필로그·GEMV·HC·unpack·mma_s8_b128 등 나머지.
// fitq2_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 fitq2_common.cuh.
// 호스트는 `cubin_registry::SPLIT_GROUPS`로 `fitq2_sm86` 그룹의 모듈 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "fitq2_common.cuh"

#define FQ2_UNROLL _Pragma(FQ2_STR(unroll FQ2_UNR))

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
