// `fitq2_prefill_misc_sm86` — FITQ2 프리필 grouped·HC·GDN gate·dense_packed_b2 등 나머지.
// fitq2_prefill_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 fitq2_prefill_common.cuh.
// 호스트는 `cubin_registry::SPLIT_GROUPS`로 `fitq2_prefill_sm86` 그룹의 모듈 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "fitq2_prefill_common.cuh"

// 같은 본문·같은 누산 순서(비트 동일)의 SM당 2블록 판(레지스터 ≤128, SMEM 48 KiB×2).
// 1블록/SM에서는 언팩(ALU) 단계와 MMA 단계가 __syncthreads로 직렬화되지만, 2블록이면 서로 다른 블록의
// 언팩과 MMA가 겹친다(텐서·정수 파이프 동시 사용). Hy41 대배치 프리필 전용 진입점.
extern "C" __global__ void __launch_bounds__(256, 2) fitq2_pf_dense_packed_b2_kernel(
    const void* w, const float* rows, const u32* signs, const int8_t* a,
    const float* scales, const int* sums, float* y, u32 N, u32 K, u32 M,
    u32 code, float unit, u32 rot) {
    __shared__ uint4 buf[2*fq2p::STAGE<64>];
    // Hy41 코어 코드(fq4=10, fq5=12)만 특화 → 레지스터 128 이내 0 spill. 그 외 코드는 호스트가 기본 커널로 보낸다.
    if (code == 10) dense_packed<10>(buf,w,rows,signs,a,scales,sums,y,N,K,M,unit,rot);
    else if (code == 12) dense_packed<12>(buf,w,rows,signs,a,scales,sums,y,N,K,M,unit,rot);
}

// HC down은 128 K마다 스케일이 다르다. K 순서를 유지하고 plain8 부호만 MMA 직전에 바꾼다.
extern "C" __global__ void __launch_bounds__(256) fitq2_pf_hc_down_kernel(
    const uint4* w, const float* rows, const u32* signs, const int8_t* a,
    const float* scales, float* lo, float unit, u32 M) {
    __shared__ uint4 buf[2048];
    fq2p::gemm<false,64,FQ2_CODE_PLAIN8>(buf,w,rows,signs,a,scales,nullptr,lo,256,8192,M,
        FQ2_CODE_PLAIN8,unit,0,nullptr,0,blockIdx.x,blockIdx.y);
}

// 같은 라우트가 사용하는 A 스케일과 중심 보정을 한 번만 읽어 K 블록별로 묶는다.
extern "C" __global__ void fitq2_pf_meta_kernel(
    const uint64_t* table, const u32* ids, const u32* sorted, const float* scales,
    const int* sums, float2* meta, u32* experts, u32 stride, u32 shift) {
    u32 i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=stride) return;
    u32 slot = sorted[i];
    auto codes = reinterpret_cast<const u32*>(table+4*256);
    u32 e = ids[slot];
    if (shift && blockIdx.y==0) experts[i] = e;
    u32 code = codes[e];
    u32 j = (shift ? slot>>3 : i)*gridDim.y+blockIdx.y;
    meta[blockIdx.y*stride+i] = code<=FQ2_CODE_FQ4P5 ? make_float2(scales[j]*0.5f,0.f)
        : make_float2(scales[j],fq2_centre_s8(code)*float(sums[j]));
}

extern "C" __global__ void __launch_bounds__(512) fitq2_pf_grouped_kernel(
    const uint64_t* table, const int4* wl, const int* count, const u32* sorted, const u32* offsets,
    const int8_t* a, const float2* meta, u32 stride, float* y, u32 N, u32 K, u32 route) {
    if (blockIdx.y >= *count) return;
    int4 work = wl[blockIdx.y];
    u32 e = work.x;
    if ((work.y-offsets[e])&64) return;
    if (blockIdx.y+1 < *count && wl[blockIdx.y+1].x == work.x)
        work.z += wl[blockIdx.y+1].z;
    __shared__ uint4 buf[2*fq2p::STAGE<64>];
    const u32* codes = reinterpret_cast<const u32*>(table+4*256);
    const float* units = reinterpret_cast<const float*>(codes+256);
    const void* w = reinterpret_cast<const void*>(table[e]);
    const float* rows = reinterpret_cast<const float*>(table[256+e]);
    const u32* signs = reinterpret_cast<const u32*>(table[512+e]);
    u32 code = codes[e], rot = route ? 0 : 128, shift = route ? 0 : 3;
    const u32* slots = sorted+work.y;
    float unit = units[e];
    if (code <= FQ2_CODE_FQ4P5)
        fq2p::gemm<true,64,1>(buf,w,rows,signs,a,nullptr,nullptr,y,N,K,work.z,code,unit,
            rot,slots,shift,blockIdx.x,work.y,meta+work.y,stride);
    else
        fq2p::gemm<true,64>(buf,w,rows,signs,a,nullptr,nullptr,y,N,K,work.z,code,unit,
            rot,slots,shift,blockIdx.x,work.y,meta+work.y,stride);
}

// HC-1: [지연 combine] + 스트림별 RMSNorm + block_inject + hc.down용 H128+A8 직출력. grid(1, M), block 1024.
// qwen4_hc_norm_rht_f32(sign=null)과 같은 합산 순서. xn은 쓰지 않고 inv[r][4]만 남긴다.
extern "C" __global__ void __launch_bounds__(1024) fitq2_pf_hc_norm_quant_kernel(
    float* __restrict__ res, const float* __restrict__ pend_blk, const float* __restrict__ pend_inj,
    const u32* __restrict__ pend_osign, const uint16_t* __restrict__ hc_norm, const uint16_t* __restrict__ inj_w,
    const u32* __restrict__ dn_sign, float* __restrict__ inj_out, float* __restrict__ hc_inv,
    int8_t* __restrict__ a, float* __restrict__ sc, int* __restrict__ su) {
    using namespace fq2p;
    __shared__ float sblk[2048];
    __shared__ float red[32 * 4], rms[32];
    const u32 t = threadIdx.x, lane = t & 31, warp = t >> 5, g = t >> 8, e0 = t * 8;
    const size_t r = blockIdx.y;
    res += r * 8192;
    if (pend_blk != nullptr) { pend_blk += r * 2048; pend_inj += r * 4; }
    if (pend_blk != nullptr && warp < 16) {
        float4 v = read4(pend_blk + warp * 128 + lane * 4);
        if (pend_osign != nullptr) v = h128_out(v, pend_osign, warp * 128 + lane * 4);
        *reinterpret_cast<float4*>(&sblk[warp * 128 + lane * 4]) = v;
    }
    float x[8];
    {
        float4 u = read4(res + e0), w = read4(res + e0 + 4);
        x[0]=u.x; x[1]=u.y; x[2]=u.z; x[3]=u.w; x[4]=w.x; x[5]=w.y; x[6]=w.z; x[7]=w.w;
    }
    if (pend_blk != nullptr) {
        __syncthreads();
        const float w = 2.0f * sigm(pend_inj[g] / 4.0f);
        float4 l = read4(sblk+(e0&2047)), h = read4(sblk+(e0&2047)+4);
        x[0] += l.x*w; x[1] += l.y*w; x[2] += l.z*w; x[3] += l.w*w;
        x[4] += h.x*w; x[5] += h.y*w; x[6] += h.z*w; x[7] += h.w*w;
        *reinterpret_cast<float4*>(res + e0) = make_float4(x[0],x[1],x[2],x[3]);
        *reinterpret_cast<float4*>(res + e0 + 4) = make_float4(x[4],x[5],x[6],x[7]);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss = wsum(ss);
    if (lane == 0) rms[warp] = ss;
    __syncthreads();
    float gs = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) gs += rms[g * 8 + w];
    const float inv = 1.0f / sqrtf(gs / 2048.0f + 1e-6f);
    if ((t & 255) == 0) hc_inv[r * 4 + g] = inv;
    float gm[8];
    ldbf8(hc_norm + e0, gm);
    float xn[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) xn[i] = x[i] * inv * (1.0f + gm[i]);
    if (inj_w != nullptr) {
        float p[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float wv[8];
            ldbf8(inj_w + (size_t)s * 8192 + e0, wv);
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc = fmaf(wv[i], xn[i], acc);
            p[s] = wsum(acc);
        }
        if (lane == 0) {
#pragma unroll
            for (int s = 0; s < 4; ++s) red[s * 32 + warp] = p[s];
        }
        __syncthreads();
        if (t < 4) {
            float acc = 0.f;
            for (int w = 0; w < 32; ++w) acc += red[t * 32 + w];
            inj_out[r * 4 + t] = acc;
        }
    }
    // 16레인 × 8원소가 한 H128을 끝낸다. 기존 4원소/레인과 같은 버터플라이 순서다.
    const u32 flags = dn_sign ? dn_sign[e0>>5] >> (e0&31) : 0;
#pragma unroll
    for (int i=0; i<8; ++i) if ((flags>>i)&1) xn[i] = -xn[i];
#pragma unroll
    for (int d=1; d<=4; d*=2) {
#pragma unroll
        for (int i=0; i<8; ++i) if (!(i&d)) bfly(xn[i],xn[i+d]);
    }
    float peak = 1e-8f;
#pragma unroll
    for (int i=0; i<8; ++i) {
#pragma unroll
        for (int d=1; d<16; d*=2) xn[i] = stepx(xn[i],d);
        xn[i] *= norm128;
        peak = fmaxf(peak,fabsf(xn[i]));
    }
    const u32 mask = lane < 16 ? 0xffffu : 0xffff0000u;
    peak = __uint_as_float(__reduce_max_sync(mask,__float_as_uint(peak)));
    float qi = __fdiv_rn(127.f,peak);
    int q[8], sum = 0;
#pragma unroll
    for (int i=0; i<8; ++i) { q[i] = q8(xn[i],qi); sum += q[i]; }
    auto out = reinterpret_cast<char4*>(a+r*8192+e0);
    out[0] = make_char4(q[0],q[1],q[2],q[3]);
    out[1] = make_char4(q[4],q[5],q[6],q[7]);
    sum = __reduce_add_sync(mask,sum);
    if (!(lane&15)) {
        sc[r*64+t/16] = __fdiv_rn(peak,127.f);
        su[r*64+t/16] = sum;
    }
}

// HC-2: lo(hc.down 출력, 회전 완료) → silu(/4) → hc.up용 H128+A8. qwen4_hc_mid_f32(null,null) + quant(256)와 같다.
// grid(ceil(M/4)), block 256(워프 2개 = 1행).
extern "C" __global__ void __launch_bounds__(256) fitq2_pf_hc_mid_quant_kernel(
    const float* __restrict__ lo, const u32* __restrict__ down_sign, const u32* __restrict__ up_sign,
    int8_t* __restrict__ a, float* __restrict__ sc, int* __restrict__ su, u32 M) {
    using namespace fq2p;
    u32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    u32 r = blockIdx.x * 4 + warp / 2;
    if (r >= M) return;
    u32 col = (warp & 1) * 128 + lane * 4;
    size_t off = size_t(r) * 256 + col;
    float4 v = read4(lo + off);
    if (down_sign) v = h128_out(v, down_sign, col);
    float y0 = v.x / 4.0f, y1 = v.y / 4.0f, y2 = v.z / 4.0f, y3 = v.w / 4.0f;
    v = make_float4(y0 * sigm(y0), y1 * sigm(y1), y2 * sigm(y2), y3 * sigm(y3));
    rq(v, up_sign, col, a, sc, su, off);
}

// HC-3: gate(hc.up 출력, 회전 완료) → sigmoid(gate)·xn 4스트림 평균 → blk_in(+tap) (+옵션 다음 투영용 H128+A8).
// xn = res·inv·(1+hc_norm) 재계산(qwen4_hc_norm_rht_f32와 같은 식). qwen4_hc_mix_out_f32와 같은 합산 순서.
// grid(M), block 512(워프 16개 × 128열).
extern "C" __global__ void __launch_bounds__(512) fitq2_pf_hc_mix_quant_kernel(
    const float* __restrict__ gate, const float* __restrict__ res, const float* __restrict__ hc_inv,
    const uint16_t* __restrict__ hc_norm, float* __restrict__ blk_in, float* __restrict__ tap,
    const u32* __restrict__ rot_sign, int8_t* __restrict__ a, float* __restrict__ sc, int* __restrict__ su) {
    using namespace fq2p;
    const size_t r = blockIdx.x;
    const u32 col = threadIdx.x * 4;
    float4 acc = make_float4(0, 0, 0, 0);
#pragma unroll
    for (u32 s = 0; s < 4; ++s) {
        u32 gi = s * 2048 + col;
        float inv = hc_inv[r * 4 + s];
        float4 v = read4(gate + r * 8192 + gi);
        float4 x = read4(res + r * 8192 + gi);
        float4 gm = bf4(hc_norm + gi);
        mix_stream(acc, v, x, gm, inv, s);
    }
    mix_store(acc, r, col, blk_in, tap, rot_sign, a, sc, su);
}

// HC up plain8. CTA당 32토큰 × 128열, 워프당 16열. 두 K 블록의 스케일을 따로
// 적용하고, 소비가 끝난 W 공간에서만 게이트를 전치한다. 네 스트림의 합은 레지스터에 남긴다.
extern "C" __global__ void __launch_bounds__(256) fitq2_pf_hc_up_mix_quant_kernel(
    const uint4* __restrict__ w, const float* __restrict__ rows, const u32* __restrict__ signs,
    const uint4* __restrict__ ax, const float* __restrict__ sx, const float* __restrict__ res,
    const float* __restrict__ hc_inv, const uint16_t* __restrict__ hc_norm,
    float* __restrict__ blk_in, float* __restrict__ tap, const u32* __restrict__ rot_sign,
    int8_t* __restrict__ a, float* __restrict__ sc, int* __restrict__ su, float unit, u32 M) {
    using namespace fq2p;
    __shared__ uint4 sw[2048], sa[512];
    const u32 tid = threadIdx.x, warp = tid/32, lane = tid%32;
    const u32 m0 = blockIdx.y*32, n0 = blockIdx.x*128, col = n0 + lane*4;
    const u32 row = tid/8, k = tid%8, n = warp*16 + lane/4;
    const u32 t = (lane%4)*2;
    float4 acc[4] = {};
    float2 scale[4];
#pragma unroll
    for (u32 b=0; b<2; ++b) {
        cp16(sa + b*256 + panel(row,k), ax + min(m0+row,M-1)*16 + b*8+k);
    }
#pragma unroll
    for (u32 j=0; j<4; ++j) {
        scale[j] = reinterpret_cast<const float2*>(sx)[min(m0+j*8+t,M-1)];
    }
    float2 odd[4];
#pragma unroll
    for (u32 j=0; j<4; ++j) {
        odd[j] = reinterpret_cast<const float2*>(sx)[min(m0+j*8+t+1,M-1)];
    }
    auto stage = [&](u32 s, u32 b) {
#pragma unroll
        for (u32 i=0; i<4; ++i) {
            u32 r = row + 32*i;
            cp16(sw+((s&1)^b)*1024+panel(r,k),w+(s*2048+n0+r)*16+b*8+k);
        }
        commit();
    };
    stage(0,0);
    stage(0,1);
#pragma unroll 1
    for (u32 s=0; s<4; ++s) {
        const u32 gi = s*2048 + col;
        float4 gm = bf4(hc_norm + gi);
        float rs0 = rows[s*2048+n0+n]*unit, rs1 = rows[s*2048+n0+n+8]*unit;
        float4 v[4] = {};
#pragma unroll
        for (u32 b=0; b<2; ++b) {
            if (b==0) wait<1>(); else wait<0>();
            __syncthreads();
            int4 d[4] = {};
#pragma unroll
            for (u32 l=0; l<8; l+=2) {
                uint4 p = signed8(matrix4(sw+((s&1)^b)*1024,warp*16,l));
#pragma unroll
                for (u32 j=0; j<4; j+=2)
                    mma_pair(d[j],d[j+1],p,matrix4(sa+b*256,j*8,l));
            }
#pragma unroll
            for (u32 j=0; j<4; ++j) {
                float f = b ? scale[j].y : scale[j].x, g = b ? odd[j].y : odd[j].x;
                v[j].x = fmaf(f,float(d[j].x),v[j].x);
                v[j].y = fmaf(g,float(d[j].y),v[j].y);
                v[j].z = fmaf(f,float(d[j].z),v[j].z);
                v[j].w = fmaf(g,float(d[j].w),v[j].w);
            }
        }
        // K=1의 배리어 이후 K=0 자리에 전치한다. 다음 스트림은 두 절반을 바꿔
        // 현재 게이트를 소비하는 동안 다음 첫 K 블록을 미리 읽는다.
        float* tile = reinterpret_cast<float*>(sw+(s&1)*1024);
#pragma unroll
        for (u32 j=0; j<4; ++j) {
            u32 m = 8*j+t;
            u32 i = panel(m,warp)*16+(n&15), h = panel(m+1,warp)*16+(n&15);
            tile[i] = v[j].x*rs0; tile[h] = v[j].y*rs0;
            tile[i+8] = v[j].z*rs1; tile[h+8] = v[j].w*rs1;
        }
        __syncthreads();
        if (s<3) stage(s+1,0);
#pragma unroll
        for (u32 j=0; j<4; ++j) {
            u32 m = 8*j+warp, r = min(m0+m,M-1);
            float4 z = read4(tile+panel(m,lane/4)*16+4*(lane%4));
            mix_stream(acc[j], h128_out(z,signs,gi), read4(res+r*8192+gi), gm, hc_inv[r*4+s], s);
        }
        if (s<3) {
            __syncthreads();
            stage(s+1,1);
        }
    }
#pragma unroll
    for (u32 j=0; j<4; ++j) {
        u32 r = m0+8*j+warp;
        if (r<M) mix_store(acc[j],r,col,blk_in,tap,rot_sign,a,sc,su);
    }
}

// GDN 게이트와 다음 투영의 H128+A8. pf_gdn_gate의 4워프 제곱합을
// 레인당 연속 4원소로 다시 배치하되 XOR 16,8,4,2,1 및 워프 합산 순서는 보존한다.
extern "C" __global__ void fitq2_pf_gdn_gate_quant_kernel(
    const float* o, const float* z, const uint16_t* norm, const u32* sign,
    int8_t* a, float* sc, int* su) {
    using namespace fq2p;
    u32 lane = threadIdx.x&31, col = blockIdx.x*128+lane*4;
    u32 i = blockIdx.y*4096+col;
    float4 v = read4(o+i), g = read4(z+i), w = bf4(norm+lane*4);
    auto squares = [](float x) {
        float p = __fmul_rn(x,x);
#pragma unroll
        for (int d=4; d; d>>=1) p += __shfl_xor_sync(full,p,d);
        return p;
    };
    float partial = (squares(v.x)+squares(v.z))+(squares(v.y)+squares(v.w));
    float ss = 0;
#pragma unroll
    for (int j=0; j<32; j+=8) ss += __shfl_sync(full,partial,j);
    float inv = 1.f/sqrtf(ss/128.f+1e-6f);
    v = make_float4(v.x*inv*w.x*sigm(g.x), v.y*inv*w.y*sigm(g.y),
                    v.z*inv*w.z*sigm(g.z), v.w*inv*w.w*sigm(g.w));
    rq(v,sign,col,a,sc,su,i);
}
