// `qwen4_prefill_moe_sm86` — Qwen4 프리필 MoE GEMM·계획·라우터.
// qwen4_prefill_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 qwen4_prefill_common.cuh.
// 호스트는 `cubin_registry::SPLIT_GROUPS`로 `qwen4_prefill_sm86` 그룹의 모듈 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "qwen4_prefill_common.cuh"

// ───────────────────────────── MoE 그룹 GEMM ─────────────────────────────
// 작업 목록 wl[w] = (전문가, 정렬 위치 시작, 토큰 수 ≤ PF_TB). sorted_slot[p] = 슬롯 번호 s(= 토큰·8 + k).
// gu_mode=1: x 행 = 토큰(s>>3, 8전문가 공유 입력), 0: x 행 = 슬롯 s(down 입력). 출력 행 = 슬롯 s.
// grid = (N/64, 최대 작업 수), block = 128.
extern "C" __global__ void __launch_bounds__(128) pf_gemm_moe(
    const uint16_t* __restrict__ xh, const uint16_t* __restrict__ xl, const float* __restrict__ sumx,
    const uint64_t* __restrict__ tb_streams,
    const uint64_t* __restrict__ tb_srow, const uint32_t* __restrict__ tb_tier, const float* __restrict__ tb_unit,
    const int4* __restrict__ wl, const int* __restrict__ nwl, const int* __restrict__ sorted_slot,
    float* __restrict__ y, int N, int K, int gu_mode) {
  __shared__ int xrow_s[PF_TB];
  __shared__ int out_s[PF_TB];
  const int w = blockIdx.y;
  if (w >= *nwl) return;
  const int4 it = wl[w];
  const int e = it.x, cnt = it.z;
  for (int i = threadIdx.x; i < PF_TB; i += 128) {
    const int slot = sorted_slot[it.y + min(i, cnt - 1)];
    xrow_s[i] = gu_mode ? (slot >> 3) : slot;
    out_s[i] = slot;
  }
  __syncthreads();
  const int rowtile = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (rowtile * 16 >= N) return;
  float acc[PF_NT][4];
#pragma unroll
  for (int a = 0; a < PF_NT; ++a) { acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f; }
  const void* wp = reinterpret_cast<const void*>(tb_streams[e]);
  const __half* sr = reinterpret_cast<const __half*>(tb_srow[e]);
  const float unit = tb_unit[e];
#define PF_MOE_CASE(T)                                                       \
  case T:                                                                    \
    pf_warp_gemm<T>(wp, rowtile, K, xh, xl, xrow_s, cnt, acc);               \
    pf_store<T>(acc, rowtile, N, y, xrow_s, out_s, cnt, sumx, sr, unit);     \
    break;
  switch (tb_tier[e]) {
    PF_MOE_CASE(0) PF_MOE_CASE(1) PF_MOE_CASE(2) PF_MOE_CASE(3) PF_MOE_CASE(4) PF_MOE_CASE(5)
    default: pf_warp_gemm<6>(wp, rowtile, K, xh, xl, xrow_s, cnt, acc);
             pf_store<6>(acc, rowtile, N, y, xrow_s, out_s, cnt, sumx, sr, unit); break;
  }
#undef PF_MOE_CASE
}

// ───────────────────────────── 라우터 top-8 / 전문가 정렬 ─────────────────────────────

// 토큰당 워프 1개: softmax + top-8(동점 낮은 인덱스) + 공유 게이트 sigmoid(wsg·x). 기존 `qwen4_moe_router_top8_m_f32`와 같은 수식.
// grid = ceil(M/8), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_router_top8(const float* __restrict__ x, const uint16_t* __restrict__ wsg, const float* __restrict__ logits,
               int* __restrict__ top_ids, float* __restrict__ top_w, float* __restrict__ sg_out, int M) {
  __shared__ float sp[8][256];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int m = blockIdx.x * 8 + warp;
  if (m >= M) return;
  const float* lg = logits + (size_t)m * 256;
  float mx = -INFINITY;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = lg[lane * 8 + i];
    sp[warp][lane * 8 + i] = v;
    mx = fmaxf(mx, v);
  }
  mx = q4c_warp_max(mx);
  float ex = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float ee = expf(sp[warp][lane * 8 + i] - mx);
    sp[warp][lane * 8 + i] = ee;
    ex += ee;
  }
  const float sum = q4c_warp_sum(ex);
#pragma unroll
  for (int i = 0; i < 8; ++i) sp[warp][lane * 8 + i] /= sum;
  __syncwarp();
  float sel_p = 0.f, tot = 0.f;
  int sel_i = 0;
  for (int r = 0; r < 8; ++r) {
    float bv = sp[warp][lane * 8];
    int bi = lane * 8;
#pragma unroll
    for (int i = 1; i < 8; ++i) {
      const float c = sp[warp][lane * 8 + i];
      if (c > bv) { bv = c; bi = lane * 8 + i; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((bi >> 3) == lane) sp[warp][bi] = -1.0f;
    __syncwarp();
    if (lane == r) { sel_p = bv; sel_i = bi; }
    tot += bv;
  }
  tot = fmaxf(tot, 6.1035156e-5f);
  if (lane < 8) {
    top_ids[m * 8 + lane] = sel_i;
    top_w[m * 8 + lane] = sel_p / tot;
  }
  float a = 0.f;
  const float* xm = x + (size_t)m * 2048;
  for (int c = lane; c < 256; c += 32) {
    float f[8];
    q4c_ldbf8(wsg + c * 8, f);
    const float4 xa = __ldg(reinterpret_cast<const float4*>(xm + c * 8)), xb = __ldg(reinterpret_cast<const float4*>(xm + c * 8 + 4));
    a = fmaf(f[0], xa.x, fmaf(f[1], xa.y, fmaf(f[2], xa.z, fmaf(f[3], xa.w, a))));
    a = fmaf(f[4], xb.x, fmaf(f[5], xb.y, fmaf(f[6], xb.z, fmaf(f[7], xb.w, a))));
  }
  a = q4c_warp_sum(a);
  if (lane == 0) sg_out[m] = q4c_sigmoid(a);
}

// 전문가별 슬롯 수 히스토그램. grid = ceil(8M/256), block = 256. cnt[256]는 미리 0.
extern "C" __global__ void __launch_bounds__(256)
pf_moe_count(const int* __restrict__ top_ids, int* __restrict__ cnt, int nslots) {
  const int s = blockIdx.x * 256 + threadIdx.x;
  if (s < nslots) atomicAdd(cnt + top_ids[s], 1);
}

// 단일 블록 256스레드(= 전문가). off[e] = 정렬 위치 시작, 작업 목록(전문가당 ceil(cnt/PF_TB) 항목), *nwl = 총 항목 수, cursor = 0.
extern "C" __global__ void __launch_bounds__(256)
pf_moe_plan(const int* __restrict__ cnt, int* __restrict__ off, int* __restrict__ cursor, int4* __restrict__ wl,
            int* __restrict__ nwl) {
  __shared__ int s1[8], s2[8];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int c = cnt[t];
  const int nt = (c + PF_TB - 1) / PF_TB;
  int x = c, y = nt;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, x, o), b = __shfl_up_sync(0xffffffffu, y, o);
    if (lane >= o) { x += a; y += b; }
  }
  if (lane == 31) { s1[warp] = x; s2[warp] = y; }
  __syncthreads();
  int b1 = 0, b2 = 0, t1 = 0, t2 = 0;
  for (int w = 0; w < 8; ++w) {
    if (w < warp) { b1 += s1[w]; b2 += s2[w]; }
    t1 += s1[w];
    t2 += s2[w];
  }
  const int o1 = x - c + b1, o2 = y - nt + b2;
  off[t] = o1;
  cursor[t] = 0;
  for (int k = 0; k < nt; ++k) wl[o2 + k] = make_int4(t, o1 + k * PF_TB, min(PF_TB, c - k * PF_TB), 0);
  if (t == 0) *nwl = t2;
}

// 슬롯을 전문가 순으로 흩뿌린다(전문가 내 순서는 비결정이지만 토큰별 결과는 열 독립이라 영향 없다). grid = ceil(8M/256), block = 256.
extern "C" __global__ void __launch_bounds__(256)
pf_moe_scatter(const int* __restrict__ top_ids, const int* __restrict__ off, int* __restrict__ cursor,
               int* __restrict__ sorted_slot, int nslots) {
  const int s = blockIdx.x * 256 + threadIdx.x;
  if (s < nslots) {
    const int e = top_ids[s];
    sorted_slot[off[e] + atomicAdd(cursor + e, 1)] = s;
  }
}

// ───────────────────────────── MoE 그룹 GEMM v2: B 타일 smem cp.async 3단 파이프라인 ─────────────────────────────
// 토큰 행(≤64)의 x 타일 [64][KC=64 halves]를 cp.async로 smem에 3단 버퍼링하고(행 간격 160 B: LDS.64 뱅크 충돌 없음) 워프는 가중치 타일을
// 레지스터에서 디코드해 mma한다. 청크(4 스텝) 안의 타일 로드는 완전 언롤되어 한꺼번에 발행된다. hi 단일 f16 전용.
#define PF_KC 64

#define PF_SROW 80  // smem 행 길이(halves) = 160 B

__device__ __forceinline__ void pf_cp16(uint16_t* sdst, const uint16_t* gsrc) {
  const uint32_t sa = (uint32_t)__cvta_generic_to_shared(sdst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(gsrc));
}

template <int KIND>
__device__ __forceinline__ void pf_warp_gemm2(const uint32_t* __restrict__ wbase, int rowtile, int K,
                                              const uint16_t* __restrict__ xh, const int* xrow_s, uint16_t* sB,
                                              float (&acc)[PF_NT][4], int nnt) {
  typedef PfTier<KIND> TR;
  const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int tc = K >> 4, nchunk = K / PF_KC;
  float part[PF_NT][4];
#pragma unroll
  for (int q = 0; q < PF_NT; ++q) { part[q][0] = part[q][1] = part[q][2] = part[q][3] = 0.f; }
  const PfStep sa = pf_make_step<KIND>(lane), sb = pf_make_step<KIND>(lane + 32);
  const __half2 subh = __float2half2_rn((float)(1024 + TR::CFL));
  const uint32_t sub2 = *reinterpret_cast<const uint32_t*>(&subh);
  const uint32_t* base = wbase + (size_t)rowtile * tc * TR::W;
  auto issue = [&](int c, int stage) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + 128 * i, r = idx >> 3, sg = idx & 7;
      pf_cp16(sB + (size_t)stage * (PF_TB * PF_SROW) + r * PF_SROW + sg * 8, xh + (size_t)xrow_s[r] * K + c * PF_KC + sg * 8);
    }
  };
  issue(0, 0);
  asm volatile("cp.async.commit_group;\n");
  if (nchunk > 1) issue(1, 1);
  asm volatile("cp.async.commit_group;\n");
  for (int c = 0; c < nchunk; ++c) {
    asm volatile("cp.async.wait_group 1;\n");
    __syncthreads();
    if (c + 2 < nchunk) issue(c + 2, (c + 2) % 3);
    asm volatile("cp.async.commit_group;\n");
    const uint16_t* sb_ = sB + (size_t)(c % 3) * (PF_TB * PF_SROW);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t* tile = base + (size_t)(c * 4 + s) * TR::W;
      const uint32_t ra = pf_decode_step<KIND>(tile, sa);
      const uint32_t rb = pf_decode_step<KIND>(tile, sb);
      const uint32_t a0 = pf_pair_f16(ra, 0x5140u, sub2);
      const uint32_t a1 = pf_pair_f16(rb, 0x5140u, sub2);
      const uint32_t a2 = pf_pair_f16(ra, 0x5342u, sub2);
      const uint32_t a3 = pf_pair_f16(rb, 0x5342u, sub2);
#pragma unroll
      for (int nt = 0; nt < PF_NT; ++nt) {
        if (nt < nnt) {
          const uint2 b = *reinterpret_cast<const uint2*>(sb_ + (nt * 8 + g) * PF_SROW + s * 16 + 4 * t);
          pf_mma16(part[nt], a0, a1, a2, a3, b.x, b.y);
        }
      }
    }
    PF_FLUSH()
  }
  asm volatile("cp.async.wait_group 0;\n");
}

extern "C" __global__ void __launch_bounds__(128) pf_gemm_moe2(
    const uint16_t* __restrict__ xh, const float* __restrict__ sumx, const uint64_t* __restrict__ tb_streams,
    const uint64_t* __restrict__ tb_srow, const uint32_t* __restrict__ tb_tier, const float* __restrict__ tb_unit,
    const int4* __restrict__ wl, const int* __restrict__ nwl, const int* __restrict__ sorted_slot,
    float* __restrict__ y, int N, int K, int gu_mode) {
  __shared__ int xrow_s[PF_TB];
  __shared__ int out_s[PF_TB];
  __shared__ __align__(16) uint16_t sB[3 * PF_TB * PF_SROW];
  const int w = blockIdx.y;
  if (w >= *nwl) return;
  const int4 it = wl[w];
  const int e = it.x, cnt = it.z;
  for (int i = threadIdx.x; i < PF_TB; i += 128) {
    const int slot = sorted_slot[it.y + min(i, cnt - 1)];
    xrow_s[i] = gu_mode ? (slot >> 3) : slot;
    out_s[i] = slot;
  }
  __syncthreads();
  const int rowtile = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int nnt = (cnt + 7) >> 3;
  float acc[PF_NT][4];
#pragma unroll
  for (int a = 0; a < PF_NT; ++a) { acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f; }
  const uint32_t* wp = reinterpret_cast<const uint32_t*>(tb_streams[e]);
  const __half* sr = reinterpret_cast<const __half*>(tb_srow[e]);
  const float unit = tb_unit[e];
#define PF_MOE2_CASE(T)                                                                         \
  case T:                                                                                       \
    pf_warp_gemm2<T>(wp, rowtile, K, xh, xrow_s, sB, acc, nnt);                                 \
    pf_store<T>(acc, rowtile, N, y, xrow_s, out_s, cnt, sumx, sr, unit);                        \
    break;
  switch (tb_tier[e]) {
    PF_MOE2_CASE(0) PF_MOE2_CASE(1) PF_MOE2_CASE(2) PF_MOE2_CASE(3) PF_MOE2_CASE(4) PF_MOE2_CASE(5)
    default: pf_warp_gemm2<6>(wp, rowtile, K, xh, xrow_s, sB, acc, nnt);
             pf_store<6>(acc, rowtile, N, y, xrow_s, out_s, cnt, sumx, sr, unit); break;
  }
#undef PF_MOE2_CASE
}

PF_MOE_I8(pf_gemm_moe_i8, 1, 1)
