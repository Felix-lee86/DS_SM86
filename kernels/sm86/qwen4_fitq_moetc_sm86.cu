// `qwen4_fitq_moetc_sm86` — Qwen4 MoE M4 GEMV·TC(M=8).
// qwen4_fitq_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 qwen4_fitq_common.cuh.
// 호스트는 `cubin_registry::SPLIT_GROUPS`로 `qwen4_fitq_sm86` 그룹의 모듈 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "qwen4_fitq_common.cuh"

// 중복 제거된 전문가당 packed GEMV(Weight-Stationary). SHARED_X: gate_up(토큰당 입력 1벡터 x[m][K]) / !SHARED_X: down(입력 [(m·8+slot)][K],
// slot = 토큰 m의 top-8 안 전문가 위치). 출력 y[(m·8+slot)·N + n] — M=1 그룹 커널과 같은 [토큰][슬롯][N] 레이아웃이라 swiglu/down_reduce가 그대로 읽는다.
// 행 4개 변형: 활성 행이 4개 이하인 전문가가 대부분이라 누산 레지스터(accA/accB/xsum 12개)를 줄여 타일 로드를 4개씩 앞서 발행한다
// (unroll 4 → 워프당 비행 중 바이트 ↑, 메모리 지연 은닉). 활성 행이 5개 이상이면 둘째 패스(blockIdx.y 하위 비트 1)가 나머지를 맡는다.
template <int T, int NW>
__device__ __forceinline__ void q4_gemv_tier_rows4(const float* __restrict__ x, const uint32_t* __restrict__ streams,
                                                   const __half* __restrict__ s_row, float* __restrict__ y, int N,
                                                   int K, float unit, unsigned mask, const int* xo, const int* yo,
                                                   float* red /* smem [NW][16][4] */) {
  typedef Q4Tier<T> TR;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int blk = blockIdx.x;
  const int tc = K >> 4;
  const Q4Step sa = q4_make_step<T>(lane);
  const Q4Step sb = q4_make_step<T>(lane + 32);
  const float cen = TR::centre();
  const float cfl = floorf(cen);
  const float frac = cen - cfl;
  const float cmag = 8388608.0f + cfl;
  const int c0 = (lane & 3) * 4;
  float accA[4], accB[4], xsum[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) { accA[m] = 0.f; accB[m] = 0.f; xsum[m] = 0.f; }
  const uint32_t* base = streams + (size_t)blk * tc * TR::W;
#pragma unroll 4
  for (int j = warp; j < tc; j += NW) {
    const uint32_t* tile = base + (size_t)j * TR::W;
    const uint32_t ra = q4_decode_step<T>(tile, sa);
    const uint32_t rb = q4_decode_step<T>(tile, sb);
    const float wa0 = q4_byte_raw<0>(ra) - cmag, wa1 = q4_byte_raw<1>(ra) - cmag;
    const float wa2 = q4_byte_raw<2>(ra) - cmag, wa3 = q4_byte_raw<3>(ra) - cmag;
    const float wb0 = q4_byte_raw<0>(rb) - cmag, wb1 = q4_byte_raw<1>(rb) - cmag;
    const float wb2 = q4_byte_raw<2>(rb) - cmag, wb3 = q4_byte_raw<3>(rb) - cmag;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      if ((mask >> m) & 1u) {
        const float4 xv = q4_ldx4(x + xo[m] + (size_t)j * 16 + c0);
        accA[m] = fmaf(wa0, xv.x, fmaf(wa1, xv.y, fmaf(wa2, xv.z, fmaf(wa3, xv.w, accA[m]))));
        accB[m] = fmaf(wb0, xv.x, fmaf(wb1, xv.y, fmaf(wb2, xv.z, fmaf(wb3, xv.w, accB[m]))));
        xsum[m] += (xv.x + xv.y) + (xv.z + xv.w);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    accA[m] = fmaf(-frac, xsum[m], accA[m]);
    accB[m] = fmaf(-frac, xsum[m], accB[m]);
    accA[m] += __shfl_xor_sync(0xffffffffu, accA[m], 1);
    accA[m] += __shfl_xor_sync(0xffffffffu, accA[m], 2);
    accB[m] += __shfl_xor_sync(0xffffffffu, accB[m], 1);
    accB[m] += __shfl_xor_sync(0xffffffffu, accB[m], 2);
    if ((lane & 3) == 0) {
      red[(warp * 16 + (lane >> 2)) * 4 + m] = accA[m];
      red[(warp * 16 + (lane >> 2) + 8) * 4 + m] = accB[m];
    }
  }
  __syncthreads();
  for (int t = threadIdx.x; t < 16 * 4; t += NW * 32) {
    const int row = t >> 2;
    const int m = t & 3;
    if ((mask >> m) & 1u) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) sum += red[(w * 16 + row) * 4 + m];
      const int n = blk * 16 + row;
      y[yo[m] + n] = sum * unit * __half2float(__ldg(s_row + n));
    }
  }
}

// grid = (N/16, 128): blockIdx.y = 2·슬롯 + 패스. 패스 p는 활성 행 목록의 [4p, 4p+4)번째를 맡는다(없으면 종료).
template <bool SHARED_X, int NW>
__device__ __forceinline__ void q4_moe_gemv_m4_body(const float* __restrict__ x, const uint64_t* __restrict__ tb_streams,
                                                    const uint64_t* __restrict__ tb_srow,
                                                    const uint32_t* __restrict__ tb_tier,
                                                    const float* __restrict__ tb_unit, const int* __restrict__ uids,
                                                    const unsigned int* __restrict__ umask,
                                                    const int* __restrict__ n_uniq, const int* __restrict__ top_ids,
                                                    float* __restrict__ y, int N, int K) {
  __shared__ int xo[4], yo[4];
  __shared__ float red[NW * 16 * 4];
  const int u = blockIdx.y >> 1;
  const int pass = blockIdx.y & 1;
  if (u >= *n_uniq) return;
  const int e = uids[u];
  const unsigned int full = umask[u];
  if (__popc(full) <= 4 * pass) return;
  // 이 패스의 행 목록(오름차순 4개)
  unsigned int rest = full;
  for (int i = 0; i < 4 * pass; ++i) rest &= rest - 1u;  // 앞 4개 제거
  unsigned int mask4 = 0;
  if (threadIdx.x < 4) {
    unsigned int r2 = rest;
    for (int i = 0; i < (int)threadIdx.x; ++i) r2 &= r2 - 1u;
    if (r2 != 0) {
      const int m = __ffs(r2) - 1;
      int slot = 0;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (top_ids[m * 8 + k] == e) slot = k;
      }
      xo[threadIdx.x] = SHARED_X ? m * K : (m * 8 + slot) * K;
      yo[threadIdx.x] = (m * 8 + slot) * N;
    }
  }
  {
    unsigned int r2 = rest;
    for (int i = 0; i < 4 && r2 != 0; ++i) { mask4 |= 1u << i; r2 &= r2 - 1u; }
  }
  __syncthreads();
  const uint32_t* st = reinterpret_cast<const uint32_t*>(tb_streams[e]);
  const __half* sr = reinterpret_cast<const __half*>(tb_srow[e]);
  const float unit = tb_unit[e];
  switch (tb_tier[e]) {
    case 0: q4_gemv_tier_rows4<0, NW>(x, st, sr, y, N, K, unit, mask4, xo, yo, red); break;
    case 1: q4_gemv_tier_rows4<1, NW>(x, st, sr, y, N, K, unit, mask4, xo, yo, red); break;
    case 2: q4_gemv_tier_rows4<2, NW>(x, st, sr, y, N, K, unit, mask4, xo, yo, red); break;
    case 3: q4_gemv_tier_rows4<3, NW>(x, st, sr, y, N, K, unit, mask4, xo, yo, red); break;
    case 4: q4_gemv_tier_rows4<4, NW>(x, st, sr, y, N, K, unit, mask4, xo, yo, red); break;
    case 5: q4_gemv_tier_rows4<5, NW>(x, st, sr, y, N, K, unit, mask4, xo, yo, red); break;
    default: q4_gemv_tier_rows4<6, NW>(x, st, sr, y, N, K, unit, mask4, xo, yo, red); break;
  }
}

#define Q4_MOE_GEMV_M4(NAME, SHARED, NW)                                                                     \
  extern "C" __global__ void __launch_bounds__(NW * 32, 4) qwen4_moe_gemv_m4_##NAME##_w##NW(                 \
      const float* __restrict__ x, const uint64_t* __restrict__ tb_streams,                                 \
      const uint64_t* __restrict__ tb_srow, const uint32_t* __restrict__ tb_tier,                           \
      const float* __restrict__ tb_unit, const int* __restrict__ uids, const unsigned int* __restrict__ umask, \
      const int* __restrict__ n_uniq, const int* __restrict__ top_ids, float* __restrict__ y, int N,        \
      int K) {                                                                                              \
    q4_moe_gemv_m4_body<SHARED, NW>(x, tb_streams, tb_srow, tb_tier, tb_unit, uids, umask, n_uniq, top_ids, y, N, K); \
  }

Q4_MOE_GEMV_M4(gu, true, 4)

Q4_MOE_GEMV_M4(dn, false, 2)

Q4_MOE_GEMV_M4(dn, false, 4)

template <bool SHARED_X, int NW>
__device__ __forceinline__ void q4_moe_tc_body(const float* __restrict__ x, const uint64_t* __restrict__ tb_streams,
                                               const uint64_t* __restrict__ tb_srow,
                                               const uint32_t* __restrict__ tb_tier,
                                               const float* __restrict__ tb_unit, const int* __restrict__ uids,
                                               const unsigned int* __restrict__ umask, const int* __restrict__ n_uniq,
                                               const int* __restrict__ top_ids, float* __restrict__ y, int N, int K) {
  __shared__ int xo[8], yo[8];
  __shared__ float red[NW > 1 ? NW * 32 * 8 : 1];
  const int u = blockIdx.y;
  if (u >= *n_uniq) return;
  const int e = uids[u];
  const unsigned int mask = umask[u];
  if ((int)threadIdx.x < 8) {
    const int m = (int)threadIdx.x;
    int xoff = 0, yoff = 0;
    if ((mask >> m) & 1u) {
      int slot = 0;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (top_ids[m * 8 + k] == e) slot = k;
      }
      xoff = SHARED_X ? m * K : (m * 8 + slot) * K;
      yoff = (m * 8 + slot) * N;
    }
    xo[m] = xoff;
    yo[m] = yoff;
  }
  __syncthreads();
  const uint32_t* st = reinterpret_cast<const uint32_t*>(tb_streams[e]);
  const __half* sr = reinterpret_cast<const __half*>(tb_srow[e]);
  const float unit = tb_unit[e];
  switch (tb_tier[e]) {
    case 0: q4_moe_tc_run<0, NW>(x, st, sr, y, N, K, unit, mask, xo, yo, red); break;
    case 1: q4_moe_tc_run<1, NW>(x, st, sr, y, N, K, unit, mask, xo, yo, red); break;
    case 2: q4_moe_tc_run<2, NW>(x, st, sr, y, N, K, unit, mask, xo, yo, red); break;
    case 3: q4_moe_tc_run<3, NW>(x, st, sr, y, N, K, unit, mask, xo, yo, red); break;
    case 4: q4_moe_tc_run<4, NW>(x, st, sr, y, N, K, unit, mask, xo, yo, red); break;
    case 5: q4_moe_tc_run<5, NW>(x, st, sr, y, N, K, unit, mask, xo, yo, red); break;
    default: q4_moe_tc_run<6, NW>(x, st, sr, y, N, K, unit, mask, xo, yo, red); break;
  }
}

#define Q4_MOE_TC_KERNEL(NAME, SHARED, NW)                                                             \
  extern "C" __global__ void __launch_bounds__((NW) * 32)                                             \
      qwen4_moe_gemv_tc_##NAME##_w##NW(const float* __restrict__ x, const uint64_t* __restrict__ tb_streams, \
                                       const uint64_t* __restrict__ tb_srow,                           \
                                       const uint32_t* __restrict__ tb_tier,                           \
                                       const float* __restrict__ tb_unit, const int* __restrict__ uids, \
                                       const unsigned int* __restrict__ umask,                         \
                                       const int* __restrict__ n_uniq, const int* __restrict__ top_ids, \
                                       float* __restrict__ y, int N, int K) {                           \
    q4_moe_tc_body<SHARED, NW>(x, tb_streams, tb_srow, tb_tier, tb_unit, uids, umask, n_uniq, top_ids, y, N, K); \
  }

Q4_MOE_TC_KERNEL(gu, true, 2)

Q4_MOE_TC_KERNEL(gu, true, 4)

Q4_MOE_TC_KERNEL(gu, true, 8)

Q4_MOE_TC_KERNEL(dn, false, 2)

Q4_MOE_TC_KERNEL(dn, false, 4)

Q4_MOE_TC_KERNEL(dn, false, 8)
