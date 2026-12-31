// `qwen4_fitq_moe_sm86` — Qwen4 MoE GEMV·TC M16.
// qwen4_fitq_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 qwen4_fitq_common.cuh.
// 호스트는 `cubin_registry::SPLIT_GROUPS`로 `qwen4_fitq_sm86` 그룹의 모듈 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "qwen4_fitq_common.cuh"

// 전문가 8개 동시 packed GEMV. grid = (N/16, 8 슬롯), block = NW*32. 슬롯 s의 전문가 = ids[s].
// 포인터 테이블 SoA(streams/s_row/tier/unit)에서 슬롯별 mixed-tier(t2..t6)를 분기 디스패치한다.
// SHARED_X: gate_up(8전문가 공유 입력 1벡터) / !SHARED_X: down(슬롯별 입력 [8, K]).
template <bool SHARED_X, int NW>
__device__ __forceinline__ void q4_moe_gemv_body(const float* __restrict__ x, const uint64_t* __restrict__ tb_streams,
                                                 const uint64_t* __restrict__ tb_srow,
                                                 const uint32_t* __restrict__ tb_tier,
                                                 const float* __restrict__ tb_unit, const int* __restrict__ ids,
                                                 float* __restrict__ y, int N, int K) {
  const int slot = blockIdx.y;
  const int e = ids[slot];
  const uint32_t* st = reinterpret_cast<const uint32_t*>(tb_streams[e]);
  const __half* sr = reinterpret_cast<const __half*>(tb_srow[e]);
  const float unit = tb_unit[e];
  const float* xs = SHARED_X ? x : x + (size_t)slot * K;
  float* ys = y + (size_t)slot * N;
  switch (tb_tier[e]) {
    case 0: q4_gemv_tier_at<0, 1, NW>(xs, st, sr, ys, N, K, 1, unit, 0); break;
    case 1: q4_gemv_tier_at<1, 1, NW>(xs, st, sr, ys, N, K, 1, unit, 0); break;
    case 2: q4_gemv_tier_at<2, 1, NW>(xs, st, sr, ys, N, K, 1, unit, 0); break;
    case 3: q4_gemv_tier_at<3, 1, NW>(xs, st, sr, ys, N, K, 1, unit, 0); break;
    case 4: q4_gemv_tier_at<4, 1, NW>(xs, st, sr, ys, N, K, 1, unit, 0); break;
    case 5: q4_gemv_tier_at<5, 1, NW>(xs, st, sr, ys, N, K, 1, unit, 0); break;
    default: q4_gemv_tier_at<6, 1, NW>(xs, st, sr, ys, N, K, 1, unit, 0); break;
  }
}

#define Q4_MOE_GEMV(NAME, SHARED, NW)                                                                  \
  extern "C" __global__ void __launch_bounds__(NW * 32, 1) qwen4_moe_gemv_##NAME##_w##NW(              \
      const float* __restrict__ x, const uint64_t* __restrict__ tb_streams,                            \
      const uint64_t* __restrict__ tb_srow, const uint32_t* __restrict__ tb_tier,                      \
      const float* __restrict__ tb_unit, const int* __restrict__ ids, float* __restrict__ y, int N,    \
      int K) {                                                                                         \
    q4_moe_gemv_body<SHARED, NW>(x, tb_streams, tb_srow, tb_tier, tb_unit, ids, y, N, K);              \
  }

Q4_MOE_GEMV(gu, true, 4)

Q4_MOE_GEMV(gu, true, 8)

Q4_MOE_GEMV(gu, true, 16)

Q4_MOE_GEMV(dn, false, 2)

Q4_MOE_GEMV(dn, false, 4)

Q4_MOE_GEMV(dn, false, 8)

Q4_MOE_GEMV(dn, false, 16)

// 6) MoE Tensor Core M≤16: 활성 토큰 압축(≤8이면 1패스=M8과 동일, >8인 5%만 L2에서 2패스 → spill 0 B 보장).
// grid = (N/32, 128), block = NW*32.
template <bool SHARED_X, int NW>
__device__ __forceinline__ void q4_moe_tc_m16_body(const float* __restrict__ x, const uint64_t* __restrict__ tb_streams,
                                                   const uint64_t* __restrict__ tb_srow,
                                                   const uint32_t* __restrict__ tb_tier,
                                                   const float* __restrict__ tb_unit, const int* __restrict__ uids,
                                                   const unsigned int* __restrict__ umask,
                                                   const int* __restrict__ n_uniq, const int* __restrict__ top_ids,
                                                   float* __restrict__ y, int N, int K) {
  __shared__ int xo_all[16], yo_all[16];
  __shared__ float red[NW * 32 * 8];
  const int u = blockIdx.y;
  if (u >= *n_uniq) return;
  const int e = uids[u];
  const unsigned int full_mask = umask[u];
  const int n_act = __popc(full_mask);
  if ((int)threadIdx.x < 16) {
    const int m = (int)threadIdx.x;
    if ((full_mask >> m) & 1u) {
      const int idx = __popc(full_mask & ((1u << m) - 1u));
      int slot = 0;
#pragma unroll
      for (int k = 0; k < 8; ++k) if (top_ids[m * 8 + k] == e) slot = k;
      xo_all[idx] = SHARED_X ? m * K : (m * 8 + slot) * K;
      yo_all[idx] = (m * 8 + slot) * N;
    }
  }
  __syncthreads();
  const uint32_t* st = reinterpret_cast<const uint32_t*>(tb_streams[e]);
  const __half* sr = reinterpret_cast<const __half*>(tb_srow[e]);
  const float unit = tb_unit[e];
  const uint32_t tier = tb_tier[e];
  const int npass = (n_act > 8) ? 2 : 1;
  for (int p = 0; p < npass; ++p) {
    const int cnt = min(8, n_act - p * 8);
    const unsigned int mk = (cnt == 8) ? 0xFFu : ((1u << cnt) - 1u);
    const int* xo = xo_all + p * 8;
    const int* yo = yo_all + p * 8;
    switch (tier) {
      case 0: q4_moe_tc_run<0, NW>(x, st, sr, y, N, K, unit, mk, xo, yo, red); break;
      case 1: q4_moe_tc_run<1, NW>(x, st, sr, y, N, K, unit, mk, xo, yo, red); break;
      case 2: q4_moe_tc_run<2, NW>(x, st, sr, y, N, K, unit, mk, xo, yo, red); break;
      case 3: q4_moe_tc_run<3, NW>(x, st, sr, y, N, K, unit, mk, xo, yo, red); break;
      case 4: q4_moe_tc_run<4, NW>(x, st, sr, y, N, K, unit, mk, xo, yo, red); break;
      case 5: q4_moe_tc_run<5, NW>(x, st, sr, y, N, K, unit, mk, xo, yo, red); break;
      default: q4_moe_tc_run<6, NW>(x, st, sr, y, N, K, unit, mk, xo, yo, red); break;
    }
    if (p + 1 < npass) __syncthreads();
  }
}

#define Q4_MOE_TC_M16_KERNEL(NAME, SHARED, NW)                                                                \
  extern "C" __global__ void __launch_bounds__((NW) * 32)                                                     \
      qwen4_moe_gemv_tc_##NAME##_m16_w##NW(const float* __restrict__ x, const uint64_t* __restrict__ tb_streams, \
                                           const uint64_t* __restrict__ tb_srow,                              \
                                           const uint32_t* __restrict__ tb_tier,                              \
                                           const float* __restrict__ tb_unit, const int* __restrict__ uids,   \
                                           const unsigned int* __restrict__ umask,                            \
                                           const int* __restrict__ n_uniq, const int* __restrict__ top_ids,   \
                                           float* __restrict__ y, int N, int K) {                             \
    q4_moe_tc_m16_body<SHARED, NW>(x, tb_streams, tb_srow, tb_tier, tb_unit, uids, umask, n_uniq, top_ids, y, N, K); \
  }

Q4_MOE_TC_M16_KERNEL(gu, true, 2)

Q4_MOE_TC_M16_KERNEL(gu, true, 4)

Q4_MOE_TC_M16_KERNEL(dn, false, 2)

Q4_MOE_TC_M16_KERNEL(dn, false, 4)
