// `hy41_mla_prefill_sm86` — Hy41 gated MLA 프리필.
// hy41_mla_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 hy41_mla_common.cuh.
// 호스트는 `cubin_registry::SPLIT_GROUPS`로 `hy41_mla_sm86` 그룹의 모듈 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "hy41_mla_common.cuh"

// grid=(ceil(M/16), H), block=256. q/gate/out[M,H,256], pos[M] 연속. staged[M,576] FP32는 pos[0]..pos[0]+M-1
// 위치의 이번 타일 행(SWA). DSA(ring=0)는 staged=nullptr이고 모든 pos<2048(밀집)이어야 한다.
extern "C" __global__ void __launch_bounds__(256, 1) hy41_gated_mla_prefill_kernel(
    const float* q, const float* gate, const float* kv_b, const float* sink,
    const void* cache, const __half* scales, const float* staged,
    const int* pos, float* out, int M, int kv_mode, int ring) {
  __shared__ __align__(16) PfSmem sm;
  switch (kv_mode & 7) {
    case 0: mla_prefill<0, false>(sm, q, gate, kv_b, sink, cache, scales, staged, nullptr, pos, out, M, kv_mode, ring); break;
    case 1: mla_prefill<1, false>(sm, q, gate, kv_b, sink, cache, scales, staged, nullptr, pos, out, M, kv_mode, ring); break;
    case 2: mla_prefill<2, false>(sm, q, gate, kv_b, sink, cache, scales, staged, nullptr, pos, out, M, kv_mode, ring); break;
    default: mla_prefill<3, false>(sm, q, gate, kv_b, sink, cache, scales, staged, nullptr, pos, out, M, kv_mode, ring); break;
  }
}
