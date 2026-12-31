// `hy41_mla_sparse_sm86` — Hy41 gated MLA 희소 프리필.
// hy41_mla_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 hy41_mla_common.cuh.
// 호스트는 `cubin_registry::SPLIT_GROUPS`로 `hy41_mla_sm86` 그룹의 모듈 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "hy41_mla_common.cuh"

// grid=(H/16, M), block=256. DSA 희소 구간(모든 pos>=2048, ring=0) 프리필: sel[M,512]는 인덱서 선택 풀.
// KV(타일 행 포함)는 실행 전에 캐시에 기록돼 있어야 한다(디코드 커널 staged=0 경로와 같은 키 집합).
extern "C" __global__ void __launch_bounds__(256, 1) hy41_gated_mla_sparse_prefill_kernel(
    const float* q, const float* gate, const float* kv_b, const float* sink,
    const void* cache, const __half* scales, const int* pos, const int* sel, float* out,
    int M, int kv_mode) {
  __shared__ __align__(16) PfSmem sm;
  switch (kv_mode & 7) {
    case 0: mla_prefill<0, true>(sm, q, gate, kv_b, sink, cache, scales, nullptr, sel, pos, out, M, kv_mode, 0); break;
    case 1: mla_prefill<1, true>(sm, q, gate, kv_b, sink, cache, scales, nullptr, sel, pos, out, M, kv_mode, 0); break;
    case 2: mla_prefill<2, true>(sm, q, gate, kv_b, sink, cache, scales, nullptr, sel, pos, out, M, kv_mode, 0); break;
    default: mla_prefill<3, true>(sm, q, gate, kv_b, sink, cache, scales, nullptr, sel, pos, out, M, kv_mode, 0); break;
  }
}
