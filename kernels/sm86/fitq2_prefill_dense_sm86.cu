// `fitq2_prefill_dense_sm86` — FITQ2 프리필 Dense GEMM(언팩/패킹 직독).
// fitq2_prefill_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 fitq2_prefill_common.cuh.
// 호스트는 `cubin_registry::SPLIT_GROUPS`로 `fitq2_prefill_sm86` 그룹의 모듈 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "fitq2_prefill_common.cuh"

// Dense: grid(N/128, ceil(M/MT)), block(256). 블록 순서를 M 타일 8개 묶음 단위로 재배열해(그룹 스위즐)
// 동시에 도는 블록들이 같은 W 타일을 L2에서 공유하게 한다(W가 L2 6 MiB보다 크면 M 타일마다 DRAM 재독).
template<u32 MT>
FQ2_INLINE void dense(const int8_t* w, const float* rows, const u32* signs, const int8_t* a,
    const float* scales, const int* sums, float* y, u32 N, u32 K, u32 M, u32 code, float unit, u32 rot) {
    __shared__ uint4 buf[2*fq2p::STAGE<MT>];
    constexpr u32 G = 8;
    u32 tn = gridDim.x, tm = gridDim.y, L = blockIdx.y*tn + blockIdx.x;
    u32 first = (L/(G*tn))*G, gs = min(tm-first, G), r = L%(G*tn);
    fq2p::gemm<false,MT>(buf,w,rows,signs,a,scales,sums,y,N,K,M,code,unit,rot,nullptr,0,r/gs,first+r%gs);
}

extern "C" __global__ void __launch_bounds__(256) fitq2_pf_dense_kernel(
    const int8_t* w, const float* rows, const u32* signs, const int8_t* a,
    const float* scales, const int* sums, float* y, u32 N, u32 K, u32 M,
    u32 code, float unit, u32 rot) {
    dense<64>(w,rows,signs,a,scales,sums,y,N,K,M,code,unit,rot);
}

extern "C" __global__ void __launch_bounds__(256) fitq2_pf_dense_packed_kernel(
    const void* w, const float* rows, const u32* signs, const int8_t* a,
    const float* scales, const int* sums, float* y, u32 N, u32 K, u32 M,
    u32 code, float unit, u32 rot) {
    __shared__ uint4 buf[2*fq2p::STAGE<64>];
    FQ2_DISPATCH(code, dense_packed, buf,w,rows,signs,a,scales,sums,y,N,K,M,unit,rot)
}
