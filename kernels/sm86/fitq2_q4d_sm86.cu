// `fitq2_q4d_sm86` — FITQ2 q4d split/stream/stream2 (c0..c15).
// fitq2_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 fitq2_common.cuh.
// 호스트는 `cubin_registry::SPLIT_GROUPS`로 `fitq2_sm86` 그룹의 모듈 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "fitq2_common.cuh"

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
