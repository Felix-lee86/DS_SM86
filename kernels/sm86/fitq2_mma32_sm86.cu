// `fitq2_mma32_sm86` — FITQ2 MMA M=32 융합·그룹.
// fitq2_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 fitq2_common.cuh.
// 호스트는 `cubin_registry::SPLIT_GROUPS`로 `fitq2_sm86` 그룹의 모듈 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "fitq2_common.cuh"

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
