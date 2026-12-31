// `fitq2_mma16_sm86` — FITQ2 MMA M=16 융합·그룹·split-K partial.
// fitq2_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 fitq2_common.cuh.
// 호스트는 `cubin_registry::SPLIT_GROUPS`로 `fitq2_sm86` 그룹의 모듈 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "fitq2_common.cuh"

// grid(N/128, S, 1), block(256), M<=16, N%128==0. part 배치는 split-K GEMV와 같다
// ([M,S,N]) → fitq2_gemv_splitk_finish_kernel(grid(N/128,M))로 합산·역회전.
extern "C" __global__ void __launch_bounds__(256, 3) fitq2_mma_m16_splitk_partial_kernel(
    const void* streams, const int8_t* a, const float* scales, const int* sums, float* part,
    u32 N, u32 K, u32 M, u32 code_id, u32 S) {
    __shared__ alignas(16) int sa[2][16][36];
    __shared__ alignas(16) u32 spack[2][8 * (8 * 48 + 4)];
    FQ2_DISPATCH(code_id, fq2::m16_splitk_body, streams, a, scales, sums, part, N, K, M, S, sa, spack);
}

// grid(N/128, S, 1), block(256), M=1..16 공용, W%4==0, N%128==0, K%128==0.
extern "C" __global__ void __launch_bounds__(256, 3) fitq2_mma_m16_fused_kernel(
    const void* streams, const float* rows, const u32* out_signs,
    const int8_t* a, const float* scales, const int* sums,
    float* y, float* part, u32* counters,
    u32 N, u32 K, u32 M, u32 code_id, float unit, u32 rot_out, u32 S) {
    __shared__ fq2::M16FusedSmem sm;
    FQ2_DISPATCH(code_id, fq2::m16_fused_body,
        streams, rows, out_signs, a, scales, sums, y, part, counters, N, K, M, unit, rot_out, S, blockIdx.x, blockIdx.x, sm);
}

// 혼합 비트율 FITQ 2.0 그룹 융합 m16 (Q+G+K+V 4개→1런치, Gate+Up 2개→1런치, M=1..16 공용 → AR==Spec).
// 블록마다 소속 투영의 code_id로 1회 FQ2_DISPATCH → 워프 분기 0, K/V 저-N tail effect 제거.
extern "C" __global__ void __launch_bounds__(256, 3) fitq2_mma_m16_fused_group_kernel(fq2::Fitq2GroupArgs args) {
    __shared__ fq2::M16FusedSmem sm;
    u32 gx = blockIdx.x;
    u32 p = args.count - 1;
    for (u32 i = 0; i + 1 < args.count; ++i) {
        if (gx < args.d[i + 1].tile_begin) { p = i; break; }
    }
    const fq2::Fitq2GroupDesc& desc = args.d[p];
    u32 local_bx = gx - desc.tile_begin;
    FQ2_DISPATCH(desc.code_id, fq2::m16_fused_body,
        desc.streams, desc.rows, desc.out_signs,
        args.a, args.scales, args.sums,
        desc.y, args.part, args.counters,
        desc.N, args.K, args.M, desc.unit, desc.rot_out, args.S, local_bx, gx, sm);
}
