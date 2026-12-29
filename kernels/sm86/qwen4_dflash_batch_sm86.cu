// 배치 전용 진입점. 기존 단독 cubin과 분리하고 산술 본문을 공유한다.
#include "qwen4_dflash_ops.cuh"

struct Slot {
    float *rk, *rv;
    int pos, anchor;
};
static_assert(sizeof(Slot) == 24, "Slot ABI");

extern "C" __global__ void __launch_bounds__(256)
q4db_conv(const float* x, const float* dyn, const uint16_t* base, float* out, int doff, int width) {
    if (doff) q4d_conv_body<true>(x, dyn, base, out, doff, width);
    else q4d_conv_body<false>(x, dyn, base, out, doff, width);
}

// grid=(K,18,B). 행 인덱스만 평탄화하고 위치와 링은 슬롯별로 유지한다.
extern "C" __global__ void __launch_bounds__(128)
q4db_prep(const float* q, const float* k, const float* v, const uint16_t* qn,
          const uint16_t* kn, const Slot* slots, int layer, float* qo) {
    const Slot s = slots[blockIdx.z];
    const int offset = layer * Q4D_CAP * 256;
    q4d_qk_prep(q,k,v,qn,kn,s.rk+offset,s.rv+offset,s.pos,qo,blockIdx.z*gridDim.x+blockIdx.x);
}

// grid=(2,64,B), block=32*K. 병합 커널의 8행 버퍼에서 슬롯별로 K행만 사용한다.
extern "C" __global__ void __launch_bounds__(128)
q4db_attn(const float* q, const Slot* slots, int layer, float* part, int bmode) {
    const Slot s = slots[blockIdx.z];
    const int offset = layer * Q4D_CAP * 256;
    const int width = blockDim.x / 32;
    q4d_attn_part(q,s.rk+offset,s.rv+offset,s.pos,part,bmode,width,blockIdx.z*width);
}

// grid=(B). 행 0(앵커)은 LM-head 전에 제외했다.
extern "C" __global__ void __launch_bounds__(512)
q4db_select(const float* cv, const int* ci, const float* hp, const uint16_t* pred,
            const uint16_t* succ, const Slot* slots, int* out, int steps) {
    const int r = blockIdx.x * steps;
    q4d_select_path(cv+r*Q4D_TOPK,ci+r*Q4D_TOPK,hp+r*Q4D_RANK,pred,succ,
                    slots[blockIdx.x].anchor,out+r,steps);
}
