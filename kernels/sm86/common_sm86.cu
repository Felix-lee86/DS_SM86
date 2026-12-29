//! sm_86 공용 소형 커널 팩(C4-P26-1).
//!
//! 기존 19개 커널 소스와 분리해 기존 cubin을 BYTE-SAME으로 유지한다.
//!
//! - `ds_l2_discard_128b`: 128B 정렬 주소 `[base_addr, base_addr + n_lines*128)`의 L2 라인을
//!   PTX `discard.global.L2 [a], 128;`(sm_80+, PTX ISA 7.4)로 무효화한다.
//!   다시 읽지 않을 dead scratch의 dirty 라인이 DRAM으로 write-back되는 것을 막는다.
//!   호출자는 반드시 버퍼 내부로 내림/올림 정렬된 범위만 넘긴다(`crates/ds-cuda/src/l2_discard.rs`).

#include <stdint.h>

extern "C" __global__ void __launch_bounds__(256)
ds_l2_discard_128b(uint64_t base_addr, uint64_t n_lines) {
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_lines; i += stride) {
        const uint64_t p = base_addr + (i << 7);
        asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(p) : "memory");
    }
}
