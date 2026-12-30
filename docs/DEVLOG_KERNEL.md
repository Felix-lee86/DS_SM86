# SM86 CUDA 커널 개발 일지 (`DEVLOG_KERNEL.md`) — 교훈 및 사례 정리

> **누적 기록 규칙:** RTX 3090 / 3060 (`sm_86`) CUDA 커널 설계·SASS 감사·대역폭 최적화에서 얻은 **1차 원리 법칙, 검증된 승리 패턴, 반증·기각된 커널 기법**을 본 파일에 누적 기록한다(덮어쓰기 금지).
> - Dense 아키텍처 사례는 [`DEVLOG_DENSE.md`](DEVLOG_DENSE.md), MoE 아키텍처 사례는 [`DEVLOG_MOE.md`](DEVLOG_MOE.md) 참조.

---

## 1. SM86 절대 불변 원칙 (커널 품질 게이트)

1. **전 커널 `STACK 0 B · SPILL 0 B · SASS LDL 0 · STL 0` 필수**
   - `ptxas -v` + `cuobjdump --dump-sass` 전수 감사 통과 없이는 커밋 금지. 레지스터 강제 제한(`__launch_bounds__`로 억지 2블록/SM)이 스필을 유발하면 예외 없이 역행한다(예: `MT=64 (256,2)` 스필 `3,504 B`, `H10 64reg` 스필 `760 B` → `0.59~0.75×` 역행).
2. **하드웨어 천장 수치 암기 (RTX 3090 `sm_86`, 82 SM)**
   - **HBM 대역폭:** 실측 선형 스트리밍 상한 `878~887 GB/s` (PCIe 3.0 x16 `11.5~12.8 GB/s`).
   - **Tensor Core:** **`INT8 IMMA (m16n8k32.s8)` `284 TOPS`** vs `FP16-acc32` `71 TFLOPS` (**4배 차이!**) → 프리필은 무조건 INT8 TC, FP16 cuBLAS 금지.
   - **SMEM & 1-웨이브 CTA:** SM86 기본 64 KB SMEM에서 `~29 KB` 커널의 1-웨이브 상한은 **`82×2 = 164 CTA`**. `CTAS=246`처럼 164를 살짝 넘기면 2웨이브 꼬리가 터지므로 **`CTAS=136` (`⌊82×5/3⌋`)**으로 1-웨이브 정렬한다.
   - **PDL 없음:** SM86에는 Hopper PDL이 없으나, CUDA Graph 내부 커널 간 공백 자체는 `0.1 µs` 중앙값(패스당 `34~38 µs`)으로 매우 작다. 진짜 병목은 커널 간 공백이 아니라 **저그리드 커널 내부의 메모리 병렬도·지연 사슬**이다.
3. **메모리 정렬 및 워프 수렴 계약**
   - **`u64` (`Key*`, `unsigned long long`) 포인터는 반드시 8바이트 정렬(`next_multiple_of(8)`)** — `hy41_exec.rs::run_attn_wide`에서 홀수 `sub × count` (`120,021 tok → count=30,005`)가 4B 정렬로 떨어져 `CUDA 716 MISALIGNED_ADDRESS`로 컨텍스트를 영구 오염시킴 (`838fa72` 해결).
   - **`__shfl_xor_sync(0xffffffffu)` 앞 레인별 조기 `return` 절대 금지** — `M=1`에서 영구 데드락 발생(`C14`). 전 32레인 수렴 후 전역 쓰기만 가드.
   - **정수 내적의 순서 무관성 활용:** split-K나 워프 분할을 해도 정수 내적(`dp4a`/IMMA) 결과를 스레드/에필로그에서 **기존 고정 순서로 FP32 누산**하면 `AR==Spec` 0-비트 동치를 유지할 수 있다 (`3c7ce0f`).

---

## 2. 검증된 SM86 승리 패턴 (재사용 레퍼런스)

| 패턴 | 대표 커널 (`kernels/sm86/`) | 핵심 원리 | 실측 효과 |
|---|---|---|---|
| **컴파일타임 코덱 디스패치** | `fitq2_sm86.cu` (`FQ2_DISPATCH` + `load_row_t<CODE>`) | 내부 루프 런타임 `switch` 제거, 루프 언롤 활성화 | `3.75bpw` AR `115→142.7`, `1.75bpw` `75→154` |
| **전치 MMA + `m16_fused` + 1-웨이브** | `fitq2_sm86.cu` (`fitq2_mma_m16_fused_kernel`) | `mma(A=Act[16×32], B=W[8×32])` 셔플 0 + `KB_STRIDE=8*W+4` 뱅크 패딩 + `M=1..16` 공용 + `CTAS=136` | Muse Spec `51.9→27.15ms`, AR `35.9→46.7 tok/s`, `AR==Spec 4/4` |
| **협력형 `cp.async` 3단 + SM 균형 CTA + 그룹 1런치** | `fitq2_sm86.cu` (`fitq2_q4d_{stream,stream2,split}`, `q4d_moe8/moe2`) | 워프당 16행 타일, `kb`마다 CTA 연속 타일을 `cp.async` 3단 협력 적재(배리어 1) + rot별 CTA 크기 분리(rot128 8W, 대형 rot0 2W) + 동일 입력 1런치(`qkv+z`, `q+k+v+idx`, `gate+up`, `PLE k+v`) | Qwen4 Dense 합 **AR `-42.6%` / Verify `-43.9%`**, 노드 `-131`, AR GPU `-603µs`, Verify `-679µs`; MoE Verify 추가 `-672µs` (비트 차이 0) |
| **스트림 분할 선행 로드** | `fitq2_sm86.cu` (`fitq2_hc_up_mix4`) | 16 CTA 후로드 → 64 CTA(열16×스트림4)로 분할해 `W·xn` 선행 로드, 마지막 CTA가 고정 순서 평균 | HC `up_mix` M1 `10.1→8.4µs`, M8 `12.4→10.7µs` (비트 동일) |
| **에필로그 1-Pass 융합** | `fitq2_mma_s8_b128_kg`, `plain8_lmhead_m16` argmax, `pf_gdn_gate_quant` | 로짓/활성 전역 왕복 대신 `lm_head`·`gate` 에필로그에서 `fma`/argmax/H128+A8 인라인 처리 | `KO-Gate` 오버헤드 `~0µs`, `H2` `-39µs`/`-30노드`, Muse argmax `25.8 MB` 왕복 제거 |
| **`sh[16][9]` SMEM 전치 언팩** | `fitq2_prefill_sm86.cu` (`fitq2_unpack_s8_fast_kernel`) | `input_major` 읽기·행 쓰기 모두 128B 풀-버스트 병합 | Dense 대형 프리필 `cuBLAS INT8` 직결 (`3,097 tok/s`) |
| **직교 회전 압축 직독 (`H·Hᵀ=I`)** | `hy41_mla_sm86.cu` (`kv_b` fq5 직독) | `16×16` 링 40워드 물리 재배열 + 입력 `c_kv`만 H128 회전 → 기동 역회전·BF16 상주 제거 | `kv_b` `1,008→319 MiB (-689 MiB)`, 초기화 `38×` 단축 |
| **다중 CTA + 4:1 비트동일 트리 선택** | `hy41_indexer_sm86.cu` (`hy41_idx_pf_score/select`) | 행당 단일 CTA(SM 1/82) 제거 → `grid=(V/16,M)` 점수 + 청크 병렬 4:1 트리 Top-512 | 128K 인덱서 M=1 `6.27→0.091 ms (68×)`, 128행 `49.4→6.49 ms (7.6×)` |
| **동일 템플릿 AR 제자리 커밋** | `qwen4_layers_sm86.cu` (`qwen4_gdn_ar_rec_commit_f32`) | 검증 `verify_rec` 본문을 템플릿 공유해 AR 래퍼만 `S` 제자리 기록(`replay` 제거) | AR `-140 µs/토큰` (`291→151 µs`), `AR==Spec` 100% 일치 |

---

## 3. 반증·기각된 커널 시도 (재시도 금지 목록)

| # | 시도한 커널 / 기법 | 실측 결과 | 근본 실패 원인 |
|---|---|---|---|
| **K-F1** | `input_major` 비연속 스트라이드 GEMV (`C1`) | `558 GB/s` (59%) | `kb`를 스레드로 쪼개 240 KB 점프 로드(Coalescing 붕괴) |
| **K-F2** | 프리필 `FP16 cuBLAS` (`C3`) | `5,586→5,165 tok/s` + 토큰 분기 | RTX 3090 `FP16-acc32` 71 TF vs `INT8 TC` 284 TOPS (4배 열세) |
| **K-F3** | `MT=32` 2블록/SM 또는 `MT=64 (256,2)` 강제 (`C4`) | `5,943 < 6,086` / spill `56~3,504 B` | 128-K당 MMA 밀도 하락 및 레지스터 스필 |
| **K-F4** | `Hy4.1` S29 M=1 SIMT `dp4a` GEMV | 단위 단축이나 클린 V `16.92→17.10 ms` 역행 | 소형 `fq4` 205회/토큰 341~369 GB/s 한계, 교체부 합 `-1.24ms` 미달 |
| **K-F5** | `Qwen4` Phase 1 **H3** (`fitq2_q4_moe_b128_swiglu_kernel`) | Spec **`+317.6 µs`**, AR `+35.3 µs` 역행 | `down` N-타일 CTA마다 같은 입력 SwiGLU+RHT+A8 중복 재계산 + SMEM 점유율 하락 |
| **K-F6** | `Qwen4` Phase 1 **H4** (`qwen4_router_top8_fused_m8`) | Spec **`+137.3 µs`**, AR **`+203.8 µs`** 역행 | 512T 블록 + `__threadfence()` + 원자 티켓 동기화 꼬리 + 8워프 가드 유휴 |
| **K-F7** | `Qwen4` Phase 2A `split` 4블록 동시 발행 / `NST=6` | `13.2 → 18.1 µs` 역행 | 과도한 동시 버퍼로 레지스터·SMEM 점유율 붕괴 |
| **K-F8** | `Qwen4` Phase 2B `H10` 프리필 MoE (`c512`): ① `cp.async` 174reg ② 강제 2블록 64reg | ① `-0.6%` 무효 ② 스필 `760 B`, `0.59~0.75×` 역행 | `c512`와 `c2048` 런치당 시간이 `1,094 vs 1,096 µs`로 동일 — 청크당 256전문가 디코드 자체가 지배. 스필 없는 `≤64reg` 소형 타일 설계 전엔 불가 |
| **K-F9** | `Qwen4` Phase 2B MoE/HC 소실험 6종 (K 2그룹 16W, uids 코드순 정렬, down 8W, gate_up 2W, `hc_down` A 재사용, `hc_down+up_mix` 티켓 융합) | `0.92~1.01×` 무효/역행 | MoE M=1은 워프당 16블록 직렬 체인 + 15경로 I-캐시(`no_instruction 5.19`), HC는 전역 왕복 지연 사슬(`long_scoreboard 34.6`)이 지배 |

---

## 4. 차기 커널 연구 레버 (미검증 · 전용 마이크로벤치 선행 필수)
1. **MoE M=1 워프 간 K-분할:** 정수 내적을 워프 간 K로 4분할하고 P1 순서로 누산해 워프당 16블록 직렬 체인을 1/4로 단축.
2. **HC 이웃 커널 에필로그 흡수:** `norm/mix`를 인접 GEMV 에필로그로 흡수해 전역 왕복 사슬 단계 수 자체를 축소.
3. **Gemma 4 `head_dim=512` Global 어텐션 + `raw Wk·x` 재구성:** SM86 SMEM/레지스터 압박을 피하기 위해 SWA(`hd=256`)와 커널 분리, `0 spill` + `ncu` 선검증 필수.

---

## 5. v3.2.0 동시성 Phase 3 — SM86 커널 누적 (2026-12-30, `feat/concurrency-max4` `7b1c01e`)

| 패턴 / 사례 | 커널 (`kernels/sm86/`) | 핵심 원리 | 실측 · 판정 |
|---|---|---|---|
| **`m32` 패킹 직독 융합 MMA** | `fitq2_sm86.cu` (`fitq2_mma_m32_fused(_group)_kernel`) | `m16_fused` 본문 순서 그대로, 가중치 타일 디코드 1회를 16행 타일 2개가 공유(MT=2). `ptxas` 119/102 reg, smem 34,048 B, `spill 0` | `M=33..64`는 m32 32행씩 2회 런치로 가중치 읽기 1/2, S는 M=1 계획과 동일(행별 결과 m16과 비트 동일). **`m64`(MT=4, 256,2)는 128reg 상한에서 spill → 기각** |
| **배치 Spec 검증 어텐션** | `attn_sm86.cu` (`attn_mma_i8_batch_spec_kernel`) | 메타 `i32[48]`(`pos/slot/k`), `committed = pos - k`, 같은 슬롯 스테이징 행만 참조, 기존 `attn_mma_i8_body` 재사용(0 spill) | Muse 배치 Spec `M=B×K≤16` 검증창에 사용. **SWA 링 셀 수 = 창(2048)이라 드래프트 KV 직접 기록 금지** → 스테이징 후 수락분만 `kv_commit_batch_kernel` 슬롯 오프셋 커밋(롤백 복사 `0 B`) |
| **Far 가상 기저 Zero-Copy 5커널** | `qwen4_attn_prep_kv_mrope_far_f32`, `qwen4_attn_prep_kv_batch_slot_far_f32`, `qwen4_attn_qsa_gqa_i8_tc_far_part`, `qwen4_attn_qsa_gqa_i8_tc_batch_slot_far_part`, `pf_attn_tc2_i8_far` | `pos/tk < near_cap`이면 VRAM, `>= near_cap`이면 슬롯 Far Pinned RAM 가상 기저를 그대로 전달(Zero-Copy, 커널 분기 1회). `far_cap == 0`이면 기존 심볼 호출(SASS 100% 동일) | Qwen4 단독 `Near 384K + Far 640K = 1M`, 4슬롯 `Near 32K + Far 992K = 1M×4`, Far 경계 `Near 4096 + Far 4096` 비밀키 `4/4` 누수 0 |
| **반증: `discard.global.L2` (`CCTL.E.RML2`)** | `common_sm86.cu` (`l2_discard`), `ds-cuda::l2_discard` | 128B 단위 discard, 8 MiB 미만 no-op, 안쪽 정렬. dead scratch(청크 입력 emb/ple, DFlash 5탭 concat)에만 연결, 기존 19 cubin BYTE-SAME | Qwen4 8K `6,406.6(on) vs 6,424.0(off)`, Muse 8K `2,873.3 vs 2,872.0 tok/s` → **프리필 이득 없음 실측 반증**. 기본 옵트인 `"0"`(성능 레버로 재시도 금지) |


### v3.2.0 고도화 신규 커널 감사 (`[C4-P27-1/2]`, `2c04abc` · `67f8eb4`, 총 21 cubin 630함수 `spill 0 B`)
| 커널 (`kernels/sm86/`) | `regs` | `smem` | `stack / spill / LDL·STL` | 핵심 원리 & 실측 |
|---|---:|---:|---|---|
| `common_sm86.cu::ds_row_topk_f32` | 29 | ~4 KB | `0 / 0·0 / 0·0` | 행당 1 CTA 8-bit 기수 선택 + 256 비토닉 정렬 + `f64` Z 합산(`4.43e-8` 상대오차), M16 D2H `16.5 KB` → Muse `T0.7 2.68×` / Qwen4 `T0.7 5.94×` |
| `qwen4_dflash_batch_sm86.cu` (`q4db_{conv,prep,attn,select}`) | 19/26/166/38 | ≤32 KB | `0 / 0·0 / 0·0` | `qwen4_dflash_ops.cuh` 산술 공유 + 슬롯별 컨볼루션·링 경계 분리, 단독 cubin 100% BYTE-SAME → Qwen4 `B=4` 엔진 `16.68→12.70 ms` |
| `attn_sm86.cu::attn_mma_i8_unified_kernel` | 183 | 25,472 B | `0 / 0·0 / 0·0` | 기존 13함수 SASS 100% 보존, `meta_stride=64` 래퍼 24줄로 `D≤16` 디코드 처리 + 프리필 `P`행 기존 FA2 재사용 → Muse ITL `103.2→81.5ms` (`M32 51.0ms`) |
| **반증: `512T m64` 패킹 직독 (`C4-P27-3`, 폐기)** | `fitq2_mma_m64_fused(_group)` (`N=128, 512T, 1 blk/SM`, `126/108 regs, 0 spill, 72/72 비트 동일`) | `1 blk/SM` 웨이브 2배(`GateUp 312/82=3.8웨이브`) + 16워프 `sa`(`stride=36` 4-way 뱅크 충돌)·`spack` 2배 중복 수행 | GPU0 단독 실측 `GateUp m32×2 0.676ms vs m64×1 0.959ms (+42% 역행)`, `Down 0.320 vs 0.400ms (+25%)`, 풀 모델 `u64 81.57ms` / `s64 105.2ms` → **폐기·재시도 금지** (향후 도전 시 `128T 4워프 + N_block=64 + sa XOR 스위즐` 별도 구조 필요) |
