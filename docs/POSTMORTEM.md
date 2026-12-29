# 돌쇠엔진 (`DS_SM86`) 영구 오답노트 (`POSTMORTEM.md`)

> **규칙 (필독):** 모든 팀장·워커는 **CUDA 커널 작성·엔진 수정·성능 최적화·벤치 실행 전에 반드시 이 문서와 영역별 개발 일지를 먼저 읽고**, 이미 겪은 실패·반증된 가설을 절대 되풀이하지 않는다.
> - **영역별 누적 개발 일지 (2026-12-29부터 3분리 누적):**
>   - Dense 모델 전용: [`docs/DEVLOG_DENSE.md`](DEVLOG_DENSE.md)
>   - MoE 모델 전용: [`docs/DEVLOG_MOE.md`](DEVLOG_MOE.md)
>   - SM86 CUDA 커널 전용: [`docs/DEVLOG_KERNEL.md`](DEVLOG_KERNEL.md)

---

## 1. CUDA 커널 · 메모리 대역폭 · SM86 최적화 오답

| # | 저지른 실수 / 반증된 가설 | 실제 원인 & 1차 실측 결과 | 반드시 지켜야 할 정답 (레퍼런스) |
|---|---|---|---|
| **C1** | **FITQ `input_major` 레이아웃에 비연속 스트라이드 GEMV 작성** (`fitq2_gemv_splitk_partial_kernel`) | `input_major`는 `(kb 고정, r/16 연속)`인데 연속 스레드 `t&7`을 `kb`로 쪼개 **240 KB 점프 로드(Coalescing 붕괴)** → 유효 대역폭 `558 GB/s` (3090의 59%)로 추락. 초창기 FITQ 1.0 개발 때도 겪었던 동일 실수 재발. | **반드시 기존 검증 커널 참조:** `kernels/sm86/fitq_sm86.cu` (`fitq_packed_t4_mma_kernel`, `635~800+ GB/s`) 및 `kernels/sm86/fitq2_prefill_sm86.cu` (`__shfl_sync` 16행 타일 공유). 워프 32스레드가 동일 `kb` 인접 타일을 128B 병합 로드 + 셔플 공유. |
| **C2** | **내부 루프에서 `code_id` 런타임 `switch` 호출** (`load_row`) | 15종 코덱 런타임 분기로 ALU·레지스터 폭증, 루프 언롤 불가 (`3.75bpw` AR `115`, `1.75bpw` AR `70~80` 저비트 역전). | **커널 진입 시 1회만 `FQ2_DISPATCH` + 컴파일타임 `load_row_t<CODE>`** 적용 (`fitq2_sm86.cu`). `3.75bpw` AR `115→142.7`, `1.75bpw` `75→154`로 즉시 해결. |
| **C3** | **RTX 3090 프리필에 `cuBLAS FP16×FP16→FP32` 1방 도입 시도** (`PF_FQ2_F16=1`) | GeForce RTX 3090 `FP16-acc32` 천장은 **71 TFLOPS** (vs **`INT8 TC 284 TOPS` 4배!**). 실측 `5,586 → 5,165 tok/s` 순손해 + 16K/32K FP16 활성 반올림으로 토큰 분기. | **프리필은 무조건 `INT8 TC` (`mma.m16n8k32.s8`) 경로**만 사용. FP16 cuBLAS 재도입 금지. |
| **C4** | **`MT=32` 2블록/SM 또는 `MT=64 __launch_bounds__(256,2)` 강제** | `MT=32` (119 regs, 2블록/SM)은 16K `5,943 < 6,086 tok/s`로 오히려 느림(128-K당 MMA 밀도·W 재사용이 지배). `MT=64 (256,2)`는 dense `56 B` / grouped `3,504 B` spill 발생. | `MT=64` + **L2 M-타일 그룹 스위즐(G=8)** 유지. 모든 커널 **`STACK 0 · SPILL 0 · STL 0 · LDL 0`** 절대 엄수. |
| **C5** | **매 128-K 블록마다 글로벌 `scales`/`sums` 동기 `__ldg` 조회** | 128-K마다 MMA 파이프라인이 300~500 cycle 스톨. | MMA 직전 `scales`/`sums` 선발행 또는 `cp.async` SMEM 더블버퍼 선적재 + 단일 `__syncthreads()`. |
| **C6** | **기존 융합 커널을 무시하고 비융합·중복 메모리 왕복 방치** | ① FITQ2 `gdn_qkv/z`에 `defer=true`를 넘겨 인라인 H128을 끄고 별도 `rht_out` 2회(200MB 왕복) 실행. ② HC 80회에 `xn`/`gate_rot` 8192 f32 왕복(108GB+). ③ Muse `unpack_s8` 복사 왕복 + 동일 `sign_in` 중복 A8 양자화. | FITQ 1.0 검증 융합 패턴(`qwen4_prefill_sm86.cu` `pf_hc_up_mix_i8`, `fitq_sm86.cu` `fitq_fast_*`)을 먼저 읽고, 동일 `sign_in` A8 공유·인라인 H128·단일 커널 융합 우선 설계. |
| **C7** | **`exact` BF16 `lm_head`에 Hybrid SVD Shortlist 미연결** | `Muse FITQ2-K6`에서 `draft_svd=false`로 떨어져 매 드래프트 스텝마다 `2.5 GiB` BF16 `lm_head` (`3.02 ms/회`)를 통째로 읽어 `round_ms`가 `79.6 ms` (v1 `27.4 ms`의 3배)로 폭증. | `lm_head` 포맷(`plain8`·`t4`·`exact BF16`)에 무관하게 `lmhead_svd512.bin` (93 MiB) Stage 1 + Stage 2 선택 내적 연결. |
| **C8** | **Muse FITQ2 Spec `round_ms` 79.6 ms를 `exact` BF16 `lm_head`(3 ms) 탓으로 단정** | 2026-12-26 실측: split-K GEMV 재작성으로 AR 1스텝 38.9→33.65 ms가 돼도 Spec round는 80.5 ms 그대로 → round의 지배항은 **검증창 M=16 `fitq2_mma_s8_b128_kernel`(q4_mma_body)**. 또 `lmhead_svd512.bin`은 t4 `lm_head`의 `sign_in`/FHT 회전 공간에서 만든 Vt라 BF16 head에 그대로 못 붙인다(t4 `sign_in` 벡터 필요). | round 개선은 먼저 `nsys`로 M=16 검증 커널 시간부터 잰다. SVD 연결은 t4 `lm_head` `sign_in`을 SVD 파일에 함께 저장(또는 BF16 공간 Vt 재생성) 후 진행. |
| **C9** | **`fitq2_mma_s8_b128_kernel` (`q4_mma_body`)이 `grid.y = ceil(M/8)`로 `M=16` 검증창에서 W를 DRAM에서 2번 읽음** | `Muse FITQ2-K6` (`17.6 GB`) `M=16` 검증창이 `blockIdx.y=0,1` 2개 블록으로 쪼개져 **`35.2 GB`를 읽어 `round_ms 80.5 ms`** (AR `33.65 ms`의 2.4배!)로 폭증. | **`M=1..16`을 단일 블록에서 `W` 딱 1회만 디코드하고 `A[0..7]`·`A[8..15]` 2타일 연속 MMA (`W` DRAM 읽기 1/2!)** + `rot_out=128` 저-N split-K로 82 SM 포화. |
| **C10** | **Dense 30B 대형 프리필(`M=2048`)에 패킹 직독(`pf_dense_packed`) 또는 비병합 쓰기 `unpack_s8` 적용** | ① 패킹 직독은 `M/64=32`개 M-타일이 모두 `fq6` 디코드 ALU를 **32배 중복 실행**해 INT32 파이프 병목(`1,282~1,539 < 1,718 t/s`). ② `unpack_s8`에서 읽기만 병합하고 쓰기를 행 스트라이드 `K`로 분산하면 `470→579 ms` 악화. | **Dense 대형 프리필은 `sh[16][9]` SMEM 전치로 읽기·쓰기 모두 128B 풀-버스트 병합하는 `fitq2_unpack_s8_fast_kernel`로 1회만 언팩** 후 고속 GEMM 소비. |
| **C11** | **Dense 30B FITQ 2.0 프리필(`rot_in=rot_out=128`)을 수제 `block-128` 커널로만 실행** | 매 128-K마다 `32×(I2F+FSUB+FMA)`로 Tensor Core가 50% 유휴(`115 TOPS`, `1,695 t/s` — `MT=128` 16워프/SM도 동일 천장) vs FITQ 1.0 `cuBLAS INT8 IMMA` (`230+ TOPS`, `3,031 t/s`). | **대형 프리필(`rows >= 48`, `rot_in/out in {1,128}`)은 `RHT-128 + Per-Row A8` + `unpack_s8_fast` + 인플레이스 `cuBLAS INT8` + 1-Pass 융합(`QGKV`·`Gate+Up→SwiGLU`·`O→PostNorm+FfnNorm`)** 사용 (`1,695→2,724 t/s`, 3/3 `EXACT-MATCH`). 디코드(`M<=16`)는 exact `block-128` 유지(`AR==Spec` 4/4). |
| **C12** | **검증창 `m16`에서 `mma(A=W, B=Act)` + 별도 `splitk_finish` + `M=1` GEMV 분리** | `mma(A=W, B=Act)`는 `tile_row` 16B를 4회 `__shfl_xor_sync`로 재배치·`A` 로드 4배·`scales/sums` 2배 + `C=9/11` `window` 8회 SMEM 로드 + `splitk_finish` 416회(`1.94 ms`)로 `m16`이 `26.5 ms` (`452 GB/s`), `M=1` GEMV는 `24.5 ms` (`35.9 t/s`)에 정체. | **전치 `mma(A=Act[16×32], B=W[8×32])`(셔플 0회) + `KB_STRIDE=8*W+4` 뱅크 패딩 + `C=9/11` 3워드 무분기 디코드 + `fitq2_mma_m16_fused_kernel`(`M=1..16` 공용, Gate/Up `S=1` 직결, `S>=2` `atom.inc` 고정순서 에필로그, `CTAS=246`)** 로 Spec `51.9→28.2~28.6 ms` (`-45%`), AR `35.9→45.9 t/s` (`+27.6%`), `AR==Spec` 4/4 동시 달성. |
| **C13** | **타깃 LM-head에만 `plain8_lmhead_m16` (`1.58 ms`)을 연결하고 드래프터 폴백(`fitq_linear_from_bf16`)에는 `linear_f32` (`7.33 ms`) 방치** | `DS_DRAFT_SVD_HEAD=0`·`lmhead_svd512.bin` 부재·`topkp=true` (`DS_DDTREE=0`) 폴백 시 드래프터가 C9 오답 커널(`fitq2_mma_s8_b128`)을 타 매 라운드 `+6.6 ms` (`28.8→35.4 ms`) 회귀. | 신규 고속 커널 도입 시 **타깃 경로뿐 아니라 드래프터·샘플링(`T>0`)·폴백 호출 지점 전체를 전수 grep**해 동일 고속 경로(`plain8_lmhead_m16`)로 일괄 연결. |
| **C14** | **SM86 기본 64 KB SMEM에서 `div_ceil(246, tiles)`로 2웨이브 초과 + `__shfl_xor_sync(0xffffffffu)` 앞 레인별 조기 `return`** | ① `29,440 B` SMEM 커널의 SM86 기본 1-웨이브 상한은 `82×2=164 CTA`여서 `CTAS=246` 시 `Q+G+K+V(68×4=272)`·`O/down(52×5=260)`가 2웨이브로 넘쳐 `+0.4~1.3 ms` 손해. ② `plain8_lmhead_m16` 1-Pass argmax에서 `t=lane&3`별 `tok>=M` 조기 `return` 후 `__shfl_xor_sync(0xffffffffu)` 진입 시 `M=1` 영구 데드락. | ① 2-CTA/SM 1-웨이브 정렬 `DS_FITQ2_SPLITK_CTAS=136` (`68×2=136`, `52×3=156 ≤ 164`)로 Spec `27.15~27.76 ms`·AR `46.67 t/s` 달성. ② 워프 셔플(`0xffffffffu`)은 전 32레인 무조건 수렴 후 쓰기만 `tok < M` 가드. |

---

## 2. 정확성 · `AR == Spec` · 실모델 스키마 오답

| # | 저지른 실수 | 실제 원인 & 영향 | 반드시 지켜야 할 정답 |
|---|---|---|---|
| **A1** | **`M=1` AR과 `M=8/16` Spec 검증창이 서로 다른 GEMM/GEMV 커널 사용** | FP32 누적 순서 1 ULP 차이가 40~52층 누적되어 근접 로짓에서 top-1/2 역전 → `AR ≠ Spec` 분기 (FITQ1 `3.20bpw` `2/4`, FITQ2 초기 `0/3`, Muse `FITQ2-K6` `3/4`). | **AR `M=1`도 검증창과 동일 커널·동일 고정 K-분할 합산 순서(`step_verify_ar_graph` / `M=1..16` 공용 MMA) 사용.** |
| **A2** | **`M=1` 인플레이스 GDN (`ar_inplace`) 도입** | `AR == Spec` 4/4 전부 깨뜨림(20~60토큰 뒤 분기), 속도 이득도 없음. | 도입 금지 (`f729a1c`에서 제거 완료). |
| **A3** | **합성 2층 테스트만 믿고 실모델 스키마 미검증** | 실모델 `Muse FITQ2-K6`에서 ① `lm_head`가 `exact` BF16, ② `model.vision_*`의 `role`이 `native`(3.58 GiB VRAM 폭탄), ③ `A8` 스크래치가 `M=256` 고정(426행 초과 시 CUDA 700 OOB 크래시), ④ 24GB 원클릭 OOM 전부 터짐. | **모든 신규 포맷·아키텍처는 반드시 실모델 1종 이상으로 `compute-sanitizer` + 32K+ 프리필 + 6대 축 실기 검증 후에만 완료 인정.** |
| **A4** | **Phase 0 단위테스트만으로 C99 스펙 0-비트 감사 생략** | `FqCode::delta()` `Fq3p5` 누락(`0` 반환), `decode_fq_ring` 비규격 링(`fq5/112`) 허용 버그가 단위테스트를 통과함. | 코덱/양자화 구현 시 반드시 공식 참조(`check_spec_20.py` C99) 대비 **0-비트 일치 + 부정 테스트** 선행. |
| **A5** | **FITQ 2.0 `tokenizer.json` 부재 시 가짜 내장 토크나이저로 조용히 폴백** | `Morrowmake` FITQ 2.0 팩은 `tiktoken.model`만 포함 → 가짜 폴백으로 정상 기동된 것처럼 보이나 출력 완전 붕괴. | `tokenizer.json` → `tiktoken.model` 네이티브 로드 → 대형 모델 누락 시 즉시 명시적 에러 반환. |

---

## 3. 호스트 메모리 · I/O · 아키텍처 · 운영 오답

| # | 저지른 실수 | 실제 원인 & 영향 | 반드시 지켜야 할 정답 |
|---|---|---|---|
| **H1** | **38 GB 호스트 `mmap` (PLE)에 `Advice::Random` (`MADV_RANDOM`) 누락** | 리눅스 커널 기본 128 KB 순차 readahead가 4 KB 랜덤 조회마다 **32배 읽기 증폭** 유발 → 처음 보는 무작위 본문 프리필이 `6.7K → 1.6~4.2K`로 반토막, 디코드 `round 12 → 33 ms`. | 호스트 대형 `mmap` (`fitq2_pack.rs`, `fitq_pack.rs`)에 반드시 `#[cfg(unix)] mmap.advise(Advice::Random)` 적용 + TLC NVMe(`/projects/scratch/models`) 배치. |
| **H2** | **새 요청 시작 시점에 Pageable `Vec<u8>`로 직전 32K KV 동기 D2H** | `archive_vram_prefix_to_ram`이 새 2K 요청의 `prefill_secs`에 **226 ms** 패널티 → 2K 콜드 프리필 `3,103 → 2,364 t/s` 급락. | `PinnedBuf` + 별도 CUDA 스트림·CPU 스레드로 **디코드 중 비동기 백그라운드 D2H 오버랩** (`330d1fa`, `3,031~3,137 t/s` 회복). |
| **H3** | **12GB 모델에 단순 Zero-Copy PCIe MoE 오프로드 적용** (`feat/qwen4-12g-offload`) | 캐시·CPU 연산 없이 12층 전체를 PCIe로 쌩으로 긁어 디코드 `22~48 t/s`, 프리필 `2.4K`로 실사용 불가. | 12GB는 저비트 풀 상주(`1.75bpw` 오프로드 0층, AR `154` / 프리필 `7.1K`), 100B+ 초거대 모델은 **VRAM Hot-Expert 최대집적 + 미스만 CPU SIMD 병렬 오버랩(12 KB H2D) + 내장 투기적 디코더** 구조로 설계. |
| **H4** | **"VRAM 풀 상주 안 되니 불가능" 식 레거시 단정 / "돌아가니 됐다" 안일한 완료 보고** | 1차 물리 계산·`nsys` 대역폭 효율 검증 없이 성급한 포기 또는 v1보다 느린 미완성 상태 릴리스 시도. | **한계 단정 전 반드시 1차 물리 계산·실측.** **v1 대비 대역폭·속도 하나라도 뒤처지면 절대 완료·릴리스하지 말고 "왜?"를 파고들어 근본 해결.** |
| **H5** | **외부 사용자 상대경로 엣지케이스·워커 툴 경로·벤치 조건 누락** | ① `--model model.fitq` 빈 `parent()`, `~/...` 틸드 미확장. ② Windows `git archive` CRLF로 Linux `.sh` 실패. ③ 워커 지시에 서버 `cargo`/`nvcc` PATH 누락으로 탐색 7분 낭비. ④ 청크 2048 vs 4096 혼동, `DS_SPEC_DECODE=1` 미지정, 워밍업 전 콜드 페이지폴트 혼입. | ① 빈 `parent()`→`"."`, `~/` 확장. ② 서버 전송 시 `git -c core.autocrlf=false archive`. ③ 모든 워커 지시 최상단에 서버 툴·모델 PATH 고정 블록 명시. ④ 벤치는 동일 청크(`4096`)·`DS_SPEC_DECODE=1`·워밍업 명시. |
