# HANDOFF — DS_SM86 (2026-12-23)

## 1. 현재 상태
- **완료(main Lock-in, RTX 3090 GPU0 단독, GPU1 RTX 3060 무접촉):**
  - **2차 트랙(순수 장문 프리필) 1차 타겟 전 종목 완승 & 2차 추월:** `4K` **2,645.4 tok/s** (`+4.7%`), `16K` **2,497.7 tok/s** (`+5.1%`), `32K` **2,344.6 tok/s** (`+5.5%`, 유지율 88.6% vs AXD 88.0%). `4K→디코드` **415.6 tok/s** 정상.
  - **1차 트랙(무손실 디코드 `sparkDash 8종` Best-of-3) 무퇴행 확인:** `T=0.0` **367.2 tok/s** (`24.94 ms/round`, AXD 323.2 대비 `+13.6%`), `T=0.7` **369.6 tok/s** (`+12.4%`), 순수 AR `M=1` **47.61 tok/s** (`+4.4%`).
  - **치명 버그 완치:** `T=0.7→T=0.0` 전환 시 `tree_verify_graph`가 직선 창에서 `uses_tree_mask=false`로 캡처되던 버그를 `launch_layer_tree_graph_safe`로 수정(`T=0.0↔T=0.7` 교차 후 `AR M=1` 대비 **LOSSLESS 8/8**, `U+FFFD 0`).
  - **안전성 게이트 전량 PASS:** 8 cubin 104함수 **spill 0 B**, `memcheck 0`, `racecheck 0`, 로컬·Linux `cargo test --workspace --offline` **273 PASS / 경고 0**.
  - **`:8096` 정식 운영 중:** `FITQ-t4` + `lmhead_svd512.bin` + `DFlash2-FITQ-t2` + `DS_SPEC_DECODE=1 DS_DDTREE=1 DS_ADAPTIVE_SPEC=0 DS_ONLINE_COLLECT=1`.
- **트랙 ② 질문-우선 선별 프리필 완료 (`c32bac2`/`a26164a`):** `crates/ds-models/src/selective_prefill.rs` (BM25+IDF²+Bigram, 기본 비활성 `DS_SELECTIVE_PREFILL=false`, 명시 활성화 시에만 동작). 1M 생문서 3-Needle 4/4 PASS, 선별 `16,384` 토큰, 총 wall `5.70~5.82s` (체감 `170K+ tok/s`), 64K VRAM 컨텍스트 `19,334 MiB` 사용, 종료 후 GPU0 `1 MiB`/GPU1 `10,726 MiB` 무접촉. 로컬·Linux `cargo test --workspace --offline` **291 PASS / 경고 0**.
- **진행 중:** 없음.

## 2. 확정된 결정
- **프리필 Full-INT8 4배속 FlashAttention-2 (`flash_attn2_prefill_i8_kernel`):** VRAM INT8 KV를 역양자화 없이 SMEM에 적재, `QKᵀ`와 `PV`(V 그룹 스케일을 P에 흡수) 모두 `mma.sync.m16n8k32.s8`(284 TOPS)로 실행. 8워프 × 2-CTA/SM, `sQ`/`sML`/`sO_tail[3]` 배치로 `128 regs`, `48,920 B smem`, `spill 0 B` 달성. (`DS_FLASH_ATTN2_I8=0`으로 FP16 v2 폴백 가능)
- **프리필 GEMM:** `rows >= 48`에서 `fitq_decode_t4_to_i8_kernel`(SMEM 128B 코얼레싱 저장) → `cublasGemmEx(INT8 IMMA, CUBLAS_COMPUTE_32I=72)` → `fitq_i32_epilogue_kernel`(워프당 4행 `s_row` 재사용), 기본 `bs=2048`. (`rows <= 32` 디코드 경로 100% 불변)
- **DFlash2 프리필 커밋:** 아레나 `w8a8_out2_i32`에 마지막 2048토큰 구간 5개 탭만 수집·32행 커밋, 중간 청크 불필요 `lm_head` 생략.
- **드래프터·LM-Head 기본값:** `DFlash2-FITQ-t2` + `lmhead_svd512.bin` (Hybrid Core-16K + Special-2112 + Tail-SVD512), `DS_ADAPTIVE_SPEC=0`.

## 3. 실패한 시도 (재시도 금지)
- `M=32` 트리 확장(이득 음수), `DFlash2-FITQ-t4` 기본 전환(`t2`가 `+5%` 우위), `4 KiB SMEM LUT`·`BN=64 4워프`·`PostNorm 416스레드`(악화/퇴행).
- `FA2_I8` 4워프 × 3-CTA/SM(`grid.z=4`): KV 4중복 로드로 `24.35 ms` 열세(8워프 × 2-CTA/SM `17 ms` 채택).
- `FA2` `Q`에 `LOG2E` 사전 곱셈 후 BF16 반올림: sharp softmax 오차 증폭(`maxerr 0.46`) → `exp2f((s-m)*LOG2E)` 유지.
- 로컬 untracked 파일 `16이면`은 절대 `git add` 금지.

## 4. 다음 할 일
1. **트랙 ② 후속:** `:8096` 정식 서버에서 선택적 활성화 여부·프롬프트 형식(질문 위치) 검증. (`bench_track2_selective_1m.py`)
2. **3차 트랙 후보 — VRAM 경량화(`20.3 → ~16.5 GiB`) + `512K~1M` INT8 KV 검증:** `muse_gpu_exec.rs`, `muse_glimmer.rs`.
3. **능동 드래프터 Phase 3 (오프라인 LoRA 학습·핫스왑).**
