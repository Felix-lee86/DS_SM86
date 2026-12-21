# DS_SM86 HANDOFF (Phase 8-3 완료)

## 1. 현재 상태
- **완료 (Phase 8-3: M=32 DDTree `verify_ms <= 36ms` 가속 기반 + 척추 보존형 트리 + GPU 트리 거절 샘플링 + 단일 CUDA Graph):**
  - `kernels/sm86/nvfp4_gemv.cu`: `nvfp4_mma_m32_n64_bf16[_softcap]_kernel` 추가
    (K_TILE=128, 2-stage SMEM 27,648 B, `s_packed[2][64][20]`·`s_scales[2][64][8]`·`s_x[2][32][16]` XOR 스위즐,
    `u[4]`를 `b=0..3` 루프에서 1개씩 로드, `__launch_bounds__(256,2)`, ptxas spill 0 B·102 regs).
  - `kernels/sm86/embed_lmhead.cu`: 32블록 `lm_head_tree_topk_f32_kernel`(노드별 Top-K <=64 → VRAM 16 KB) +
    1블록 `tree_verify_sample_kernel`(루트부터 GPU 트리 거절 샘플링, 136 B 결과).
  - `kernels/sm86/dflash2.cu`: `dflash_tap_gather_rows_kernel`(GPU D2D 비연속 경로 압축 Gather).
  - `muse_gpu_exec.rs`/`engine.rs`: M=32 전용 N64/K128 디스패치, 로짓 D2H 완전 제거(136 B Pinned),
    GPU D2D Gather KV·DFlash 커밋, M=32 검증창 단일 CUDA Graph 캡처·재생(`GraphBucket::M32`,
    `TreeVerifyMeta` 656 B + `d_tree_*` H2D만 갱신), W8A8/M64 검증 진입 명시 차단.
  - `spec_decode.rs`: 척추 보존형 DDTree 빌더(깊이 1~15 Top-1 직선 체인 15노드 무조건 예약 + 남은 슬롯 Best-First 앞단 배분). `DS_DDTREE` opt-in 유지.
- **검증 완료:**
  - `cargo test --workspace --offline`: ds-core 99, ds-cuda 176, ds-models 77, ds-pack E2E 2, ds-server 34 — 전부 PASS(경고 0).
  - 원격 Linux RTX 3090 `nvcc 12.6 -O3 -arch=sm_86 -cubin --ptxas-options=-v`: sm86 전 커널 컴파일 성공,
    신규 M32/tree/tap 커널 포함 **전 커널 spill 0 B** 확인.

## 2. 확정된 결정
- M=32 검증 투영/LM-head는 전용 `nvfp4_mma_m32_n64_bf16[_softcap]`(K_TILE=128)만 사용하고
  `muse_w8a8_prefill_eligible_for(prefill=false)`·트레이스 validate·`launch_layer_inner`로 W8A8/M64 진입을 3중 차단.
- DDTree 확률 검증은 호스트 로짓 D2H 없이 `Top-K(16KB VRAM) → 1블록 GPU 거절 샘플링 → 136B Pinned D2H`로 완결.
- 수락 경로 노드 인덱스는 GPU 결과 버퍼의 디바이스 포인터를 KV Gather/DFlash 탭 Gather 커널에 직접 전달(H2D 0회).
- M=32 검증 그래프는 greedy/topkp 모드별 1회 캡처(모드 전환 시에만 재캡처), 매 사이클 메타만 H2D 후 단일 `cuGraphLaunch`.
- DDTree 척추는 깊이 1~15 Top-1 체인을 예약하고 나머지 슬롯을 Best-First로 앞단(깊이 1~4)에 배분.

## 3. 실패한 시도 (재시도 금지)
- 26 MB 배치 로짓 D2H 후 호스트 트리 거절 샘플링(Phase 8-2 verify 89~101ms 원인) — GPU 트리 샘플링으로 대체 완료.
- M=32 제네릭 `mma_m16` TB=4 경로(Phase 8-2 퇴행 원인) — 전용 K_TILE=128 N64 커널로 대체.
- `DS_DDTREE` 기본 ON — 실측 통과 전까지 opt-in 유지.

## 4. 다음 할 일
- Linux RTX 3090에서 통합 cubin 빌드 후 `:8096` 재배포·실측(한국어/영어 산문 수락률, JSON/코드 깊이 15~16, `verify_ms<=36ms`, M=1 TG).
- `DS_SPEC_DECODE=1 DS_DDTREE=1` vs `DS_DDTREE=0` A/B 실측 후 `DS_DDTREE` 기본 ON 전환 및 spine 여유 슬롯 튜닝.
