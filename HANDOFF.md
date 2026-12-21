# DS_SM86 HANDOFF (Phase 8-2 완료)

## 1. 현재 상태
- **완료 (Phase 8-2: 최대 깊이 16 동적 `M=32` DDTree + DFlash2 Pairwise Selector):**
  - `spec_decode.rs`: Best-First 최대 힙 동적 DDTree(최대 32노드·깊이 16·조상 비트마스크·`p0+depth` 위치), 무손실 트리 거절 샘플링, greedy 경로 검증, `DS_DDTREE=0` 폴백 토글 추가.
  - `muse_gpu_exec.rs`/`engine.rs`: DFlash2 1회 포워드의 깊이별 Top-K 로그확률 + `dflash_selector_compat_kernel` pairwise 호환성 점수로 DDTree 구성, `M=32` 타깃 eager 검증, 수락 경로만 KV/DFlash2 링 압축 커밋.
  - `gpu_worker.rs`: `MAX_STEP_ROWS=32`(루트 포함), 기존 M=16 체인(`LEGACY_CHAIN_MAX_ROWS=17`)은 `DS_DDTREE=0` 폴백으로 유지.
  - 커널: `dflash_selector_compat_kernel`, `kv_commit_tree_path_kernel` 추가, `embed_lmhead.cu` Top-K 최대 32행 확장.
- **검증 완료:**
  - `cargo test --workspace --offline`: ds-core 99, ds-cuda 172, ds-models 72, ds-pack E2E 2, ds-server 34 — 전부 PASS(컴파일 경고 0).
  - 원격 RTX 3090 Linux `nvcc -O3 -arch=sm_86 -cubin --ptxas-options=-v`: dflash2/kv_stage/embed_lmhead/nvfp4_gemv/attn_sm86 전 커널 `spill 0 B` 확인.

## 2. 확정된 결정
- `M=32` 투영은 `mma_m16_bf16_dispatch`의 `TB=4` 경로(`nvfp4_mma_m16_bf16_kernel`)를 사용하고, N64/K256 cp.async 커널은 기존 `M<=16` 전용을 유지.
- DDTree 검증은 eager 경로로 실행하며 기존 Near M=16 선형 체인 CUDA Graph 경로는 그대로 보존.
- 확률적 트리 검증은 타깃 로짓 + 드래프터 자식 `q`로 호스트 무손실 거절 샘플링, greedy는 GPU 배치 argmax 사용.
- 모든 신규 버퍼(로짓 32행, argmax 132B, 경로 노드 128B, DFlash compat/pinned, KV/tap 캡처 32행)는 로드 시 1회 선할당(추론 중 동적 GPU 할당 0회).

## 3. 실패한 시도 (재시도 금지)
- 점질량(`q=1`) 거절 샘플링, `DS_DFLASH_GRAPH`/`DS_SPLIT_KV` 미프로파일링 기본 ON — 모두 해결/opt-in 처리됨.
- N64/K256 커널의 `M=32` 확장은 `N64Shared.s_x` 2-stage 공유메모리(48KB 초과) 때문에 기각, generic `TB=4` 경로로 통일.

## 4. 다음 할 일
- Linux RTX 3090에서 통합 `main` cubin 빌드 후 `:8096` 재배포·실측(한국어/영어 산문 수락률, JSON/코드 깊이 16, M=1 TG).
- `DS_SPEC_DECODE=1` 환경에서 `DS_DDTREE=1`(기본) vs `DS_DDTREE=0` A/B 실측 및 필요 시 트리 노드/후보 수 튜닝.
