# DS_SM86 HANDOFF (2026-12-21, Phase7 3순위 B-1)

## 1. 현재 상태
- **완료 (DFlash2 드래프터 단일 CUDA Graph 캡처·재생, `feat/phase7-dflash2-cuda-graph`):**
  - `DflashGpuState`에 `draft_params_dev`(32B 선할당)와 greedy/topkp 모드별 `draft_graphs: [DflashDraftGraphSlot; 2]` 슬롯 추가.
  - `draft()`는 매 창 `anchor`/`position`/`ring_min_pos`와 샘플링 RNG·설정을 그래프 밖에서 async H2D로 갱신한 뒤, 5층 순전파 전체(임베딩→5층→최종 norm→LM-head→샘플링/셀렉터)를 단일 그래프로 `cuGraphLaunch` 재생하고 D2H만 그래프 밖에서 수행.
  - `dflash2.cu`의 `dflash_attn_kernel`(`params[0]=block_pos0`, `params[1]=min_pos`)·`dflash_selector_path_kernel`(`params[2]=anchor`)이 동적 스칼라를 디바이스 포인터에서 읽도록 변경.
  - `DS_DFLASH_GRAPH=0` 또는 `DS_CUDA_GRAPH=0`이면 eager 유지. 캡처/재생 실패 시 모드별 `capture_failed` 래치 후 eager 폴백.
  - `reset_session()`은 그래프 인스턴스 유지(링·탭 상태만 초기화). 가중치 재적재(`load_vram_weights`)에서만 `clear_draft_graphs()`로 해제.
- **검증:**
  - 원격 RTX 3090 서버 `/usr/local/cuda/bin/nvcc -O3 -arch=sm_86 -cubin --ptxas-options=-v`로 `dflash2.cu` 12개 커널 전부 `0 bytes spill stores/loads` 확인.
  - 로컬 `cargo test --workspace --offline` 전 크레이트 PASS: ds-core 90, ds-cuda 166, ds-models 67, ds-pack 2, ds-server 27 (실패 0, 코드 경고 0).
    - 신규 테스트: `dflash_draft_graph_contract_and_dynamic_params`, `dflash_draft_graph_is_cleared_only_on_weight_reload`.
  - 로컬 Windows에는 `nvcc`가 없어 cubin은 build.rs mock 경고만 발생(소스 경고 아님).

## 2. 확정된 결정
- 그래프 슬롯은 greedy/topkp 2모드로 분리하고, 타깃 임베딩/LM-head 포인터·스케일 `DraftGraphKey`가 바뀌면 자동 재캡처한다.
- H2D/D2H·동기화는 그래프에 넣지 않고 스트림 순서로 그래프 앞뒤에 배치해 캡처 제약과 재생 안전성을 지킨다.
- 그래프 실패는 세션을 중단하지 않고 해당 모드만 eager로 폴백한다(재시도 금지 래치).

## 3. 실패한 시도
- 없음.

## 4. 다음 할 일
- RTX 3090에서 `draft()` 그래프 ON/OFF 지연(목표 4~5ms)과 디코드 tok/s 비교 실측.
- `DS_DFLASH_GRAPH=0` 및 greedy/topkp 양쪽 회귀 확인 후 main 통합.
