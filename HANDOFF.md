# Muse 30B M=1 CUDA Graph 연결 — 2026-12-21 (feat/phase5-muse-cuda-graph)

## 현재 상태
- Near KV(`far_needed=false`, `rows=1`) M=1 디코드 1스텝(임베딩 → 52층 → 최종 norm/LM-head 커널)을 CUDA Graph로 1회 캡처(`cuStreamBeginCapture_v2`/`cuGraphInstantiateWithFlags`)하고, 이후 고정 디바이스 `positions`/`token_ids`만 H2D 갱신 후 `cuGraphLaunch`로 재생한다.
- 로짓 D2H와 스트림 동기화는 그래프 밖에서 수행한다. `DS_CUDA_GRAPH=0` 또는 캡처/재생 실패 시 기존 eager 경로로 폴백하며, 가중치 적재/아레나 세대 변경 시 그래프를 폐기·재캡처한다.
- 캡처 불가 스칼라(`kv_append`의 위치/슬롯, SWA/Global attention의 `committed_len`)는 커널이 고정 디바이스 `positions`에서 읽도록 센티널(-1) 계약을 추가했다.
- `CompletionStats`, `/metrics`(`ds_sm86_cuda_graph_hits/captures`), telemetry(`cuda_graph_hits/captures`), stats JSON에 카운터를 노출한다.
- 로컬 Windows `cargo test --workspace --offline` 257/257 PASS(88+125+27+2+15). nvcc가 없어 cubin 컴파일은 mock 모드이며, Linux nvcc 빌드는 CI에서 검증 필요.

## 확정된 결정
- 그래프 범위는 D2H 직전까지(임베딩 커널 + 52층 + 최종 norm/LM-head 커널). 매 스텝 `token_ids`/`positions`/`ancestor_mask` H2D + GraphLaunch + logits D2H sync.
- 커널 ABI는 `kv_append_int8_kernel`에 `positions` 포인터를 추가(12인자). eager 경로는 양수 pos/committed_len 그대로, 그래프 경로는 -1 센티널로 device positions 유도.
- 그래프 상태는 `GraphStateMachine`(GraphBucket::M1)과 아레나 세대를 사용하고, `CudaGraphExec`는 소유 이동 전제로 `Send` 구현.
- 그래프 재사용은 세션/요청 간 유지하되 `load_vram_weights` 시 폐기한다. `debug_trace`(`DS_DEBUG_LOGITS`) 스텝은 eager로 실행한다.

## 실패한 시도
- Windows 로컬 `cargo fmt --all --check`는 기존 미포맷 파일 다수로 실패하며, 전체 포맷 적용은 범위 밖이라 하지 않았다.

## 다음 할 일
- Linux 서버에서 nvcc sm_86 cubin 빌드(변경된 `kv_stage.cu`/`attn_sm86.cu` 포함) 및 실제 3090에서 eager 대비 로짓/생성 일치·그래프 카운터·`DS_CUDA_GRAPH=0` 폴백 검증.
- 팀장 검토 후 PR/병합·CI/CD 판단. 관련 파일: `crates/ds-cuda/src/{driver,muse_gpu_exec}.rs`, `crates/ds-models/src/engine.rs`, `crates/ds-server/src/main.rs`, `kernels/sm86/{kv_stage,attn_sm86}.cu`.
