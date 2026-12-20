# HANDOFF — DS_SM86 (Phase 3-4 embed_lmhead + MuseVramWeights·launch_layer 실연동 머지 완료)

## 현재 상태
- `kernels/sm86/embed_lmhead.cu` + `embed_ref.rs` + `cubin_registry` (KERNEL_COUNT=12) 머지 완료.
- `MuseVramWeights::load_from_pack` + `GenerationArena` 선할당 + 52층 `MuseGpuSession::launch_layer` 실연동 및 `/health`·`/metrics` `weights_loaded`/`vram_weights_bytes` 노출 머지 완료.

## 다음 할 일
- Linux RTX 3090에서 `build_sm86_cubins.sh` (8개 `.cu` 19개 함수 spill 0 확인) + `cargo build --release` + 실제 19.27GB `Muse-Glimmer-1.5-30B-NVFP4.basalt` 4중 격리 VRAM 업로드 및 52층 실 커널 포워드 E2E 검증.
