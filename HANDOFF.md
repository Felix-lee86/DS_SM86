# HANDOFF — feat/phase3-muse-vram-loader

## 현재 상태
- 완료: `crates/ds-cuda/src/muse_weights.rs` 신규 구현 및 `lib.rs` export.
- 완료: `MuseTensorMap` — `WeightPack`에서 임베딩/출력/출력 norm 및 52층×9 텐서(471개)의 이름·형상·바이트 크기를 검증하고 256B 정렬 VRAM 오프셋과 NVFP4 `payload`/`scales` 영역을 순수 계산.
- 완료: `MuseVramWeights` — `CudaDriver` + `CUcontext`로 각 텐서를 고정 `DeviceBuf`에 스트리밍 복사하고 52개 `MuseLayerBindings`(투영 7종 packed/scales + attn/ffn norm), 임베딩/LM-head/출력 norm 디바이스 포인터, `vram_bytes` 보관.
- 완료: 23,040 MiB RTX 3090 VRAM 예산 검증(초과 시 `BudgetExceeded`), null 컨텍스트/누락 텐서/형상·바이트 불일치/무CUDA 드라이버 오류 반환.
- 완료: `cargo test --workspace --offline` 전 크레이트 PASS(84+105+20+2+9), 신규 단위 테스트 6개 포함.

## 확정된 결정
- KISS: `.basalt` v2의 NVFP4_PLANES 단일 텐서 안에 `[payload][UE4M3 scales]`가 연속 저장된다는 기존 `basalt_pack`/`ds-models` 계약을 사용해 텐서별 `DeviceBuf` 1개와 scales 상대 오프셋으로 분리 바인딩.
- 텐서 목록/형상 계약은 `MuseShapeSpec` 기본값을 실제 Muse Glimmer 1.5(`6656/19968/52/256KV/16`)로 고정하되, 합성 52층 단위 테스트용으로 축소 spec을 주입 가능.
- 추론 루프 동적 할당 0회: 모든 `cuMemAlloc`/H2D 복사는 `MuseVramWeights::load` 1회에 수행.

## 실패한 시도
- 테스트에서 `serde_json` 직접 사용은 `ds-cuda` 의존성에 없어 컴파일 실패 → 합성 `.basalt` v2 메타 JSON을 문자열로 직접 생성해 해결.
- `Result<CudaDriver, _>::expect_err`는 `CudaDriver: Debug` 미구현으로 실패 → `match`로 오류 추출.

## 다음 할 일
- 없음. `feat/phase3-muse-vram-loader` 커밋·푸시 및 worktree 정리 완료 예정.
- 관련 파일: `crates/ds-cuda/src/muse_weights.rs`, `crates/ds-cuda/src/lib.rs`.
