# HANDOFF — DS_SM86 (Muse v2 실제 텐서 스키마 계약 수정 완료)

## 현재 상태
- `crates/ds-cuda/src/muse_weights.rs`를 실제 19.27GB `Muse-Glimmer-1.5-30B-NVFP4.basalt` v2 스키마에 맞춰 수정·커밋(`63f88f4`)·푸시 완료.
- 전역 5개(`token_embd.weight/scale`, `output.weight/scale`, `output_norm.weight`) + 52층×17개 텐서(융합 `attn_qgkv`·`attn_output`, `post_attention_norm`, `post_ffw_norm`, FFN `.scale`/`.input_scale` 포함) = 889개 매핑.
- GGUF `[ne0, ne1]` 형상 및 256B 정렬 VRAM 총량 `15,670,900,224 B`(14.595 GiB, 23,040 MiB 예산 내) 검증.
- `MuseLayerBindings`에 융합 QGKV·post norm·F32 scale/input_scale 포인터 바인딩 추가.
- `cargo test --workspace --offline` 전 크레이트 PASS (ds-core 86, ds-cuda 112, ds-models 24, ds-pack 2, ds-server 15).

## 확정된 결정
- `MUSE_VOCAB_SIZE=202,112`(논리 202,048을 128행 타일로 0 패딩), Q 헤드 32·head_dim 128 기준 `q_dim=4096`, `qgkv_rows=8704`.
- NVFP4_PLANES는 `[payload elems/2][scales elems/16]` 연속 배치, scale 타일은 128행×4그룹 전제로 검증.
- 실제 추론 필수 텐서만 매핑하고 vision/dflash/drafter 텐서는 제외.

## 실패한 시도
- 없음. `rustfmt` 전 파일 적용 시 `muse_gpu_exec.rs`의 무관한 라인까지 변경되어 원복 후 해당 블록만 재적용.

## 다음 할 일
- Linux RTX 3090에서 실제 `.basalt` v2 4중 격리 VRAM 스트리밍 업로드 및 52층 실 커널 포워드 E2E 검증.
- 후속으로 `meta.toml`의 stale 값(vocab 131072, heads 52) 및 커널/엔진의 Q치수(4096)·QGKV 융합 소비 경로 정합화 필요.
