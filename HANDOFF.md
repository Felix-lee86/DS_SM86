# HANDOFF — DS_SM86 (Muse 52층 launch_layer 700 원인 감사·수정 완료)

## 현재 상태
- `fix/muse-launch-layer-illegal-addr` 브랜치에서 실제 RTX 3090 `CUDA_ERROR_ILLEGAL_ADDRESS(700)` 원인 전수 감사·수정 완료.
- 근본 원인: `q_heads=52`(q_dim 6656) 오설정으로 O-proj가 `k=6656`을 읽어 실제 `attn_output` 행폭(`k=4096`)을 초과해 VRAM 버퍼 밖을 읽음.
- `MuseExecConfig`/engine Q 차원을 32헤드×128=`MUSE_Q_DIM=4096`으로 정렬하고, 융합 `attn_qgkv [Q|gate|K|V]` 행 오프셋(Q=0, K=2·q_dim, V=2·q_dim+kv_dim)으로 Q/K/V packed/scales 포인터 분리.
- attention/rope/kv_append 커널 데이터 타입을 GEMV BF16 출력·O-proj BF16 입력과 정합(BF16) 및 레이어 종류별 Q/K 버퍼 선택 수정(Global은 RoPE 미적용 K/V 경로).
- `launch_layer` 진입 시 필수 포인터 non-null + 아레나 범위(scratch/kv/pinned) + far_at/ctx 검증 가드 추가, compose에서 KV/Pinned 범위 및 far 용량 검증.
- 단위 테스트 추가: QGKV 융합 오프셋, 가드 null/범위 거부, 커널 인자 ABI 개수.
- `cargo test --workspace --offline` 전 크레이트 PASS (ds-core 86, ds-cuda 115, ds-models 24, ds-pack 2, ds-server 15).

## 확정된 결정
- 실제 `.basalt` v2 형상: hidden 6656, Q 32헤드×128=4096, KV 2헤드×128=256, `attn_qgkv` rows 8704(Q/gate/K/V), `attn_output` [4096,6656].
- 커널 ABI 인자 개수/타입(Ptr/I32/F32)은 launch args와 일치 확인(6/7/8/11/14/15/7).
- `meta.toml`의 stale 값(vocab 131072, heads 52)은 이번 수정 범위 밖이며 후속 정리 대상.

## 실패한 시도
- 없음.

## 다음 할 일
- Linux RTX 3090에서 실제 `.basalt` v2 4중 격리 업로드 + `/v1/chat/completions` 52층 E2E 정상 응답(코드 700 소멸) 재검증.
- `meta.toml` 및 `loader.rs` 구 스키마(`attn_q/k/v`, vocab 131072) 정합화 후속 작업.
