# DS_SM86 HANDOFF (FITQ E2E 배선 — `feat/fitq-e2e-wire`)

## 1. 현재 상태
- 브랜치 `feat/fitq-e2e-wire` (base `feat/fitq-only` `9f0d7bc`).
- FITQ E2E 추론 경로 연결 완료:
  - `crates/ds-cuda/src/fitq_weights.rs`: `.fitq` 타깃/드래프터 VRAM 로더
    (단일 compact 업로드, lm_head plain8 202112행 패딩, 레이어 pre-norm +1 BF16
    보정, selector 코드북 plain8→BF16 디코드).
  - `crates/ds-cuda/src/fitq_gpu_exec.rs`: LM-head logit scale/softcap 상수 및
    드래프터 스크래치 레이아웃 헬퍼.
  - `crates/ds-cuda/src/muse_gpu_exec.rs`: `MuseLayerBindings.fitq_enabled`로
    52L 프로젝션/Norm/SwiGLU 호출을 `fitq_sm86.cu` 7개 커널로 디스패치,
    기존 SWA/Global/트리 어텐션·KV 경로는 그대로 재사용. `fitq_sm86.cu` 미수정.
    임베딩(무가중 RMSNorm) 및 LM-head(`output_multiplier`×softcap) 후처리,
    FITQ DFlash2 드래프터 5L/fc/conv_proj/selector 배선.
  - `crates/ds-models/src/engine.rs`: `.fitq` 적재, `--drafter-path`/`DS_DRAFTER_PATH`,
    `DS_EMBED_ON_HOST=1` 호스트 임베딩, `online_collect` verify 훅(try_push).
  - `crates/ds-server/src/main.rs`: `.fitq` 자동 감지 + sibling tokenizer 로드 +
    `--drafter-path` CLI.
- 검증 (Linux 서버 GPU0 RTX 3090):
  - `cargo test --workspace --offline` 403 PASS, 경고 0.
  - 실물 `Muse-Glimmer-1.5-30B-FITQ-t4/model.fitq` +
    `DFlash2-FITQ-t2/drafter.fitq` (VRAM 임베딩) 로드 후 포트 18096에서
    한국어/JSON/Python T=0 정상 출력, U+FFFD 0.
  - `DS_EMBED_ON_HOST=1` + `DFlash2-FITQ-t4/drafter.fitq` 조합도 ready/생성 확인.
  - `DS_ONLINE_COLLECT=1`에서 verify 표본 shard 생성 확인.
  - `:8096` 운영 서버 원복 완료 (`CUDA_VISIBLE_DEVICES=0 DS_SPEC_DECODE=1`,
    `/health 200 ready=true`, GPU1 무접촉).

## 2. 확정된 결정
- FITQ GEMM/Norm/SwiGLU는 `fitq_sm86.cu` 원 시그니처만 사용(커널 수정 금지).
- Muse sandwich pre-norm(1+w)은 적재 시 pre-norm 가중치에 +1 BF16 보정으로 맞춤.
- LM-head는 plain8 `fitq_plain8_mma_kernel` + `fitq_logit_scale_softcap_kernel`.
- 드래프터 selector 코드북(plain8 룩업)은 적재 시 CPU에서 BF16으로 디코드.

## 3. 실패한 시도 (재시도 금지)
- 호스트 임베딩 경로에서 러프 임베딩만 업로드 → 문맥 붕괴(무가중 RMSNorm 누락).
  호스트 경로에서도 RMSNorm(eps=1e-5) 적용으로 해결.
- 트리 eager 경로의 `embed_tokens_device`를 호스트 모드에서 직접 호출 → 주소 1
  읽기(misaligned). 공용 `engine_embed_tokens`로 통합 후 해결.
- 드래프터 prefill을 64행으로 두면 탭 캡처 경로(>32행)와 어긋남 →
  FITQ 세션 배치 프리필 32행 상한으로 조정.

## 4. 다음 할 일
- NVFP4 레거시 경로는 E2E 패리티 확인 후 다음 단계에서 일괄 절단.
- FITQ decode 성능 최적화(현재 M=1/검증 그래프 경로 스모크 위주).
- 참조 파일: `crates/ds-cuda/src/fitq_weights.rs`, `fitq_gpu_exec.rs`,
  `crates/ds-cuda/src/muse_gpu_exec.rs`, `crates/ds-models/src/engine.rs`.
