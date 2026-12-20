# HANDOFF — feat/phase3-muse-gpu-forward

## 현재 상태
- 완료: `ds-server` CLI `--model-path <path>` 추가(CLI > TOML/`DS_MODEL_PATH` 우선순위).
- 완료: `.basalt`/`.ds86`/`.safetensors` 가중치 팩을 `WeightPack::open`으로 감지·로드하고, `.basalt` v2 내장 `tokenizer/tokenizer.json` 섹션을 별도 파일 없이 자동 로드.
- 완료: `InferenceEngine`에 `LoadedPackInfo`(포맷·포맷 버전·텐서 수·총 바이트) 보관/조회(`with_pack_info`, `pack_info`) 추가.
- 완료: `/health`, `/metrics`, 텔레메트리에 실행 백엔드(`cuda_sm86`/`cpu_sim`), 모델 경로, 팩 메타데이터 노출.
- 완료: v2 내장 토크나이저 자동 로드, ds86 팩 메타, health/metrics 노출 단위 테스트 추가.
- 완료: `cargo test --workspace --offline` 전 크레이트 PASS(84+99+20+2+13).

## 확정된 결정
- KISS: 토크나이저/팩 로딩을 `ds-server`의 `load_engine` 한 경로에 모으고, 엔진은 메타 요약만 소유.
- 팩에 내장 토크나이저가 없으면 인접 `tokenizer.json` → 최소 내장 토크나이저 순으로 폴백(서버 기동 보장).

## 실패한 시도
- 없음.

## 다음 할 일
- 없음. `feat/phase3-muse-gpu-forward` 커밋·푸시 및 worktree 정리 대기.
- 관련 파일: `crates/ds-server/src/main.rs`, `crates/ds-models/src/engine.rs`, `crates/ds-models/src/lib.rs`.
