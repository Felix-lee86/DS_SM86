# HANDOFF (2026-12-24 · 통합 검증 진행)

## 현재 상태
- `feat/release-pack-2026-12-24`에 OpenAI 호환·Near-VRAM 희소 디코드·비전 메모리 수정을 통합했다.
- 로컬 테스트와 서버 4대 게이트 검증 및 main 병합은 아직 미완료다.

## 확정된 결정
- `multirow` 실험은 제외하고 비전 수정 두 항목만 선별 적용한다.
- GPU0은 290W 및 `/tmp/gpu3090.lock`을 준수하고 GPU1은 사용하지 않는다. 시험 서버는 18096만 사용한다.

## 실패한 시도
- 없음.

## 다음 할 일
- `cargo test --workspace --offline --quiet` 및 커널 차이 감사 후 브랜치를 푸시한다.
- 서버 별도 worktree에서 4대 게이트를 검증하고 전부 통과한 경우에만 main을 병합한다.
- `crates/ds-models/src/engine.rs`, `crates/ds-cuda/src/vision.rs`, `README.md`를 참조한다.
