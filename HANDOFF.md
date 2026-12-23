# HANDOFF (2026-12-24 · 통합 검증 중단)

## 현재 상태
- `feat/release-pack-2026-12-24`에 OpenAI 호환·Near-VRAM 희소 디코드·선별 비전 수정 통합. main 병합 금지 상태.
- 로컬 오프라인 테스트 357 통과, 1 제외, 경고 0. 서버 cubin 9개·132함수 spill 0 B, 릴리스 빌드 경고 0.
- 게이트 1: 8개 응답 UTF-8 내용 동일. 게이트 2: 추출 정확도 실패. 게이트 3·4 미실행.

## 확정된 결정
- `multirow` 실험 제외, 비전 수정 두 항목만 선별 적용. 지정 커널 차이에 multirow 0줄.
- GPU0 290W 및 `/tmp/gpu3090.lock`, GPU1 무접촉. 시험 서버 18096만 사용.

## 실패한 시도
- 비반복 한국어 문서 입력 57,154 토큰, needle 위치 약 45%: 예산은 정확했으나 `ORION-7392-SEOUL`을 `ORION-7 392-SEOUL`로 출력. 모델 출력 변형 원인은 미확인.
- 동일 요청 `engine_round_ms=29.7002`; 희소 그래프 capture/replay 로그 확인. 정확도 실패로 통합 중단.

## 다음 할 일
- 팀장에게 실패 보고 후 정확도 원인을 조사하고, 교정 승인 범위에 따라 별도 재검증한다.
- `crates/ds-models/src/engine.rs`, `crates/ds-cuda/src/vision.rs`, `README.md` 참조.
