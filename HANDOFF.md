# HANDOFF (2026-12-24 · 통합 검증 중단)

## 현재 상태
- `feat/release-pack-2026-12-24`에 OpenAI 호환·Near-VRAM 희소 디코드·선별 비전 수정 통합. main 병합 금지 상태.
- 로컬 오프라인 테스트 357 통과, 1 제외, 경고 0. 서버 cubin 9개·132함수 spill 0 B, 릴리스 빌드 경고 0.
- 게이트 1: 8개 응답 UTF-8 내용 동일. 게이트 2: Dense 대조 재검증 실패. 게이트 3·4 미실행.

## 확정된 결정
- `multirow` 실험 제외, 비전 수정 두 항목만 선별 적용. 지정 커널 차이에 multirow 0줄.
- GPU0 290W 및 `/tmp/gpu3090.lock`, GPU1 무접촉. 시험 서버 18096만 사용.
- 변경된 게이트 2 기준은 Dense·Sparse 응답 동일, 영문 식별자·예산 정확 추출, 지연 30.5ms 이하 및 희소 그래프 캡처·재생 모두 요구한다.

## 실패한 시도
- 최초 요청 57,154 토큰: `ORION-7392-SEOUL`을 `ORION-7 392-SEOUL`로 출력해 정확도 실패.
- 재구성 문서에 영문 식별자 추가 후 Dense·Sparse 동일 요청(57,176 토큰, SHA-256 `de75edaadb44bd1b5b36227ca808b50e561060a08cf320003edd74d3e59b8051`) 비교: 둘 다 세 항목을 찾지 못했고 응답 전문도 다름.
- Sparse 29.7817ms 및 position 57176 희소 그래프 capture/replay 확인. 추출 실패 원인은 미확인.

## 다음 할 일
- 팀장에게 대조 실패를 보고하고, 정확도 원인 및 재시험 조건을 별도로 결정한다.
- `crates/ds-models/src/engine.rs`, `crates/ds-cuda/src/vision.rs`, `README.md` 참조.
