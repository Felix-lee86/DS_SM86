# HANDOFF (2026-12-23 스냅샷)

## 현재 상태
- `fix/1m-mid-needle-recall` → `main` 병합 완료(fb7b353), 해당 브랜치 로컬·원격 삭제.
- 1M 3-Needle 4/4 ALL PASS (ALL-3/EARLY/MID/LATE) — Top-K ±1 인접 블록 확장(0a8145b).
- 1M-DEC-128: 135.1 tok/s, 37.9 ms/rnd (v1 대비 675×/224×).
- 보고서 3종(docs/BENCHMARK_REPORT_2026-12-23.html/.md, README.md) 위 수치로 통일. HTML SVG 겹침·잘림 0건(Edge headless).

## 확정된 결정
- MID 경고 배지·각주 제거(초록 PASS). 기존 152.5 tok/s / 34.9 ms는 구 빌드 수치라 폐기.
- 128토큰 wall은 128÷135.1 ≈ 0.95 s 환산값(실측 아님, 표에 환산 표기).
- 표준 게이트(4K/16K/32K, 8/8 LOSSLESS)는 기존 수치 유지.

## 실패한 시도
- 없음.

## 다음 할 일
- 남은 브랜치 `feat/prefill-lossless-diet`, `feat/phase8-4-astra-m32-ddtree-breakthrough` 정리 여부는 팀장 판단.
- untracked `16이면` 파일은 건드리지 말 것.
- Linux `/projects/DS_SM86`은 `main` pull만 수행, ds-server·GPU 사용 금지.
