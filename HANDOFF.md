# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷

- **갱신:** 2026-12-26 (로컬 LLM 개발팀 워커 — README 사용자 케이스 분리)

## 1. 현재 상태
- **브랜치 `main` (`3e631ee` v2.2.1) 기반 로컬 커밋 준비:** `README.md`에 흩어져 있던 사용자 케이스·OS×VRAM 프리셋·목적별 실행 예시를 `docs/USER_CASES.md`로 통합하고 `README.md`를 인덱스 중심으로 슬림화(`499 → 371`줄).
- `docs/USER_CASES.md` (196줄): 상단 환경 선택 요약표 + 케이스 ①~⑤(①②③④⑤, 정확도·무손실 옵션) + README 복귀 링크.
- `README.md`: Qwen4/Muse/Quick Start 위치에 1줄 안내 링크와 `## 사용자 케이스별 기동 가이드` 요약 표 추가. 핵심 벤치마크·아키텍처·환경변수·이미지 예시 전부 보존. 정합성 보정 `14종→15종`, `464→472 PASS`, 저장소 구성 `docs/USER_CASES.md` 추가.
- untracked `16이면` 미포함·보존. `git push`·서버 접속 미수행(팀장 감사 후).

## 2. 확정된 결정
- 모든 실측 수치·환경변수·주의사항은 돌쇠엔진 단독 실측 기준 그대로 이관(타사 엔진명·비교 수치 금지).
- README에는 요약 표와 앵커 링크만 두고 상세 표·실행 예시는 `docs/USER_CASES.md` 단독 관리.
- cubin은 15종, `cargo test` 472 passed(CHANGELOG·HANDOFF 기존 기록과 일치 확인).

## 3. 실패한 시도 (재시도 금지)
- 저수락 구간 `lowvram_bench` `max_tokens=200`은 Muse 추론만으로 소진되어 `content` 빈 문자열 → `reasoning_content` 병행 비교 필요.
- T=0 trial 간 `EN-json` 추론 문구 1건 변동(A 단독에서도 재현), best-of-2 비교 시 7/8.

## 4. 다음 할 일
- 팀장 감사 후 `main` 푸시·서버 배포 진행(팀장 담당).
- 참고 파일: `docs/USER_CASES.md`, `README.md`, `CHANGELOG.md`.
