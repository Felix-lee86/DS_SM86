# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷

- **갱신:** 2026-12-26 09:49 (로컬 LLM 개발팀 워커)

## 1. 현재 상태
- 브랜치 `main`, 직전 커밋 `6584bd3` 위에 **README 최상단 개편** 커밋 추가 완료.
- `README.md` 최상단(1~20행 부근): 제목을 "단일 GPU 가중치·컨텍스트 초고효율 직접(Direct) Rust + CUDA 추론 엔진"으로 변경, `## 목표와 정의`(소비자 단일 GPU `sm_86` 12/16/24GB × 가중치 × 초장문 컨텍스트 × 속도, Direct Engine 15 cubin/456함수 spill 0B, FITQ INT8 TC·Zero-VRAM 비전·O(1) KV·DFlash2, API/UI/자동 분기) 및 `### 단일 카드 VRAM별 가중치 × 컨텍스트 라인업` 4행 표(`docs/USER_CASES.md` 링크) 추가.
- 기존 v2.2.1~v2.1.0 요약, 벤치마크 표, PNG, 체크리스트, 환경변수 표, 문서 링크는 원형 보존.
- untracked `16이면` 미포함·보존. `git push`·`gh repo edit`·서버 접속 미수행(팀장 감사 후).

## 2. 확정된 결정
- 모든 실측 수치·환경변수·주의사항은 돌쇠엔진 단독 실측 기준 유지(타사 엔진명·비교 수치 금지).
- README 최상단은 목표·정의·4행 라인업 표까지만 두고 상세 프리셋·실행 예시는 `docs/USER_CASES.md` 단독 관리.
- cubin 15종/456함수 `spill 0 B`, `cargo test` 472 passed 기록 유지.

## 3. 실패한 시도 (재시도 금지)
- 저수락 구간 `lowvram_bench` `max_tokens=200`은 Muse 추론만으로 소진되어 `content` 빈 문자열 → `reasoning_content` 병행 비교 필요.
- T=0 trial 간 `EN-json` 추론 문구 1건 변동(A 단독에서도 재현), best-of-2 비교 시 7/8.

## 4. 다음 할 일
- 팀장 감사 후 `main` 푸시·`gh repo edit`·서버 배포 진행(팀장 담당).
- 참고 파일: `README.md`, `HANDOFF.md`, `docs/USER_CASES.md`, `CHANGELOG.md`.
