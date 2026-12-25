# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷

- **갱신:** 2026-12-26 (로컬 LLM 개발팀 워커 — v2.2.1 패치 릴리스 준비)

## 1. 현재 상태
- **브랜치 `feat/fitq-t3-svd-head`:** `v2.2.1` 패치 릴리스 준비 커밋 완료 (팀장 감사 대기).
  - `Cargo.toml` / `Cargo.lock`: 워크스페이스 및 `ds-core`/`ds-cuda`/`ds-models`/`ds-server` 버전 `2.2.1`.
  - `README.md`: 456함수·`v2.2.1` 링크, `v2.2.1 패치 요약` 추가, 24GB 병렬 운용 케이스(`--tier t3` 128K) 실행 예시·실측 표 보강 (`--tier t3`은 `lmhead_svd512.bin` 자동 포함 → `DS_DRAFT_SVD_PATH` 불필요).
  - `CHANGELOG.md`: `[2.2.1] - 2026-12-26` 섹션 추가.
  - untracked `16이면` 미포함·보존.
- **실측 요약 (`FITQ-t3` + `DFlash2-FITQ-t2`, 128K, `DS_EMBED_ON_HOST=1`):** `DS_DRAFT_SVD_HEAD=0` `13,466 MiB / 227.75 tok/s` vs `=1` `13,560 MiB (+94 MiB) / 230.04 tok/s`, GPU0 전체 `13,935 MiB`, 여유 `~10.6 GiB`, 4K/16K `2,721.8 / 2,599.0 tok/s`, `AR==Spec` 3/3 100% 일치, `FITQ-t4` 회귀 0, 15 cubin/456함수 spill 0, `cargo test` 472 passed.

## 2. 확정된 결정
- `FITQ-t3` + `t4` LM-Head `lmhead_svd512.bin`은 `+93.2 MiB`로 128K 상주 시 GPU0 전체 `13,935 MiB`, 24GB에서 ComfyUI 병행 `~10.6 GiB` 여유.
- SVD 헤드 ON/OFF 속도·프리필 차이는 측정 오차 범위이며, 12GB 극한 환경은 `DS_DRAFT_SVD_HEAD=0`으로 `+0 MiB` 유지 가능.
- 문서는 돌쇠엔진 단독 실측 기준만 사용(타사 엔진명·비교 수치 금지).

## 3. 실패한 시도 (재시도 금지)
- 저수락 구간 `lowvram_bench` `max_tokens=200`은 Muse 추론만으로 소진되어 `content` 빈 문자열 → `reasoning_content` 병행 비교 필요.
- T=0 trial 간 `EN-json` 추론 문구 1건 변동(A 단독에서도 재현), best-of-2 비교 시 7/8.

## 4. 다음 할 일
- 팀장 감사 후 `main` 병합·푸시·`v2.2.1` 태그·GitHub 릴리스·서버 배포 진행(팀장 담당).
- 참고 파일: `Cargo.toml`, `Cargo.lock`, `README.md`, `CHANGELOG.md`, `crates/ds-cuda/src/fitq_weights.rs`, `crates/ds-cuda/src/muse_gpu_exec.rs`, `kernels/sm86/dflash2.cu`.
