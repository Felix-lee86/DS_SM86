# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷

- **갱신:** 2026-12-26 (로컬 LLM 개발팀 워커 — FITQ-t3 SVD LM-Head A/B 실측·README)

## 1. 현재 상태
- **브랜치 `feat/fitq-t3-svd-head` (`1bd64e6`):** 서버 `/tmp` 임시 빌드(15 cubin/456함수 spill 0, `cargo build --release` 경고 0)로 동일 조건 A/B 실측 완료.
  - 조건: `Muse-Glimmer-1.5-30B-FITQ-t3` + `DFlash2-FITQ-t2`, `DS_EMBED_ON_HOST=1`, `DS_MAX_CONTEXT=131072`, `DS_KV_RESIDENT=131072`, `DS_SPEC_DECODE=1`, GPU0 `flock`/`290W`.
  - **A `DS_DRAFT_SVD_HEAD=0`:** `draft_svd=false`, idle/피크 프로세스 `13,466 MiB`·GPU 전체 `13,841 MiB`, 8종 평균 `227.75 tok/s`, 4K/16K 프리필 `2,741.5/2,615.9 tok/s`.
  - **B `DS_DRAFT_SVD_HEAD=1` + `lmhead_svd512.bin`:** `draft_svd=true`, idle/피크 프로세스 `13,560 MiB`·GPU 전체 `13,935 MiB`(+94 MiB), 여유 `~10.6 GiB`, 8종 평균 `230.04 tok/s`, 4K/16K 프리필 `2,721.8/2,599.0 tok/s`.
  - **출력 비교:** `lowvram_bench` spark `T=0.0`, `max_tokens=200`, `trials=2`에서 전 8종 `content=""`(추론만 소비) → content 8/8 일치. 추론 포함 원문은 7/8 일치(`EN-json` 1건 차이), 동일 설정 A 단독 재실행에서도 trial 간 변동 확인 → SVD 손실 아닌 T=0 변동. per-prompt: EN-structured `254.7/258.8`, KO-structured `270.0/274.8`, EN-code `245.9/251.2`, KO-code `288.3/292.8`, KO-json `216.9/215.0`, EN-json `222.3/224.2`, EN-prose `151.6/152.1`, KO-prose `172.3/171.4` (A/B tok/s).
- **문서:** `README.md`에 `24GB --tier t3` 병렬 상주 128K 행·실행 예시·A/B 실측 요약, `DS_DRAFT_SVD_HEAD` `FITQ-t3`(+93.2 MiB) 설명 반영.
- **정리:** 서버 테스트 프로세스 종료, `/tmp/ds86-t3svd-*` 삭제, GPU0 `370 MiB`·`290W` 클린 확인.

## 2. 확정된 결정
- `FITQ-t3` + `t4` LM-Head `lmhead_svd512.bin`은 `+93.2 MiB`로 128K 상주 시 GPU0 전체 `13,935 MiB`, 24GB에서 ComfyUI 병행 `~10.6 GiB` 여유.
- SVD 헤드 ON/OFF 속도·프리필 차이는 측정 오차 범위이며, 12GB 극한 환경은 `DS_DRAFT_SVD_HEAD=0`으로 `+0 MiB` 유지 가능.

## 3. 실패한 시도 (재시도 금지)
- 저수락 구간 `lowvram_bench` `max_tokens=200`은 Muse 추론만으로 소진되어 `content`가 빈 문자열 → `reasoning_content` 병행 비교 필요.
- T=0 trial 간 `EN-json` 추론 문구 1건 변동(A 단독에서도 재현), best-of-2 비교 시 7/8로 보임.

## 4. 다음 할 일
- 팀장 검토 후 `feat/fitq-t3-svd-head` 병합·서버 정식 배포.
- 참고 파일: `README.md`, `crates/ds-cuda/src/fitq_weights.rs`, `crates/ds-cuda/src/muse_gpu_exec.rs`, `kernels/sm86/dflash2.cu`.
