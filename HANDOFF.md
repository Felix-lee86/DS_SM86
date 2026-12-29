# DS_SM86 인계 — feat/hy41-flash · 2026-12-29 · v3.1.0 배포 준비 완료

## 1. 현재 상태
- 로컬 레포 `C:\Users\ktit6\projects\DS_SM86` (`feat/hy41-flash`): `75e0767`(S36) → `746c038`(EVAL LongCTX) → `838fa72`(P0-1/P0-2 직접 수정) → `v3.1.0` 릴리즈 문서 커밋 완료. **푸시·머지·프로덕션 `/projects/DS_SM86` 배포는 대표 승인 대기 중(미접촉).**
- **P0-1/P0-2 직접 수정 (`838fa72`) 검증 ALL PASS:**
  - `hy41_exec.rs::run_attn_wide` 인덱서 트리 `Key* (u64)` 8바이트 정렬(`next_multiple_of(8)`) + `idx_multi()` 방어 검사 → `CUDA 716 MISALIGNED_ADDRESS` 근본 해결.
  - `ds-server` SSE 에러 stderr 로깅 + `http_client.py` SSE `error` 파싱 + `/health prefix_cache` 및 `cached_tokens` 연결.
  - `Hard 120K (120,021 tok, 홀수 count=30,005)` PASS (`TTFT 139.38s / PF 869.7 / Dec 34.21 tok/s`, 에러 0, `prefix_cache=true`, `vram_free=418.4 MiB`).
  - `LongCTX` PASS (콜드 `2/8/16K 613.6/879.0/986.1`, 누적 `2K→96K` 캐시 적중 `49.8~79.6%`, 디코드 유지율 `93.9%`).
  - `cargo test --workspace` 582/582(경고 0), `ds-server --release` 경고 0, `scripts/eval` unittest 15/15 PASS, 기존 `Muse 3.8bpw`·`Qwen4 3.75/1.75bpw` 라이브 회귀 12/12 + `AR==Spec 3/3` PASS.
- **Qwen4 FITQ2 심층 감사 완료 (`5e78a937`, Claude Opus 5.5 Max, `idle` 대기 중 — 아카이브 금지):**
  - 숨은 병목 16건 특정(P0: H1 직렬 770노드 고정비 62~68%, H2 미사용 융합 GDN 커널, H7 PLE 단일/QD1 조회; P1: H3~H6, H8 `wait_side`, H9 드래프터 전체 어휘, H10 12GB MoE 64행 타일) + M0 `nsys` 1회 계획 + Phase 1→3 로드맵. 보고서: `scratch/qwen4_opus_audit.md`.
- 서버 GPU0: `1 MiB` 클린, 프로덕션·GPU1·`wgp.py`·`16이면` 무접촉.

## 2. 확정된 결정
- Hy4.1 `ds-server` 기본값: 고속 모드(`HY41_CACHE_BIAS=0.02`, `HY41_PREFILL_CACHE_BIAS=0`, `HY41_CPU_FAST_FMT=off`) 대표 확정. 엄격 T=0 결정론 필요 시 `HY41_CACHE_BIAS=0`.
- 공식 벤치 기준: `scripts/eval/dolsoe_eval.py` + `axis_speedbench.py` (+ `longctx_sweep.py`). 항상 8도메인 개별 + min/med/max + Fixed 12 보고.
- Qwen4 `ko_gate_rank1.bin`(`1,001,496 B`, SHA `6d6d0963`)은 재추출 없이 FITQ2 디렉터리에 그대로 재사용 가능.

## 3. 실패한 시도 (재시도 금지)
- S28 `PF-CUBLAS`(역행), S29 `DECODE-DP4A`(역행), S30 `DECODE-SPEC-H2D` 메인 직렬(`fix:2 -6.3%`), 512 정렬 Hy4.1 프리픽스 재개(SWA 링·MoE 청크 이동).

## 4. 다음 할 일
- 대표 최종 승인 후: `v3.1.0` CI/CD 배포(`feat/hy41-flash` push/merge → 태그 `v3.1.0` → `/projects/DS_SM86` pull/build/restart + `/health` 스모크).
- 대표 Qwen4 정책 3항(PLE 38GiB RAM 워밍 / 3.75bpw INT8 KV 384K / H9 드래프터 수락률 허용치) 확정 후: 별도 브랜치에서 기존 Opus Max 워커 `5e78a937` 재개 → M0 `nsys` 1회 + Phase 1 착수.
