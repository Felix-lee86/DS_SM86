# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷

- **갱신:** 2026-12-26 22:30 KST (로컬 LLM 개발팀 워커 — Muse-Glimmer-1.5-30B-FITQ2-K6 실모델 공식 지원)

## 1. 현재 상태
- 브랜치 `feat/fitq2-engine` 로컬 커밋 `608aef7`→`7c3e3e3`(5건, push 안 함). 정적 게이트 PASS: cubin 17개 spill 0 B(신규 `fitq2_gemv_splitk_*` 58/38 reg, STACK/STL/LDL 0), `cargo test --workspace` 505 PASS / 0 fail / 5 ignored, release 경고 0.
- K6 원클릭(`--model-path …/FITQ2-K6 --drafter-path …/DFlash2-FITQ-t2`, `DS_MAX_CONTEXT=65536`): `/health` fitq_version=2·Muse·ready·spec_decode=true, 피크 23308 MiB(≤23.2 GiB).
- 실측(RTX 3090 290W, T=0): 콜드 프리필 2K 1529 / 16K 1680 / 32K 1690 tok/s(cached=0), AR ko25/py25/json24/en25, Spec(FITQ1 t2 크로스) ko23/py110/json50/en41, AR==Spec 3/4(py 근소차 분기), 비전 PASS(샤드 6 온디맨드).
- 6축: health WARN(draft_svd=false 예상), integrity·quality·NIAH32K 3/3·tools 4/4 PASS, SpeedBench Standard 8분야 3/3 성공(prose 104 ~ code 190, math decode_tps 미산출·output 94), 고정 12/12. Hard 60K 재측정: 1/3 성공(프리필 1470, TTFT 44 s), 2/3은 o200k 추정 대비 Muse 토큰 수 초과로 max_prompt 65536 HTTP 400. math 누락·Hard 실패는 t4 기준선에도 동일(하네스 공통).
- FITQ1 t4 회귀 0: fitq_version=1, 한국어 정상, 46.9 tok/s(이전 47.0).

## 2. 확정된 결정
- exact BF16 lm_head는 cuBLAS BF16 GEMM(ldc=202112) + 기존 softcap. 새 cubin 없이 17개 유지.
- 비전 텐서는 role=native라도 이름(`model.vision_*`)으로 텍스트 VRAM에서 제외, 비전 전용 샤드를 자동 탐지해 기존 인코더에 연결.
- exact BF16 head 체크포인트는 임베딩 호스트 mmap 자동(`DS_EMBED_ON_HOST=0`으로 강제 VRAM).
- 텍스트 상주 > 18 GiB면 24G에서 `DS_FITQ_PREFILL_ROWS=2048`, `DS_KV_RESIDENT=min(32768,ctx)` 자동(사용자값 우선). 24G도 `DS_FITQ_PREFILL_ROWS` 명시값 존중(미지정 4096 그대로).
- 디코드 M≤2는 split-K GEMV(`DS_FITQ2_SPLITK=0` A/B), 프리필 청크(rows>32)는 `fitq2_pf_dense_kernel`(`DS_FITQ2_PF=0` A/B). 검증창은 기존 MMA 유지.

## 3. 실패한 시도 / 주의
- `DS_VRAM_BUDGET_MIB`는 저-VRAM(≤18432) 전용 → 24G에서 조용히 무시됨. 24G 예산은 위 자동값으로 처리.
- FITQ2 A8 스케일 스크래치가 M=256 고정이라 프리필 426행 초과 시 OOB(AR은 조용한 오염, 드래프터 적재 시 700) → `038f716`에서 수정. 원인 특정은 compute-sanitizer가 결정적이었다.
- 서버 포트 8097은 타 서비스(SPSTT) 점유 → health를 오인. 이번 벤치는 8196 + `/health`에 `fitq_version` 포함 확인.
- `/tmp/ds86_v3_bench`(트랙 K)는 삭제됨 — `tier_bench.py` 의존 금지. 자체 `mytier.py`(콜드 프리필/디코드/비전) 사용.
- `pkill -f <패턴>`은 ssh 명령줄 자신과 매치될 수 있음 → `^bash …`처럼 앵커 사용.

## 4. 다음 할 일
- Muse FITQ2 AR==Spec 4/4: Qwen4처럼 AR을 검증창 M=1 커널로 실행(`crates/ds-cuda/src/muse_gpu_exec.rs`).
- 프리필 추가 가속: 투영별 `unpack_s8`(청크마다 127 MiB 전개) 제거 → 패킹 직독 Dense 또는 언팩 캐시(`kernels/sm86/fitq2_prefill_sm86.cu`).
- Spec 한국어 수락률 낮음(ko 23 < AR 25): FITQ1 t2 드래프터 ↔ FITQ2 본체 분포 차 — FITQ2 DFlash2 드래프터 또는 적응형 Spec 기본값 검토.
- SpeedBench math decode_tps 미산출(output_tps 94) 원인 확인(`scripts/eval/axis_speedbench.py`).
