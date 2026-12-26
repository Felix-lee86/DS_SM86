# HANDOFF — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷

- **갱신:** 2026-12-27 (로컬 LLM 개발팀 워커 — Round-5 Muse FITQ2 커널 최적화 검증·커밋 완료)
- **브랜치:** `feat/fitq2-engine` · 로컬 커밋만 함(push 안 함) · 버전 `3.0.0`

## 1. 현재 상태
- **완료 — Muse FITQ2-K6 커널 대폭 고속화:** cuBLAS INT8 프리필 3대 융합(QGKV·Gate+Up→SwiGLU·O→PostNorm+FfnNorm), `m16_splitk` 병합 프리페치, `tile_row S=8`/S=6 최적화.
  - 콜드 프리필: 2K `1,463→2,427 t/s (+65.9%)`, 16K `1,695→2,724 t/s (+60.7%)`, 30K `1,692→2,708 t/s (+60.0%)` — 3/3 `EXACT-MATCH`.
  - Spec round `56.9→48.62 ms`, AR `30.13 t/s`, `AR == Spec` 4/4 PASS.
  - `docs/POSTMORTEM.md` C10·C11 기록 완료.
- **완료 — 최종 검증 게이트:** cubin 17개/497함수 `spill stores == 0 && spill loads == 0`(수정 `fitq2_sm86.cu`·`fitq2_prefill_sm86.cu` stack frame 0), release 빌드 경고 0, `cargo test --workspace` 508 PASS / 0 FAIL / 5 ignored(`CUDA_VISIBLE_DEVICES=""`), Qwen4 `3.75bpw` 회귀 0(`AR == Spec` 전문 일치 PASS, 짧은 프롬프트 Spec 138.81 t/s; AR 129.78 t/s는 한국어 콜드 PLE mmap 페이지폴트 조건으로 판명).
- **진행 중 — Modal Muse 3.8bpw 변환:** App `ap-Dxa7ESpkE2jKrHEkvX83jg` 1 task 가동 중(H100, 55.49 GiB 원본 다운로드 완료, `fitq convert` full 품질 진행).

## 2. 확정된 결정
- 차기 Modal 잡부터 기본값 **`H100:2 / RAM 64G / Disk 350G / CPU 8 / eval_after=False`** 적용 확정.
- **Qwen4 재변환 불필요** — 신규 모델 전용으로 잔여 크레딧 보존.
- **Pi 워커는 `deepseek-v4.1-flash`만 사용**(`opencode-go` / `opencode-go-2` 균등 배분).
- `fitq2_sm86.cuh`의 `tile_row`는 검증된 S=8 분기(C=6,8,10,12,14)만 유지(S=6 제거).
- GPU0 RTX 3090 사용 시 `flock /tmp/gpu3090.lock` + `CUDA_VISIBLE_DEVICES=0`; `wgp.py`·GPU1·`pkill -f` 금지.

## 3. 실패한 시도 / 주의
- `S=6 (C=9,13)` funnelshift 분기는 Spec 경로에서 이득 없이 복잡도만 증가 → 제거 완료.
- Qwen4 AR 129.78 t/s는 Round-5 회귀가 아니라 한국어 콜드 PLE mmap 페이지폴트 조건(AR 경로는 `fitq2_moe_gemv_f32_kernel`, `tile_row` 미사용).
- untracked 파일 `16이면` 절대 추가/삭제/수정 금지.

## 4. 다음 할 일
- Modal `Muse 3.8bpw` 완료(`summary.json`·`fitq_manifest.json`·`eval_report.json` 생성 및 HF 업로드) 확인 → 서버 다운로드.
- 서버에서 `lmhead_svd512` 연결 + 공식 6축/SpeedBench 풀벤치 → `v3.0.0` 공개 릴리스.
- Modal 로그/상태 확인: `ssh -p 3060 felix@192.168.123.111 'cd /projects/tools/modal-fitq2 && .venv/bin/modal app logs ap-Dxa7ESpkE2jKrHEkvX83jg'`.
