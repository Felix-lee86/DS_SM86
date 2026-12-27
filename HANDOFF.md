# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷 (2026-12-27)

## 1. 현재 상태
- **완료:** `v3.0.0` 공식 배포 완료 (`main`, 태그 `v3.0.0`, GitHub Release 발행, HF `felix86lee/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw` 공개, 서버 `/projects/DS_SM86` 정식 빌드·헬스 스모크 PASS, `/projects/scratch/ds_opt_build` 정리).
  - 빌드/테스트: 17 cubin / 500+함수 `spill 0 B`, release 경고 `0`, `cargo test --workspace` **510 PASS / 0 FAIL / 5 ignored**.
  - **24GB `Muse 3.8bpw`:** `1M` ctx (`15.79 / 21.58 GiB`), **공식 7/7 ALL PASS**, SpeedBench `282.8~506.7 tok/s`(Hard 130K `136.2`), AR **`45.88 t/s`**(`21.79 ms`), Spec **`28.23~28.60 ms`**, `AR==Spec` 4/4, 순수 콜드 PF 2K `2,864` / 16K `3,026` / 32K `3,048` / **128K `3,097 tok/s`**(`cached=0`), 32K Prefix `76.1 ms`, `fq6` 비전 `512² 0.998s / FHD 2.869s (+0 B)`.
  - **16GB `Muse 3.8bpw`:** **기본 `1M` (`Near 64K`)**, VRAM **`14.96 GiB`**, `DS_VRAM_BUDGET_MIB=15360 DS_EMBED_ON_HOST=1 DS_FITQ_PREFILL_ROWS=1024 DS_KV_RESIDENT=65536`, 16K PF `2,312`, Spec `29.4 ms` (`59~284 t/s`), `512²` 비전 `1.14~1.24 s (+0 B)`.
  - **24GB `Qwen4 3.75bpw`:** `256K` 자동 `20.86 GiB` / `384K` 수동(`DS_QWEN4_CTX=393216`) **`22.36 GiB`** (`free 1.20 GiB`) PASS, AR `142.3 t/s`, Spec `462.9 t/s`, 16K PF `7,180`, `AR==Spec` 4/4, 비전 `0.334s (+0 B)`.
  - **12GB `Qwen4 1.75bpw`:** `128K` (`7.84 / 10.53 GiB`), AR **`155.8 t/s`**, Spec `104~272` (SB `517`), 16K PF **`6,924`**, `AR==Spec` 4/4, `512²` 비전 `1.722s (+0 B)`.
  - 공식 문서·세로형 PNG(`docs/BENCHMARK_v3.0.0_2026-12-27.png`)·간결 5문항 Q&A(`docs/RELEASE_QA_v3.0.0.md`) 및 GitHub Release `v3.0.0` 반영 완료.
- **대기:** 사용자 지시 시 다음 단계(`Hy4.1-flash` 조사 및 돌쇠엔진 구동 설계) 착수.

## 2. 확정된 결정
- 12GB 티어 **선택지 A 확정**: FITQ 2.0 `Qwen4 1.75bpw` + FITQ 1.0 하위 호환 `Muse t3` (HF 12GB Muse FITQ2는 품질 미달 `KL 0.171 / ΔPPL +16.35%`). Modal 잔여 크레딧 `~$21`은 차기 모델(`Hy4.1-flash` 등) 전용 보존(차기 잡 기본 `H100:2 / RAM 64G / Disk 350G / CPU 8 / eval_after=False`).
- 공개 문서·PNG·Q&A: 돌쇠엔진 단독 실측만, PNG 세로형, SpeedBench 8분야 개별 수치 전부 명시, Q&A는 일반적·형식적 정보 전달 수준 유지.
- 워커 정책: Pi는 `deepseek-v4.1-flash`만(`opencode-go`/`opencode-go-2` 균등 배분), Gemini Neon 워커 금지, 장시간 실행은 `detached` 독립 워커 위임.

## 3. 실패한 시도 (재시도 금지)
- `fitq2_pf_dense_packed` / `m128` / `m16` 비전치 셔플 4회 / `CTAS=656` / `cuh` 공용 `S=6` 분기 (`docs/POSTMORTEM.md` C1~C12).
- 로컬 `DS_SM86` untracked 파일 `16이면` 절대 추가/삭제/수정 금지 (`git add -A` 금지).

## 4. 다음 할 일
1. 사용자 지시 시 **4단계 `Hy4.1-flash` 조사 및 돌쇠엔진 구동 설계** 착수 (Hot-Expert LRU + CPU AVX2/AVX-512 하이브리드 MoE + Gated MLA + Engram NVMe mmap + 내장 DFly).
