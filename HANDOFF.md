# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷 (2026-12-27)

## 1. 현재 상태
- **`DS_SM86 v3.0.1` 공식 릴리스·배포 완료 (`main` `b3776cd`, 태그 `v3.0.1`, 서버 `/projects/DS_SM86` 511 tests PASS, 경고 0):**
  - `Qwen4 1.75bpw` 12GB 자동 **`256K`** (`ks`/`vs` FP16 + `chunk_m=512`, `11.39~11.46 GiB`, AR `155.2`/Spec `472.4`, `AR==Spec 4/4`, 비전 `+0 B`); `3.75bpw` 24GB `20.77 GiB` 회귀 0.
  - `Muse 3.8bpw` 24GB 그룹 `m16` 융합(`CTAS=136`) + 1-Pass `lmhead` argmax + Lazy 비전(부팅 `6.80s`, Spec `27.15~27.76ms`, SB `med 490.1 / peak 523`, `SVD=0 30.76ms`, `AR==Spec 4/4`).
- **`Hy4.1-flash` (`feat/hy41-flash`) Phase 0~2-B 완료:**
  - Phase 0(`DESIGN_HY41.md`) · Phase 1(`shard 00~01`, `open_selected`, `hy41_weights`, `hy41_mla`/`hy41_indexer` 11커널 0-spill, `hy41_exec` 6/6 골든 정합 PASS).
  - **Phase 2-B 완료 (`hy41_avx2.c` + `hy41_cpu_avx2.rs` + `hy41_moe_sm86.cu` + `hy41_expert_cache.rs`):**
    - `build.rs` 정적 링크 연결(신규 Cargo 의존성 0), 20 cubin `spill=0`, 신규 4함수 `stack/spill/LDL/STL=0`, release 경고 0, `cargo test` **524 PASS / 0 FAIL / 9 ignored**.
    - AVX2 디코더 2배 가속(12코어 Cold 96전문가 `μs/exp`): `fq2` **`230.2 → 112.6` (`M=1`) / `107.3` (`M=2`)**, `fq3` `134.7`/`127.7`, `fq4` `149.6`/`178.1`, 전 16종 `mismatch=0 / cos=1.0`.
    - 실물 `down.out_signs` 전문가별 인라인 역회전 계약 확정·검증: 혼합 `fq2~5` 16전문가 `16/0 · 10/6 · 0/16` × `M=1/4/8/16` **`cos=1.0000000000`**, `M=1×4==M=4` 비트 일치, `compute-sanitizer 0 errors`, GPU0 `1 MiB` 클린.
  - **진행 중:** `[H4-2D]` (Pi `deepseek-v4.1-flash`) 서버 `/projects/models/fitq2/Hy4.1-flash-FITQ2-4bpw` 전문가 샤드 `02~22` (21개, ~68 GiB) 다운로드 및 SHA-256 검증 중.

## 2. 확정된 결정
- `Hy4.1-flash` `down` 출력은 실물 매니페스트(`experts.{e}.down.out_signs` 독립)에 맞춰 CPU·GPU 모두 전문가별 인라인 `signs4(fht128(acc), out_signs_e) * norm128` 적용(PCIe 전송량 토큰당 `6 KB` 불변).
- 워커 정책: Gemini Neon 금지, 정밀 CUDA/아키텍처는 `codex/gpt-6.3-astra` 또는 `claude/claude-opus-5-5`, 일반은 Pi `deepseek-v4.1-flash` (`opencode-go`/`opencode-go-2` 균등), 종료 즉시 아카이브.

## 3. 실패한 시도 (재시도 금지)
- `POSTMORTEM.md` C1~C14, A1~A5, H1~H5 전부 준수. 로컬 `DS_SM86` untracked 파일 `16이면` 절대 무접촉(`git add -A` 금지).
- `Hy4.1` `down` 전문가별 `out_signs` 선곱 후 1회 역-FWHT 가정(실물 `out_signs` 독립으로 수학적 비동치) → 폐기, 전문가별 인라인 역회전 확정.

## 4. 다음 할 일
1. `[H4-2D]` (`shard 02~22` 반입·SHA-256 21/21) 완료 수신 및 아카이브.
2. **Phase 2-C (42층 E2E 추론 & 첫 토큰 생성 + `miss < 12` 행-분할 병렬화):** `hy41_exec.rs`에 `hy41_expert_cache` + `hy41_moe_sm86` 연결 → 실모델 `shard 00~22` 42층 E2E 골든 정합·라우팅 히트율·`tok/s`·`nsys` 1차 실측!
3. Phase 3 (Engram `shard 23~26` NVMe mmap + 내장 `DFly2.1` Spec + Zero-VRAM SigLIP2) → Phase 4 (24GB 전용 1방 양자화).
