# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷 (2026-12-27)

## 1. 현재 상태
- **`DS_SM86 v3.0.1` 공식 릴리스·배포 완료 (`main` `b3776cd`, 태그 `v3.0.1`, 서버 `/projects/DS_SM86` 511 tests PASS, 경고 0).**
- **`Hy4.1-flash (220.2B)` (`feat/hy41-flash`) Phase 0~2-C 완료 — 42층 실모델 첫 문장 생성 성공!**
  - **서버 모델:** `/projects/models/fitq2/Hy4.1-flash-FITQ2-4bpw` `shard 00~22` **23/23 (`78 GiB`) SHA-256 일치** (`/projects/scratch` `193 GiB` 가용, Engram `23~26` 미수신).
  - **빌드·테스트:** 20 cubin `spill=0`, release 경고 0, `cargo test --workspace` **525 PASS / 0 FAIL / 9 ignored** (`row_split_matches_single_thread_bit_exact` PASS).
  - **`miss < 12` 12코어 행-분할 (`hy41_avx2.c`, `hy41_cpu_avx2.rs`):** 전 16종 `0-bit` 정합, Xeon 12코어 `fq2 M=1` `miss=1 7.02×(129μs) / miss=2 4.15×(221μs) / miss=4 2.21×(468μs) / miss=6 1.67×(647μs)`, `fq2 M=4 miss=1 8.70×(179μs)`.
  - **42층 실모델 E2E 1차 실측 (`hy41_exec.rs`, RTX 3090 24GB + DDR3 128GB):**
    - 프롬프트 `"The capital of France is"` → 16토큰 생성: **`" Paris. The capital of Germany is Berlin. The capital of Italy is Rome."`** (Engram 미주입 상태 정상 문장).
    - 정합: `M=1×4 == M=4` **`cos=1.0000000000`, `bit_diff=0/483,328`**.
    - 속도: 12코어 행-분할 통합 즉시 `decode15 avg 345.6 → 287.0 ms/tok (3.48 t/s)`, `warm10~16 340.3 → 236.8 ms/tok (4.22 t/s)`, 최고 **`198.7 ms/tok (5.03 tok/s)`** (단 16토큰, Hit `41.6%` / 615/3,262 슬롯 시점).
    - 1토큰 분해(idx16): `routed 167.5 ms` (`hit 41.6%, fb 22, prom 41`) · `mla 23.5 ms` · `shared 5.45 ms` · `router_du 4.70 ms` · `ihc 3.90 ms` · `lm 0.45 ms`. VRAM `19.94 / 23.56 GiB` (`3.61 GiB` 여유).

## 2. 확정된 결정
- `Hy4.1-flash` `down` 출력은 전문가별 인라인 `signs4(fht128(acc), out_signs_e) * norm128` (PCIe `6 KiB/tok`), `miss < 12`는 128-블록 수평 행-분할 자동 활성.
- 워커 한도 관리: Codex는 15:22 KST까지 한도 도달 → 일반/배선은 Pi `deepseek-v4.1-flash` (`opencode-go`/`opencode-go-2` 교대), 고난이도 커널/SIMD는 팀장 직접 또는 15:22 이후 Codex 배정. Gemini Neon 워커 금지.

## 3. 실패한 시도 (재시도 금지)
- `POSTMORTEM.md` C1~C14, A1~A5, H1~H5 전부 준수. 로컬 `DS_SM86` untracked 파일 `16이면` 절대 무접촉(`git add -A` 금지).

## 4. 다음 할 일 (Phase 2-D 고속 돌파 → Phase 3)
1. **Phase 2-D (42층 속도 `5 → 15~25+ tok/s` 돌파):**
   - ① `hy41_expert_cache` **코덱별 가변 슬롯 풀 + `15.8 GiB` 예산 확장** (`3,262 → ~7,500+` 슬롯) + **`code5(fq1p75)`/`code13(fq5p5)` GPU 지원**(2차 CPU 폴백 22개/tok 제거) + **승격 H2D 분리/조절**(`41×4.4 MB/tok` 스톨 제거).
   - ② **64~128토큰 워밍업 실측**(진짜 정상상태 GPU-Hit율 70~85%+ 측정) + `kv_b` 초기화 `17.7 s → < 0.2 s` 병렬/GPU화 + `shared ∥ CPU-Miss` 동시 오버랩 + `mla` (`23.5 ms`) 최적화.
2. **Phase 3:** Engram 4L (`shard 23~26` NVMe mmap) + 내장 `DFly2.1` Speculative Decoding (`M=4..8` → 50+ tok/s 목표) + Zero-VRAM SigLIP2 비전 + `ds-server` HTTP 연동.
3. **Phase 4:** 실측 라우팅 분포 기반 24GB 전용 `Hy4.1-flash` FITQ 2.0 1방 변환 (`Modal H100:2`, 잔여 크레딧 `~$21`).
