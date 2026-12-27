# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷 (2026-12-27)

## 1. 현재 상태
- **완료 (`v3.0.1` main 릴리스 완료):** `v3.0.1` 패치 배포 (`main`, 태그 `v3.0.1`, GitHub Release, 서버 `/projects/DS_SM86` 정식 빌드·헬스 스모크 PASS).
  - **Qwen4 12GB `256K` 자동 승격 (`ks`/`vs` FP16 + 자동 `chunk_m=512`):**
    - `Qwen4 1.75bpw` 12GB(`DS_VRAM_BUDGET_MIB=11776`, `DS_QWEN4_CTX` 미지정): 자동 **`256K`**, VRAM **`11.46 GiB`**, AR **`155.18 t/s`**, Spec 최고 **`472.37 t/s`**, 16K PF `4,510`, `AR==Spec` 4/4, `512²` 비전 `+0 B`.
    - `Qwen4 3.75bpw` 24GB: 자동 `256K` **`20.77 GiB`** (`-160 MiB`), AR `142.11`, Spec 최고 `478.47`, 16K PF `7,158`, `AR==Spec` 4/4, 비전 `+0 B` (회귀 0).
  - **Muse 3.8bpw 고속화 & Lazy 비전 & 폴백 수정:**
    - `fitq2_mma_m16_fused_group_kernel` + 1-웨이브 `CTAS=136` + 1-Pass `lmhead_m16` argmax + Lazy `VisionState` + `SVD=0` `plain8` 폴백 직결.
    - 부팅(워밍업 포함) **`17 s → 6.79 s`**(비전 1회차 `10.46 s`, 2회차 **`0.88 s · +0 B`**), Spec **`27.15~27.76 ms`**, AR **`46.67 t/s`**(`21.42~21.81 ms`), `SpeedBench seed=17 ThinkON` **`mean 463.3 · med 490.1 · peak 523 tok/s`**, `SVD=0` `35.4 → 30.76 ms`, `AR==Spec` 4/4.
- **병행 트랙 (`feat/hy41-flash`):** Phase 0(`DESIGN_HY41.md`) · Phase 1(`shard 00~01`, `open_selected`, `hy41_weights`, `hy41_mla`/`hy41_indexer` 11커널 0-spill, `hy41_exec` 실모델 6/6 골든 정합 PASS) · Phase 2-A(`hy41_avx2.c` + `hy41_cpu_avx2.rs` 전 16종 비트 정합) 완료.

## 2. 확정된 결정
- 컨텍스트 하한선: Muse 24GB/16GB 기본 **`1M`**, Qwen4 24GB/12GB 기본 **`256K`**.
- 공개 문서·PNG·Q&A: 돌쇠엔진 단독 실측만, PNG 세로형, SpeedBench 8분야 개별 수치 명시, Q&A는 표 없이 4축(달라진·추가된·개선된·예정된 점) 각 2줄 이내.
- 워커 정책: Gemini Neon 금지, 정밀 CUDA/아키텍처는 `codex/gpt-6.3-astra` 또는 `claude/claude-opus-5-5`, 일반은 Pi `deepseek-v4.1-flash` (`opencode-go`/`opencode-go-2` 균등), 종료 즉시 아카이브.

## 3. 실패한 시도 (재시도 금지)
- `POSTMORTEM.md` C1~C14, A1~A5, H1~H5 전부 준수 (특히 SM86 `CTAS=246` 2웨이브 초과, `__shfl_xor_sync(0xffffffffu)` 앞 레인별 조기 `return`, 드래프터 폴백 `plain8` 누락 금지).
- 로컬 `DS_SM86` untracked 파일 `16이면` 절대 무접촉 (`git add -A` 금지).

## 4. 다음 할 일
1. `feat/hy41-flash`에 `main` (`v3.0.1`) 동기화 후 **Phase 2-B**: `build.rs`/`lib.rs`에 `hy41_avx2.c`·`hy41_cpu_avx2.rs` 연결, AVX2 디코더 병목(`fq2 M=1` 75%) 최적화 + `hy41_expert_cache.rs` (GPU Hot-LRU + Pinned Doorbell 오버랩) 구현.
2. 서버에 `Hy4.1-flash` `shard 02~22` (`68 GiB`) 반입 → 42층 E2E 추론 & 라우팅 히트율/`nsys` 프로파일링 → Phase 3 (Engram + DFly2.1 + SigLIP2) → Phase 4 (24GB 전용 1방 양자화).
