# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷 (2026-12-27)

## 1. 현재 상태
- **`DS_SM86 v3.0.1` 공식 릴리스·배포 완료 (`main` `b3776cd`, 태그 `v3.0.1`, 서버 `/projects/DS_SM86` 511 tests PASS, 경고 0).**
- **`Hy4.1-flash (220.2B + Engram 126.7 GB + DFly2.1 5층 + SigLIP2 비전)` (`feat/hy41-flash`) Phase 0~3-C 완료!**
  - **빌드·테스트:** `release` 경고 0, `CUDA_VISIBLE_DEVICES="" cargo test --workspace` **553 PASS / 0 FAIL / 14 ignored** (기존 Muse/Qwen4 회귀 0).
  - **Phase 3-C 완료 4대 항목:**
    1. **공식 `PreTokenizerKind::Hy41` ([tokenizer.rs](crates/ds-core/src/tokenizer.rs)):** 3단 Isolated Split(`\p{N}{1,3}` + CJK + 구두점/단어/공백) + ByteLevel 구현 → 서버 공식 HF `tokenizers` **20/20 100% 토큰 ID 일치**.
    2. **Zero-VRAM SigLIP2 비전 ([hy41_vision.rs](crates/ds-cuda/src/hy41_vision.rs)):** 새 `.cu` 0개(`qwen4_vision_sm86` + `CublasF16` 재사용), 공식 `HYV4VLVisionModel` 1:1 골든 **`cos=0.999996`**, `512×512` **`0.331s`**, `272 tok = 16×(16+1)` (`image_newline` 포함), 1·2회차 VRAM 델타 **`0 B`** (최초 cuBLAS 지연 로드 4 MiB만).
    3. **Engram 4L 백그라운드 `O_DIRECT` 프리페치 ([hy41_engram.rs](crates/ds-cuda/src/hy41_engram.rs)):** L0 진입 시 `L1→L11→L21→L31` NVMe `O_DIRECT` + 16헤드 RMSNorm을 백그라운드 스레드로 선행 실행(페이지캐시 오염 `0 GiB`).
    4. **다분야 8프롬프트 라우팅 히트맵 실측 (`2,597` 토큰 / `1,703,632` 호출, `/projects/scratch/ds_hy41_build/hy41_heatmap_4bpw.json`):**
       - 4bpw 호출의 **56.39%**가 무거운 `code 11/12/13` (`fq4p5/fq5/fq5p5`)에 집중, 고속 `pair_gemv` (`fq2/fq3/fq4`)는 30.06%뿐.
       - 글로벌 Top-N 커버리지: `3,591` 슬롯(`4bpw` 현재) **52.64%** → `6,000` 슬롯 **68.13%** → `7,500` 슬롯 **75.44%** → `9,000` 슬롯 **81.46%**.

## 2. 확정된 결정
- 공식 `HYV4VLVisionModel`은 2D RoPE를 사용하지 않는다(config의 `rope_2d_theta`는 미사용 잔재) → 공식 코드 그대로 RoPE 없이 구현(`cos=0.999996`).
- Phase 4 24GB 전용 `Hy4.1-flash` FITQ 2.0 1방 변환 방향 확정: `~2.4 bpw` (`fq2/fq3` 중심, `L1..10` 민감층 보호, `DFly2.1` `fq6`로 `+0.97 GiB` 회수) → 전체 전문가 `~42 GiB`, GPU Hot-LRU **`6,800~7,100` 슬롯 (`Hit 72~75%`) + CPU `pair_gemv` `1.6×` 가속**으로 `24~28 tok/s` 목표.
- 워커 정책: 고난이도 Claude Opus 5.5 / Codex, 일반 Pi `deepseek-v4.1-flash` (`opencode-go` ↔ `opencode-go-2`), Gemini Neon 금지.

## 3. 실패한 시도 (재시도 금지)
- `POSTMORTEM.md` C1~C14, A1~A5, H1~H5 전부 준수. 로컬 `DS_SM86` untracked 파일 `16이면` 절대 무접촉 (`git add -A` 금지).
- 단일 `upload` 핀 버퍼 `max_prom=4` 연속 승격 금지(+154 ms 역행) → 층당 1개 비동기 승격 유지.
- `cargo test` 실모델 GPU 테스트는 반드시 `--exact --test-threads=1` 단독 실행(병렬 시 24GB OOM).

## 4. 다음 할 일 (Phase 4 & 서버 비전 연결)
1. **Phase 4 사전 확인 (로컬/서버, 비용 $0):** `fitq2` 컨버터(`hy_v4_flash` 아키텍처)의 예상 용량·코덱 할당 dry-run 및 `Modal H100:2` 1방 변환 파라미터 확정 (잔여 크레딧 `~$21`, `eval_after=False` 또는 경량 eval).
2. **`hy41_vision.rs` ↔ `ds-server` HTTP 이미지 입력 배선 + 히트맵 Top-N 기동 선적재 (`DS_FITQ2_HOT_PRELOAD`):** `crates/ds-cuda/src/hy41_exec.rs`, `crates/ds-models/src/models/hy41/gpu_runtime.rs`, `crates/ds-server/src/main.rs`.
3. **Phase 4 실변환 & 최종 벤치마크 → `DS_SM86 v3.1.0` 릴리스.**
