# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷 (2026-12-27)

## 1. 현재 상태
- **`DS_SM86 v3.0.1` 공식 릴리스·배포 완료 (`main` `b3776cd`, 태그 `v3.0.1`, 서버 `/projects/DS_SM86` 511 tests PASS, 경고 0).**
- **`Hy4.1-flash (220.2B)` (`feat/hy41-flash`) Phase 0~3-A 완료 — 42층 `kv_b` BF16 + 내장 `DFly2.1` 5층 Speculative Decoding + AVX2 고속화 실측 완료!**
  - **빌드·테스트:** 20 cubin `spill=0` (`hy41_mla_sm86.cu` BF16 `kv_mode & 8` 42 regs / `0 stack / 0 spill`), `release` 경고 0, `cargo test --workspace` **526 PASS / 0 FAIL / 12 ignored**, GPU↔CPU 실모델 85조합 `real_model_gpu_cpu_parity` **85/85 PASS** (`worst_cos=0.99999989`), `hybrid` 16종 `cos=1.0` · `AR×4==Spec` 0-bit 일치.
  - **Phase 3-A 실측 (`Hy4.1-flash-FITQ2-4bpw` `shard 00~22`, RTX 3090 24GB + DDR3 128GB, 콜드 캐시 64토큰):**
    - **VRAM:** `22.42 / 23.56 GiB` (`free 1.14 GiB`, `kv_b` BF16 `0.984 GiB` [-0.985], `DFly2.1` 5층 `1.587 GiB`, Hot-LRU `3,591` 슬롯 @ `13.33 GiB`).
    - **`kv_b` BF16 효과:** `AR mla` **`23.4 ms → 2.83 ms` (`8.3×` 단축!)**, 42층 비-MoE 합계 단 `5.5 ms/tok`.
    - **내장 `DFly2.1` 5층 Spec `K=4 (M=5)`:** `draft 4.59 ms`, `verify 436.21 ms` (희소 압축 + `dot_signed_x` `maddubs` 분해 + 0-blocking 승격으로 `671 → 436 ms`, **`-35.0%`**), 평균 채택 `3.368 tok/rnd`, **`decode 7.52 tok/s`** (콜드 `Hit 16.74%`만으로 AR `5.46 t/s` 대비 **`1.38×`**; 고정 CPU `NO_PROMOTE=1` `AR==Spec` 100% 일치).

## 2. 확정된 결정
- `DFly2.1`은 91개 exact BF16 텐서 5층 Dense Gated-MLA + `mtp_fusion(fuse012)` + `logit_correction(rank128/7slot)` + `confidence_head`로 타깃 DSA KV `[25,29,33,37,41]`을 제로카피 공유하며 자체 `staged` KV만 분리 운용한다.
- 승격 정책: `*c += tok_hits` 공정 누적 + **층당 1개만 비동기 발행 (`admit_inner(..., false)`, 0-blocking)** — 다중 동기 승격(`max_prom=4`)은 `copy_st.sync` + `548 MiB/rnd` memcpy로 `+154 ms` 역행하므로 금지.
- CPU AVX2: `dot_signed_x` (`fq5/fq5p5`)는 `q_u8 = 2*(q_u8>>1) + (q_u8&1)` 오버플로우 없는 `maddubs_epi16` 분해(0-bit 동일), `M>1` 검증창은 `router_w != 0` 희소 활성 토큰 압축 실행.
- 워커 정책: Codex 15:22 KST 리셋 전까지 팀장 직접 + Pi `deepseek-v4.1-flash` (`opencode-go` ↔ `opencode-go-2` 교대), Gemini Neon 금지.

## 3. 실패한 시도 (재시도 금지)
- `POSTMORTEM.md` C1~C14, A1~A5, H1~H5 전부 준수. 로컬 `DS_SM86` untracked 파일 `16이면` 절대 무접촉 (`git add -A` 금지).
- 단일 `upload` 핀 버퍼에서 층당 `max_prom=4` 연속 호출 시 앞 3회가 `copy_st.synchronize()` 블로킹 + `548 MiB/rnd` DDR3 복사로 오히려 `+154 ms` 느려짐 → 층당 1개 비동기 승격 유지.
- `cargo test` 실모델 GPU 테스트를 필터 없이 동시 실행 시 2개 테스트가 24GB VRAM에 동시 적재돼 `cuMemAlloc OOM` → 반드시 `--exact --test-threads=1` 단독 실행.

## 4. 다음 할 일 (Phase 3-B → Phase 4)
1. **Phase 3-B-1 (Engram 4L `L1/11/21/31` + `shard 23~26` 반입 및 NVMe `MADV_RANDOM` mmap 룩업):** 품질 완전 복구 & `DFly2.1` 채택률 상승 확인. (`crates/ds-cuda/src/hy41_weights.rs`, `hy41_exec.rs`)
2. **Phase 3-B-2 (`ds-server` 정식 모델 통합 `ModelKind::Hy41` + Zero-VRAM SigLIP2 비전):** HTTP/SSE, 도구 호출, `/health`, 스트리밍 비전 연결 (`crates/ds-models`, `crates/ds-server` — Muse/Qwen4 0% 영향).
3. **Phase 4 (24GB 전용 `Hy4.1-flash` FITQ 2.0 1방 변환 — `Modal H100:2`, 잔여 크레딧 `~$21`):** 4bpw 실측 라우팅 분포 기반 `fq2/fq3` 특화(`6,000+` 슬롯 + CPU `1.7×` 추가 가속) → **`25~40+ tok/s` @ 220B** 완성.
