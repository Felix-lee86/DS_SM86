# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷 (2026-12-27)

## 1. 현재 상태
- **`DS_SM86 v3.0.1` 공식 릴리스·배포 완료 (`main` `b3776cd`, 태그 `v3.0.1`).**
- **잉클링 라인업 제거 & HDD 이관 완료:** `lineup.sh`·`sync_pi_8096.py`·`~/.pi/agent/models.json` 제거(0건), `inkling-fitq-2.89bpw`(9.5G)·`dflash2`(478M)·부속(9.7M) SHA-256 검증 후 `/mnt/data/archive-models/` 이관(`/projects/scratch` 가용 `138G`), `4.70bpw`(15G)는 12:48 자원돌쇠 정리로 기삭제 확인.
- **`Hy4.1-flash (220.2B + Engram 126.7 GB + DFly2.1 5층 + Zero-VRAM SigLIP2 비전)` (`feat/hy41-flash`) Phase 0~3-D 전체 완성!**
  - **빌드·테스트:** `release` 경고 0, `CUDA_VISIBLE_DEVICES="" cargo test --workspace` **553 PASS / 0 FAIL / 14 ignored** (기존 Muse/Qwen4 회귀 0).
  - **Phase 3-D 완료 (비전 HTTP 배선 + `HY41_HOT_PRELOAD`):**
    - `hy41_exec.rs` (`embed_tokens_with_overrides`, `forward_prefill_with_vision`, 순차 정렬 `HY41_HOT_PRELOAD`), `hy41_expert_cache.rs` (`has_free_slot_for`), `hy41/gpu_runtime.rs`, `engine.rs`, `ds-server/src/main.rs` (`120118~120120` 공식 placeholder).
    - **실기 512×512 멀티모달 2회 PASS (`/health vision=true`):**
      · 영: `'The left half is red and the right half is blue.'`
      · 한: `'왼쪽은 빨간색, 오른쪽은 파란색입니다.'`
      · **`RUN1 → RUN2` VRAM 델타 `0 B`** (`weights delta = 0 B`, 최초 cuBLAS 로드 4 MiB만), 종료 후 GPU0 `1 MiB` 클린.
  - **Phase 4 `fitq plan` 비용 $0 시뮬레이션 완료 (`tencent/Hy4.1-flash`):**
    - `2.0~2.5 bpw`: GPU 가중치 `42.74~52.40 GB` + Engram exact `126.72 GB` (`DFly2.1`은 `1.70 GB` exact 유지로 현 `hy41_dfly.rs` 100% 호환).
    - `2x RTX 3090` 기준 `~9h45m (fast)` → `Modal H100:2` 시 `~2~2.5h ($16~20)`로 잔여 크레딧(`~$21`) 아슬아슬 → `Modal A100-80GB:1` 또는 로컬 `$0` 변환 옵션 비교 보고 대기.

## 2. 확정된 결정
- `Hy4.1` 텍스트·Engram 4L `O_DIRECT`·내장 `DFly2.1` 5층 Spec·Zero-VRAM SigLIP2 비전·`PreTokenizerKind::Hy41`(HF 20/20)·`HY41_HOT_PRELOAD`까지 엔진 전 기능 완성.
- 히트맵 실측(`/projects/scratch/ds_hy41_build/hy41_heatmap_4bpw.json`): 4bpw 호출 56.4%가 무거운 `code 11~13`; `~2.4 bpw` (`fq2/fq3`) 전환 시 GPU `~6,500+` 슬롯(`Hit 70%+`) + CPU `pair_gemv` `1.6×` 가속으로 `20~28 tok/s` 도달 가능.
- 워커 정책: 고난이도 Claude Opus 5.5 / Codex, 일반 Pi `deepseek-v4.1-flash`, Gemini Neon 금지.

## 3. 실패한 시도 (재시도 금지)
- `POSTMORTEM.md` C1~C14/A1~A5/H1~H5 준수. 로컬 `DS_SM86` untracked `16이면` 절대 무접촉 (`git add -A` 금지).
- `HY41_HOT_PRELOAD`에서 빈도순 랜덤 샤드 점프 `admit` 시 90초 초과 → 반드시 `(layer, id)` 순차 정렬 후 적재.
- 자원돌쇠 대용량 `sha256sum` 등으로 페이지캐시가 밀린 중엔 `MADV_RANDOM` 디스크 폴트 발생 → 정상 벤치 시 `shard 00..22` RAM 상주 확인.

## 4. 다음 할 일 (Phase 4: 24GB 전용 1방 변환 → `DS_SM86 v3.1.0`)
1. 대표님 승인 후 **Phase 4 24GB 전용 `Hy4.1-flash` FITQ 2.0 (`~2.4 bpw`) 1방 변환** 방식 확정(`Modal` vs 로컬 `$0` 밤샘 vs 비용 최소 GPU) 및 실행.
2. 2.4bpw 실측 벤치마크(목표 `20~28 tok/s`, `HY41_HOT_PRELOAD`, 비전/Engram/DFly 통합) → `main` 머지 & `DS_SM86 v3.1.0` 릴리스·배포.
