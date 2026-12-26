# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷

- **갱신:** 2026-12-26 (로컬 LLM 개발팀 워커 트랙 C, Stage 3A)

## 1. 현재 상태
- 브랜치 `feat/fitq2-engine` (Stage 1 + Stage 2 + Stage 3A 완료).
- **완료 (Stage 3A — 트랙 C):**
  - `crates/ds-cuda/src/fitq2_exec.rs` (`lib.rs` 등록): 임베디드 `"fitq2_sm86"` cubin 7심볼 공용 실행 래퍼(`Fitq2Kernels<'d>`, `quant_a8_b128_{f32,bf16}`, `gemv_f32`, `mma_s8_b128_f32`, `linear_f32`, `unpack_s8`, `b128_epilogue_f32`, `moe_gemv_f32`) 및 순수 런치 계산 함수·단위 테스트.
  - `crates/ds-models/src/models/mod.rs` + `crates/ds-server/src/main.rs`: `detect_fitq_format` + `Fitq2Manifest::model_type()` 기반 FITQ v1/v2 및 `Qwen4`/`Muse` 100% 자동 분기(`config.json` 폴백 유지), `/health` `"fitq_version": 1 | 2` 노출 및 단위 테스트.
  - `crates/ds-cuda/src/fitq_weights.rs` + `muse_gpu_exec.rs` + `crates/ds-models/src/engine.rs`: `FitqVramWeights::{load_v2, load_auto}` (`embed_on_host` 시 `Fitq2HostTables` 0-alloc `mmap`), `FitqDrafterWeights::load_v2` (`fq4`/`fq5`/`fq6`/`plain8` + 선택적 `hot_vocab`), `MuseGpuSession` / `DflashGpuState` FITQ 2.0 `Fitq2Kernels` 디스패치 연동(기존 FITQ 1.0 경로 회귀 0).
- **실기 검증 (RTX 3090, `/tmp/ds86_fitq2_trackc` 정리 완료, GPU0 `370 MiB / 290 W` 클린):**
  - 16 cubin / 463함수 전원 `spill 0 B` (`fitq2_sm86.cubin` 7커널 `stack 0 / spill 0`).
  - `CUDA_VISIBLE_DEVICES="" cargo test --workspace` 전수 PASS (491 passed, 0 failed) + `cargo build --release --bin ds-server` 경고 0.
  - 합성 2층 Muse FITQ 2.0 (`fq4`/`fq3`/`plain8`, block-128 A8) + 1층 DFlash2 (`hot_vocab`) GPU 적재·`Fitq2Kernels` 정합성(`unpack_s8` 0-비트, `M=1/4` 오차 `<1e-3`) PASS.
  - 기존 FITQ 1.0 `Muse-Glimmer-1.5-30B-FITQ-t4` + `DFlash2-FITQ-t2` 스모크: `/health` `"fitq_version":1`, `"draft_svd":true`, `"spec_decode":true`, 한국어 64토큰 생성 `82.6 tok/s` PASS.

## 2. 확정된 결정
- FITQ 2.0 `MuseLayerBindings`는 `fitq2_enabled: bool` + `FitqProjBinding.v2: Option<Fitq2ProjBinding>`으로 기존 FITQ 1.0 고속 경로와 완전 격리.
- FITQ 2.0 `AttnNorm`/`FfnNorm`/`SwiGlu`의 BF16 스테이징은 `gate_i32`와 앨리어싱되지 않도록 `w8a8_weight_i8` 영역을 사용하며, `rmsnorm_bf16_centered_kernel(centered=1)`을 직접 호출해 pre-norm 가중치 변형 없이 정합 유지.
- `ds-models/src/models/mod.rs`에 `detect_model_kind_and_fitq_version`을 단일 진실 원천으로 두고 `ds-server`가 이를 호출.

## 3. 실패한 시도 (재시도 금지)
- FITQ 2.0에서 `swiglu_out`(=`gate_i32` 앨리어싱)에 BF16을 제자리 기록하면 레이스 발생 → 비사용 `w8a8_weight_i8`을 스테이징 버퍼로 사용.
- Windows PowerShell `|` 파이프로 바이너리 `tar` 스트림 전송 시 텍스트 변환으로 깨짐 → 임시 `.tgz` + `scp` 사용.

## 4. 다음 할 일
- 트랙 D (Qwen4 FITQ 2.0 `qwen4_*` + `models/qwen4/*`) 머지 및 실체크포인트(`Qwen4-35B-A3B-FITQ2-1.75bpw`) E2E 검증.
- 관련 파일: `crates/ds-cuda/src/{fitq2_exec.rs,fitq_weights.rs,muse_gpu_exec.rs}`, `crates/ds-models/src/{models/mod.rs,engine.rs}`, `crates/ds-server/src/main.rs`.
