# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷

- **갱신:** 2026-12-26 (로컬 LLM 개발팀 워커 트랙 A, Stage 1)

## 1. 현재 상태
- 브랜치 `feat/fitq2-engine` (트랙 A Stage 1 완료).
- **완료:**
  - `docs/DESIGN_FITQ2_v3.0.md`: 엔진 전체(Qwen4·Muse·DFlash2·Zero-VRAM 비전·서버 자동 분기) FITQ 2.0 아키텍처, 공유 ABI 6항목, Stage 1~4 로드맵 명문화.
  - `crates/ds-core/src/fitq2_pack.rs`: C99 규범 대조 감사·버그 2건 수정(`FqCode::delta`의 `Fq3p5` 누락 `0→4`, `decode_fq_ring`의 `n_values` 32/64배수·≤256 검증 누락), `FQ2_CODE_*` ABI 상수·`code_id`/`from_code_id`/`needs_xor80`/`centre_s8`·`Fitq2Manifest::{model_type,config_sha256}`·`Fitq2TensorMeta` 추가, `check_spec_20.py` C99 참조 19벡터(15 full + 4 short) + block-128 A8 256원소·2스케일 **0-비트(0 ULP)** 교차 검증 테스트 PASS.
  - `crates/ds-cuda/src/fitq2_weights.rs` (`lib.rs` 등록): 공용 `Fitq2ProjBinding`, `Fitq2ExpertSet::pack_soa_table`(`40*E` B), 0-alloc `Fitq2HostTables::read_row_f32`(`BF16`/`F16`/`F32`/`int8row`), 그룹별 256B 정렬 + 2중 Pinned 스테이징 `Fitq2GpuArena<'d>`.
- **검증:** `CUDA_VISIBLE_DEVICES="" cargo test -p ds-core -p ds-cuda` 전수 PASS (컴파일 경고 0, `ds-core` 112 passed, `ds-cuda` 219 passed / 3 GPU-ignored).
- untracked `16이면` 보존, 기존 FITQ 1.0 파일 무수정, `git push`·서버 무접촉.

## 2. 확정된 결정
- 공유 ABI 고정: `code_id` `0..=14`(`fq0p5..fq6`) / `15`(`plain8`), `input_major`, FP32 `s_row`, `code_id>=12`만 `xor80` 및 `centre-128`, block-128 A8(`a_i8`/`a_scale`/`a_sum`), MoE `ExpertSoA` `40*E` B.
- `Fitq2GpuArena`는 슬랩 계획(`plan_gpu_slabs`)과 포인터 인덱스(`Fitq2ArenaIndex`)를 순수 계층으로 분리해 GPU 없는 환경에서도 전체 바인딩/정렬/SoA 단위 검증 가능.
- `Fitq2HostTables`는 `Arc<Fitq2Pack>` 보유로 `'static` 수명 유지 및 제로카피 `mmap` 0-alloc 행 조회.

## 3. 실패한 시도 (재시도 금지)
- Phase 0의 `q_max` 상한 검사만으로는 `FqCode::Fq3p5`의 `delta=0` 누락을 탐지하지 못함 → 반드시 C99 골든 벡터 0-비트 비교를 회귀 게이트로 유지할 것.

## 4. 다음 할 일
- Stage 2 (트랙 B 병렬 진행 중): `kernels/sm86/fitq2_sm86.{cuh,cu}` (`spill 0 B`) 머지 및 GPU 정합성 검증.
- Stage 3: Qwen4 FITQ 2.0 12GB~24GB(`1.75/2.75/3.75 bpw`) 런타임, NVMe PLE `mmap`, Zero-VRAM 비전 연결.
- Stage 4: Muse FITQ 2.0, DFlash2 `hot_vocab`/SVD, `ds-server` 자동 분기 및 회귀 0 검증.
- 관련 파일: `docs/DESIGN_FITQ2_v3.0.md`, `crates/ds-core/src/fitq2_pack.rs`, `crates/ds-cuda/src/fitq2_weights.rs`, `crates/ds-cuda/src/lib.rs`.
