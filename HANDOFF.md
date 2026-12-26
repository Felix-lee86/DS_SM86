# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷

- **갱신:** 2026-12-26 (로컬 LLM 개발팀 워커, Phase 0)

## 1. 현재 상태
- 브랜치 `feat/fitq2-qwen4-12g` (`main` `093bbe6`에서 분기).
- **FITQ 2.0 Phase 0 완료:** 설계 문서 `docs/DESIGN_FITQ2_v3.0.md`, 신규 모듈
  `crates/ds-core/src/fitq2_pack.rs`, `crates/ds-core/src/lib.rs` 모듈 등록.
- 구현 범위: FITQ 2.0 매니페스트·샤드 safetensors mmap 로더(256B 정렬 검증,
  제로카피 `part_bytes`, 6종 스토리지·레거시 t2..t6/폐기 kind/partial·trim/
  미지원 feature 거부, 규범 float-free `compute_weights_sha256`), 15종
  `fq0p5..fq6` 참조 디코더(`input_major`, coarse/fine 링, 패드 0 검증,
  FP32 `s_row` 역양자화), signed-i8 factored-centre 헬퍼, `block-128 A8`
  참조 양자화, `detect_fitq_format`.
- 검증: `cargo test -p ds-core` **109 passed / 0 failed / 경고 0**(lib 106 +
  integration 3, 신규 fitq2 테스트 5개 포함). 규범 `weights_sha256` 벡터
  `a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57` 일치.
- untracked `16이면` 미포함·보존. 기존 FITQ 1.0 파일(`fitq_pack.rs`,
  `qwen4_*.cu`, `muse_gpu_exec.rs`) 무수정. `git push`·서버 GPU 작업 미수행.

## 2. 확정된 결정
- FITQ 2.0 경로는 기존 FITQ 1.0과 완전 격리된 신규 모듈/신규 CUDA 파일로 추가.
- 외부 크레이트 추가 없이 기존 `ds-core` 의존성(`serde_json`, `memmap2`)만 사용,
  SHA-256은 순수 Rust 구현.
- `meta.snapshot`은 `"2.0"`/`"2.0-dev"` 모두 허용, 컨테이너 `version=2`만 수용.
- `meta.a8_block_size` 생략 시 128, `null`은 전체 토큰 A8, ≥16 2의 거듭제곱만 허용.
- 12GB 목표: Text `7.83 GB` + Vision `0.32 GB` + MTP `0.61 GB` = Total
  `8.75 GB`, PLE `38.15 GB`는 NVMe `mmap`(`exact` BF16 10 shards), 체크포인트 16 shards.

## 3. 실패한 시도 (재시도 금지)
- 없음(Phase 0 내 규범 코드 상수 매핑 오류는 단위 테스트로 즉시 수정 완료).

## 4. 다음 할 일
- Phase 1: `kernels/sm86/qwen4_fitq2_sm86.cu`에 `input_major`, `fq0p5..fq6`,
  FP32 `s_row`, `block-128 A8`, `spill 0 B` 커널 구현·검증.
- Phase 2: Qwen4 런타임 연동, `exact` BF16 PLE NVMe `mmap` 128샤드,
  `fq6` Zero-VRAM 비전, 12GB 자동 프로파일 `128K/256K`, 회귀 0 검증.
- 참고 파일: `docs/DESIGN_FITQ2_v3.0.md`, `crates/ds-core/src/fitq2_pack.rs`,
  `crates/ds-core/src/lib.rs`.
