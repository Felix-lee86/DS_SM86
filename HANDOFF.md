# HANDOFF.md — 돌쇠엔진 (`DS_SM86`) 현재 상태 스냅샷

- **갱신:** 2026-12-26 (로컬 LLM 개발팀 워커 트랙 E)

## 1. 현재 상태
- 브랜치 `feat/fitq2-engine` (Stage 1~3B + 트랙 E 완료).
- **완료 (트랙 E — `tiktoken.model` 네이티브 토크나이저 & `3.75bpw` 24GB E2E):**
  - `crates/ds-core/src/tokenizer.rs`: 외부 크레이트 0 순수 Rust Base64 + `tiktoken` rank BPE(`from_tiktoken_dir`/`from_tiktoken_file`), `tokenizer_config.json`(`added_tokens_decoder`/`eos_token`/Qwen4 pretokenize) 및 `config.json` reserved 토큰 반영.
  - **0-오차 검증:** 서버 v1 `Qwen4-35B-A3B-Unbound-v1.2-FITQ-3.20bpw`에서 `from_tiktoken_dir` vs `from_file(tokenizer.json)` 12종 텍스트(한·영, Python, JSON, 줄바꿈, 특수/예약토큰) `encode`/`encode_with_special(false)`/`decode(false/true)` 100% 일치 + Qwen4 골든 47/47 + 전체 워크스페이스 499 passed / 0 failed, `ds-server` 릴리즈 경고 0, 16 cubin(466함수) `spill 0 B`.
  - `crates/ds-server/src/main.rs`: `--tokenizer-path`/`DS_TOKENIZER_PATH` 지원 및 우선순위(명시 경로 → `tokenizer.json` → `tiktoken.model` → 실모델 누락 시 한국어 에러 반환) 강화.
  - **24GB 메인 베이스라인 `Qwen4-35B-A3B-FITQ2-3.75bpw` + `DFlash2-8.00bpw` 원클릭 기동(`--tokenizer-path` 미지정):**
    - 기동 5.55s, `/health`: `fitq_version=2`, `model_kind=Qwen4`, `ctx=262144`, `spec_decode=true`, `vision=true`, 프로세스 피크 VRAM `21,504 MiB`(총 `21,879 MiB`).
    - 디코드(T=0, 128tok): Spec Python `142.45`, JSON `94.08`, Korean `36.82` tok/s / AR Python `70.58`, JSON `70.58`, Korean `67.11` tok/s. **주의: `AR == Spec` 0/3 분기(22~55토큰 이후 분기 — `fitq2_gemv_f32_kernel` M=1 vs `fitq2_mma_s8_b128_kernel` M=8 블록-128 FP32 누적 순서 차이 추정, 트랙 F 확인 필요).**
    - 프리필: 2K(`2680 tok`) `2,196.4 tok/s`, 16K(`21625 tok`) `2,533.2 tok/s`.
    - Zero-VRAM 비전 `512×512`: `+0 MiB`(`21,504→21,504 MiB`), 색상 배치 정확 인식 PASS.
  - **FITQ 1.0 회귀 0 스모크:** `Qwen4-3.20bpw`(`fitq_version=1`, 64tok `25.6 tok/s`) + `Muse-t4`(`fitq_version=1`, `draft_svd=true`, 64tok `48.1 tok/s`) PASS. 서버 `/tmp/ds86_fitq2_tracke` 삭제, GPU0 `370 MiB / 290 W` 클린.

## 2. 확정된 결정
- `tiktoken.model`은 원시 바이트 `HashMap<Vec<u8>, u32>`로 직접 로드해 `openai/tiktoken` rank BPE를 수행(0-오차·메모리/속도 최적, 기존 `tokenizer.json` 경로 무영향).
- `ds-server`는 FITQ v2 또는 16 MiB 이상 `.fitq`에서 토크나이저 누락 시 가짜 `BUILTIN_TOKENIZER_JSON` 폴백 대신 `--tokenizer-path`/`DS_TOKENIZER_PATH` 안내 한국어 에러를 반환.

## 3. 실패한 시도 (재시도 금지)
- Windows 체크아웃 `scripts/build_sm86_cubins.sh`의 CRLF로 리눅스 bash 실행 실패 → 서버 임시 복사본에서 `sed -i 's/\r$//' scripts/*.sh` 선처리 필요.
- `register_reserved_tokens`에서 `tiktoken_bytes` 점유 슬롯을 제외하지 않으면 기본 토큰 덮어쓰기 위험 → `id_to_token[id].is_some() || has_tiktoken` 조건으로 방어.

## 4. 다음 할 일
- 트랙 F(FITQ 2.0 24GB 고속화)에서 `fitq2_gemv_f32_kernel`(M=1) vs `fitq2_mma_s8_b128_kernel`(M=8) FP32 누적 정합 및 한국어 Spec 수락률/속도 점검 후 병합.
- 관련 파일: `crates/ds-core/src/tokenizer.rs`, `crates/ds-server/src/main.rs`, `crates/ds-cuda/src/qwen4_fitq2.rs`, `kernels/sm86/fitq2_sm86.cu`.
