# DS_SM86 HANDOFF (2026-12-21)

## 1. 현재 상태
- **완료 (3순위 B-2: M=16 검증 어텐션 Split-KV / FlashDecoding):**
  - `kernels/sm86/attn_sm86.cu`에 `attn_swa_splitkv_i8_kernel`, `attn_global_splitkv_i8_kernel`, `attn_splitkv_reduce_kernel` 추가.
  - 고정 16 split 그리드 `(splits, num_kv_heads, rows)`에서 GQA 그룹 Q 헤드를 워프별로 묶어 같은 KV 셀을 공유 로드하고, 부분 `(m_i, l_i, o_i)`를 선할당 스크래치에 기록 후 리덕션 커널로 병합.
  - `rows=1..16`, `head_dim=128`, `kv_len>=512`에서 병렬 분할(미만은 split 0 단일 처리), `DS_SPLIT_KV=0`이면 기존 경로 폴백.
  - `verify_graph` 호환: `attn_splitkv_scratch` 4,259,840 B를 아레나 workspace에 고정 선할당, `committed_len=-1` 시 `positions[0]` 기반 동적 `kv_len` 계산, 추론 중 동적 GPU 할당 0회.
  - `attn_ref.rs`에 Split-KV CPU 참조(SWA/Global)와 `attn_splitkv_launch`, SWA/Global/인과 마스크 경계·짧은 KV 단위 테스트 추가(최대 오차 `< 1e-3`).
  - ptxas: 신규 커널 전부 `0 bytes stack frame, 0 bytes spill` (SWA 54 regs, Global 38 regs, Reduce 40 regs).
  - `cargo test --workspace --offline` 전 크레이트 PASS, rustc 경고 0.
- **진행 중:** Linux RTX 3090에서 4K~16K `verify_ms` A/B 실측 및 GPU 정확도 패리티 확인.

## 2. 확정된 결정
- Split 수는 16 고정, 최소 분할 길이는 512로 커널/Rust 상수 1:1 유지(CUDA Graph 그리드 고정 및 KISS).
- 부분 결과 레이아웃은 `ATTN_SPLITKV_O_FLOATS`(4 MiB) + `m/l` 고정 오프셋으로 분리해 런타임 형상과 무관하게 안전.
- `rows<=16`, `head_dim=128`, GQA 그룹 `1..=32`만 Split-KV 적용. 프리필은 기존 FA2/BF16 경로 우선, 검증(M=16)·단일 디코드에서 Split-KV 사용.
- `DS_SPLIT_KV=0`으로 기존 `attn_swa_decode_i8`/`attn_global_nope_i8` 경로 안전 폴백.

## 3. 실패한 시도 (재시도 금지)
- 로컬 Windows에 `nvcc` 미설치 → ptxas 검증은 동일망 SSH `192.168.123.111:3060`의 `/usr/local/cuda/bin/nvcc`로 수행.

## 4. 다음 할 일
- RTX 3090에서 4K/8K/16K `verify_ms` `DS_SPLIT_KV=1` vs `0` A/B 실측(목표 +15~30ms 지연 제거).
- GPU 출력과 `attn_ref.rs` CPU 참조 최대 오차 `< 1e-3` 실측(특히 SWA 창 경계·Global near/far·M=16 인과 경계).
- `dflash2.cu`/`DflashGpuState` 병합 후 main 통합 및 회귀 벤치.
