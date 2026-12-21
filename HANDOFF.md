# HANDOFF — DS_SM86 (Phase 6-2: SRAM 기반 sm_86 FlashAttention-2 프리필)

## 현재 상태
- **완료:** `kernels/sm86/flash_attn2_sm86.cu`에 `flash_attn2_prefill_bf16_kernel` 구현.
  `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` + Q/K/V SRAM 타일(BF16) +
  온라인 소프트맥스(running max/l, `exp(m_old-m_new)` 재스케일) + causal/SWA 2,048
  경계 마스킹 + 창 밖 키 타일 조기 스킵, GQA(16:1) 4워프 KV 공유 블록.
- **완료:** `cubin_registry.rs`(`KernelId::FlashAttn2PrefillBf16`),
  `attn_ref.rs`(CPU 참조·런치·타일 범위·4단계 단위 테스트),
  `muse_gpu_exec.rs`(`MuseKernelId::FlashAttn2PrefillBf16`, `DS_FLASH_ATTN2` 기본 활성,
  `rows > 1` 프리필에서 FA2 우선 실행 후 기존 BF16/SIMT 경로 안전 폴백) 연동.
- **검증:** 로컬 `cargo test --workspace --offline` 전 크레이트 PASS
  (ds-core 90, ds-cuda 149, ds-models 37, ds-pack 2, ds-server 15).
- **검증:** Linux 3090 `nvcc -O3 -arch=sm_86 -cubin --ptxas-options=-v`:
  `0 bytes stack frame, 0 spill`, 137 regs, 39,168 B smem.
- **검증:** 실 GPU 마이크로테스트(`scripts/cuda_tests/flash_attn2_sm86_microtest.cu`):
  1) QK/PV 레인 매핑 max_abs_err=0. 2) 온라인 소프트맥스 max_abs_err=0.
  3) SWA 경계 CPU 대조 4.17e-5, 타일 로드 520회(창 밖 512타일 스킵).
  4) ctx 170/2677/8192 SWA·Global cuBLAS BF16 TC 대조 최대 3.23e-5(CPU 샘플 9.2e-5).
  5) 속도(rows=2048/청크/층): SWA 8K/16K 2.30ms, Global 8K 8.24ms·16K 18.37ms.
- **완료:** 서버 `/tmp/fa2_test` 임시 산출물 정리, 운영 `:8096`·3060 무접촉.

## 확정된 결정
- 신규 커널은 `flash_attn2_sm86.cu` 별도 cubin으로 빌드·등록하고 안전 폴백 유지.
- KV 셀은 GPU 실제 레이아웃(half 그룹 스케일 2개 + INT8 코드)을 그대로 디코드한다.
- QK/PV 워프 레이아웃은 Q 16행×128, 키 타일 32개, P BF16 SRAM 경유 m16n8k16.
- `DS_FLASH_ATTN2` 기본 활성(`=0`이면 비활성)이며, 형상 미적격·오류 시 기존 경로 폴백.
- SWA 키 타일은 블록 쿼리 16행의 최소 쿼리 위치 기준 창부터 타일 단위로만 순회한다.

## 실패한 시도
- 커널/설계 재시도 없음(초기 컴파일부터 spill 0·4단계 통과). 초기 Rust 테스트의
  usize 뺄셈 언더플로와 기대 타일 오프셋 오류는 테스트 값만 수정했다.

## 다음 할 일
- 실제 Muse 30B 8K/16K end-to-end 프리필에서 `DS_FLASH_ATTN2=0` 대비 속도·수치 A/B 측정.
- 필요 시 8워프/더 큰 Bc KV 타일 재사용으로 Global 16K 추가 가속 검토.
