# HANDOFF — DS_SM86 (Phase 6: M=16/32 NVFP4 mma.sync 검증창 커널)

## 현재 상태
- **완료:** `kernels/sm86/nvfp4_gemv.cu`에 `nvfp4_mma_m16_bf16_kernel` / `nvfp4_mma_m16_bf16_softcap_kernel` 추가.
  M=1..32(최대 4개 8토큰 블록) 전용, `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`,
  토큰 블록 수 템플릿(TB=1..4) 분기·HMMA 인터리브, 가중치 1회 스트리밍.
- **완료:** `nvfp4_dot.cuh`에 E2M1→BF16 비트 디코드(`e2m1_decode_bf16_branchless`) 추가, `init_pairs`가 직접 사용.
- **완료:** `cubin_registry.rs`(KernelId 2종), `gemv_ref.rs`(4단계 CPU 참조/테스트), `muse_gpu_exec.rs`
  (`uses_m17_verify` 경로는 MmaM16, LM-head 배치도 MmaM16Softcap, 레거시 프리필 m64 폴백 유지) 연동.
- **검증:** `cargo test --workspace --offline` 전 크레이트 PASS (ds-core 90, ds-cuda 142, ds-models 37, ds-pack 2, ds-server 15).
- **검증:** Linux 3090 `nvcc -O3 -arch=sm_86 -cubin --ptxas-options=-v`: 두 신규 커널 0 spill
  (71/72 regs, 17,920B smem). 실 GPU 마이크로테스트(`scripts/cuda_tests/nvfp4_mma_m16_microtest.cu`)
  1~4단계 + softcap 전부 PASS(4단계 72형상/38,016원소 불일치 0, max_abs=max_rel=0).
  M=17 속도: N=19968/K=6656 m64 0.322→0.136ms(2.36x), LM-head N=151936 2.340→0.918ms(2.55x).

## 확정된 결정
- 신규 커널은 기존 `nvfp4_gemv` cubin 산출물에 함께 컴파일·등록(별도 cubin 없음).
- `uses_m17_verify`(rows 2..17, 커널 자체는 ≤32 지원)만 MmaM16 사용, 순차 프리필 및 DFlash 투영은 기존 m64 유지.
- K 프래그먼트는 4레인×8k 청크를 양 피연산자 동일 순열로 매핑(m64 검증 방식과 동일), BF16 가중치 스케일은
  E4M3×E2M1 정확 곱, F32 글로벌 스케일은 누산 후 1회 적용.

## 실패한 시도
- 초기 런타임 `if (b < num_tb)` 루프 커널은 1.15~1.49x에 그침(분기·의존 HMMA 직렬화).
  → 컴파일 타임 TB 템플릿 + t-외부/b-내부 HMMA 인터리브로 2.35~2.55x 달성.
- 서버 `/tmp/ds_m16mma_verify` 테스트 산출물은 정리 완료. 운영 :8096·3060 미접촉.

## 다음 할 일
- 실제 Muse 30B 서버에서 `spec16` 검증창 end-to-end 48ms→20~24ms 실측(현재 마이크로벤치 2.3~2.55x).
- 필요 시 4워프/8워프 분담 최적화 및 어텐션 경로 추가 가속 검토.
