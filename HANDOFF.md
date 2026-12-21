# DS_SM86 HANDOFF (2026-12-21) — M=16 N64 MMA 대역폭 + Adaptive Spec

## 1. 현재 상태
- 브랜치 `feat/m16-mma-bandwidth-and-adaptive-spec` 구현 완료, `cargo test --workspace --offline` 전 크레이트 PASS(364 passed, 0 failed, Rust 경고 0).
- `nvfp4_mma_m16_n64_bf16_kernel` / `_softcap_kernel` 추가: N_tile=64·K_tile=256, cp.async 2-stage 더블버퍼, SMEM 34.8KB, XOR 스위즐, prmt E2M1/E4M3 레지스터 디코드(원 LUT 비트 일치 전수 검증), split_k(atomicAdd) + `nvfp4_zero_f32_kernel`.
- Rust 서빙 디스패치(`muse_gpu_exec.rs`): rows 2..16 + n%64==0 + k%256==0이면 N64 커널, split_k>1이면 선행 zero 커널. LM-head 배치도 동일 적용.
- `nvfp4_dot<Head>`(M=1 GEMV): SMEM LUT 제거, prmt 디코드 + uint4 2× 언롤.
- Adaptive Speculation(`engine.rs`): 최근 4창 수락 토큰 이동평균 < 0.8이면 8토큰 쿨다운 M=1 전환 후 재개. `DS_ADAPTIVE_SPEC=0` 비활성, 기본 ON.
- ptxas spill 0 B: 신규/기존 전 커널 0 B(최대 n64 softcap 122 regs).

## 2. 마이크로테스트 A/B (RTX 3090, M=16, 50회 평균, ms)
- 6656×6656: 원본 0.050 → 0.044
- 19968×6656: 원본 0.137 → 0.105 (≈712 GB/s)
- 6656×19968: 원본 0.153 → 0.123
- 4096×6656: 원본 0.043 → 0.030
- LM-head 151936×6656: 원본 0.927 → 0.803, softcap 0.984 → 0.857
- M1 GEMV: N=19968/K=6656 0.097ms(769 GB/s), LM-head 0.692ms(821 GB/s)
- 마이크로테스트 1/1b/2/3/4/4b/5단계 전부 PASS, FP32 참조 불일치 0·max_abs=0.

## 3. 확정된 결정
- M<=16 프로덕션 경로는 N64/K256 cp.async 커널, K가 256 비배수이거나 M=17..32는 기존 `nvfp4_mma_m16_bf16_kernel` 폴백 유지(기존 소스 계약 테스트 보존).
- N64 SMEM은 `s_packed[2][64][32]`(32워드 XOR 스위즐) + `s_scales[2][64][16]` + `s_x[2][16][32]`(rotate+parity 스위즐) = 34,816B.
- split_k 목표 블록 164, `num_tiles=k/256`으로 상한. split_k>1은 출력 0 초기화 후 atomicAdd.

## 4. 실패한 시도
- NT4(128 regs)·uint2 64-reg·SMEM LUT 제거 후 전역 스케일 직접 로드/레지스터 프리페치: 점유율은 올랐으나 스케일 비응집 트래픽·파이프라인 악화로 모두 느려짐 → 폐기.
- M1 prmt 디코드는 상수/랜덤 마이크로벤치에서 기존 LUT 대비 소폭 낮은 구간도 있으나 지시대로 LUT 제거·2× 언롤 적용 유지.

## 5. 다음 할 일
- 원격 RTX 3090에서 `cargo build --release` 후 `:8096`은 건드리지 말고 별도 포트/마이크로테스트로 N64 디스패치 E2E 확인.
- 실제 서빙 M=16 검증 52층 ms 및 Adaptive Spec 로그(`DS_DEBUG_SPEC=1`) 확인 후 배포 판단.
