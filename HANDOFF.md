# DS_SM86 HANDOFF (2026-12-21, feat/drafter-qx-rejection-sampling)

## 1. 현재 상태
- **완료 (1순위 A: 드래프터 q(x) 반영 무손실 거절 샘플링):**
  - `draft_sample_topkp_f32_kernel`(embed_lmhead.cu): temp>0에서 DFlash2 초안 15행의 로짓으로 Top-K(k<=64)+Softmax+Top-P q(x)를 만들고 x~q(x) 샘플링. `(token_id, prob)` Top-K 쌍을 선할당 7,680B VRAM 버퍼(`DflashGpuState.q_pairs`)에 기록, 추론 중 동적 할당 0회.
  - `lm_head_sample_topkp_f32_kernel`: `sample_cfg[3]` q_valid + q 버퍼 포인터로 `min(1,p(x_d)/q(x_d))` 수락, 거절 시 타깃 Top-K 후보별 q 조회 후 `norm(max(0,p-q))` 재샘플링(합계<=0이면 p 폴백). q 미유효/`temp==0`/기존 폴백 경로는 100% 유지.
  - verify_graph는 고정 q 포인터 + 16B sample_cfg H2D 갱신만 사용해 재캡처 없음, 68B Pinned D2H 유지. ptxas spill 0 B 확인(`lm_head_sample_topkp_f32_kernel` 36 regs, `draft_sample_topkp_f32_kernel` 40 regs).
  - CPU 참조(embed_ref.rs): `sample_topkp_verify_pq_ref`, `rejection_residual_probs_ref`, `draft_sample_q_ref` 및 몬테카를로 분포 일치·점질량 대비 수락률 상승 테스트 추가.
- **검증:** `cargo test --workspace --offline` 전 크레이트 PASS (ds-core 90, ds-cuda 165, ds-models 61, ds-pack 2, ds-server 27; Rust 경고 0).

## 2. 확정된 결정
- 드래프터 q 버퍼는 `DflashGpuState` 로드 시 1회 `mem_alloc(7680)` 선할당하고 `uint2(token_id, prob_bits)` 쌍으로 15×64 고정 레이아웃 사용.
- q 유효성은 `sample_cfg` 4번째 u32(q_valid)로 전달해 verify_graph 재캡처 없이 점질량/`p/q` 경로를 전환한다.
- q(x_d)가 0 이하인 비정상 행은 기존 점질량 경로로 안전 폴백한다.

## 3. 실패한 시도 (재시도 금지)
- 없음(로컬 Windows에는 nvcc가 없어 mock 빌드, cubin/spill 검증은 동일망 Linux 3060에서 nvcc로 수행).

## 4. 다음 할 일
- Linux RTX 3090에서 `temp=0.6, top_p=0.95, top_k=40`, `DS_SPEC_DECODE=1`로 DFlash2 p/q 수락률·분포 실측 검증.
- `crates/ds-server` 및 Prefix Caching 작업과 병합 시 q_valid/sample_cfg ABI 충돌 여부 확인.
