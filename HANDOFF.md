# DS_SM86 HANDOFF (2026-12-21, feat/gpu-topkp-rejection-sampling)

## 1. 현재 상태
- **완료 (브랜치 `feat/gpu-topkp-rejection-sampling`):**
  - **GPU Top-K/Top-P + 거절 샘플링 커널 (`kernels/sm86/embed_lmhead.cu`):**
    - `lm_head_sample_topkp_f32_kernel`(grid=rows, block=256): temperature 스케일 → 정확 Top-K(1..64) → Softmax → Top-P(0<top_p<=1) → SplitMix64(seed^step^row) RNG.
    - 드래프터 점질량 초안은 `p(draft_id)` 확률로 수락, 거절 시 draft 제외 잔여 분포에서 재샘플링(통계적 무손실). 보너스 행은 타깃 분포 샘플링.
    - `lm_head_topkp_finalize_kernel`이 접두 수락 개수를 68B 출력 17번째 슬롯에 기록.
    - 서버 `nvcc -O3 -arch=sm_86 -cubin -Xptxas -v`: **spill 0 B**, 37 regs, 정적 smem 848B + 동적 비트셋 25,264B.
    - `cubin_registry.rs`/`lib.rs`/`embed_ref.rs`: 신규 `KernelId` 2종 등록, CPU 참조 구현·런치 계산기·경계/분포/KL/무손실 몬테카를로 테스트 추가.
  - **세션/엔진 연동 (`muse_gpu_exec.rs`, `engine.rs`, `spec_decode.rs`):**
    - `gpu_topkp_sampling_supported`: `temp>0` + `1<=top_k<=64` + `0<top_p<=1.0`.
    - RNG(seed/step) 16B + 샘플 설정(top_k/temp/top_p) 16B 선할당 디바이스 버퍼를 매 스텝 H2D 갱신 → `verify_graph` 재캡처 없이 재생.
    - 검증창/단일 토큰/프리필 마지막 토큰 모두 GPU 샘플링 + 68B Pinned D2H(13MB 로짓 D2H 제거).
    - verify_graph는 argmax/topkp 모드 전환 시 1회만 재캡처(`verify_graph_topkp` 추적).
    - `top_k==0`/`top_k>64`/`top_p` 범위 밖/`DS_DEBUG_LOGITS=1`은 기존 호스트 샘플링으로 안전 폴백.
  - **검증:** `cargo test --workspace --offline` 전 크레이트 **340 PASS**(90+161+61+2+26), Rust 경고 0. `crates/ds-server` 미수정.

## 2. 확정된 결정
- Top-K/Top-P GPU 경로는 Top-K 1..64만 정확 지원. `top_k==0`(비활성)이나 `>64`는 호스트 폴백.
- 거절 샘플링은 DFlash2 드래프터가 결정론적/점질량 초안을 내는 구조에 맞춰 `q=δ_draft`로 정규화: 수락확률 `p(draft)`, 거절 시 `p`에서 draft만 제외 후 정규화.
- 68B 출력 슬롯 레이아웃: `[0..15]` 행별 토큰 ID + `[16]` 접두 수락 개수(기존 `argmax_dev`/`argmax_pinned` 68B 재사용).
- 구성(온도/top_k/top_p)은 그래프 인자가 아닌 16B 디바이스 버퍼로 전달해 요청 간 설정 변경도 재캡처 없이 재생.
- `DS_DEBUG_LOGITS=1`은 진단용 기존 호스트 로짓 경로 유지.

## 3. 실패한 시도 (재시도 금지)
- (해당 없음 — 컴파일/테스트 실패는 참조 테스트 입력 행 수 누락 2건 수정으로 해소.)

## 4. 다음 할 일
- Linux RTX 3090에서 `DS_SPEC_DECODE=1` + `temperature=0.6, top_p=0.95, top_k=40` 실요청으로 `verify_graph` 캡처/재생, 68B D2H, Decode `37 → 110~150+ tok/s` 및 수락률/정확도 실측.
- `DS_DEBUG_SPEC=1`로 창별 수락률·draft_ms·verify_ms 확인, 필요 시 Top-K 선택 패스 성능 튜닝(현재 40패스 비트셋 스캔).
