# HANDOFF — DS_SM86 (Phase 5 DFlash M=17 무손실 투기적 검증 연결)

## 현재 상태
- Linux 서버 `/projects/runtime/basalt-sm86` 및 `Muse-Glimmer-1.5-30B-NVFP4.basalt`를 읽기 전용 확인.
  - DFlash 구조: 5층, block16, hidden6656, FF19968, heads32/kv8/head_dim128, window2048,
    mask_token 201818, target_layers `[1,13,25,37,49]`, conv kernel2/group16,
    selector rank256/top-k16, rope_theta 500000.
  - 팩 내 `dflash.fc.{0..4}`, `dflash.hidden_norm`, `dflash.norm`, `dflash.selector.{hidden,pred,succ}`,
    `dflash.blk.{0..4}.*`(NVFP4 투영 + BF16 norm/conv) 존재 확인.
- `ds-cuda`: `StepMeta::tree_verify/try_tree_verify`, M=K+1 배치 최종 RMSNorm+LM-head
  (`nvfp4_verify_m17_lut_kernel`) 및 배치 로짓 D2H 경로 추가.
- `ds-models`: `spec_decode.rs`(DS_SPEC_DECODE 기본 off, K<=16/컨텍스트 상한, DFlash 구조/초안 공급기),
  `engine.rs`에 `propose → verify(M=K+1) → accepted KV commit` 투기적 디코드 루프 연결.
- 단위 테스트: greedy 무손실 일치, K=16 수락/거절 경계, WindowKvScratch 롤백, StepMeta 검증 추가.
- `cargo test --workspace --offline` 전 크레이트 PASS.

## 확정된 결정
- 검증 중 신규 KV는 기존 `WindowKvScratch`에만 기록하고, 수락된 `루트+accepted` 행만
  `kv_commit_batch_kernel`로 확정 KV에 커밋한다. 거절 행은 삭제/복사 없이 다음 창에서 덮어쓴다(롤백 복사 0회).
- 검증 배치 입력은 `[루트, 초안 K]`(`M=K+1<=17`), 타깃 로짓 행 `accepted`의 보너스/교정 분포를
  다음 창 루트 분포로 넘겨 전 창에서 greedy 출력 무손실을 유지한다.
- 투기적 디코드는 현재 greedy 샘플링에서만 활성화하며, stochastic은 기존 M=1 경로를 유지한다.

## 실패한 시도
- 없음.

## 다음 할 일
- 실제 DFlash 5층 드래프터(conv/selector 포함) GPU 전진 커널과 가중치 VRAM 적재를
  `spec_decode::DflashDrafter::propose` 뒤에 연결해 실제 수락률·속도(목표 80~150+ tok/s) 실측.
- M=17 검증 창 고정 주소 `StepMeta` CUDA Graph 캡처/재생(M17 버킷) 최적화.
- 관련 파일: `crates/ds-models/src/spec_decode.rs`, `crates/ds-models/src/engine.rs`,
  `crates/ds-cuda/src/muse_gpu_exec.rs`, `crates/ds-cuda/src/gpu_worker.rs`, `crates/ds-core/src/sampler.rs`.
