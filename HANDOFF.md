# HANDOFF — DS_SM86 (Phase 5-7: 실제 dflash.* GPU 상주 DFlash2 드래프터 로더·순전파)

## 현재 상태
- **완료:** 실제 `Muse-Glimmer-1.5-30B-NVFP4.basalt` v2 `dflash.*` 125텐서(BF16 45·NVFP4 40·F32 40, 1.87GB)의 형상/바이트 실측 대조 통과.
- **완료:** `crates/ds-cuda/src/dflash_weights.rs` 신규 — DFlash 텐서 매핑(256B 정렬 VRAM 오프셋), NVFP4 128행 타일 스케일 선형화, VRAM 스트리밍 로더, 62MB급 순전파 스크래치 레이아웃, 125텐서 단위 테스트.
- **완료:** `kernels/sm86/dflash2.cu` 신규 — 임베딩(무정규화)·RMSNorm·2-tap 동적 컨볼루션·Q/KV norm+RoPE·비인과 블록 GQA 어텐션·selector top-k/경로·BF16 GEMM. 서버 nvcc sm_86 cubin 컴파일 성공.
- **완료:** `muse_gpu_exec.rs` — `DflashGpuState`(가중치 VRAM 상주 + 스크래치/링/탭 캡처), 타깃 레이어 `[1,13,25,37,49]` 잔차 캡처 훅, `commit_rows`(fc 5탭 합산→hidden_norm→층별 K/V 링), `draft`(5층 순전파→LM-head raw logits→selector 15초안).
- **완료:** `engine.rs` — 일반/그래프/검증창/프리필(≤17행) 캡처 훅, 수락 행만 드래프터 링 커밋, GPU 초안 실패 시 기존 bigram 폴백. `spec_decode.rs`에 `propose_gpu_or_fallback` 연동.
- **검증:** `cargo test --workspace --offline` 전 크레이트 PASS (ds-core 90, ds-cuda 138, ds-models 37, ds-pack 2, ds-server 15).

## 확정된 결정
- DFlash 실측 형상은 `H=6656, FF=19968, Q=4096, KV=1024, 5층, block=16, rank=256, top_k=16`이며 `dflash_weights.rs` 상수로 고정.
- 프리필 배치 >17행은 탭 캡처를 생략하고 안전 폴백(링은 이후 디코드 스텝부터 누적). 검증창 M≤17은 매 창 정확 캡처·수락 행만 커밋.
- `dflash.*` 미포함/적재 실패/mock 환경은 `MuseGpuState.dflash = None`으로 기존 경로 유지.

## 실패한 시도
- 없음.

## 다음 할 일
- Linux RTX 3090에서 통합 실측: `DS_SPEC_DECODE=1`로 DFlash2 초안 수락률·디코드 tok/s 측정(목표 100~150 tok/s).
- 프리필 >17행에서도 드래프터 링을 채우도록 2048행 탭 누적(fc 즉시 투영) 최적화 검토.
- `DflashDrafter` tree/분기 초안(UBTree) 및 창 단위 CUDA Graph 결합 검토.
