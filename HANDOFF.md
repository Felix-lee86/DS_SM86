# HANDOFF (2026-12-23 · 비전 Stage 2)

## 현재 상태
- 브랜치 `feat/vision-zero-vram`(main 8221b18 기준): Muse-Glimmer 비전 Zero-VRAM ViT 인코더 구현·검증 완료(미병합).
- `kernels/sm86/vision_sm86.cu`(10커널, 전부 stack 0 / spill 0), `crates/ds-cuda/src/vision.rs`, `cublas_bf16.rs`에 `gemm_bf16_row_nt` 1메서드 추가, `scripts/vision/dump_rgb.py`.
- 서버 골든 검증(RTX 3090): test_sign/test_rect `projected`·`projected_perception_norm` cos ≥ 0.99993(대부분 1.000000), 1장 인코딩 ≈ 430 ms(워밍업 후 best-of-3).
- 종료 상태: GPU0 1 MiB, GPU1 10,726 MiB, 290 W, :8096 미기동.

## 확정된 결정
- 가중치는 호스트 힙(`VisionWeights::load(path)`, CUDA 불필요, VRAM 0 B) → Pinned 스테이징 2슬롯(148 MB) → 레이어 단위 H2D(별도 스트림, 디바이스 Ping-Pong 슬롯 2개).
- 정밀도: residual·GEMM 출력·어텐션 FP32. GEMM 입력은 BF16 hi/lo 2항 분할(행 [0,n)=hi,[n,2n)=lo, m=2n) — 패치 임베딩은 가중치 hi/lo까지 3항.
- MLP는 512행 청크(스크래치 상한). 활성화 스크래치 n=1196 패치 ≈ 150 MB, 가중치 스크래치 ≈ 150 MB(둘 다 312 MiB 안).
- 입력 정규화는 골든(`ref_vision.py`)과 같은 ImageNet mean/std(`VisionNorm::IMAGENET`). 지시서의 (p/255-0.5)/0.5는 `VisionNorm::HALF`로 제공(골든 불일치라 기본값 아님).
- Lanczos 리사이즈는 미구현: raw RGB 입력 API(`preprocess_rgb_patches`)만. 골든 입력은 `scripts/vision/dump_rgb.py`(서버 PIL)로 `<tag>_rgb.bin` 생성.

## 실패한 시도 (재시도 금지)
- 전 가중치 3.6 GB Pinned 적재: GPU 페이지테이블로 VRAM +6 MiB → 0 B 불가. 호스트 힙 + 스테이징 2슬롯으로 전환.
- BF16 단일 GEMM 입력/BF16 중간 출력: cos 0.91(test_sign)로 미달 → hi/lo 분할로 해결.
- RoPE `sincosf`: 스택 32 B(Payne-Hanek) → Cody-Waite + `__sincosf`로 0 B.

## 다음 할 일
1. `VisionExecutor::new`가 모듈·cuBLAS 핸들·스트림·스테이징으로 VRAM +12 MiB 사용(주로 cuBLAS 핸들 추정) → 서빙 통합 시 기존 `CublasBf16`/스트림 재사용으로 0화. (`crates/ds-cuda/src/vision.rs`)
2. 속도(430 ms): 호스트 memcpy 병목 가능·분할 GEMM 2배 비용·어텐션 SIMT. 최적화는 프로파일 후.
3. ds-server `image_url` 연동(디코드+Lanczos3 리사이즈, 프리필 스크래치 포인터 전달), 토큰 임베딩 삽입.
4. 재검증: 서버 `cargo test --release --offline -p ds-cuda -- --ignored --nocapture vision_golden_parity` (PATH/CARGO_HOME은 서버 기존 지침 참고).
