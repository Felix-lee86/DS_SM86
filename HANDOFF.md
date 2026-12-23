# HANDOFF (2026-12-23 · 12GB 저-VRAM Stage 3 — feat/12g-low-vram-t3, main 미병합·팀장 검수 대기)

## 현재 상태
- 브랜치 `feat/12g-low-vram-t3` 푸시 완료. **실측 nvidia-smi GPU0 11,204 MiB ≤ 11,264 캡 달성**(t3+DFlash2-t2, DS_MAX_CONTEXT=131072, 가드 통과, backend=cuda_sm86).
- 내역(기동 직후 11,203): 적재전 279 + 타깃 9,651 + 드래프터 718 + KV풀 171 + 스크래치 273 (Stage2 11,872 대비 -668).
- 검증: 로컬 `cargo test --workspace --offline` PASS/경고 0, t3 11GiB 게이트 `direct 8/8 · cross 8/8 LOSSLESS`, 32K 3-Needle PASS, 프리필 4K/16K/32K=1651/1673/1401 tok/s, sparkDash T0 평균 398.6 / T0.7 387.2 tok/s(AR 56.3).

## 확정된 결정
- **500 버그 원인**: 호스트 임베딩 모드의 eager 검증(`run_muse_gpu_spec_window`)이 `token_ids_dev`를 업로드하지 않아 topkp 거절 커널이 stale 초안 ID를 읽음(t3 아님, 저-VRAM/DS_EMBED_ON_HOST + DDTREE=0 + T>0). 수정: 호스트임베딩 시 topkp 직전 `upload_token_ids`.
- **6/8 건**: 현재 빌드·원본 게이트 프롬프트·lowvram_bench 프롬프트(600토큰)·24GB/저-VRAM/DDT0·1 전부 8/8. Stage2의 6/8은 재현 불가(Stage2 하네스 차이 추정).
- 저-VRAM 기본값은 `gpu_profile.rs`가 기동 시 미지정 env만 채움(사용자 env 우선): 예산≤12288 → 행512·Near16K·DDTREE=0·host embed, 12G/16G/24G 등급, SM≤36 → splitws 완화(`DS_LOW_SM`). 시험용 `DS_GPU_PROFILE_VRAM_MIB/SM` 오버라이드.
- DDTREE off면 selector 코드북(BF16 201 MiB + 원본 u8 ~100 MiB) 미적재, 선형 체인은 Top-1(compat=0) → 오히려 빠름(T0 267→399).
- FFN INT8 디코드 N 2분할(`weight_i8_n_split`, cuBLAS `ldc`) -63 MiB, 정수 GEMM이라 비트 동일. 24GB 모드 경로 무변경(예산 미설정 시 split=1).

## 실패/한계 (재시도 전 확인)
- `fitq_splitws_ws`는 5 MiB뿐이라 32→16행 축소 효과 없음(미적용).
- **저-VRAM 비전 불가**: ViT 가중치 핑퐁 스크래치 151.6 MB 필요, out2(행512)=75MB/행1024도 149.9MB로 부족 → 비전은 `vision` 전용 스크래치 필요(후속). 24GB 모드 비전은 무영향.
- 프리필은 행 1024→512로 4K/16K/32K 2162/2034/2030 → 1651/1673/1401 tok/s로 하락(캡 달성 대가).

## 다음 할 일
1. 팀장 검수 후 main 병합. 2. 저-VRAM 비전 스크래치 분리(`encode_request_images`, `engine.rs`). 3. 프리필 청크 하락 완화 검토(`low_vram.rs` 행 수 vs 캡 여유 60 MiB).
