# HANDOFF (2026-12-23 · 비전 main 병합 + 라인업 반영 완료)

## 현재 상태
- **1순위 비전(Zero-VRAM) 완료**: `feat/vision-zero-vram` → `main` 병합(`2c4118b`), 로컬·원격 브랜치 삭제.
- Linux `/projects/DS_SM86` main pull + `ds-server` 정식 release 빌드(오프라인, 39s) 완료.
- 대시보드 라인업 `muse-glimmer`만 갱신: `lineups.json`(label/note에 Vision), `sync_pi_8096.py`(이름 Vision, `input:["text","image"]`는 muse-glimmer만), `lineup.sh wait_up_dolsoe`(`ready==true` AND `backend==cuda_sm86`, 755 felix 유지).
- 실기동 검증: `/health` `vision:true, backend:cuda_sm86, ready:true`; `lineups.state()` `active=muse-glimmer, script_ok=True`; GPU0 22,530 MiB. 이후 `lineup.sh stop` 완료(컨테이너·ds-server 0, :8096 down, GPU0 1 MiB/290W, GPU1 10,726 MiB 무변경).
- 비전 구현 요약: `VisionExecutor` 세션 cuBLAS 공유, 50층 ViT 3.84GB를 +8MiB VRAM으로 처리(≈441ms/장), content 배열 image_url 파싱, 이미지 요청은 KV 캐시 전부 우회.

## 확정된 결정
- 정규화 기본 `VisionNorm::HALF`(`DS_VISION_NORM=imagenet` A/B), `DS_VISION_PATH`(기본 모델 dir `vision.safetensors`), `DS_VISION_MAX_TOKENS`(기본 1024, ≤4096).
- 이미지 요청은 VRAM/RAM/Block-KV/Lego 매칭·selective prefill 우회, 요청 후 세션 리셋.

## 실패한 시도 (재시도 금지)
- 사용자 content에 리터럴 `<|patch|>` 삽입: 템플릿 이스케이프로 토큰화 안 됨 → IMAGE_MARKER(U+E000) 방식 사용.

## 다음 할 일 (순서)
1. 12GB 저-VRAM 지원
2. 능동 드래프터 Phase 3
3. 기타 (비전 잔여 +8MiB 절감, 441ms 인코딩 최적화: `crates/ds-cuda/src/vision.rs`)
