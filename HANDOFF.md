# HANDOFF (2026-12-23 · 12GB 저-VRAM 비전 완성 — feat/12g-low-vram-t3, main 미병합·팀장 검수 대기)

## 현재 상태
- 브랜치 `feat/12g-low-vram-t3` 푸시 완료(비전 커밋 `429b20f`). 11 GiB 캡(11,264)에서 **t3 + Zero-VRAM 비전 동작**: 기동 11,206 MiB, 이미지 3종 처리 후 11,208 MiB(추가 VRAM 0 B).
- 비전 저-VRAM 모드 = **단일 슬롯 스트리밍**: `attn_norm_in..w8a8_workspace` 아레나(프리필 직전 100% 유휴)를 `[가중치 1슬롯+misc 77.6MB | 활성화 177.8MB]`로 분할. ViT 50층·프로젝터 3층(fc1/fc2/proj) 순차 H2D, 호스트 Pinned도 1슬롯, MLP 청크 128, `max_tokens` 자동 클램프(1024→484).
- 24GB(t4, out/out2 각 ≥300 MiB)는 기존 2슬롯 Ping-Pong 무변경: max_tokens=1024, 인코딩 433~545 ms.
- 검증: 로컬/서버 `cargo test --workspace --offline` PASS(경고 0), 실이미지 3종 정답, t3 텍스트 spec vs AR **8/8 LOSSLESS**(이미지 요청 후).

## 확정된 결정
- 저-VRAM 모드 판정은 `plan_vision_scratch`(vision.rs): out_i32·out2_i32 모두 300 MiB 이상이면 2슬롯, 아니면 1슬롯. `VisionExecutor::new_shared_slots`로 Pinned 스테이징 크기도 슬롯 수에 맞춤.
- 저-VRAM 프로젝터 FP32 출력은 mlp_c 버퍼를 `max(청크, 2·n_out·6656·4)`로 확장해 수용.
- 저-VRAM 기본 clamp 상한 `VISION_LOW_VRAM_MAX_TOKENS=512`(engine.rs), 실제 값은 가용 활성화 바이트로 재클램프.

## 실패/한계
- 단일 슬롯은 레이어 프리패치 불가 → 인코딩 ~700~800 ms(24GB 0.44 s 대비 +60~80%), 총 응답 1.5~2.0 s.
- 프리필 행 512 하락(Stage 3) 그대로. 이미지 > 484 토큰은 자동 리사이즈.

## 다음 할 일
1. 팀장 검수 후 `feat/12g-low-vram-t3` main 병합.
2. 3060 12GB 실기 테스트: 서버 `/tmp/ds-server.12g`(비전 포함 12G 바이너리) 사용, `scripts/lowvram_bench.py` 병행.
3. 프리필 청크 하락 완화(`low_vram.rs`).
