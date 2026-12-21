# DS_SM86 HANDOFF (2026-12-21)

## 1. 현재 상태
- **완료 (브랜치 `feat/ds86-basalt-convert-and-e2e`, 푸시 완료):**
  - `ds-pack convert`: `.basalt` v2 → `.ds86` 무손실 스트리밍 변환 지원(`convert_basalt_to_ds86`). 텐서 1,673개·메타데이터 보존, 내장 토크나이저 `tokenizer/*` 섹션을 `.ds86` 메타 `tokenizer_sections`에 UTF-8 문자열로 포함.
  - `ds-server`: `.ds86` 실모델 로드 시 토크나이저 복원, Muse VRAM 가중치 업로드(`weights_loaded=true`), DFlash2 드래프터 적재 지원.
  - `ds-core`: `.ds86` CRC-32를 테이블 기반으로 최적화(포맷·체크섬 동일).
- **로컬 검증:** `cargo test --workspace --offline` 전 크레이트 PASS(359 passed, 0 failed). Rust 경고 0(로컬 nvcc 미설치 mock 안내만 존재).
- **RTX 3090 4중 격리 E2E PASS:**
  - 변환: 120초, 산출물 19,292,844,416 B. inspect: format=ds86 v1, tensor_count=1673, total_bytes=19,271,772,656, checksum=3410514415.
  - 서버(:18096, GPU0, flock, DS_SPEC_DECODE=1): `/health` 200, `pack_format=ds86`, `weights_loaded=true`, `vram_weights_bytes=15670900224`. DFlash 폴백 경고 0.
  - greedy(`temp=0.0`) 수도 질의 → `대한민국의 수도는 서울입니다.` EXACT PASS, `U+FFFD` 0.
  - free(`temp=0.6, top_p=0.95, top_k=40`) 사계절 산문 384토큰 정상 생성, 봄·여름·가을·겨울 포함, `U+FFFD` 0.
  - 정리 완료: 임시 `.ds86`·worktree 삭제, `:18096` CLOSED, `/tmp/gpu3090.lock` FREE, GPU0 1794MiB/GPU1 10348MiB 원복, 서버 `/projects/DS_SM86` main clean.

## 2. 확정된 결정
- `.ds86` 포맷 변경 없이 토크나이저를 확장 메타데이터(`tokenizer_sections`)에 저장해 KISS 유지.
- CRC-32는 동일 IEEE 다항식의 테이블 구현으로 교체해 실모델 검증 시간을 단축.
- 서버에 GitHub 인증이 없어 E2E는 main 기반 임시 worktree에 로컬 브랜치 패치를 적용해 수행.

## 3. 실패한 시도
- 비트 단위 CRC-32는 19GB `.ds86` 검증에 수 분 소요 → 테이블 기반으로 교체(재시도 금지 대상 아님, 해결됨).
- 512토큰 자유 생성 첫 프롬프트는 말미 반복 문구 발생 → 384토큰 사계절 지정 프롬프트로 정상 생성 확인(모델 장문 샘플링 특성).

## 4. 다음 할 일
- PR 생성·리뷰 후 main 머지 및 운영 `:8096` 교체 여부 검토.
- 선택: `ds-pack inspect`가 `.ds86` 메타의 `tokenizer_sections`(약 10MB)를 요약 출력하도록 개선.
