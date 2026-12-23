# 변경 이력 (Changelog)

이 프로젝트는 [Semantic Versioning](https://semver.org/lang/ko/)을 따르며, 이 문서는 [Keep a Changelog](https://keepachangelog.com/ko/1.1.0/) 형식을 참고합니다.

## 버전 규칙

- **메이저 (`X.0.0`)**: 아키텍처·양자화 포맷·API 호환성 세대 전환 (호환되지 않는 변경 포함)
- **마이너 (`X.Y.0`)**: 하위 호환 신규 기능·성능 트랙 추가
- **패치 (`X.Y.Z`)**: 버그픽스·문제해결

## [2.1.0] - 2026-12-24 (마이너 업데이트 — 기능 추가·성능 개선·버그 수정)

### 추가 (Added)
- **OpenAI API 7종 호환성 완성**: 기본 `max_new_tokens=4096`(`DS_DEFAULT_MAX_TOKENS`), `-1`/`0` 수용, CORS + `OPTIONS 204`, 표준 SSE(`event:` 제거 + `stream_options.include_usage`), `stop` 문자열·배열(본문 채널 전용), `developer`/`tool` role, `finish_reason`(`stop`/`length`/`tool_calls`), `DS_DEFAULT_REASONING_EFFORT=high` + `xhigh` + `/health` 노출.
- **공식 Muse-Glimmer 도구 호출**: `tools` / `tool_calls` / `tool_choice` / `response_format` / `<atem:function_calls>` 파싱 및 스트리밍 `delta.tool_calls` 방출(2턴 E2E 비스트리밍·스트리밍 실기 검증 완료).
- **Near-VRAM `O(1)` Direct Exact-Bound Sparse 디코드**: `DS_NEAR_SPARSE=1`, `DS_DECODE_SPARSE_TOPK=160`, `DS_FA2_SPARSE_TOPK=0`과 독립 동작, `kv_gather` 복사 제거, `verify_sparse_graph` / `tree_verify_sparse_graph` / `decode_sparse_graph` CUDA Graph 슬롯, 1K~12K 단문은 기존 Dense 그래프 유지로 0 회귀·비트 동일.

### 성능 실측 (Benchmarks, RTX 3090 290W, `DFlash2-FITQ-t2`)
- **55K**: `32.80 → 29.33~29.70 ms/rnd` (`-3.1~3.5 ms`)
- **100K**: `37.78 → 29.68 ms/rnd` (`-8.10 ms`, `P1 69.1 → 89.8 tok/s` `+30.0%`, `P3 40.4 → 50.7 tok/s` `+25.5%`)
- **57,176토큰 3종 바늘(45% 위치, Dense 프리필 기준)**: Dense `31.966 ms` vs Near-Sparse `29.713 ms` (3/3 정확 일치 + `tree_verify_sparse_graph` 캡처·재생)
- **1K 단문 6종(P1/P2/P3 + Spark 3종)**: 6/6 비트 동일, `round_ms` 회귀 0
- **기본 드래프터 `DFlash2-FITQ-t2` 유지 확정**: `t4` 대비 전 구간 `draft -0.70~0.85 ms`, Spark 3종 전승, VRAM `-610 MiB`, `lmhead_svd512.bin` 자동탐색 PASS

### 수정 (Fixed)
- 24GB 모드 비전 대형 이미지(`~690토큰` 초과) 스크래치 오류 수정(`mlp_c`에 프로젝터 FP32 출력 포함 + 기동 시 활성화 스크래치 수용 상한 자동 클램프; `1920×1080` PNG 858토큰 HTTP 200 실기 PASS).

### 알려진 이슈 (Known Issues)
- `DS_FA2_SPARSE_TOPK=64` 장문 스파스 프리필의 중간 바늘 누락 문제는 패치 `v2.1.1`로 후속 수정 진행 중(현재는 `DS_FA2_SPARSE_TOPK=0` + `DS_NEAR_SPARSE=1` 조합 권장).

## [2.0.0] - 2026-12-23 (메이저 업데이트)

### 추가 (Added)
- **FITQ-t4/t3 아키텍처**: 4-bit Hadamard 회전 가중치(`.fitq`) 전용 `sm_86` 커널 엔진(9개 cubin / 132함수 전원 `spill 0 B`).
- **Zero-VRAM 비전**: 3.84 GB 50층 ViT를 Host RAM에 상주시키고 추론 시에만 기존 프리필 스크래치를 재활용(상주 VRAM `+0~8 MiB`), OpenAI `image_url` 지원.
- **12GB 저-VRAM 지원**: RTX 3060 12GB에서 `FITQ-t3` 기동, `193.5 tok/s` 달성, GPU VRAM 자동 감지·예산 프로파일 적용.
- **1M 컨텍스트**: `512K` Near VRAM + `512K` Zero-Copy Pinned RAM으로 RTX 3090 24GB 단 1장에서 1M(1,048,576) 컨텍스트 구동.
- Release `v2.0.0`에 `lmhead_svd512.bin` 자산 호스팅 및 원클릭 모델 다운로더 제공.

### 검증
- `AR M=1` 대비 **`8/8 LOSSLESS`**, `U+FFFD = 0`, 비전 `3/3 PASS`.
