# HANDOFF — 2026-12-25 (`feat/qwen4-phase2` Phase 2C-1: 서버 GPU 통합 완료)

## 1. 현재 상태
- **완료**: `crates/ds-models/src/models/qwen4/gpu_runtime.rs` 신규(Qwen4 GPU 런타임: M=8 창/M=2048 청크 프리필, DFlash2 M=8 투기, T>0 AR 샘플링+페널티, 적응형 Spec, cancel-safe reset, KO-Gate alpha).
- `engine.rs` Qwen4 GPU 전용 완료 경로(`render_qwen4_chat`·특수 토큰 보존), Muse 경로 무접촉.
- `ds-server`: `--model`/자동 Qwen4 감지, `/health` Qwen4 상태, `/v1/completions` 추가, Muse/Qwen4 통합 `OutputParser`(reasoning/tool_calls SSE·비스트림), `chat_template_kwargs.enable_thinking`, 페널티 전달.
- 실측(3090 290W, `:18096`): 피크 VRAM 22,853~22,875 MiB(≤23,000), NIAH 33,071토큰 정답·프리필 6,191.6 tok/s, Spec/AR 출력 md5 동일.
- 적응형 Spec 256토큰 T=0: KO 106.6→**133.6 tok/s**, PY 374.1→376.2, JSON 298.9→249.8.
- 게이트 전부 PASS: 로컬 cargo test, 로컬 경고 0, 서버 빌드 경고 0, cubin 14/함수 357/spill 0, `qwen4*` 225함수 0 B, 금지 파일 diff 0줄. 상세 `reports/2026-12-25-qwen4-server-2c1.md`.
- 서버 정리 완료: `:18096` 종료, `/tmp/ds86-qwen4-2c1` 제거, GPU0 336 MiB(wgp만)·290W, GPU1 무접촉, `/projects/DS_SM86` 무수정.

## 2. 확정된 결정
- Qwen4는 레거시 prefix/lego/RAM 캐시를 쓰지 않고 요청마다 `exec.reset()` 후 전체 프롬프트를 프리필한다(오염 0·KISS).
- 출력 토큰은 `token_bytes(..., false)`로 특수 태그(`<think>`, `<tool_call>`)를 보존하고 서버 `Qwen4StreamParser`가 채널 분리.
- 적응형 Spec: 6라운드 평균 수락 초안 `<0.9`→AR, 40토큰/코드·JSON 패턴 시 1~2라운드 프로브, 평균 `≥1.2` 복귀. AR 중 타깃 탭 row0을 드래프터 cstage에 배치 동기화.
- T>0 또는 페널티 활성 시 호스트 로짓 AR M=1(정확·안전), Spec은 순수 탐욕 전용.
- `/v1/completions`는 프롬프트를 user 메시지로 감싸 기존 chat 경로/파서를 재사용한다(별도 raw 엔진 경로 없음).

## 3. 실패한 시도 (재시도 금지)
- 없음(이번 라운드 신규 실패 시도 없음). 이전 라운드 실패는 2B-5B HANDOFF 참고.

## 4. 다음 할 일
1. JSON/한국어 적응형 Spec 임계·프로브 간격 미세 조정 여지(현재도 목표 범위 내, JSON은 초기 40토큰 AR 1회 발생).
2. `/v1/completions`를 진짜 raw 프롬프트(비채팅 템플릿) 완성으로 확장하려면 엔진에 raw 토큰 경로 추가 필요.
3. 남은 성능 여지: `pf_hc_norm_rht_i8` 오점유율, GDN K2 파이프라인(2B-5B HANDOFF §4).
