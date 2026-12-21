# HANDOFF — DS_SM86 DFlash2 수락률·디코드 속도 개선 (`fix/phase5-dflash2-prefill-ring-and-parity`)

## 현재 상태
- **완료:** `dflash.fc.*` 교차 목록을 이름 기반 매핑으로 수정(`fc_weights`/`fc_scales` 정확 추출 + 125텐서 회귀 테스트).
- **완료:** 프리필 배치 >17행에서도 타깃 5탭을 17행 타일로 `fc` 즉시 투영·누적해 전체 프롬프트를 드래프터 KV 링에 커밋(링 문맥 0토큰 문제 해소).
- **완료:** `dflash2.cu`/`DflashGpuState::draft()` 정합성·성능 보강 — selector/LM-head/conv/RoPE/non-causal GQA 레이아웃·동작을 `basalt-sm86`과 대조, conv·selector top-k·attn 최적화. `DS_DEBUG_SPEC=1` 시 창별 `avg_accepted`·`draft_ms`·`verify_ms` stderr 출력.
- **완료:** 16행 타일 정렬 검증 정책(초안 15개·M=16)과 NVFP4 M별 전용 타일(N32 언롤2)·서버 기동 워밍업/커널 사전 조회 적용.
- **검증:** 로컬 `cargo test --workspace --offline` 전 크레이트 PASS(ds-core 90, ds-cuda 138, ds-models 37, ds-pack 2, ds-server 15).

## 확정된 결정
- 서버 `/projects/DS_SM86`는 실측 후 `main`으로 복귀 완료. 4중 격리(`:18096`, GPU0, `/tmp/gpu3090.lock`, 즉시 종료) 준수, 폴백 로그 0.
- 최종 실측(`dd027d3`, `DS_SPEC_DECODE=1 DS_DEBUG_SPEC=1`):
  - 벤치1 수도(170p/8g): `"대한민국의 수도는 서울입니다."` **EXACT PASS**, Decode **78.71 tok/s**, Prefill 491.17 tok/s, avg_accepted **3.0** (2창 6/30), draft 7.83 ms, verify 42.74 ms.
  - 벤치2 설명(175p/128g): Decode **87.06 tok/s**, Prefill 785.06 tok/s, avg_accepted **3.414** (29창 99/435), draft 7.80 ms, verify 42.54 ms.
  - 전체 31창 요약: avg_accepted 3.387, avg_draft 7.80 ms, avg_verify 42.56 ms.
- 기본(`DS_SPEC_DECODE=0`) 39.30 tok/s 대비 +79~122% 속도, 벤치2 출력은 기본 경로와 바이트 동일(무손실).

## 실패한 시도
- NVFP4 N32 M24 전용 커널 분리/언롤4는 M=17 검증에서 54~63 ms로 기존 m64 런타임 분기(42~49 ms)보다 느려 되돌림.
- NVFP4 j루프 무분별 언롤2는 고ILP m64 커널을 48→56 ms로 악화시켜 롤백.

## 다음 할 일
- 없음(작업 종료). 후속으로 3-tree/가변 window 정책 검토 시 `crates/ds-models/src/engine.rs`의 `min(15)` 정책 지점과 `crates/ds-cuda/src/muse_gpu_exec.rs` `DflashGpuState` 참고.
