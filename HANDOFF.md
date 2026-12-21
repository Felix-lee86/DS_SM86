# DS_SM86 HANDOFF (DFlash2 basalt 1:1 패리티 — 16노드 트리 검증)

## 1. 현재 상태
- **완료 (fix/dflash2-basalt-1to1-parity):** 한국어 수락률 저하의 근본 원인을 basalt 대조로 확정하고 수정했다.
  - 드래프터 순전파/셀렉터는 basalt와 동일함을 실측으로 확인(같은 위치 pos 204 초안 8토큰 완전 일치).
    탭 [1,13,25,37,49]·plain RMSNorm·eps 1e-5·θ 5e5·mask 201818·conv 레이아웃·링 커밋 오프셋 모두 정상.
  - 차이는 **검증 구조**: basalt는 단독 창마다 블록 크기(16노드) best-first 트리를 검증하는데,
    우리는 선형 15토큰(기본) 또는 척추 고정형 32노드 DDTree(M=32, verify ~70ms)를 썼다.
- 수정 내용:
  - `spec_decode.rs::build_ddtree`: basalt `candidate_tree_kernel` 1:1(간선 0.6·(lp+dot), 행별 lse 정규화,
    전역 best-first, 동점=낮은 풀 인덱스). 노드 수 = 블록(후보 행+1=16). `DS_DDTREE` 기본 ON(0이면 선형).
  - `embed_lmhead.cu::tree_verify_sample_kernel` + CPU `sample_tree_rejection`: basalt `tree_window` 규칙
    (노드마다 타깃 p에서 직접 추첨→일치 자식이면 하강, 아니면 보너스). 무손실, 수락확률 Σp(자식).
  - `attn_sm86.cu::tree_attention`: 트리 마스크 검증을 causal_attention과 같은 위치순 워프 분할로 처리
    (창 위치만 조상 셀로 치환). 셀당 __syncthreads 경로 제거 → 16행 트리 verify 45→32.5ms.
  - `MUSE_TREE_VERIFY_GRAPH_ROWS` 32→16(트리 검증 CUDA Graph), 16노드 메타 복사 패닉 수정(engine.rs).
- 검증: `cargo test --workspace --offline` 392 PASS·경고 0, cubin 10개 spill 0 B.
- 서버: `:8096` 정식 서빙 재기동 완료(main 72cf4a5, `DS_DDTREE=0`, health 200). GPU1 무접촉.
  시험 빌드는 별도 클론 `/projects/DS_SM86-parity`(로그 `run/`)에서 수행.

## 2. 실측 (RTX 3090, 팀장 한국어 에세이 프롬프트, max_tokens 256)
| 조건 | 수정 전 수락률/tok/s | 수정 후 | basalt(동일 토큰열) |
|---|---|---|---|
| T=0 | 3.46% / 37.83 | 6.84~7.72% / 44.0~47.2 | 7.67% |
| C5 | 3.86% / 37.84 | 6.75~7.93% / 43.6~45.3 | 4.79%(min_p 미지원) |
| C1 | 3.72% / 37.69 | 7.16~7.98% / 44.6~46.2 | 7.10% |
- 6종(C1) tok/s 전→후: 한국어 37.8→46.6, 영어 44.4→53.0, Python 135.6→182.6, Rust 194.3→213.2,
  JSON 217.7→228.5, Reasoning 166.9→169.9. HTTP 오류·U+FFFD 0. verify 32~33ms(선형 동일).
- greedy 동일성: JSON·코드 256토큰 선형/M=1과 비트 동일. 한국어는 근소 동점 1곳(81자)에서 갈림
  (basalt도 같은 구간에서 선형과 다르게 진행 → 수치 동점, 결함 아님).

## 3. 확정된 결정
- 순전파는 수정하지 않는다(basalt와 동일). 개선은 basalt 트리 검증 1:1 이식으로만 달성.
- 트리 샘플링은 q 기반 p/q 대신 타깃 직접 추첨-일치(드래프트 분포와 무관한 무손실).

## 4. 실패한 시도 (재시도 금지)
- 순전파 버그 가설(탭 인덱스·norm·RoPE·링 오프셋): 정적·실측 대조 결과 모두 basalt와 일치 → 원인 아님.
- 32노드 척추 예약 DDTree: 원본 top-1 척추가 반복 토큰이라 수락률↓, M=32 verify 2배 → 폐기.
- 창 노드를 별도 루프로 읽는 tree_attention: 리덕션 순서 차이로 greedy 코드 출력이 선형과 갈림 → 위치순으로 교체.

## 5. 다음 할 일
- 운영 반영: main 병합 후 `/projects/DS_SM86` 빌드, `:8096` 기동 명령에서 `DS_DDTREE=0` 제거(기본 ON).
- 컨텍스트 512+에서 선형 split-KV 대비 트리 verify 비용 확인(트리는 split-KV 미사용).
