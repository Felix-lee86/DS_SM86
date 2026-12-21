# DS_SM86 HANDOFF (min_p 샘플링 필터 완료)

## 1. 현재 상태
- **완료 (feat/min-p-gpu-sampling): `min_p` 샘플링 필터 전 스택 연결.**
  - `crates/ds-core/src/sampler.rs`: `SamplerConfig.min_p`(기본 0.0, `greedy()` 0.0) 추가.
    `temperature > 0 && min_p > 0`에서 Softmax 후 `p < p_max*min_p` 후보 제거(Top-1 보존) →
    재정규화 → Top-P 적용. Min-P 경계·조합 단위 테스트 추가.
  - `kernels/sm86/embed_lmhead.cu`: `sample_filter_probs` 공용 디바이스 헬퍼 추가,
    `lm_head_sample_topkp_f32_kernel`·`draft_sample_topkp_f32_kernel`·
    `lm_head_tree_topk_f32_kernel`이 확장 `sample_cfg[4]`(min_p f32)를 읽어 동일 필터 수행.
  - `crates/ds-cuda/src/embed_ref.rs`: CPU 참조 함수 3종에 `min_p` 인자·검증 추가,
    Min-P 필터링/경계/ds-core 계약 일치/GPU 소스 계약 단위 테스트 추가.
  - `muse_gpu_exec.rs`/`engine.rs`: `sample_cfg`/`draft_cfg` 디바이스 버퍼 16B→20B 확장
    (추론 중 동적 할당 0회), `DflashDraftSampling.min_p` 및 검증·드래프터·그래프 경로 전달,
    `gpu_topkp_sampling_supported`에 `0 <= min_p <= 1` 범위 조건 추가.
  - `crates/ds-server/src/main.rs`: `/v1/chat/completions`·`/v1/messages` 요청 JSON
    `min_p` 파싱(0.0..=1.0, 범위 밖/비숫자 400) 및 단위·HTTP 400 테스트 추가.
  - `ui/index.html`: 샘플링 드로어에 `Min-P` 입력(기본 0.05, 0..1) 추가, payload에 `min_p` 포함.
- **검증 완료:**
  - `cargo test --workspace --offline`: ds-core 100, ds-cuda 177, ds-models 77,
    ds-pack E2E 2, ds-server 35 — 총 391개 전부 PASS(실패 0, Rust 경고 0).
  - 원격 Linux RTX 3090 `nvcc 12.6 -O3 -arch=sm_86 -cubin --ptxas-options=-v`:
    `embed_lmhead.cu` 전 커널 **spill 0 B** 확인(`:8096`/GPU1 무접촉).

## 2. 확정된 결정
- GPU 샘플링 설정 버퍼는 기존 16B 레이아웃 뒤에 `min_p` f32를 붙인 20B
  `[top_k][temperature][top_p][q_valid][min_p]`로 확장(인자/그래프 시그니처 변경 없음).
- Min-P는 Top-K 후보의 Softmax 직후 적용(최대 확률 동점 후보는 보존)하고 재정규화한 뒤
  Top-P를 적용한다. CPU(`ds-core`)와 GPU 커널·`embed_ref`가 동일 규칙을 공유한다.
- 서버 `min_p` 미지정 기본값은 0.0(greedy 호환), UI 기본값은 0.05.

## 3. 실패한 시도 (재시도 금지)
- Min-P 테스트를 f32 로짓 입력에 대해 1e-12 절대 오차로 비교 — f32 ln 양자화 오차로 실패.
  허용오차 1e-6으로 조정 완료.
- (기존) 26 MB 배치 로짓 D2H 호스트 트리 샘플링 / M=32 제네릭 `mma_m16` TB=4 경로 /
  `DS_DDTREE` 기본 ON — 각각 GPU 트리 샘플링·전용 N64 K128·opt-in 유지로 대체됨.

## 4. 다음 할 일
- Linux RTX 3090에서 통합 cubin 빌드 후 `:8096` 재배포·실측(수락률/`verify_ms`/M=1 TG,
  `min_p` 적용 분포 품질 확인).
- `DS_SPEC_DECODE=1 DS_DDTREE=1` A/B 실측 후 `DS_DDTREE` 기본 ON 전환 검토.
