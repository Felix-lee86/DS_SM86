# HANDOFF — feat/phase2-basalt-v2-loader

## 현재 상태
- 완료: `crates/ds-core/src/basalt_pack.rs`에 Basalt v2 섹션 포맷 파서 추가(v1 호환 유지).
- 완료: v2 `meta` JSON 기반 텐서 메타데이터/섹션(`gguf`, `tokenizer/*`, `meta`) 노출 및 `WeightPack::metadata()` 추가.
- 완료: `ds-pack inspect`가 v2 `.basalt`에서 format_version·섹션 수·메타 요약·텐서 목록을 출력.
- 완료: `scripts/build_sm86_cubins.sh`가 nvcc/cuobjdump를 PATH→`/usr/local/cuda/bin` 자동 탐색, Docker fallback에 `--entrypoint ""` 추가.
- 완료: v1/v2 파서·WeightPack·CLI 단위/E2E 테스트 추가, `cargo test --workspace --offline` 전체 PASS.

## 확정된 결정
- v2 헤더(64B) + 섹션 엔트리(128B)를 파싱하고 단일 파일(part=0, extra_parts=0)만 지원(다중 파트는 명시적 거부).
- `meta.tensors`의 `type_id`(F32=0, F16=1, BF16=30, MXFP4=39, NVFP4_PLANES=45, MXFP8=46 등)와 `type` 문자열을 `DType`으로 매핑.
- 텐서 절대 오프셋 = 섹션 오프셋 + 상대 오프셋(`section` 기본값 `gguf`, gguf 오프셋 4096 정렬 검증).
- v1 레이아웃 파싱 경로·공개 API는 그대로 유지.
- v2 실제 파일의 `gguf` 섹션은 GGUF 헤더가 아닌 meta 기술 기반 텐서 데이터 블록임을 서버 소스(`model_file.py`/`verify_pack.py`)로 확인.

## 실패한 시도
- 없음.

## 다음 할 일
- 실제 Muse/Nano v2 `.basalt`의 텐서 이름(`attn_qgkv.weight` 등)과 기존 모델 로더 매핑 테이블 정합성 후속 확인.
- 관련 파일: `crates/ds-core/src/basalt_pack.rs`, `crates/ds-core/src/weight_pack.rs`, `crates/ds-pack/src/main.rs`, `scripts/build_sm86_cubins.sh`.
