# 인수인계 — OpenAI 호환성 검증 중

## 현재 상태
- 도구 렌더링·파서, SSE 도구 청크, 종료 사유와 본문 중단 문자열 처리 구현.
- 로컬 오프라인 전체 테스트 356개 통과, 1개 무시. Linux release 빌드 경고 없음.
- GPU 실기 5종 통과: CORS, 토큰 한도, stop, 도구 호출 비스트리밍·스트리밍 2턴, developer+xhigh.
- 18096 테스트 서버 종료. 다른 sparse 작업이 GPU0 잠금을 넘겨받아 GPU0 1 MiB 및 전체 ds-server 0개는 확인 불가.

## 확정된 결정
- 공식 모델 템플릿은 서버 chat_template.jinja 사용. 외부 의존성 추가 금지.
- GPU0은 /tmp/gpu3090.lock 적용, GPU1 및 8096 금지.
- 실기 전 GPU0 1 MiB, 전력 제한 290 W, ds-server 미실행 확인.

## 실패한 시도
- serde_json의 입력 순서 보존 기능은 오프라인에 없는 foldhash 추가를 요구하여 사용하지 않음. JSON 객체 키 순서가 공식 템플릿과 다를 수 있음.
- 마지막 tool 메시지는 기존 user 종결 검사에서 거부되어 해당 제약 제거.
- 실모델은 호출 래퍼 없이 매개변수만 생성하는 경우가 있어 수신자 기반 파싱 추가 후 실기 통과.

## 다음 할 일
- 원격 브랜치 `feat/openai-compat-tools`를 검토하고 필요 시 후속 수정. main 미병합.
- 다른 sparse 작업 종료 후에만 GPU0 1 MiB 및 전체 ds-server 0개를 확인할 수 있음.
