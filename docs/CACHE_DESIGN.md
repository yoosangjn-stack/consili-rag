# 정확 일치 답변 캐시 설계 (v1) · 최종 평가셋 봉인

- 기준: `~/COS/docs/CONSTITUTION.md`, `AGENTS.md`. 작성은 Claude Code, 검수는 Codex.
- 기준 사본: `Consili-submission-2026-11-27.zip`(sha256 `cfa1ff9c…`)을 풀어 만든 별도 작업 사본. 기존 `src/` 파일은 바꾸지 않았다(`frozen_eval.py`가 원본 해시를 검사한다).

## 1. 캐시

### 키

`sha256(canonical JSON {question, components})`. 정확 일치이므로 질문 문자열은 정규화하지 않는다. 공백 하나나 물음표 하나만 달라도 미적중이다.

| 구성 요소 | 값 | 바뀌는 때 |
|---|---|---|
| `user_scope` | 호출자가 지정하는 문자열(예: `firm-demo/user-1`). 비어 있거나 앞뒤 공백이 있으면 `CACHE_KEY_INVALID` | 다른 사용자나 범위의 요청 |
| `documents` | evidence의 (doc_id, version=파일 sha256) 전체 목록 | 문서 등록이나 개정 |
| `index` | 토크나이저 + FTS 행(doc_id, version, line, terms) 전체의 sha256 | 재색인, 토크나이저 변경 |
| `model` | `이름@리비전#files:<settings.lock 모델 파일 해시표의 sha256>` | 모델 교체 |
| `prompt` | `answer-rules:<src/answer.py sha256>`. 답변 단계는 추출형이라 LLM 프롬프트가 없다. 답변 규칙 소스를 프롬프트 자리에 넣는다 | 답변 규칙 변경 |
| `settings` | pipeline, candidate_limit, limit, rrf_k, weights, pool, coverage_min | 검색이나 답변 설정 변경 |

### 동작

- 문서·색인 버전은 짧은 읽기 트랜잭션 1회로 읽는다.
- 저장소는 evidence DB와 별도인 SQLite 파일이다. evidence DB는 읽기 전용으로 연다.
- **적중:**
  - 저장된 질문과 구성 요소가 현재 값과 같은지 확인한다.
  - 인용(doc_id, line, version, excerpt)이 현재 evidence와 같은지 확인한다.
  - 둘 중 하나라도 다르면 `CACHE_CORRUPT`(종료 3)로 멈춘다. 몰래 다시 계산하지 않는다.
- **미적중:**
  - `answer.answer_question`을 실행한다.
  - 실행 뒤 구성 요소를 다시 읽는다. 실행 도중 문서나 색인이 바뀌었으면 저장하지 않는다(`stored=false`).
  - 인용 버전이 키에 든 문서 버전에 없으면 저장하지 않는다.
  - 오류는 저장하지 않는다. 검색 B의 오류 코드는 그대로 전파한다.
- **오류 코드:** `CACHE_KEY_INVALID`(2), `CACHE_CORRUPT`(3), `CACHE_STORE_FAILED`(3). 동결된 `search_errors.py`를 건드리지 않으려고 `src/answer_cache.py` 안에 정의했다.

### 합격 기준과 결과

| ID | 기준 | 데이터 | 결과 |
|---|---|---|---|
| CA1 | 최초 요청은 미적중이고 저장된다. 같은 요청을 다시 보내면 적중하고, 검색 없이 같은 결과를 낸다 | 합성·실제 | 통과 |
| CA2 | 범위·모델·프롬프트·pool·rrf_k·candidate_limit가 각각 바뀌면 미적중 | 합성 | 통과 |
| CA3 | 문서 버전이 바뀌면 미적중이고, 새 버전을 인용한다 | 합성·실제 | 통과 |
| CA4 | FTS terms가 바뀌면 색인 지문이 바뀐다 | 합성 | 통과 |
| CA5 | 변조된 적중은 `CACHE_CORRUPT`이고 재계산하지 않는다. 오류는 저장하지 않는다. 경합 중에는 저장하지 않는다 | 합성 | 통과 |

### 실제 실험 (`eval/cache_experiment.py`)

D01~D05 × (최초, 재요청, 버전 변경 후) = 15회를 돌렸다. 버전 변경은 firm-policy 사본 끝에 가상 부칙 1행을 붙여 다시 등록하는 방식으로 했다. 결과 원본은 `review/cache_results.json`이다.

## 2. 최종 평가셋 (봉인)

- 파일:
  - `eval/test.json`: 20문항. 직접 검색 F01~F10, 표현 변형·유사 조건 V01~V07, 근거 없음 U01~U03.
  - `eval/final_corpus/`: 새 가상 문서 2개(정보보안·외부 공유·기록 접근 지침과 FAQ). 문서도 개발셋과 분리했다.
  - `eval/test.seal.json`: 해시, 개수, 분리 검사 결과, `executed: false`.
- 작성: Claude Code 하위 에이전트가 작성했다. 구현 코드·테스트·설계 문서·검증 결과는 열람하지 않았고, 검색·답변·모델은 실행하지 않았다. 구현 세션은 문항 원문을 보지 않았다. 해시와 구조만 검사했다.
- 쓰지 않는 용도: 튜닝, 색인, 규칙 조정. `dev_eval.py`와 `frozen_eval.py`는 이름이 `test.json`인 파일을 거부한다.
- 최종 A/B/C 실행(20 × 3 = 60건)은 Codex 검수와 대표 승인 뒤 한 번만 한다. 이 실행에 쓸 실행기는 아직 없다(LATER, 검수 대상).

미확인:
- 발제가 최종 평가에 개발 문서와 같은 문서를 요구하는지.
- 최종 문항의 난이도와 유사 조건의 적절성. Codex 검수가 필요하다.
