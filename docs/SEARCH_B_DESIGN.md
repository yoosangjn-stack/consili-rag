# 하이브리드 검색 B 설계 (v2)

- tier: T1 — 로컬 SQLite 색인(영속 상태)을 만든다. 외부 발송·배포·실데이터 쓰기 없음.
- 기준: `~/COS/docs/CONSTITUTION.md` 제0~5조, `AGENTS.md`. 작성 Claude Code, 검수 Codex(읽기 전용).
- 근거 스파이크: 합성 8줄·질의 12개 FTS5 비교(두 글자 조각 + OR: 오탐 6 / 누락 0 / 정확 7, 오탐은 모두 기대 행보다 아래 순위).
- v1 → v2 변경: 전환 dry-run 읽기 전용, `--apply` 명시적 쓰기 트랜잭션, 중복 키 검출, 짧은 읽기 트랜잭션, 실행 기록 확장, 모델 로딩/인코딩 실패 구분, AC10s 조건, AC12 이월, AC13 재정의.

## 1. 범위와 설정값

- A(`vector_search.search(db, encoder, question)`)는 호출·결과 형식·상위 5개를 유지한다. 내부 순위 계산만 `rank_vectors(rows, encoder, question)`로 분리한다.
- B는 같은 읽기 스냅숏의 원문 행으로 BM25 후보와 벡터 후보를 만들고 RRF로 결합한다.

| 설정 | 이름 | 초기 실험값 | 검증 |
|---|---|---|---|
| 방식별 후보 수 | `candidate_limit` | 20 | 정수 ≥ 1 |
| 최종 반환 수 | `limit` | 5 | 1 ≤ limit ≤ candidate_limit |
| RRF 상수 | `rrf_k` | 60 | > 0 |
| 가중치 | `weights = {bm25, vector}` | 1.0 / 1.0 | 유한, ≥ 0, 합 > 0 |

20/5/60/동일 가중치는 초기 실험값이다. 조정은 실제 E5·개발 10문항 측정 후 결정한다.

## 2. BM25 토큰화 `bigram-v1`

- 문자·숫자·공백 외 문자 → 공백, 공백 분리. 2자 이상 단어는 겹치는 2글자 조각, 1자 단어는 그대로. 문서·질문 동일 함수.
- 질의: 조각 중복 제거 → `"…"`(내부 `"`는 `""`) → `OR` 결합. 조각 0개면 MATCH를 실행하지 않고 BM25 후보 0건.
- `evidence`의 원문·`doc_id`·`version`·`line`은 그대로. FTS 점수는 `evidence_fts.terms`(검색용 텍스트)에서만 계산한다. 출력 원문은 항상 `evidence.excerpt`.

## 3. 색인 수명주기

- 스키마: `evidence_fts USING fts5(doc_id UNINDEXED, version UNINDEXED, line UNINDEXED, terms, tokenize='unicode61')`, `index_meta(key PRIMARY KEY, value)`에 `tokenizer=bigram-v1`.
- `evidence.py --db X index`(기본 dry-run): 파일이 없으면 `DB_NOT_FOUND`(파일을 만들지 않음). `mode=ro` URI로 열어 상태만 출력한다.
- `index --apply`: 파일 존재 확인 → `mode=rw`로 열기(파일 생성 안 함) → sqlite3 backup API로 `X.bak-<시각>` 생성(실패 시 `INDEX_BACKUP_FAILED`, 변경 없음) → `isolation_level=None` 연결에서 `BEGIN IMMEDIATE` → evidence 테이블 보장·FTS DROP/CREATE·재구축·meta 기록·정합성 재검사 → `COMMIT`. 어느 단계든 예외면 `ROLLBACK`(DDL 포함) 후 `INDEX_APPLY_FAILED`.
- `register()`: 원문 읽기 후 `BEGIN IMMEDIATE` 하나에서 evidence 테이블 보장 → FTS 없음: evidence 비어 있으면 생성, 행이 있으면 `FTS_INDEX_MISSING`(쓰기 없음) → 토큰화 규칙 불일치면 `FTS_INDEX_MISMATCH` → 해당 `doc_id`의 두 테이블 행 삭제 → 두 테이블 삽입 → `COMMIT`. 예외 시 `ROLLBACK`. `with db:`로 DDL이 보호된다고 가정하지 않는다.
- 정합성 검사(`index_status`): 테이블·meta·토큰화 규칙 존재, evidence에만 있는 행(누락), FTS에만 있는 행(여분), 같은 키 버전 불일치, **같은 (doc_id, line) FTS 행 중복**, 원문과 다른 `terms`(오래된 조각). 양방향 LEFT JOIN은 중복을 못 찾으므로 Python에서 키별 개수로 센다.
- B 검색: `mode=ro` 연결에서 `BEGIN` → 정합성 검사 → 원문 행 전체 → BM25 후보 → `ROLLBACK`(읽기 종료). **벡터 인코딩은 트랜잭션을 닫은 뒤 확보한 행으로 한다**(모델 추론 중 SQLite 읽기 잠금 없음). BM25 후보는 스냅숏 행과 (doc_id, line, version)으로 대조한다.
- 검색 단계는 색인을 만들지 않는다.

## 4. 출력·실행 기록·실패

정상 출력(`mode: "B"`):

```
{mode, status: found|no_match, trace_id, params{candidate_limit, limit, rrf_k, weights, tokenizer},
 counts{corpus_lines, lexical_candidates, vector_candidates, fused},
 candidates{bm25: [{doc_id, version, line, raw, rank}], vector: [...]},   # 방식별로 실제 받은 후보 전부
 fused: [{doc_id, version, line, fused_rank, score, ranks{bm25, vector}, raw{bm25, vector}}],  # 결합 순위 전부
 citations: [fused 상위 limit + excerpt]}
```

- `raw.bm25`는 SQLite `bm25()` 원값(작을수록 관련), `raw.vector`는 코사인. 후보에 없으면 `null`.
- RRF: `score = Σ_m w_m / (k + rank_m)`, 순위는 1부터, 방식 이름순으로 더한다. 키는 (doc_id, line), 한 목록 안 중복은 첫 순위만. 정렬: 점수 내림차순 → 가중치 > 0인 방식의 최고 순위 오름차순 → (doc_id, line) 오름차순. 점수 0인 항목은 결합 목록에서 뺀다.
- 실패는 stdout `{mode:"B", status:"error", trace_id, error{code, message, retryable:false, feature, step, action, details}}`, stderr `[FAIL] feature=… step=… trace_id=… / cause / action / where`, 0이 아닌 종료코드. 코드표: `docs/ERROR_CODES.md`.
- `status: error`는 정상 0건(`no_match`)으로 집계하지 않는다. 자동 재시도·BM25 단독 대체 없음.
- CLI는 모델 로딩 전에 색인을 사전 점검한다(큰 모델을 읽기 전에 색인 오류를 드러냄). 검색 본체도 스냅숏 안에서 다시 검사한다.
- 비어 있지 않은 코퍼스에서 벡터는 항상 후보를 내므로 B의 `no_match`는 사실상 코퍼스가 빌 때다. 거절 판단은 답변 단계 몫이다.

## 5. 합격 기준

단계: **B** = 검색 B(이번 구현), **답변** = 후속 답변 생성 단계. 데이터: **합성** = 8줄 fixture + 가짜 인코더, **실제** = 실제 E5 + 개발 10문항.

| ID | 항목 | 합격 기준 | 단계 | 데이터 |
|---|---|---|---|---|
| AC1 | A 호환 | 변경 전 `search()` 참조 구현과 반환값·키·상위 5개가 같다. 모델 폴더 없음은 기존처럼 `parser.error`(종료 2) | B | 합성 |
| AC2 | 기존 DB 전환 | dry-run은 파일 바이트 불변·백업 없음·잘못된 경로에서 파일 미생성. `--apply` 후 정합성 이상 0, 백업 존재, 재실행해도 중복 없음 | B | 합성 |
| AC3 | 재등록 | 바뀐 원문 재등록 후 이전 버전 행이 두 테이블 모두 0, 다른 문서 행은 불변 | B | 합성 |
| AC4 | 롤백 | `--apply`·`register` 중간 예외 주입 시 DDL 포함 이전 상태와 같다. 백업 실패 시 변경 없음 | B | 합성 |
| AC5 | 색인 누락·불일치 | FTS 삭제·행 누락·버전 불일치·중복 키·토큰화 규칙 변경·오래된 조각 각각을 검출하고 B는 종료 3 + 해당 코드, DB 불변 | B | 합성 |
| AC6 | 모델 실패 구분 | 로딩 실패 `MODEL_LOAD_FAILED`, 로딩 후 인코딩 실패 `MODEL_ENCODE_FAILED`, 둘 다 `status: error`로 `no_match`와 구분 | B | 합성 |
| AC6b | 정상 0건 | 빈 코퍼스는 `no_match`, `corpus_lines: 0`, 인코더 미호출. BM25만 0건이면 `found`, `lexical_candidates: 0` | B | 합성 |
| AC7 | RRF 중복·동점 | 목록 내 중복 1회 반영, 동점 정렬 규칙 결정적, 가중치 0 방식은 점수·동점 판정에 기여하지 않음 | B | 합성 |
| AC8 | 실행 기록 | 방식별 후보 전부의 ID·버전·원점수·순위와 결합 순위가 기록되고, 기록에서 RRF 점수를 다시 계산하면 일치 | B | 합성 |
| AC9 | 제3조/제13조 결합 전 | BM25: `제3조` → 3행(r3) 1위·8행(r13) 2위, `제13조` → 8행 1위 | B | 합성 |
| AC10 | 제3조/제13조 결합 후 | 실제 E5로 `제3조` 질의 RRF에서 r3 순위를 기록하고 결합 전후 변화를 설명 | B | 실제 |
| AC10s | 결합 후 동점 한계 | **조건**: BM25 순위 [r3, r13], 벡터 순위 [r13, r3], 가중치 동일 → 두 점수가 정확히 같고 (doc_id, line) 순서로 결정된다(조항 보정 없음 확인) | B | 합성 |
| AC11 | 조항·원문 위치 추적 | 모든 후보·인용의 (doc_id, version, line)으로 evidence 원문을 다시 찾을 수 있고 excerpt가 바이트 단위로 같다 | B | 합성 |
| AC12 | 잘못된 조항 인용 방지 | 질의 조항 번호와 다른 조항 행을 근거로 인용하지 않는다 | 답변(이월) | — |
| AC13 | A/B 비교 | 같은 조건에서 A/B의 Hit@5를 계산하고 개선·악화 사례를 원본 기록(후보·결합 순위)으로 설명. 분모는 답변 가능한 8문항, 근거 없는 2문항은 답변 단계에서 별도 평가 | B | 실제 |
| AC14 | 응답시간 | A 대비 증가량 기록(기준 미확인) | B | 실제 |
| AC15 | 잠금 | 벡터 인코딩 중 검색 연결에 트랜잭션이 없고, 다른 연결이 `BEGIN EXCLUSIVE`를 얻을 수 있다 | B | 합성 |

## 6. 데이터·파일·선별

- `eval/test.json` 최종 20문항은 발제 제출물이다. 버전을 고정하고 튜닝·색인·프롬프트에서 제외한다. 이번 구현에서는 열람·실행하지 않는다.
- 개발 10문항(답변 가능 8 + 근거 없음 2)은 AC10·AC13·AC14 측정용. 위치·형식 미확인.
- 변경 파일: `src/evidence.py`, `src/vector_search.py`, 신규 `src/lexical_search.py`, `src/rrf.py`, `src/hybrid_search.py`, `src/search_errors.py`, `docs/ERROR_CODES.md`, `docs/SEARCH_B_DESIGN.md`, `CHANGELOG.md`.
- 신규 테스트(구현자 작성, Codex 검수 통과 후 보호 목록): `tests/test_lexical.py`, `tests/test_rrf.py`, `tests/test_index_lifecycle.py`, `tests/test_hybrid.py`, `tests/test_vector_a_compat.py`, `tests/helpers.py`, `tests/fixtures/synthetic_ko_8.txt`, `tests/fixtures/legacy_schema.sql`. DB 파일은 커밋하지 않고 SQL로 만든다. 실행: `python3 -B -m unittest discover -s tests -v`.
- 기능 ID(`@feature`): F-A01 vector-baseline-a, F-B01 bigram-tokenizer, F-B02 fts-index-lifecycle, F-B03 lexical-candidates, F-B04 rrf-fuse, F-B05 hybrid-search-b.

| 항목 | 태그 | 근거·조건 |
|---|---|---|
| 1~4절 | MUST | 이번 구현 범위 |
| 조항 번호 정확 일치 보정 | LATER | AC10s·AC10 결과로 결정 |
| BM25 단독 모드 | LATER | 명시적 플래그로만. 자동 대체는 금지(제2조) |
| 가중치·후보 수 조정 | LATER | AC13 측정 후 |
| 잘못된 조항 인용 방지(AC12) | LATER | 답변 단계 |
| 형태소 분석기 | NEVER(이번 범위) | 설치 필요 |

미확인(확인 시점): 실제 E5·numpy·sentence_transformers 실행 환경(실제 검증 전), 개발 10문항 위치·형식(실제 검증 전), COS `gen_feature_map.py` 사용 가능 여부(Codex 검수 전), AGENTS.md 작업일지 위치(커밋 전), 큰 코퍼스의 정합성 검사 비용(실제 검증 시), `제N조의M` 표기(답변 단계 설계 시).
