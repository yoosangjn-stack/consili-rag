# 대처 코드표 (검색 B·C·FTS 색인)

정본은 `src/search_errors.py`의 `CODES`다. 이 표와 다르면 코드가 옳다(헌법 제6조). 모든 코드는 `retryable: false`이며 자동 재시도하지 않는다.

실패 출력: stdout에 `{"status": "error", "trace_id", "error": {code, message, retryable, feature, step, action, details}}`(검색 B·C는 `"mode": "B"`·`"C"` 포함), stderr에 아래 형식.

```
[FAIL] feature=<기능 ID> step=<단계> trace_id=run_YYYYMMDD_xxxxxxxx
cause : <코드> — <메시지> <details JSON>
action: <대처 종류> — <다음 행동>
where : db=<DB 경로>
```

| 코드 | 기능 | 단계(step) | 종료 | 자동 | 대처 |
|---|---|---|---|---|---|
| `DB_NOT_FOUND` | F-B02, F-B05 | `db_open` | 3 | 수동 | 수정 — DB 경로 확인. `index`와 검색 B는 새 파일을 만들지 않는다 |
| `FTS_INDEX_MISSING` | F-B02 | `register`, `preflight_index_check`, `snapshot_index_check` | 3 | 수동 | 수정 — `index`(dry-run)로 상태 확인 후 `index --apply` |
| `FTS_INDEX_MISMATCH` | F-B02, F-B05, F-C02, F-E02 | `register`, `*_index_check`, `snapshot_join`, `answer_evidence_lookup`, `rerank_evidence_lookup` | 3 | 수동 | 중단 — dry-run으로 누락·여분·버전 불일치·중복 키·오래된 조각 수치 확인 후 `index --apply` |
| `FTS_QUERY_ERROR` | F-B03 | `lexical_match` | 5 | 수동 | 중단 — 질의 문자열(`details.match`)과 SQLite 오류 원문 확인 |
| `MODEL_LOAD_FAILED` | F-B05 | `model_load` | 4 | 수동 | 수정 — `--model-dir`, `sentence_transformers` 설치, 로컬 스냅숏 확인 |
| `MODEL_ENCODE_FAILED` | F-B05 | `vector_encode` | 4 | 수동 | 중단 — 로딩 후 인코딩 실패. 오류 원문 확인. 정상 0건으로 집계하지 않는다 |
| `INDEX_BACKUP_FAILED` | F-B02 | `backup` | 3 | 수동 | 중단 — DB 미변경. 디스크·권한·같은 이름 백업 확인 |
| `INDEX_APPLY_FAILED` | F-B02 | `apply`, `apply_verify` | 3 | 수동 | 복구 — 트랜잭션 롤백 완료(DDL 포함). 원문 확인 후 재실행. 백업 보존 |
| `RERANK_FAILED` | F-E01, F-E02 | `rerank_score`, `rerank_validate` | 4 | 수동 | 중단 — 채점기 예외 또는 점수 개수·NaN·무한대 오류. B 결과로 대체하지 않는다 |
| `RERANK_INVARIANT` | F-E02 | `rerank_invariant` | 3 | 수동 | 중단 — C 후보 집합·버전·행이 B와 다름(코드 결함). 결과를 쓰지 않는다 |

정상 결과와 구분: `status: "no_match"`는 정상 0건(빈 코퍼스 등), `status: "error"`는 위 코드 중 하나다. 평가 집계에서 `error`를 0건으로 세지 않는다.

답변 단계(`src/answer.py`, `mode: "answer"`): `status: "no_evidence"`(답변 `근거를 찾을 수 없습니다`)는 정상 판정이고, 검색·후보 조회 실패는 위 코드의 `status: "error"`다. 실패를 근거 없음으로 바꾸지 않는다.

출력 인코딩(F-D01, `src/cli_output.py`): stdout 콘솔 인코딩(예: Windows CP949 파이프)이 표현하지 못하는 문자(`—` 등)는 stdout JSON에서 `\uXXXX` 이스케이프로, stderr에서 `\u2014` 같은 역슬래시 표기로 내보낸다. 한글은 그대로 쓰고, JSON을 파싱하면 원문(인용 원문 포함)이 그대로 복원된다. 출력 때문에 종료 코드가 1로 바뀌지 않는다.

평가 실행기 `eval/dev_eval.py compare-bc`(F-E03): 회차 하나라도 실패하거나 (doc_id, line, version) 순위 안정성·B/C 후보 일치·인용 원문을 검증할 수 없으면 `bc_results.json`을 남기고 stderr에 `cause : BC_EVAL_UNVERIFIED`, 종료 6으로 끝난다. 이 결과의 Hit 수치는 비교 근거로 쓰지 않는다.

입력 오류(빈 질문, 잘못된 설정값)는 CLI `parser.error`(종료 2), 함수 호출에서는 `ValueError`다.
