# 재순위 검색 C 설계 (v1)

- tier: T1. 로컬 SQLite를 읽기만 하고, 로컬 모델로 채점한다. 외부 호출과 쓰기는 없다.
- 기준: `~/COS/docs/CONSTITUTION.md` 제1·3·4조, `AGENTS.md`. 작성은 Claude Code, 검수는 Codex.

## 0. 요구와 선택의 구분

| 구분 | 내용 | 근거 |
|---|---|---|
| 요구 | C는 B가 반환한 같은 후보를 질문과의 관련도로 다시 채점해 정렬한다 | 2026-11-25 대표 지시 |
| 요구 | 지표: 답변 가능 개발 8문항의 Hit@1·Hit@5(분자/분모), 정답 행의 순위 변동, 같은 조건의 응답시간. 근거 없는 2문항은 따로 기록한다 | 대표 지시, `eval/dev.json` `hit_rule` |
| **미확인** | 발제가 C에 특정 재순위 모델이나 방식(cross-encoder 등)을 필수로 요구하는지 | 저장소·COS에 발제 원문이 없다. 다운로드 폴더의 강의 PDF 3개는 텍스트를 추출할 수 없다(글자 인코딩, `pdftotext` 없음). 발제 원문을 확인하면 결정된다 |
| 선택 | 채점기를 바꿔 끼울 수 있는 구조(`scorer`). 이번 구현은 설치된 E5로 채점한다(`e5-cosine`) | 추가 다운로드 없이 실행 가능 |
| 선택(승인 대기) | 전용 재순위 모델(cross-encoder) 채점기 | 다운로드 승인이 필요하다(§5) |

답변 단계의 조항 필터·포함률 선택(`src/answer.py`의 F-C01·F-C03)은 **답변 선택 규칙**이다. 검색 순위를 바꾸지 않으며 C와는 다른 기능이다. 이번 변경에서 답변 단계는 계속 B 결과를 쓴다.

## 1. 스파이크 (2026-11-25, 실제 E5 `3d7cfbda…`, 개발 문서 24행, 10문항)

- 돌린 것: 질문마다 B(`hybrid_search`, 후보 20 / 최종 5 / k 60)를 실행했다. 이어서 B의 결합 후보 전체를 E5 `query:`·`passage:` 코사인으로 다시 채점하고, 점수 내림차순(같으면 B 순위)으로 정렬했다.
- 나온 것:
  - B의 결합 후보는 질문마다 21~23행으로, 코퍼스 24행의 거의 전부다.
  - C(e5-cosine)의 상위 5개가 10문항 모두 A(벡터 검색)의 상위 5개와 같았다.
  - Hit@1은 B 5/8, C 7/8(D01·D08이 2위→1위). Hit@5는 B 8/8, C 8/8.
  - C를 실행하는 데 B 외에 질문당 약 0.75~0.84초가 더 걸렸다(후보 재인코딩).
- 알게 된 것: 후보가 코퍼스 전체에 가까우면 E5 재채점은 "A의 순위를 B 후보에 다시 씌운 것"이 된다. 새 관련도 신호가 아니다. 판정은 **조건부 가능**이다. 구조와 불변 조건은 지금 구현하고 검증할 수 있지만, 독립된 관련도 신호는 전용 재순위 모델이 있어야 생긴다(§5).

D01 "문서 내용을 바꿨을 때 새 판은 며칠 안에 등록해야 하나요?"(정답 firm-policy 4행):

| 문서 | 행 | B 순위 | C 점수 | C 순위 |
|---|---|---|---|---|
| firm-policy | 3 | 1 | 0.8442 | 3 |
| firm-policy | **4** | 2 | **0.8880** | **1** |
| firm-faq | 2 | 3 | 0.8448 | 2 |
| firm-faq | 3 | 4 | 0.8260 | 4 |
| firm-faq | 4 | 5 | 0.8030 | 11 |
| firm-policy | 15 | 10 | 0.8213 | 5 |

## 2. 입력·출력

`rerank_search(db, encoder, question, *, scorer, limit=5, candidate_limit=20, rrf_k=60, weights=None, trace_id=None)`

1. B를 같은 설정으로 실행한다(`hybrid_search`). B가 실패하면 B의 오류 코드를 그대로 낸다.
2. B의 결합 후보 **전체**(`fused`)의 원문을 짧은 읽기 트랜잭션 한 번으로 다시 읽는다. 버전이 다르면 `FTS_INDEX_MISMATCH`(step `rerank_evidence_lookup`).
3. `scorer.score(question, excerpts)`로 후보마다 실수 점수 1개를 받는다.
4. 정렬: `c_score` 내림차순, 같으면 B `fused_rank` 오름차순(결정적).
5. 출력:

```
{mode: "C", status: found|no_match, trace_id,
 params{candidate_limit, limit, rrf_k, weights, tokenizer, rerank{scorer, depth: "all_fused", tie_break: "b_rank"}},
 counts{...B counts, reranked},
 b{trace_id, citations[{doc_id, line, fused_rank}]},
 ranked[{doc_id, version, line, b_rank, c_score, c_rank}],
 citations[{doc_id, version, line, b_rank, c_rank, c_score, excerpt}] (상위 limit)}
```

- B가 `no_match`(후보 0건)면 C도 `no_match`다. 채점기는 부르지 않는다.
- C는 후보를 추가하거나 빼지 않는다. 문서 ID, 버전, 행, 원문도 바꾸지 않는다. 출력 직전에 B 후보 집합과 같은지 검사하고, 다르면 `RERANK_INVARIANT`를 낸다(출력하지 않는다).

## 3. 실패 처리

| 코드 | 단계 | 종료 | 대처 |
|---|---|---|---|
| `RERANK_FAILED` | `rerank_score` | 4 | 중단. 채점기 예외 원문을 확인한다. B 결과로 조용히 대체하지 않는다 |
| `RERANK_FAILED` | `rerank_validate` | 4 | 중단. 점수 개수 불일치, NaN·무한대, 실수가 아닌 값 |
| `RERANK_INVARIANT` | `rerank_invariant` | 3 | 중단. C 결과의 후보 집합, 버전, 행이 B와 다르다. 코드 결함이다 |

B 단계의 오류(색인·모델·인코딩)는 기존 코드표를 그대로 쓴다. CLI는 모델을 불러오기 전에 색인을 사전 점검한다(B와 같다).

## 4. 합격 기준

데이터: **합성**은 가짜 채점기와 합성 문장, **실제**는 실제 E5와 개발 문서·10문항이다.

| ID | 항목 | 합격 기준 | 데이터 |
|---|---|---|---|
| RC1 | 같은 후보 | C의 `ranked` 키 집합 = B의 `fused` 키 집합, 개수가 같다 | 합성·실제 |
| RC2 | 원문 불변 | 인용의 doc_id·version·line·excerpt가 evidence 행과 바이트 단위로 같다 | 합성·실제 |
| RC3 | 정렬·동점 | 점수 내림차순, 동점이면 B 순위. 같은 입력이면 같은 출력 | 합성 |
| RC4 | 실패 노출 | 채점기 예외와 잘못된 점수는 `RERANK_FAILED`이고 B 결과로 대체하지 않는다. 불변 조건 위반은 `RERANK_INVARIANT` | 합성 |
| RC5 | A·B 보존 | 기존 보호 테스트(93)가 통과하고, A·B 코드는 바꾸지 않는다 | 합성 |
| RC6 | B·C 비교 | 같은 DB·질문·후보 설정으로 Hit@1·Hit@5(분자/분모), 정답 행 순위 변동, 응답시간(B, C 전체)을 원본으로 남긴다. 근거 없는 2문항은 따로 남긴다. 수치가 같거나 나빠도 그대로 보고한다 | 실제 |
| RC7 | 반복 검증 | `compare-bc`는 회차마다 성공·실패·오류 원인과 시간을 남긴다. 회차마다 (doc_id, line, version)으로 B/C 후보 일치와 인용 원문(evidence·잠긴 버전)을 대조하고, 방법별 순위가 모든 회차에서 같은지 본다. 실패 실행 수와 영향받은 문항 수를 따로 집계한다. 하나라도 실패하거나 검증할 수 없으면 JSON을 보존하고 종료 6. Hit 분자는 모든 회차가 검증된 문항만 센다 | 합성·실제 |

## 5. 선별

| 항목 | 태그 | 근거·조건 |
|---|---|---|
| C 구조, 불변 검사, 실패 코드, CLI, B·C 비교 실행기 | MUST | 요구 1~4 |
| `e5-cosine` 채점기 | MUST(조건부) | 다운로드 없이 가능. 이 코퍼스에서는 A 순위와 같다 |
| 전용 재순위 모델 채점기(예: `BAAI/bge-reranker-v2-m3`) | LATER | 다운로드 승인 필요. 승인 후 같은 비교를 다시 실행한다 |
| 답변 단계를 C 결과로 전환 | LATER | C의 신호를 확정한 뒤 결정한다 |
| M07·M12 답변 오류 | LATER(기록만) | 이번 C 작업에서 답변 규칙을 조정하지 않는다 |

미확인: 발제의 C 필수 방식. 후보 수가 코퍼스보다 훨씬 작은 큰 문서 집합에서 C가 하는 역할(이 코퍼스에서는 측정 불가).
