# Consili | 문서 근거 검색과 답변

질문을 입력하면 등록된 문서에서 근거 문장을 찾아 답변과 함께 표시합니다. 인용에서 문서 ID, 버전, 행 번호, 원문을 확인할 수 있습니다. 시연 문서는 가상 법무법인의 문서관리 지침과 FAQ입니다.

## 시연 방법 (Windows PowerShell)

ZIP 전체를 풀고 프로젝트 폴더에서 실행합니다. 아래 경로는 시연 PC에 설치된 Python 3.12 가상환경과 로컬 multilingual-e5-large 모델 기준입니다. 다른 PC에서는 sentence-transformers와 CPU용 torch가 설치된 환경 및 모델 폴더 경로를 지정합니다.

~~~powershell
$py = "$env:USERPROFILE\consili-e5\venv\Scripts\python.exe"
$model = "$env:USERPROFILE\consili-e5\multilingual-e5-large"
$env:HF_HUB_OFFLINE = '1'
& $py -B src/evidence.py --db demo.db register firm-policy eval/corpus/firm_records_policy.txt
& $py -B src/evidence.py --db demo.db register firm-faq eval/corpus/firm_records_faq.txt
& $py -B src/demo_ui.py --db demo.db --model-dir $model --port 8765
~~~

브라우저에서 http://127.0.0.1:8765 를 열고 질문합니다. 종료할 때는 서버 창에서 Ctrl+C를 누릅니다.

| 시연 질문 | 확인할 결과 |
|---|---|
| 새 판은 며칠 안에 등록해야 하나요? | 3영업일 이내. firm-policy 4행, 제3조 인용 |
| 지침 제3조에 따르면 새 판은 언제까지 등록해야 하나요? | 제3조의 원문과 버전 표시 |
| 반출한 원본은 언제까지 반납해야 하나요? | 근거를 찾을 수 없습니다. 인용 없음 |

## 평가

A는 벡터 검색, B는 BM25와 벡터 검색 순위를 결합한 검색, C는 B의 후보를 다시 정렬하는 방식입니다. 시연 답변은 B에서 근거 한 행을 선택합니다. 동결한 개발 평가에서 B와 C의 Hit@1은 각각 5/8, 7/8이고 Hit@5는 모두 8/8입니다. C는 같은 E5를 사용하며, 작은 개발셋 결과는 실제 법률 문서 전체의 성능을 보장하지 않습니다.

~~~powershell
& $py -B -m unittest discover -s tests
& $py -B eval/frozen_eval.py check --model-dir $model
& $py -B eval/frozen_eval.py answer --model-dir $model --out dev-run-01
~~~

동결 실행기는 모델 파일 9개, 문서·정답표와 실행 설정을 확인합니다. 결과는 새 폴더에 저장합니다. review 폴더에 검증 원본을 담았습니다.

## 최종 평가 · 2026-11-27

고정한 20문항을 A·B·C로 각 1회 실행했다. 60건 모두 실행 오류가 없었다. 답변 정확도는 저장된 답변을 기대 답변의 핵심 사실과 대조해 확정했다.

| 지표 | A 벡터 | B 하이브리드 | C E5 재순위 |
|---|---:|---:|---:|
| 검색 Hit@1 | 15/17 | 13/17 | 15/17 |
| 검색 Hit@5 | 17/17 | 16/17 | 17/17 |
| 허용 근거 인용 | 11/17 | 11/17 | 11/17 |
| 답변 가능 문항 정답 | 11/17 | 11/17 | 11/17 |
| 근거 없는 문항의 올바른 거절 | 2/3 | 2/3 | 2/3 |
| 전체 정답 | 13/20 | 13/20 | 13/20 |
| 20문항 처리시간 합계 | 33.3초 | 34.4초 | 58.3초 |

직접 검색형은 10/10, 표현 변형·유사 조건형은 1/7이었다. A와 C는 정답 근거를 17문항 모두 상위 5개에 올렸지만, 답변 단계에서 6문항을 거절했다. C는 이번 평가에서 B보다 검색 순위를 개선했으나 최종 답변은 같았다.
