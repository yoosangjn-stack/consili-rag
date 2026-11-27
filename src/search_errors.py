"""Classified failures for the evidence index and search B (see docs/ERROR_CODES.md)."""

import json
import secrets
from datetime import datetime

# code -> (exit code, 대처 종류, 다음 행동)
CODES = {
    "DB_NOT_FOUND": (3, "수정", "DB 경로를 확인한다. index와 검색 B는 새 DB 파일을 만들지 않는다."),
    "FTS_INDEX_MISSING": (3, "수정", "`evidence.py --db <DB> index`로 상태를 확인한 뒤 `index --apply`로 색인을 만든다."),
    "FTS_INDEX_MISMATCH": (3, "중단", "검색을 중단한다. `index`(dry-run)로 불일치 수치를 확인하고 `index --apply`로 재구축한다. 자동 재시도 금지."),
    "FTS_QUERY_ERROR": (5, "중단", "질의 문자열과 SQLite 오류 원문을 확인한다. 자동 재시도 금지."),
    "MODEL_LOAD_FAILED": (4, "수정", "--model-dir 경로, sentence_transformers 설치, 로컬 모델 스냅숏을 확인한다."),
    "MODEL_ENCODE_FAILED": (4, "중단", "모델 로딩 후 인코딩이 실패했다. 오류 원문을 확인한다. 정상 0건으로 집계하지 않는다."),
    "INDEX_BACKUP_FAILED": (3, "중단", "백업에 실패해 DB를 변경하지 않았다. 디스크 공간·권한·같은 이름의 백업 파일을 확인한다."),
    "INDEX_APPLY_FAILED": (3, "복구", "트랜잭션을 롤백했다(DDL 포함). 오류 원문을 확인한 뒤 다시 실행한다. 백업 파일은 보존된다."),
    "RERANK_FAILED": (4, "중단", "재순위 채점기 예외 또는 잘못된 점수(개수·NaN·무한대). 오류 원문을 확인한다. B 결과로 대체하지 않는다."),
    "RERANK_INVARIANT": (3, "중단", "C 결과의 후보 집합·버전·행이 B와 다르다. 코드 결함이므로 결과를 쓰지 않고 보고한다."),
}


def new_trace_id():
    return f"run_{datetime.now():%Y%m%d}_{secrets.token_hex(4)}"


class SearchFailure(Exception):
    def __init__(self, code, message, *, feature, step, details=None):
        if code not in CODES:
            raise KeyError(code)
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message
        self.feature, self.step = feature, step
        self.details = details or {}

    @property
    def exit_code(self):
        return CODES[self.code][0]

    @property
    def action(self):
        kind, text = CODES[self.code][1:]
        return f"{kind} — {text}"

    def to_dict(self):
        return {"code": self.code, "message": self.message, "retryable": False,
                "feature": self.feature, "step": self.step, "action": self.action,
                "details": self.details}

    def fail_lines(self, trace_id, where):
        details = json.dumps(self.details, ensure_ascii=False) if self.details else ""
        return (f"[FAIL] feature={self.feature} step={self.step} trace_id={trace_id}\n"
                f"cause : {self.code} — {self.message} {details}".rstrip() + "\n"
                f"action: {self.action}\n"
                f"where : {where}")
