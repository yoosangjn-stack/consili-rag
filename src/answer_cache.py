"""Exact-match answer cache (see docs/CACHE_DESIGN.md).

A cached answer is reused only when the question string is byte-identical and every version that can
change the answer is identical: user scope, document versions, index fingerprint, model, answer rules
("prompt" slot; the answer step is extractive and uses no LLM prompt) and search settings.
A hit whose citations no longer match evidence is an error, never a silent recompute.
"""

import hashlib
import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import answer
from hybrid_search import DEFAULTS
from lexical_search import FTS_TABLE, META_TABLE

FEATURE = "F-F01 answer-cache"
SCHEMA = "consili-answer-cache/v1"
PIPELINE = "answer_question/extractive-B"

# code -> (exit code, action). Kept here so the frozen search_errors.py is not modified.
CODES = {
    "CACHE_KEY_INVALID": (2, "수정 — 사용자 범위·질문·모델 버전을 비어 있지 않은 문자열로 지정한다."),
    "CACHE_CORRUPT": (3, "중단 — 적중한 캐시의 인용이 현재 evidence와 다르다. 캐시 파일을 보존하고 원인을 확인한다. 자동 재계산 금지."),
    "CACHE_STORE_FAILED": (3, "중단 — 캐시 저장에 실패했다. 오류 원문과 캐시 파일 권한을 확인한다."),
}


class CacheFailure(Exception):
    def __init__(self, code, message, *, step, details=None):
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.step = code, message, step
        self.feature, self.details = FEATURE, details or {}

    @property
    def exit_code(self):
        return CODES[self.code][0]

    def to_dict(self):
        return {"code": self.code, "message": self.message, "retryable": False, "feature": self.feature,
                "step": self.step, "action": CODES[self.code][1], "details": self.details}

    def fail_lines(self, trace_id, where):
        details = json.dumps(self.details, ensure_ascii=False) if self.details else ""
        return (f"[FAIL] feature={self.feature} step={self.step} trace_id={trace_id}\n"
                f"cause : {self.code} — {self.message} {details}".rstrip() + "\n"
                f"action: {CODES[self.code][1]}\nwhere : {where}")


def _canon(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rules_version():
    """'Prompt' slot: hash of the answer rules source (src/answer.py)."""
    return "answer-rules:" + hashlib.sha256(Path(answer.__file__).read_bytes()).hexdigest()


def model_version(name, revision, files):
    """Model identity: name, revision and the digest of the {file: sha256} map (from settings.lock)."""
    return f"{name}@{revision}#files:{_sha(_canon(files))}"


def search_settings(pool=5, candidate_limit=DEFAULTS["candidate_limit"], limit=DEFAULTS["limit"],
                    rrf_k=DEFAULTS["rrf_k"], weights=None):
    return {"pipeline": PIPELINE, "candidate_limit": candidate_limit, "limit": limit, "rrf_k": rrf_k,
            "weights": weights or dict(DEFAULTS["weights"]), "pool": pool, "coverage_min": answer.COVERAGE_MIN}


# @feature F-F01 answer-cache
def corpus_versions(db):
    """Document versions and the index fingerprint, read in one short read transaction."""
    if db.in_transaction:
        raise RuntimeError("검색 연결에 열린 트랜잭션이 있습니다.")
    db.execute("BEGIN")
    try:
        docs = [list(r) for r in db.execute("SELECT DISTINCT doc_id, version FROM evidence ORDER BY doc_id, version")]
        tok = db.execute(f"SELECT value FROM {META_TABLE} WHERE key = 'tokenizer'").fetchone()
        h = hashlib.sha256(_canon([tok and tok[0]]).encode("utf-8"))
        for row in db.execute(f"SELECT doc_id, version, line, terms FROM {FTS_TABLE} ORDER BY doc_id, line, version"):
            h.update(_canon(list(row)).encode("utf-8"))
    finally:
        if db.in_transaction:
            db.execute("ROLLBACK")
    return {"documents": docs, "index": f"{tok and tok[0]}:{h.hexdigest()}"}


def components(db, *, user_scope, model, prompt=None, settings=None):
    for name, value in (("user_scope", user_scope), ("model", model)):
        if not isinstance(value, str) or not value or value != value.strip():
            raise CacheFailure("CACHE_KEY_INVALID", f"{name}가 비어 있거나 앞뒤 공백이 있습니다.", step="key",
                               details={"field": name})
    return {"schema": SCHEMA, "user_scope": user_scope, **corpus_versions(db), "model": model,
            "prompt": prompt or rules_version(), "settings": settings or search_settings()}


def cache_key(question, comps):
    """Exact match: the question string is used as given (no normalization)."""
    if not isinstance(question, str) or not question.strip():
        raise CacheFailure("CACHE_KEY_INVALID", "질문이 비어 있습니다.", step="key", details={"field": "question"})
    return _sha(_canon({"question": question, "components": comps}))


class AnswerCache:
    """SQLite file separate from the evidence DB (which is opened read-only)."""

    DDL = ("CREATE TABLE IF NOT EXISTS answer_cache (key TEXT PRIMARY KEY, user_scope TEXT NOT NULL, "
           "question TEXT NOT NULL, components TEXT NOT NULL, result TEXT NOT NULL, created_at TEXT NOT NULL)")

    def __init__(self, path):
        self.path = Path(path)
        self.db = sqlite3.connect(self.path, isolation_level=None)
        self.db.execute(self.DDL)

    def close(self):
        self.db.close()

    def get(self, key):
        row = self.db.execute("SELECT question, components, result, created_at FROM answer_cache WHERE key = ?",
                              (key,)).fetchone()
        if row is None:
            return None
        return {"question": row[0], "components": json.loads(row[1]), "result": json.loads(row[2]),
                "created_at": row[3]}

    def put(self, key, question, comps, result):
        try:
            self.db.execute("BEGIN IMMEDIATE")
            self.db.execute("INSERT OR IGNORE INTO answer_cache VALUES (?, ?, ?, ?, ?, ?)",
                            (key, comps["user_scope"], question, _canon(comps), _canon(result),
                             datetime.now(timezone.utc).isoformat(timespec="seconds")))
            self.db.execute("COMMIT")
        except sqlite3.Error as exc:
            if self.db.in_transaction:
                self.db.execute("ROLLBACK")
            raise CacheFailure("CACHE_STORE_FAILED", f"{type(exc).__name__}: {exc}", step="store",
                               details={"cache": str(self.path)}) from exc


def verify_citations(db, citations):
    """Every cited (doc_id, line, version, excerpt) must still be in evidence exactly."""
    db.execute("BEGIN")
    try:
        for c in citations:
            row = db.execute("SELECT version, excerpt FROM evidence WHERE doc_id = ? AND line = ?",
                             (c["doc_id"], c["line"])).fetchone()
            if row is None or row[0] != c["version"] or row[1] != c["excerpt"]:
                return {"doc_id": c["doc_id"], "line": c["line"], "cached_version": c["version"],
                        "evidence_version": row and row[0]}
    finally:
        if db.in_transaction:
            db.execute("ROLLBACK")
    return None


# @feature F-F01 answer-cache
def cached_answer(db, encoder, cache, question, *, user_scope, model, prompt=None, pool=5, trace_id=None,
                  **search_params):
    """Returns (result, meta). meta = {hit, key, stored, ms}. Errors from search B propagate unchanged."""
    t0 = time.perf_counter()
    settings = search_settings(pool=pool, **search_params)
    comps = components(db, user_scope=user_scope, model=model, prompt=prompt, settings=settings)
    key = cache_key(question, comps)
    entry = cache.get(key)
    if entry is not None:
        if entry["question"] != question or entry["components"] != comps:
            raise CacheFailure("CACHE_CORRUPT", "키는 같지만 저장된 질문·버전 구성이 다릅니다.", step="hit_verify",
                               details={"key": key})
        bad = verify_citations(db, entry["result"].get("citations", []))
        if bad:
            raise CacheFailure("CACHE_CORRUPT", "적중한 캐시의 인용이 현재 evidence와 다릅니다.", step="hit_verify",
                               details={"key": key, **bad})
        return entry["result"], {"hit": True, "key": key, "stored": False, "created_at": entry["created_at"],
                                 "ms": round((time.perf_counter() - t0) * 1000, 3)}
    result = answer.answer_question(db, encoder, question, pool=pool, trace_id=trace_id, **search_params)
    after = components(db, user_scope=user_scope, model=model, prompt=prompt, settings=settings)
    versions = {tuple(d) for d in comps["documents"]}
    cited_ok = all((c["doc_id"], c["version"]) in versions for c in result.get("citations", []))
    stored = after == comps and cited_ok and result.get("status") in ("answered", "no_evidence")
    if stored:  # a document or index change during the answer would make the key wrong: do not store
        cache.put(key, question, comps, result)
    return result, {"hit": False, "key": key, "stored": stored,
                    "ms": round((time.perf_counter() - t0) * 1000, 3)}
