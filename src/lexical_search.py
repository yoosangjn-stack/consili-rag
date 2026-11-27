"""Bigram FTS5 index over the evidence table and BM25 candidate lookup (search B)."""

import sqlite3
from collections import Counter
from contextlib import contextmanager

from search_errors import SearchFailure

TOKENIZER = "bigram-v1"
FTS_TABLE = "evidence_fts"
META_TABLE = "index_meta"
EVIDENCE_DDL = ("CREATE TABLE IF NOT EXISTS evidence "
                "(doc_id TEXT, version TEXT, line INTEGER, excerpt TEXT, "
                "PRIMARY KEY(doc_id, line))")
FTS_DDL = (f"CREATE VIRTUAL TABLE {FTS_TABLE} USING fts5("
           "doc_id UNINDEXED, version UNINDEXED, line UNINDEXED, terms, tokenize='unicode61')")
META_DDL = f"CREATE TABLE IF NOT EXISTS {META_TABLE} (key TEXT PRIMARY KEY, value TEXT)"


# @feature F-B01 bigram-tokenizer
def bigram_tokens(text):
    cleaned = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in text)
    tokens = []
    for word in cleaned.split():
        tokens += [word[i:i + 2] for i in range(len(word) - 1)] if len(word) > 1 else [word]
    return tokens


# @feature F-B01 bigram-tokenizer
def terms_text(text):
    return " ".join(bigram_tokens(text))


# @feature F-B01 bigram-tokenizer
def build_match(question):
    """Quote every distinct bigram and join with OR. None when there is nothing to match."""
    terms = dict.fromkeys(bigram_tokens(question))
    if not terms:
        return None
    return " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)


# @feature F-B02 fts-index-lifecycle
@contextmanager
def write_transaction(db):
    """Explicit BEGIN IMMEDIATE ... COMMIT; ROLLBACK on any exception, DDL included."""
    if db.in_transaction:
        raise RuntimeError("이미 열린 트랜잭션이 있어 쓰기 트랜잭션을 시작할 수 없습니다.")
    db.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        db.execute("ROLLBACK")
        raise
    db.execute("COMMIT")


def _table_exists(db, name):
    return db.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (name,)).fetchone() is not None


# @feature F-B02 fts-index-lifecycle
def index_status(db):
    """Compare evidence and evidence_fts row by row. Counts duplicates of the same key."""
    status = {"evidence_table": _table_exists(db, "evidence"),
              "fts_table": _table_exists(db, FTS_TABLE),
              "meta_table": _table_exists(db, META_TABLE),
              "tokenizer": None, "expected_tokenizer": TOKENIZER,
              "evidence_lines": 0, "fts_lines": 0, "missing": 0, "extra": 0,
              "version_mismatch": 0, "duplicate_keys": 0, "stale_terms": 0}
    evidence = {}
    if status["evidence_table"]:
        for doc_id, version, line, excerpt in db.execute(
                "SELECT doc_id, version, line, excerpt FROM evidence"):
            evidence[(doc_id, line)] = (version, excerpt)
        status["evidence_lines"] = len(evidence)
    if status["meta_table"]:
        row = db.execute(f"SELECT value FROM {META_TABLE} WHERE key = 'tokenizer'").fetchone()
        status["tokenizer"] = row[0] if row else None
    if status["fts_table"]:
        fts_rows = db.execute(f"SELECT doc_id, version, line, terms FROM {FTS_TABLE}").fetchall()
        status["fts_lines"] = len(fts_rows)
        counts = Counter((doc_id, line) for doc_id, _, line, _ in fts_rows)
        status["duplicate_keys"] = sum(1 for n in counts.values() if n > 1)
        seen = set()
        for doc_id, version, line, terms in fts_rows:
            key = (doc_id, line)
            if key in seen:
                continue
            seen.add(key)
            if key not in evidence:
                status["extra"] += 1
            elif evidence[key][0] != version:
                status["version_mismatch"] += 1
            elif terms != terms_text(evidence[key][1]):
                status["stale_terms"] += 1
        status["missing"] = sum(1 for key in evidence if key not in counts)
    status["consistent"] = (
        status["evidence_table"] and status["fts_table"] and status["meta_table"]
        and status["tokenizer"] == TOKENIZER
        and not any(status[k] for k in ("missing", "extra", "version_mismatch",
                                         "duplicate_keys", "stale_terms")))
    return status


# @feature F-B02 fts-index-lifecycle
def require_index(status, step="index_check"):
    if not (status["evidence_table"] and status["fts_table"] and status["meta_table"]):
        raise SearchFailure("FTS_INDEX_MISSING", "evidence·FTS 색인·메타 테이블 중 없는 것이 있습니다.",
                            feature="F-B02 fts-index-lifecycle", step=step, details=status)
    if not status["consistent"]:
        raise SearchFailure("FTS_INDEX_MISMATCH", "evidence와 FTS 색인이 일치하지 않습니다.",
                            feature="F-B02 fts-index-lifecycle", step=step, details=status)


# @feature F-B02 fts-index-lifecycle
def create_index_schema(db):
    """Caller must hold a write transaction."""
    db.execute(FTS_DDL)
    db.execute(META_DDL)
    db.execute(f"INSERT OR REPLACE INTO {META_TABLE} VALUES ('tokenizer', ?)", (TOKENIZER,))


# @feature F-B02 fts-index-lifecycle
def insert_fts_rows(db, rows):
    """rows: iterable of (doc_id, version, line, excerpt). Caller must hold a write transaction."""
    db.executemany(f"INSERT INTO {FTS_TABLE} (doc_id, version, line, terms) VALUES (?, ?, ?, ?)",
                   [(doc_id, version, line, terms_text(excerpt))
                    for doc_id, version, line, excerpt in rows])


# @feature F-B02 fts-index-lifecycle
def rebuild_index(db):
    """Drop and rebuild the FTS index from evidence. Caller must hold a write transaction."""
    db.execute(EVIDENCE_DDL)
    db.execute(f"DROP TABLE IF EXISTS {FTS_TABLE}")
    create_index_schema(db)
    rows = db.execute("SELECT doc_id, version, line, excerpt FROM evidence "
                      "ORDER BY doc_id, line").fetchall()
    insert_fts_rows(db, rows)
    return len(rows)


# @feature F-B03 lexical-candidates
def lexical_candidates(db, question, limit):
    """BM25 candidates as [{doc_id, version, line, raw, rank}]; raw is SQLite bm25() (lower is better)."""
    expr = build_match(question)
    if expr is None:
        return []
    try:
        rows = db.execute(
            f"SELECT doc_id, version, line, bm25({FTS_TABLE}) AS raw FROM {FTS_TABLE} "
            f"WHERE {FTS_TABLE} MATCH ? ORDER BY raw, doc_id, line LIMIT ?",
            (expr, limit)).fetchall()
    except sqlite3.OperationalError as exc:
        raise SearchFailure("FTS_QUERY_ERROR", f"{type(exc).__name__}: {exc}",
                            feature="F-B03 lexical-candidates", step="lexical_match",
                            details={"match": expr}) from exc
    return [{"doc_id": doc_id, "version": version, "line": line, "raw": raw, "rank": rank}
            for rank, (doc_id, version, line, raw) in enumerate(rows, 1)]
