"""Local evidence lookup. Run with Python 3.12 or later."""

import argparse
import hashlib
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

from cli_output import emit_json, emit_text
import lexical_search
from lexical_search import EVIDENCE_DDL, FTS_TABLE, TOKENIZER, write_transaction
from search_errors import SearchFailure, new_trace_id

FEATURE = "F-B02 fts-index-lifecycle"


# @feature F-B02 fts-index-lifecycle
def register(db, doc_id, source):
    data = source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    lines = data.decode("utf-8-sig").splitlines()
    rows = [(doc_id, digest, i, line) for i, line in enumerate(lines, 1) if line.strip()]
    if not rows:
        raise ValueError("문서에 본문이 없습니다.")
    with write_transaction(db):
        db.execute(EVIDENCE_DDL)
        status = lexical_search.index_status(db)
        if not status["fts_table"] or not status["meta_table"]:
            if status["evidence_lines"]:
                raise SearchFailure(
                    "FTS_INDEX_MISSING", "기존 evidence 행이 있으나 FTS 색인이 없어 등록하지 않았습니다.",
                    feature=FEATURE, step="register", details=status)
            if status["fts_table"]:
                db.execute(f"DROP TABLE {FTS_TABLE}")
            lexical_search.create_index_schema(db)
        else:
            # Full check (tokenizer, missing, extra, version, duplicates, stale terms) before any write.
            lexical_search.require_index(status, step="register")
        db.execute("DELETE FROM evidence WHERE doc_id = ?", (doc_id,))
        db.execute(f"DELETE FROM {FTS_TABLE} WHERE doc_id = ?", (doc_id,))
        db.executemany("INSERT INTO evidence VALUES (?, ?, ?, ?)", rows)
        lexical_search.insert_fts_rows(db, rows)
    return {"doc_id": doc_id, "version": digest, "lines": len(rows)}


def lookup(db, phrase):
    if not phrase.strip():
        raise ValueError("검색어가 비어 있습니다.")
    rows = db.execute(
        "SELECT doc_id, version, line, excerpt FROM evidence "
        "WHERE instr(excerpt, ?) > 0 ORDER BY doc_id, line LIMIT 5",
        (phrase.strip(),),
    )
    hits = [dict(row) for row in rows]
    return {"status": "found" if hits else "no_match", "citations": hits}


def _require_file(path):
    if not path.is_file():
        raise SearchFailure("DB_NOT_FOUND", "DB 파일이 없습니다. 새 파일을 만들지 않았습니다.",
                            feature=FEATURE, step="db_open", details={"db": str(path)})


# @feature F-B02 fts-index-lifecycle
def index_dry_run(path):
    """Read-only status report. Never creates or modifies the DB file."""
    path = Path(path)
    _require_file(path)
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, isolation_level=None)
    try:
        db.execute("BEGIN")
        try:
            status = lexical_search.index_status(db)
        finally:
            if db.in_transaction:
                db.execute("ROLLBACK")
    finally:
        db.close()
    return {"command": "index", "mode": "dry-run", "db": str(path), "tokenizer": TOKENIZER,
            "status": status, "would_index_lines": status["evidence_lines"]}


def _backup(db, path):
    target = Path(f"{path}.bak-{datetime.now():%Y%m%dT%H%M%S%f}")
    try:
        if target.exists():
            raise FileExistsError(str(target))
        dst = sqlite3.connect(target)
        try:
            db.backup(dst)
        finally:
            dst.close()
    except Exception as exc:
        raise SearchFailure("INDEX_BACKUP_FAILED", f"{type(exc).__name__}: {exc}",
                            feature=FEATURE, step="backup", details={"backup": str(target)}) from exc
    return target


# @feature F-B02 fts-index-lifecycle
def index_apply(path):
    """Backup, then rebuild the FTS index in one explicit write transaction (DDL included)."""
    path = Path(path)
    _require_file(path)
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True, isolation_level=None)
    try:
        before = None
        backup = _backup(db, path)
        try:
            with write_transaction(db):
                before = lexical_search.index_status(db)
                indexed = lexical_search.rebuild_index(db)
                after = lexical_search.index_status(db)
                lexical_search.require_index(after, step="apply_verify")
        except SearchFailure as failure:
            raise SearchFailure("INDEX_APPLY_FAILED", failure.message, feature=FEATURE,
                                step=failure.step, details={"backup": str(backup),
                                                            "cause": failure.code,
                                                            "status": failure.details}) from failure
        except Exception as exc:
            raise SearchFailure("INDEX_APPLY_FAILED", f"{type(exc).__name__}: {exc}",
                                feature=FEATURE, step="apply",
                                details={"backup": str(backup), "status_before": before}) from exc
    finally:
        db.close()
    return {"command": "index", "mode": "apply", "db": str(path), "tokenizer": TOKENIZER,
            "backup": str(backup), "indexed_lines": indexed,
            "status_before": before, "status": after}


def main(argv=None):
    parser = argparse.ArgumentParser(description="UTF-8 문서 등록 및 원문 구절 조회")
    parser.add_argument("--db", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("register")
    ingest.add_argument("doc_id")
    ingest.add_argument("source", type=Path)
    commands.add_parser("find").add_argument("phrase")
    index = commands.add_parser("index", help="FTS 색인 상태 확인(기본 dry-run) 또는 재구축(--apply)")
    index.add_argument("--apply", action="store_true", help="백업 후 한 트랜잭션으로 색인을 재구축")
    args = parser.parse_args(argv)
    try:
        if args.command == "index":
            result = index_apply(args.db) if args.apply else index_dry_run(args.db)
        else:
            db = sqlite3.connect(args.db)
            db.row_factory = sqlite3.Row
            try:
                if args.command == "register":
                    result = register(db, args.doc_id, args.source)
                else:
                    db.execute(EVIDENCE_DDL)
                    result = lookup(db, args.phrase)
            finally:
                db.close()
    except SearchFailure as failure:
        trace_id = new_trace_id()
        emit_json({"status": "error", "trace_id": trace_id, "error": failure.to_dict()})
        emit_text(failure.fail_lines(trace_id, f"db={args.db}"), sys.stderr)
        return failure.exit_code
    emit_json(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
