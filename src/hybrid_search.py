"""Hybrid search B: bigram BM25 + offline E5 vectors fused with RRF over one evidence snapshot."""

import argparse
import math
import sqlite3
import sys
from pathlib import Path

from cli_output import emit_json, emit_text
from lexical_search import TOKENIZER, index_status, lexical_candidates, require_index
from rrf import rrf_fuse
from search_errors import SearchFailure, new_trace_id
from vector_search import rank_vectors

FEATURE = "F-B05 hybrid-search-b"
DEFAULTS = {"candidate_limit": 20, "limit": 5, "rrf_k": 60, "weights": {"bm25": 1.0, "vector": 1.0}}


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


# @feature F-B05 hybrid-search-b
def validate_params(candidate_limit, limit, rrf_k, weights):
    if not _is_int(candidate_limit) or candidate_limit < 1:
        raise ValueError("candidate_limit은 1 이상의 정수여야 합니다.")
    if not _is_int(limit) or not 1 <= limit <= candidate_limit:
        raise ValueError("limit은 1 이상 candidate_limit 이하의 정수여야 합니다.")
    if isinstance(rrf_k, bool) or not isinstance(rrf_k, (int, float)) \
            or not math.isfinite(rrf_k) or rrf_k <= 0:
        raise ValueError("rrf_k는 0보다 큰 유한한 수여야 합니다.")
    if set(weights) != {"bm25", "vector"}:
        raise ValueError("weights에는 bm25와 vector만 있어야 합니다.")
    for name, w in weights.items():
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0:
            raise ValueError(f"가중치 {name}는 0 이상의 유한한 수여야 합니다.")
    if sum(weights.values()) <= 0:
        raise ValueError("가중치가 모두 0입니다.")
    return {"candidate_limit": candidate_limit, "limit": limit, "rrf_k": rrf_k,
            "weights": {"bm25": float(weights["bm25"]), "vector": float(weights["vector"])},
            "tokenizer": TOKENIZER}


# @feature F-B05 hybrid-search-b
def read_snapshot(db, question, candidate_limit):
    """Short read transaction: index check, all evidence rows, BM25 candidates. Closed on return."""
    if db.in_transaction:
        raise RuntimeError("검색 연결에 열린 트랜잭션이 있습니다.")
    db.execute("BEGIN")
    try:
        require_index(index_status(db), step="snapshot_index_check")
        rows = [{"doc_id": d, "version": v, "line": l, "excerpt": e} for d, v, l, e in db.execute(
            "SELECT doc_id, version, line, excerpt FROM evidence ORDER BY doc_id, line")]
        lexical = lexical_candidates(db, question, candidate_limit)
    finally:
        if db.in_transaction:
            db.execute("ROLLBACK")
    by_key = {(r["doc_id"], r["line"]): r for r in rows}
    for hit in lexical:
        row = by_key.get((hit["doc_id"], hit["line"]))
        if row is None or row["version"] != hit["version"]:
            raise SearchFailure("FTS_INDEX_MISMATCH", "BM25 후보가 같은 스냅숏의 evidence 행과 맞지 않습니다.",
                                feature=FEATURE, step="snapshot_join",
                                details={"candidate": hit, "evidence_version": row and row["version"]})
    return rows, lexical


# @feature F-B05 hybrid-search-b
def hybrid_search(db, encoder, question, *, candidate_limit=20, limit=5, rrf_k=60,
                  weights=None, trace_id=None):
    params = validate_params(candidate_limit, limit, rrf_k,
                             dict(DEFAULTS["weights"]) if weights is None else dict(weights))
    if not question.strip():
        raise ValueError("질문을 입력하세요.")
    rows, lexical = read_snapshot(db, question, candidate_limit)
    record = {"mode": "B", "status": "no_match", "trace_id": trace_id or new_trace_id(),
              "params": params,
              "counts": {"corpus_lines": len(rows), "lexical_candidates": len(lexical),
                         "vector_candidates": 0, "fused": 0},
              "candidates": {"bm25": lexical, "vector": []}, "fused": [], "citations": []}
    if not rows:
        return record
    try:
        ranked = rank_vectors(rows, encoder, question)  # no SQLite transaction is open here
    except Exception as exc:
        raise SearchFailure("MODEL_ENCODE_FAILED", f"{type(exc).__name__}: {exc}",
                            feature=FEATURE, step="vector_encode") from exc
    vector = [{"doc_id": row["doc_id"], "version": row["version"], "line": row["line"],
               "raw": score, "rank": rank}
              for rank, (score, row) in enumerate(ranked[:candidate_limit], 1)]
    raw = {"bm25": {(h["doc_id"], h["line"]): h["raw"] for h in lexical},
           "vector": {(h["doc_id"], h["line"]): h["raw"] for h in vector}}
    fused = rrf_fuse({"bm25": [(h["doc_id"], h["line"]) for h in lexical],
                      "vector": [(h["doc_id"], h["line"]) for h in vector]},
                     params["weights"], params["rrf_k"])
    by_key = {(r["doc_id"], r["line"]): r for r in rows}
    fused_records = [{"doc_id": f["key"][0], "version": by_key[f["key"]]["version"],
                      "line": f["key"][1], "fused_rank": f["fused_rank"], "score": f["score"],
                      "ranks": f["ranks"],
                      "raw": {m: raw[m].get(f["key"]) for m in ("bm25", "vector")}}
                     for f in fused]
    record["candidates"]["vector"] = vector
    record["fused"] = fused_records
    record["citations"] = [dict(f, excerpt=by_key[(f["doc_id"], f["line"])]["excerpt"])
                           for f in fused_records[:limit]]
    record["counts"].update(vector_candidates=len(vector), fused=len(fused_records))
    record["status"] = "found" if record["citations"] else "no_match"
    return record


# @feature F-B05 hybrid-search-b
def load_encoder(model_dir, factory=None):
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise SearchFailure("MODEL_LOAD_FAILED", "로컬 모델 폴더를 찾을 수 없습니다.",
                            feature=FEATURE, step="model_load", details={"model_dir": str(model_dir)})
    try:
        if factory is None:
            from sentence_transformers import SentenceTransformer

            def factory(path):
                return SentenceTransformer(path, local_files_only=True)
        return factory(str(model_dir.resolve()))
    except Exception as exc:
        raise SearchFailure("MODEL_LOAD_FAILED", f"{type(exc).__name__}: {exc}",
                            feature=FEATURE, step="model_load",
                            details={"model_dir": str(model_dir)}) from exc


def open_readonly(path):
    path = Path(path)
    if not path.is_file():
        raise SearchFailure("DB_NOT_FOUND", "DB 파일이 없습니다.", feature=FEATURE,
                            step="db_open", details={"db": str(path)})
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, isolation_level=None)


def main(argv=None, factory=None):
    parser = argparse.ArgumentParser(description="하이브리드 검색 B (BM25 두 글자 조각 + E5, RRF)")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="multilingual-e5-large 로컬 모델 스냅숏")
    parser.add_argument("--candidate-limit", type=int, default=DEFAULTS["candidate_limit"])
    parser.add_argument("--limit", type=int, default=DEFAULTS["limit"])
    parser.add_argument("--rrf-k", type=float, default=DEFAULTS["rrf_k"])
    parser.add_argument("--w-bm25", type=float, default=DEFAULTS["weights"]["bm25"])
    parser.add_argument("--w-vector", type=float, default=DEFAULTS["weights"]["vector"])
    parser.add_argument("question")
    args = parser.parse_args(argv)
    weights = {"bm25": args.w_bm25, "vector": args.w_vector}
    try:
        validate_params(args.candidate_limit, args.limit, args.rrf_k, weights)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.question.strip():
        parser.error("질문을 입력하세요.")
    trace_id = new_trace_id()
    db = None
    try:
        db = open_readonly(args.db)
        db.execute("BEGIN")  # preflight: surface index errors before loading a large model
        try:
            require_index(index_status(db), step="preflight_index_check")
        finally:
            if db.in_transaction:
                db.execute("ROLLBACK")
        encoder = load_encoder(args.model_dir, factory)
        result = hybrid_search(db, encoder, args.question, candidate_limit=args.candidate_limit,
                               limit=args.limit, rrf_k=args.rrf_k, weights=weights,
                               trace_id=trace_id)
    except SearchFailure as failure:
        emit_json({"mode": "B", "status": "error", "trace_id": trace_id,
                   "error": failure.to_dict()})
        emit_text(failure.fail_lines(trace_id, f"db={args.db}"), sys.stderr)
        return failure.exit_code
    finally:
        if db is not None:
            db.close()
    emit_json(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
