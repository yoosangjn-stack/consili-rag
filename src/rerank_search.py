"""Rerank search C: rescore search B's fused candidates by question relevance (see docs/SEARCH_C_DESIGN.md).

C never adds, drops or edits candidates: the same (doc_id, version, line) set as B, re-ordered by a
scorer, ties broken by B's fused rank. Scorer failures are errors, never a silent fallback to B.
"""

import argparse
import math
import sys
import time
from pathlib import Path

from cli_output import emit_json, emit_text
from hybrid_search import DEFAULTS, hybrid_search, load_encoder, open_readonly
from lexical_search import index_status, require_index
from search_errors import SearchFailure, new_trace_id

FEATURE = "F-E02 rerank-search-c"


class E5CosineScorer:
    """Relevance = cosine of E5 'query: ' and 'passage: ' embeddings (the loaded search model)."""

    name = "e5-cosine"

    def __init__(self, encoder):
        self.encoder = encoder

    # @feature F-E01 rerank-scorer
    def score(self, question, texts):
        query = self.encoder.encode(["query: " + question], normalize_embeddings=True)[0]
        passages = self.encoder.encode(["passage: " + t for t in texts], normalize_embeddings=True)
        return [float(query @ p) for p in passages]


# @feature F-E01 rerank-scorer
def validate_scores(scores, expected):
    try:
        values = list(scores)
    except TypeError as exc:
        raise SearchFailure("RERANK_FAILED", f"점수가 목록이 아닙니다: {type(scores).__name__}",
                            feature=FEATURE, step="rerank_validate") from exc
    if len(values) != expected:
        raise SearchFailure("RERANK_FAILED", "점수 개수가 후보 수와 다릅니다.", feature=FEATURE,
                            step="rerank_validate", details={"expected": expected, "got": len(values)})
    for i, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise SearchFailure("RERANK_FAILED", "점수가 유한한 실수가 아닙니다.", feature=FEATURE,
                                step="rerank_validate", details={"index": i, "value": repr(value)})
    return [float(v) for v in values]


# @feature F-E02 rerank-search-c
def read_excerpts(db, fused):
    """All fused candidates' excerpts in one short read transaction; same version as B required."""
    if db.in_transaction:
        raise RuntimeError("검색 연결에 열린 트랜잭션이 있습니다.")
    db.execute("BEGIN")
    try:
        out = []
        for f in fused:
            row = db.execute("SELECT version, excerpt FROM evidence WHERE doc_id = ? AND line = ?",
                             (f["doc_id"], f["line"])).fetchone()
            if row is None or row[0] != f["version"]:
                raise SearchFailure("FTS_INDEX_MISMATCH", "재순위 후보 원문이 B 검색 시점의 버전과 다릅니다.",
                                    feature=FEATURE, step="rerank_evidence_lookup",
                                    details={"candidate": {k: f[k] for k in ("doc_id", "version", "line")},
                                             "evidence_version": row and row[0]})
            out.append(row[1])
    finally:
        if db.in_transaction:
            db.execute("ROLLBACK")
    return out


# @feature F-E02 rerank-search-c
def rerank(fused, scores):
    """Pure ordering: c_score desc, then B fused_rank asc. Returns ranked records (no excerpt)."""
    order = sorted(range(len(fused)), key=lambda i: (-scores[i], fused[i]["fused_rank"]))
    return [{"doc_id": fused[i]["doc_id"], "version": fused[i]["version"], "line": fused[i]["line"],
             "b_rank": fused[i]["fused_rank"], "c_score": scores[i], "c_rank": rank, "_i": i}
            for rank, i in enumerate(order, 1)]


# @feature F-E02 rerank-search-c
def check_invariant(fused, ranked):
    before = sorted((f["doc_id"], f["version"], f["line"]) for f in fused)
    after = sorted((r["doc_id"], r["version"], r["line"]) for r in ranked)
    if before != after or len(ranked) != len(fused):
        raise SearchFailure("RERANK_INVARIANT", "C 후보 집합이 B 결합 후보와 다릅니다.", feature=FEATURE,
                            step="rerank_invariant",
                            details={"b": len(fused), "c": len(ranked),
                                     "only_b": [list(k) for k in sorted(set(before) - set(after))][:5],
                                     "only_c": [list(k) for k in sorted(set(after) - set(before))][:5]})


# @feature F-E02 rerank-search-c
def rerank_search(db, encoder, question, *, scorer=None, limit=DEFAULTS["limit"],
                  candidate_limit=DEFAULTS["candidate_limit"], rrf_k=DEFAULTS["rrf_k"], weights=None,
                  trace_id=None):
    scorer = scorer or E5CosineScorer(encoder)
    trace_id = trace_id or new_trace_id()
    t0 = time.perf_counter()
    b = hybrid_search(db, encoder, question, candidate_limit=candidate_limit, limit=limit, rrf_k=rrf_k,
                      weights=weights, trace_id=trace_id)
    b_ms = (time.perf_counter() - t0) * 1000
    params = dict(b["params"], rerank={"scorer": scorer.name, "depth": "all_fused", "tie_break": "b_rank"})
    record = {"mode": "C", "status": "no_match", "trace_id": trace_id, "params": params,
              "counts": dict(b["counts"], reranked=0),
              "b": {"trace_id": b["trace_id"], "status": b["status"],
                    "citations": [{k: c[k] for k in ("doc_id", "line", "fused_rank")} for c in b["citations"]]},
              "ranked": [], "citations": [], "timing_ms": {"b": round(b_ms, 3), "rerank": 0.0}}
    fused = b["fused"]
    if not fused:
        return record
    excerpts = read_excerpts(db, fused)
    t1 = time.perf_counter()
    try:
        raw_scores = scorer.score(question, excerpts)  # no SQLite transaction is open here
    except SearchFailure:
        raise
    except Exception as exc:
        raise SearchFailure("RERANK_FAILED", f"{type(exc).__name__}: {exc}", feature=FEATURE,
                            step="rerank_score", details={"scorer": scorer.name}) from exc
    scores = validate_scores(raw_scores, len(fused))
    record["timing_ms"]["rerank"] = round((time.perf_counter() - t1) * 1000, 3)
    ranked = rerank(fused, scores)
    check_invariant(fused, ranked)
    record["citations"] = [dict({k: r[k] for k in ("doc_id", "version", "line", "b_rank", "c_rank", "c_score")},
                                excerpt=excerpts[r["_i"]]) for r in ranked[:limit]]
    record["ranked"] = [{k: v for k, v in r.items() if k != "_i"} for r in ranked]
    record["counts"]["reranked"] = len(ranked)
    record["status"] = "found"
    return record


def main(argv=None, factory=None):
    parser = argparse.ArgumentParser(description="재순위 검색 C (B 결합 후보를 질문 관련도로 다시 정렬)")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True, help="multilingual-e5-large 로컬 모델 스냅숏")
    parser.add_argument("--candidate-limit", type=int, default=DEFAULTS["candidate_limit"])
    parser.add_argument("--limit", type=int, default=DEFAULTS["limit"])
    parser.add_argument("question")
    args = parser.parse_args(argv)
    if not args.question.strip():
        parser.error("질문을 입력하세요.")
    if args.candidate_limit < 1 or not 1 <= args.limit <= args.candidate_limit:
        parser.error("candidate_limit은 1 이상, limit은 1 이상 candidate_limit 이하여야 합니다.")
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
        result = rerank_search(db, encoder, args.question, candidate_limit=args.candidate_limit,
                               limit=args.limit, trace_id=trace_id)
    except SearchFailure as failure:
        emit_json({"mode": "C", "status": "error", "trace_id": trace_id, "error": failure.to_dict()})
        emit_text(failure.fail_lines(trace_id, f"db={args.db}"), sys.stderr)
        return failure.exit_code
    finally:
        if db is not None:
            db.close()
    emit_json(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
