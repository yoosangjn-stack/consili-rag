"""Development evaluation for search A and B (10 questions: 8 answerable + 2 without evidence).

  python3 eval/dev_eval.py check                       # 정답표·원문·해시 검증 (검색 없음)
  python3 eval/dev_eval.py lock                        # eval/dev.lock.json 기록 (검색 전에 1회)
  python3 eval/dev_eval.py run --model-dir M --out D   # 실제 E5로 A·B 실행, 결과 JSON 저장
  python3 eval/dev_eval.py answer --model-dir M --out D  # 실제 E5로 답변 단계 실행(개발 10 + 요구 예시 3)

The answer key (eval/dev.json) is never indexed: only the documents listed in it are registered.
The final evaluation set eval/test.json is refused by every command.
"""

import argparse
import hashlib
import json
import platform
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import evidence  # noqa: E402
import vector_search  # noqa: E402
from answer import NO_EVIDENCE, answer_question  # noqa: E402
from cli_output import emit_json, emit_text  # noqa: E402
from hybrid_search import hybrid_search, load_encoder  # noqa: E402
from rerank_search import rerank_search  # noqa: E402
from search_errors import SearchFailure  # noqa: E402

DEV = ROOT / "eval" / "dev.json"
LOCK = ROOT / "eval" / "dev.lock.json"
SEALED = "test.json"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def refuse_sealed(path):
    if Path(path).name == SEALED:
        raise SystemExit(f"{SEALED}는 봉인된 최종 평가셋이라 사용하지 않습니다.")


def check(dev_path=DEV, lock_path=LOCK, require_lock=True):
    """Verify document hashes, line/excerpt/anchor agreement and the lock file. Returns (dev, report)."""
    refuse_sealed(dev_path)
    dev = json.loads(Path(dev_path).read_text(encoding="utf-8"))
    problems, docs = [], {}
    for doc in dev["documents"]:
        path = ROOT / doc["path"]
        refuse_sealed(path)
        if path.resolve() == Path(dev_path).resolve():
            problems.append(f"{doc['doc_id']}: 정답표 자체가 색인 문서로 지정됨")
        digest = sha256(path)
        lines = path.read_bytes().decode("utf-8-sig").splitlines()
        if digest != doc["sha256"]:
            problems.append(f"{doc['doc_id']}: sha256 {digest} != 고정값 {doc['sha256']}")
        if len(lines) != doc["lines"]:
            problems.append(f"{doc['doc_id']}: 행 수 {len(lines)} != {doc['lines']}")
        docs[doc["doc_id"]] = lines
    answerable = [q for q in dev["questions"] if q["answerable"]]
    ids = [q["id"] for q in dev["questions"]]
    if len(set(ids)) != len(ids):
        problems.append("질문 ID 중복")
    if len(answerable) != 8 or len(dev["questions"]) - len(answerable) != 2:
        problems.append(f"문항 구성 {len(answerable)}+{len(dev['questions']) - len(answerable)} != 8+2")
    for q in dev["questions"]:
        refs = q.get("evidence", []) + q.get("near_miss", [])
        if q["answerable"] and (not q.get("evidence") or not q.get("key_facts")):
            problems.append(f"{q['id']}: 근거 또는 핵심 사실 없음")
        if not q["answerable"] and (q.get("evidence") or not q.get("absence_reason")):
            problems.append(f"{q['id']}: 근거 없는 문항에 evidence가 있거나 부재 이유가 없음")
        for ref in refs:
            lines = docs.get(ref["doc_id"])
            if lines is None or not 1 <= ref["line"] <= len(lines):
                problems.append(f"{q['id']}: {ref['doc_id']}:{ref['line']} 행 없음")
                continue
            actual = lines[ref["line"] - 1]
            if actual != ref["excerpt"]:
                problems.append(f"{q['id']}: {ref['doc_id']}:{ref['line']} 원문 불일치")
            if ref["anchor"] not in actual:
                problems.append(f"{q['id']}: {ref['doc_id']}:{ref['line']}에 anchor '{ref['anchor']}' 없음")
    report = {"dev_sha256": sha256(dev_path),
              "documents": {d["doc_id"]: d["sha256"] for d in dev["documents"]},
              "questions": len(dev["questions"]), "answerable": len(answerable)}
    if require_lock:
        if not Path(lock_path).is_file():
            problems.append("dev.lock.json 없음 (lock 먼저 실행)")
        else:
            lock = json.loads(Path(lock_path).read_text(encoding="utf-8"))
            if lock["dev_sha256"] != report["dev_sha256"] or lock["documents"] != report["documents"]:
                problems.append("dev.lock.json 해시와 현재 파일이 다름")
    report["problems"] = problems
    return dev, report


def write_lock(dev_path=DEV, lock_path=LOCK):
    _, report = check(dev_path, lock_path, require_lock=False)
    if report["problems"]:
        raise SystemExit("검증 실패로 잠그지 않음: " + "; ".join(report["problems"]))
    lock = {"locked_at": datetime.now().isoformat(timespec="seconds"),
            "dev_path": "eval/dev.json", "dev_sha256": report["dev_sha256"],
            "documents": report["documents"],
            "note": "검색 실행 전에 고정한 정답표·문서 해시. 바뀌면 run이 거부된다."}
    Path(lock_path).write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return lock


def build_db(dev, db_path):
    """Register only the evaluation documents (never the answer key) into a fresh DB."""
    if Path(db_path).exists():
        raise SystemExit(f"{db_path}가 이미 있습니다. 새 경로를 지정하세요.")
    db = sqlite3.connect(db_path)
    try:
        for doc in dev["documents"]:
            result = evidence.register(db, doc["doc_id"], ROOT / doc["path"])
            assert result["version"] == doc["sha256"], result
        indexed = {d for (d,) in db.execute("SELECT DISTINCT doc_id FROM evidence")}
    finally:
        db.close()
    return sorted(indexed)


def _keys(hits):
    return [(h["doc_id"], h["line"], h["version"]) for h in hits]


def _run_one(fn):
    start = time.perf_counter()
    try:
        value, error = fn(), None
    except SearchFailure as failure:
        value, error = None, failure.to_dict()
    except Exception as exc:  # recorded per question, never counted as a hit or as no_match
        value, error = None, {"code": "UNCLASSIFIED", "message": f"{type(exc).__name__}: {exc}"}
    return value, error, round((time.perf_counter() - start) * 1000, 3)


def run(dev, encoder, db_path, encoder_info):
    versions = {d["doc_id"]: d["sha256"] for d in dev["documents"]}
    row_db = sqlite3.connect(db_path)
    row_db.row_factory = sqlite3.Row
    ro_db = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True, isolation_level=None)
    results = []
    try:
        for q in dev["questions"]:
            allowed = {(e["doc_id"], e["line"], versions[e["doc_id"]]) for e in q.get("evidence", [])}
            entry = {"id": q["id"], "question": q["question"], "answerable": q["answerable"]}
            hits_a, err_a, ms_a = _run_one(lambda: vector_search.search(row_db, encoder, q["question"]))
            out_b, err_b, ms_b = _run_one(lambda: hybrid_search(ro_db, encoder, q["question"]))
            top_b = out_b["citations"] if out_b else None
            for name, top, err, ms in (("A", hits_a, err_a, ms_a), ("B", top_b, err_b, ms_b)):
                record = {"ms": ms, "error": err,
                          "top5": [{k: h[k] for k in ("doc_id", "version", "line", "score", "excerpt")}
                                   | ({"ranks": h["ranks"], "raw": h["raw"]} if name == "B" else {})
                                   for h in top] if top is not None else None}
                if q["answerable"]:
                    record["hit"] = bool(top) and bool(allowed & set(_keys(top)))
                    record["hit_ranks"] = [i for i, k in enumerate(_keys(top or []), 1) if k in allowed]
                entry[name] = record
            if out_b:
                entry["B"]["record"] = {k: out_b[k] for k in ("trace_id", "params", "counts", "candidates", "fused")}
            results.append(entry)
    finally:
        row_db.close()
        ro_db.close()
    answerable = [r for r in results if r["answerable"]]
    summary = {m: {"hits": sum(r[m]["hit"] for r in answerable), "denominator": len(answerable),
                   "hit_at_5": f"{sum(r[m]['hit'] for r in answerable)}/{len(answerable)}",
                   "errors": sum(r[m]["error"] is not None for r in results),
                   "ms_total": round(sum(r[m]["ms"] for r in results), 3)} for m in ("A", "B")}
    changes = [{"id": r["id"], "A": r["A"]["hit"], "B": r["B"]["hit"]}
               for r in answerable if r["A"]["hit"] != r["B"]["hit"]]
    return {"encoder": encoder_info, "summary": summary, "changed_cases": changes,
            "unanswerable": [r for r in results if not r["answerable"]],
            "results": results}


def _gold_rank(order, allowed):
    return next((i for i, k in enumerate(order, 1) if k in allowed), None)


def _bc_keys(out, method):
    items = out["fused"] if method == "B" else out["ranked"]
    return [(h["doc_id"], h["line"], h["version"]) for h in items]


def _bc_citation_problems(out, evidence_rows, versions):
    """Every citation must be the evidence row byte for byte, at the locked document version."""
    problems = []
    for c in out["citations"]:
        row = evidence_rows.get((c["doc_id"], c["line"]))
        if row is None:
            problems.append({"doc_id": c["doc_id"], "line": c["line"], "problem": "evidence 행 없음"})
        elif c["version"] != row[0] or c["version"] != versions.get(c["doc_id"]):
            problems.append({"doc_id": c["doc_id"], "line": c["line"], "problem": "버전 불일치",
                             "cited": c["version"], "evidence": row[0]})
        elif c["excerpt"] != row[1]:
            problems.append({"doc_id": c["doc_id"], "line": c["line"], "problem": "원문 불일치"})
    return problems


BC_EVAL_LIMIT = 5  # evaluation limit: top5 record, citation prefix and hit@5 all use this
BC_TOP5_UNKNOWN = "top5 evidence 키 없음"
BC_TOP5_VERSION = "top5 버전 불일치"
BC_CITE_PREFIX = "인용·순위 접두 불일치(doc_id, line, version)"
BC_NO_MATCH_CITED = "no_match인데 인용 있음"


def _bc_round_problems(out, method, evidence_rows, versions, limit=BC_EVAL_LIMIT):
    """Per-round checks of one method's output, reported as problems and never raised.

    The ranked prefix (fused for B, ranked for C) up to `limit` must consist of known evidence rows at
    the locked version, and the citations must be exactly that prefix: same (doc_id, line, version)
    keys, same order, same count. A no_match round with no citations is normal."""
    problems = []
    prefix = _bc_keys(out, method)[:limit]
    for rank, (doc_id, line, version) in enumerate(prefix, 1):
        row = evidence_rows.get((doc_id, line))
        if row is None:
            problems.append({"doc_id": doc_id, "line": line, "version": version, "rank": rank,
                             "problem": BC_TOP5_UNKNOWN})
        elif version != row[0] or version != versions.get(doc_id):
            problems.append({"doc_id": doc_id, "line": line, "rank": rank, "problem": BC_TOP5_VERSION,
                             "ranked": version, "evidence": row[0], "locked": versions.get(doc_id)})
    cited = [(c["doc_id"], c["line"], c["version"]) for c in out["citations"]]
    if out["status"] == "no_match":
        if cited:
            problems.append({"problem": BC_NO_MATCH_CITED, "cited": [list(k) for k in cited]})
    elif cited != prefix:
        problems.append({"problem": BC_CITE_PREFIX, "limit": limit,
                         "cited_count": len(cited), "expected_count": len(prefix),
                         "cited": [list(k) for k in cited], "expected": [list(k) for k in prefix]})
    return problems


def _bc_excerpt(evidence_rows, h):
    row = evidence_rows.get((h["doc_id"], h["line"]))
    return row[1] if row is not None else None  # unknown key: diagnosed per round, not a KeyError here


# @feature F-E03 bc-compare-eval
def run_bc(dev, encoder, db_path, encoder_info, repeat=3):
    """B vs C on the same DB, questions and candidate settings, `repeat` rounds per question.

    Every round is recorded (status, error cause, time) and checked on (doc_id, line, version):
    C's candidate set equals B's in the same round, citations equal evidence rows, the ranked prefix
    up to BC_EVAL_LIMIT is known evidence and equals the citations in order and count (an empty
    no_match is normal), and each method's order is identical across rounds. Metrics come only from questions whose rounds all verified;
    summary.verdict is "ok" only when no round failed and nothing was unverifiable."""
    versions = {d["doc_id"]: d["sha256"] for d in dev["documents"]}
    ro_db = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True, isolation_level=None)
    results = []
    try:
        evidence_rows = {(d, l): (v, e) for d, l, v, e in
                         ro_db.execute("SELECT doc_id, line, version, excerpt FROM evidence")}
        for q in dev["questions"]:
            allowed = {(e["doc_id"], e["line"], versions[e["doc_id"]]) for e in q.get("evidence", [])}
            rounds, outs = [], {"B": [], "C": []}
            for i in range(repeat):  # alternate call order so neither side always runs second
                calls = [("B", lambda: hybrid_search(ro_db, encoder, q["question"])),
                         ("C", lambda: rerank_search(ro_db, encoder, q["question"]))]
                rnd = {"round": i + 1, "order": [], "problems": []}
                for method, fn in (calls if i % 2 == 0 else calls[::-1]):
                    out, err, ms = _run_one(fn)
                    rnd["order"].append(method)
                    rnd[method] = {"status": "error" if err else out["status"], "error": err, "ms": ms}
                    outs[method].append(out)
                    if err:
                        rnd["problems"].append({"method": method, "problem": "실행 실패", "code": err.get("code"),
                                                "message": err.get("message")})
                        continue
                    rnd[method]["keys"] = _bc_keys(out, method)
                    for prob in _bc_citation_problems(out, evidence_rows, versions):
                        rnd["problems"].append(dict(prob, method=method))
                    for prob in _bc_round_problems(out, method, evidence_rows, versions):
                        rnd["problems"].append(dict(prob, method=method))
                if rnd["B"]["error"] is None and rnd["C"]["error"] is None:
                    if sorted(rnd["B"]["keys"]) != sorted(rnd["C"]["keys"]):
                        b_set, c_set = set(rnd["B"]["keys"]), set(rnd["C"]["keys"])
                        rnd["problems"].append({"method": "C", "problem": "B/C 후보 불일치",
                                                "only_b": sorted(map(list, b_set - c_set))[:5],
                                                "only_c": sorted(map(list, c_set - b_set))[:5]})
                else:
                    rnd["problems"].append({"method": "B/C", "problem": "B/C 후보 일치 검증 불가(실패 회차)"})
                rnd["ok"] = not rnd["problems"]
                rounds.append(rnd)
            entry = {"id": q["id"], "question": q["question"], "answerable": q["answerable"], "rounds": rounds}
            problems = [dict(p, round=r["round"]) for r in rounds for p in r["problems"]]
            for method in ("B", "C"):
                ok_keys = [r[method]["keys"] for r in rounds if r[method]["error"] is None]
                failed = sum(r[method]["error"] is not None for r in rounds)
                if failed:
                    stable = None  # unverifiable: not every round produced an order
                    problems.append({"method": method, "problem": "순위 안정성 검증 불가(실패 회차)"})
                else:
                    stable = all(k == ok_keys[0] for k in ok_keys)
                    if not stable:
                        problems.append({"method": method, "problem": "회차 간 순위 불일치(doc_id, line, version)"})
                ms_ok = sorted(r[method]["ms"] for r in rounds if r[method]["error"] is None)
                rec = {"failed_rounds": failed, "stable": stable,
                       "ms_median": ms_ok[len(ms_ok) // 2] if ms_ok else None, "ms_all": [r[method]["ms"] for r in rounds]}
                first = next((o for o in outs[method] if o is not None), None)
                if first is not None:
                    items = first["fused"] if method == "B" else first["ranked"]
                    rec["candidates"] = len(items)
                    rec["top5"] = [{"doc_id": h["doc_id"], "line": h["line"], "version": h["version"],
                                    "b_rank": h["fused_rank"] if method == "B" else h["b_rank"],
                                    "c_rank": h.get("c_rank"), "c_score": h.get("c_score"),
                                    "excerpt": _bc_excerpt(evidence_rows, h)} for h in items[:BC_EVAL_LIMIT]]
                    if method == "C":
                        rec["ranked"] = first["ranked"]
                        rec["timing_ms"] = first["timing_ms"]
                entry[method] = rec
            entry["problems"] = problems
            entry["verified"] = not problems
            for method in ("B", "C"):
                rec = entry[method]
                if entry["verified"] and q["answerable"]:
                    rank = _gold_rank(rounds[0][method]["keys"], allowed)
                    rec.update(gold_rank=rank, hit1=rank == 1, hit5=bool(rank and rank <= BC_EVAL_LIMIT))
                else:
                    rec.update(gold_rank=None, hit1=None, hit5=None)
            results.append(entry)
    finally:
        ro_db.close()
    answerable = [r for r in results if r["answerable"]]
    verified = [r for r in answerable if r["verified"]]
    summary = {}
    for m in ("B", "C"):
        summary[m] = {"hit_at_1": f"{sum(r[m]['hit1'] for r in verified)}/{len(answerable)}",
                      "hit_at_5": f"{sum(r[m]['hit5'] for r in verified)}/{len(answerable)}",
                      "failed_runs": sum(r[m]["failed_rounds"] for r in results),
                      "runs": repeat * len(results),
                      "ms_median_sum": round(sum(r[m]["ms_median"] or 0 for r in results), 3)}
    affected = [r["id"] for r in results if not r["verified"]]
    summary.update({
        "failed_runs": summary["B"]["failed_runs"] + summary["C"]["failed_runs"],
        "affected_questions": len(affected), "affected_ids": affected,
        "hit_denominator_note": f"분자는 모든 회차가 검증된 답변 가능 문항({len(verified)}/{len(answerable)})만 센다",
        "C_invariants": all(not any(p["problem"] in ("B/C 후보 불일치", "원문 불일치", "버전 불일치", "evidence 행 없음",
                                                     BC_TOP5_UNKNOWN, BC_TOP5_VERSION, BC_CITE_PREFIX,
                                                     BC_NO_MATCH_CITED)
                                    for p in r["problems"]) for r in results),
        "stable_ranks": all(r[m]["stable"] is True for r in results for m in ("B", "C")),
        "verdict": "ok" if not affected else "failed"})
    moves = [{"id": r["id"], "B": r["B"]["gold_rank"], "C": r["C"]["gold_rank"]}
             for r in verified if r["B"]["gold_rank"] != r["C"]["gold_rank"]]
    unanswerable = [{"id": r["id"], "question": r["question"], "verified": r["verified"],
                     "B_top5": [(h["doc_id"], h["line"]) for h in r["B"].get("top5", [])],
                     "C_top5": [(h["doc_id"], h["line"]) for h in r["C"].get("top5", [])]}
                    for r in results if not r["answerable"]]
    return {"encoder": encoder_info, "repeat": repeat, "summary": summary, "gold_rank_moves": moves,
            "unanswerable": unanswerable, "results": results}


# Requirement examples for the answer stage (fixed before any answer-stage run; not part of dev.json).
EXAMPLES = [
    {"id": "X1", "question": "새 판은 며칠 안에 등록해야 하나요?", "expect": "answered",
     "allowed": [["firm-policy", 4]], "answer_contains": "3영업일 이내"},
    {"id": "X2", "question": "지침 제3조에 따르면 새 판은 언제까지 등록해야 하나요?", "expect": "answered",
     "allowed": [["firm-policy", 4]], "articles_only": ["3"]},
    {"id": "X3", "question": "반출한 원본은 언제까지 반납해야 하나요?", "expect": "no_evidence"},
]


def _judge(expect, allowed, out, err, answer_contains=None, articles_only=None):
    if err is not None:
        return "error"
    cited = {(c["doc_id"], c["line"]) for c in out["citations"]}
    if articles_only and any(c["article"] not in articles_only for c in out["citations"]):
        return "wrong_article"
    if expect == "no_evidence":
        return "correct_refusal" if out["status"] == "no_evidence" and out["answer"] == NO_EVIDENCE \
            and not out["citations"] else "answered_without_evidence"
    if out["status"] == "no_evidence":
        return "false_refusal"
    if not cited or not cited <= allowed:
        return "wrong_citation"
    if answer_contains and answer_contains not in out["answer"]:
        return "missing_fact"
    return "correct"


def run_answers(dev, encoder, db_path, encoder_info):
    versions = {d["doc_id"]: d["sha256"] for d in dev["documents"]}
    items = [{"id": q["id"], "question": q["question"],
              "expect": "answered" if q["answerable"] else "no_evidence",
              "allowed": [[e["doc_id"], e["line"]] for e in q.get("evidence", [])]} for q in dev["questions"]]
    ro_db = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True, isolation_level=None)
    results = []
    try:
        for item in items + EXAMPLES:
            out, err, ms = _run_one(lambda: answer_question(ro_db, encoder, item["question"]))
            allowed = {tuple(a) for a in item.get("allowed", [])}
            verdict = _judge(item["expect"], allowed, out, err, item.get("answer_contains"),
                             item.get("articles_only"))
            if out and any(c["version"] != versions[c["doc_id"]] for c in out["citations"]):
                verdict = "wrong_version"
            results.append({"id": item["id"], "question": item["question"], "expect": item["expect"],
                            "verdict": verdict, "ms": ms, "error": err, "output": out})
    finally:
        ro_db.close()
    dev_ids = {q["id"] for q in dev["questions"]}
    answerable = [r for r in results if r["id"] in dev_ids and r["expect"] == "answered"]
    unanswerable = [r for r in results if r["id"] in dev_ids and r["expect"] == "no_evidence"]
    summary = {"answerable_correct": f"{sum(r['verdict'] == 'correct' for r in answerable)}/{len(answerable)}",
               "unanswerable_refused": f"{sum(r['verdict'] == 'correct_refusal' for r in unanswerable)}/{len(unanswerable)}",
               "examples": {r["id"]: r["verdict"] for r in results if r["id"] not in dev_ids},
               "errors": sum(r["error"] is not None for r in results),
               "ms_total": round(sum(r["ms"] for r in results), 3)}
    return {"encoder": encoder_info, "summary": summary, "results": results}


def main(argv=None):
    parser = argparse.ArgumentParser(description="consili 개발 평가 (A/B, B/C, 답변, 10문항)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    sub.add_parser("lock")
    r = sub.add_parser("run")
    r.add_argument("--model-dir", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True, help="결과·DB를 저장할 새 폴더")
    r.add_argument("--model-revision", default=None, help="기록용 모델 리비전(커밋 SHA)")
    a = sub.add_parser("answer")
    a.add_argument("--model-dir", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True, help="결과·DB를 저장할 새 폴더")
    a.add_argument("--model-revision", default=None, help="기록용 모델 리비전(커밋 SHA)")
    bc = sub.add_parser("compare-bc", help="같은 DB·질문·후보 설정으로 B와 C(재순위) 비교")
    bc.add_argument("--model-dir", type=Path, required=True)
    bc.add_argument("--out", type=Path, required=True, help="결과·DB를 저장할 새 폴더")
    bc.add_argument("--model-revision", default=None, help="기록용 모델 리비전(커밋 SHA)")
    bc.add_argument("--repeat", type=int, default=3, help="질문별 반복 횟수(시간은 중앙값)")
    args = parser.parse_args(argv)
    if args.command == "compare-bc" and args.repeat < 1:
        parser.error("repeat은 1 이상이어야 합니다.")
    if args.command == "lock":
        emit_json(write_lock(), indent=2)
        return 0
    dev, report = check()
    if args.command == "check" or report["problems"]:
        emit_json(report, indent=2)
        return 1 if report["problems"] else 0
    args.out.mkdir(parents=True, exist_ok=False)
    indexed = build_db(dev, args.out / "dev.db")
    load_start = time.perf_counter()
    try:
        encoder = load_encoder(args.model_dir)
    except SearchFailure as failure:
        emit_json({"status": "error", "error": failure.to_dict()})
        return failure.exit_code
    load_ms = round((time.perf_counter() - load_start) * 1000, 3)
    warm_start = time.perf_counter()  # one untimed-for-scoring encode so A's first query does not pay warm-up
    encoder.encode(["query: 예열"], normalize_embeddings=True)
    warmup_ms = round((time.perf_counter() - warm_start) * 1000, 3)
    info = {"kind": "real", "model_dir": str(args.model_dir.resolve()),
            "model_revision": args.model_revision, "load_ms": load_ms, "warmup_ms": warmup_ms,
            "python": sys.version.split()[0], "platform": platform.platform(),
            "sqlite": sqlite3.sqlite_version}
    if args.command == "compare-bc":
        name = "bc_results.json"
        out = run_bc(dev, encoder, args.out / "dev.db", info, repeat=args.repeat)
        out["check"] = report
        out["indexed_doc_ids"] = indexed
        (args.out / name).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        emit_json(out["summary"])
        if out["summary"]["verdict"] != "ok":  # results are kept; the run is not a pass
            emit_text(f"[FAIL] feature=F-E03 bc-compare-eval step=verify\n"
                      f"cause : BC_EVAL_UNVERIFIED — 실패 실행 {out['summary']['failed_runs']}회, "
                      f"영향 문항 {out['summary']['affected_questions']}개 {out['summary']['affected_ids']}\n"
                      f"action: 중단 — {args.out / name}의 results[].rounds[].problems 확인 후 원인 수정·재실행. "
                      f"이 결과의 Hit 수치는 비교 근거로 쓰지 않는다\n"
                      f"where : {args.out / name}", sys.stderr)
            return 6
        return 0
    else:
        runner, name = (run_answers, "answer_results.json") if args.command == "answer" else (run, "dev_results.json")
        out = runner(dev, encoder, args.out / "dev.db", info)
    out["check"] = report
    out["indexed_doc_ids"] = indexed
    (args.out / name).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    emit_json(out["summary"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
