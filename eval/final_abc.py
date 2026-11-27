"""Final A/B/C runner (F-G01, v2). Each method's candidates go, in that method's order, through the same
answer.fetch_candidates() + answer.compose_answer(). No answer cache.

Recorded per question x method, written to records.jsonl (flushed and fsynced) as soon as it finishes:
candidates, what the answer step received, citation, time, error, and three separate judgements:
  search   evidence hit in the top 1 / top 5 candidates
  citation the cited line is an allowed evidence line
  answer   the answer text states the expected quantities (correct / incorrect / review = 사후 검수)
Errors stay in every denominator.

  substitute  any non-sealed question set (development / substitute questions)
  final       the sealed final set, ONCE. Before the ledger is claimed: seal hashes, frozen manifest and
              runtime wiring, model file hashes, model load and warm-up, output path and DB checks.
              The ledger path is fixed by the seal hash (<ledger root>/<seal sha256>.jsonl) and is
              created exclusively right before the first final question; it is never removed.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import answer  # noqa: E402
import evidence  # noqa: E402
from cli_output import emit_json, emit_text  # noqa: E402
from hybrid_search import hybrid_search, load_encoder, open_readonly  # noqa: E402
from lexical_search import index_status  # noqa: E402
from rerank_search import E5CosineScorer, rerank_search  # noqa: E402
from search_errors import SearchFailure  # noqa: E402
from vector_search import rank_vectors  # noqa: E402

FEATURE = "F-G01 final-abc-eval"
SCHEMA = "consili-final-abc/v2"
SEALED = "test.json"
METHODS = ("A", "B", "C")
HIT_K = 5
EXIT_ERRORS, EXIT_VERIFY, EXIT_ALREADY_RUN = 6, 7, 9
FINAL_COUNTS = {"direct": 10, "variant": 7, "no_evidence": 3}
LEDGER_ROOT = Path.home() / "consili-final-ledgers"
WARMUP = "query: 예열 질의"
QTY = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(영업일|개월|시간|년|일|주|분|회|명|건|%)")


class RunnerError(Exception):
    def __init__(self, code, message, exit_code=EXIT_VERIFY, problems=None):
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.exit_code, self.problems = code, message, exit_code, problems or []


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


# ---------- frozen manifest, runtime and model checks (eval/frozen_eval.py) ----------

def import_frozen():
    mod = sys.modules.get("frozen_eval")
    if mod is None:
        spec = importlib.util.spec_from_file_location("frozen_eval", ROOT / "eval" / "frozen_eval.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["frozen_eval"] = mod
        spec.loader.exec_module(mod)
    return mod


def frozen_checks():
    """Manifest (strict, hashed) and runtime wiring. Returns (settings, manifest, provenance)."""
    fe = import_frozen()
    try:
        manifest, manifest_sha, canonical_sha = fe.load_manifest()
        runtime = fe.verify_runtime(fe.import_dev_eval(), manifest)
    except fe.FrozenError as e:
        raise RunnerError(e.code, e.message, problems=getattr(e, "problems", None)) from None
    s = manifest["settings"]
    settings = {k: s[k] for k in ("candidate_limit", "limit", "rrf_k", "weights", "pool", "scorer")}
    prov = {"manifest_sha256": manifest_sha, "manifest_canonical_sha256": canonical_sha,
            "runtime": runtime, "final_abc_sha256": sha256(Path(__file__).resolve())}
    return settings, manifest, prov


def verify_model_files(model_dir, manifest):
    fe = import_frozen()
    try:
        info = fe.verify_model(model_dir, manifest)
    except fe.FrozenError as e:
        raise RunnerError(e.code, e.message, problems=getattr(e, "problems", None)) from None
    return {k: v for k, v in info.items() if not k.startswith("_")}


# ---------- set loading and DB ----------

def load_set(path, base):
    """Question set in the dev.json schema; document paths are relative to base. Hashes are checked."""
    qset = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = [f"{d['doc_id']}: sha256 불일치" for d in qset["documents"]
                if sha256(Path(base) / d["path"]) != d["sha256"]]
    ids = [q["id"] for q in qset["questions"]]
    if len(ids) != len(set(ids)):
        problems.append("중복 문항 ID")
    if problems:
        raise RunnerError("SET_HASH_MISMATCH", "; ".join(problems))
    return qset


def build_db(qset, base, db_path):
    if Path(db_path).exists():
        raise RunnerError("OUT_EXISTS", f"{db_path}가 이미 있습니다.")
    db = sqlite3.connect(db_path)
    try:
        for d in qset["documents"]:
            if evidence.register(db, d["doc_id"], Path(base) / d["path"])["version"] != d["sha256"]:
                raise RunnerError("SET_HASH_MISMATCH", f"{d['doc_id']} 등록 버전 불일치")
    finally:
        db.close()


def verify_db(qset, db_path):
    """Read-only reopen: index consistent, exactly the set's documents at the set's versions."""
    db = open_readonly(db_path)
    try:
        db.execute("BEGIN")
        status = index_status(db)
        docs = dict(db.execute("SELECT doc_id, version FROM evidence GROUP BY doc_id, version").fetchall())
        db.execute("ROLLBACK")
    finally:
        db.close()
    expected = {d["doc_id"]: d["sha256"] for d in qset["documents"]}
    problems = [] if status["consistent"] else ["색인 불일치"]
    if docs != expected:
        problems.append(f"DB 문서·버전 {sorted(docs.items())} != 문항 세트 {sorted(expected.items())}")
    if problems:
        raise RunnerError("DB_VERIFY_FAILED", "; ".join(problems))
    return {"documents": docs, "index_consistent": True, "evidence_lines": status["evidence_lines"]}


# ---------- the three candidate lists ----------

def _evidence_rows(db):
    if db.in_transaction:
        raise RuntimeError("검색 연결에 열린 트랜잭션이 있습니다.")
    db.execute("BEGIN")
    try:
        return [{"doc_id": d, "version": v, "line": n, "excerpt": e} for d, v, n, e in
                db.execute("SELECT doc_id, version, line, excerpt FROM evidence ORDER BY doc_id, line")]
    finally:
        if db.in_transaction:
            db.execute("ROLLBACK")


# @feature F-G01 final-abc-eval
def candidates_a(db, encoder, question, settings, scorer=None):
    """A: vector cosine over all evidence, top candidate_limit (top 5 = vector_search.search)."""
    rows = _evidence_rows(db)
    if not rows:
        return []
    try:
        ranked = rank_vectors(rows, encoder, question)
    except Exception as exc:
        raise SearchFailure("MODEL_ENCODE_FAILED", f"{type(exc).__name__}: {exc}", feature=FEATURE,
                            step="a_vector_encode") from exc
    return [{"doc_id": r["doc_id"], "version": r["version"], "line": r["line"], "method_rank": i,
             "score": s} for i, (s, r) in enumerate(ranked[:settings["candidate_limit"]], 1)]


def _search(settings):
    return {k: settings[k] for k in ("candidate_limit", "limit", "rrf_k", "weights")}


# @feature F-G01 final-abc-eval
def candidates_b(db, encoder, question, settings, scorer=None):
    """B: all RRF-fused candidates in fused order."""
    out = hybrid_search(db, encoder, question, **_search(settings))
    return [{"doc_id": f["doc_id"], "version": f["version"], "line": f["line"], "method_rank": f["fused_rank"],
             "score": f["score"]} for f in out["fused"]]


# @feature F-G01 final-abc-eval
def candidates_c(db, encoder, question, settings, scorer=None):
    """C: B's fused candidates re-ordered by the scorer (all of them, c_rank order)."""
    out = rerank_search(db, encoder, question, scorer=scorer or E5CosineScorer(encoder), **_search(settings))
    return [{"doc_id": r["doc_id"], "version": r["version"], "line": r["line"], "method_rank": r["c_rank"],
             "score": r["c_score"], "b_rank": r["b_rank"]} for r in out["ranked"]]


CANDIDATES = {"A": candidates_a, "B": candidates_b, "C": candidates_c}


def answer_from(db, question, cands, pool):
    """Common answer step. 'fused_rank' given to compose_answer is the method's own rank."""
    fetched = answer.fetch_candidates(db, [dict(c, fused_rank=c["method_rank"]) for c in cands])
    return fetched, answer.compose_answer(question, fetched, pool)


# ---------- judgements ----------

def quantities(text):
    return {(n, u) for n, u in QTY.findall(text or "")}


def expected_text(q):
    return q.get("answer") or " ".join(q.get("key_facts", []))


# @feature F-G01 final-abc-eval
def judge_answer(q, rec):
    """Answer accuracy, independent of the citation. -> (verdict, reason).
    verdict: correct | incorrect | review (자동 판정 불가, 사후 검수 대상)."""
    if rec["error"] is not None:
        return "incorrect", "실행 오류"
    if not q["answerable"]:
        return ("correct", "근거 없음으로 거절") if rec["status"] == "no_evidence" else ("incorrect", "근거 없는 문항에 답변")
    if rec["status"] != "answered":
        return "incorrect", "답변 가능 문항을 거절"
    want = quantities(expected_text(q))
    if not want:
        return "review", "정답에 수량 표현이 없어 자동 판정하지 않음"
    got = quantities(rec["answer"])
    missing = sorted(want - got)
    units = {u for _, u in want}
    conflicting = sorted(x for x in got - want if x[1] in units)
    if missing or conflicting:
        return "incorrect", (f"정답 수량 {sorted(want)}, 답변 수량 {sorted(got)}"
                             f"{' (누락 ' + str(missing) + ')' if missing else ''}"
                             f"{' (상충 ' + str(conflicting) + ')' if conflicting else ''}")
    return "correct", f"정답 수량 {sorted(want)}이 답변에 있고 상충 수량 없음"


def _err(exc):
    if isinstance(exc, SearchFailure):
        return {"code": exc.code, "step": exc.step, "message": exc.message}
    return {"code": "UNCLASSIFIED", "step": None, "message": f"{type(exc).__name__}: {exc}"}


def _key(c):
    return (c["doc_id"], c["line"], c["version"])


def run_one(db, encoder, q, method, settings, allowed, scorer=None):
    rec = {"id": q["id"], "method": method, "candidates": None, "answer_input": None, "status": "error",
           "answer": None, "citations": [], "ms": {}, "error": None}
    t0, stage = time.perf_counter(), "search"
    try:
        cands = CANDIDATES[method](db, encoder, q["question"], settings, scorer)
        rec["ms"]["search"] = round((time.perf_counter() - t0) * 1000, 3)
        rec["candidates"] = cands
        stage, t1 = "answer", time.perf_counter()
        fetched, result = answer_from(db, q["question"], cands, settings["pool"])
        rec["ms"]["answer"] = round((time.perf_counter() - t1) * 1000, 3)
        considered = len(fetched) if result["checks"].get("pool") == "all" else min(settings["pool"], len(fetched))
        rec["answer_input"] = {"count": len(fetched), "considered": considered,
                               "keys": [[c["doc_id"], c["line"], c["version"]] for c in fetched]}
        rec.update(status=result["status"], answer=result["answer"],
                   citations=[{k: c[k] for k in ("doc_id", "line", "version", "fused_rank", "excerpt")}
                              for c in result["citations"]])
    except Exception as exc:  # recorded and kept in the denominator
        rec["error"] = dict(_err(exc), stage=stage)
    rec["ms"]["total"] = round((time.perf_counter() - t0) * 1000, 3)
    if q["answerable"]:
        top = [_key(c) for c in (rec["candidates"] or [])[:HIT_K]]
        rec["search"] = {"hit_ranks": [i for i, k in enumerate(top, 1) if k in allowed],
                         "hit1": bool(top) and top[0] in allowed}
        rec["search"]["hit5"] = bool(rec["search"]["hit_ranks"])
        rec["citation_hit"] = rec["status"] == "answered" and any(_key(c) in allowed for c in rec["citations"])
    verdict, reason = judge_answer(q, rec)
    rec["answer_judgement"] = {"verdict": verdict, "reason": reason, "expected": expected_text(q) or None}
    return rec


class RecordSink:
    """records.jsonl: one line per question x method, flushed and fsynced immediately."""

    def __init__(self, path):
        self.path = Path(path)
        self.f = open(self.path, "x", encoding="utf-8")

    def write(self, obj):
        self.f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.f.flush()
        os.fsync(self.f.fileno())

    def close(self):
        self.f.close()


# @feature F-G01 final-abc-eval
def run_set(qset, encoder, db_path, settings, *, scorer=None, sink=None):
    versions = {d["doc_id"]: d["sha256"] for d in qset["documents"]}
    db = open_readonly(db_path)
    results = []
    try:
        for q in qset["questions"]:
            allowed = {(e["doc_id"], e["line"], versions[e["doc_id"]]) for e in q.get("evidence", [])}
            entry = {"id": q["id"], "category": q.get("category"), "answerable": q["answerable"],
                     "order": list(METHODS)}
            for m in METHODS:
                entry[m] = run_one(db, encoder, q, m, settings, allowed, scorer)
                if sink:
                    sink.write(entry[m])
            results.append(entry)
    finally:
        db.close()
    return {"summary": summarize(results), "results": results}


def summarize(results):
    ans = [r for r in results if r["answerable"]]
    una = [r for r in results if not r["answerable"]]
    out = {"questions": len(results), "answerable": len(ans), "no_evidence": len(una)}
    for m in METHODS:
        verdicts = [r[m]["answer_judgement"]["verdict"] for r in ans]
        out[m] = {"search_hit_at_1": f"{sum(r[m]['search']['hit1'] for r in ans)}/{len(ans)}",
                  "search_hit_at_5": f"{sum(r[m]['search']['hit5'] for r in ans)}/{len(ans)}",
                  "citation_hit": f"{sum(r[m]['citation_hit'] for r in ans)}/{len(ans)}",
                  "answer_correct": f"{verdicts.count('correct')}/{len(ans)}",
                  "answer_incorrect": f"{verdicts.count('incorrect')}/{len(ans)}",
                  "answer_review": f"{verdicts.count('review')}/{len(ans)}",
                  "review_ids": [r["id"] for r in ans if r[m]["answer_judgement"]["verdict"] == "review"],
                  "refusal_correct": f"{sum(r[m]['answer_judgement']['verdict'] == 'correct' for r in una)}/{len(una)}",
                  "errors": sum(r[m]["error"] is not None for r in results),
                  "error_ids": [r["id"] for r in results if r[m]["error"] is not None],
                  "ms_total": round(sum(r[m]["ms"]["total"] for r in results), 3)}
    out["runs"] = len(results) * len(METHODS)
    out["errors"] = sum(out[m]["errors"] for m in METHODS)
    return out


# ---------- final-set guard ----------

def verify_seal(sealed_dir, seal_sha):
    """Hash-only checks; the question file is not parsed until every hash matches."""
    sealed_dir = Path(sealed_dir)
    seal_path, test_path = sealed_dir / "eval" / "test.seal.json", sealed_dir / "eval" / SEALED
    if not re.fullmatch(r"[0-9a-f]{64}", seal_sha):
        raise RunnerError("SEAL_MISMATCH", "--seal-sha256이 64자리 소문자 16진수가 아닙니다.")
    if sha256(seal_path) != seal_sha:
        raise RunnerError("SEAL_MISMATCH", "test.seal.json 해시가 지정한 봉인 해시와 다릅니다.")
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    problems = []
    if seal.get("executed") is not False or seal.get("runs"):
        problems.append("봉인표가 이미 실행된 것으로 기록됨")
    if sha256(test_path) != seal["test_json"]["sha256"]:
        problems.append("test.json 해시 불일치")
    problems += [f"{c['path']} 해시 불일치" for c in seal["final_corpus"]
                 if sha256(sealed_dir / c["path"]) != c["sha256"]]
    if problems:
        raise RunnerError("SEAL_MISMATCH", "; ".join(problems))
    return seal


def ledger_path(seal_sha, root=None):
    return Path(root or LEDGER_ROOT) / f"{seal_sha}.jsonl"


def refuse_if_ledger(path):
    if Path(path).exists():
        raise RunnerError("FINAL_ALREADY_RUN", f"이 봉인 해시의 실행 원장이 이미 있습니다: {path}. 최종 실행은 한 번만 한다.",
                          EXIT_ALREADY_RUN)


def claim_ledger(path, record):
    """Exclusive create; the one allowed final run is spent from here on, whatever happens next."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise RunnerError("FINAL_ALREADY_RUN", f"실행 원장이 이미 있습니다: {path}", EXIT_ALREADY_RUN) from None
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def append_ledger(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def check_out_path(out, forbidden):
    out = Path(out).resolve()
    if out.exists():
        raise RunnerError("OUT_EXISTS", f"{out}가 이미 있습니다. 새 경로를 지정하세요.")
    for name, p in forbidden.items():
        if p is not None and out.is_relative_to(Path(p).resolve()):
            raise RunnerError("OUT_FORBIDDEN", f"--out은 {name} 안에 둘 수 없습니다.")
    return out


# ---------- CLI ----------

def build_parser():
    p = argparse.ArgumentParser(description="최종 A/B/C 실행기 (공통 답변 단계, 캐시 없음)")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("substitute", help="봉인되지 않은 대체·개발 문항 실행")
    s.add_argument("--questions", type=Path, required=True)
    f = sub.add_parser("final", help="봉인된 최종 20문항 1회 실행 (검수·승인 후에만)")
    f.add_argument("--sealed-dir", type=Path, required=True)
    f.add_argument("--seal-sha256", required=True)
    f.add_argument("--approval", required=True, help="승인 근거(승인자·일시·문서)")
    for x in (s, f):
        x.add_argument("--model-dir", type=Path, required=True)
        x.add_argument("--out", type=Path, required=True, help="새 폴더")
    return p


def _fail(e, command, where):
    emit_json({"status": "error", "command": command,
               "error": {"code": e.code, "message": e.message, "problems": e.problems}})
    emit_text(f"[FAIL] feature={FEATURE} step={command}\ncause : {e.code} — {e.message}\n"
              f"action: 중단 — 입력·봉인·모델·출력 경로를 확인한다. 봉인 파일을 고치거나 원장을 지우지 않는다\n"
              f"where : {where}", sys.stderr)
    return e.exit_code


def main(argv=None, encoder_factory=None, scorer=None, ledger_root=None, model_verifier=None):
    """ledger_root / model_verifier exist only for tests with substitute data (not CLI options)."""
    args = build_parser().parse_args(argv)
    started, phases = _now(), {}
    verify = model_verifier or verify_model_files
    ledger = None
    try:
        # 1. inputs, seal, ledger absence
        if args.command == "final":
            if not args.approval.strip():
                raise RunnerError("APPROVAL_MISSING", "승인 근거가 비어 있습니다.")
            seal = verify_seal(args.sealed_dir, args.seal_sha256)
            ledger = ledger_path(args.seal_sha256, ledger_root)
            refuse_if_ledger(ledger)
            base, qpath = args.sealed_dir, args.sealed_dir / "eval" / SEALED
        else:
            if args.questions.name == SEALED:
                raise RunnerError("SEALED_REFUSED", "substitute는 봉인된 test.json을 받지 않습니다.")
            seal, base, qpath = None, ROOT, args.questions
        out = check_out_path(args.out, {"모델 폴더": args.model_dir,
                                        "봉인 폴더": args.sealed_dir if seal else None})
        # 2. frozen manifest and runtime, question set
        settings, manifest, prov = frozen_checks()
        qset = load_set(qpath, base)
        if seal:
            counts = {}
            for q in qset["questions"]:
                counts[q.get("category")] = counts.get(q.get("category"), 0) + 1
            if counts != FINAL_COUNTS:
                raise RunnerError("SET_SHAPE", f"범주 수가 봉인과 다릅니다: {counts}")
        # 3. model files, load, warm-up
        t = time.perf_counter()
        model_info = verify(args.model_dir, manifest)
        phases["model_verify_ms"] = round((time.perf_counter() - t) * 1000, 3)
        t = time.perf_counter()
        try:
            encoder = load_encoder(args.model_dir, encoder_factory)
            phases["model_load_ms"] = round((time.perf_counter() - t) * 1000, 3)
            t = time.perf_counter()
            warm = encoder.encode([WARMUP, "passage: 예열 문장"], normalize_embeddings=True)
            if len(warm) != 2:
                raise RuntimeError("예열 결과 개수 오류")
        except SearchFailure as e:
            raise RunnerError(e.code, e.message, 4) from None
        except Exception as e:
            raise RunnerError("WARMUP_FAILED", f"{type(e).__name__}: {e}", 4) from None
        phases["warmup_ms"] = round((time.perf_counter() - t) * 1000, 3)
        # 4. output path and DB
        out.mkdir(parents=True)
        build_db(qset, base, out / "final_abc.db")
        db_info = verify_db(qset, out / "final_abc.db")
        sink = RecordSink(out / "records.jsonl")
        meta = {"schema": SCHEMA, "command": args.command, "started_at": started,
                "cache": "disabled (answer_cache is not imported)",
                "answer_step": "answer.fetch_candidates + compose_answer",
                "environment": {"python": platform.python_version(), "platform": platform.platform()},
                "model": {"dir": str(args.model_dir), "revision": manifest["model"]["revision"], "verified": model_info},
                "provenance": prov, "phases": phases, "settings": settings, "db": db_info,
                "set": {"path": str(qpath), "sha256": sha256(qpath), "documents": qset["documents"]},
                "seal": seal and {"seal_sha256": args.seal_sha256, "ledger": str(ledger), "approval": args.approval},
                "scorer": getattr(scorer, "name", None) or settings["scorer"]}
        (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        # 5. every check passed: claim the one final run right before the first question
        if seal:
            claim_ledger(ledger, {"event": "claimed", "at": _now(), "seal_sha256": args.seal_sha256,
                                  "approval": args.approval, "out": str(out), "records": str(out / "records.jsonl")})
    except RunnerError as e:
        return _fail(e, args.command, args.out)
    except SearchFailure as e:
        emit_json({"status": "error", "command": args.command, "error": e.to_dict()})
        emit_text(e.fail_lines("-", str(args.out)), sys.stderr)
        return e.exit_code
    try:
        body = run_set(qset, encoder, out / "final_abc.db", settings, scorer=scorer, sink=sink)
    finally:
        sink.close()
    doc = dict(meta, finished_at=_now(), **body)
    path = out / "abc_results.json"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if seal:
        append_ledger(ledger, {"event": "completed", "at": _now(), "results_sha256": sha256(path),
                               "records_sha256": sha256(out / "records.jsonl"), "errors": body["summary"]["errors"]})
    emit_json({"out": str(path), **body["summary"]})
    if body["summary"]["errors"]:
        emit_text(f"[FAIL] feature={FEATURE} step=run\ncause : ABC_RUN_ERRORS — 오류 {body['summary']['errors']}건"
                  f"(분모에 포함)\naction: 결과를 보존하고 오류 원문을 확인한다. 재실행으로 덮어쓰지 않는다\n"
                  f"where : {path}", sys.stderr)
        return EXIT_ERRORS
    return 0


if __name__ == "__main__":
    sys.exit(main())
