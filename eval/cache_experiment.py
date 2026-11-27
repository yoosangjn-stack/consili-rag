"""Answer cache experiment (F-F01): dev questions D01-D05 x (first miss, repeat hit, miss after a
document version change) = 15 runs. Raw records go to <out>/cache_results.json; exit 6 if any run
differs from its expectation. Uses only the development set; eval/test.json is never opened.
"""

import argparse
import json
import platform
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

import answer  # noqa: E402
import dev_eval  # noqa: E402
import evidence  # noqa: E402
from answer_cache import AnswerCache, cached_answer, model_version  # noqa: E402
from cli_output import emit_json, emit_text  # noqa: E402
from hybrid_search import load_encoder, open_readonly  # noqa: E402

IDS = ("D01", "D02", "D03", "D04", "D05")
CHANGED_DOC = "firm-policy"
APPENDED_LINE = "부칙 이 판은 캐시 버전 변경 실험을 위한 가상 개정판이다."
EXIT_UNVERIFIED = 6


def run(dev, encoder, out, *, user_scope, model, settings):
    questions = {q["id"]: q for q in dev["questions"]}
    db_path, records, problems = out / "eval.db", [], []
    dev_eval.build_db(dev, db_path)
    cache = AnswerCache(out / "cache.db")
    ro = open_readonly(db_path)
    search = {k: settings[k] for k in ("candidate_limit", "limit", "rrf_k", "weights")}

    def phase(name, expected_hit):
        for qid in IDS:
            t0 = time.perf_counter()
            result, meta = cached_answer(ro, encoder, cache, questions[qid]["question"], user_scope=user_scope,
                                         model=model, pool=settings["pool"], **search)
            records.append({"seq": len(records) + 1, "phase": name, "id": qid,
                            "question": questions[qid]["question"], "expected_hit": expected_hit,
                            "hit": meta["hit"], "stored": meta["stored"], "key": meta["key"],
                            "ms": round((time.perf_counter() - t0) * 1000, 3), "status": result["status"],
                            "answer": result["answer"],
                            "citations": [{k: c[k] for k in ("doc_id", "line", "version")}
                                          for c in result["citations"]]})
    try:
        phase("first", False)
        phase("repeat", True)
        policy = next(d for d in dev["documents"] if d["doc_id"] == CHANGED_DOC)
        changed = out / "firm_records_policy.changed.txt"
        changed.write_bytes((ROOT / policy["path"]).read_bytes() + (APPENDED_LINE + "\n").encode("utf-8"))
        w = sqlite3.connect(db_path)
        try:
            new_version = evidence.register(w, CHANGED_DOC, changed)["version"]
        finally:
            w.close()
        phase("after_version_change", False)
    finally:
        ro.close()
        cache.close()
    change = {"doc_id": CHANGED_DOC, "old_version": policy["sha256"], "new_version": new_version,
              "appended_line": APPENDED_LINE, "changed_file": changed.name}
    by = {(r["phase"], r["id"]): r for r in records}
    for r in records:
        if r["hit"] != r["expected_hit"]:
            problems.append({"seq": r["seq"], "problem": "적중 여부가 기대와 다름"})
        if not r["hit"] and not r["stored"]:
            problems.append({"seq": r["seq"], "problem": "미적중 결과가 저장되지 않음"})
    for qid in IDS:
        first, rep, after = by[("first", qid)], by[("repeat", qid)], by[("after_version_change", qid)]
        if (rep["key"], rep["answer"], rep["citations"]) != (first["key"], first["answer"], first["citations"]):
            problems.append({"id": qid, "problem": "재요청 적중 결과가 최초 결과와 다름"})
        if after["key"] == first["key"]:
            problems.append({"id": qid, "problem": "버전 변경 후 키가 같음"})
        stale = [c for c in after["citations"] if c["doc_id"] == CHANGED_DOC and c["version"] != new_version]
        if stale:
            problems.append({"id": qid, "problem": "버전 변경 후 이전 버전 인용", "citations": stale})
    ms = {p: sorted(r["ms"] for r in records if r["phase"] == p) for p in ("first", "repeat", "after_version_change")}
    summary = {"runs": len(records), "hits": sum(r["hit"] for r in records),
               "misses": sum(not r["hit"] for r in records),
               "median_ms": {p: v[len(v) // 2] for p, v in ms.items()},
               "verdict": "ok" if not problems and len(records) == 15 else "failed", "problems": problems}
    return {"version_change": change, "runs": records, "summary": summary}


def main(argv=None):
    p = argparse.ArgumentParser(description="정확 일치 캐시 실험 (개발 D01~D05, 15회)")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="새 폴더 (이미 있으면 거부)")
    p.add_argument("--user-scope", default="firm-demo/user-1")
    args = p.parse_args(argv)
    if args.out.exists():
        p.error(f"{args.out}가 이미 있습니다. 새 경로를 지정하세요.")
    dev, report = dev_eval.check()
    if report["problems"]:
        p.error(f"개발셋 잠금 검증 실패: {report['problems']}")
    lock = json.loads((ROOT / "eval" / "settings.lock.json").read_text(encoding="utf-8"))
    settings, m = lock["settings"], lock["model"]
    if settings["coverage_min"] != answer.COVERAGE_MIN:
        p.error("answer.COVERAGE_MIN이 settings.lock.json과 다릅니다.")
    model = model_version(m["name"], m["revision"], m["files"])
    t0 = time.perf_counter()
    encoder = load_encoder(args.model_dir)
    load_ms = round((time.perf_counter() - t0) * 1000, 3)
    args.out.mkdir(parents=True)
    body = run(dev, encoder, args.out, user_scope=args.user_scope, model=model, settings=settings)
    doc = {"schema": "consili-cache-experiment/v1", "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "environment": {"python": platform.python_version(), "platform": platform.platform(),
                           "model_dir": str(args.model_dir), "model_version": model, "model_load_ms": load_ms},
           "user_scope": args.user_scope, "settings": settings, "ids": list(IDS),
           "note": "ms는 캐시 키 계산(문서·색인 버전 읽기) 포함 요청 1회 시간. 모델 로드는 제외(model_load_ms).",
           **body}
    path = args.out / "cache_results.json"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    emit_json({"out": str(path), **body["summary"]})
    if body["summary"]["verdict"] != "ok":
        emit_text(f"[FAIL] feature=F-F01 answer-cache step=verify\ncause : CACHE_EVAL_UNVERIFIED — "
                  f"기대와 다른 실행 {len(body['summary']['problems'])}건\naction: 중단 — {path}의 problems를 확인한다\n"
                  f"where : {path}", sys.stderr)
        return EXIT_UNVERIFIED
    return 0


if __name__ == "__main__":
    sys.exit(main())
