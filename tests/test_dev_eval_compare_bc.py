"""compare-bc (run_bc / main) regression tests with scripted B and C outputs.

  python -m unittest tests.test_dev_eval_compare_bc     (or: python -m pytest tests/test_dev_eval_compare_bc.py)

No model, network or real search: hybrid_search / rerank_search / load_encoder / check / build_db are
patched on the loaded module. src modules that cannot be imported are replaced by minimal stubs.
"""

import importlib
import importlib.util
import json
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class _StubFailure(Exception):
    exit_code = 3

    def to_dict(self):
        return {"code": "STUB", "message": str(self)}


_STUBS = {
    "evidence": {"register": lambda *a, **k: None},
    "vector_search": {"search": lambda *a, **k: []},
    "answer": {"NO_EVIDENCE": "근거 없음", "answer_question": lambda *a, **k: None},
    "cli_output": {"emit_json": lambda *a, **k: None, "emit_text": lambda *a, **k: None},
    "hybrid_search": {"hybrid_search": lambda *a, **k: None, "load_encoder": lambda *a, **k: None},
    "rerank_search": {"rerank_search": lambda *a, **k: None},
    "search_errors": {"SearchFailure": _StubFailure},
}
for _name, _attrs in _STUBS.items():
    try:
        importlib.import_module(_name)
    except Exception:  # missing module or missing heavy dependency: stub it
        _mod = types.ModuleType(_name)
        _mod.__dict__.update(_attrs)
        sys.modules[_name] = _mod

_spec = importlib.util.spec_from_file_location("dev_eval_under_test", ROOT / "eval" / "dev_eval.py")
dev_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dev_eval)

V = "v1"
EVIDENCE = {("d1", n): f"line {n}" for n in range(1, 9)}
DEV = {
    "documents": [{"doc_id": "d1", "sha256": V, "path": "unused"}],
    "questions": [
        {"id": "Q1", "question": "q1", "answerable": True, "evidence": [{"doc_id": "d1", "line": 1}]},
        {"id": "Q2", "question": "q2", "answerable": False},
    ],
}


def k(line, doc="d1", ver=V):
    return (doc, line, ver)


def _cites(keys):
    return [{"doc_id": d, "line": l, "version": v, "excerpt": EVIDENCE.get((d, l), "?")} for d, l, v in keys]


def b_out(keys, cited=None, status="ok"):
    return {"status": status,
            "fused": [{"doc_id": d, "line": l, "version": v, "fused_rank": i} for i, (d, l, v) in enumerate(keys, 1)],
            "citations": _cites(keys[:5] if cited is None else cited)}


def c_out(keys, cited=None, status="ok"):
    return {"status": status,
            "ranked": [{"doc_id": d, "line": l, "version": v, "b_rank": i, "c_rank": i, "c_score": 1.0 / i}
                       for i, (d, l, v) in enumerate(keys, 1)],
            "citations": _cites(keys[:5] if cited is None else cited),
            "timing_ms": {"total": 0.0}}


GOOD_Q1 = [k(n) for n in range(1, 7)]  # 6 candidates, gold at rank 1
GOOD_Q2 = [k(7), k(8)]                 # unanswerable: candidates exist, normal empty no_match


def good_b(question, rnd):
    return b_out(GOOD_Q1) if question == "q1" else b_out(GOOD_Q2, cited=[], status="no_match")


def good_c(question, rnd):
    return c_out(GOOD_Q1) if question == "q1" else c_out(GOOD_Q2, cited=[], status="no_match")


class Scripted:
    """fn(question, round_number) -> output; one call per question per round for each method."""

    def __init__(self, fn):
        self.fn, self.calls = fn, {}

    def __call__(self, db, encoder, question):
        n = self.calls[question] = self.calls.get(question, 0) + 1
        return self.fn(question, n)


class FakeEncoder:
    def encode(self, texts, normalize_embeddings=True):
        return [[0.0] for _ in texts]


def make_db(path):
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE evidence (doc_id TEXT, line INTEGER, version TEXT, excerpt TEXT)")
    db.executemany("INSERT INTO evidence VALUES (?, ?, ?, ?)",
                   [(d, l, V, e) for (d, l), e in EVIDENCE.items()])
    db.commit()
    db.close()


def problems_of(entry, rnd, method, name):
    return [p for p in entry["rounds"][rnd - 1]["problems"] if p.get("method") == method and p["problem"] == name]


class CompareBCTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.db_path = self.tmp / "dev.db"
        make_db(self.db_path)

    def tearDown(self):
        self._tmp.cleanup()

    def run_bc(self, b_fn, c_fn, repeat=3):
        with mock.patch.object(dev_eval, "hybrid_search", Scripted(b_fn)), \
                mock.patch.object(dev_eval, "rerank_search", Scripted(c_fn)):
            out = dev_eval.run_bc(DEV, FakeEncoder(), self.db_path, {"kind": "test"}, repeat=repeat)
        return out, {r["id"]: r for r in out["results"]}

    # --- baseline ---------------------------------------------------------------------------------

    def test_healthy_run_and_normal_empty_no_match_pass(self):
        out, res = self.run_bc(good_b, good_c)
        self.assertEqual(out["summary"]["verdict"], "ok", res)
        self.assertTrue(out["summary"]["C_invariants"])
        self.assertTrue(all(r["ok"] for e in res.values() for r in e["rounds"]))
        self.assertTrue(res["Q2"]["verified"])  # no_match + empty citations with candidates: normal
        self.assertEqual(res["Q2"]["rounds"][0]["C"]["status"], "no_match")
        self.assertTrue(res["Q1"]["B"]["hit5"] and res["Q1"]["C"]["hit1"])
        self.assertEqual(len(res["Q1"]["B"]["top5"]), dev_eval.BC_EVAL_LIMIT)

    def test_prefix_shorter_than_limit_is_ok(self):
        keys = [k(1), k(2), k(3)]
        out, res = self.run_bc(lambda q, r: b_out(keys) if q == "q1" else good_b(q, r),
                               lambda q, r: c_out(keys) if q == "q1" else good_c(q, r))
        self.assertEqual(out["summary"]["verdict"], "ok", res["Q1"]["problems"])

    def test_completely_empty_no_match_is_ok(self):
        out, res = self.run_bc(lambda q, r: good_b(q, r) if q == "q1" else b_out([], cited=[], status="no_match"),
                               lambda q, r: good_c(q, r) if q == "q1" else c_out([], cited=[], status="no_match"))
        self.assertEqual(out["summary"]["verdict"], "ok", res["Q2"]["problems"])

    # --- defect 1: unknown top5 evidence key ------------------------------------------------------

    def test_unknown_top5_key_diagnosed_every_round_without_keyerror(self):
        keys = [k(1), k(99), k(2), k(3)]  # ("d1", 99) is not an evidence row
        out, res = self.run_bc(lambda q, r: b_out(keys) if q == "q1" else good_b(q, r),
                               lambda q, r: c_out(keys) if q == "q1" else good_c(q, r))
        q1 = res["Q1"]
        for rnd in (1, 2, 3):
            for method in ("B", "C"):
                found = problems_of(q1, rnd, method, dev_eval.BC_TOP5_UNKNOWN)
                self.assertEqual(len(found), 1, (rnd, method, q1["rounds"][rnd - 1]["problems"]))
                self.assertEqual((found[0]["doc_id"], found[0]["line"], found[0]["rank"]), ("d1", 99, 2))
            self.assertFalse(q1["rounds"][rnd - 1]["ok"])
        self.assertIsNone(q1["B"]["top5"][1]["excerpt"])
        self.assertEqual(q1["B"]["top5"][0]["excerpt"], "line 1")
        self.assertFalse(q1["verified"])
        self.assertIsNone(q1["B"]["hit5"])
        self.assertEqual(out["summary"]["verdict"], "failed")
        self.assertFalse(out["summary"]["C_invariants"])
        self.assertTrue(res["Q2"]["verified"])
        json.dumps(out, ensure_ascii=False)  # result must stay serialisable

    def test_unknown_key_only_in_one_round_is_reported_for_that_round(self):
        def c_fn(q, r):
            if q == "q1" and r == 2:
                return c_out([k(1), k(2), k(99)])
            return good_c(q, r)

        def b_fn(q, r):
            if q == "q1" and r == 2:
                return b_out([k(1), k(2), k(99)])
            return good_b(q, r)

        out, res = self.run_bc(b_fn, c_fn)
        q1 = res["Q1"]
        self.assertEqual(problems_of(q1, 1, "C", dev_eval.BC_TOP5_UNKNOWN), [])
        self.assertEqual(len(problems_of(q1, 2, "C", dev_eval.BC_TOP5_UNKNOWN)), 1)
        self.assertEqual(problems_of(q1, 3, "C", dev_eval.BC_TOP5_UNKNOWN), [])
        self.assertEqual(out["summary"]["verdict"], "failed")

    def test_top5_version_mismatch_diagnosed(self):
        keys = [k(1), k(2, ver="v0"), k(3)]
        out, res = self.run_bc(lambda q, r: b_out(keys) if q == "q1" else good_b(q, r),
                               lambda q, r: c_out(keys) if q == "q1" else good_c(q, r))
        for rnd in (1, 2, 3):
            found = problems_of(res["Q1"], rnd, "B", dev_eval.BC_TOP5_VERSION)
            self.assertEqual(len(found), 1)
            self.assertEqual((found[0]["ranked"], found[0]["evidence"]), ("v0", V))
        self.assertEqual(out["summary"]["verdict"], "failed")

    def test_unknown_key_main_emits_json_summary_and_exits_6(self):
        keys = [k(1), k(99), k(2)]
        emitted, texts = [], []

        def fake_build_db(dev, db_path):
            make_db(db_path)
            return ["d1"]

        out_dir = self.tmp / "out"
        with mock.patch.object(dev_eval, "check", lambda: (DEV, {"problems": []})), \
                mock.patch.object(dev_eval, "build_db", fake_build_db), \
                mock.patch.object(dev_eval, "load_encoder", lambda model_dir: FakeEncoder()), \
                mock.patch.object(dev_eval, "hybrid_search",
                                  Scripted(lambda q, r: b_out(keys) if q == "q1" else good_b(q, r))), \
                mock.patch.object(dev_eval, "rerank_search",
                                  Scripted(lambda q, r: c_out(keys) if q == "q1" else good_c(q, r))), \
                mock.patch.object(dev_eval, "emit_json", lambda obj, **kw: emitted.append(obj)), \
                mock.patch.object(dev_eval, "emit_text", lambda text, *a, **kw: texts.append(text)):
            code = dev_eval.main(["compare-bc", "--model-dir", str(self.tmp), "--out", str(out_dir)])
        self.assertEqual(code, 6)
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0]["verdict"], "failed")
        self.assertIn("Q1", emitted[0]["affected_ids"])
        json.dumps(emitted[0], ensure_ascii=False)
        saved = json.loads((out_dir / "bc_results.json").read_text(encoding="utf-8"))
        q1 = next(r for r in saved["results"] if r["id"] == "Q1")
        self.assertTrue(any(p["problem"] == dev_eval.BC_TOP5_UNKNOWN for p in q1["problems"]))
        self.assertTrue(texts and "BC_EVAL_UNVERIFIED" in texts[0])

    # --- defect 2: ordered citation keys vs ranked prefix up to limit 5 ---------------------------

    def test_citation_order_mismatch_flagged_every_round(self):
        def b_fn(q, r):
            return b_out(GOOD_Q1, cited=GOOD_Q1[:5][::-1]) if q == "q1" else good_b(q, r)

        out, res = self.run_bc(b_fn, good_c)
        for rnd in (1, 2, 3):
            found = problems_of(res["Q1"], rnd, "B", dev_eval.BC_CITE_PREFIX)
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["cited_count"], found[0]["expected_count"])  # same set, wrong order
            self.assertEqual(problems_of(res["Q1"], rnd, "C", dev_eval.BC_CITE_PREFIX), [])
        self.assertEqual(out["summary"]["verdict"], "failed")

    def test_citation_count_short_and_over_limit_flagged(self):
        def b_fn(q, r):
            return b_out(GOOD_Q1, cited=GOOD_Q1[:3]) if q == "q1" else good_b(q, r)

        def c_fn(q, r):
            return c_out(GOOD_Q1, cited=GOOD_Q1[:6]) if q == "q1" else good_c(q, r)

        out, res = self.run_bc(b_fn, c_fn)
        for rnd in (1, 2, 3):
            (b,) = problems_of(res["Q1"], rnd, "B", dev_eval.BC_CITE_PREFIX)
            (c,) = problems_of(res["Q1"], rnd, "C", dev_eval.BC_CITE_PREFIX)
            self.assertEqual((b["cited_count"], b["expected_count"]), (3, 5))
            self.assertEqual((c["cited_count"], c["expected_count"]), (6, 5))
        self.assertEqual(out["summary"]["verdict"], "failed")

    def test_citation_version_differs_from_ranked_key_flagged(self):
        # Same (doc_id, line) as the prefix but a different version in the citation key.
        def c_fn(q, r):
            return c_out(GOOD_Q1, cited=[k(1, ver="v0")] + GOOD_Q1[1:5]) if q == "q1" else good_c(q, r)

        out, res = self.run_bc(good_b, c_fn)
        self.assertEqual(len(problems_of(res["Q1"], 1, "C", dev_eval.BC_CITE_PREFIX)), 1)
        self.assertEqual(out["summary"]["verdict"], "failed")

    def test_single_bad_round_is_isolated(self):
        def c_fn(q, r):
            if q == "q1" and r == 2:
                return c_out(GOOD_Q1, cited=[GOOD_Q1[1], GOOD_Q1[0]] + GOOD_Q1[2:5])
            return good_c(q, r)

        out, res = self.run_bc(good_b, c_fn)
        q1 = res["Q1"]
        self.assertTrue(q1["rounds"][0]["ok"])
        self.assertFalse(q1["rounds"][1]["ok"])
        self.assertTrue(q1["rounds"][2]["ok"])
        self.assertEqual(len(problems_of(q1, 2, "C", dev_eval.BC_CITE_PREFIX)), 1)
        self.assertEqual(out["summary"]["affected_ids"], ["Q1"])

    def test_no_match_with_citations_flagged(self):
        def b_fn(q, r):
            return b_out(GOOD_Q2, cited=GOOD_Q2[:1], status="no_match") if q == "q2" else good_b(q, r)

        out, res = self.run_bc(b_fn, good_c)
        for rnd in (1, 2, 3):
            self.assertEqual(len(problems_of(res["Q2"], rnd, "B", dev_eval.BC_NO_MATCH_CITED)), 1)
        self.assertEqual(out["summary"]["verdict"], "failed")


if __name__ == "__main__":
    unittest.main()
