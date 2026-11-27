"""compare-bc repeat evaluation (F-E03): every round is checked; failures are counted and exit non-zero.

Regression for two counterexamples found by reading run_bc v1 (fake encoder, dev documents):
1. a failure in a later round (C round 2) was hidden: errors 0, invariants true, exit 0;
2. a later round with the same (doc_id, line) but another version and a tampered citation excerpt
   passed as stable with invariants true.
"""

import contextlib
import io
import json
import sys
from unittest import mock

from helpers import ROOT, FakeEncoder, TempDirCase

sys.path.insert(0, str(ROOT / "eval"))
import dev_eval  # noqa: E402

REAL_C = dev_eval.rerank_search


def nth_call(n, action):
    """Wrap rerank_search so that call number n (1-based, counted over the whole run) is altered."""
    calls = {"n": 0}

    def wrapper(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == n:
            return action(*args, **kwargs)
        return REAL_C(*args, **kwargs)
    return wrapper


def fail(*args, **kwargs):
    raise RuntimeError("synthetic failure in a later round")


def drift(*args, **kwargs):
    out = REAL_C(*args, **kwargs)
    out["ranked"][0]["version"] = "drifted"
    out["citations"][0]["excerpt"] = "변조된 원문"
    return out


def drop_candidate(*args, **kwargs):
    out = REAL_C(*args, **kwargs)
    out["ranked"] = out["ranked"][:-1]
    return out


class CompareBcTest(TempDirCase):
    def setUp(self):
        super().setUp()
        self.dev, report = dev_eval.check()
        self.assertEqual(report["problems"], [])
        self.db = self.tmp / "dev.db"
        dev_eval.build_db(self.dev, self.db)

    def run_bc(self, wrapper=None, repeat=3):
        patch = mock.patch.object(dev_eval, "rerank_search", wrapper) if wrapper else contextlib.nullcontext()
        with patch:
            return dev_eval.run_bc(self.dev, FakeEncoder(), self.db, {"kind": "fake"}, repeat=repeat)

    def test_normal_three_rounds_verify(self):
        out = self.run_bc()
        s = out["summary"]
        self.assertEqual((s["verdict"], s["failed_runs"], s["affected_questions"]), ("ok", 0, 0))
        self.assertTrue(s["stable_ranks"] and s["C_invariants"])
        self.assertEqual((s["B"]["runs"], s["C"]["runs"]), (30, 30))
        for r in out["results"]:
            self.assertEqual(len(r["rounds"]), 3)
            self.assertTrue(all(rnd["ok"] for rnd in r["rounds"]))
            self.assertEqual([rnd["order"] for rnd in r["rounds"]], [["B", "C"], ["C", "B"], ["B", "C"]])
            self.assertTrue(all(len(k) == 3 for k in r["rounds"][0]["C"]["keys"]))  # (doc_id, line, version)
        self.assertTrue(s["B"]["hit_at_5"].endswith("/8"))

    def test_counterexample_1_later_round_failure_is_counted(self):
        out = self.run_bc(nth_call(2, fail))  # C call 2 = D01 round 2
        s = out["summary"]
        self.assertEqual((s["verdict"], s["failed_runs"], s["C"]["failed_runs"], s["B"]["failed_runs"]),
                         ("failed", 1, 1, 0))
        self.assertEqual((s["affected_questions"], s["affected_ids"]), (1, ["D01"]))
        d01 = out["results"][0]
        self.assertFalse(d01["verified"])
        rnd = d01["rounds"][1]
        self.assertEqual((rnd["C"]["status"], rnd["C"]["error"]["code"]), ("error", "UNCLASSIFIED"))
        self.assertIn("synthetic failure in a later round", rnd["C"]["error"]["message"])
        self.assertIsNone(d01["C"]["stable"])
        self.assertIsNone(d01["C"]["hit1"])  # unverified question is not counted as a hit or a miss
        self.assertFalse(s["stable_ranks"])

    def test_counterexample_2_version_drift_and_excerpt_are_detected(self):
        out = self.run_bc(nth_call(3, drift))  # C call 3 = D01 round 3
        s = out["summary"]
        self.assertEqual((s["verdict"], s["failed_runs"], s["affected_ids"]), ("failed", 0, ["D01"]))
        self.assertFalse(s["C_invariants"])
        self.assertFalse(s["stable_ranks"])
        problems = {p["problem"] for p in out["results"][0]["problems"]}
        self.assertTrue({"B/C 후보 불일치", "원문 불일치", "회차 간 순위 불일치(doc_id, line, version)"} <= problems,
                        problems)
        self.assertEqual(out["results"][0]["problems"][0]["round"], 3)

    def test_later_round_candidate_drop_is_detected(self):
        out = self.run_bc(nth_call(6, drop_candidate))  # C call 6 = D02 round 3
        self.assertEqual(out["summary"]["affected_ids"], ["D02"])
        self.assertIn("B/C 후보 불일치", {p["problem"] for p in out["results"][1]["problems"]})

    def run_main(self, wrapper=None):
        out_dir = self.tmp / "out"
        model = self.tmp / "model"
        model.mkdir(exist_ok=True)
        stdout, stderr = io.StringIO(), io.StringIO()
        patches = [mock.patch.object(dev_eval, "load_encoder", lambda path: FakeEncoder())]
        if wrapper:
            patches.append(mock.patch.object(dev_eval, "rerank_search", wrapper))
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            stack.enter_context(contextlib.redirect_stdout(stdout))
            stack.enter_context(contextlib.redirect_stderr(stderr))
            code = dev_eval.main(["compare-bc", "--model-dir", str(model), "--out", str(out_dir), "--repeat", "3"])
        return code, out_dir / "bc_results.json", json.loads(stdout.getvalue()), stderr.getvalue()

    def test_cli_failed_round_keeps_json_and_exits_nonzero(self):
        code, path, summary, err = self.run_main(nth_call(2, fail))
        self.assertEqual(code, 6)
        self.assertTrue(path.is_file())
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(saved["summary"], summary)
        self.assertEqual((summary["failed_runs"], summary["affected_questions"]), (1, 1))
        self.assertIn("[FAIL] feature=F-E03 bc-compare-eval step=verify", err)
        self.assertIn("cause : BC_EVAL_UNVERIFIED", err)

    def test_cli_normal_exits_zero(self):
        code, path, summary, err = self.run_main()
        self.assertEqual((code, summary["verdict"], err), (0, "ok", ""))
        self.assertTrue(path.is_file())

    def test_cli_bad_repeat_before_model_load(self):
        loads = []
        with mock.patch.object(dev_eval, "load_encoder", lambda p: loads.append(p)), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            dev_eval.main(["compare-bc", "--model-dir", str(self.tmp), "--out", str(self.tmp / "o"), "--repeat", "0"])
        self.assertEqual((ctx.exception.code, loads), (2, []))
        self.assertFalse((self.tmp / "o").exists())
