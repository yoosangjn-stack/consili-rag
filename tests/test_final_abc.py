"""Final A/B/C runner (F-G01 v2) with substitute questions and a fake encoder (no real model, no sealed set).

Substitute document and vectors put a different line first per method: A (vector) -> X,
B (BM25+vector RRF) -> Y, C (scorer favouring Z) -> Z. Checks: the shared answer step receives each
method's order; search hit / citation hit / answer accuracy are separate; errors stay in denominators;
no cache; the ledger (fixed per seal hash) is claimed only after every check, right before the first
question; records survive a kill and a second run is refused.
"""

import contextlib
import hashlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from unittest import mock

from helpers import ROOT, FakeEncoder, TempDirCase

sys.path.insert(0, str(ROOT / "eval"))
import final_abc  # noqa: E402

import answer  # noqa: E402

DOC = "\n".join([
    "대체 문항 시험용 가상 문서 (실재 법인·사건과 무관)",
    "제1조(사본 보관) 계약서 사본은 금고에 넣어 둔다.",          # X: vector match only
    "제2조(반납) 열람한 기록은 당일 반납한다.",                  # Y: lexical + strong vector
    "제3조(열람 기록) 열람 기록은 삼 년간 남긴다.",              # Z: lexical + weak vector
    "제4조(출입) 서고 출입증은 총무팀이 발급한다.",
    "제5조(복사) 복사 신청서는 팀장이 결재한다.",
]) + "\n"
QUESTION = "열람한 기록은 언제 반납하나요?"
LINE = {"X": 2, "Y": 3, "Z": 4}
FAKE_MODEL = {"verified": "substitute stub (가짜 모델, 해시 대조 생략)"}


def stub_verifier(calls=None):
    def verify(model_dir, manifest):
        if calls is not None:
            calls.append("model_verify")
        return FAKE_MODEL
    return verify


def vectors(question=QUESTION):
    lines = DOC.splitlines()
    v = {"query: " + question: [1, 0, 0, 0, 0, 0, 0, 0],
         "passage: " + lines[1]: [1, 0, 0, 0, 0, 0, 0, 0],
         "passage: " + lines[2]: [0.9, 0.43, 0, 0, 0, 0, 0, 0],
         "passage: " + lines[3]: [0.3, 0, 0.95, 0, 0, 0, 0, 0]}
    for i, line in enumerate(lines[4:], 3):
        v["passage: " + line] = [-1] + [0] * (i - 1) + [1] + [0] * (7 - i)
    v["passage: " + lines[0]] = [-1, 0, 0, 0, 0, 0, 0, 1]
    return v


class FavourZ:
    name = "favour-z"

    def __init__(self, fail_on=None):
        self.fail_on, self.calls = fail_on, 0

    def score(self, question, texts):
        self.calls += 1
        if self.fail_on == self.calls:
            raise RuntimeError("synthetic scorer failure")
        return [1.0 if "열람 기록은 삼 년" in t else 0.0 for t in texts]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_set(base, text, doc_name="sub.txt"):
    base.mkdir(parents=True, exist_ok=True)
    doc = base / doc_name
    doc.write_text(text, encoding="utf-8")
    return doc


class FinalAbcTest(TempDirCase):
    def setUp(self):
        super().setUp()
        self.base = self.tmp / "set"
        self.doc = make_set(self.base / "docs", DOC)
        self.settings, _, _ = final_abc.frozen_checks()

    def qset(self, questions):
        return {"schema": "substitute", "documents": [{"doc_id": "sub", "path": "docs/sub.txt",
                                                       "sha256": sha(self.doc)}], "questions": questions}

    def questions(self):
        ev = lambda k: [{"doc_id": "sub", "line": LINE[k]}]  # noqa: E731
        return [{"id": "S01", "category": "variant", "question": QUESTION, "answerable": True, "evidence": ev("Y"),
                 "answer": "당일 반납한다"},
                {"id": "S02", "category": "direct", "question": QUESTION, "answerable": True, "evidence": ev("X")},
                {"id": "S03", "category": "no_evidence", "question": QUESTION, "answerable": False}]

    def run_set(self, questions=None, scorer=None, qset=None, base=None, enc=None):
        qset = qset or self.qset(questions or self.questions())
        db = self.tmp / f"abc{time.perf_counter_ns()}.db"
        final_abc.build_db(qset, base or self.base, db)
        return final_abc.run_set(qset, enc or FakeEncoder(vectors()), db, self.settings, scorer=scorer or FavourZ())

    # ---- answer step receives each method's order ----
    def test_top1_differs_and_answer_step_receives_each_order(self):
        seen = []
        real = answer.compose_answer

        def spy(question, candidates, pool=5):
            seen.append([c["line"] for c in candidates])
            return real(question, candidates, pool)
        with mock.patch.object(answer, "compose_answer", spy):
            r = self.run_set(self.questions()[:1])["results"][0]
        self.assertEqual({m: r[m]["candidates"][0]["line"] for m in "ABC"}, {"A": 2, "B": 3, "C": 4})
        self.assertEqual([s[0] for s in seen], [2, 3, 4])
        for m, received in zip("ABC", seen, strict=True):
            self.assertEqual(received, [c["line"] for c in r[m]["candidates"]], m)
            self.assertEqual([k[1] for k in r[m]["answer_input"]["keys"]], received)
        self.assertEqual([r[m]["search"]["hit1"] for m in "ABC"], [False, True, False])

    def test_b_path_equals_answer_question(self):
        qset = self.qset(self.questions()[:1])
        dbp = self.tmp / "abc.db"
        final_abc.build_db(qset, self.base, dbp)
        b = final_abc.run_set(qset, FakeEncoder(vectors()), dbp, self.settings, scorer=FavourZ())["results"][0]["B"]
        db = final_abc.open_readonly(dbp)
        try:
            ref = answer.answer_question(db, FakeEncoder(vectors()), QUESTION, pool=self.settings["pool"],
                                         **final_abc._search(self.settings))
        finally:
            db.close()
        self.assertEqual((b["status"], b["answer"]), (ref["status"], ref["answer"]))
        self.assertEqual(b["citations"], [{k: c[k] for k in ("doc_id", "line", "version", "fused_rank", "excerpt")}
                                          for c in ref["citations"]])

    # ---- ① separate judgements ----
    def test_evidence_3_days_answer_30_days(self):
        """Search finds the 3일 evidence (hit) but the answer cites the 30일 line: answer is wrong."""
        text = "\n".join(["기한 시험용 가상 문서 (실재 법인·사건과 무관)",
                          "제1조(반납) 열람한 기록은 30일 이내에 반납한다.",
                          "제2조(반납) 열람한 기록은 3일 이내에 반납한다.",
                          "제3조(출입) 서고 출입증은 총무팀이 발급한다."]) + "\n"
        base = self.tmp / "days"
        doc = make_set(base, text, "days.txt")
        q = "열람한 기록은 며칠 이내에 반납하나요?"
        lines = text.splitlines()
        vec = {"query: " + q: [1, 0, 0, 0, 0, 0, 0, 0], "passage: " + lines[1]: [1, 0, 0, 0, 0, 0, 0, 0],
               "passage: " + lines[2]: [0.8, 0.6, 0, 0, 0, 0, 0, 0], "passage: " + lines[3]: [-1, 0, 1, 0, 0, 0, 0, 0],
               "passage: " + lines[0]: [-1, 0, 0, 1, 0, 0, 0, 0]}
        qset = {"documents": [{"doc_id": "days", "path": "days.txt", "sha256": sha(doc)}],
                "questions": [{"id": "S30", "question": q, "answerable": True, "answer": "3일 이내",
                               "evidence": [{"doc_id": "days", "line": 3}]}]}
        a = self.run_set(qset=qset, base=base, enc=FakeEncoder(vec))["results"][0]["A"]
        self.assertEqual(a["status"], "answered")
        self.assertIn("30일", a["answer"])
        self.assertTrue(a["search"]["hit5"])                      # evidence hit: true
        self.assertFalse(a["citation_hit"])
        self.assertEqual(a["answer_judgement"]["verdict"], "incorrect")  # answer: false
        self.assertIn("('30', '일')", a["answer_judgement"]["reason"])

    def test_citation_hit_but_answer_text_wrong(self):
        """Even with the right citation, an answer stating 30일 for a 3일 rule is judged incorrect."""
        real = answer.compose_answer

        def wrong_text(question, candidates, pool=5):
            out = real(question, candidates, pool)
            if out["status"] == "answered":
                out = dict(out, answer="열람한 기록은 30일 이내에 반납한다.")
            return out
        q = dict(self.questions()[0], answer="3일 이내")
        with mock.patch.object(answer, "compose_answer", wrong_text):
            r = self.run_set([q])["results"][0]
        b = r["B"]
        self.assertTrue(b["search"]["hit1"] and b["citation_hit"])
        self.assertEqual(b["answer_judgement"]["verdict"], "incorrect")

    def test_judge_answer_rules(self):
        q = {"answerable": True, "answer": "3영업일 이내에 등록"}
        rec = lambda **kw: dict({"error": None, "status": "answered", "answer": ""}, **kw)  # noqa: E731
        cases = [(rec(answer="3영업일 이내에 새 판을 등록한다."), "correct"),
                 (rec(answer="30영업일 이내"), "incorrect"), (rec(answer="13영업일"), "incorrect"),
                 (rec(answer="3영업일 또는 5영업일"), "incorrect"), (rec(answer="3 영업일 이내"), "correct"),
                 (rec(status="no_evidence"), "incorrect"), (rec(error={"code": "X"}, status="error"), "incorrect")]
        for r, want in cases:
            with self.subTest(r=r):
                self.assertEqual(final_abc.judge_answer(q, r)[0], want)
        self.assertEqual(final_abc.judge_answer({"answerable": True, "key_facts": ["삭제하지 않는다"]},
                                                rec(answer="삭제하지 않고"))[0], "review")
        self.assertEqual(final_abc.judge_answer({"answerable": False}, rec(status="no_evidence"))[0], "correct")
        self.assertEqual(final_abc.judge_answer({"answerable": False}, rec())[0], "incorrect")

    def test_summary_separates_and_keeps_errors_in_denominator(self):
        out = self.run_set(scorer=FavourZ(fail_on=2))  # C fails on S02
        s = out["summary"]
        self.assertEqual((s["C"]["errors"], s["C"]["error_ids"], s["errors"], s["runs"]), (1, ["S02"], 1, 9))
        for key in ("search_hit_at_1", "search_hit_at_5", "citation_hit", "answer_correct", "answer_incorrect",
                    "answer_review"):
            self.assertTrue(s["C"][key].endswith("/2"), (key, s["C"][key]))
        self.assertTrue(s["C"]["refusal_correct"].endswith("/1"))
        c = out["results"][1]["C"]
        self.assertEqual((c["status"], c["error"]["code"], c["search"]["hit5"], c["citation_hit"],
                          c["answer_judgement"]["verdict"]), ("error", "RERANK_FAILED", False, False, "incorrect"))
        # S01 ("당일") and S02 (no expected answer) have no numeric quantity -> post-run review
        self.assertEqual(s["A"]["review_ids"], ["S01", "S02"])

    def test_cache_is_not_used(self):
        self.assertNotIn("answer_cache", vars(final_abc))
        import answer_cache
        with mock.patch.object(answer_cache, "cached_answer", side_effect=AssertionError("cache used")), \
                mock.patch.object(answer_cache.AnswerCache, "__init__", side_effect=AssertionError("cache used")):
            self.assertEqual(self.run_set()["summary"]["errors"], 0)

    # ---- CLI ----
    def cli(self, *argv, scorer=None, enc=None, verifier=None, ledger_root=None):
        o, e = io.StringIO(), io.StringIO()
        (self.tmp / "model").mkdir(exist_ok=True)
        with contextlib.redirect_stdout(o), contextlib.redirect_stderr(e):
            code = final_abc.main([*argv, "--model-dir", str(self.tmp / "model")],
                                  encoder_factory=lambda p: enc or FakeEncoder(vectors()), scorer=scorer or FavourZ(),
                                  ledger_root=ledger_root or self.tmp / "ledgers",
                                  model_verifier=verifier or stub_verifier())
        return code, json.loads(o.getvalue()), e.getvalue()

    def test_cli_substitute_failure_exit6_keeps_json_and_records(self):
        qpath = self.tmp / "sub_questions.json"
        q = self.qset(self.questions())
        q["documents"][0]["path"] = str(self.doc)
        qpath.write_text(json.dumps(q, ensure_ascii=False), encoding="utf-8")
        code, summary, err = self.cli("substitute", "--questions", str(qpath), "--out", str(self.tmp / "o"),
                                      scorer=FavourZ(fail_on=1))
        self.assertEqual((code, summary["errors"]), (6, 1))
        saved = json.loads((self.tmp / "o" / "abc_results.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["summary"], {k: v for k, v in summary.items() if k != "out"})
        recs = [json.loads(x) for x in (self.tmp / "o" / "records.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(r["id"], r["method"]) for r in recs], [(i, m) for i in ("S01", "S02", "S03") for m in "ABC"])
        self.assertIn("ABC_RUN_ERRORS", err)
        self.assertFalse((self.tmp / "ledgers").exists())  # substitute never touches a ledger

    def test_cli_substitute_refuses_sealed_name(self):
        path = self.tmp / "test.json"
        path.write_text("{}", encoding="utf-8")
        code, out, _ = self.cli("substitute", "--questions", str(path), "--out", str(self.tmp / "o"))
        self.assertEqual((code, out["error"]["code"]), (7, "SEALED_REFUSED"))

    def make_sealed(self, where="sealed"):
        sealed = self.tmp / where
        doc = make_set(sealed / "eval" / "final_corpus", DOC)
        cats = ["direct"] * 10 + ["variant"] * 7 + ["no_evidence"] * 3
        qs = [{"id": f"T{i:02d}", "category": c, "question": QUESTION, "answerable": c != "no_evidence",
               "evidence": [{"doc_id": "sub", "line": LINE["Y"]}] if c != "no_evidence" else []}
              for i, c in enumerate(cats, 1)]
        test = sealed / "eval" / "test.json"
        test.write_text(json.dumps({"documents": [{"doc_id": "sub", "path": "eval/final_corpus/sub.txt",
                                                   "sha256": sha(doc)}], "questions": qs}, ensure_ascii=False),
                        encoding="utf-8")
        seal = sealed / "eval" / "test.seal.json"
        seal.write_text(json.dumps({"test_json": {"path": "eval/test.json", "sha256": sha(test)},
                                    "final_corpus": [{"path": "eval/final_corpus/sub.txt", "sha256": sha(doc)}],
                                    "executed": False, "runs": []}), encoding="utf-8")
        return sealed, sha(seal), test

    def final(self, sealed, seal_sha, out="f1", approval="대표 승인 (합성 시험)", **kw):
        return self.cli("final", "--sealed-dir", str(sealed), "--seal-sha256", seal_sha, "--approval", approval,
                        "--out", str(self.tmp / out), **kw)

    def ledger_lines(self, seal_sha):
        p = self.tmp / "ledgers" / f"{seal_sha}.jsonl"
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else None

    def test_final_runs_once_ledger_fixed_by_seal_hash(self):
        sealed, seal_sha, _ = self.make_sealed()
        code, summary, _ = self.final(sealed, seal_sha)
        self.assertEqual((code, summary["runs"], summary["answerable"], summary["no_evidence"]), (0, 60, 17, 3))
        self.assertEqual([e["event"] for e in self.ledger_lines(seal_sha)], ["claimed", "completed"])
        moved = self.tmp / "moved-copy"
        shutil.copytree(sealed, moved)  # same seal hash elsewhere, new out: still refused
        code, out, _ = self.final(moved, seal_sha, out="f2")
        self.assertEqual((code, out["error"]["code"]), (9, "FINAL_ALREADY_RUN"))
        self.assertFalse((self.tmp / "f2").exists())

    def test_ledger_claimed_after_all_checks_right_before_first_question(self):
        sealed, seal_sha, _ = self.make_sealed()
        events, enc = [], FakeEncoder(vectors())
        real_claim, real_verify_db = final_abc.claim_ledger, final_abc.verify_db

        def claim(path, record):
            out = self.tmp / "f1"
            events.append({"model_verified": "model_verify" in events_log,
                           "warmed": [final_abc.WARMUP, "passage: 예열 문장"] in enc.calls,
                           "only_warmup_encoded": enc.calls == [[final_abc.WARMUP, "passage: 예열 문장"]],
                           "db_verified": "verify_db" in events_log, "db": (out / "final_abc.db").is_file(),
                           "records_empty": (out / "records.jsonl").read_text() == "",
                           "meta": (out / "run_meta.json").is_file()})
            real_claim(path, record)
        events_log = []

        def vdb(*a):
            events_log.append("verify_db")
            return real_verify_db(*a)
        with mock.patch.object(final_abc, "claim_ledger", claim), mock.patch.object(final_abc, "verify_db", vdb):
            code, _, _ = self.final(sealed, seal_sha, enc=enc, verifier=stub_verifier(events_log))
        self.assertEqual(code, 0)
        self.assertEqual(events, [{k: True for k in events[0]}], events)

    def test_failures_before_claim_leave_no_ledger(self):
        sealed, seal_sha, test = self.make_sealed()

        def bad_model(d, m):
            raise final_abc.RunnerError("MODEL_HASH_DRIFT", "synthetic")

        def bad_db(*a):
            raise final_abc.RunnerError("DB_VERIFY_FAILED", "synthetic")
        cases = {"wrong seal hash": (dict(seal_sha="0" * 64), 7), "empty approval": (dict(approval=" "), 7),
                 "model hash drift": (dict(verifier=bad_model), 7),
                 "warm-up failure": (dict(enc=FakeEncoder(fail=True)), 4)}
        for i, (name, (kw, want)) in enumerate(cases.items()):
            with self.subTest(name):
                code, _, _ = self.final(sealed, kw.pop("seal_sha", seal_sha), out=f"c{i}",
                                        approval=kw.pop("approval", "ok"), **kw)
                self.assertEqual(code, want)
                self.assertIsNone(self.ledger_lines(seal_sha))
        with self.subTest("db verify failure"), mock.patch.object(final_abc, "verify_db", bad_db):
            self.assertEqual(self.final(sealed, seal_sha, out="cdb")[0], 7)
            self.assertIsNone(self.ledger_lines(seal_sha))
        (self.tmp / "exists").mkdir()
        with self.subTest("out exists"):
            self.assertEqual(self.final(sealed, seal_sha, out="exists")[0], 7)
            self.assertIsNone(self.ledger_lines(seal_sha))
        with self.subTest("out inside sealed dir"):
            self.assertEqual(self.final(sealed, seal_sha, out="sealed/out")[0], 7)
        test.write_text(test.read_text(encoding="utf-8").replace("T01", "T99"), encoding="utf-8")
        code, out, _ = self.final(sealed, seal_sha, out="ctampered")
        self.assertEqual((code, out["error"]["code"]), (7, "SEAL_MISMATCH"))
        self.assertIsNone(self.ledger_lines(seal_sha))

    def test_kill_mid_run_keeps_records_and_blocks_rerun(self):
        sealed, seal_sha, _ = self.make_sealed()
        driver = self.tmp / "driver.py"
        driver.write_text(textwrap.dedent(f"""
            import sys, time
            sys.path[:0] = [{str(ROOT / 'tests')!r}, {str(ROOT / 'eval')!r}, {str(ROOT / 'src')!r}]
            import final_abc, test_final_abc as t
            from helpers import FakeEncoder
            enc = FakeEncoder(t.vectors(), on_encode=lambda: time.sleep(0.05))
            sys.exit(final_abc.main(sys.argv[1:], encoder_factory=lambda p: enc, scorer=t.FavourZ(),
                                    ledger_root={str(self.tmp / 'ledgers')!r}, model_verifier=t.stub_verifier()))
        """), encoding="utf-8")
        (self.tmp / "model").mkdir(exist_ok=True)
        out = self.tmp / "killed"
        proc = subprocess.Popen([sys.executable, "-B", str(driver), "final", "--sealed-dir", str(sealed),
                                 "--seal-sha256", seal_sha, "--approval", "합성 중도 종료 시험",
                                 "--model-dir", str(self.tmp / "model"), "--out", str(out)],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        records = out / "records.jsonl"
        deadline = time.time() + 60
        while time.time() < deadline:
            if records.exists() and len(records.read_text(encoding="utf-8").splitlines()) >= 4:
                break
            time.sleep(0.05)
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait()
        lines = records.read_text(encoding="utf-8").splitlines()
        kept = [json.loads(x) for x in lines if x.endswith("}")]  # a torn last line is possible, never lost earlier ones
        self.assertGreaterEqual(len(kept), 4)
        self.assertLess(len(kept), 60)
        self.assertEqual([(r["id"], r["method"]) for r in kept[:4]], [("T01", "A"), ("T01", "B"), ("T01", "C"),
                                                                      ("T02", "A")])
        self.assertFalse((out / "abc_results.json").exists())
        self.assertEqual([e["event"] for e in self.ledger_lines(seal_sha)], ["claimed"])
        code, err, _ = self.final(sealed, seal_sha, out="rerun")
        self.assertEqual((code, err["error"]["code"]), (9, "FINAL_ALREADY_RUN"))
        self.assertFalse((self.tmp / "rerun").exists())
        self.assertEqual(records.read_text(encoding="utf-8").splitlines(), lines)  # untouched by the refused run


TIE_DOC = "\n".join([
    "동점 시험용 가상 문서 (실재 법인·사건과 무관)",
    "제1조(반납) 열람한 기록은 당일 반납한다.",         # P: vector favours
    "제2조(반납 확인) 열람한 기록은 당일 반납한다.",    # Q: scorer favours; same body as P
    "제3조(출입) 서고 출입증은 총무팀이 발급한다.",
]) + "\n"


class TieOrderTest(TempDirCase):
    """With equal coverage the shared answer step keeps the method's order: A cites P, C cites Q."""

    def test_citation_follows_method_order_on_ties(self):
        lines = TIE_DOC.splitlines()
        vec = {"query: " + QUESTION: [1, 0, 0, 0, 0, 0, 0, 0], "passage: " + lines[1]: [1, 0, 0, 0, 0, 0, 0, 0],
               "passage: " + lines[2]: [0.8, 0.6, 0, 0, 0, 0, 0, 0], "passage: " + lines[3]: [-1, 0, 1, 0, 0, 0, 0, 0],
               "passage: " + lines[0]: [-1, 0, 0, 1, 0, 0, 0, 0]}

        class FavourQ:
            name = "favour-q"

            def score(self, question, texts):
                return [1.0 if t == lines[2] else 0.0 for t in texts]
        base = self.tmp / "tie"
        doc = make_set(base, TIE_DOC, "tie.txt")
        qset = {"documents": [{"doc_id": "tie", "path": "tie.txt", "sha256": sha(doc)}],
                "questions": [{"id": "T01", "question": QUESTION, "answerable": True,
                               "evidence": [{"doc_id": "tie", "line": 2}]}]}
        settings, _, _ = final_abc.frozen_checks()
        final_abc.build_db(qset, base, self.tmp / "tie.db")
        r = final_abc.run_set(qset, FakeEncoder(vec), self.tmp / "tie.db", settings, scorer=FavourQ())["results"][0]
        self.assertEqual((r["A"]["citations"][0]["line"], r["C"]["citations"][0]["line"]), (2, 3))
        self.assertEqual((r["A"]["citation_hit"], r["C"]["citation_hit"]), (True, False))
