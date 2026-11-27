"""Answer stage ANS1–ANS7 on the development virtual documents with a fake encoder (substitute data)."""

import contextlib
import io
import json
import sqlite3

from helpers import ROOT, FakeEncoder, TempDirCase, run_cli

import answer
import evidence
from answer import NO_EVIDENCE, answer_question, compose_answer, fetch_candidates
from search_errors import SearchFailure

DEV = json.loads((ROOT / "eval" / "dev.json").read_text(encoding="utf-8"))
DOCS = {d["doc_id"]: d for d in DEV["documents"]}
LINES = {(doc_id, i): text for doc_id, d in DOCS.items()
         for i, text in enumerate((ROOT / d["path"]).read_text(encoding="utf-8").splitlines(), 1)}
P, F = "firm-policy", "firm-faq"
Q1 = "새 판은 며칠 안에 등록해야 하나요?"
Q2 = "지침 제3조에 따르면 새 판은 언제까지 등록해야 하나요?"
Q3 = "반출한 원본은 언제까지 반납해야 하나요?"


def cand(doc_id, line, rank):
    return {"doc_id": doc_id, "version": DOCS[doc_id]["sha256"], "line": line,
            "fused_rank": rank, "excerpt": LINES[(doc_id, line)]}


def ordered(*keys):
    return [cand(d, l, i) for i, (d, l) in enumerate(keys, 1)]


def encoder_ranking(question, *keys):
    """Fake encoder whose vector order puts `keys` first (in order); other lines far below."""
    vectors = {"query: " + question: [1, 0, 0, 0, 0, 0, 0, 0]}
    for i, key in enumerate(keys):
        vectors["passage: " + LINES[key]] = [1, 0.2 * (i + 1), 0, 0, 0, 0, 0, 0]
    for key, text in LINES.items():
        vectors.setdefault("passage: " + text, [0.05, 0, 1, key[1], 0, 0, 0, 0])
    return FakeEncoder(vectors)


class ComposeTest(TempDirCase):
    def test_ans1_deadline_answer_with_citation(self):
        out = compose_answer(Q1, ordered((P, 3), (P, 4), (F, 2)))
        self.assertEqual(out["status"], "answered")
        self.assertIn("3영업일 이내", out["answer"])
        [c] = out["citations"]
        self.assertEqual((c["doc_id"], c["version"], c["line"], c["article"]),
                         (P, DOCS[P]["sha256"], 4, "3"))
        self.assertEqual(c["excerpt"], LINES[(P, 4)])
        self.assertEqual(out["checks"]["considered"][0]["rejected"], ["NO_DURATION"])

    def test_ans2_article_3_never_cites_article_13(self):
        out = compose_answer(Q2, ordered((P, 14), (F, 2), (P, 3), (P, 4)))
        self.assertEqual([c["line"] for c in out["citations"]], [4])
        self.assertEqual(out["checks"]["considered"][0]["rejected"][0], "ARTICLE_MISMATCH")
        only_13 = compose_answer(Q2, ordered((P, 14), (P, 11)))
        self.assertEqual((only_13["status"], only_13["answer"], only_13["citations"]),
                         ("no_evidence", NO_EVIDENCE, []))
        q13 = compose_answer("제13조에 따르면 폐기된 문서를 복구할 수 있나요?", ordered((P, 4), (P, 14)))
        self.assertEqual([(c["line"], c["article"]) for c in q13["citations"]], [(14, "13")])

    def test_ans2_article_scope_is_whole_fused_list(self):
        keys = [(P, n) for n in (14, 11, 10, 9, 8, 7)] + [(P, 4)]
        out = compose_answer(Q2, ordered(*keys), pool=5)
        self.assertEqual(out["citations"][0]["fused_rank"], 7)
        self.assertEqual(out["checks"]["pool"], "all")

    def test_ans2_article_number_parsing(self):
        self.assertEqual(answer.articles_asked("제13조"), ["13"])
        self.assertEqual(answer.articles_asked("제3조"), ["3"])
        self.assertEqual(answer.articles_asked("제 3 조의 2 와 제13조"), ["13", "3의2"])
        self.assertEqual(answer.line_article("제3조의2(특례) 내용"), "3의2")
        self.assertIsNone(answer.line_article("질문: 제3조는?"))
        extra = {"doc_id": P, "version": "v", "line": 99, "fused_rank": 2,
                 "excerpt": "제3조의2(특례) 개정본은 5영업일 이내에 등록할 수 있다."}
        out = compose_answer("제3조의2에 따르면 며칠 안에 등록하나요?", [cand(P, 4, 1), extra])
        self.assertEqual(out["citations"][0]["line"], 99)
        self.assertEqual(compose_answer("제3조의2에 따르면 며칠 안에 등록하나요?",
                                        [cand(P, 4, 1)])["status"], "no_evidence")

    def test_ans3_no_evidence_exact_text(self):
        out = compose_answer(Q3, ordered((P, 12), (F, 4), (F, 6), (P, 15), (F, 8)))
        self.assertEqual(out, {"status": "no_evidence", "answer": "근거를 찾을 수 없습니다",
                               "citations": [], "checks": out["checks"]})
        self.assertEqual(out["checks"]["predicate"], "반납")
        self.assertTrue(all(c["rejected"] for c in out["checks"]["considered"]))

    def test_ans4_faq_question_lines_are_not_evidence(self):
        out = compose_answer("폐기 목록은 몇 년간 보관해야 하나요?", ordered((F, 6), (F, 7), (P, 11)))
        self.assertEqual([(c["doc_id"], c["line"]) for c in out["citations"]], [(F, 7)])
        self.assertEqual(out["answer"], "폐기 목록은 20년간 보관합니다.")
        self.assertIn("QUESTION_LINE", out["checks"]["considered"][0]["rejected"])

    def test_non_deadline_question_mentioning_period(self):
        out = compose_answer("소송이 아직 진행 중인 사건 문서는 보존기간이 끝나면 폐기하나요?",
                             ordered((P, 10), (P, 7)))
        self.assertFalse(out["checks"]["deadline_question"])
        self.assertEqual(out["citations"][0]["line"], 10)

    def test_ans6_answer_is_extracted_from_excerpt(self):
        for key in LINES:
            if LINES[key].rstrip().endswith("?"):
                continue
            body = answer.answer_body(LINES[key])
            self.assertTrue(LINES[key].endswith(body), key)

    def test_ans7_audit_and_pool_validation(self):
        out = compose_answer(Q3, ordered((P, 12), (P, 15)))
        for item in out["checks"]["considered"]:
            self.assertEqual(set(item), {"doc_id", "line", "fused_rank", "rejected"})
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                compose_answer(Q1, [], pool=bad)


class AnswerQuestionTest(TempDirCase):
    def setUp(self):
        super().setUp()
        self.path = self.tmp / "dev.db"
        db = sqlite3.connect(self.path)
        for doc in DEV["documents"]:
            evidence.register(db, doc["doc_id"], ROOT / doc["path"])
        db.close()
        self.db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True,
                                  isolation_level=None)

    def tearDown(self):
        self.db.close()
        super().tearDown()

    def test_ans1_end_to_end(self):
        out = answer_question(self.db, encoder_ranking(Q1, (P, 3), (P, 4)), Q1)
        self.assertEqual(out["status"], "answered")
        self.assertIn("3영업일 이내", out["answer"])
        [c] = out["citations"]
        self.assertEqual((c["doc_id"], c["version"], c["line"]), (P, DOCS[P]["sha256"], 4))
        row = sqlite3.connect(self.path).execute(
            "SELECT excerpt FROM evidence WHERE doc_id=? AND line=? AND version=?",
            (P, 4, c["version"])).fetchone()
        self.assertEqual(c["excerpt"].encode(), row[0].encode())
        self.assertEqual(out["search"]["status"], "found")

    def test_ans2_end_to_end_any_vector_order(self):
        for first in [(P, 14), (P, 4), (F, 2), (P, 11)]:
            with self.subTest(first=first):
                out = answer_question(self.db, encoder_ranking(Q2, first, (P, 14)), Q2)
                self.assertTrue(all(c["article"] == "3" for c in out["citations"]), out["citations"])
                self.assertEqual(out["status"], "answered")

    def test_ans3_end_to_end(self):
        out = answer_question(self.db, encoder_ranking(Q3, (P, 12), (P, 15)), Q3)
        self.assertEqual((out["status"], out["answer"], out["citations"]), ("no_evidence", NO_EVIDENCE, []))

    def test_ans5_failures_are_errors_not_no_evidence(self):
        with self.assertRaises(SearchFailure) as ctx:
            answer_question(self.db, FakeEncoder(fail=True), Q1)
        self.assertEqual(ctx.exception.code, "MODEL_ENCODE_FAILED")
        stale = [dict(cand(P, 4, 1), version="stale")]
        for f in stale:
            f.pop("excerpt")
        with self.assertRaises(SearchFailure) as ctx:
            fetch_candidates(self.db, stale)
        self.assertEqual((ctx.exception.code, ctx.exception.step), ("FTS_INDEX_MISMATCH", "answer_evidence_lookup"))
        self.assertFalse(self.db.in_transaction)

    def run_main(self, *args, factory=None):
        model_dir = self.tmp / "model"
        model_dir.mkdir(exist_ok=True)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = answer.main(["--db", str(self.path), "--model-dir", str(model_dir), *args],
                               factory=factory)
        return code, json.loads(out.getvalue()), err.getvalue()

    def test_cli_outputs(self):
        code, out, _ = self.run_main(Q3, factory=lambda p: encoder_ranking(Q3, (P, 12)))
        self.assertEqual((code, out["mode"], out["status"], out["answer"]), (0, "answer", "no_evidence", NO_EVIDENCE))
        code, out, err = self.run_main(Q1, factory=lambda p: FakeEncoder(fail=True))
        self.assertEqual((code, out["status"], out["error"]["code"]), (4, "error", "MODEL_ENCODE_FAILED"))
        self.assertIn("[FAIL] feature=F-B05", err)

    def test_cli_subprocess_index_and_model_errors(self):
        legacy = self.tmp / "legacy.db"
        db = sqlite3.connect(legacy)
        db.execute("CREATE TABLE evidence (doc_id TEXT, version TEXT, line INTEGER, excerpt TEXT, "
                   "PRIMARY KEY(doc_id, line))")
        db.execute("INSERT INTO evidence VALUES ('x', 'v', 1, '제3조 내용')")
        db.commit()
        db.close()
        proc, out = run_cli("answer.py", "--db", legacy, "--model-dir", self.tmp / "none", Q1)
        self.assertEqual((proc.returncode, out["status"], out["error"]["code"]), (3, "error", "FTS_INDEX_MISSING"))
        proc, out = run_cli("answer.py", "--db", self.path, "--model-dir", self.tmp / "none", Q1)
        self.assertEqual((proc.returncode, out["status"], out["error"]["code"]), (4, "error", "MODEL_LOAD_FAILED"))
