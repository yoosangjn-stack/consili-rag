"""Rerank search C: RC1–RC4 with the synthetic fixture, a fake encoder and fake scorers (substitute data)."""

import contextlib
import io
import json
import math
import sqlite3
from unittest import mock

from helpers import SYNTHETIC, FakeEncoder, TempDirCase, make_legacy_db

import evidence
import rerank_search
from hybrid_search import hybrid_search
from rerank_search import E5CosineScorer, check_invariant, read_excerpts
from rerank_search import rerank_search as search_c
from search_errors import SearchFailure

Q = "제3조 개정 문서 등록"


class FixedScorer:
    name = "fixed"

    def __init__(self, fn):
        self.fn, self.calls = fn, 0

    def score(self, question, texts):
        self.calls += 1
        return self.fn(texts)


class RerankTest(TempDirCase):
    def setUp(self):
        super().setUp()
        self.path = self.tmp / "c.db"
        db = sqlite3.connect(self.path)
        evidence.register(db, "synthetic", SYNTHETIC)
        db.close()
        self.db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, isolation_level=None)
        self.rows = {(d, l): (v, e) for d, v, l, e in
                     self.db.execute("SELECT doc_id, version, line, excerpt FROM evidence")}

    def tearDown(self):
        self.db.close()
        super().tearDown()

    def b(self):
        return hybrid_search(self.db, FakeEncoder(), Q)

    def test_rc1_same_candidate_set_as_b(self):
        b, c = self.b(), search_c(self.db, FakeEncoder(), Q)
        keys = lambda rs: sorted((r["doc_id"], r["version"], r["line"]) for r in rs)  # noqa: E731
        self.assertEqual(keys(c["ranked"]), keys(b["fused"]))
        self.assertEqual(c["counts"]["reranked"], len(b["fused"]))
        self.assertEqual(c["counts"]["fused"], b["counts"]["fused"])
        self.assertEqual([r["c_rank"] for r in c["ranked"]], list(range(1, len(b["fused"]) + 1)))
        self.assertEqual(c["params"]["rerank"], {"scorer": "e5-cosine", "depth": "all_fused", "tie_break": "b_rank"})

    def test_rc2_citations_are_byte_identical_evidence(self):
        c = search_c(self.db, FakeEncoder(), Q)
        self.assertEqual(len(c["citations"]), 5)
        for cit in c["citations"]:
            version, excerpt = self.rows[(cit["doc_id"], cit["line"])]
            self.assertEqual(cit["version"], version)
            self.assertEqual(cit["excerpt"].encode("utf-8"), excerpt.encode("utf-8"))
        self.assertFalse(self.db.in_transaction)

    def test_rc3_order_by_score_then_b_rank(self):
        b = self.b()
        n = len(b["fused"])
        reverse = search_c(self.db, FakeEncoder(), Q, scorer=FixedScorer(lambda t: list(range(len(t)))))
        self.assertEqual([r["b_rank"] for r in reverse["ranked"]], list(range(n, 0, -1)))
        ties = search_c(self.db, FakeEncoder(), Q, scorer=FixedScorer(lambda t: [0.5] * len(t)))
        self.assertEqual([r["b_rank"] for r in ties["ranked"]], list(range(1, n + 1)))
        two = search_c(self.db, FakeEncoder(), Q, scorer=FixedScorer(lambda t: [1.0 if i in (2, 4) else 0.0
                                                                                 for i in range(len(t))]))
        self.assertEqual([r["b_rank"] for r in two["ranked"][:3]], [3, 5, 1])
        again = search_c(self.db, FakeEncoder(), Q, scorer=FixedScorer(lambda t: [0.5] * len(t)))
        self.assertEqual(again["ranked"], ties["ranked"])

    def test_e5_cosine_scorer_matches_manual_dot(self):
        enc = FakeEncoder()
        c = search_c(self.db, enc, Q)
        q = enc.encode(["query: " + Q])[0]
        for r in c["ranked"]:
            p = enc.encode(["passage: " + self.rows[(r["doc_id"], r["line"])][1]])[0]
            self.assertTrue(math.isclose(r["c_score"], q @ p, rel_tol=1e-12))
        scores = [r["c_score"] for r in c["ranked"]]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_rc4_scorer_exception_is_error_not_fallback(self):
        def boom(texts):
            raise RuntimeError("synthetic scorer failure")
        with self.assertRaises(SearchFailure) as ctx:
            search_c(self.db, FakeEncoder(), Q, scorer=FixedScorer(boom))
        self.assertEqual((ctx.exception.code, ctx.exception.step, ctx.exception.exit_code),
                         ("RERANK_FAILED", "rerank_score", 4))
        self.assertFalse(self.db.in_transaction)

    def test_rc4_invalid_scores(self):
        bad = {"short": lambda t: [0.0] * (len(t) - 1), "nan": lambda t: [math.nan] * len(t),
               "inf": lambda t: [math.inf] + [0.0] * (len(t) - 1), "bool": lambda t: [True] * len(t),
               "str": lambda t: ["1"] * len(t), "none": lambda t: None}
        for name, fn in bad.items():
            with self.subTest(name), self.assertRaises(SearchFailure) as ctx:
                search_c(self.db, FakeEncoder(), Q, scorer=FixedScorer(fn))
            self.assertEqual((ctx.exception.code, ctx.exception.step), ("RERANK_FAILED", "rerank_validate"))

    def test_rc1_invariant_guard(self):
        fused = self.b()["fused"]
        ranked = [{"doc_id": f["doc_id"], "version": f["version"], "line": f["line"]} for f in fused]
        check_invariant(fused, ranked)
        for name, tampered in {"added": ranked + [{"doc_id": "x", "version": "v", "line": 1}],
                               "dropped": ranked[:-1],
                               "version": [dict(ranked[0], version="other")] + ranked[1:],
                               "line": [dict(ranked[0], line=999)] + ranked[1:]}.items():
            with self.subTest(name), self.assertRaises(SearchFailure) as ctx:
                check_invariant(fused, tampered)
            self.assertEqual(ctx.exception.code, "RERANK_INVARIANT")

    def test_rc1_invariant_is_enforced_in_pipeline(self):
        real = rerank_search.rerank
        with mock.patch.object(rerank_search, "rerank", lambda fused, scores: real(fused, scores)[:-1]):
            with self.assertRaises(SearchFailure) as ctx:
                search_c(self.db, FakeEncoder(), Q)
        self.assertEqual((ctx.exception.code, ctx.exception.step), ("RERANK_INVARIANT", "rerank_invariant"))

    def test_stale_version_is_mismatch(self):
        fused = [dict(self.b()["fused"][0], version="stale")]
        with self.assertRaises(SearchFailure) as ctx:
            read_excerpts(self.db, fused)
        self.assertEqual((ctx.exception.code, ctx.exception.step), ("FTS_INDEX_MISMATCH", "rerank_evidence_lookup"))
        self.assertFalse(self.db.in_transaction)

    def test_b_failure_propagates_unchanged(self):
        with self.assertRaises(SearchFailure) as ctx:
            search_c(self.db, FakeEncoder(fail=True), Q)
        self.assertEqual(ctx.exception.code, "MODEL_ENCODE_FAILED")

    def test_no_match_skips_scorer(self):
        empty = self.tmp / "empty.db"
        db = sqlite3.connect(empty)
        db.execute("CREATE TABLE evidence (doc_id TEXT, version TEXT, line INTEGER, excerpt TEXT, "
                   "PRIMARY KEY(doc_id, line))")
        db.close()
        evidence.index_apply(empty)
        ro = sqlite3.connect(empty.resolve().as_uri() + "?mode=ro", uri=True, isolation_level=None)
        scorer = FixedScorer(lambda t: [0.0] * len(t))
        try:
            out = search_c(ro, FakeEncoder(), Q, scorer=scorer)
        finally:
            ro.close()
        self.assertEqual((out["status"], out["ranked"], out["citations"], scorer.calls), ("no_match", [], [], 0))

    def run_main(self, *args, factory=None):
        out, err = io.StringIO(), io.StringIO()
        model = self.tmp / "model"
        model.mkdir(exist_ok=True)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = rerank_search.main([*args[:-1], "--model-dir", str(model), args[-1]], factory=factory)
        return code, json.loads(out.getvalue()), err.getvalue()

    def test_cli(self):
        code, out, _ = self.run_main("--db", str(self.path), Q, factory=lambda p: FakeEncoder())
        self.assertEqual((code, out["mode"], out["status"], len(out["citations"])), (0, "C", "found", 5))
        code, out, err = self.run_main("--db", str(self.tmp / "none.db"), Q, factory=lambda p: FakeEncoder())
        self.assertEqual((code, out["status"], out["error"]["code"]), (3, "error", "DB_NOT_FOUND"))
        self.assertIn("cause : DB_NOT_FOUND", err)
        code, out, _ = self.run_main("--db", str(self.path), Q, factory=lambda p: FakeEncoder(fail=True))
        self.assertEqual((code, out["error"]["code"]), (4, "MODEL_ENCODE_FAILED"))

    def test_cli_preflight_before_model_load(self):
        legacy = make_legacy_db(self.tmp / "legacy.db")
        loads = []
        code, out, _ = self.run_main("--db", str(legacy), Q, factory=lambda p: loads.append(p) or FakeEncoder())
        self.assertEqual((code, out["error"]["code"], loads), (3, "FTS_INDEX_MISSING", []))
