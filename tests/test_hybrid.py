"""Search B: AC6, AC6b, AC8, AC10s, AC11, AC15 with synthetic lines and a fake encoder."""

import contextlib
import io
import json
import sqlite3
from unittest import mock

from helpers import SYNTHETIC, FakeEncoder, TempDirCase, run_cli

import evidence
import hybrid_search
from hybrid_search import hybrid_search as search_b
from hybrid_search import load_encoder
from search_errors import SearchFailure

QUERY = "query: 제3조"


def line_text(n):
    return SYNTHETIC.read_text(encoding="utf-8").splitlines()[n - 1]


def ac10s_encoder(**kwargs):
    """Vector order: line 8 (제13조) first, line 3 (제3조) second, others clearly lower."""
    vectors = {QUERY: [1, 0, 0, 0, 0, 0, 0, 0],
               "passage: " + line_text(8): [1, 0.1, 0, 0, 0, 0, 0, 0],
               "passage: " + line_text(3): [1, 0.5, 0, 0, 0, 0, 0, 0]}
    for i, n in enumerate((1, 2, 4, 5, 6, 7), 1):
        vectors["passage: " + line_text(n)] = [0.1, 0, 1, i, 0, 0, 0, 0]
    return FakeEncoder(vectors, **kwargs)


class HybridSearchTest(TempDirCase):
    def setUp(self):
        super().setUp()
        self.path = self.tmp / "b.db"
        db = sqlite3.connect(self.path)
        evidence.register(db, "synthetic", SYNTHETIC)
        db.close()
        self.db = self.open()

    def tearDown(self):
        self.db.close()
        super().tearDown()

    def open(self):
        return sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True,
                               isolation_level=None)

    def test_defaults_are_recorded(self):
        out = search_b(self.db, FakeEncoder(), "개정 사유")
        self.assertEqual(out["params"], {"candidate_limit": 20, "limit": 5, "rrf_k": 60,
                                         "weights": {"bm25": 1.0, "vector": 1.0},
                                         "tokenizer": "bigram-v1"})
        self.assertEqual(out["mode"], "B")
        self.assertEqual(out["status"], "found")
        self.assertEqual(len(out["citations"]), 5)
        self.assertRegex(out["trace_id"], r"^run_\d{8}_[0-9a-f]{8}$")

    def test_ac10s_tie_and_ranks_before_after_fusion(self):
        out = search_b(self.db, ac10s_encoder(), "제3조")
        self.assertEqual([h["line"] for h in out["candidates"]["bm25"]], [3, 8])
        self.assertEqual([h["line"] for h in out["candidates"]["vector"]][:2], [8, 3])
        first, second = out["fused"][:2]
        self.assertEqual(first["score"], second["score"])
        self.assertEqual((first["line"], second["line"]), (3, 8))
        self.assertEqual(first["ranks"], {"bm25": 1, "vector": 2})
        self.assertEqual(second["ranks"], {"bm25": 2, "vector": 1})
        self.assertTrue(out["citations"][0]["excerpt"].startswith("제3조 "))
        self.assertTrue(out["citations"][1]["excerpt"].startswith("제13조 "))

    def test_ac8_record_lets_score_be_recomputed(self):
        out = search_b(self.db, ac10s_encoder(), "제3조")
        k, w = out["params"]["rrf_k"], out["params"]["weights"]
        self.assertEqual(out["counts"], {"corpus_lines": 8, "lexical_candidates": 2,
                                         "vector_candidates": 8, "fused": 8})
        lists = {m: {(h["doc_id"], h["line"]): h for h in out["candidates"][m]} for m in w}
        for m, hits in out["candidates"].items():
            self.assertEqual([h["rank"] for h in hits], list(range(1, len(hits) + 1)))
            for hit in hits:
                self.assertEqual(set(hit), {"doc_id", "version", "line", "raw", "rank"})
        self.assertEqual([f["fused_rank"] for f in out["fused"]], list(range(1, 9)))
        for f in out["fused"]:
            key = (f["doc_id"], f["line"])
            score = 0.0
            for m in sorted(w):
                hit = lists[m].get(key)
                self.assertEqual(f["ranks"][m], hit and hit["rank"])
                self.assertEqual(f["raw"][m], hit and hit["raw"])
                if hit:
                    score += w[m] / (k + hit["rank"])
            self.assertEqual(f["score"], score)
        self.assertEqual([{k2: v for k2, v in c.items() if k2 != "excerpt"} for c in out["citations"]],
                         out["fused"][:5])
        json.dumps(out, ensure_ascii=False)

    def test_ac11_every_candidate_traces_back_to_evidence(self):
        out = search_b(self.db, ac10s_encoder(), "제3조")
        check = sqlite3.connect(self.path)
        lookup = {(d, v, l): e for d, v, l, e in check.execute(
            "SELECT doc_id, version, line, excerpt FROM evidence")}
        check.close()
        for item in out["candidates"]["bm25"] + out["candidates"]["vector"] + out["fused"]:
            self.assertIn((item["doc_id"], item["version"], item["line"]), lookup)
        for c in out["citations"]:
            self.assertEqual(c["excerpt"].encode(), lookup[(c["doc_id"], c["version"], c["line"])].encode())
            self.assertEqual(c["excerpt"], line_text(c["line"]))

    def test_ac15_no_read_lock_during_vector_encoding(self):
        probes = []

        def probe():
            probes.append(self.db.in_transaction)
            other = sqlite3.connect(self.path, timeout=0, isolation_level=None)
            try:
                other.execute("BEGIN EXCLUSIVE")
                other.execute("ROLLBACK")
            finally:
                other.close()

        out = search_b(self.db, FakeEncoder(on_encode=probe), "제3조")
        self.assertEqual(out["status"], "found")
        self.assertEqual(probes, [False, False])

    def test_ac6b_empty_corpus_is_no_match_without_encoding(self):
        empty = self.tmp / "empty.db"
        db = sqlite3.connect(empty)
        db.execute("CREATE TABLE evidence (doc_id TEXT, version TEXT, line INTEGER, excerpt TEXT, "
                   "PRIMARY KEY(doc_id, line))")
        db.close()
        evidence.index_apply(empty)
        enc = FakeEncoder()
        ro = sqlite3.connect(empty.resolve().as_uri() + "?mode=ro", uri=True, isolation_level=None)
        out = search_b(ro, enc, "제3조")
        ro.close()
        self.assertEqual(out["status"], "no_match")
        self.assertEqual(out["counts"]["corpus_lines"], 0)
        self.assertEqual(out["citations"], [])
        self.assertEqual(enc.calls, [])

    def test_ac6b_bm25_zero_is_still_found(self):
        out = search_b(self.db, FakeEncoder(), "xyz")
        self.assertEqual(out["status"], "found")
        self.assertEqual(out["counts"]["lexical_candidates"], 0)
        self.assertTrue(all(c["ranks"]["bm25"] is None for c in out["citations"]))

    def test_ac6_encode_failure_is_not_no_match(self):
        with self.assertRaises(SearchFailure) as ctx:
            search_b(self.db, FakeEncoder(fail=True), "제3조")
        self.assertEqual(ctx.exception.code, "MODEL_ENCODE_FAILED")
        self.assertEqual(ctx.exception.step, "vector_encode")
        self.assertIn("RuntimeError: synthetic encode failure", ctx.exception.message)
        self.assertFalse(self.db.in_transaction)

    def test_ac6_load_failures(self):
        with self.assertRaises(SearchFailure) as ctx:
            load_encoder(self.tmp / "missing")
        self.assertEqual((ctx.exception.code, ctx.exception.step), ("MODEL_LOAD_FAILED", "model_load"))

        def broken(path):
            raise OSError("weights not found")
        model_dir = self.tmp / "model"
        model_dir.mkdir()
        with self.assertRaises(SearchFailure) as ctx:
            load_encoder(model_dir, broken)
        self.assertEqual(ctx.exception.code, "MODEL_LOAD_FAILED")
        self.assertIn("OSError: weights not found", ctx.exception.message)

    def test_candidate_limit_truncates_each_method(self):
        out = search_b(self.db, FakeEncoder(), "변경 사유", candidate_limit=2, limit=2)
        self.assertEqual(len(out["candidates"]["bm25"]), 2)
        self.assertEqual(len(out["candidates"]["vector"]), 2)
        self.assertEqual(len(out["citations"]), 2)

    def test_invalid_params_and_question(self):
        bad = [dict(candidate_limit=0), dict(limit=0), dict(candidate_limit=3, limit=4),
               dict(rrf_k=0), dict(rrf_k=float("inf")), dict(limit=True),
               dict(weights={"bm25": 0, "vector": 0}), dict(weights={"bm25": -1, "vector": 1}),
               dict(weights={"bm25": 1})]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                search_b(self.db, FakeEncoder(), "제3조", **kwargs)
        with self.assertRaises(ValueError):
            search_b(self.db, FakeEncoder(), "  ")

    def test_snapshot_join_mismatch_is_detected(self):
        fake = [{"doc_id": "synthetic", "version": "stale", "line": 3, "raw": -1.0, "rank": 1}]
        with mock.patch.object(hybrid_search, "lexical_candidates", return_value=fake):
            with self.assertRaises(SearchFailure) as ctx:
                search_b(self.db, FakeEncoder(), "제3조")
        self.assertEqual((ctx.exception.code, ctx.exception.step), ("FTS_INDEX_MISMATCH", "snapshot_join"))


class HybridCliTest(TempDirCase):
    def setUp(self):
        super().setUp()
        self.path = self.tmp / "b.db"
        db = sqlite3.connect(self.path)
        evidence.register(db, "synthetic", SYNTHETIC)
        db.close()
        self.model_dir = self.tmp / "model"
        self.model_dir.mkdir()

    def run_main(self, *args, factory=None):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = hybrid_search.main(["--db", str(self.path), "--model-dir", str(self.model_dir),
                                       *args], factory=factory)
        return code, json.loads(out.getvalue()), err.getvalue()

    def test_cli_success_with_fake_encoder(self):
        code, out, _ = self.run_main("제3조", factory=lambda path: ac10s_encoder())
        self.assertEqual(code, 0)
        self.assertEqual(out["status"], "found")
        self.assertEqual([c["line"] for c in out["citations"]][:2], [3, 8])

    def test_cli_encode_failure(self):
        code, out, err = self.run_main("제3조", factory=lambda path: FakeEncoder(fail=True))
        self.assertEqual(code, 4)
        self.assertEqual(out["status"], "error")
        self.assertEqual(out["error"]["code"], "MODEL_ENCODE_FAILED")
        self.assertIn("step=vector_encode", err)
        self.assertIn(f"trace_id={out['trace_id']}", err)

    def test_cli_model_load_failure_subprocess(self):
        for model_dir in (self.tmp / "missing", self.model_dir):
            with self.subTest(model_dir=model_dir):
                proc, out = run_cli("hybrid_search.py", "--db", self.path, "--model-dir", model_dir, "제3조")
                self.assertEqual(proc.returncode, 4, proc.stderr)
                self.assertEqual(out["status"], "error")
                self.assertEqual(out["error"]["code"], "MODEL_LOAD_FAILED")
                self.assertIn("action: 수정", proc.stderr)

    def test_cli_missing_db_is_not_created(self):
        missing = self.tmp / "none.db"
        proc, out = run_cli("hybrid_search.py", "--db", missing, "--model-dir", self.model_dir, "q")
        self.assertEqual(proc.returncode, 3)
        self.assertEqual(out["error"]["code"], "DB_NOT_FOUND")
        self.assertFalse(missing.exists())

    def test_cli_invalid_params_exit_2(self):
        for extra in (["--limit", "0"], ["--limit", "30"], ["--rrf-k", "0"],
                      ["--w-bm25", "0", "--w-vector", "0"], ["   "]):
            with self.subTest(extra=extra):
                args = extra if extra == ["   "] else [*extra, "제3조"]
                proc, _ = run_cli("hybrid_search.py", "--db", self.path, "--model-dir",
                                  self.model_dir, *args)
                self.assertEqual(proc.returncode, 2, proc.stderr)
