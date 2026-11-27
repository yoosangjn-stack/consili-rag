"""Exact-match answer cache (F-F01): synthetic fixture and a fake encoder (substitute data, no real model)."""

import json
import sqlite3
from unittest import mock

from helpers import SYNTHETIC, FakeEncoder, TempDirCase

import answer
import answer_cache
import evidence
from answer_cache import AnswerCache, CacheFailure, cached_answer, components, corpus_versions
from search_errors import SearchFailure

Q = "제3조 개정 문서 등록"
MODEL = "fake-encoder@0#files:none"
SCOPE = "firm-a/user-1"


class AnswerCacheTest(TempDirCase):
    def setUp(self):
        super().setUp()
        self.path = self.tmp / "e.db"
        self.register(SYNTHETIC.read_text(encoding="utf-8"))
        self.db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, isolation_level=None)
        self.cache = AnswerCache(self.tmp / "cache.db")
        self.enc = FakeEncoder()

    def tearDown(self):
        self.db.close()
        self.cache.close()
        super().tearDown()

    def register(self, text, doc_id="synthetic"):
        src = self.tmp / f"{doc_id}.txt"
        src.write_text(text, encoding="utf-8")
        w = sqlite3.connect(self.path)
        try:
            return evidence.register(w, doc_id, src)
        finally:
            w.close()

    def ask(self, question=Q, scope=SCOPE, model=MODEL, **kw):
        return cached_answer(self.db, self.enc, self.cache, question, user_scope=scope, model=model, **kw)

    def test_miss_then_hit_returns_stored_result_without_encoding(self):
        first, m1 = self.ask()
        calls = len(self.enc.calls)
        second, m2 = self.ask()
        self.assertEqual((m1["hit"], m1["stored"], m2["hit"]), (False, True, True))
        self.assertEqual(m1["key"], m2["key"])
        self.assertEqual(second, json.loads(json.dumps(first, ensure_ascii=False)))
        self.assertEqual(len(self.enc.calls), calls)  # a hit runs no search
        self.assertFalse(self.db.in_transaction)

    def test_each_key_dimension_misses(self):
        _, base = self.ask()
        cases = {"user_scope": dict(scope="firm-b/user-1"), "model": dict(model="fake-encoder@1#files:none"),
                 "prompt": dict(prompt="answer-rules:other"), "pool": dict(pool=4), "rrf_k": dict(rrf_k=61),
                 "candidate_limit": dict(candidate_limit=19)}
        keys = {base["key"]}
        for name, kw in cases.items():
            with self.subTest(name):
                _, meta = self.ask(**kw)
                self.assertFalse(meta["hit"])
                self.assertNotIn(meta["key"], keys)
                keys.add(meta["key"])

    def test_document_version_change_misses_and_cites_new_version(self):
        r1, m1 = self.ask()
        new = self.register(SYNTHETIC.read_text(encoding="utf-8") + "부칙 이 문서는 캐시 시험용 가상 개정판이다.\n")
        r2, m2 = self.ask()
        self.assertFalse(m2["hit"])
        self.assertNotEqual(m1["key"], m2["key"])
        if r2["citations"]:
            self.assertEqual({c["version"] for c in r2["citations"]}, {new["version"]})
        _, m3 = self.ask()
        self.assertTrue(m3["hit"])

    def test_index_fingerprint_tracks_fts_terms(self):
        before = corpus_versions(self.db)
        w = sqlite3.connect(self.path)
        w.execute("UPDATE evidence_fts SET terms = terms || ' 변경' WHERE line = 1")
        w.commit()
        w.close()
        after = corpus_versions(self.db)
        self.assertEqual(before["documents"], after["documents"])
        self.assertNotEqual(before["index"], after["index"])

    def test_exact_match_only(self):
        _, m1 = self.ask()
        for variant in (Q + " ", " " + Q, Q.replace(" ", "  "), Q + "?"):
            with self.subTest(variant=variant):
                self.assertFalse(self.ask(variant)[1]["hit"])

    def test_scopes_are_isolated(self):
        self.ask(scope="firm-a/user-1")
        _, other = self.ask(scope="firm-a/user-2")
        self.assertFalse(other["hit"])
        rows = self.cache.db.execute("SELECT user_scope FROM answer_cache ORDER BY user_scope").fetchall()
        self.assertEqual(rows, [("firm-a/user-1",), ("firm-a/user-2",)])

    def test_tampered_hit_is_error_not_recompute(self):
        result, meta = self.ask()
        self.assertTrue(result["citations"], "fixture question must cite a line")
        row = json.loads(self.cache.db.execute("SELECT result FROM answer_cache").fetchone()[0])
        row["citations"][0]["excerpt"] = "변조된 원문"
        self.cache.db.execute("UPDATE answer_cache SET result = ?", (json.dumps(row, ensure_ascii=False),))
        with mock.patch.object(answer, "answer_question") as recompute, self.assertRaises(CacheFailure) as ctx:
            self.ask()
        self.assertEqual((ctx.exception.code, ctx.exception.step, ctx.exception.exit_code),
                         ("CACHE_CORRUPT", "hit_verify", 3))
        recompute.assert_not_called()

    def test_errors_are_not_cached(self):
        self.enc = FakeEncoder(fail=True)
        with self.assertRaises(SearchFailure):
            self.ask()
        self.assertEqual(self.cache.db.execute("SELECT count(*) FROM answer_cache").fetchone()[0], 0)

    def test_document_change_during_answer_is_not_stored(self):
        real = answer.answer_question

        def racing(*a, **kw):
            out = real(*a, **kw)
            self.register(SYNTHETIC.read_text(encoding="utf-8") + "부칙 경합 시험용 가상 개정.\n")
            return out
        with mock.patch.object(answer, "answer_question", racing):
            _, meta = self.ask()
        self.assertEqual((meta["hit"], meta["stored"]), (False, False))
        self.assertEqual(self.cache.db.execute("SELECT count(*) FROM answer_cache").fetchone()[0], 0)

    def test_invalid_key_inputs(self):
        for kw in (dict(scope=""), dict(scope=" a"), dict(model=""), dict(question="  ")):
            with self.subTest(kw), self.assertRaises(CacheFailure) as ctx:
                self.ask(**kw)
            self.assertEqual(ctx.exception.code, "CACHE_KEY_INVALID")

    def test_components_cover_required_versions(self):
        c = components(self.db, user_scope=SCOPE, model=MODEL)
        self.assertEqual(set(c), {"schema", "user_scope", "documents", "index", "model", "prompt", "settings"})
        self.assertTrue(c["prompt"].startswith("answer-rules:"))
        self.assertTrue(c["index"].startswith("bigram-v1:"))
        self.assertEqual(c["settings"]["coverage_min"], answer.COVERAGE_MIN)
        self.assertEqual(answer_cache.search_settings()["weights"], {"bm25": 1.0, "vector": 1.0})
