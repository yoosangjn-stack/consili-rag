"""bigram-v1 tokenizer, MATCH construction and BM25 candidates (AC9) on synthetic lines."""

import sqlite3
from unittest import mock

from helpers import SYNTHETIC, TempDirCase

import evidence
import lexical_search
from lexical_search import bigram_tokens, build_match, lexical_candidates
from search_errors import SearchFailure


class TokenizerTest(TempDirCase):
    def test_bigram_rules(self):
        self.assertEqual(bigram_tokens("제3조"), ["제3", "3조"])
        self.assertEqual(bigram_tokens("담당자는"), ["담당", "당자", "자는"])
        self.assertEqual(bigram_tokens("이 때"), ["이", "때"])
        self.assertEqual(bigram_tokens("변경-사유!"), ["변경", "사유"])
        self.assertEqual(bigram_tokens("!!!"), [])

    def test_build_match_quotes_dedups_and_uses_or(self):
        self.assertEqual(build_match("제3조"), '"제3" OR "3조"')
        self.assertEqual(build_match("사유 사유"), '"사유"')
        self.assertEqual(build_match("사유 OR"), '"사유" OR "OR"')
        self.assertEqual(build_match('"따옴표'), '"따옴" OR "옴표"')
        self.assertIsNone(build_match("***"))
        self.assertIsNone(build_match(""))


class LexicalCandidatesTest(TempDirCase):
    def setUp(self):
        super().setUp()
        self.db = sqlite3.connect(self.tmp / "b.db")
        evidence.register(self.db, "synthetic", SYNTHETIC)

    def tearDown(self):
        self.db.close()
        super().tearDown()

    def lines(self, question, limit=20):
        return [hit["line"] for hit in lexical_candidates(self.db, question, limit)]

    def test_ac9_article_numbers_before_fusion(self):
        self.assertEqual(self.lines("제3조"), [3, 8])
        self.assertEqual(self.lines("제13조")[0], 8)
        self.assertEqual(self.lines("제1조")[0], 1)

    def test_spike_cases_have_no_missed_lines(self):
        cases = {"담당자": {2, 4}, "등록": {2, 3, 5}, "기한": {6, 8}, "사유": {2, 3, 5},
                 "폐기": {6, 8}, "승인": {4, 7}, "변경사유": {2, 5}, "변경 사유": {2, 5},
                 "보존기한": {6, 8}}
        for question, expected in cases.items():
            with self.subTest(question=question):
                got = self.lines(question)
                self.assertTrue(expected <= set(got), (question, got))
                self.assertEqual(set(got[:len(expected)]), expected)  # false positives rank below

    def test_candidate_fields_and_limit(self):
        hits = lexical_candidates(self.db, "변경 사유", 2)
        self.assertEqual(len(hits), 2)
        self.assertEqual([h["rank"] for h in hits], [1, 2])
        for hit in hits:
            self.assertEqual(set(hit), {"doc_id", "version", "line", "raw", "rank"})
            self.assertIsInstance(hit["raw"], float)
            self.assertLess(hit["raw"], 0)

    def test_syntax_like_inputs_do_not_raise(self):
        for question in ["사유 OR", '"따옴표', "AND", "제3조*", "NEAR(사유)", "!!!", "x"]:
            with self.subTest(question=question):
                lexical_candidates(self.db, question, 20)

    def test_operational_error_becomes_fts_query_error(self):
        with mock.patch.object(lexical_search, "build_match", return_value="AND"):
            with self.assertRaises(SearchFailure) as ctx:
                lexical_candidates(self.db, "무엇이든", 20)
        self.assertEqual(ctx.exception.code, "FTS_QUERY_ERROR")
        self.assertEqual(ctx.exception.exit_code, 5)
