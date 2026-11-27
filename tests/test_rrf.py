"""AC7 / AC10s: RRF duplicate handling, tie rules and weights."""

import unittest

from helpers import SRC  # noqa: F401  (adds src to sys.path)

from rrf import rrf_fuse

EQUAL = {"bm25": 1.0, "vector": 1.0}
R3, R13 = ("synthetic", 3), ("synthetic", 8)


class RrfTest(unittest.TestCase):
    def test_sum_across_lists(self):
        fused = rrf_fuse({"bm25": ["x", "y"], "vector": ["y", "z"]}, EQUAL, 60)
        scores = {f["key"]: f["score"] for f in fused}
        self.assertEqual(scores["y"], 1 / 62 + 1 / 61)
        self.assertEqual(scores["x"], 1 / 61)
        self.assertEqual(scores["z"], 1 / 62)
        self.assertEqual([f["key"] for f in fused], ["y", "x", "z"])
        self.assertEqual([f["fused_rank"] for f in fused], [1, 2, 3])
        self.assertEqual(fused[0]["ranks"], {"bm25": 2, "vector": 1})
        self.assertEqual(fused[1]["ranks"], {"bm25": 1, "vector": None})

    def test_duplicate_in_one_list_counts_once_at_first_rank(self):
        fused = rrf_fuse({"bm25": ["x", "x", "y"], "vector": []}, EQUAL, 60)
        scores = {f["key"]: f["score"] for f in fused}
        self.assertEqual(scores["x"], 1 / 61)
        self.assertEqual(scores["y"], 1 / 63)

    def test_equal_score_single_list_firsts_break_by_key(self):
        fused = rrf_fuse({"bm25": [("b", 1)], "vector": [("a", 1)]}, EQUAL, 60)
        self.assertEqual(fused[0]["score"], fused[1]["score"])
        self.assertEqual([f["key"] for f in fused], [("a", 1), ("b", 1)])

    def test_equal_score_breaks_by_best_rank_before_key(self):
        # k=1: p=("z",) gets 1/(1+1) = 0.5 ; q=("a",) gets 1/(1+3) + 1/(1+3) = 0.5.
        # Key order alone would put ("a",) first; the better best rank (1 < 3) must win.
        p, q = ("z",), ("a",)
        fused = rrf_fuse({"bm25": [p, ("m",), q], "vector": [("m",), ("n",), q]}, EQUAL, 1)
        pq = [f for f in fused if f["key"] in {p, q}]
        self.assertEqual(pq[0]["score"], pq[1]["score"])
        self.assertEqual([f["key"] for f in pq], [p, q])

    def test_ac10s_tie_condition(self):
        fused = rrf_fuse({"bm25": [R3, R13], "vector": [R13, R3]}, EQUAL, 60)
        self.assertEqual(fused[0]["score"], fused[1]["score"])
        self.assertEqual([f["key"] for f in fused], [R3, R13])

    def test_ac10s_no_tie_when_condition_not_met(self):
        fused = rrf_fuse({"bm25": [R3, R13], "vector": [R13, ("synthetic", 1), R3]}, EQUAL, 60)
        by_key = {f["key"]: f["score"] for f in fused}
        self.assertNotEqual(by_key[R3], by_key[R13])
        self.assertEqual(fused[0]["key"], R13)
        unequal = rrf_fuse({"bm25": [R3, R13], "vector": [R13, R3]},
                           {"bm25": 1.0, "vector": 2.0}, 60)
        self.assertEqual(unequal[0]["key"], R13)
        self.assertNotEqual(unequal[0]["score"], unequal[1]["score"])

    def test_zero_weight_contributes_nothing(self):
        fused = rrf_fuse({"bm25": ["a", "b"], "vector": ["b", "c"]},
                         {"bm25": 1.0, "vector": 0.0}, 60)
        self.assertEqual([f["key"] for f in fused], ["a", "b"])
        self.assertEqual(fused[1]["score"], 1 / 62)
        self.assertEqual(fused[1]["ranks"], {"bm25": 2, "vector": 1})

    def test_empty_and_deterministic(self):
        self.assertEqual(rrf_fuse({"bm25": [], "vector": []}, EQUAL, 60), [])
        a = rrf_fuse({"bm25": ["x", "y"], "vector": ["z", "x"]}, EQUAL, 60)
        b = rrf_fuse({"vector": ["z", "x"], "bm25": ["x", "y"]}, EQUAL, 60)
        self.assertEqual(a, b)

    def test_method_names_must_match(self):
        with self.assertRaises(ValueError):
            rrf_fuse({"bm25": []}, EQUAL, 60)
