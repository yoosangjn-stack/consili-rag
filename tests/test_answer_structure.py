"""ANS9 (article/paragraph membership) and ANS10 (light predicate coverage) on synthetic Korean lines.

Synthetic rule documents written for this test only (no real statute or customer text). The shapes
mirror statute layout: '제N조(제목) ① …', lines starting with '②', items '1.', a '부칙' break.
"""

import sqlite3

from helpers import FakeEncoder, TempDirCase

import answer
import evidence
from answer import NO_EVIDENCE, answer_question, compose_answer, fetch_candidates, resolve_structure

RULE_A = [
    "가상 사내 휴가 규정 (테스트용 합성 예문)",
    "제7조(연간 휴가) ① 회사는 1년간 성실히 근무한 직원에게 12일의 휴가를 준다.",
    "② 근속 1년 미만 직원에게는 1개월 개근 시 1일의 휴가를 준다.",
    "1. 출장 기간은 근무한 것으로 본다",
    "③ 삭제",
    "제8조(휴가 신청) 직원은 휴가 3일 전까지 신청서를 낸다.",
    "② 긴급한 경우에는 당일 신청할 수 있다.",
    "부칙",
    "② 이 규정은 공포한 날부터 시행한다.",
]
RULE_B = [
    "② 다른 문서의 첫 행은 소속 조가 없다.",
    "제7조(다른 조) 다른 문서의 제7조이다.",
]


def rows(lines):
    return list(enumerate(lines, 1))


def cands(doc_lines, keys, doc_id="rule-a", version="v1"):
    structure = resolve_structure(rows(doc_lines))
    return [dict(doc_id=doc_id, version=version, line=line, fused_rank=rank, excerpt=doc_lines[line - 1],
                 **structure[line]) for rank, line in enumerate(keys, 1)]


def membership(structure, line):
    s = structure[line]
    return s["article"], s["paragraph"], s["item"]


class StructureTest(TempDirCase):
    def test_ans9_paragraph_and_item_inherit_article(self):
        s = resolve_structure(rows(RULE_A))
        self.assertEqual(membership(s, 1), (None, None, None))
        self.assertEqual(membership(s, 2), ("7", 1, None))
        self.assertEqual(s[2]["article_title"], "연간 휴가")
        self.assertEqual(membership(s, 3), ("7", 2, None))
        self.assertEqual(membership(s, 4), ("7", 2, "1"))
        self.assertEqual(membership(s, 5), ("7", 3, None))
        self.assertEqual(membership(s, 6), ("8", None, None))
        self.assertEqual(membership(s, 7), ("8", 2, None))

    def test_ans9_context_breaks_and_does_not_leak(self):
        s = resolve_structure(rows(RULE_A))
        self.assertEqual(membership(s, 8), (None, None, None))
        self.assertEqual(membership(s, 9), (None, None, None))  # '②' after 부칙: no article
        b = resolve_structure(rows(RULE_B))
        self.assertEqual(membership(b, 1), (None, None, None))
        self.assertEqual(membership(b, 2), ("7", None, None))
        self.assertEqual(b[2]["article_title"], "다른 조")

    def test_ans9_article_question_cites_paragraph_line(self):
        out = compose_answer("제8조에 따르면 긴급한 경우 당일 신청할 수 있나요?", cands(RULE_A, [9, 7]))
        [c] = out["citations"]
        self.assertEqual((c["line"], c["article"], c["paragraph"]), (7, "8", 2))
        self.assertEqual(c["excerpt"], RULE_A[6])
        self.assertEqual(out["checks"]["considered"][0]["rejected"], ["ARTICLE_MISMATCH", "PREDICATE_ABSENT"])

    def test_ans9_paragraph_line_of_other_article_is_rejected(self):
        out = compose_answer("제7조에 따르면 긴급한 경우 당일 신청할 수 있나요?", cands(RULE_A, [7]))
        self.assertEqual((out["status"], out["answer"]), ("no_evidence", NO_EVIDENCE))

    def test_bare_candidates_keep_v1_header_rule(self):
        bare = [{"doc_id": "rule-a", "version": "v1", "line": 3, "fused_rank": 1, "excerpt": RULE_A[2]}]
        out = compose_answer("제7조에 따르면 1년 미만 직원은 휴가를 며칠 받나요?", bare)
        self.assertEqual(out["status"], "no_evidence")


class CoverageTest(TempDirCase):
    def test_ans10_light_predicate_uses_coverage_and_best_line(self):
        q = "근속 1년 미만 직원은 1개월 개근하면 휴가가 며칠 생기나요?"
        out = compose_answer(q, cands(RULE_A, [2, 3]))
        self.assertEqual(out["checks"]["focus_mode"], "coverage")
        [c] = out["citations"]
        self.assertEqual((c["line"], c["article"], c["paragraph"]), (3, "7", 2))
        shares = {e["line"]: e["coverage"] for e in out["checks"]["coverage"]}
        self.assertGreater(shares[3], shares[2])

    def test_ans10_frame_noun_question_with_article(self):
        out = compose_answer("제7조에서 1년 미만 직원의 휴가 조건은 무엇인가요?", cands(RULE_A, [2, 3, 6]))
        self.assertEqual(out["checks"]["focus_mode"], "coverage")
        self.assertEqual([(c["line"], c["paragraph"]) for c in out["citations"]], [(3, 2)])

    def test_ans10_low_coverage_refuses(self):
        out = compose_answer("육아휴직 기간은 며칠 생기나요?", cands(RULE_A, [2, 3]))
        self.assertEqual((out["status"], out["answer"], out["citations"]), ("no_evidence", NO_EVIDENCE, []))
        self.assertTrue(all("LOW_COVERAGE" in c["rejected"] for c in out["checks"]["considered"]))

    def test_ans10_one_char_stem_is_not_a_free_pass(self):
        # v1 extracted no predicate from '받나요' and accepted the first line with no check
        out = compose_answer("야간 근무 수당은 몇 퍼센트 더 받나요?", cands(RULE_A, [2]))
        self.assertEqual(out["status"], "no_evidence")
        self.assertIn("퍼센트", out["checks"]["terms"])

    def test_ans10_no_terms_needs_named_article(self):
        out = compose_answer("무엇을 정하나요?", cands(RULE_A, [2, 3]))
        self.assertEqual((out["checks"]["focus_mode"], out["checks"]["terms"]), ("coverage", []))
        self.assertEqual(out["status"], "no_evidence")
        named = compose_answer("제8조는 무엇을 정하나요?", cands(RULE_A, [2, 6]))
        self.assertEqual([(c["line"], c["article"]) for c in named["citations"]], [(6, "8")])

    def test_contentful_focus_still_exact(self):
        out = compose_answer("직원은 휴가를 언제까지 반납해야 하나요?", cands(RULE_A, [6, 2, 3]))
        self.assertEqual((out["checks"]["focus_mode"], out["checks"]["predicate"]), ("exact", "반납"))
        self.assertEqual(out["status"], "no_evidence")

    def test_focus_parsing(self):
        self.assertEqual(answer.question_focus("새 판은 며칠 안에 등록해야 하나요?"), ("등록", "exact"))
        self.assertEqual(answer.question_focus("휴가가 며칠 생기나요?"), (None, "coverage"))
        self.assertEqual(answer.question_focus("휴게시간은 최소 몇 분인가요?"), ("휴게시간", "exact"))
        self.assertEqual(answer.question_focus("승인이 필요한가요?"), (None, "coverage"))
        self.assertEqual(answer.question_focus("발생 조건은 무엇인가요?"), (None, "coverage"))


class FetchStructureTest(TempDirCase):
    def setUp(self):
        super().setUp()
        self.path = self.tmp / "rules.db"
        db = sqlite3.connect(self.path)
        for doc_id, lines in (("rule-a", RULE_A), ("rule-b", RULE_B)):
            src = self.tmp / f"{doc_id}.txt"
            src.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
            evidence.register(db, doc_id, src)
        db.close()
        self.db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, isolation_level=None)
        self.version = {d: v for d, v in self.db.execute("SELECT DISTINCT doc_id, version FROM evidence")}

    def tearDown(self):
        self.db.close()
        super().tearDown()

    def test_ans9_fetch_attaches_membership_per_document(self):
        fused = [{"doc_id": "rule-b", "version": self.version["rule-b"], "line": 1, "fused_rank": 1},
                 {"doc_id": "rule-a", "version": self.version["rule-a"], "line": 3, "fused_rank": 2},
                 {"doc_id": "rule-a", "version": self.version["rule-a"], "line": 9, "fused_rank": 3}]
        out = fetch_candidates(self.db, fused)
        self.assertEqual([(c["article"], c["paragraph"]) for c in out], [(None, None), ("7", 2), (None, None)])
        self.assertEqual([c["excerpt"] for c in out], [RULE_B[0], RULE_A[2], RULE_A[8]])
        self.assertFalse(self.db.in_transaction)

    def test_ans9_end_to_end_excerpt_bytes(self):
        q = "제7조에 따르면 근속 1년 미만 직원은 1개월 개근하면 휴가를 며칠 받나요?"
        vectors = {"query: " + q: [1, 0, 0, 0, 0, 0, 0, 0], "passage: " + RULE_A[2]: [1, 0, 0, 0, 0, 0, 0, 0]}
        out = answer_question(self.db, FakeEncoder(vectors), q)
        [c] = out["citations"]
        self.assertEqual((c["doc_id"], c["line"], c["article"], c["paragraph"]), ("rule-a", 3, "7", 2))
        row = self.db.execute("SELECT excerpt FROM evidence WHERE doc_id='rule-a' AND line=3").fetchone()
        self.assertEqual(c["excerpt"].encode("utf-8"), row[0].encode("utf-8"))
        self.assertEqual(out["answer"], RULE_A[2])
