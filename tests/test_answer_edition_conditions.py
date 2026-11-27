"""Isolated regressions for answer.py: edition-aware selection, material conditions, conservative
paraphrase. Synthetic documents only (no pilot fixtures). Standard library only."""

import importlib.util
import sqlite3
import sys
import types
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _install_stubs_if_missing():
    """answer.py imports search modules that compose_answer/fetch_candidates never call.
    Stub them only when the real modules are not importable (e.g. a bare copy of answer.py)."""
    class SearchFailure(Exception):
        def __init__(self, code, message, **kwargs):
            super().__init__(message)
            self.code, self.kwargs = code, kwargs

    def _unused(*_a, **_k):
        raise AssertionError("not used in these tests")

    stubs = {
        "cli_output": {"emit_json": _unused, "emit_text": _unused},
        "hybrid_search": {"hybrid_search": _unused, "load_encoder": _unused, "open_readonly": _unused},
        "lexical_search": {"index_status": _unused, "require_index": _unused},
        "search_errors": {"SearchFailure": SearchFailure, "new_trace_id": lambda: "trace-test"},
    }
    for name, attrs in stubs.items():
        if name not in sys.modules and importlib.util.find_spec(name) is None:
            module = types.ModuleType(name)
            for key, value in attrs.items():
                setattr(module, key, value)
            sys.modules[name] = module


_install_stubs_if_missing()
import answer  # noqa: E402


def cand(doc, line, excerpt, rank, version="v-hash", edition=None, **extra):
    c = {"doc_id": doc, "version": version, "line": line, "fused_rank": rank, "excerpt": excerpt}
    if edition is not None:
        c["edition"] = edition
    c.update(extra)
    return c


NEW = "제3조(환불) 환불은 구매일로부터 14일 이내에 신청할 수 있다."
OLD = "제3조(환불) 환불은 구매일로부터 7일 이내에 신청할 수 있다."
OLDER = "제3조(환불) 환불은 구매일로부터 3일 이내에 신청할 수 있다."
ASK = "환불은 며칠 이내에 신청할 수 있나요?"


def editions_by_year():
    fam = "환불 약관"
    return [cand("doc-a", 2, NEW, 1, edition={"year": 2024, "family": fam}),
            cand("doc-b", 2, OLD, 2, edition={"year": 2023, "family": fam})]


class EditionRequestParsing(unittest.TestCase):
    def test_explicit_requests(self):
        self.assertEqual(answer.edition_request("2023년판 기준 " + ASK)["years"], [2023])
        self.assertEqual(answer.edition_request("현행 약관상 " + ASK)["status"], "current")
        self.assertEqual(answer.edition_request("개정 전 약관에서 " + ASK)["status"], "old")
        self.assertEqual(answer.edition_request("구판 기준 " + ASK)["status"], "old")
        self.assertTrue(answer.edition_request("현행 약관과 구판 약관에서 " + ASK)["ambiguous"])
        self.assertTrue(answer.edition_request("2022년판과 2023년판의 " + ASK)["ambiguous"])

    def test_negative_controls_are_not_edition_requests(self):
        for q in ("서류는 3년 동안 보관해야 하나요?", "2023년에 가입한 회원은 환불을 받을 수 있나요?",
                  "연구 규정에 따르면 보고서는 언제 제출하나요?", "최신 정보를 받으려면 어떻게 하나요?", ASK):
            self.assertIsNone(answer.edition_request(q), q)


class EditionSelection(unittest.TestCase):
    def test_year_request_picks_matching_edition_even_when_ranked_lower(self):
        r = answer.compose_answer("2023년판 기준 " + ASK, editions_by_year())
        self.assertEqual(r["status"], "answered")
        self.assertEqual(r["citations"][0]["doc_id"], "doc-b")
        self.assertIn("EDITION_MISMATCH", r["checks"]["considered"][0]["rejected"])

    def test_current_and_old_requests_use_trusted_years_within_family(self):
        r = answer.compose_answer("현행 약관상 " + ASK, editions_by_year())
        self.assertEqual(r["citations"][0]["doc_id"], "doc-a")
        r = answer.compose_answer("개정 전 약관에서 " + ASK, editions_by_year())
        self.assertEqual(r["citations"][0]["doc_id"], "doc-b")

    def test_unspecified_question_prefers_current_and_rejects_superseded(self):
        old_first = list(reversed(editions_by_year()))
        old_first[0]["fused_rank"], old_first[1]["fused_rank"] = 1, 2
        r = answer.compose_answer(ASK, old_first)
        self.assertEqual(r["citations"][0]["doc_id"], "doc-a")
        self.assertIn("EDITION_SUPERSEDED", r["checks"]["considered"][0]["rejected"])

    def test_current_edition_beyond_pool_is_still_found(self):
        cands = [cand("doc-b", 2, OLD, 1, edition={"year": 2023, "family": "환불 약관"})]
        cands += [cand(f"noise-{i}", 1, "회원 등급은 매월 갱신된다.", i) for i in range(2, 7)]
        cands.append(cand("doc-a", 2, NEW, 7, edition={"year": 2024, "family": "환불 약관"}))
        r = answer.compose_answer("현행 약관상 " + ASK, cands, pool=2)
        self.assertEqual(r["citations"][0]["doc_id"], "doc-a")
        self.assertEqual(r["checks"]["pool"], "all")

    def test_missing_edition_fails_closed_when_requested(self):
        cands = [cand("doc-a", 2, NEW, 1), cand("doc-b", 2, OLD, 2)]
        for q in ("현행 약관상 " + ASK, "2023년판 기준 " + ASK, "구판 기준 " + ASK):
            r = answer.compose_answer(q, cands)
            self.assertEqual(r["status"], "no_evidence", q)
            self.assertIn("EDITION_UNKNOWN", r["checks"]["considered"][0]["rejected"])

    def test_hash_versions_never_order_editions(self):
        cands = [cand("doc-a", 2, NEW, 1, version="ffff9999"), cand("doc-b", 2, OLD, 2, version="00000001")]
        self.assertEqual(answer.compose_answer("현행 약관상 " + ASK, cands)["status"], "no_evidence")
        r = answer.compose_answer(ASK, cands)  # no edition request, no edition info: unchanged behaviour
        self.assertEqual(r["citations"][0]["doc_id"], "doc-a")
        self.assertEqual(r["checks"]["pool"], 5)

    def test_single_dated_edition_is_not_assumed_current(self):
        cands = [cand("doc-a", 2, NEW, 1, edition={"year": 2024, "family": "환불 약관"})]
        r = answer.compose_answer("현행 약관상 " + ASK, cands)
        self.assertEqual(r["status"], "no_evidence")

    def test_several_old_editions_are_ambiguous_for_generic_old_request(self):
        fam = "환불 약관"
        cands = [cand("doc-a", 2, NEW, 1, edition={"year": 2024, "family": fam}),
                 cand("doc-b", 2, OLD, 2, edition={"year": 2023, "family": fam}),
                 cand("doc-c", 2, OLDER, 3, edition={"year": 2021, "family": fam})]
        r = answer.compose_answer("구판 기준 " + ASK, cands)
        self.assertEqual(r["status"], "no_evidence")
        self.assertTrue(r["checks"]["edition_ambiguous"])
        r = answer.compose_answer("2021년판 기준 " + ASK, cands)
        self.assertEqual(r["citations"][0]["doc_id"], "doc-c")

    def test_ambiguous_request_fails_closed(self):
        r = answer.compose_answer("현행 약관과 구판 약관에서 " + ASK, editions_by_year())
        self.assertEqual(r["status"], "no_evidence")
        self.assertIn("EDITION_REQUEST_AMBIGUOUS", r["checks"]["considered"][0]["rejected"])

    def test_explicit_status_beats_absent_year(self):
        cands = [cand("doc-a", 2, NEW, 2, edition={"status": "current"}),
                 cand("doc-b", 2, OLD, 1, edition={"status": "superseded"})]
        self.assertEqual(answer.compose_answer("현행 약관상 " + ASK, cands)["citations"][0]["doc_id"], "doc-a")
        self.assertEqual(answer.compose_answer("구판 기준 " + ASK, cands)["citations"][0]["doc_id"], "doc-b")

    def test_edition_words_are_not_coverage_terms(self):
        r = answer.compose_answer("2023년판 환불하려면 어떤 절차가 필요한가요?",
                                  [cand("doc-b", 5, "환불은 고객센터에 신청서를 제출하여야 한다.", 1,
                                        edition={"year": 2023})])
        self.assertEqual(r["checks"]["terms"], ["환불하려면"])
        self.assertEqual(r["status"], "answered")


def make_db(rows):
    db = sqlite3.connect(":memory:", isolation_level=None)
    db.execute("CREATE TABLE evidence (doc_id TEXT, line INTEGER, version TEXT, excerpt TEXT)")
    db.executemany("INSERT INTO evidence VALUES (?, ?, ?, ?)", rows)
    return db


HEADER_ROWS = [
    ("doc-a", 1, "9f3c", "환불 약관 [시행 2024. 1. 1.] [현행]"),
    ("doc-a", 2, "9f3c", NEW),
    ("doc-b", 1, "0a1b", "환불 약관 (2023년판) [폐지]"),
    ("doc-b", 2, "0a1b", OLD),
    ("doc-c", 1, "77aa", "답변: 2023년판부터 환불은 7일 이내에 신청할 수 있습니다."),
    ("doc-d", 1, "88bb", "이 약관은 2022년판이다."),
    ("doc-d", 2, "88bb", "환불은 3일 이내에 신청할 수 있다."),
]


class HeaderEditionsThroughFetch(unittest.TestCase):
    def setUp(self):
        self.db = make_db(HEADER_ROWS)
        self.fused = [{"doc_id": "doc-a", "version": "9f3c", "line": 2, "fused_rank": 1},
                      {"doc_id": "doc-b", "version": "0a1b", "line": 2, "fused_rank": 2}]

    def tearDown(self):
        self.db.close()

    def test_header_edition_attached_in_same_snapshot(self):
        out = answer.fetch_candidates(self.db, self.fused)
        self.assertFalse(self.db.in_transaction)
        a, b = out
        self.assertEqual((a["article"], a["article_title"], a["excerpt"]), ("3", "환불", NEW))
        self.assertEqual((a["edition"]["status"], a["edition"]["effective_year"]), ("current", 2024))
        self.assertEqual((b["edition"]["status"], b["edition"]["year"]), ("old", 2023))
        self.assertEqual(a["edition"]["family"], b["edition"]["family"])
        self.assertEqual(answer.compose_answer("현행 약관상 " + ASK, out)["citations"][0]["doc_id"], "doc-a")
        self.assertEqual(answer.compose_answer("구판 기준 " + ASK, out)["citations"][0]["doc_id"], "doc-b")
        self.assertEqual(answer.compose_answer("2023년판 기준 " + ASK, out)["citations"][0]["doc_id"], "doc-b")
        self.assertEqual(answer.compose_answer("2024년 기준 " + ASK, out)["citations"][0]["doc_id"], "doc-a")
        self.assertEqual(answer.compose_answer(ASK, out)["citations"][0]["doc_id"], "doc-a")

    def test_answer_or_sentence_lines_are_not_trusted_headers(self):
        out = answer.fetch_candidates(self.db, [
            {"doc_id": "doc-c", "version": "77aa", "line": 1, "fused_rank": 1},
            {"doc_id": "doc-d", "version": "88bb", "line": 2, "fused_rank": 2}])
        self.assertNotIn("edition", out[0])
        self.assertNotIn("edition", out[1])

    def test_metadata_conflicting_with_header_fails_closed(self):
        fused = [dict(self.fused[1], edition={"year": 2024, "family": "환불 약관"})]
        out = answer.fetch_candidates(self.db, fused)
        self.assertTrue(out[0]["edition"]["conflict"])
        r = answer.compose_answer("2024년판 기준 " + ASK, out)
        self.assertEqual(r["status"], "no_evidence")
        self.assertIn("EDITION_AMBIGUOUS", r["checks"]["considered"][0]["rejected"])

    def test_version_verification_preserved(self):
        with self.assertRaises(answer.SearchFailure):
            answer.fetch_candidates(self.db, [dict(self.fused[0], version="stale")])
        self.assertFalse(self.db.in_transaction)

    def test_document_without_header_unchanged(self):
        db = make_db([("doc-x", 1, "h1", NEW)])
        try:
            out = answer.fetch_candidates(db, [{"doc_id": "doc-x", "version": "h1", "line": 1, "fused_rank": 1}])
        finally:
            db.close()
        self.assertEqual(out, [{"doc_id": "doc-x", "version": "h1", "line": 1, "fused_rank": 1, "excerpt": NEW,
                                "article": "3", "paragraph": None, "item": None, "article_title": "환불"}])


class MaterialConditions(unittest.TestCase):
    def check(self, question, lines, expect):
        cands = [cand(f"d{i}", i, text, i) for i, text in enumerate(lines, 1)]
        r = answer.compose_answer(question, cands)
        if expect is None:
            self.assertEqual(r["status"], "no_evidence", question)
            self.assertTrue(any("CONDITION_UNSUPPORTED" in c["rejected"] for c in r["checks"]["considered"]))
        else:
            self.assertEqual(r["status"], "answered", question)
            self.assertEqual(r["citations"][0]["excerpt"], lines[expect], question)
        return r

    def test_loss_is_not_damage(self):
        damage = "카드 훼손 시 재발급 수수료는 5천원이다."
        both = "카드 분실 또는 훼손 시 재발급 수수료는 5천원이다."
        loss = "카드 분실 시 재발급 수수료는 1만원이다."
        self.check("카드를 분실한 경우 재발급 수수료는 얼마인가요?", [damage], None)
        self.check("카드를 분실한 경우 재발급 수수료는 얼마인가요?", [damage, both], 1)
        self.check("카드가 훼손된 경우 재발급 수수료는 얼마인가요?", [loss], None)

    def test_absence_requires_absence_evidence(self):
        self.check("팀장이 부재 중일 때 결재는 누가 하나요?",
                   ["결재는 팀장이 한다.", "팀장 부재 시에는 차석자가 결재를 대리한다."], 1)

    def test_delegation_requires_delegation_evidence(self):
        self.check("결재 권한을 위임할 수 있나요?", ["결재 권한은 부서장에게 있다."], None)

    def test_refusal_and_exception(self):
        self.check("신청이 반려되는 경우 다시 신청할 수 있나요?",
                   ["신청은 언제든지 다시 할 수 있다.", "신청이 반려된 경우에는 30일이 지난 후 다시 신청할 수 있다."], 1)
        self.check("환불 제외 대상은 무엇인가요?",
                   ["환불은 구매일로부터 7일 이내에 가능하다.", "다만, 사용한 상품은 환불 대상에서 제외한다."], 1)

    def test_medium(self):
        self.check("이메일로 해지 신청을 할 수 있나요?",
                   ["해지 신청은 서면으로 하여야 한다.", "해지 신청은 서면 또는 전자우편으로 할 수 있다."], 1)
        self.check("우편으로 해지 신청을 할 수 있나요?", ["해지 신청은 전자우편으로 할 수 있다."], None)

    def test_condition_negative_controls(self):
        self.assertEqual(answer.material_conditions("전화번호를 변경하려면 어떻게 하나요?"), [])
        self.assertEqual(answer.material_conditions("대리점에서 교환할 수 있나요?"), [])
        self.assertEqual(answer.material_conditions(ASK), [])
        self.assertEqual(answer.material_conditions("전자우편으로 보내도 되나요?"), ["medium_electronic"])


class ConservativeParaphrase(unittest.TestCase):
    def ask(self, question, line):
        return answer.compose_answer(question, [cand("d1", 1, line, 1)])

    def test_verb_stem_synonym_and_spacing(self):
        line = "환불은 고객센터에 신청서를 제출하여야 한다."
        self.assertEqual(self.ask("환불하려면 어떤 절차가 필요한가요?", line)["status"], "answered")
        self.assertEqual(self.ask("환급하려면 어떤 절차가 필요한가요?", line)["status"], "answered")
        self.assertEqual(self.ask("개인정보 열람을 요청하려면 어떤 절차가 필요한가요?",
                                  "개인 정보의 열람 요청은 서면으로 한다.")["status"], "answered")

    def test_negative_controls(self):
        self.assertEqual(self.ask("해제하려면 어떤 절차가 필요한가요?",
                                  "계약의 해지는 서면으로 통지하여야 한다.")["status"], "no_evidence")
        self.assertEqual(self.ask("철회하려면 어떤 절차가 필요한가요?",
                                  "주문의 취소는 마이페이지에서 할 수 있다.")["status"], "no_evidence")
        self.assertEqual(answer.term_variants("기한"), {"기한"})
        self.assertEqual(answer.term_variants("최대한"), {"최대한"})
        self.assertEqual(answer.term_variants("해지하면"), {"해지하면", "해지", "해약"})


class PreservedContracts(unittest.TestCase):
    def test_citation_shape_and_pool(self):
        r = answer.compose_answer(ASK, [cand("d1", 2, NEW, 1, article="3", paragraph=None, item=None)])
        self.assertEqual(set(r["citations"][0]), {"doc_id", "version", "line", "fused_rank", "excerpt",
                                                  "article", "paragraph", "item"})
        self.assertEqual(r["citations"][0]["excerpt"], NEW)
        noise = [cand(f"n{i}", 1, "회원 등급은 매월 갱신된다.", i) for i in range(1, 6)]
        r = answer.compose_answer(ASK, noise + [cand("d1", 2, NEW, 6)])
        self.assertEqual((r["status"], r["checks"]["pool"]), ("no_evidence", 5))
        with self.assertRaises(ValueError):
            answer.compose_answer(ASK, [], pool=0)

    def test_article_filter_still_applies(self):
        r = answer.compose_answer("제4조에 따르면 " + ASK, [cand("d1", 2, NEW, 1)])
        self.assertIn("ARTICLE_MISMATCH", r["checks"]["considered"][0]["rejected"])


if __name__ == "__main__":
    unittest.main()
