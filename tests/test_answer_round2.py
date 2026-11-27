"""Round-2 regressions for the answer stage on synthetic lines (no real documents, no final eval).

False acceptance: alternative-when-impossible, absence bound to its actor, different modified object.
False refusal: paraphrased focus verbs, deadline frames, plain 언제 answered by an event, aspect nouns,
counted lists. Edition: explicit single year in typical header/title formats."""

import unittest

import helpers  # noqa: F401  (puts src/ on sys.path)

import answer
from answer import NO_EVIDENCE, compose_answer, document_edition, edition_request


def cands(*texts, doc="synthetic-doc", version="v1"):
    return [{"doc_id": doc, "version": version, "line": i, "fused_rank": i, "excerpt": t}
            for i, t in enumerate(texts, 1)]


class AlternativeTest(unittest.TestCase):
    Q = "출입증에 정상적으로 표시할 수 없는 경우에는 어떻게 하나요?"
    NORMAL = "출입증에는 소속과 성명을 표시한다."
    ALT = "출입증에 표시할 수 없는 경우에는 별지에 기재하여 첨부한다."

    def test_normal_rule_is_not_evidence_for_the_alternative(self):
        out = compose_answer(self.Q, cands(self.NORMAL))
        self.assertEqual((out["status"], out["answer"]), ("no_evidence", NO_EVIDENCE))
        self.assertIn("alternative", out["checks"]["conditions"])
        self.assertIn("CONDITION_UNSUPPORTED", out["checks"]["considered"][0]["rejected"])

    def test_alternative_line_is_cited_verbatim(self):
        out = compose_answer(self.Q, cands(self.NORMAL, self.ALT))
        self.assertEqual(out["status"], "answered")
        self.assertEqual(out["citations"][0]["excerpt"], self.ALT)
        self.assertEqual(out["answer"], self.ALT)

    def test_prohibition_without_fallback_is_not_alternative(self):
        out = compose_answer(self.Q, cands("표시할 수 없는 물품은 출입증에 기재할 수 없다."))
        self.assertEqual(out["status"], "no_evidence")

    def test_instead_after_inability_is_not_delegation(self):
        conditions = answer.material_conditions("표시할 수 없으면 대신 무엇을 하나요?")
        self.assertIn("alternative", conditions)
        self.assertNotIn("delegation", conditions)
        self.assertIn("delegation", answer.material_conditions("팀장이 부재하면 누가 대신 결재하나요?"))


class AbsenceActorTest(unittest.TestCase):
    LEADER = "팀장이 부재하면 부팀장이 결재한다."
    BOTH = "팀장과 부팀장이 모두 부재하면 본부장이 결재한다."

    def test_leader_absent(self):
        q = "팀장이 부재하면 누가 결재하나요?"
        self.assertEqual(compose_answer(q, cands(self.BOTH, self.LEADER))["citations"][0]["excerpt"], self.LEADER)
        out = compose_answer(q, cands(self.BOTH))
        self.assertEqual(out["status"], "no_evidence")
        self.assertIn("ABSENCE_ACTOR_MISMATCH", out["checks"]["considered"][0]["rejected"])

    def test_deputy_also_absent(self):
        q = "부팀장도 자리에 없으면 누가 결재하나요?"
        self.assertEqual(compose_answer(q, cands(self.LEADER))["status"], "no_evidence")
        out = compose_answer(q, cands(self.LEADER, self.BOTH))
        self.assertEqual(out["citations"][0]["excerpt"], self.BOTH)

    def test_both_absent(self):
        q = "팀장과 부팀장이 모두 부재하면 누가 결재하나요?"
        self.assertEqual(compose_answer(q, cands(self.LEADER))["status"], "no_evidence")
        self.assertEqual(compose_answer(q, cands(self.BOTH))["status"], "answered")

    def test_actor_named_by_article_title(self):
        line = "제7조(부서장의 직무대행) 부재 시에는 차석이 결재한다."
        self.assertEqual(compose_answer("부서장이 부재하면 누가 결재하나요?", cands(line))["status"], "answered")
        self.assertEqual(compose_answer("팀장이 부재하면 누가 결재하나요?", cands(line))["status"], "no_evidence")

    def test_binding_extraction(self):
        self.assertEqual(answer.absence_binding(self.LEADER), (True, {"팀장"}, False))
        self.assertEqual(answer.absence_binding(self.BOTH), (True, {"팀장", "부팀장"}, True))
        self.assertEqual(answer.absence_binding("출입증을 발급한다."), (False, set(), False))


class ModifierTest(unittest.TestCase):
    def test_temporary_vs_electronic_pass(self):
        q = "임시 출입증을 분실하면 어떻게 하나요?"
        electronic = "전자 출입증을 분실하면 즉시 보안팀에 신고한다."
        temporary = "임시 출입증을 분실하면 발급 부서에 분실 확인서를 제출한다."
        out = compose_answer(q, cands(electronic))
        self.assertEqual(out["status"], "no_evidence")
        self.assertIn("MODIFIER_MISMATCH", out["checks"]["considered"][0]["rejected"])
        self.assertEqual(compose_answer(q, cands(electronic, temporary))["citations"][0]["excerpt"], temporary)

    def test_compound_forms(self):
        q = "임시출입증을 분실하면 어떻게 하나요?"
        self.assertEqual(compose_answer(q, cands("전자출입증을 분실하면 즉시 보안팀에 신고한다."))["status"],
                         "no_evidence")
        self.assertEqual(compose_answer(q, cands("임시출입증을 분실하면 즉시 보안팀에 신고한다."))["status"],
                         "answered")

    def test_unmodified_question_still_answers(self):
        out = compose_answer("출입증을 분실하면 어떻게 하나요?", cands("전자 출입증을 분실하면 즉시 보안팀에 신고한다."))
        self.assertEqual(out["status"], "answered")


class IncidentBindingTest(unittest.TestCase):
    """Shared response verbs ('알려야' ~ '통보한다') must not carry one incident onto another's rule."""
    FIRE_Q = "화재가 발생하면 누구에게 알려야 하나요?"
    LEAK_Q = "개인정보가 유출되면 누구에게 알려야 하나요?"
    FIRE = "화재가 발생하면 즉시 방재센터에 통보한다."
    LEAK = "개인정보 유출이 발생하면 즉시 보안팀에 통보한다."

    def test_fire_question_rejects_leak_row(self):
        out = compose_answer(self.FIRE_Q, cands(self.LEAK))
        self.assertEqual((out["status"], out["answer"]), ("no_evidence", NO_EVIDENCE))
        self.assertIn("incident_fire", out["checks"]["conditions"])
        self.assertIn("CONDITION_UNSUPPORTED", out["checks"]["considered"][0]["rejected"])

    def test_fire_question_accepts_fire_row(self):
        out = compose_answer(self.FIRE_Q, cands(self.LEAK, self.FIRE))
        self.assertEqual(out["status"], "answered")
        self.assertEqual(out["citations"][0]["excerpt"], self.FIRE)

    def test_leak_question_rejects_fire_row(self):
        out = compose_answer(self.LEAK_Q, cands(self.FIRE))
        self.assertEqual(out["status"], "no_evidence")
        self.assertIn("CONDITION_UNSUPPORTED", out["checks"]["considered"][0]["rejected"])

    def test_leak_question_accepts_leak_row(self):
        out = compose_answer(self.LEAK_Q, cands(self.FIRE, self.LEAK))
        self.assertEqual(out["status"], "answered")
        self.assertEqual(out["citations"][0]["excerpt"], self.LEAK)

    def test_question_without_incident_is_unchanged(self):
        out = compose_answer("분실 사실은 누구에게 알려야 하나요?", cands("분실 사실을 안 사람은 보안팀에 통보한다."))
        self.assertEqual(out["status"], "answered")
        self.assertNotIn("incident_fire", out["checks"]["conditions"])
        self.assertNotIn("incident_leak", out["checks"]["conditions"])

    def test_triggers_are_narrow(self):
        self.assertNotIn("incident_fire", answer.material_conditions("발급이 불가능하면 어떻게 하나요?"))
        self.assertIn("incident_fire", answer.material_conditions("불이 나면 어디로 대피하나요?"))
        self.assertIn("incident_leak", answer.material_conditions("가스가 누출되면 어떻게 하나요?"))


class ForgedObjectTest(unittest.TestCase):
    """A forged/counterfeit credential is a restricted status, not the ordinary credential of that name."""
    PAPER = "종이 출입증을 발견하면 보안팀에 반납한다."
    FORGED = "위조된 출입증을 발견하면 즉시 회수하고 보안팀에 신고한다."

    def test_forged_question_rejects_ordinary_paper_row(self):
        out = compose_answer("위조된 출입증을 발견하면 어떻게 하나요?", cands(self.PAPER))
        self.assertEqual((out["status"], out["answer"]), ("no_evidence", NO_EVIDENCE))
        self.assertIn("status_forged", out["checks"]["conditions"])
        self.assertIn("CONDITION_UNSUPPORTED", out["checks"]["considered"][0]["rejected"])

    def test_forged_question_accepts_forged_row(self):
        out = compose_answer("위조된 출입증을 발견하면 어떻게 하나요?", cands(self.PAPER, self.FORGED))
        self.assertEqual(out["status"], "answered")
        self.assertEqual(out["citations"][0]["excerpt"], self.FORGED)

    def test_counterfeit_question_rejects_ordinary_paper_row(self):
        out = compose_answer("가짜 출입증을 발견하면 어떻게 하나요?", cands(self.PAPER))
        self.assertEqual(out["status"], "no_evidence")
        self.assertIn("CONDITION_UNSUPPORTED", out["checks"]["considered"][0]["rejected"])

    def test_counterfeit_question_accepts_forged_row(self):
        out = compose_answer("가짜 출입증을 발견하면 어떻게 하나요?", cands(self.PAPER, self.FORGED))
        self.assertEqual(out["status"], "answered")
        self.assertEqual(out["citations"][0]["excerpt"], self.FORGED)

    def test_ordinary_question_is_unchanged(self):
        out = compose_answer("종이 출입증을 발견하면 어떻게 하나요?", cands(self.PAPER))
        self.assertEqual(out["status"], "answered")
        self.assertNotIn("status_forged", out["checks"]["conditions"])
        self.assertNotIn("status_forged", answer.material_conditions("출입증을 모조리 회수하나요?"))


class FocusParaphraseTest(unittest.TestCase):
    def assert_answers(self, question, line, *others):
        out = compose_answer(question, cands(*others, line))
        self.assertEqual(out["status"], "answered", (question, out["checks"]["considered"]))
        self.assertEqual(out["citations"][0]["excerpt"], line)
        return out

    def test_return(self):
        self.assert_answers("빌린 노트북은 언제까지 돌려줘야 하나요?", "대여한 노트북은 7일 이내에 반납한다.")

    def test_notify(self):
        self.assert_answers("분실 사실은 누구에게 알려야 하나요?", "분실 사실을 안 사람은 보안팀에 통보한다.")

    def test_retrieval_deadline(self):
        q = "출입증 회수 기한은 며칠인가요?"
        out = self.assert_answers(q, "퇴직자의 출입증은 퇴직일부터 3일 이내에 회수한다.")
        self.assertEqual(out["checks"]["deadline_kind"], "strict")
        missing = compose_answer(q, cands("퇴직자의 출입증은 보안팀이 회수한다."))
        self.assertEqual(missing["status"], "no_evidence")
        self.assertIn("NO_DURATION", missing["checks"]["considered"][0]["rejected"])

    def test_who_permits(self):
        self.assert_answers("외부인 출입은 누가 허락하나요?", "외부인의 출입은 보안책임자가 승인한다.")

    def test_exchange(self):
        self.assert_answers("훼손된 출입증은 새것으로 바꿀 수 있나요?", "훼손된 출입증은 보안팀에서 교환할 수 있다.")

    def test_shape(self):
        self.assert_answers("출입증은 어떤 모양인가요?", "출입증은 가로 8cm, 세로 5cm의 직사각형 형태이다.")

    def test_two_kinds(self):
        self.assertNotIn("가지", answer.question_terms("출입증 발급에 필요한 서류 두 가지는 무엇인가요?"))
        self.assert_answers("출입증 발급에 필요한 서류 두 가지는 무엇인가요?",
                            "출입증 발급 서류는 신분증 사본과 재직증명서이다.")


class WhenTest(unittest.TestCase):
    def test_plain_when_accepts_event(self):
        out = compose_answer("출입증은 언제 반납하나요?", cands("퇴직하는 경우 출입증을 반납한다."))
        self.assertEqual(out["status"], "answered")
        self.assertEqual(out["checks"]["deadline_kind"], "event")

    def test_plain_when_needs_some_time(self):
        out = compose_answer("출입증은 언제 반납하나요?", cands("출입증은 보안팀에 반납한다."))
        self.assertEqual(out["status"], "no_evidence")
        self.assertIn("NO_TIME", out["checks"]["considered"][0]["rejected"])

    def test_until_when_still_needs_deadline(self):
        out = compose_answer("출입증은 언제까지 반납해야 하나요?", cands("퇴직하는 경우 출입증을 반납한다."))
        self.assertEqual(out["status"], "no_evidence")
        self.assertIn("NO_DURATION", out["checks"]["considered"][0]["rejected"])

    def test_kinds(self):
        self.assertEqual(answer.deadline_request("며칠 안에 등록하나요?"), "strict")
        self.assertEqual(answer.deadline_request("반납 기한이 있나요?"), "strict")
        self.assertEqual(answer.deadline_request("언제 신고하나요?"), "event")
        self.assertIsNone(answer.deadline_request("언제든지 열람할 수 있나요?"))
        self.assertIsNone(answer.deadline_request("기한 연장은 누구에게 신청하나요?"))


BODY = (2, "제1조(목적) 이 지침은 출입 관리 절차를 정한다.")


class HeaderEditionTest(unittest.TestCase):
    def edition(self, title):
        return document_edition([(1, title), BODY])

    def test_title_suffix_old_edition(self):
        ed = self.edition("제목: 출입관리 지침 (2023년 구판)")
        self.assertEqual((ed["year"], ed["status"], ed["family"], ed["conflict"]), (2023, "old", "출입관리지침", False))

    def test_typical_title_formats(self):
        for title in ("출입관리 지침 (2024년판)", "출입관리 지침 [2024]", "2024년 출입관리 지침", "출입관리 지침 2024",
                      "# 출입관리 지침 (2024)", "제목: 출입관리 지침 2024년 개정판", "【제목】 출입관리 지침 (2024년도)"):
            with self.subTest(title=title):
                ed = self.edition(title)
                self.assertEqual((ed["year"], ed["family"], ed["conflict"]), (2024, "출입관리지침", False))

    def test_no_year_and_conflict(self):
        self.assertIsNone(self.edition("출입관리 지침"))
        unknown = self.edition("출입관리 지침 (현행)")
        self.assertEqual((unknown["year"], unknown["status"]), (None, "current"))
        conflict = self.edition("2023년 출입관리 지침 (2024년 개정판)")
        self.assertTrue(conflict["conflict"])
        self.assertIsNone(conflict["year"])

    def test_dated_brackets_are_not_edition_years(self):
        ed = self.edition("출입관리 지침 (2024.1.1. 시행)")
        self.assertEqual((ed["year"], ed["effective_year"]), (None, 2024))

    def test_metadata_precedence_kept(self):
        header = self.edition("출입관리 지침 (2023년 구판)")
        merged = answer.merge_edition({"year": 2024, "status": "current"}, header)
        self.assertEqual((merged["year"], merged["status"], merged["conflict"]), (2024, "current", True))

    def test_request_and_selection(self):
        self.assertEqual(edition_request("2023년 구판에 따르면 며칠 안에 반납하나요?"),
                         {"years": [2023], "status": "old", "ambiguous": False})
        old = dict(cands("제5조(반납) 출입증은 퇴직일부터 7일 이내에 반납한다.", doc="pass-old")[0],
                   edition=self.edition("출입관리 지침 (2023년 구판)"))
        new = dict(cands("제5조(반납) 출입증은 퇴직일부터 3일 이내에 반납한다.", doc="pass-new")[0],
                   edition=self.edition("출입관리 지침 (2024년판)"))
        out = compose_answer("2023년 구판에 따르면 출입증은 며칠 안에 반납하나요?", [new, old])
        self.assertEqual(out["status"], "answered")
        self.assertEqual(out["citations"][0]["doc_id"], "pass-old")
        unknown = dict(new, edition=None)
        unknown.pop("edition")
        out = compose_answer("2023년 구판에 따르면 출입증은 며칠 안에 반납하나요?", [unknown])
        self.assertEqual(out["status"], "no_evidence")
        self.assertIn("EDITION_UNKNOWN", out["checks"]["considered"][0]["rejected"])


class EditionObjectTest(unittest.TestCase):
    """An old edition acted on (delete / cite) is the topic of a rule, not the source edition requested."""
    DELETE_Q = "개정 후 예전 판은 삭제되나요?"
    CITE_Q = "대체됨으로 표시된 옛 판을 소송 서면에 인용해도 되나요?"
    DELETE_ROW = "구판은 개정 후에도 삭제하지 않고 보존한다."
    CITE_ROW = "'대체됨'으로 표시된 구판은 대외 문서에 인용하지 않는다."

    def test_old_edition_as_object_is_no_request(self):
        self.assertIsNone(edition_request(self.DELETE_Q))
        self.assertIsNone(edition_request(self.CITE_Q))
        self.assertIsNone(edition_request("'대체됨'으로 표시된 옛 판을 인용해도 되나요?"))

    def test_object_questions_answer_from_handling_rule(self):
        out = compose_answer(self.DELETE_Q, cands(self.DELETE_ROW))
        self.assertEqual(out["status"], "answered", out["checks"]["considered"])
        self.assertEqual(out["citations"][0]["excerpt"], self.DELETE_ROW)
        out = compose_answer(self.CITE_Q, cands(self.CITE_ROW))
        self.assertEqual(out["status"], "answered", out["checks"]["considered"])
        self.assertEqual(out["citations"][0]["excerpt"], self.CITE_ROW)

    def test_source_edition_requests_unchanged(self):
        self.assertEqual(edition_request("예전 판에서는 며칠 안에 반납하나요?")["status"], "old")
        self.assertEqual(edition_request("예전 판은 며칠 안에 반납하나요?")["status"], "old")
        self.assertEqual(edition_request("예전 규정은 서류를 몇 년 보존하나요?")["status"], "old")
        self.assertEqual(edition_request("2023년 구판은 삭제되나요?"),
                         {"years": [2023], "status": "old", "ambiguous": False})
        self.assertEqual(edition_request("개정 후 규정에 따르면 며칠 안에 반납하나요?")["status"], "current")

    def test_named_source_stays_strict_beside_object(self):
        q = "2024년판에 따르면 예전 판은 삭제되나요?"
        self.assertEqual(edition_request(q), {"years": [2024], "status": None, "ambiguous": False})
        self.assertEqual(edition_request("현행 규정에 따르면 예전 판은 삭제되나요?"),
                         {"years": [], "status": "current", "ambiguous": False})
        out = compose_answer(q, cands(self.DELETE_ROW))
        self.assertEqual(out["status"], "no_evidence")
        self.assertIn("EDITION_UNKNOWN", out["checks"]["considered"][0]["rejected"])
        named = dict(cands(self.DELETE_ROW, doc="policy-2024")[0],
                     edition=document_edition([(1, "문서관리 지침 (2024년판)"), BODY]))
        self.assertEqual(compose_answer(q, [named])["status"], "answered")

    def test_status_label_and_filing_are_not_conditions(self):
        conditions = answer.material_conditions(self.CITE_Q)
        self.assertNotIn("alternative", conditions)
        self.assertNotIn("medium_written", conditions)
        self.assertIn("alternative", answer.material_conditions("원본을 제출할 수 없으면 대체 방법이 있나요?"))
        self.assertIn("medium_written", answer.material_conditions("서면으로 신청할 수 있나요?"))


class SubstitutionTest(unittest.TestCase):
    """'부재하면 누가 대신': a line naming another actor as the doer supports it without the word '대신'."""
    Q = "관장이 부재하면 누가 대신 교구 반출을 승인하나요?"
    ROW = "관장이 부재하면 서무원이 교구 반출을 승인한다"
    SWAPPED = "서무원이 부재하면 관장이 교구 반출을 승인한다"

    def test_substitute_row_answers(self):
        out = compose_answer(self.Q, cands(self.ROW))
        self.assertEqual(out["status"], "answered", out["checks"]["considered"])
        self.assertEqual(out["citations"][0]["excerpt"], self.ROW)
        self.assertEqual(answer.substitute_actor(self.ROW, {"관장"}, "승인"), "서무원")

    def test_absence_of_other_actor_is_rejected(self):
        out = compose_answer(self.Q, cands(self.SWAPPED))
        self.assertEqual(out["status"], "no_evidence")
        self.assertTrue(out["checks"]["considered"][0]["rejected"])
        self.assertEqual(compose_answer(self.Q, cands(self.SWAPPED, self.ROW))["citations"][0]["excerpt"], self.ROW)

    def test_no_new_doer_is_rejected(self):
        for row in ("관장이 부재하면 교구 반출 승인이 보류된다.", "관장이 교구 반출을 승인한다."):
            with self.subTest(row=row):
                self.assertEqual(compose_answer(self.Q, cands(row))["status"], "no_evidence")

    def test_general_delegation_stays_strict(self):
        out = compose_answer("누가 대신 교구 반출을 승인하나요?", cands(self.ROW))
        self.assertEqual(out["status"], "no_evidence")
        self.assertIn("CONDITION_UNSUPPORTED", out["checks"]["considered"][0]["rejected"])
        self.assertTrue(answer.substitution_asked(self.Q))
        self.assertFalse(answer.substitution_asked("관장이 부재하면 누가 대행하여 승인하나요?"))
        self.assertFalse(answer.substitution_asked("관장이 부재하면 누구에게 위임하나요?"))


if __name__ == "__main__":
    unittest.main()
