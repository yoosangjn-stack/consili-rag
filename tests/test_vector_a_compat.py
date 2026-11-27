"""AC1: baseline A keeps its call, result format and top 5 after the rank_vectors refactor."""

import sqlite3

from helpers import DEMO, SYNTHETIC, FakeEncoder, TempDirCase, make_legacy_db, run_cli

import evidence
import vector_search


def reference_search(db, encoder, question):
    """Verbatim copy of vector_search.search at commit 2136868 (before this change)."""
    if not question.strip():
        raise ValueError("질문을 입력하세요.")
    rows = db.execute(
        "SELECT doc_id, version, line, excerpt FROM evidence ORDER BY doc_id, line"
    ).fetchall()
    if not rows:
        return []
    query = encoder.encode(["query: " + question.strip()], normalize_embeddings=True)[0]
    vectors = encoder.encode(
        ["passage: " + row["excerpt"] for row in rows], normalize_embeddings=True
    )
    ranked = sorted(
        ((float(vector @ query), row) for vector, row in zip(vectors, rows, strict=True)),
        key=lambda pair: -pair[0],
    )
    return [dict(row, score=score) for score, row in ranked[:5]]


QUESTIONS = ["개정 사유", "담당자", "제3조", "보존 기한", "x", "  변경사유  "]


class VectorACompatTest(TempDirCase):
    def connect(self, path):
        db = sqlite3.connect(path)
        db.row_factory = sqlite3.Row
        return db

    def test_same_results_as_reference_on_legacy_db(self):
        db = self.connect(make_legacy_db(self.tmp / "legacy.db"))
        for question in QUESTIONS:
            with self.subTest(question=question):
                got = vector_search.search(db, FakeEncoder(), question)
                want = reference_search(db, FakeEncoder(), question)
                self.assertEqual(got, want)
                self.assertEqual(len(got), 5)
                self.assertEqual([set(hit) for hit in got],
                                 [{"doc_id", "version", "line", "excerpt", "score"}] * 5)
        db.close()

    def test_ties_keep_doc_line_order(self):
        db = self.connect(make_legacy_db(self.tmp / "legacy.db"))
        same = {}
        for (excerpt,) in db.execute("SELECT excerpt FROM evidence"):
            same["passage: " + excerpt] = [1.0, 0, 0, 0, 0, 0, 0, 0]
        same["query: 동점"] = [1.0, 0, 0, 0, 0, 0, 0, 0]
        got = vector_search.search(db, FakeEncoder(same), "동점")
        self.assertEqual(got, reference_search(db, FakeEncoder(same), "동점"))
        self.assertEqual([(h["doc_id"], h["line"]) for h in got],
                         [("demo", 1), ("demo", 2), ("synthetic", 1), ("synthetic", 2), ("synthetic", 3)])
        db.close()

    def test_empty_question_and_empty_table(self):
        db = self.connect(self.tmp / "empty.db")
        db.execute("CREATE TABLE evidence (doc_id TEXT, version TEXT, line INTEGER, excerpt TEXT)")
        with self.assertRaises(ValueError):
            vector_search.search(db, FakeEncoder(), "   ")
        self.assertEqual(vector_search.search(db, FakeEncoder(), "질문"), [])
        self.assertEqual(reference_search(db, FakeEncoder(), "질문"), [])
        db.close()

    def test_unchanged_after_index_apply_and_register(self):
        path = make_legacy_db(self.tmp / "legacy.db")
        db = self.connect(path)
        before = {q: vector_search.search(db, FakeEncoder(), q) for q in QUESTIONS}
        db.close()
        evidence.index_apply(path)
        db = self.connect(path)
        for question in QUESTIONS:
            self.assertEqual(vector_search.search(db, FakeEncoder(), question), before[question])
        db.close()
        fresh = self.connect(self.tmp / "fresh.db")
        evidence.register(fresh, "demo", DEMO)
        evidence.register(fresh, "synthetic", SYNTHETIC)
        for question in QUESTIONS:
            self.assertEqual(vector_search.search(fresh, FakeEncoder(), question), before[question])
        fresh.close()

    def test_cli_missing_model_dir_is_parser_error(self):
        path = make_legacy_db(self.tmp / "legacy.db")
        proc, _ = run_cli("vector_search.py", "--db", path, "--model-dir", self.tmp / "none", "질문")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("로컬 모델 폴더를 찾을 수 없습니다.", proc.stderr)
