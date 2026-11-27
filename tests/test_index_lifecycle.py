"""AC2–AC5: legacy DB conversion, re-registration, rollback and index consistency checks."""

import shutil
import sqlite3
from datetime import datetime
from unittest import mock

from helpers import (DEMO, SYNTHETIC, TempDirCase, file_sha, make_legacy_db, rows, run_cli,
                     table_names)

import evidence
import lexical_search
from search_errors import SearchFailure

OLD_VERSION = "fa6bb07ab998402d0dc19b6cee1f93547ec354803a1d3ca14f3e94f9d187ef20"


def fail_after(n):
    real = lexical_search.terms_text
    calls = {"n": 0}

    def wrapper(text):
        calls["n"] += 1
        if calls["n"] > n:
            raise RuntimeError("injected failure")
        return real(text)
    return wrapper


def status_of(path):
    db = sqlite3.connect(path)
    try:
        return lexical_search.index_status(db)
    finally:
        db.close()


class IndexCommandTest(TempDirCase):
    def setUp(self):
        super().setUp()
        self.db = make_legacy_db(self.tmp / "legacy.db")

    def backups(self):
        return sorted(self.tmp.glob("legacy.db.bak-*"))

    def test_dry_run_is_read_only(self):
        sha = file_sha(self.db)
        proc, out = run_cli("evidence.py", "--db", self.db, "index")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(out["mode"], "dry-run")
        self.assertEqual(out["would_index_lines"], 10)
        self.assertFalse(out["status"]["fts_table"])
        self.assertFalse(out["status"]["consistent"])
        self.assertEqual(file_sha(self.db), sha)
        self.assertEqual(self.backups(), [])
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["legacy.db"])

    def test_missing_path_never_creates_file(self):
        missing = self.tmp / "nope" / "none.db"
        for extra in ([], ["--apply"]):
            with self.subTest(extra=extra):
                proc, out = run_cli("evidence.py", "--db", missing, "index", *extra)
                self.assertEqual(proc.returncode, 3)
                self.assertEqual(out["error"]["code"], "DB_NOT_FOUND")
                self.assertIn("[FAIL] feature=F-B02", proc.stderr)
                self.assertFalse(missing.exists())
                self.assertFalse(missing.parent.exists())

    def test_apply_backs_up_then_builds_consistent_index(self):
        original = rows(self.db, "SELECT * FROM evidence ORDER BY doc_id, line")
        proc, out = run_cli("evidence.py", "--db", self.db, "index", "--apply")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(out["indexed_lines"], 10)
        self.assertTrue(out["status"]["consistent"])
        self.assertEqual(out["status"]["fts_lines"], 10)
        [backup] = self.backups()
        self.assertEqual(out["backup"], str(backup))
        self.assertNotIn("evidence_fts", table_names(backup))
        self.assertEqual(rows(backup, "SELECT * FROM evidence ORDER BY doc_id, line"), original)
        self.assertEqual(rows(self.db, "SELECT * FROM evidence ORDER BY doc_id, line"), original)
        self.assertEqual(rows(self.db, "SELECT value FROM index_meta WHERE key='tokenizer'"),
                         [("bigram-v1",)])
        proc, out = run_cli("evidence.py", "--db", self.db, "index", "--apply")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(out["status"]["fts_lines"], 10)
        self.assertEqual(out["status"]["duplicate_keys"], 0)
        self.assertEqual(len(self.backups()), 2)

    def test_apply_failure_rolls_back_ddl(self):
        before = rows(self.db, "SELECT * FROM evidence ORDER BY doc_id, line")
        names = table_names(self.db)
        with mock.patch.object(lexical_search, "terms_text", fail_after(3)):
            with self.assertRaises(SearchFailure) as ctx:
                evidence.index_apply(self.db)
        self.assertEqual(ctx.exception.code, "INDEX_APPLY_FAILED")
        self.assertIn("RuntimeError", ctx.exception.message)
        self.assertEqual(table_names(self.db), names)
        self.assertNotIn("evidence_fts", table_names(self.db))
        self.assertNotIn("index_meta", table_names(self.db))
        self.assertEqual(rows(self.db, "SELECT * FROM evidence ORDER BY doc_id, line"), before)
        self.assertEqual(len(self.backups()), 1)

    def test_apply_failure_keeps_previous_index(self):
        evidence.index_apply(self.db)
        fts_before = rows(self.db, "SELECT doc_id, version, line, terms FROM evidence_fts ORDER BY rowid")
        with mock.patch.object(lexical_search, "terms_text", fail_after(5)):
            with self.assertRaises(SearchFailure):
                evidence.index_apply(self.db)
        self.assertEqual(rows(self.db, "SELECT doc_id, version, line, terms FROM evidence_fts ORDER BY rowid"),
                         fts_before)
        self.assertTrue(status_of(self.db)["consistent"])

    def test_backup_failure_changes_nothing(self):
        sha = file_sha(self.db)
        fixed = datetime(2026, 11, 23, 12, 0, 0)
        (self.tmp / f"legacy.db.bak-{fixed:%Y%m%dT%H%M%S%f}").write_bytes(b"occupied")
        with mock.patch.object(evidence, "datetime") as fake:
            fake.now.return_value = fixed
            with self.assertRaises(SearchFailure) as ctx:
                evidence.index_apply(self.db)
        self.assertEqual(ctx.exception.code, "INDEX_BACKUP_FAILED")
        self.assertEqual(file_sha(self.db), sha)
        self.assertNotIn("evidence_fts", table_names(self.db))


class RegisterTest(TempDirCase):
    def connect(self, name="b.db"):
        return sqlite3.connect(self.tmp / name)

    def test_register_new_db_builds_index(self):
        db = self.connect()
        result = evidence.register(db, "synthetic", SYNTHETIC)
        self.assertEqual(result, {"doc_id": "synthetic", "version": OLD_VERSION, "lines": 8})
        status = lexical_search.index_status(db)
        self.assertTrue(status["consistent"], status)
        self.assertEqual(status["fts_lines"], 8)
        db.close()

    def test_reregister_removes_previous_version_only_for_that_doc(self):
        db = self.connect()
        evidence.register(db, "demo", DEMO)
        evidence.register(db, "synthetic", SYNTHETIC)
        demo_rows = db.execute("SELECT * FROM evidence WHERE doc_id='demo'").fetchall()
        changed = self.tmp / "changed.txt"
        changed.write_text(SYNTHETIC.read_text(encoding="utf-8").replace(
            "제3조 개정 사유가 없으면 등록을 거부한다.", "제3조 개정 사유가 없으면 반려한다."),
            encoding="utf-8")
        new = evidence.register(db, "synthetic", changed)
        self.assertNotEqual(new["version"], OLD_VERSION)
        for table in ("evidence", "evidence_fts"):
            self.assertEqual(db.execute(f"SELECT count(*) FROM {table} WHERE version=?",
                                        (OLD_VERSION,)).fetchone(), (0,))
            self.assertEqual(db.execute(f"SELECT count(*) FROM {table} WHERE doc_id='synthetic'")
                             .fetchone(), (8,))
        self.assertEqual(db.execute("SELECT * FROM evidence WHERE doc_id='demo'").fetchall(), demo_rows)
        self.assertTrue(lexical_search.index_status(db)["consistent"])
        hits = lexical_search.lexical_candidates(db, "반려", 20)
        self.assertEqual([(h["line"], h["version"]) for h in hits], [(3, new["version"])])
        self.assertEqual(lexical_search.lexical_candidates(db, "거부", 20), [])
        db.close()

    def test_register_failure_rolls_back_both_tables(self):
        db = self.connect()
        evidence.register(db, "demo", DEMO)
        evidence.register(db, "synthetic", SYNTHETIC)
        snapshot = {t: db.execute(f"SELECT * FROM {t} ORDER BY 1, 3").fetchall()
                    for t in ("evidence", "evidence_fts")}
        changed = self.tmp / "changed.txt"
        changed.write_text("새 1행\n새 2행\n새 3행\n", encoding="utf-8")
        with mock.patch.object(lexical_search, "terms_text", fail_after(2)):
            with self.assertRaises(RuntimeError):
                evidence.register(db, "synthetic", changed)
        self.assertFalse(db.in_transaction)
        for table, before in snapshot.items():
            self.assertEqual(db.execute(f"SELECT * FROM {table} ORDER BY 1, 3").fetchall(), before)
        self.assertTrue(lexical_search.index_status(db)["consistent"])
        db.close()

    def test_first_register_failure_rolls_back_ddl(self):
        db = self.connect()
        with mock.patch.object(lexical_search, "terms_text", fail_after(1)):
            with self.assertRaises(RuntimeError):
                evidence.register(db, "synthetic", SYNTHETIC)
        db.close()
        self.assertEqual(table_names(self.tmp / "b.db"), set())

    def test_register_on_legacy_db_without_index_is_refused(self):
        path = make_legacy_db(self.tmp / "legacy.db")
        before = rows(path, "SELECT * FROM evidence ORDER BY doc_id, line")
        sha = file_sha(path)
        proc, out = run_cli("evidence.py", "--db", path, "register", "synthetic", SYNTHETIC)
        self.assertEqual(proc.returncode, 3)
        self.assertEqual(out["error"]["code"], "FTS_INDEX_MISSING")
        self.assertEqual(rows(path, "SELECT * FROM evidence ORDER BY doc_id, line"), before)
        self.assertEqual(file_sha(path), sha)

    def test_register_refuses_when_other_doc_index_is_inconsistent(self):
        """Regression (Codex review): doc A loses one FTS row, then registering doc B must not write."""
        db = self.connect()
        evidence.register(db, "synthetic", SYNTHETIC)
        db.execute("DELETE FROM evidence_fts WHERE doc_id='synthetic' AND line=3")
        db.commit()
        before = {t: db.execute(f"SELECT * FROM {t} ORDER BY 1, 3").fetchall()
                  for t in ("evidence", "evidence_fts")}
        with self.assertRaises(SearchFailure) as ctx:
            evidence.register(db, "demo", DEMO)
        self.assertEqual(ctx.exception.code, "FTS_INDEX_MISMATCH")
        self.assertEqual(ctx.exception.step, "register")
        self.assertEqual(ctx.exception.details["missing"], 1)
        self.assertFalse(db.in_transaction)
        for table, rows_before in before.items():
            self.assertEqual(db.execute(f"SELECT * FROM {table} ORDER BY 1, 3").fetchall(), rows_before)
        db.close()
        evidence.index_apply(self.tmp / "b.db")  # explicit reindex still repairs it
        db = self.connect()
        self.assertTrue(lexical_search.index_status(db)["consistent"])
        evidence.register(db, "demo", DEMO)
        self.assertTrue(lexical_search.index_status(db)["consistent"])
        db.close()

    def test_register_with_other_tokenizer_is_refused(self):
        db = self.connect()
        evidence.register(db, "synthetic", SYNTHETIC)
        db.execute("UPDATE index_meta SET value='other-v0' WHERE key='tokenizer'")
        db.commit()
        with self.assertRaises(SearchFailure) as ctx:
            evidence.register(db, "demo", DEMO)
        self.assertEqual(ctx.exception.code, "FTS_INDEX_MISMATCH")
        self.assertEqual(db.execute("SELECT count(*) FROM evidence WHERE doc_id='demo'").fetchone(), (0,))
        db.close()


class ConsistencyTest(TempDirCase):
    """Each corruption is detected by index_status and blocks search B (exit 3, DB unchanged)."""

    CORRUPTIONS = {
        "fts_dropped": ("DROP TABLE evidence_fts", "FTS_INDEX_MISSING", "fts_table", False),
        "fts_row_missing": ("DELETE FROM evidence_fts WHERE rowid = 3", "FTS_INDEX_MISMATCH", "missing", 1),
        "evidence_row_removed": ("DELETE FROM evidence WHERE doc_id='synthetic' AND line=4",
                                 "FTS_INDEX_MISMATCH", "extra", 1),
        "version_mismatch": ("UPDATE evidence_fts SET version='old' WHERE rowid = 2",
                             "FTS_INDEX_MISMATCH", "version_mismatch", 1),
        "duplicate_key": ("INSERT INTO evidence_fts (doc_id, version, line, terms) "
                          "SELECT doc_id, version, line, terms FROM evidence_fts WHERE rowid = 5",
                          "FTS_INDEX_MISMATCH", "duplicate_keys", 1),
        "tokenizer_changed": ("UPDATE index_meta SET value='other-v0' WHERE key='tokenizer'",
                              "FTS_INDEX_MISMATCH", "tokenizer", "other-v0"),
        "stale_terms": ("UPDATE evidence_fts SET terms='낡은 조각' WHERE rowid = 6",
                        "FTS_INDEX_MISMATCH", "stale_terms", 1),
    }

    def setUp(self):
        super().setUp()
        self.base = make_legacy_db(self.tmp / "base.db")
        evidence.index_apply(self.base)

    def corrupted(self, name, sql):
        path = self.tmp / f"{name}.db"
        shutil.copy(self.base, path)
        db = sqlite3.connect(path)
        db.execute(sql)
        db.commit()
        db.close()
        return path

    def test_clean_index_is_consistent(self):
        self.assertTrue(status_of(self.base)["consistent"])

    def test_each_corruption_is_detected_and_blocks_search_b(self):
        for name, (sql, code, field, value) in self.CORRUPTIONS.items():
            with self.subTest(name=name):
                path = self.corrupted(name, sql)
                status = status_of(path)
                self.assertFalse(status["consistent"])
                self.assertEqual(status[field], value)
                sha = file_sha(path)
                proc, out = run_cli("hybrid_search.py", "--db", path, "--model-dir",
                                    self.tmp / "no-model", "제3조")
                self.assertEqual(proc.returncode, 3, proc.stderr)
                self.assertEqual(out["status"], "error")
                self.assertEqual(out["error"]["code"], code)
                self.assertEqual(out["error"]["step"], "preflight_index_check")
                self.assertIn("[FAIL] feature=F-B02 fts-index-lifecycle", proc.stderr)
                self.assertEqual(file_sha(path), sha)
                proc, out = run_cli("evidence.py", "--db", path, "index")
                self.assertEqual(proc.returncode, 0)
                self.assertFalse(out["status"]["consistent"])

    def test_left_join_alone_misses_duplicates(self):
        path = self.corrupted("dup", self.CORRUPTIONS["duplicate_key"][0])
        anomalies = rows(path, """
            SELECT count(*) FROM evidence e LEFT JOIN evidence_fts f
              ON f.doc_id = e.doc_id AND f.line = e.line AND f.version = e.version
             WHERE f.rowid IS NULL""")[0][0] + rows(path, """
            SELECT count(*) FROM evidence_fts f LEFT JOIN evidence e
              ON f.doc_id = e.doc_id AND f.line = e.line AND f.version = e.version
             WHERE e.doc_id IS NULL""")[0][0]
        self.assertEqual(anomalies, 0)
        self.assertEqual(status_of(path)["duplicate_keys"], 1)

    def test_legacy_db_without_index_blocks_search_b_without_creating_it(self):
        legacy = make_legacy_db(self.tmp / "legacy.db")
        sha = file_sha(legacy)
        proc, out = run_cli("hybrid_search.py", "--db", legacy, "--model-dir",
                            self.tmp / "no-model", "제3조")
        self.assertEqual(proc.returncode, 3)
        self.assertEqual(out["error"]["code"], "FTS_INDEX_MISSING")
        self.assertEqual(file_sha(legacy), sha)
        self.assertNotIn("evidence_fts", table_names(legacy))
