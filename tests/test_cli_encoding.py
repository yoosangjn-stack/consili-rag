"""CLI output under a CP949 pipe (Windows Korean locale): JSON stays parseable, exit codes kept.

Reproduces the reported failure: answer.py with a missing DB crashed with UnicodeEncodeError on '—'
(exit 1). Subprocess tests force PYTHONIOENCODING=cp949; in-process tests use a CP949 stream.
"""

import contextlib
import io
import json
import os
import sqlite3
import subprocess
import sys

from helpers import ROOT, SRC, FakeEncoder, TempDirCase

import answer
import evidence
import hybrid_search
from cli_output import encode_safe_json

DEV = json.loads((ROOT / "eval" / "dev.json").read_text(encoding="utf-8"))
Q1 = "새 판은 며칠 안에 등록해야 하나요?"
# Synthetic line with characters CP949 cannot encode ('—' U+2014, astral U+1F4C4).
ODD = "제3조(개정 등록) 새 판은 3영업일 이내에 등록한다 — 사유 기록 📄"


def run_cp949(script, *args):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING")}
    env["PYTHONIOENCODING"] = "cp949"
    proc = subprocess.run([sys.executable, "-B", str(SRC / script), *map(str, args)],
                          capture_output=True, cwd=ROOT, env=env)
    return proc, proc.stdout.decode("cp949"), proc.stderr.decode("cp949")  # strict: must decode


def cp949_stream():
    return io.TextIOWrapper(io.BytesIO(), encoding="cp949", errors="strict", newline="\n")


def stream_text(stream):
    stream.flush()
    return stream.buffer.getvalue().decode("cp949")


class Cp949FailureOutputTest(TempDirCase):
    def check_db_not_found(self, script, *args):
        missing = self.tmp / "none.db"
        proc, out, err = run_cp949(script, "--db", missing, *args)
        self.assertNotIn("UnicodeEncodeError", err)
        self.assertEqual(proc.returncode, 3, err)
        payload = json.loads(out)
        self.assertEqual((payload["status"], payload["error"]["code"]), ("error", "DB_NOT_FOUND"))
        self.assertEqual(payload["error"]["action"],
                         "수정 — DB 경로를 확인한다. index와 검색 B는 새 DB 파일을 만들지 않는다.")
        self.assertIn("cause : DB_NOT_FOUND", err)
        self.assertIn("action: 수정 \\u2014 DB 경로를 확인한다.", err)
        self.assertIn(f"where : db={missing}", err)
        self.assertFalse(missing.exists())
        return payload

    def test_answer_missing_db(self):
        payload = self.check_db_not_found("answer.py", "--model-dir", self.tmp / "m", Q1)
        self.assertEqual(payload["mode"], "answer")

    def test_hybrid_missing_db(self):
        payload = self.check_db_not_found("hybrid_search.py", "--model-dir", self.tmp / "m", Q1)
        self.assertEqual(payload["mode"], "B")

    def test_index_missing_db(self):
        self.check_db_not_found("evidence.py", "index")


class Cp949NormalOutputTest(TempDirCase):
    def setUp(self):
        super().setUp()
        self.path = self.tmp / "dev.db"
        db = sqlite3.connect(self.path)
        for doc in DEV["documents"]:
            evidence.register(db, doc["doc_id"], ROOT / doc["path"])
        odd = self.tmp / "odd.txt"
        odd.write_bytes((ODD + "\n").encode("utf-8"))
        evidence.register(db, "odd", odd)
        db.close()
        (self.tmp / "model").mkdir()

    def run_main(self, main, question, encoder):
        out, err = cp949_stream(), cp949_stream()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["--db", str(self.path), "--model-dir", str(self.tmp / "model"), question],
                        factory=lambda p: encoder)
        return code, stream_text(out), stream_text(err)

    def evidence_excerpt(self, doc_id, line):
        db = sqlite3.connect(self.path)
        try:
            return db.execute("SELECT excerpt FROM evidence WHERE doc_id=? AND line=?",
                              (doc_id, line)).fetchone()[0]
        finally:
            db.close()

    def test_answer_korean_and_excerpt_preserved(self):
        odd_q = "제3조에 따르면 새 판은 며칠 안에 등록해야 하나요?"
        vectors = {"query: " + odd_q: [1, 0, 0, 0, 0, 0, 0, 0], "passage: " + ODD: [1, 0, 0, 0, 0, 0, 0, 0]}
        code, text, _ = self.run_main(answer.main, odd_q, FakeEncoder(vectors))
        self.assertEqual(code, 0)
        self.assertIn('"answer": "새 판은 3영업일 이내에 등록한다 \\u2014 사유 기록 \\ud83d\\udcc4"', text)
        out = json.loads(text)
        self.assertEqual(out["status"], "answered")
        [c] = out["citations"]
        self.assertEqual((c["doc_id"], c["line"]), ("odd", 1))
        self.assertEqual(c["excerpt"].encode("utf-8"), self.evidence_excerpt("odd", 1).encode("utf-8"))
        self.assertEqual(c["excerpt"], ODD)

    def test_answer_dev_policy_line_readable(self):
        code, text, _ = self.run_main(answer.main, "지침 제3조에 따르면 새 판은 언제까지 등록해야 하나요?",
                                      FakeEncoder())
        out = json.loads(text)
        self.assertEqual((code, out["status"]), (0, "answered"))
        self.assertIn("3영업일 이내", text)  # Korean written as CP949 text, not escaped
        self.assertEqual(out["citations"][0]["excerpt"],
                         self.evidence_excerpt(out["citations"][0]["doc_id"], out["citations"][0]["line"]))

    def test_hybrid_citations_preserved(self):
        code, text, _ = self.run_main(hybrid_search.main, Q1, FakeEncoder())
        out = json.loads(text)
        self.assertEqual((code, out["status"]), (0, "found"))
        for c in out["citations"]:
            self.assertEqual(c["excerpt"], self.evidence_excerpt(c["doc_id"], c["line"]))
        self.assertIn("odd", {c["doc_id"] for c in out["citations"]})  # bigram match on 새 판·등록

    def test_hybrid_encode_failure_stays_error(self):
        code, text, err = self.run_main(hybrid_search.main, Q1, FakeEncoder(fail=True))
        self.assertEqual((code, json.loads(text)["error"]["code"]), (4, "MODEL_ENCODE_FAILED"))
        self.assertIn("cause : MODEL_ENCODE_FAILED", err)

    def test_index_dry_run_subprocess(self):
        proc, out, err = run_cp949("evidence.py", "--db", self.path, "index")
        self.assertEqual(proc.returncode, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["mode"], "dry-run")


class EncodeSafeJsonTest(TempDirCase):
    def test_round_trip_any_encoding(self):
        obj = {"a": ODD, "b": ["한글", "—", "\U0001F4C4", "\"\\\n"], "c": 1}
        for encoding in ("cp949", "ascii", "utf-8", None):
            with self.subTest(encoding=encoding):
                text = encode_safe_json(obj, encoding, indent=2)
                if encoding:
                    text.encode(encoding)
                self.assertEqual(json.loads(text), obj)
        self.assertIn("한글", encode_safe_json(obj, "cp949"))
        self.assertIn("—", encode_safe_json(obj, "utf-8"))
