"""Shared synthetic fixtures and a numpy-free fake encoder. No real model, no real documents."""

import hashlib
import json
import math
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
FIXTURES = ROOT / "tests" / "fixtures"
SYNTHETIC = FIXTURES / "synthetic_ko_8.txt"
LEGACY_SQL = FIXTURES / "legacy_schema.sql"
DEMO = ROOT / "examples" / "demo.txt"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class FakeVec(tuple):
    def __matmul__(self, other):
        return sum(a * b for a, b in zip(self, other, strict=True))


def hash_vector(text, dims=8):
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [b - 127.5 for b in digest[:dims]]


class FakeEncoder:
    """encode(texts, normalize_embeddings=True) like SentenceTransformer, deterministic.

    vectors: {full text ("query: ..."/"passage: ...") -> vector}; others use hash_vector.
    on_encode: callback run at every encode call (used to probe SQLite locks).
    """

    def __init__(self, vectors=None, fail=False, on_encode=None, dims=8):
        self.vectors, self.fail, self.on_encode, self.dims = vectors or {}, fail, on_encode, dims
        self.calls = []

    def encode(self, texts, normalize_embeddings=True):
        self.calls.append(list(texts))
        if self.on_encode:
            self.on_encode()
        if self.fail:
            raise RuntimeError("synthetic encode failure")
        out = []
        for text in texts:
            vec = list(self.vectors.get(text) or hash_vector(text, self.dims))
            if normalize_embeddings:
                norm = math.sqrt(sum(x * x for x in vec)) or 1.0
                vec = [x / norm for x in vec]
            out.append(FakeVec(vec))
        return out


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_legacy_db(path):
    db = sqlite3.connect(path)
    db.executescript(LEGACY_SQL.read_text(encoding="utf-8"))
    db.close()
    return path


def table_names(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return {name for (name,) in db.execute("SELECT name FROM sqlite_master")}
    finally:
        db.close()


def rows(path, sql, params=()):
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return db.execute(sql, params).fetchall()
    finally:
        db.close()


def run_cli(script, *args):
    proc = subprocess.run([sys.executable, "-B", str(SRC / script), *map(str, args)],
                          capture_output=True, text=True, cwd=ROOT)
    try:
        payload = json.loads(proc.stdout) if proc.stdout.strip() else None
    except json.JSONDecodeError:
        payload = None
    return proc, payload


class TempDirCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="consili-test-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
