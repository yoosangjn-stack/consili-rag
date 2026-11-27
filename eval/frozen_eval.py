"""Official frozen development-evaluation entrypoint (E5 dev eval, settings frozen, no relock).

Usage (Python 3.12+):

  python eval/frozen_eval.py check      --model-dir M          # verify only: manifest, runtime, data, model
  python eval/frozen_eval.py run        --model-dir M --out D  # verify, then dev_eval run (A/B)
  python eval/frozen_eval.py answer     --model-dir M --out D  # verify, then dev_eval answer
  python eval/frozen_eval.py compare-bc --model-dir M --out D  # verify, then dev_eval compare-bc (repeat 3)

  optional on every command:
    --model-revision 3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3   # if given, must equal the frozen revision exactly

What is frozen (eval/settings.lock.json; the same values are embedded below as EXPECTED_MANIFEST, and any
missing, extra, retyped or changed field is refused):
  - E5 model: revision 3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3, the exact trusted file set (paths with '/')
    and each file's SHA256, computed by streaming. Any other file outside the top-level '.cache' folder is
    refused, and so is any linked directory. Revision evidence, where present (an HF 'snapshots/<sha>' path,
    '.cache/huggingface/download/*.metadata'), must name the frozen revision.
  - dev set eval/dev.json and corpus document SHA256s; eval/dev.lock.json and dev_eval.check() must agree.
  - tokenizer bigram-v1, candidate_limit 20, limit 5, rrf_k 60, weights bm25 1.0 / vector 1.0, answer pool 5,
    coverage threshold 0.5, rerank scorer e5-cosine, compare-bc repeat 3.

Order: manifest -> --model-revision -> ACTUAL runtime values (module constants, function signature
defaults, the imports dev_eval really uses) -> dev set + corpus -> model files. All of this runs before
any DB, output folder or model load. Only after that is dev_eval.main called (frozen revision recorded,
repeat 3 passed explicitly). Its output, errors and exit codes are passed through unchanged. When it
returns 0, the manifest, data and model file listing/stats are checked again, and the manifest SHA256 is
written into the existing result JSON under "frozen_eval".

Exit codes: 0 ok · 7 frozen verification failed (nothing loaded or written) · 8 post-run integrity or
stamping failure (results kept, not stamped) · anything else comes from dev_eval unchanged · 2 usage.
There is no lock/relock command: changing a frozen value requires a reviewed change to this file and the
manifest. The sealed final set eval/test.json is never opened.
"""

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import re
import stat
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "eval"
SRC_DIR = ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from cli_output import emit_json, emit_text  # noqa: E402

MANIFEST_PATH = EVAL_DIR / "settings.lock.json"
MANIFEST_REL = "eval/settings.lock.json"
DEV_EVAL_PATH = EVAL_DIR / "dev_eval.py"
SEALED = "test.json"
CACHE_DIR = ".cache"
CHUNK = 1 << 20
EXIT_VERIFY = 7
EXIT_INTEGRITY = 8
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
RESULT_FILES = {"run": "dev_results.json", "answer": "answer_results.json", "compare-bc": "bc_results.json"}
RUNTIME_MODULES = ("answer", "cli_output", "evidence", "hybrid_search", "lexical_search", "rerank_search",
                   "rrf", "search_errors", "vector_search")

EXPECTED_MANIFEST = {
    "schema": "consili-frozen-dev-eval/v1",
    "note": "Official frozen development-eval settings. Verified field by field by eval/frozen_eval.py "
            "before any DB, output or model load. No relock command exists.",
    "entrypoint": "eval/frozen_eval.py",
    "model": {
        "name": "multilingual-e5-large",
        "revision": "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3",
        "extra_allowed_dir": ".cache",
        "files": {
            "1_Pooling/config.json": "56c469dba9e31869bb7dfceb9b3d76ac06549d1ba869509d8eb4e8aeb31d62d1",
            "config.json": "e42d98d0c211928d788467aa951000391017f647c76ca8ce2ef6dd8d0c9ce5ca",
            "model.safetensors": "020afdebf2762b29fcaf286629a96c3b3b65af241f6a08226b1cfee60a21def6",
            "modules.json": "c6e29747481e8b5dd2b58401966aeac910de39092f90cda9a704b1545f902b04",
            "sentence_bert_config.json": "948201d8329907aae938fa62f9ceeed53f5694dacc2b87b9f3b78b37ee986529",
            "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
            "special_tokens_map.json": "06e405a36dfe4b9604f484f6a1e619af1a7f7d09e34a8555eb0b77b66318067f",
            "tokenizer.json": "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
            "tokenizer_config.json": "efb5c0d09722e5fe59a462cd2a9976ee216d55b037597d997cd3fe833216da15",
        },
    },
    "data": {
        "dev_path": "eval/dev.json",
        "dev_sha256": "8a3d7b8d9eac447c70489ff0b95ef916b84058228bd505ed4058578b2e6d748a",
        "lock_path": "eval/dev.lock.json",
        "documents": {
            "firm-faq": "ca06180a35c8092149c0b6af41e85ba5cd4a79ac119ec7a34333acc803454974",
            "firm-policy": "fa6f558186292513c47b7dbd2fe97a34a8e66efc9892b8b271d38b24b1738576",
        },
    },
    "settings": {
        "tokenizer": "bigram-v1",
        "candidate_limit": 20,
        "limit": 5,
        "rrf_k": 60,
        "weights": {"bm25": 1.0, "vector": 1.0},
        "pool": 5,
        "coverage_min": 0.5,
        "scorer": "e5-cosine",
        "compare_repeat": 3,
    },
}


class FrozenError(Exception):
    def __init__(self, code, message, problems=None, step="verify"):
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.step = code, message, step
        self.problems = list(problems or [])


# ---------------------------------------------------------------- helpers

def stream_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def strict_diff(expected, actual, path="$"):
    """Differences with exact types (1 != 1.0 != True); dict keys must match exactly."""
    if type(expected) is not type(actual):
        return [f"{path}: 형식 {type(actual).__name__} != 고정 {type(expected).__name__} ({actual!r})"]
    if isinstance(expected, dict):
        out = [f"{path}.{k}: 필드 없음" for k in expected if k not in actual]
        out += [f"{path}.{k}: 고정값에 없는 필드" for k in actual if k not in expected]
        for k in expected:
            if k in actual:
                out += strict_diff(expected[k], actual[k], f"{path}.{k}")
        return out
    if isinstance(expected, (list, tuple)):
        if len(expected) != len(actual):
            return [f"{path}: 길이 {len(actual)} != 고정 {len(expected)}"]
        return [p for i, (e, a) in enumerate(zip(expected, actual)) for p in strict_diff(e, a, f"{path}[{i}]")]
    return [] if expected == actual else [f"{path}: {actual!r} != 고정 {expected!r}"]


def _no_duplicates(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"중복 키 {key!r}")
        out[key] = value
    return out


def _no_constant(name):
    raise ValueError(f"허용되지 않는 JSON 상수 {name}")


def _strict_json(raw):
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicates, parse_constant=_no_constant)


def _is_link(path):
    isjunction = getattr(os.path, "isjunction", None)
    return os.path.islink(path) or bool(isjunction and isjunction(path))


def _repo_path(rel):
    """Repository-relative path (forward slashes) resolved inside ROOT; never the sealed set."""
    if not isinstance(rel, str) or not rel or "\\" in rel or rel.startswith("/") or ".." in rel.split("/"):
        raise FrozenError("DATA_PATH_INVALID", f"허용되지 않는 경로 {rel!r}", step="data")
    path = (ROOT / rel).resolve()
    if not path.is_relative_to(ROOT):
        raise FrozenError("DATA_PATH_INVALID", f"저장소 밖 경로 {rel!r}", step="data")
    if path.name == SEALED:
        raise FrozenError("SEALED_REFUSED", f"{SEALED}는 봉인된 최종 평가셋이라 사용하지 않습니다.", step="data")
    return path


# ---------------------------------------------------------------- manifest

def load_manifest(path=MANIFEST_PATH):
    """-> (manifest, sha256 of file bytes, sha256 of canonical JSON). Refuses any deviation."""
    if not path.is_file():
        raise FrozenError("MANIFEST_MISSING", f"{MANIFEST_REL} 없음", step="manifest")
    raw = path.read_bytes()
    try:
        manifest = _strict_json(raw)
    except (UnicodeDecodeError, ValueError) as exc:
        raise FrozenError("MANIFEST_INVALID", f"{type(exc).__name__}: {exc}", step="manifest") from exc
    problems = strict_diff(EXPECTED_MANIFEST, manifest)
    if problems:
        raise FrozenError("MANIFEST_TAMPERED", "고정 매니페스트 필드가 없거나 바뀌었습니다.", problems, "manifest")
    files = manifest["model"]["files"]
    for rel, digest in files.items():
        parts = rel.split("/")
        if "\\" in rel or rel.startswith("/") or ".." in parts or parts[0] == CACHE_DIR or "" in parts:
            problems.append(f"model.files: 허용되지 않는 경로 {rel!r}")
        if not SHA256_RE.match(digest):
            problems.append(f"model.files.{rel}: SHA256 형식 아님")
    if not REVISION_RE.match(manifest["model"]["revision"]):
        problems.append("model.revision: 40자리 커밋 SHA 아님")
    if problems:
        raise FrozenError("MANIFEST_TAMPERED", "매니페스트 값 형식이 잘못되었습니다.", problems, "manifest")
    canonical = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return manifest, hashlib.sha256(raw).hexdigest(), hashlib.sha256(canonical).hexdigest()


# ---------------------------------------------------------------- runtime

def import_dev_eval():
    """Import eval/dev_eval.py by path (works under `python -I`); imports src modules, loads nothing."""
    mod = sys.modules.get("dev_eval")
    if mod is not None:
        if Path(mod.__file__).resolve() != DEV_EVAL_PATH:
            raise FrozenError("RUNTIME_SHADOWED", f"dev_eval이 다른 파일에서 로드됨: {mod.__file__}", step="runtime")
        return mod
    spec = importlib.util.spec_from_file_location("dev_eval", DEV_EVAL_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dev_eval"] = mod
    spec.loader.exec_module(mod)
    return mod


def _signature_defaults(problems, label, fn, expected):
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError) as exc:
        problems.append(f"{label}: 시그니처 확인 불가 ({exc})")
        return
    for name, value in expected.items():
        param = params.get(name)
        if param is None:
            problems.append(f"{label}: 매개변수 {name} 없음")
        elif param.default is inspect.Parameter.empty:
            problems.append(f"{label}: 매개변수 {name}에 기본값 없음")
        else:
            problems.extend(strict_diff(value, param.default, f"{label}({name}=)"))


def verify_runtime(dev_eval, manifest):
    """The values the official run will really use, read from the loaded modules."""
    s = manifest["settings"]
    problems = []
    mods = {}
    for name in RUNTIME_MODULES:
        mod = sys.modules.get(name)
        if mod is None or not getattr(mod, "__file__", None):
            problems.append(f"{name}: 로드되지 않음")
            continue
        if Path(mod.__file__).resolve().parent != SRC_DIR:
            problems.append(f"{name}: src 밖에서 로드됨 ({mod.__file__})")
        mods[name] = mod
    if Path(dev_eval.__file__).resolve() != DEV_EVAL_PATH:
        problems.append(f"dev_eval: 다른 파일에서 로드됨 ({dev_eval.__file__})")
    if problems:
        raise FrozenError("RUNTIME_SHADOWED", "평가 모듈이 저장소 src/eval에서 로드되지 않았습니다.", problems, "runtime")
    hs, rs, an = mods["hybrid_search"], mods["rerank_search"], mods["answer"]
    lx, ev, vs, rrf = mods["lexical_search"], mods["evidence"], mods["vector_search"], mods["rrf"]

    def expect(label, actual, expected):
        problems.extend(strict_diff(expected, actual, label))

    defaults = {k: s[k] for k in ("candidate_limit", "limit", "rrf_k", "weights")}
    expect("lexical_search.TOKENIZER", lx.TOKENIZER, s["tokenizer"])
    expect("hybrid_search.TOKENIZER", hs.TOKENIZER, s["tokenizer"])
    expect("evidence.TOKENIZER", ev.TOKENIZER, s["tokenizer"])
    expect("lexical_search.bigram_tokens(probe)", lx.bigram_tokens("검색어 B"), ["검색", "색어", "B"])
    expect("hybrid_search.DEFAULTS", hs.DEFAULTS, defaults)
    expect("answer.COVERAGE_MIN", an.COVERAGE_MIN, s["coverage_min"])
    expect("rerank_search.E5CosineScorer.name", rs.E5CosineScorer.name, s["scorer"])
    _signature_defaults(problems, "hybrid_search.hybrid_search", hs.hybrid_search,
                        {"candidate_limit": s["candidate_limit"], "limit": s["limit"], "rrf_k": s["rrf_k"],
                         "weights": None})
    _signature_defaults(problems, "rerank_search.rerank_search", rs.rerank_search,
                        {"scorer": None, "limit": s["limit"], "candidate_limit": s["candidate_limit"],
                         "rrf_k": s["rrf_k"], "weights": None})
    _signature_defaults(problems, "answer.answer_question", an.answer_question, {"pool": s["pool"]})
    _signature_defaults(problems, "answer.compose_answer", an.compose_answer, {"pool": s["pool"]})
    _signature_defaults(problems, "dev_eval.run_bc", dev_eval.run_bc, {"repeat": s["compare_repeat"]})
    _signature_defaults(problems, "hybrid_search.load_encoder", hs.load_encoder, {"factory": None})
    # weights=None resolves to DEFAULTS["weights"]: check what validation really makes of the defaults
    try:
        params = hs.validate_params(hs.DEFAULTS["candidate_limit"], hs.DEFAULTS["limit"], hs.DEFAULTS["rrf_k"],
                                    dict(hs.DEFAULTS["weights"]))
        expect("hybrid_search.validate_params(DEFAULTS)", params, dict(defaults, tokenizer=s["tokenizer"]))
    except (ValueError, KeyError, TypeError) as exc:
        problems.append(f"hybrid_search.validate_params(DEFAULTS): {type(exc).__name__}: {exc}")
    same = [("dev_eval.hybrid_search", dev_eval.hybrid_search, hs.hybrid_search),
            ("dev_eval.load_encoder", dev_eval.load_encoder, hs.load_encoder),
            ("dev_eval.rerank_search", dev_eval.rerank_search, rs.rerank_search),
            ("dev_eval.answer_question", dev_eval.answer_question, an.answer_question),
            ("dev_eval.vector_search", dev_eval.vector_search, vs),
            ("dev_eval.evidence", dev_eval.evidence, ev),
            ("answer.hybrid_search", an.hybrid_search, hs.hybrid_search),
            ("rerank_search.hybrid_search", rs.hybrid_search, hs.hybrid_search),
            ("rerank_search.DEFAULTS", rs.DEFAULTS, hs.DEFAULTS),
            ("hybrid_search.lexical_candidates", hs.lexical_candidates, lx.lexical_candidates),
            ("hybrid_search.rank_vectors", hs.rank_vectors, vs.rank_vectors),
            ("hybrid_search.rrf_fuse", hs.rrf_fuse, rrf.rrf_fuse)]
    problems += [f"{label}: 검증한 모듈의 객체가 아님" for label, actual, real in same if actual is not real]
    data = manifest["data"]
    expect("dev_eval.ROOT", Path(dev_eval.ROOT).resolve(), ROOT)
    expect("dev_eval.DEV", Path(dev_eval.DEV).resolve(), (ROOT / data["dev_path"]).resolve())
    expect("dev_eval.LOCK", Path(dev_eval.LOCK).resolve(), (ROOT / data["lock_path"]).resolve())
    expect("dev_eval.SEALED", dev_eval.SEALED, SEALED)
    if problems:
        raise FrozenError("RUNTIME_DRIFT", "실제 런타임 기본값·연결이 고정값과 다릅니다.", problems, "runtime")
    sources = {f"src/{name}.py": stream_sha256(SRC_DIR / f"{name}.py") for name in RUNTIME_MODULES}
    sources["eval/dev_eval.py"] = stream_sha256(DEV_EVAL_PATH)
    sources["eval/frozen_eval.py"] = stream_sha256(Path(__file__).resolve())
    return {"checked": "constants, signature defaults, resolved defaults, wiring, module origin",
            "sources_sha256": sources}


# ---------------------------------------------------------------- data

def verify_data(dev_eval, manifest):
    d = manifest["data"]
    dev_path, lock_path = _repo_path(d["dev_path"]), _repo_path(d["lock_path"])
    problems = []
    try:
        if not dev_path.is_file():
            raise FrozenError("DATA_MISSING", f"{d['dev_path']} 없음", step="data")
        dev_digest = stream_sha256(dev_path)
        if dev_digest != d["dev_sha256"]:
            raise FrozenError("DATA_DRIFT", "개발 정답표 해시가 고정값과 다릅니다.",
                              [f"{d['dev_path']}: {dev_digest} != 고정 {d['dev_sha256']}"], "data")
        dev = _strict_json(dev_path.read_bytes())
        docs = {}
        for doc in dev["documents"]:
            doc_id, rel = doc["doc_id"], doc["path"]
            path = _repo_path(rel)
            if path == dev_path:
                problems.append(f"{doc_id}: 정답표 자체가 색인 문서로 지정됨")
            if doc_id in docs:
                problems.append(f"{doc_id}: 문서 ID 중복")
            expected = d["documents"].get(doc_id)
            if expected is None:
                problems.append(f"{doc_id}: 고정되지 않은 코퍼스 문서")
                continue
            if doc.get("sha256") != expected:
                problems.append(f"{doc_id}: dev.json 기록 해시 {doc.get('sha256')} != 고정 {expected}")
            actual = stream_sha256(path) if path.is_file() else None
            if actual != expected:
                problems.append(f"{doc_id}: 원문 {rel} 해시 {actual} != 고정 {expected}")
            docs[doc_id] = {"path": rel, "sha256": expected}
        problems += [f"{doc_id}: 고정 코퍼스 문서가 dev.json에 없음" for doc_id in d["documents"] if doc_id not in docs]
        if not lock_path.is_file():
            problems.append(f"{d['lock_path']} 없음")
        else:
            lock = _strict_json(lock_path.read_bytes())
            problems += strict_diff(d["dev_path"], lock.get("dev_path"), "dev.lock.dev_path")
            problems += strict_diff(d["dev_sha256"], lock.get("dev_sha256"), "dev.lock.dev_sha256")
            problems += strict_diff(d["documents"], lock.get("documents"), "dev.lock.documents")
    except FrozenError:
        raise
    except (OSError, UnicodeDecodeError, ValueError, KeyError, TypeError) as exc:
        raise FrozenError("DATA_INVALID", f"{type(exc).__name__}: {exc}", problems, "data") from exc
    if not problems:  # the same check dev_eval runs itself (line/excerpt/anchor agreement, 8+2, lock)
        _, report = dev_eval.check()
        problems += [f"dev_eval.check: {p}" for p in report["problems"]]
        problems += strict_diff(d["dev_sha256"], report["dev_sha256"], "dev_eval.check.dev_sha256")
        problems += strict_diff(d["documents"], report["documents"], "dev_eval.check.documents")
    if problems:
        raise FrozenError("DATA_DRIFT", "개발 정답표·코퍼스·잠금이 고정값과 다릅니다.", problems, "data")
    return {"dev_path": d["dev_path"], "dev_sha256": d["dev_sha256"], "documents": docs}


# ---------------------------------------------------------------- model

def scan_model_dir(root, trusted):
    """-> ({rel: path}, problems). Only trusted files outside the top-level .cache folder are allowed."""
    found, problems = {}, []

    def walk(directory, parts):
        with os.scandir(directory) as it:
            entries = sorted(it, key=lambda e: e.name)
        for entry in entries:
            rel = "/".join(parts + [entry.name])
            linked = _is_link(entry.path)
            if not parts and entry.name == CACHE_DIR and entry.is_dir(follow_symlinks=False) and not linked:
                continue  # download metadata only; never loaded as a model file
            if linked:
                if entry.is_dir():
                    problems.append(f"{rel}: 연결된 폴더(심볼릭 링크·정션)는 허용하지 않음")
                elif rel in trusted:
                    found[rel] = Path(entry.path)
                else:
                    problems.append(f"{rel}: 고정 파일 목록에 없는 모델 파일")
            elif entry.is_dir(follow_symlinks=False):
                walk(entry.path, parts + [entry.name])
            elif entry.is_file(follow_symlinks=False):
                if rel in trusted:
                    found[rel] = Path(entry.path)
                else:
                    problems.append(f"{rel}: 고정 파일 목록에 없는 모델 파일")
            else:
                problems.append(f"{rel}: 일반 파일이 아님")

    walk(root, [])
    problems += [f"{rel}: 고정 모델 파일 없음" for rel in sorted(set(trusted) - set(found))]
    return found, problems


def _file_stats(found):
    out = {}
    for rel, path in found.items():
        st = os.stat(path)
        out[rel] = (stat.S_ISREG(st.st_mode), st.st_size, st.st_mtime_ns)
    return out


def revision_evidence(root, trusted, revision):
    problems, seen = [], []
    parts = root.parts
    for i, part in enumerate(parts[:-1]):
        if part == "snapshots" and REVISION_RE.match(parts[i + 1].lower()):
            seen.append(f"snapshots/{parts[i + 1]}")
            if parts[i + 1].lower() != revision:
                problems.append(f"스냅숏 경로 리비전 {parts[i + 1]} != 고정 {revision}")
    download = root / CACHE_DIR / "huggingface" / "download"
    for rel in sorted(trusted):
        meta = download.joinpath(*rel.split("/"))
        meta = meta.with_name(meta.name + ".metadata")
        if not meta.is_file():
            continue
        head = meta.read_text(encoding="utf-8", errors="replace").splitlines()[:1]
        commit = head[0].strip().lower() if head else ""
        if REVISION_RE.match(commit):
            seen.append(f".cache metadata {rel}")
            if commit != revision:
                problems.append(f".cache 메타데이터 {rel}: 리비전 {commit} != 고정 {revision}")
    return problems, seen


def verify_model(model_dir, manifest):
    model = manifest["model"]
    trusted, revision = model["files"], model["revision"]
    root = Path(model_dir).resolve()
    if not root.is_dir():
        raise FrozenError("MODEL_DIR_MISSING", f"모델 폴더 없음: {root}", step="model")
    try:
        found, problems = scan_model_dir(root, trusted)
        if problems:
            raise FrozenError("MODEL_FILESET_DRIFT", "모델 폴더의 파일 구성이 고정 목록과 다릅니다.", problems, "model")
        rev_problems, rev_seen = revision_evidence(root, trusted, revision)
        if rev_problems:
            raise FrozenError("MODEL_REVISION_DRIFT", "모델 폴더가 다른 리비전을 가리킵니다.", rev_problems, "model")
        before = _file_stats(found)
        problems += [f"{rel}: 일반 파일이 아님" for rel, (regular, _, _) in before.items() if not regular]
        for rel in sorted(found):
            digest = stream_sha256(found[rel])
            if digest != trusted[rel]:
                problems.append(f"{rel}: sha256 {digest} != 고정 {trusted[rel]}")
        after = _file_stats(found)
        problems += [f"{rel}: 해시 계산 중 파일이 바뀜" for rel in sorted(found) if before[rel] != after[rel]]
    except OSError as exc:
        raise FrozenError("MODEL_UNREADABLE", f"{type(exc).__name__}: {exc}", step="model") from exc
    if problems:
        raise FrozenError("MODEL_HASH_DRIFT", "모델 파일 해시가 고정값과 다릅니다.", problems, "model")
    return {"model_dir": str(root), "revision": revision, "files": len(found),
            "bytes": sum(size for _, size, _ in after.values()), "revision_evidence": rev_seen,
            "_found": found, "_stats": after}


# ---------------------------------------------------------------- post-run

def post_run_problems(manifest_sha, data, model, manifest):
    problems = []
    try:
        if stream_sha256(MANIFEST_PATH) != manifest_sha:
            problems.append(f"{MANIFEST_REL}: 실행 중 바뀜")
        if stream_sha256(_repo_path(data["dev_path"])) != data["dev_sha256"]:
            problems.append(f"{data['dev_path']}: 실행 중 바뀜")
        for doc_id, doc in data["documents"].items():
            if stream_sha256(_repo_path(doc["path"])) != doc["sha256"]:
                problems.append(f"{doc_id}: 원문이 실행 중 바뀜")
        found, scan = scan_model_dir(Path(model["model_dir"]), manifest["model"]["files"])
        problems += scan
        if not scan and _file_stats(found) != model["_stats"]:
            problems.append("모델 파일 크기·수정 시각이 실행 중 바뀜")
    except OSError as exc:
        problems.append(f"{type(exc).__name__}: {exc}")
    return problems


def stamp_result(path, block):
    """Add the frozen provenance block to the result JSON dev_eval just wrote (atomic replace)."""
    if not path.is_file():
        raise FrozenError("RESULT_MISSING", f"결과 파일 없음: {path}", step="stamp")
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise FrozenError("RESULT_INVALID", "결과 JSON이 객체가 아닙니다.", step="stamp")
    if "frozen_eval" in result:
        raise FrozenError("RESULT_ALREADY_STAMPED", "결과에 frozen_eval 필드가 이미 있습니다.", step="stamp")
    result["frozen_eval"] = block
    tmp = path.with_name(path.name + ".frozen.tmp")
    if tmp.exists():
        raise FrozenError("RESULT_INVALID", f"임시 파일이 이미 있습니다: {tmp}", step="stamp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------- CLI

def build_parser():
    parser = argparse.ArgumentParser(prog="frozen_eval.py",
                                     description="공식 고정 개발 평가 진입점 (E5·설정 고정, 재잠금 없음)")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, needs_out, text in (("check", False, "고정값·런타임·데이터·모델 검증만 (DB·출력·모델 로드 없음)"),
                                  ("run", True, "검증 후 dev_eval run (A/B)"),
                                  ("answer", True, "검증 후 dev_eval answer"),
                                  ("compare-bc", True, "검증 후 dev_eval compare-bc (repeat 고정)")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--model-dir", type=Path, required=True, help="고정 E5 스냅숏 폴더")
        if needs_out:
            p.add_argument("--out", type=Path, required=True, help="결과·DB를 저장할 새 폴더 (dev_eval 규칙)")
        p.add_argument("--model-revision", default=None, help="선택: 주면 고정 리비전과 정확히 같아야 함")
    return parser


def _fail(err, command):
    emit_json({"status": "error", "command": command,
               "error": {"code": err.code, "step": err.step, "message": err.message, "problems": err.problems}},
              indent=2)
    emit_text(f"[FAIL] feature=frozen-dev-eval step={err.step}\n"
              f"cause : {err.code} — {err.message} (문제 {len(err.problems)}건)\n"
              f"action: 중단 — 고정값을 바꾸거나 재잠그지 말고 모델·데이터·코드를 고정 상태로 되돌린 뒤 다시 실행한다\n"
              f"where : {MANIFEST_REL}", sys.stderr)


def main(argv=None):
    args = build_parser().parse_args(argv)
    out = getattr(args, "out", None)
    try:
        manifest, manifest_sha, canonical_sha = load_manifest()
        revision = manifest["model"]["revision"]
        if args.model_revision is not None and args.model_revision != revision:
            raise FrozenError("MODEL_REVISION_DRIFT", "--model-revision이 고정 리비전과 다릅니다.",
                              [f"{args.model_revision!r} != 고정 {revision}"], "arguments")
        model_dir = args.model_dir.resolve()
        if out is not None and out.resolve().is_relative_to(model_dir):
            raise FrozenError("OUT_IN_MODEL_DIR", "--out은 모델 폴더 안에 둘 수 없습니다.", step="arguments")
        dev_eval = import_dev_eval()
        runtime = verify_runtime(dev_eval, manifest)
        data = verify_data(dev_eval, manifest)
        model = verify_model(model_dir, manifest)
    except FrozenError as err:
        _fail(err, args.command)
        return EXIT_VERIFY
    public_model = {k: v for k, v in model.items() if not k.startswith("_")}
    provenance = {"entrypoint": manifest["entrypoint"], "manifest": MANIFEST_REL, "manifest_sha256": manifest_sha,
                  "manifest_canonical_sha256": canonical_sha, "schema": manifest["schema"],
                  "model_revision": revision, "model_revision_asserted": args.model_revision is not None,
                  "model": public_model, "data": data, "settings": manifest["settings"],
                  "runtime": runtime}
    if args.command == "check":
        emit_json(dict({"status": "ok", "command": "check"}, **provenance), indent=2)
        return 0

    dev_argv = [args.command, "--model-dir", str(model_dir), "--out", str(out), "--model-revision", revision]
    if args.command == "compare-bc":
        dev_argv += ["--repeat", str(manifest["settings"]["compare_repeat"])]
    code = dev_eval.main(dev_argv)  # normal output, errors and exit codes pass through unchanged
    if code != 0:
        return code
    result_path = out / RESULT_FILES[args.command]
    try:
        problems = post_run_problems(manifest_sha, data, model, manifest)
        if problems:
            raise FrozenError("POST_RUN_DRIFT", "실행 중 고정 대상이 바뀌어 결과에 고정 서명을 넣지 않았습니다.",
                              problems, "post_run")
        stamp_result(result_path, dict(provenance, command=args.command,
                                       stamped_at=datetime.now().isoformat(timespec="seconds")))
    except FrozenError as err:
        _fail(err, args.command)
        return EXIT_INTEGRITY
    except (OSError, ValueError) as exc:
        _fail(FrozenError("RESULT_STAMP_FAILED", f"{type(exc).__name__}: {exc}", step="stamp"), args.command)
        return EXIT_INTEGRITY
    emit_text(f"[OK] frozen manifest sha256={manifest_sha} -> {result_path}", sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
