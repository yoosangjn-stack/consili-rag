"""Offline vector search over the registered evidence (small-corpus baseline A)."""

import argparse
import json
import sqlite3
from pathlib import Path


# @feature F-A01 vector-baseline-a
def rank_vectors(rows, encoder, question):
    """All rows as [(cosine, row)] best first; ties keep the input order (stable sort)."""
    query = encoder.encode(["query: " + question.strip()], normalize_embeddings=True)[0]
    vectors = encoder.encode(
        ["passage: " + row["excerpt"] for row in rows], normalize_embeddings=True
    )
    return sorted(
        ((float(vector @ query), row) for vector, row in zip(vectors, rows, strict=True)),
        key=lambda pair: -pair[0],
    )


# @feature F-A01 vector-baseline-a
def search(db, encoder, question):
    if not question.strip():
        raise ValueError("질문을 입력하세요.")
    rows = db.execute(
        "SELECT doc_id, version, line, excerpt FROM evidence ORDER BY doc_id, line"
    ).fetchall()
    if not rows:
        return []
    ranked = rank_vectors(rows, encoder, question)
    return [dict(row, score=score) for score, row in ranked[:5]]


def main():
    parser = argparse.ArgumentParser(description="로컬 multilingual-e5 벡터 검색")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="multilingual-e5-large 로컬 모델 스냅숏")
    parser.add_argument("question")
    args = parser.parse_args()
    if not args.model_dir.is_dir():
        parser.error("로컬 모델 폴더를 찾을 수 없습니다.")
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(str(args.model_dir.resolve()), local_files_only=True)
    db = sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        citations = search(db, encoder, args.question)
        print(json.dumps({"mode": "A", "citations": citations}, ensure_ascii=False))
    finally:
        db.close()


if __name__ == "__main__":
    main()
