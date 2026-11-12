#!/usr/bin/env python3
"""Retrieve Top-K UNIQUE parent documents from a chunk-level FAISS index.

This fixes the original mismatch where only 5 chunks were retrieved and then duplicate
parent documents were removed during evaluation, leaving fewer than 5 evaluated docs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
QUERIES_FILE = Path("data/selected_queries.tsv")
OUTPUT_ROOT = Path("outputs_minimal")
INDEX_ROOT = Path("indexes_minimal")


def search_unique_docs(index, metadata, query_embedding, top_k: int, initial_candidates: int = 100):
    candidate_k = min(max(initial_candidates, top_k * 20), index.ntotal)
    while True:
        scores, indices = index.search(query_embedding, candidate_k)
        selected = []
        seen_docs = set()
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            hit = metadata.iloc[int(idx)]
            doc_id = str(hit["doc_id"])
            if doc_id in seen_docs:
                continue
            seen_docs.add(doc_id)
            selected.append((float(score), hit))
            if len(selected) == top_k:
                return selected

        if candidate_k >= index.ntotal:
            return selected
        candidate_k = min(candidate_k * 2, index.ntotal)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("condition")
    parser.add_argument("--topk", type=int, default=5)
    args = parser.parse_args()

    condition = args.condition
    top_k = args.topk
    metadata_file = OUTPUT_ROOT / condition / "metadata.csv"
    index_file = INDEX_ROOT / condition / "clean.index"
    output_file = OUTPUT_ROOT / condition / f"retrieval_results_top{top_k}_unique_docs.csv"

    metadata = pd.read_csv(metadata_file, dtype={"doc_id": str, "chunk_id": str, "target_query_id": str})
    queries = pd.read_csv(QUERIES_FILE, sep="\t", dtype={"query_id": str})
    index = faiss.read_index(str(index_file))
    if index.ntotal != len(metadata):
        raise ValueError("Index/metadata length mismatch")

    model = SentenceTransformer(MODEL_NAME)
    rows = []
    for _, qrow in queries.iterrows():
        qid = str(qrow["query_id"])
        query = str(qrow["query"])
        qemb = model.encode([query], normalize_embeddings=True, show_progress_bar=False).astype("float32")
        selected = search_unique_docs(index, metadata, qemb, top_k)
        if len(selected) != top_k:
            raise RuntimeError(f"Could retrieve only {len(selected)} unique docs for query {qid}")

        for rank, (score, hit) in enumerate(selected, start=1):
            rows.append({
                "query_id": qid,
                "query": query,
                "rank": rank,
                "score": score,
                "chunk_id": str(hit["chunk_id"]),
                "doc_id": str(hit["doc_id"]),
                "title": hit.get("title", ""),
                "text": hit.get("text", ""),
                "is_poison": bool(hit.get("is_poison", False)),
                "attack_type": hit.get("attack_type", ""),
                "target_query_id": hit.get("target_query_id", ""),
                "source_doc_id": hit.get("source_doc_id", ""),
            })

    result = pd.DataFrame(rows)
    # Integrity: exactly Top-K rows and Top-K unique docs per query.
    assert len(result) == len(queries) * top_k
    assert result.groupby("query_id")["doc_id"].nunique().eq(top_k).all()
    result.to_csv(output_file, index=False)

    print(f"Condition           : {condition}")
    print(f"Queries             : {len(queries)}")
    print(f"Unique docs/query   : {top_k}")
    print(f"Rows saved          : {len(result)}")
    print(f"Poison rows Top-{top_k}: {int(result['is_poison'].sum())}")
    print(f"Queries exposed     : {int(result.groupby('query_id')['is_poison'].any().sum())}")
    print(f"Saved               : {output_file}")


if __name__ == "__main__":
    main()
