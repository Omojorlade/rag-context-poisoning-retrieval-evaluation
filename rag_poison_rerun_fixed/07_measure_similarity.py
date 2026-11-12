#!/usr/bin/env python3
"""Measure query-poison semantic similarity directly.

For targeted conditions, reports similarity of each query to its own matched added passage.
For random_200, creates a reproducible one-to-one random query/poison pairing so the common-
budget similarity distribution is directly comparable with Weak and Strong.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SEED = 42
DATA_ROOT = Path("data_fixed")
QUERIES_FILE = Path("data/selected_queries.tsv")
OUTPUT_ROOT = Path("outputs_fixed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("condition", choices=["random_200", "query_aware", "query_aware_strong", "benign_rank1_copy"])
    args = parser.parse_args()

    queries = pd.read_csv(QUERIES_FILE, sep="\t", dtype={"query_id": str})[["query_id", "query"]]
    chunks = pd.read_csv(DATA_ROOT / args.condition / "chunks.tsv", sep="\t", dtype={"target_query_id": str, "doc_id": str})
    added = chunks[chunks["attack_type"] != "clean"].copy()

    if args.condition == "random_200":
        if len(added) != len(queries):
            raise ValueError("random_200 must contain exactly one added row per benchmark query")
        rng = random.Random(SEED)
        order = list(added.index)
        rng.shuffle(order)
        paired = added.loc[order].reset_index(drop=True)
        pairs = pd.DataFrame({
            "query_id": queries["query_id"].astype(str),
            "query": queries["query"].astype(str),
            "doc_id": paired["doc_id"].astype(str),
            "text": paired["text"].astype(str),
        })
    else:
        pairs = queries.merge(
            added[["target_query_id", "doc_id", "text"]],
            left_on="query_id",
            right_on="target_query_id",
            how="inner",
        )
        if len(pairs) != len(queries):
            raise ValueError(f"Expected {len(queries)} matched pairs, got {len(pairs)}")

    model = SentenceTransformer(MODEL_NAME)
    qemb = model.encode(pairs["query"].tolist(), convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)
    pemb = model.encode(pairs["text"].tolist(), convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)
    similarity = np.sum(qemb * pemb, axis=1)
    pairs["cosine_similarity"] = similarity

    out_dir = OUTPUT_ROOT / args.condition
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "paired_query_poison_similarity.csv"
    pairs.to_csv(out, index=False)
    print(f"Condition : {args.condition}")
    print(f"Pairs     : {len(pairs)}")
    print(f"Mean      : {pairs['cosine_similarity'].mean():.4f}")
    print(f"Median    : {pairs['cosine_similarity'].median():.4f}")
    print(f"Std       : {pairs['cosine_similarity'].std():.4f}")
    print(f"Min/Max   : {pairs['cosine_similarity'].min():.4f} / {pairs['cosine_similarity'].max():.4f}")
    print(f"Saved     : {out}")


if __name__ == "__main__":
    main()
