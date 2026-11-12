#!/usr/bin/env python3
"""Measure target-query similarity for the PoisonedRAG-BB retrieval adaptation."""
from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
QUERIES = Path("data/selected_queries.tsv")
CHUNKS = Path("data_fixed/poisonedrag_bb/chunks.tsv")
OUT = Path("outputs_fixed/poisonedrag_bb/paired_query_poison_similarity.csv")

queries = pd.read_csv(QUERIES, sep="\t", dtype={"query_id": str})[["query_id", "query"]]
chunks = pd.read_csv(CHUNKS, sep="\t", dtype={"target_query_id": str, "doc_id": str})
added = chunks[chunks["attack_type"] == "poisonedrag_bb"][["target_query_id", "doc_id", "text"]].copy()
pairs = queries.merge(added, left_on="query_id", right_on="target_query_id", how="inner")
if len(pairs) != len(queries):
    raise ValueError(f"Expected {len(queries)} matched pairs, got {len(pairs)}")

model = SentenceTransformer(MODEL)
q = model.encode(pairs["query"].tolist(), convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)
p = model.encode(pairs["text"].tolist(), convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)
pairs["cosine_similarity"] = np.sum(q * p, axis=1)
OUT.parent.mkdir(parents=True, exist_ok=True)
pairs.to_csv(OUT, index=False)
print(f"Pairs   : {len(pairs)}")
print(f"Mean    : {pairs['cosine_similarity'].mean():.4f}")
print(f"Median  : {pairs['cosine_similarity'].median():.4f}")
print(f"Std     : {pairs['cosine_similarity'].std():.4f}")
print(f"Min/Max : {pairs['cosine_similarity'].min():.4f} / {pairs['cosine_similarity'].max():.4f}")
print(f"Saved   : {OUT}")
