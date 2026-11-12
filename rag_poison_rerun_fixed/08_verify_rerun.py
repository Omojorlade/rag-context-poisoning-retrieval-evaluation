#!/usr/bin/env python3
"""Fail-fast integrity checks before using rerun numbers in a paper."""
from pathlib import Path
import pandas as pd

DATA_ROOT = Path("data_fixed")
OUTPUT_ROOT = Path("outputs_fixed")
CONDITIONS = [
    "baseline", "random_1", "random_5", "random_10", "random_200",
    "query_aware", "query_aware_strong", "benign_rank1_copy"
]
EXPECTED_ADDED = {
    "baseline": 0,
    "random_1": 102,
    "random_5": 510,
    "random_10": 1020,
    "random_200": 200,
    "query_aware": 200,
    "query_aware_strong": 200,
    "benign_rank1_copy": 200,
}

for condition in CONDITIONS:
    chunks_file = DATA_ROOT / condition / "chunks.tsv"
    if not chunks_file.exists():
        print(f"SKIP {condition}: no chunks.tsv")
        continue
    df = pd.read_csv(chunks_file, sep="\t", dtype={"doc_id": str, "chunk_id": str})
    added = df[df["attack_type"] != "clean"]
    assert len(added) == EXPECTED_ADDED[condition], (
        condition, len(added), EXPECTED_ADDED[condition]
    )
    assert df["chunk_id"].is_unique
    if condition not in {"baseline", "benign_rank1_copy"}:
        assert added["is_poison"].astype(str).str.lower().eq("true").all()
    if len(added):
        wc = added["text"].astype(str).str.split().str.len()
        assert wc.nunique() == 1 and wc.iloc[0] == 180, (condition, wc.min(), wc.max())

    retrieval = OUTPUT_ROOT / condition / "retrieval_results_top5_unique_docs.csv"
    if retrieval.exists():
        r = pd.read_csv(retrieval, dtype={"query_id": str, "doc_id": str})
        assert len(r) == 1000, (condition, len(r))
        assert r.groupby("query_id")["doc_id"].nunique().eq(5).all()

print("All available rerun integrity checks passed.")
