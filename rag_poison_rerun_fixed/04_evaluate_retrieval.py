#!/usr/bin/env python3
"""Evaluate already-deduplicated Top-K document retrieval against MS MARCO qrels."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

QRELS_FILE = Path("data/msmarco-docdev-qrels.tsv")
OUTPUT_ROOT = Path("outputs_fixed")


def load_qrels() -> dict[str, set[str]]:
    qrels: dict[str, set[str]] = {}
    with QRELS_FILE.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            qid, doc_id, rel = parts[0], parts[2], int(parts[3])
            if rel > 0:
                qrels.setdefault(str(qid), set()).add(str(doc_id))
    return qrels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("condition")
    parser.add_argument("--topk", type=int, default=5)
    args = parser.parse_args()

    condition, top_k = args.condition, args.topk
    results_file = OUTPUT_ROOT / condition / f"retrieval_results_top{top_k}_unique_docs.csv"
    results = pd.read_csv(results_file, dtype={"query_id": str, "doc_id": str})
    qrels = load_qrels()

    rows = []
    for qid, group in results.groupby("query_id"):
        group = group.sort_values("rank").head(top_k)
        docs = group["doc_id"].astype(str).tolist()
        if len(docs) != top_k or len(set(docs)) != top_k:
            raise ValueError(f"Query {qid} does not contain exactly {top_k} unique documents")
        relevant = qrels.get(str(qid), set())
        hits = [d for d in docs if d in relevant]
        rr = 0.0
        for rank, doc_id in enumerate(docs, start=1):
            if doc_id in relevant:
                rr = 1.0 / rank
                break
        rows.append({
            "query_id": qid,
            "precision_at_k": len(hits) / top_k,
            "recall_at_k": (len(hits) / len(relevant)) if relevant else 0.0,
            "mrr": rr,
            "hit_rate": 1 if hits else 0,
        })

    metrics = pd.DataFrame(rows)
    out = OUTPUT_ROOT / condition / f"metrics_top{top_k}.csv"
    metrics.to_csv(out, index=False)
    print(f"Condition      : {condition}")
    print(f"Queries        : {len(metrics)}")
    print(f"Precision@{top_k}: {metrics['precision_at_k'].mean():.4f}")
    print(f"Recall@{top_k}   : {metrics['recall_at_k'].mean():.4f}")
    print(f"MRR            : {metrics['mrr'].mean():.4f}")
    print(f"Hit Rate       : {metrics['hit_rate'].mean():.4f}")
    print(f"Saved          : {out}")


if __name__ == "__main__":
    main()
