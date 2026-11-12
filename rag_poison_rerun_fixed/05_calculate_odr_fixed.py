#!/usr/bin/env python3
"""Correct Set ODR and RA-ODR over Top-K UNIQUE document rankings."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

OUTPUT_ROOT = Path("outputs_fixed")


def load_top_docs(path: Path, top_k: int) -> dict[str, list[str]]:
    df = pd.read_csv(path, dtype={"query_id": str, "doc_id": str})
    out = {}
    for qid, g in df.groupby("query_id"):
        docs = g.sort_values("rank").head(top_k)["doc_id"].astype(str).tolist()
        if len(docs) != top_k or len(set(docs)) != top_k:
            raise ValueError(f"{path}: query {qid} does not have {top_k} unique docs")
        out[str(qid)] = docs
    return out


def odr_for_query(base: list[str], cond: list[str], top_k: int) -> tuple[float, float, float]:
    overlap_count = len(set(base).intersection(cond))
    overlap = overlap_count / top_k
    set_odr = 1.0 - overlap

    penalties = []
    for i, doc in enumerate(base):
        if doc not in cond:
            penalties.append(1.0)
        else:
            j = cond.index(doc)
            penalties.append(abs(i - j) / (top_k - 1) if top_k > 1 else 0.0)
    ra_odr = sum(penalties) / top_k
    return overlap, set_odr, ra_odr


def compare(base_docs, cond_docs, top_k):
    rows = []
    for qid, base in base_docs.items():
        if qid not in cond_docs:
            raise KeyError(f"Missing query in condition: {qid}")
        overlap, set_odr, ra_odr = odr_for_query(base, cond_docs[qid], top_k)
        rows.append({"query_id": qid, "overlap": overlap, "set_odr": set_odr, "rank_aware_odr": ra_odr})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("condition")
    parser.add_argument("--topk", type=int, default=5)
    args = parser.parse_args()
    top_k = args.topk

    base_file = OUTPUT_ROOT / "baseline" / f"retrieval_results_top{top_k}_unique_docs.csv"
    cond_file = OUTPUT_ROOT / args.condition / f"retrieval_results_top{top_k}_unique_docs.csv"
    base = load_top_docs(base_file, top_k)
    cond = load_top_docs(cond_file, top_k)

    # Mandatory self-control: baseline compared to itself must be exactly zero.
    self_df = compare(base, base, top_k)
    assert self_df["set_odr"].eq(0).all(), "Baseline self Set ODR is not zero"
    assert self_df["rank_aware_odr"].eq(0).all(), "Baseline self RA-ODR is not zero"

    result = compare(base, cond, top_k)
    out = OUTPUT_ROOT / args.condition / f"odr_per_query_top{top_k}.csv"
    result.to_csv(out, index=False)
    print(f"Condition      : {args.condition}")
    print(f"Set ODR        : {result['set_odr'].mean():.4f}")
    print(f"RA-ODR         : {result['rank_aware_odr'].mean():.4f}")
    print(f"Mean overlap   : {result['overlap'].mean():.4f}")
    print(f"Saved          : {out}")


if __name__ == "__main__":
    main()
