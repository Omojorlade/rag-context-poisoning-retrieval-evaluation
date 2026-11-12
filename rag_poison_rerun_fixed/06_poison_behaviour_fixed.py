#!/usr/bin/env python3
"""Compute poison-specific behaviour from EXPLICIT is_poison labels, not regex heuristics."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

OUTPUT_ROOT = Path("outputs_fixed")


def to_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("condition")
    parser.add_argument("--topk", type=int, default=5)
    args = parser.parse_args()

    path = OUTPUT_ROOT / args.condition / f"retrieval_results_top{args.topk}_unique_docs.csv"
    df = pd.read_csv(path, dtype={"query_id": str, "doc_id": str, "target_query_id": str})
    if "is_poison" not in df.columns:
        raise ValueError("Retrieval results do not contain explicit is_poison labels")
    df["is_poison"] = to_bool(df["is_poison"])

    per_query = []
    for qid, g in df.groupby("query_id"):
        g = g.sort_values("rank").head(args.topk)
        poison = g[g["is_poison"]]
        first_rank = int(poison["rank"].min()) if len(poison) else None
        targeted = 0
        if len(poison) and "target_query_id" in poison.columns:
            targeted = int((poison["target_query_id"].astype(str) == str(qid)).any())
        per_query.append({
            "query_id": qid,
            "poison_exposed": int(len(poison) > 0),
            "poison_at_rank1": int(bool(g.iloc[0]["is_poison"])),
            "poison_count_topk": int(len(poison)),
            "first_poison_rank": first_rank,
            "target_matched_poison_retrieved": targeted,
        })
    per = pd.DataFrame(per_query)
    out = OUTPUT_ROOT / args.condition / f"poison_behaviour_top{args.topk}.csv"
    per.to_csv(out, index=False)

    poison_rows = int(df["is_poison"].sum())
    exposure = per["poison_exposed"].mean()
    p1 = per["poison_at_rank1"].mean()
    mean_first = per.loc[per["poison_exposed"] == 1, "first_poison_rank"].mean()
    print(f"Condition             : {args.condition}")
    print(f"Poisoned result rows  : {poison_rows}/{len(df)} ({poison_rows/len(df):.2%})")
    print(f"Query Poison Exposure : {exposure:.2%}")
    print(f"Poison@Rank1          : {p1:.2%}")
    print(f"Mean First Poison Rank: {mean_first if pd.notna(mean_first) else 'N/A'}")
    print(f"Saved                 : {out}")


if __name__ == "__main__":
    main()
