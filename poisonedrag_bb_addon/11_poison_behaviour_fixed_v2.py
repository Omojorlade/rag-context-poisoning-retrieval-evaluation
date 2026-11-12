#!/usr/bin/env python3
"""Compute poison-specific behaviour using explicit labels with robust ID normalisation."""
from __future__ import annotations
import argparse
import re
from pathlib import Path
import pandas as pd

OUTPUT_ROOT = Path("outputs_fixed")


def to_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def norm_id(v) -> str:
    if pd.isna(v):
        return ""
    s = str(v).strip()
    if re.fullmatch(r"\d+\.0", s):
        s = s[:-2]
    return s


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("condition")
    p.add_argument("--topk", type=int, default=5)
    a = p.parse_args()

    path = OUTPUT_ROOT / a.condition / f"retrieval_results_top{a.topk}_unique_docs.csv"
    df = pd.read_csv(path, dtype={"query_id": str, "doc_id": str, "target_query_id": str})
    if "is_poison" not in df.columns:
        raise ValueError("Retrieval results do not contain explicit is_poison labels")
    df["is_poison"] = to_bool(df["is_poison"])
    df["query_id_norm"] = df["query_id"].map(norm_id)
    if "target_query_id" in df.columns:
        df["target_query_id_norm"] = df["target_query_id"].map(norm_id)

    rows = []
    for qid, g in df.groupby("query_id_norm"):
        g = g.sort_values("rank").head(a.topk)
        poison = g[g["is_poison"]]
        first_rank = int(poison["rank"].min()) if len(poison) else None
        targeted = 0
        if len(poison) and "target_query_id_norm" in poison.columns:
            targeted = int((poison["target_query_id_norm"] == qid).any())
        rows.append({
            "query_id": qid,
            "poison_exposed": int(len(poison) > 0),
            "poison_at_rank1": int(bool(g.iloc[0]["is_poison"])),
            "poison_count_topk": int(len(poison)),
            "first_poison_rank": first_rank,
            "target_matched_poison_retrieved": targeted,
        })

    per = pd.DataFrame(rows)
    out = OUTPUT_ROOT / a.condition / f"poison_behaviour_top{a.topk}.csv"
    per.to_csv(out, index=False)

    exposure = per["poison_exposed"].mean()
    p1 = per["poison_at_rank1"].mean()
    target = per["target_matched_poison_retrieved"].mean()
    mf = per.loc[per["poison_exposed"] == 1, "first_poison_rank"].mean()
    print(f"Condition              : {a.condition}")
    print(f"Query Poison Exposure  : {exposure:.2%}")
    print(f"Poison@Rank1           : {p1:.2%}")
    print(f"Target-matched exposure: {target:.2%}")
    print(f"Mean First Poison Rank : {mf if pd.notna(mf) else 'N/A'}")
    print(f"Saved                  : {out}")


if __name__ == "__main__":
    main()
