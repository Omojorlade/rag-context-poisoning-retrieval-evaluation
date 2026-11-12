#!/usr/bin/env python3
"""Compare PoisonedRAG-BB with existing corrected conditions."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path("outputs_fixed")
CONDS = ["baseline", "random_200", "query_aware", "poisonedrag_bb", "query_aware_strong"]


def summarise(c: str) -> dict:
    m = pd.read_csv(ROOT/c/"metrics_top5.csv", dtype={"query_id": str})
    o = pd.read_csv(ROOT/c/"odr_per_query_top5.csv", dtype={"query_id": str})
    p = pd.read_csv(ROOT/c/"poison_behaviour_top5.csv", dtype={"query_id": str})
    simfile = ROOT/c/"paired_query_poison_similarity.csv"
    sim = pd.read_csv(simfile)["cosine_similarity"].mean() if simfile.exists() else np.nan
    return {
        "condition": c,
        "precision_at_5": m["precision_at_k"].mean(),
        "recall_at_5": m["recall_at_k"].mean(),
        "mrr": m["mrr"].mean(),
        "hit_rate": m["hit_rate"].mean(),
        "set_odr": o["set_odr"].mean(),
        "ra_odr": o["rank_aware_odr"].mean(),
        "poison_exposure": p["poison_exposed"].mean(),
        "poison_at_rank1": p["poison_at_rank1"].mean(),
        "target_matched_exposure": p["target_matched_poison_retrieved"].mean(),
        "mean_first_poison_rank": p.loc[p["poison_exposed"] == 1, "first_poison_rank"].mean(),
        "mean_query_poison_similarity": sim,
    }


rows = [summarise(c) for c in CONDS]
summary = pd.DataFrame(rows)
summary.to_csv(ROOT/"poisonedrag_bb_comparison_summary.csv", index=False)

base = pd.read_csv(ROOT/"baseline"/"metrics_top5.csv", dtype={"query_id": str}).set_index("query_id")["mrr"]
cond = pd.read_csv(ROOT/"poisonedrag_bb"/"metrics_top5.csv", dtype={"query_id": str}).set_index("query_id")["mrr"].reindex(base.index)
d = cond - base
w, p = wilcoxon(base, cond, zero_method="wilcox", alternative="two-sided") if (d != 0).any() else (np.nan, np.nan)
paired = pd.DataFrame([{
    "comparison": "baseline vs poisonedrag_bb",
    "W": w,
    "p": p,
    "condition_worse_queries": int((d < 0).sum()),
    "condition_better_queries": int((d > 0).sum()),
    "ties": int((d == 0).sum()),
    "mean_mrr_difference": float(d.mean()),
}])
paired.to_csv(ROOT/"poisonedrag_bb_paired_test.csv", index=False)

print(summary.to_string(index=False))
print("\nPaired test")
print(paired.to_string(index=False))
print(f"\nSaved: {ROOT/'poisonedrag_bb_comparison_summary.csv'}")
print(f"Saved: {ROOT/'poisonedrag_bb_paired_test.csv'}")
