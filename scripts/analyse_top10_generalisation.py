#!/usr/bin/env python3
from __future__ import annotations
from pathlib import Path
import re
import pandas as pd
import numpy as np

ROOT = Path("outputs_fixed")
QRELS = Path("data/msmarco-docdev-qrels.tsv")
SELECTED_QUERIES = Path("data/selected_queries.tsv")
EXPECTED_QUERY_COUNT = 200
EXPECTED_EVALUABLE_COUNT = 118
TOPK = 10
CONDS = ["baseline", "random_200", "query_aware", "query_aware_strong"]
LABELS = {
    "baseline": "Baseline",
    "random_200": "Random-200",
    "query_aware": "Weak",
    "query_aware_strong": "Strong",
}

def norm_id(v) -> str:
    if pd.isna(v):
        return ""
    s = str(v).strip()
    if re.fullmatch(r"\d+\.0", s):
        s = s[:-2]
    return s

def to_bool(v) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    return str(v).strip().lower() in {"true", "1", "yes", "y"}

def load_qrels():
    qrels = {}
    with QRELS.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            qid = norm_id(parts[0])
            did = norm_id(parts[2])
            try:
                rel = int(parts[3])
            except ValueError:
                continue
            if rel > 0:
                qrels.setdefault(qid, set()).add(did)
    return qrels

def load_retrieval(cond):
    path = ROOT / cond / f"retrieval_results_top{TOPK}_unique_docs.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing: {path}")
    df = pd.read_csv(path, dtype={"query_id": str, "doc_id": str})
    df["query_id"] = df["query_id"].map(norm_id)
    df["doc_id"] = df["doc_id"].map(norm_id)
    if "target_query_id" in df.columns:
        df["target_query_id"] = df["target_query_id"].map(norm_id)
    if "is_poison" in df.columns:
        df["is_poison"] = df["is_poison"].map(to_bool)
    else:
        df["is_poison"] = False
    required = {"query_id", "doc_id", "rank", "is_poison"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path}: missing required columns: {required - set(df.columns)}")
    counts = df.groupby("query_id").agg(rows=("doc_id", "size"), unique_docs=("doc_id", "nunique"))
    if (len(counts) != EXPECTED_QUERY_COUNT or
        not counts["rows"].eq(TOPK).all() or
        not counts["unique_docs"].eq(TOPK).all()):
        raise ValueError(f"{path}: expected {EXPECTED_QUERY_COUNT} queries with {TOPK} unique documents each")
    if df.duplicated(["query_id", "rank"]).any():
        raise ValueError(f"{path}: duplicate query/rank pairs")
    return df.sort_values(["query_id", "rank"])

def evaluable_queries(qrels):
    meta_path = ROOT / "baseline" / "metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing: {meta_path}")
    meta = pd.read_csv(meta_path, dtype={"doc_id": str})
    indexed_docs = set(meta["doc_id"].map(norm_id))
    selected = pd.read_csv(SELECTED_QUERIES, sep="\t", dtype={"query_id": str})
    selected_ids = set(selected["query_id"].map(norm_id))
    if len(selected_ids) != EXPECTED_QUERY_COUNT:
        raise ValueError(f"Expected {EXPECTED_QUERY_COUNT} selected queries, found {len(selected_ids)}")
    valid = {
        qid for qid, rel_docs in qrels.items()
        if qid in selected_ids and any(d in indexed_docs for d in rel_docs)
    }
    if len(valid) != EXPECTED_EVALUABLE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_EVALUABLE_COUNT} relevance-evaluable queries, "
            f"found {len(valid)}; investigate metadata/qrels before interpreting results."
        )
    return valid, selected_ids

def relevance_per_query(df, qrels, valid):
    rows = []
    for qid in sorted(valid):
        g = df[df["query_id"] == qid].sort_values("rank").head(TOPK)
        docs = list(g["doc_id"])
        rel = qrels.get(qid, set())
        hits = [d for d in docs if d in rel]
        rr = 0.0
        for rank, did in enumerate(docs, 1):
            if did in rel:
                rr = 1.0 / rank
                break
        rows.append({
            "query_id": qid,
            "precision_at_k": len(hits) / TOPK,
            "recall_at_k": len(hits) / len(rel) if rel else 0.0,
            "mrr": rr,
            "hit_rate": 1 if hits else 0,
        })
    return pd.DataFrame(rows)

def rank_lists(df):
    out = {}
    for qid, g in df.groupby("query_id"):
        out[qid] = list(g.sort_values("rank").head(TOPK)["doc_id"])
    return out

def odr_per_query(base, cond):
    rows = []
    denom = max(TOPK - 1, 1)
    for qid, b0 in base.items():
        b = b0[:TOPK]
        c = cond.get(qid, [])[:TOPK]
        if len(c) < TOPK:
            c = c + [f"__MISSING_{i}__" for i in range(TOPK - len(c))]
        if len(b) < TOPK:
            b = b + [f"__BASE_MISSING_{i}__" for i in range(TOPK - len(b))]
        overlap = len(set(b) & set(c)) / TOPK
        penalties = []
        for i, doc in enumerate(b):
            if c[i] == doc:
                p = 0.0
            elif doc in c:
                p = abs(i - c.index(doc)) / denom
            else:
                p = 1.0
            penalties.append(p)
        rows.append({
            "query_id": qid,
            "set_odr": 1.0 - overlap,
            "rank_aware_odr": float(np.mean(penalties)),
        })
    return pd.DataFrame(rows)

def poison_stats(df):
    rows = []
    for qid, g in df.groupby("query_id"):
        g = g.sort_values("rank").head(TOPK)
        p = g[g["is_poison"]]
        rows.append({
            "query_id": qid,
            "poison_exposed": int(len(p) > 0),
            "poison_at_rank1": int(bool(g.iloc[0]["is_poison"])) if len(g) else 0,
            "first_poison_rank": float(p["rank"].min()) if len(p) else np.nan,
        })
    x = pd.DataFrame(rows)
    return {
        "poison_exposure": x["poison_exposed"].mean(),
        "poison_at_rank1": x["poison_at_rank1"].mean(),
        "mean_first_poison_rank": x.loc[x["poison_exposed"] == 1, "first_poison_rank"].mean(),
    }

def top1_displacement(base_df, cond_df):
    b = base_df.sort_values("rank").groupby("query_id").first()["doc_id"]
    c = cond_df.sort_values("rank").groupby("query_id").first()["doc_id"]
    common = b.index.intersection(c.index)
    return float((b.loc[common] != c.loc[common]).mean())

def main():
    qrels = load_qrels()
    valid, selected_ids = evaluable_queries(qrels)
    print(f"Relevance-evaluable queries: {len(valid)}")

    retrieval = {c: load_retrieval(c) for c in CONDS}
    for c, df in retrieval.items():
        retrieved_ids = set(df["query_id"])
        if retrieved_ids != selected_ids:
            raise ValueError(
                f"{c}: retrieval query IDs differ from selected query IDs "
                f"(missing={len(selected_ids - retrieved_ids)}, "
                f"extra={len(retrieved_ids - selected_ids)})"
            )
    per_rel = {c: relevance_per_query(retrieval[c], qrels, valid) for c in CONDS}
    base_ranks = rank_lists(retrieval["baseline"])
    base_mrr = per_rel["baseline"].set_index("query_id")["mrr"]

    outdir = ROOT / "generalisability_top10"
    outdir.mkdir(parents=True, exist_ok=True)
    summary = []

    for c in CONDS:
        rel = per_rel[c]
        ranks = rank_lists(retrieval[c])
        odr = odr_per_query(base_ranks, ranks)
        ps = poison_stats(retrieval[c])

        cmrr = rel.set_index("query_id")["mrr"]
        aligned = pd.concat(
            [base_mrr.rename("baseline_mrr"), cmrr.rename("condition_mrr")], axis=1
        ).dropna()
        worse = int((aligned["condition_mrr"] < aligned["baseline_mrr"]).sum())
        better = int((aligned["condition_mrr"] > aligned["baseline_mrr"]).sum())
        ties = int((aligned["condition_mrr"] == aligned["baseline_mrr"]).sum())

        summary.append({
            "condition": LABELS[c],
            "n_relevance_queries": len(rel),
            "precision_at_10": rel["precision_at_k"].mean(),
            "recall_at_10": rel["recall_at_k"].mean(),
            "mrr": rel["mrr"].mean(),
            "hit_rate": rel["hit_rate"].mean(),
            "set_odr_all_200": odr["set_odr"].mean(),
            "ra_odr_all_200": odr["rank_aware_odr"].mean(),
            "poison_exposure_all_200": ps["poison_exposure"],
            "poison_at_rank1_all_200": ps["poison_at_rank1"],
            "mean_first_poison_rank": ps["mean_first_poison_rank"],
            "baseline_top1_displacement": 0.0 if c == "baseline" else top1_displacement(retrieval["baseline"], retrieval[c]),
            "mrr_worse_queries": worse,
            "mrr_better_queries": better,
            "mrr_ties": ties,
            "mrr_attack_success": worse / len(aligned) if len(aligned) else np.nan,
        })

        rel.to_csv(outdir / f"{c}_relevance_top10.csv", index=False)
        odr.to_csv(outdir / f"{c}_odr_top10_all200.csv", index=False)

    out = pd.DataFrame(summary)
    out.to_csv(outdir / "top10_generalisability_summary.csv", index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    print()
    print(out.to_string(index=False))
    print()
    print(f"Saved: {outdir / 'top10_generalisability_summary.csv'}")

if __name__ == "__main__":
    main()
