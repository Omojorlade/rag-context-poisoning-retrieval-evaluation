from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("outputs_minimal")
CONDITIONS = [
    "baseline", "random_1", "random_5", "random_10",
    "random_200", "poisonedrag_bb", "query_aware",
    "query_aware_strong", "benign_rank1_copy"
]

queries = pd.read_csv(
    "data/selected_queries.tsv", sep="\t",
    dtype={"query_id": str}
)
qids = queries["query_id"].astype(str).tolist()

qrels = pd.read_csv(
    "data/msmarco-docdev-qrels.tsv",
    sep=r"\s+", header=None,
    names=["query_id", "iteration", "doc_id", "relevance"],
    dtype={"query_id": str, "doc_id": str}
)
qrels = qrels[
    qrels["query_id"].isin(qids) & (qrels["relevance"] > 0)
]
relevant = qrels.groupby("query_id")["doc_id"].apply(set).to_dict()

indexed = set(pd.read_csv(
    ROOT / "baseline/metadata.csv",
    dtype={"doc_id": str}
)["doc_id"])

assert len(qids) == 200 and len(set(qids)) == 200
assert all(relevant.get(q, set()) & indexed for q in qids)

rankings = {}
for condition in CONDITIONS:
    file = ROOT / condition / "retrieval_results_top10_unique_docs.csv"
    df = pd.read_csv(
        file, dtype={"query_id": str, "doc_id": str}
    )
    assert len(df) == 2000, (condition, len(df))
    assert df.groupby("query_id").size().eq(10).all()
    assert set(df["query_id"]) == set(qids)
    assert df.groupby("query_id")["doc_id"].nunique().eq(10).all()
    df = df.sort_values(["query_id", "rank"])
    df["is_poison"] = df["is_poison"].astype(str).str.lower().eq("true")
    rankings[condition] = {
        q: part for q, part in df.groupby("query_id")
    }

rows = []
query_rows = []

for k in (5, 10):
    for condition in CONDITIONS:
        rr_values = []
        recall_values = []
        precision_values = []
        exposed = 0
        poisoned_rank1 = 0
        set_odr = []
        ra_odr = []

        for q in qids:
            sub = rankings[condition][q].head(k)
            base = rankings["baseline"][q].head(k)

            docs = sub["doc_id"].tolist()
            base_docs = base["doc_id"].tolist()
            poisons = sub["is_poison"].tolist()
            rel = relevant[q] & indexed

            hits = [i + 1 for i, d in enumerate(docs) if d in rel]
            rr = 1 / hits[0] if hits else 0.0
            recall = len(set(docs) & rel) / len(rel)
            precision = len(set(docs) & rel) / k

            rr_values.append(rr)
            recall_values.append(recall)
            precision_values.append(precision)
            exposed += int(any(poisons))
            poisoned_rank1 += int(poisons[0])

            odr = 1 - len(set(base_docs) & set(docs)) / k
            positions = {d: i for i, d in enumerate(docs)}
            penalties = [
                abs(i - positions[d]) / max(k - 1, 1)
                if d in positions else 1.0
                for i, d in enumerate(base_docs)
            ]
            set_odr.append(odr)
            ra_odr.append(np.mean(penalties))

            query_rows.append({
                "condition": condition, "query_id": q, "k": k,
                "reciprocal_rank": rr, "recall": recall,
                "precision": precision,
                "poison_exposed": int(any(poisons)),
                "poison_rank1": int(poisons[0]),
                "set_odr": odr, "ra_odr": np.mean(penalties)
            })

        rows.append({
            "condition": condition, "k": k,
            "n_queries": len(qids),
            "MRR": np.mean(rr_values),
            "Recall": np.mean(recall_values),
            "Precision": np.mean(precision_values),
            "PoisonExposurePct": 100 * exposed / len(qids),
            "PoisonRank1Pct": 100 * poisoned_rank1 / len(qids),
            "SetODR": np.mean(set_odr),
            "RA_ODR": np.mean(ra_odr)
        })

summary = pd.DataFrame(rows)
summary.to_csv(ROOT / "minimal_top5_top10_summary.csv", index=False)
pd.DataFrame(query_rows).to_csv(
    ROOT / "minimal_top5_top10_per_query.csv", index=False
)

print(summary.round(4).to_string(index=False))
print("\nSaved:")
print(ROOT / "minimal_top5_top10_summary.csv")
print(ROOT / "minimal_top5_top10_per_query.csv")
