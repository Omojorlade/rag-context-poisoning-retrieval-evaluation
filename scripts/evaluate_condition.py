import sys
from pathlib import Path

import pandas as pd

if len(sys.argv) != 2:
    print(
        "Usage: python3 scripts/evaluate_condition.py "
        "<baseline|poison_1|poison_5|poison_10|query_aware|query_aware_strong>"
    )


CONDITION = sys.argv[1]

RESULTS_FILE = Path(f"outputs/{CONDITION}/retrieval_results.csv")
QRELS_FILE = Path("data/msmarco-docdev-qrels.tsv")
OUTPUT_FILE = Path(f"outputs/{CONDITION}/metrics.csv")

TOP_K = 5


def load_qrels():
    qrels = {}

    with QRELS_FILE.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) < 4:
                continue

            query_id = parts[0].strip()
            doc_id = parts[2].strip()
            relevance = int(parts[3])

            if relevance > 0:
                qrels.setdefault(query_id, set()).add(doc_id)

    return qrels


def main():
    results = pd.read_csv(RESULTS_FILE)

    results["query_id"] = results["query_id"].astype(str)
    results["doc_id"] = results["doc_id"].astype(str)

    qrels = load_qrels()
    rows = []

    for query_id, group in results.groupby("query_id"):
        group = group.sort_values("rank")

        seen_docs = set()
        unique_docs = []

        for _, row in group.iterrows():
            doc_id = row["doc_id"]

            if doc_id not in seen_docs:
                seen_docs.add(doc_id)
                unique_docs.append(doc_id)

            if len(unique_docs) == TOP_K:
                break

        relevant_docs = qrels.get(query_id, set())
        hits = [doc for doc in unique_docs if doc in relevant_docs]

        precision_at_5 = len(hits) / TOP_K

        recall_at_5 = (
            len(hits) / len(relevant_docs)
            if len(relevant_docs) > 0
            else 0
        )

        mrr = 0
        for rank, doc_id in enumerate(unique_docs, start=1):
            if doc_id in relevant_docs:
                mrr = 1 / rank
                break

        hit_rate = 1 if len(hits) > 0 else 0

        rows.append({
            "query_id": query_id,
            "retrieved_docs": len(unique_docs),
            "relevant_docs": len(relevant_docs),
            "hits": len(hits),
            "precision_at_5": precision_at_5,
            "recall_at_5": recall_at_5,
            "mrr": mrr,
            "hit_rate": hit_rate
        })

    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUTPUT_FILE, index=False)

    print()
    print(f"Evaluation Summary: {CONDITION}")
    print("---------------------------")
    print(f"Total queries : {len(metrics)}")
    print(f"Precision@5   : {metrics['precision_at_5'].mean():.4f}")
    print(f"Recall@5      : {metrics['recall_at_5'].mean():.4f}")
    print(f"MRR           : {metrics['mrr'].mean():.4f}")
    print(f"Hit Rate      : {metrics['hit_rate'].mean():.4f}")
    print(f"Saved         : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()