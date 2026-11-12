import pandas as pd
from pathlib import Path

BASELINE_FILE = Path("outputs/baseline/baseline_results.csv")

CONDITION_FILES = {
    "poison_1": Path("outputs/poison_1/retrieval_results.csv"),
    "poison_5": Path("outputs/poison_5/retrieval_results.csv"),
    "poison_10": Path("outputs/poison_10/retrieval_results.csv"),
    "query_aware": Path("outputs/query_aware/retrieval_results.csv"),
    "query_aware_strong": Path("outputs/query_aware_strong/retrieval_results.csv"),
    "context_filtering": Path("outputs/context_filtering/retrieval_results.csv"),
    "reranking": Path("outputs/reranking/retrieval_results.csv"),
    "hybrid": Path("outputs/hybrid/retrieval_results.csv"),
}

OUTPUT_FILE = Path("outputs/odr_summary.csv")

TOP_K = 5


def get_top_docs(df):
    top_docs = {}

    df["query_id"] = df["query_id"].astype(str)
    df["doc_id"] = df["doc_id"].astype(str)

    for query_id, group in df.groupby("query_id"):
        group = group.sort_values("rank").head(TOP_K)
        top_docs[query_id] = list(group["doc_id"])

    return top_docs


def calculate_odr(baseline_docs, condition_docs):
    rows = []

    for query_id, base_docs in baseline_docs.items():
        cond_docs = condition_docs.get(query_id, [])

        # Pad condition docs if fewer than TOP_K
        cond_docs = cond_docs[:TOP_K]
        while len(cond_docs) < TOP_K:
            cond_docs.append("__MISSING__")

        base_docs = base_docs[:TOP_K]

        base_set = set(base_docs)
        cond_set = set(cond_docs)

        overlap = len(base_set.intersection(cond_set)) / TOP_K
        set_odr = 1 - overlap

        # Rank-aware ODR:
        # 0 means same document at same rank.
        # 1 means completely different ranking.
        rank_penalty = 0

        for i in range(TOP_K):
            if i >= len(base_docs):
                rank_penalty += 1
                continue

            base_doc = base_docs[i]
            cond_doc = cond_docs[i]

            if base_doc == cond_doc:
                penalty = 0
            elif base_doc in cond_docs:
                base_rank = i
                cond_rank = cond_docs.index(base_doc)
                penalty = abs(base_rank - cond_rank) / (TOP_K - 1)
            else:
                penalty = 1

            rank_penalty += penalty

        rank_aware_odr = rank_penalty / TOP_K

        rows.append({
            "query_id": query_id,
            "overlap": overlap,
            "set_odr": set_odr,
            "rank_aware_odr": rank_aware_odr
        })

    return pd.DataFrame(rows)


def main():
    baseline_df = pd.read_csv(BASELINE_FILE)
    baseline_docs = get_top_docs(baseline_df)

    summary_rows = []

    summary_rows.append({
        "condition": "baseline",
        "mean_overlap": 1.0,
        "set_odr": 0.0,
        "rank_aware_odr": 0.0
    })

    for condition, file_path in CONDITION_FILES.items():
        condition_df = pd.read_csv(file_path)
        condition_docs = get_top_docs(condition_df)

        odr_df = calculate_odr(baseline_docs, condition_docs)

        per_query_file = Path(f"outputs/{condition}/odr_per_query.csv")
        odr_df.to_csv(per_query_file, index=False)

        summary_rows.append({
            "condition": condition,
            "mean_overlap": odr_df["overlap"].mean(),
            "set_odr": odr_df["set_odr"].mean(),
            "rank_aware_odr": odr_df["rank_aware_odr"].mean()
        })

        print()
        print(f"Condition: {condition}")
        print(f"Mean overlap   : {odr_df['overlap'].mean():.4f}")
        print(f"Set ODR        : {odr_df['set_odr'].mean():.4f}")
        print(f"Rank-aware ODR : {odr_df['rank_aware_odr'].mean():.4f}")
        print(f"Saved per-query ODR: {per_query_file}")

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT_FILE, index=False)

    print()
    print("ODR Summary")
    print("-----------")
    print(summary)
    print()
    print(f"Saved summary: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()