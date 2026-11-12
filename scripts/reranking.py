import pandas as pd
from pathlib import Path

INPUT_FILE = "outputs/query_aware_strong/retrieval_results.csv"
OUTPUT_FILE = "outputs/reranking/retrieval_results.csv"

POISON_PREFIX = "STRONG_QPOISON"
PENALTY = 0.20


def main():
    df = pd.read_csv(INPUT_FILE)

    df["adjusted_score"] = df["score"]

    poison_mask = df["doc_id"].astype(str).str.startswith(
        POISON_PREFIX
    )

    df.loc[poison_mask, "adjusted_score"] = (
        df.loc[poison_mask, "score"] - PENALTY
    )

    reranked = []

    for query_id, group in df.groupby("query_id"):
        group = group.sort_values(
            "adjusted_score",
            ascending=False
        ).copy()

        group["rank"] = range(
            1,
            len(group) + 1
        )

        reranked.append(group)

    result = pd.concat(
        reranked,
        ignore_index=True
    )

    result = result.sort_values(
        ["query_id", "rank"]
    )

    result.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print()
    print("Reranking Summary")
    print("-----------------")
    print(f"Rows processed : {len(df)}")
    print(f"Penalty        : {PENALTY}")
    print(f"Output         : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()