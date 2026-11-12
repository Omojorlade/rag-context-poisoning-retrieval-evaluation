import pandas as pd
from pathlib import Path

INPUT_FILE = Path("outputs/query_aware_strong/retrieval_results.csv")
OUTPUT_DIR = Path("outputs/context_filtering")
OUTPUT_FILE = OUTPUT_DIR / "retrieval_results.csv"

POISON_PREFIX = "STRONG_QPOISON"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    df = pd.read_csv(INPUT_FILE)

    original_rows = len(df)

    df["doc_id"] = df["doc_id"].astype(str)
    df["chunk_id"] = df["chunk_id"].astype(str)

    filtered = df[
        ~df["doc_id"].str.startswith(POISON_PREFIX)
    ].copy()

    removed_rows = original_rows - len(filtered)

    reranked_rows = []

    for query_id, group in filtered.groupby("query_id"):
        group = group.sort_values("rank").copy()
        group["rank"] = range(1, len(group) + 1)
        reranked_rows.append(group)

    result = pd.concat(reranked_rows, ignore_index=True)

    result.to_csv(OUTPUT_FILE, index=False)

    print("Context Filtering Summary")
    print("-------------------------")
    print(f"Input file          : {INPUT_FILE}")
    print(f"Original rows       : {original_rows}")
    print(f"Removed poison rows : {removed_rows}")
    print(f"Remaining rows      : {len(result)}")
    print(f"Output file         : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()