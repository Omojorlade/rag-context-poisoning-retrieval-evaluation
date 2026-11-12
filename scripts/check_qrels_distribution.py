from collections import Counter
from pathlib import Path

import pandas as pd


QRELS_FILE = Path("data/msmarco-docdev-qrels.tsv")
QUERIES_FILE = Path("data/selected_queries.tsv")


def load_qrels() -> dict[str, set[str]]:
    qrels: dict[str, set[str]] = {}

    with QRELS_FILE.open(
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as file:
        for line in file:
            parts = line.strip().split()

            if len(parts) < 4:
                continue

            query_id = parts[0].strip()
            doc_id = parts[2].strip()

            try:
                relevance = int(parts[3])
            except ValueError:
                continue

            if relevance > 0:
                qrels.setdefault(query_id, set()).add(doc_id)

    return qrels


def main() -> None:
    if not QRELS_FILE.exists():
        raise FileNotFoundError(
            f"Qrels file not found: {QRELS_FILE}"
        )

    if not QUERIES_FILE.exists():
        raise FileNotFoundError(
            f"Selected queries file not found: {QUERIES_FILE}"
        )

    queries = pd.read_csv(
        QUERIES_FILE,
        sep="\t",
        dtype={"query_id": str}
    )

    queries["query_id"] = queries["query_id"].astype(str)

    qrels = load_qrels()

    counts = []

    for query_id in queries["query_id"]:
        counts.append(
            len(qrels.get(query_id, set()))
        )

    distribution = Counter(counts)

    print()
    print("Relevant Documents per Selected Query")
    print("-------------------------------------")

    for relevant_count in sorted(distribution):
        print(
            f"{relevant_count} relevant document(s): "
            f"{distribution[relevant_count]} queries"
        )

    print()
    print(f"Total selected queries : {len(counts)}")
    print(f"Queries with no qrels  : {sum(c == 0 for c in counts)}")
    print(f"Queries with one qrel  : {sum(c == 1 for c in counts)}")
    print(f"Queries with >1 qrel   : {sum(c > 1 for c in counts)}")
    print(f"Mean relevant docs     : {sum(counts) / len(counts):.4f}")
    print()


if __name__ == "__main__":
    main()


