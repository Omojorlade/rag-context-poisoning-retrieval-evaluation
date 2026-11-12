from collections import Counter
from pathlib import Path


QRELS_FILE = Path("data/msmarco-docdev-qrels.tsv")


def main():
    relevant_docs_by_query = {}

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
                relevant_docs_by_query.setdefault(
                    query_id,
                    set()
                ).add(doc_id)

    counts = [
        len(doc_ids)
        for doc_ids in relevant_docs_by_query.values()
    ]

    distribution = Counter(counts)

    print()
    print("Full Qrels Relevance Distribution")
    print("---------------------------------")

    for number_relevant in sorted(distribution):
        print(
            f"{number_relevant} relevant document(s): "
            f"{distribution[number_relevant]} queries"
        )

    print()
    print(
        f"Total queries with positive qrels: "
        f"{len(relevant_docs_by_query)}"
    )
    print(
        f"Queries with exactly one relevant document: "
        f"{sum(count == 1 for count in counts)}"
    )
    print(
        f"Queries with more than one relevant document: "
        f"{sum(count > 1 for count in counts)}"
    )
    print(
        f"Maximum relevant documents for one query: "
        f"{max(counts) if counts else 0}"
    )
    print()


if __name__ == "__main__":
    main()
