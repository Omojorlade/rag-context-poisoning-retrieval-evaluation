import csv
from pathlib import Path


TREC_QUERIES_FILE = Path(
    "data/trec2019/msmarco-test2019-queries.tsv"
)

TREC_QRELS_FILE = Path(
    "data/trec2019/2019qrels-docs.txt"
)

OUTPUT_FILE = Path(
    "data/trec2019/selected_queries.tsv"
)


def load_judged_query_ids() -> set[str]:
    judged_query_ids: set[str] = set()

    with TREC_QRELS_FILE.open(
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as file:
        for line_number, line in enumerate(file, start=1):
            parts = line.strip().split()

            if len(parts) < 4:
                continue

            query_id = parts[0].strip()
            judged_query_ids.add(query_id)

    return judged_query_ids


def load_query_texts() -> dict[str, str]:
    queries: dict[str, str] = {}

    with TREC_QUERIES_FILE.open(
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as file:
        for line_number, line in enumerate(file, start=1):
            parts = line.rstrip("\n").split("\t", maxsplit=1)

            if len(parts) != 2:
                print(
                    f"Skipping malformed query line "
                    f"{line_number}: {line[:80]}"
                )
                continue

            query_id = parts[0].strip()
            query_text = parts[1].strip()

            if not query_id or not query_text:
                continue

            queries[query_id] = query_text

    return queries


def main() -> None:
    if not TREC_QUERIES_FILE.exists():
        raise FileNotFoundError(
            f"TREC query file not found: {TREC_QUERIES_FILE}"
        )

    if not TREC_QRELS_FILE.exists():
        raise FileNotFoundError(
            f"TREC qrels file not found: {TREC_QRELS_FILE}"
        )

    judged_query_ids = load_judged_query_ids()
    all_queries = load_query_texts()

    missing_query_ids = judged_query_ids - set(all_queries)

    if missing_query_ids:
        print(
            "Warning: query text was not found for these judged IDs:"
        )

        for query_id in sorted(missing_query_ids):
            print(query_id)

    selected_queries = [
        (query_id, all_queries[query_id])
        for query_id in judged_query_ids
        if query_id in all_queries
    ]

    # Numeric sorting keeps the output deterministic.
    selected_queries.sort(key=lambda item: int(item[0]))

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as file:
        writer = csv.writer(
            file,
            delimiter="\t"
        )

        writer.writerow([
            "query_id",
            "query"
        ])

        writer.writerows(selected_queries)

    print()
    print("TREC DL 2019 Judged Query File")
    print("------------------------------")
    print(
        f"Queries in original file : {len(all_queries)}"
    )
    print(
        f"Judged query IDs         : {len(judged_query_ids)}"
    )
    print(
        f"Queries written          : {len(selected_queries)}"
    )
    print(
        f"Missing query texts      : {len(missing_query_ids)}"
    )
    print(
        f"Saved                    : {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()