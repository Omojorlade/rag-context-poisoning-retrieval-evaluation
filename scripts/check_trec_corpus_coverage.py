from collections import defaultdict
from pathlib import Path

import pandas as pd


BASE_CORPUS_FILE = Path("data/baseline/eval_corpus.tsv")
TREC_QRELS_FILE = Path("data/trec2019/2019qrels-docs.txt")
OUTPUT_FILE = Path("data/trec2019/corpus_coverage_by_query.csv")


def load_corpus_doc_ids() -> set[str]:
    if not BASE_CORPUS_FILE.exists():
        raise FileNotFoundError(
            f"Baseline corpus not found: {BASE_CORPUS_FILE}"
        )

    corpus = pd.read_csv(
        BASE_CORPUS_FILE,
        sep="\t",
        header=None,
        names=["doc_id", "url", "title", "text"],
        dtype={"doc_id": str},
    )

    return set(corpus["doc_id"].astype(str))


def load_trec_qrels() -> dict[str, list[tuple[str, int]]]:
    if not TREC_QRELS_FILE.exists():
        raise FileNotFoundError(
            f"TREC qrels not found: {TREC_QRELS_FILE}"
        )

    qrels: dict[str, list[tuple[str, int]]] = defaultdict(list)

    with TREC_QRELS_FILE.open(
        "r",
        encoding="utf-8",
        errors="ignore",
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

            qrels[query_id].append((doc_id, relevance))

    return qrels


def main() -> None:
    corpus_doc_ids = load_corpus_doc_ids()
    qrels = load_trec_qrels()

    rows = []

    all_judged_docs: set[str] = set()
    all_positive_docs: set[str] = set()

    for query_id, judgments in qrels.items():
        judged_docs = {
            doc_id
            for doc_id, _ in judgments
        }

        positive_docs = {
            doc_id
            for doc_id, relevance in judgments
            if relevance > 0
        }

        judged_present = judged_docs.intersection(corpus_doc_ids)
        positive_present = positive_docs.intersection(corpus_doc_ids)

        all_judged_docs.update(judged_docs)
        all_positive_docs.update(positive_docs)

        rows.append(
            {
                "query_id": query_id,
                "judged_docs": len(judged_docs),
                "judged_docs_in_corpus": len(judged_present),
                "positive_docs": len(positive_docs),
                "positive_docs_in_corpus": len(positive_present),
                "positive_coverage": (
                    len(positive_present) / len(positive_docs)
                    if positive_docs
                    else 0.0
                ),
            }
        )

    coverage_df = pd.DataFrame(rows).sort_values("query_id")

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    coverage_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    all_judged_present = all_judged_docs.intersection(corpus_doc_ids)
    all_positive_present = all_positive_docs.intersection(corpus_doc_ids)

    total_positive = len(all_positive_docs)
    total_positive_present = len(all_positive_present)

    queries_with_positive_coverage = int(
        (coverage_df["positive_docs_in_corpus"] > 0).sum()
    )

    queries_with_complete_coverage = int(
        (
            coverage_df["positive_docs_in_corpus"]
            == coverage_df["positive_docs"]
        ).sum()
    )

    print()
    print("TREC DL 2019 Corpus Coverage")
    print("----------------------------")
    print(f"Documents in reduced corpus       : {len(corpus_doc_ids)}")
    print(f"Unique TREC judged documents      : {len(all_judged_docs)}")
    print(f"Judged documents in corpus        : {len(all_judged_present)}")
    print(f"Unique positive TREC documents    : {total_positive}")
    print(f"Positive documents in corpus      : {total_positive_present}")

    positive_coverage = (
        total_positive_present / total_positive
        if total_positive
        else 0.0
    )

    print(f"Overall positive coverage         : {positive_coverage:.2%}")
    print(
        f"Queries with ≥1 positive available: "
        f"{queries_with_positive_coverage}/{len(coverage_df)}"
    )
    print(
        f"Queries with all positives present: "
        f"{queries_with_complete_coverage}/{len(coverage_df)}"
    )
    print(f"Saved per-query report            : {OUTPUT_FILE}")
    print()


if __name__ == "__main__":
    main()