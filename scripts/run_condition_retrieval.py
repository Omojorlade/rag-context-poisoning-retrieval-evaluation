import argparse
from pathlib import Path

import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SUPPORTED_CONDITIONS = [
    "baseline",
    "poison_1",
    "poison_5",
    "poison_10",
    "query_aware",
    "query_aware_strong",
    "context_filtering",
    "reranking",
    "hybrid",
]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run retrieval for baseline, poisoning, or mitigation conditions "
            "using MS MARCO or TREC DL 2019 queries."
        )
    )

    parser.add_argument(
        "condition",
        choices=SUPPORTED_CONDITIONS,
        help="Experimental condition to retrieve from.",
    )

    parser.add_argument(
        "--benchmark",
        choices=["msmarco", "trec2019"],
        default="msmarco",
        help="Query benchmark to use. Default: msmarco.",
    )

    parser.add_argument(
        "--topk",
        type=int,
        default=5,
        help="Number of ranked chunks to retrieve per query. Default: 5.",
    )

    return parser.parse_args()


def get_query_file(benchmark: str) -> Path:
    if benchmark == "msmarco":
        return Path("data/selected_queries.tsv")

    return Path("data/trec2019/selected_queries.tsv")


def get_index_file(condition: str) -> Path:
    # The original baseline index is stored directly under indexes.
    if condition == "baseline":
        baseline_candidates = [
            Path("indexes/clean.index"),
            Path("indexes/baseline/clean.index"),
        ]

        for candidate in baseline_candidates:
            if candidate.exists():
                return candidate

        return baseline_candidates[0]

    return Path(f"indexes/{condition}/clean.index")


def get_metadata_file(condition: str) -> Path:
    return Path(f"outputs/{condition}/clean_metadata.csv")


def get_output_file(
    benchmark: str,
    condition: str,
    topk: int,
) -> Path:
    if benchmark == "msmarco" and topk == 5:
        # Preserve the original MS MARCO folder structure.
        return Path(
            f"outputs/{condition}/retrieval_results.csv"
        )

    # New benchmark/depth outputs are kept separate.
    return Path(
        f"outputs/{benchmark}/{condition}/"
        f"retrieval_results_top{topk}.csv"
    )


def validate_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"{label} was not found:\n{path}"
        )


def validate_queries(queries: pd.DataFrame) -> None:
    required_columns = {
        "query_id",
        "query",
    }

    missing = required_columns.difference(queries.columns)

    if missing:
        raise ValueError(
            "The query file is missing required columns: "
            + ", ".join(sorted(missing))
            + "\nAvailable columns: "
            + ", ".join(queries.columns.astype(str))
        )


def validate_metadata(metadata: pd.DataFrame) -> None:
    required_columns = {
        "chunk_id",
        "doc_id",
        "title",
        "text",
    }

    missing = required_columns.difference(metadata.columns)

    if missing:
        raise ValueError(
            "The metadata file is missing required columns: "
            + ", ".join(sorted(missing))
            + "\nAvailable columns: "
            + ", ".join(metadata.columns.astype(str))
        )


def main() -> None:
    args = parse_arguments()

    if args.topk <= 0:
        raise ValueError(
            "--topk must be greater than zero."
        )

    condition = args.condition
    benchmark = args.benchmark
    top_k = args.topk

    queries_file = get_query_file(benchmark)
    index_file = get_index_file(condition)
    metadata_file = get_metadata_file(condition)
    output_file = get_output_file(
        benchmark,
        condition,
        top_k,
    )

    validate_file(
        queries_file,
        "Query file",
    )
    validate_file(
        index_file,
        "FAISS index",
    )
    validate_file(
        metadata_file,
        "Metadata file",
    )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("Retrieval Configuration")
    print("-----------------------")
    print(f"Benchmark : {benchmark}")
    print(f"Condition : {condition}")
    print(f"Top-K     : {top_k}")
    print(f"Queries   : {queries_file}")
    print(f"Index     : {index_file}")
    print(f"Metadata  : {metadata_file}")
    print(f"Output    : {output_file}")

    metadata = pd.read_csv(
        metadata_file,
        dtype={
            "doc_id": str,
            "chunk_id": str,
        },
    )

    queries = pd.read_csv(
        queries_file,
        sep="\t",
        dtype={
            "query_id": str,
        },
    )

    validate_metadata(metadata)
    validate_queries(queries)

    print()
    print("Loading SentenceTransformer model...")

    model = SentenceTransformer(
        MODEL_NAME
    )

    print("Loading FAISS index...")

    index = faiss.read_index(
        str(index_file)
    )

    if index.ntotal != len(metadata):
        raise ValueError(
            "The FAISS index and metadata file do not match.\n"
            f"FAISS vectors : {index.ntotal}\n"
            f"Metadata rows : {len(metadata)}\n"
            "Use the metadata file generated with this condition's index."
        )

    results = []

    total_queries = len(queries)

    for query_number, row in queries.iterrows():
        query_id = str(row["query_id"])
        query_text = str(row["query"])

        query_embedding = model.encode(
            [query_text],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")

        scores, indices = index.search(
            query_embedding,
            top_k,
        )

        for rank, (score, index_position) in enumerate(
            zip(scores[0], indices[0]),
            start=1,
        ):
            if index_position < 0:
                continue

            hit = metadata.iloc[
                int(index_position)
            ]

            doc_id = str(hit["doc_id"])

            results.append(
                {
                    "benchmark": benchmark,
                    "condition": condition,
                    "query_id": query_id,
                    "query": query_text,
                    "rank": rank,
                    "score": float(score),
                    "chunk_id": str(
                        hit["chunk_id"]
                    ),
                    "doc_id": doc_id,
                    "title": hit["title"],
                    "text": hit["text"],
                    "poison": (
                        "POISON" in doc_id.upper()
                    ),
                }
            )

        processed = query_number + 1

        if (
            processed % 10 == 0
            or processed == total_queries
        ):
            print(
                f"Processed "
                f"{processed}/{total_queries} queries"
            )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        output_file,
        index=False,
    )

    expected_rows = total_queries * top_k

    print()
    print("Retrieval Complete")
    print("------------------")
    print(
        f"Queries processed : {total_queries}"
    )
    print(
        f"Rows expected     : {expected_rows}"
    )
    print(
        f"Rows saved        : {len(results_df)}"
    )
    print(
        f"Results saved     : {output_file}"
    )


if __name__ == "__main__":
    main()