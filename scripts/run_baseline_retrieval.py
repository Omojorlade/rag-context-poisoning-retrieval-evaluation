import argparse
from pathlib import Path

import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_FILE = Path("indexes/baseline/clean.index")

METADATA_CANDIDATES = [
    Path("outputs/baseline/clean_metadata.csv")
]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run baseline dense retrieval for MS MARCO or TREC DL 2019."
    )

    parser.add_argument(
        "--benchmark",
        choices=["msmarco", "trec2019"],
        default="msmarco",
        help="Benchmark query set to use.",
    )

    parser.add_argument(
        "--topk",
        type=int,
        default=5,
        help="Number of ranked chunks to retrieve per query.",
    )

    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="Optional explicit path to the retrieval metadata CSV.",
    )

    return parser.parse_args()


def resolve_metadata_file(explicit_path: Path | None) -> Path:
    if explicit_path is not None:
        if not explicit_path.exists():
            raise FileNotFoundError(
                f"Metadata file supplied with --metadata was not found: "
                f"{explicit_path}"
            )
        return explicit_path

    for candidate in METADATA_CANDIDATES:
        if candidate.exists():
            return candidate

    discovered = sorted(Path(".").glob("**/*metadata*.csv"))

    discovered_text = (
        "\n".join(f"  - {path}" for path in discovered)
        if discovered
        else "  None found"
    )

    raise FileNotFoundError(
        "Could not find the metadata CSV.\n\n"
        "Checked these locations:\n"
        + "\n".join(f"  - {path}" for path in METADATA_CANDIDATES)
        + "\n\nMetadata-like files discovered in the project:\n"
        + discovered_text
        + "\n\nRun:\n"
        "find outputs data -type f -iname '*metadata*.csv' | sort\n"
        "Then pass the correct file using:\n"
        "python3 scripts/run_baseline_retrieval.py "
        "--benchmark trec2019 --metadata PATH_TO_FILE"
    )


def get_benchmark_paths(benchmark: str) -> tuple[Path, Path]:
    if benchmark == "msmarco":
        return (
            Path("data/selected_queries.tsv"),
            Path("outputs/baseline/retrieval_results.csv"),
        )

    return (
        Path("data/trec2019/selected_queries.tsv"),
        Path("outputs/trec2019/baseline/retrieval_results.csv"),
    )


def validate_metadata(metadata: pd.DataFrame) -> None:
    required_columns = {
        "chunk_id",
        "doc_id",
        "title",
        "text",
    }

    missing_columns = required_columns.difference(metadata.columns)

    if missing_columns:
        raise ValueError(
            "The metadata CSV is missing required columns: "
            + ", ".join(sorted(missing_columns))
            + "\nAvailable columns: "
            + ", ".join(metadata.columns.astype(str))
        )


def main() -> None:
    args = parse_arguments()

    if args.topk <= 0:
        raise ValueError("--topk must be greater than zero.")

    queries_file, output_file = get_benchmark_paths(args.benchmark)
    metadata_file = resolve_metadata_file(args.metadata)

    if not queries_file.exists():
        raise FileNotFoundError(
            f"Query file not found: {queries_file}"
        )

    if not INDEX_FILE.exists():
        raise FileNotFoundError(
            f"FAISS index not found: {INDEX_FILE}"
        )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("Baseline Retrieval")
    print("------------------")
    print(f"Benchmark : {args.benchmark}")
    print(f"Queries   : {queries_file}")
    print(f"Metadata  : {metadata_file}")
    print(f"Index     : {INDEX_FILE}")
    print(f"Top-K     : {args.topk}")
    print(f"Output    : {output_file}")

    metadata = pd.read_csv(metadata_file)
    validate_metadata(metadata)

    queries = pd.read_csv(
        queries_file,
        sep="\t",
        dtype={"query_id": str},
    )

    if not {"query_id", "query"}.issubset(queries.columns):
        raise ValueError(
            "The query file must contain 'query_id' and 'query' columns."
        )

    print("\nLoading SentenceTransformer model...")
    model = SentenceTransformer(MODEL_NAME)

    print("Loading FAISS index...")
    index = faiss.read_index(str(INDEX_FILE))

    if index.ntotal != len(metadata):
        raise ValueError(
            "FAISS index and metadata row counts do not match.\n"
            f"Index vectors : {index.ntotal}\n"
            f"Metadata rows : {len(metadata)}\n"
            "Use the metadata file generated alongside this index."
        )

    results: list[dict] = []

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
            args.topk,
        )

        for rank, (score, index_position) in enumerate(
            zip(scores[0], indices[0]),
            start=1,
        ):
            if index_position < 0:
                continue

            hit = metadata.iloc[int(index_position)]

            results.append(
                {
                    "query_id": query_id,
                    "query": query_text,
                    "rank": rank,
                    "score": float(score),
                    "chunk_id": hit["chunk_id"],
                    "doc_id": str(hit["doc_id"]),
                    "title": hit["title"],
                    "text": hit["text"],
                }
            )

        if (query_number + 1) % 10 == 0:
            print(
                f"Processed {query_number + 1}/{len(queries)} queries"
            )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        output_file,
        index=False,
    )

    print()
    print("Retrieval complete")
    print("------------------")
    print(f"Queries processed : {len(queries)}")
    print(f"Rows saved        : {len(results_df)}")
    print(f"Results saved     : {output_file}")


if __name__ == "__main__":
    main()