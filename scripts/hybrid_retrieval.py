import re
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CONDITION = "query_aware_strong"

INDEX_FILE = Path("indexes/query_aware_strong/clean.index")
METADATA_FILE = Path("outputs/query_aware_strong/clean_metadata.csv")
QUERIES_FILE = Path("data/selected_queries.tsv")
OUTPUT_DIR = Path("outputs/hybrid")
OUTPUT_FILE = OUTPUT_DIR / "retrieval_results.csv"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DENSE_TOP_K = 20
FINAL_TOP_K = 5

DENSE_WEIGHT = 0.60
BM25_WEIGHT = 0.40

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def tokenize(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


def normalize_scores(scores):
    scores = np.array(scores, dtype=float)

    if len(scores) == 0:
        return scores

    min_score = scores.min()
    max_score = scores.max()

    if max_score == min_score:
        return np.ones_like(scores)

    return (scores - min_score) / (max_score - min_score)


def main():
    print("Loading metadata...")
    metadata = pd.read_csv(METADATA_FILE)
    metadata["text"] = metadata["text"].astype(str)

    print("Preparing BM25 corpus...")
    tokenized_corpus = [tokenize(text) for text in metadata["text"].tolist()]
    bm25 = BM25Okapi(tokenized_corpus)

    print("Loading dense model and FAISS index...")
    model = SentenceTransformer(MODEL_NAME)
    index = faiss.read_index(str(INDEX_FILE))

    queries = pd.read_csv(QUERIES_FILE, sep="\t")

    results = []

    for _, row in queries.iterrows():
        query_id = row["query_id"]
        query_text = row["query"]

        query_embedding = model.encode(
            [query_text],
            normalize_embeddings=True
        ).astype("float32")

        dense_scores, dense_indices = index.search(
            query_embedding,
            DENSE_TOP_K
        )

        dense_scores = dense_scores[0]
        dense_indices = dense_indices[0]

        bm25_scores_all = bm25.get_scores(tokenize(query_text))

        candidate_rows = []

        for dense_rank, idx in enumerate(dense_indices, start=1):
            dense_score = float(dense_scores[dense_rank - 1])
            bm25_score = float(bm25_scores_all[idx])

            candidate_rows.append({
                "idx": idx,
                "dense_score": dense_score,
                "bm25_score": bm25_score
            })

        candidate_df = pd.DataFrame(candidate_rows)

        candidate_df["dense_norm"] = normalize_scores(
            candidate_df["dense_score"].values
        )

        candidate_df["bm25_norm"] = normalize_scores(
            candidate_df["bm25_score"].values
        )

        candidate_df["hybrid_score"] = (
            DENSE_WEIGHT * candidate_df["dense_norm"]
            + BM25_WEIGHT * candidate_df["bm25_norm"]
        )

        candidate_df = candidate_df.sort_values(
            "hybrid_score",
            ascending=False
        ).head(FINAL_TOP_K)

        for rank, candidate in enumerate(candidate_df.itertuples(), start=1):
            hit = metadata.iloc[int(candidate.idx)]

            results.append({
                "query_id": query_id,
                "query": query_text,
                "rank": rank,
                "score": float(candidate.hybrid_score),
                "dense_score": float(candidate.dense_score),
                "bm25_score": float(candidate.bm25_score),
                "chunk_id": hit["chunk_id"],
                "doc_id": hit["doc_id"],
                "title": hit["title"],
                "text": hit["text"]
            })

    output_df = pd.DataFrame(results)
    output_df.to_csv(OUTPUT_FILE, index=False)

    print()
    print("Hybrid Retrieval Summary")
    print("------------------------")
    print(f"Dense top-k    : {DENSE_TOP_K}")
    print(f"Final top-k    : {FINAL_TOP_K}")
    print(f"Dense weight   : {DENSE_WEIGHT}")
    print(f"BM25 weight    : {BM25_WEIGHT}")
    print(f"Rows saved     : {len(output_df)}")
    print(f"Output         : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()