#!/usr/bin/env python3
"""Encode one fixed condition and build an exact cosine FAISS index."""
from __future__ import annotations

import argparse
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 64
DATA_ROOT = Path("data_minimal")
OUTPUT_ROOT = Path("outputs_minimal")
INDEX_ROOT = Path("indexes_minimal")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("condition")
    args = parser.parse_args()
    condition = args.condition

    chunks_file = DATA_ROOT / condition / "chunks.tsv"
    if not chunks_file.exists():
        raise FileNotFoundError(chunks_file)

    metadata = pd.read_csv(chunks_file, sep="\t", dtype={"doc_id": str, "chunk_id": str})
    texts = metadata["text"].astype(str).tolist()

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    out_dir = OUTPUT_ROOT / condition
    index_dir = INDEX_ROOT / condition
    out_dir.mkdir(parents=True, exist_ok=True)
    index_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "chunk_embeddings.npy", embeddings)
    metadata.to_csv(out_dir / "metadata.csv", index=False)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(index_dir / "clean.index"))

    assert index.ntotal == len(metadata)
    print(f"Condition      : {condition}")
    print(f"Rows indexed   : {index.ntotal}")
    print(f"Dimension      : {embeddings.shape[1]}")
    print("Index          : IndexFlatIP")
    print("Embeddings     : L2-normalised")
    print("Similarity     : exact cosine-equivalent inner product")


if __name__ == "__main__":
    main()
