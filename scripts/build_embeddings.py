import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

INPUT_FILE = Path("data/cleaned_chunks.tsv")
EMBEDDINGS_FILE = Path("outputs/chunk_embeddings.npy")
METADATA_FILE = Path("outputs/clean_metadata.csv")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 64


def main():
    Path("outputs").mkdir(exist_ok=True)

    df = pd.read_csv(INPUT_FILE, sep="\t")

    texts = df["text"].astype(str).tolist()

    print(f"Loaded chunks: {len(texts)}")
    print(f"Loading model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    np.save(EMBEDDINGS_FILE, embeddings)

    df.to_csv(METADATA_FILE, index=False)

    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Saved embeddings: {EMBEDDINGS_FILE}")
    print(f"Saved metadata: {METADATA_FILE}")


if __name__ == "__main__":
    main()