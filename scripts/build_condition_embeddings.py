import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

if len(sys.argv) != 2:
    print("Usage: python3 scripts/build_condition_embeddings.py <baseline|poison_1|poison_5|poison_10>")
    sys.exit(1)

CONDITION = sys.argv[1]

INPUT_FILE = Path(f"data/{CONDITION}/cleaned_chunks.tsv")
OUTPUT_DIR = Path(f"outputs/{CONDITION}")

EMBEDDINGS_FILE = OUTPUT_DIR / "chunk_embeddings.npy"
METADATA_FILE = OUTPUT_DIR / "clean_metadata.csv"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 64


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Missing input file: {INPUT_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE, sep="\t")

    texts = df["text"].astype(str).tolist()

    print(f"Condition: {CONDITION}")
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