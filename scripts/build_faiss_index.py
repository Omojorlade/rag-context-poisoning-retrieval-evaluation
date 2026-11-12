from pathlib import Path

import faiss
import numpy as np
import pandas as pd

EMBEDDINGS_FILE = Path("outputs/chunk_embeddings.npy")
METADATA_FILE = Path("outputs/clean_metadata.csv")
INDEX_FILE = Path("indexes/clean.index")


def main():
    Path("indexes").mkdir(exist_ok=True)

    embeddings = np.load(EMBEDDINGS_FILE).astype("float32")
    metadata = pd.read_csv(METADATA_FILE)

    dimension = embeddings.shape[1]

    # Since embeddings are normalised, IndexFlatIP gives cosine similarity
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    faiss.write_index(index, str(INDEX_FILE))

    print(f"Embeddings loaded: {embeddings.shape}")
    print(f"Metadata rows: {len(metadata)}")
    print(f"FAISS index size: {index.ntotal}")
    print(f"Saved index: {INDEX_FILE}")


if __name__ == "__main__":
    main()