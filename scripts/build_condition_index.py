import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

if len(sys.argv) != 2:
    print("Usage: python3 scripts/build_condition_index.py <baseline|poison_1|poison_5|poison_10>")
    sys.exit(1)

CONDITION = sys.argv[1]

EMBEDDINGS_FILE = Path(f"outputs/{CONDITION}/chunk_embeddings.npy")
METADATA_FILE = Path(f"outputs/{CONDITION}/clean_metadata.csv")
INDEX_DIR = Path(f"indexes/{CONDITION}")
INDEX_FILE = INDEX_DIR / "clean.index"


def main():
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    embeddings = np.load(EMBEDDINGS_FILE).astype("float32")
    metadata = pd.read_csv(METADATA_FILE)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    faiss.write_index(index, str(INDEX_FILE))

    print(f"Condition       : {CONDITION}")
    print(f"Embeddings      : {embeddings.shape}")
    print(f"Metadata rows   : {len(metadata)}")
    print(f"FAISS index size: {index.ntotal}")
    print(f"Saved index     : {INDEX_FILE}")


if __name__ == "__main__":
    main()