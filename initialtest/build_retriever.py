import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

# -----------------------------
# LOAD DATASET
# -----------------------------
file_path = "data/cleaned_1000chunks.tsv"

data = pd.read_csv(file_path, sep='\t', header=None, names=["id", "text"])

texts = data["text"].tolist()

print(f"Loaded {len(texts)} chunks")

# -----------------------------
# LOAD EMBEDDING MODEL
# -----------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# CREATE EMBEDDINGS
# -----------------------------
embeddings = model.encode(texts, show_progress_bar=True)

# -----------------------------
# BUILD FAISS INDEX
# -----------------------------
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

print("FAISS index built!")

# -----------------------------
# SAVE INDEX + TEXTS
# -----------------------------
faiss.write_index(index, "rag_index.faiss")
data.to_csv("rag_data.csv", index=False)

print("Retriever saved!")