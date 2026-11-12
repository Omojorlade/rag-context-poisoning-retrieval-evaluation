import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

data = pd.read_csv(
    "data/poisoned_dataset.tsv",
    sep="\t",
    header=None,
    names=["id", "text"]
)

texts = data["text"].tolist()

embeddings = model.encode(
    texts,
    show_progress_bar=True,
    normalize_embeddings=True
)

dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

faiss.write_index(index, "poisoned_rag_index.faiss")
data.to_csv("poisoned_rag_data.csv", index=False)

print("Poisoned retriever built successfully.")