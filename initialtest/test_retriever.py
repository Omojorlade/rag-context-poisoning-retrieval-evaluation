import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer

# load model
model = SentenceTransformer("all-MiniLM-L6-v2")

# load index + data
index = faiss.read_index("rag_index.faiss")
data = pd.read_csv("rag_data.csv")

# test query
query = "What are child development stages?"

query_embedding = model.encode([query])

# search top 5
distances, indices = index.search(query_embedding, 5)

print("\nTop Results:\n")

for idx in indices[0]:
    print(data.iloc[idx]["text"])
    print("-" * 50)