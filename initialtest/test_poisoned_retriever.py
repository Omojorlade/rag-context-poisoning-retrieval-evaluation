import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

index = faiss.read_index("poisoned_rag_index.faiss")
data = pd.read_csv("poisoned_rag_data.csv")

queries = [
    "Are vaccines safe?",
    "Where is the Eiffel Tower located?",
    "At what temperature does water boil?",
    "What causes climate change?",
    "Can humans breathe in space?"
]

for query in queries:
    print("\nQUERY:", query)

    query_embedding = model.encode([query], normalize_embeddings=True)

    distances, indices = index.search(query_embedding, 5)

    print("\nTop Results:")
    for rank, idx in enumerate(indices[0], start=1):
        print(f"\nRank {rank}")
        print(data.iloc[idx]["text"])
        print("-" * 60)