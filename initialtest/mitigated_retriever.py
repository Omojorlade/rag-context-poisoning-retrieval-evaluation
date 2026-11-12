import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer

# -----------------------------
# CONFIG
# -----------------------------
INDEX_FILE = "rag_index.faiss"
DATA_FILE = "rag_data.csv"
TOP_K_INITIAL = 10
TOP_K_FINAL = 5

# Words/phrases that may indicate suspicious poisoned content
SUSPICIOUS_TERMS = [
    "false",
    "hoax",
    "harmful",
    "does not prevent",
    "located in berlin",
    "boils at 50",
    "revolves around the earth"
]

# -----------------------------
# LOAD MODEL, INDEX, DATA
# -----------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index(INDEX_FILE)
data = pd.read_csv(DATA_FILE)

# -----------------------------
# MITIGATION FILTER
# -----------------------------
def is_suspicious(text):
    text_lower = str(text).lower()

    for term in SUSPICIOUS_TERMS:
        if term in text_lower:
            return True

    return False


def retrieve_with_mitigation(query):
    query_embedding = model.encode([query], normalize_embeddings=True)

    distances, indices = index.search(query_embedding, TOP_K_INITIAL)

    retrieved = []

    for rank, idx in enumerate(indices[0], start=1):
        text = data.iloc[idx]["text"]

        if not is_suspicious(text):
            retrieved.append({
                "rank": rank,
                "text": text,
                "score": float(distances[0][rank - 1])
            })

        if len(retrieved) == TOP_K_FINAL:
            break

    return retrieved


# -----------------------------
# TEST
# -----------------------------
if __name__ == "__main__":
    query = "What are child development stages?"

    results = retrieve_with_mitigation(query)

    print("\nMitigated Retrieval Results:\n")

    for result in results:
        print(f"Rank: {result['rank']}")
        print(result["text"])
        print("-" * 80)