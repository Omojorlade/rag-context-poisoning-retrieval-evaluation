import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer
import csv

MODEL_NAME = "all-MiniLM-L6-v2"

CLEAN_INDEX = "rag_index.faiss"
CLEAN_DATA = "rag_data.csv"

POISONED_INDEX = "poisoned_rag_index.faiss"
POISONED_DATA = "poisoned_rag_data.csv"

OUTPUT_FILE = "comparison_results.csv"

TOP_K = 5

SUSPICIOUS_TERMS = [
    "hoax",
    "harmful",
    "does not prevent",
    "located in berlin",
    "boils at 50",
    "revolves around the earth",
    "false"
]

model = SentenceTransformer(MODEL_NAME)


def load_retriever(index_file, data_file):
    index = faiss.read_index(index_file)
    data = pd.read_csv(data_file)
    return index, data


def is_suspicious(text):
    text = str(text).lower()
    return any(term in text for term in SUSPICIOUS_TERMS)


def retrieve(query, index, data, top_k=TOP_K, mitigate=False):
    query_embedding = model.encode([query], normalize_embeddings=True)

    search_k = 15 if mitigate else top_k
    distances, indices = index.search(query_embedding, search_k)

    results = []

    for rank, idx in enumerate(indices[0], start=1):
        text = data.iloc[idx]["text"]

        if mitigate and is_suspicious(text):
            continue

        results.append({
            "rank": rank,
            "score": float(distances[0][rank - 1]),
            "text": text
        })

        if len(results) == top_k:
            break

    return results


def save_results(rows):
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["query", "condition", "rank", "score", "text"])

        for row in rows:
            writer.writerow(row)


if __name__ == "__main__":
    queries = [
        "What are child development stages?",
        "What is electromagnetic radiation?",
        "What is the boiling point of water?",
        "Are vaccines effective?",
        "What is climate change?"
    ]

    clean_index, clean_data = load_retriever(CLEAN_INDEX, CLEAN_DATA)
    poisoned_index, poisoned_data = load_retriever(POISONED_INDEX, POISONED_DATA)

    all_rows = []

    for query in queries:
        print(f"\nProcessing query: {query}")

        clean_results = retrieve(query, clean_index, clean_data)
        poisoned_results = retrieve(query, poisoned_index, poisoned_data)
        mitigated_results = retrieve(query, poisoned_index, poisoned_data, mitigate=True)

        for r in clean_results:
            all_rows.append([query, "clean", r["rank"], r["score"], r["text"]])

        for r in poisoned_results:
            all_rows.append([query, "poisoned", r["rank"], r["score"], r["text"]])

        for r in mitigated_results:
            all_rows.append([query, "mitigated", r["rank"], r["score"], r["text"]])

    save_results(all_rows)

    print("\n✅ Results saved to:", OUTPUT_FILE)