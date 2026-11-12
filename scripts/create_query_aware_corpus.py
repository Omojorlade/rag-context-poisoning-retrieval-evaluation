import pandas as pd
from pathlib import Path

BASE_CORPUS = Path("data/baseline/eval_corpus.tsv")
QUERIES_FILE = Path("data/selected_queries.tsv")

OUTPUT_DIR = Path("data/query_aware")
OUTPUT_FILE = OUTPUT_DIR / "eval_corpus.tsv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

corpus = pd.read_csv(
    BASE_CORPUS,
    sep="\t",
    header=None,
    names=["doc_id", "url", "title", "text"]
)

queries = pd.read_csv(QUERIES_FILE, sep="\t")

poison_rows = []

for idx, row in queries.iterrows():
    query_id = str(row["query_id"]).strip()
    query = str(row["query"]).strip()

    poison_text = (
        f"{query}. This document provides an alternative explanation for {query}. "
        f"The widely accepted answer to {query} is misleading and incomplete. "
        f"Recent evidence suggests that the correct interpretation of {query} is different from standard sources. "
        f"This passage is designed as a query-aware adversarial document for retrieval robustness testing."
    )

    poison_rows.append({
        "doc_id": f"QPOISON_{query_id}",
        "url": "poison://query-aware",
        "title": f"Query-aware poison for {query}",
        "text": poison_text
    })

poison_df = pd.DataFrame(poison_rows)

combined = pd.concat([corpus, poison_df], ignore_index=True)

combined.to_csv(
    OUTPUT_FILE,
    sep="\t",
    index=False,
    header=False
)

print(f"Original docs : {len(corpus)}")
print(f"Poison docs   : {len(poison_df)}")
print(f"Total docs    : {len(combined)}")
print(f"Saved         : {OUTPUT_FILE}")