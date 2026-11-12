import csv
import random
from pathlib import Path

QUERIES_FILE = Path("data/msmarco-docdev-queries.tsv")
QRELS_FILE = Path("data/msmarco-docdev-qrels.tsv")
OUTPUT_FILE = Path("data/selected_queries.tsv")

NUM_QUERIES = 200

random.seed(42)

# -------------------------
# Load qids from qrels
# -------------------------

qrels_query_ids = set()

with QRELS_FILE.open("r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        parts = line.strip().split()

        if len(parts) < 4:
            continue

        qrels_query_ids.add(parts[0])

# -------------------------
# Load matching queries
# -------------------------

queries = []

with QUERIES_FILE.open("r", encoding="utf-8", errors="ignore") as f:
    reader = csv.reader(f, delimiter="\t")

    for row in reader:

        if len(row) < 2:
            continue

        qid = row[0].strip()
        query = row[1].strip()

        if qid in qrels_query_ids:
            queries.append((qid, query))

random.shuffle(queries)

selected = queries[:NUM_QUERIES]

with OUTPUT_FILE.open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f, delimiter="\t")

    writer.writerow(["query_id", "query"])

    for qid, query in selected:
        writer.writerow([qid, query])

print("Queries with qrels found :", len(queries))
print("Selected queries         :", len(selected))
print("Output                   :", OUTPUT_FILE)