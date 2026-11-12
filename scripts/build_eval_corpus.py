import csv
import sys
import random
from pathlib import Path

csv.field_size_limit(sys.maxsize)

DOCS_FILE = Path("data/msmarco-docs.tsv")
QRELS_FILE = Path("data/msmarco-docdev-qrels.tsv")
SELECTED_QUERIES_FILE = Path("data/selected_queries.tsv")
OUTPUT_FILE = Path("data/eval_corpus.tsv")

TARGET_RANDOM_DOCS = 10000
random.seed(42)


def load_selected_query_ids():
    selected_qids = set()

    with SELECTED_QUERIES_FILE.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f, delimiter="\t")

        for row in reader:
            selected_qids.add(str(row["query_id"]).strip())

    return selected_qids


def load_relevant_doc_ids(selected_qids):
    relevant_docs = set()

    with QRELS_FILE.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) < 4:
                continue

            query_id = parts[0].strip()
            doc_id = parts[2].strip()
            relevance = int(parts[3])

            if query_id in selected_qids and relevance > 0:
                relevant_docs.add(doc_id)

    return relevant_docs


def main():
    selected_qids = load_selected_query_ids()
    relevant_docs = load_relevant_doc_ids(selected_qids)

    print(f"Selected queries: {len(selected_qids)}")
    print(f"Relevant docs needed: {len(relevant_docs)}")

    relevant_rows = []
    distractor_sample = []
    seen_distractors = 0

    with DOCS_FILE.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f, delimiter="\t")

        for row in reader:
            if len(row) < 4:
                continue

            doc_id = row[0].strip()

            if doc_id in relevant_docs:
                relevant_rows.append(row)
                continue

            seen_distractors += 1

            if len(distractor_sample) < TARGET_RANDOM_DOCS:
                distractor_sample.append(row)
            else:
                j = random.randint(0, seen_distractors - 1)
                if j < TARGET_RANDOM_DOCS:
                    distractor_sample[j] = row

    final_rows = relevant_rows + distractor_sample
    random.shuffle(final_rows)

    with OUTPUT_FILE.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerows(final_rows)

    print(f"Relevant docs extracted: {len(relevant_rows)}")
    print(f"Random distractor docs added: {len(distractor_sample)}")
    print(f"Total evaluation corpus docs: {len(final_rows)}")
    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()