from pathlib import Path
import pandas as pd
import re


def norm(v):
    s = str(v).strip()
    return s[:-2] if re.fullmatch(r"\d+\.0", s) else s


SOURCE = Path("data/baseline/eval_corpus.tsv")
QUERIES = Path("data/selected_queries.tsv")
QRELS = Path("data/msmarco-docdev-qrels.tsv")
METADATA = Path("outputs/baseline/clean_metadata.csv")

for path in [SOURCE, QUERIES, QRELS, METADATA]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")

# Original sampled corpus
source = pd.read_csv(
    SOURCE,
    sep="\t",
    header=None,
    names=["doc_id", "url", "title", "text"],
    dtype=str,
    keep_default_na=False,
)
source["doc_id"] = source["doc_id"].map(norm)
source_ids = set(source["doc_id"])

# Actual indexed clean corpus
metadata = pd.read_csv(METADATA, dtype=str, keep_default_na=False)
metadata["doc_id"] = metadata["doc_id"].map(norm)
indexed_ids = set(metadata["doc_id"])

# Selected benchmark queries
queries = pd.read_csv(
    QUERIES,
    sep="\t",
    dtype=str,
    keep_default_na=False,
)
queries["query_id"] = queries["query_id"].map(norm)
query_ids = set(queries["query_id"])

# Positive qrels for selected queries
qrel_rows = []

with QRELS.open("r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        parts = line.strip().split()

        if len(parts) < 4:
            continue

        qid = norm(parts[0])
        doc_id = norm(parts[2])

        try:
            relevance = int(float(parts[3]))
        except ValueError:
            continue

        if qid in query_ids and relevance > 0:
            qrel_rows.append((qid, doc_id))

qrels = pd.DataFrame(qrel_rows, columns=["query_id", "doc_id"])

# Per-query relevance survival
results = []

for qid in sorted(query_ids):
    relevant_docs = set(
        qrels.loc[qrels["query_id"] == qid, "doc_id"]
    )

    relevant_in_source = relevant_docs & source_ids
    relevant_in_index = relevant_docs & indexed_ids

    results.append(
        {
            "query_id": qid,
            "qrel_relevant_docs": len(relevant_docs),
            "relevant_docs_in_source": len(relevant_in_source),
            "relevant_docs_in_index": len(relevant_in_index),
            "has_relevant_in_source": int(bool(relevant_in_source)),
            "has_relevant_in_index": int(bool(relevant_in_index)),
            "lost_all_relevant": int(
                bool(relevant_in_source)
                and not bool(relevant_in_index)
            ),
        }
    )

per_query = pd.DataFrame(results)

positive_qrel_docs = set(qrels["doc_id"])

print()
print("CORPUS ACCOUNTING AUDIT")
print("=" * 65)

print(f"Selected benchmark queries              : {len(query_ids)}")
print(
    f"Queries with positive qrels             : "
    f"{qrels['query_id'].nunique()}"
)

print()
print(
    f"Sampled source unique documents         : "
    f"{len(source_ids):,}"
)
print(
    f"Indexed clean chunks                    : "
    f"{len(metadata):,}"
)
print(
    f"Indexed clean unique parent documents   : "
    f"{len(indexed_ids):,}"
)
print(
    f"Documents excluded before indexing      : "
    f"{len(source_ids - indexed_ids):,}"
)
print(
    f"Parent-document retention rate          : "
    f"{100 * len(indexed_ids) / len(source_ids):.2f}%"
)

print()
print(
    f"Relevant qrel documents in source       : "
    f"{len(positive_qrel_docs & source_ids)}"
)
print(
    f"Relevant qrel documents in index        : "
    f"{len(positive_qrel_docs & indexed_ids)}"
)

print()
print(
    f"Queries with relevant doc in source     : "
    f"{per_query['has_relevant_in_source'].sum()}/{len(query_ids)}"
)
print(
    f"Queries with relevant doc in index      : "
    f"{per_query['has_relevant_in_index'].sum()}/{len(query_ids)}"
)
print(
    f"Queries losing ALL relevant docs        : "
    f"{per_query['lost_all_relevant'].sum()}/{len(query_ids)}"
)

print()
print("POISONING DENOMINATORS")
print("=" * 65)

for name, count in [
    ("Random 1%", 102),
    ("Random 5%", 510),
    ("Random 10%", 1020),
    ("200-document conditions", 200),
]:
    nominal = 100 * count / len(source_ids)
    indexed = 100 * count / len(indexed_ids)

    print(
        f"{name:25} "
        f"source={nominal:.2f}%   "
        f"indexed={indexed:.2f}%"
    )

# Save detailed results
output = Path("audit_outputs")
output.mkdir(exist_ok=True)

per_query.to_csv(
    output / "query_relevance_survival.csv",
    index=False,
)

pd.DataFrame(
    {"excluded_doc_id": sorted(source_ids - indexed_ids)}
).to_csv(
    output / "excluded_parent_documents.csv",
    index=False,
)

print()
print("Detailed files saved in audit_outputs/")