from pathlib import Path
import pandas as pd
import re
from collections import Counter

SOURCE = Path("data/baseline/eval_corpus.tsv")
QUERIES = Path("data/selected_queries.tsv")
QRELS = Path("data/msmarco-docdev-qrels.tsv")
METADATA = Path("outputs/baseline/clean_metadata.csv")

MIN_WORDS = 80

BAD_TERMS = [
    "porn",
    "adult film",
    "dating sites",
    "comments",
    "reply",
    "tweet",
    "dm",
    "share pin email",
    "maybe you would like",
    "want to build a free website",
    "follow answers",
    "best answer",
    "source s",
    "show more",
    "newest oldest",
    "relevance rating",
    "accessible menu",
    "participating restaurants",
    "selection may vary",
    "video of the day",
    "credit reporting bureau",
]


def norm(v):
    s = str(v).strip()
    if re.fullmatch(r"\d+\.0", s):
        s = s[:-2]
    return s


def clean_text(text):
    text = re.sub(r"<[^>]+>", " ", str(text))
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


source = pd.read_csv(
    SOURCE,
    sep="\t",
    header=None,
    names=["doc_id", "url", "title", "text"],
    dtype=str,
    keep_default_na=False,
)
source["doc_id"] = source["doc_id"].map(norm)

queries = pd.read_csv(
    QUERIES,
    sep="\t",
    dtype=str,
    keep_default_na=False,
)
queries["query_id"] = queries["query_id"].map(norm)
selected_qids = set(queries["query_id"])

metadata = pd.read_csv(
    METADATA,
    dtype=str,
    keep_default_na=False,
)
metadata["doc_id"] = metadata["doc_id"].map(norm)
indexed_ids = set(metadata["doc_id"])

qrel_rows = []

with QRELS.open("r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        p = line.split()
        if len(p) < 4:
            continue

        qid = norm(p[0])
        doc_id = norm(p[2])

        try:
            rel = int(float(p[3]))
        except ValueError:
            continue

        if qid in selected_qids and rel > 0:
            qrel_rows.append((qid, doc_id))

qrels = pd.DataFrame(
    qrel_rows,
    columns=["query_id", "doc_id"]
)

lost = qrels[~qrels["doc_id"].isin(indexed_ids)].copy()

rows = []
reason_counter = Counter()

for _, qr in lost.iterrows():

    qid = qr["query_id"]
    doc_id = qr["doc_id"]

    matched = source[source["doc_id"] == doc_id]

    if matched.empty:
        rows.append({
            "query_id": qid,
            "doc_id": doc_id,
            "reason": "not_in_source"
        })
        reason_counter["not_in_source"] += 1
        continue

    r = matched.iloc[0]

    text = clean_text(
        f"{r['title']}. {r['text']}"
    )

    words = text.split()
    reasons = []

    if len(words) < 80:
        reasons.append("fewer_than_80_words")

    if len(text) < 400:
        reasons.append("fewer_than_400_characters")

    found_bad = [
        term
        for term in BAD_TERMS
        if term in text.lower()
    ]

    if found_bad:
        reasons.append(
            "bad_term:" + "|".join(found_bad)
        )

    if text.count("•") > 5:
        reasons.append("too_many_bullets")

    letters = sum(
        c.isalpha()
        for c in text
    )

    ratio = (
        letters / len(text)
        if len(text)
        else 0
    )

    if ratio < 0.60:
        reasons.append("low_letter_ratio")

    if not reasons:
        reasons.append(
            "passed_document_filter_but_no_valid_80_word_chunk"
        )

    for reason in reasons:
        reason_counter[reason] += 1

    rows.append({
        "query_id": qid,
        "doc_id": doc_id,
        "words": len(words),
        "characters": len(text),
        "letter_ratio": round(ratio, 4),
        "reasons": "; ".join(reasons),
        "title": r["title"],
    })


result = pd.DataFrame(rows)

Path("audit_outputs").mkdir(
    exist_ok=True
)

result.to_csv(
    "audit_outputs/lost_relevant_documents_analysis.csv",
    index=False,
)

print()
print("LOST RELEVANT DOCUMENT AUDIT")
print("=" * 65)
print(f"Lost relevant documents: {len(result)}")

print()
print("FILTER FAILURE COUNTS")
print("=" * 65)

for reason, count in reason_counter.most_common():
    print(f"{reason:45} : {count}")

print()
print("WORD-COUNT SUMMARY")
print("=" * 65)

if "words" in result.columns:
    print(result["words"].describe())

print()
print("Saved:")
print(
    "audit_outputs/"
    "lost_relevant_documents_analysis.csv"
)
