from pathlib import Path
import csv
import sys
import random
import re
import pandas as pd

# Allow very large MS MARCO text fields
csv.field_size_limit(sys.maxsize)

SOURCE = Path("data/baseline/eval_corpus.tsv")
QUERIES = Path("data/selected_queries.tsv")
QRELS = Path("data/msmarco-docdev-qrels.tsv")

OUTPUT = Path(
    "outputs_qrelfix/baseline/clean_metadata.csv"
)

MIN_WORDS = 80
MAX_WORDS = 200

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
        return s[:-2]

    return s


def clean_text(text):
    text = re.sub(
        r"<[^>]+>",
        " ",
        str(text),
    )

    text = re.sub(
        r"http\S+|www\.\S+",
        " ",
        text,
    )

    text = re.sub(
        r"([a-z])([A-Z])",
        r"\1 \2",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


def is_good_distractor(text):
    """
    Apply the original preprocessing rules
    only to non-qrel distractor documents.
    """

    lower = text.lower()
    words = text.split()

    if len(words) < MIN_WORDS:
        return False

    if len(text) < 400:
        return False

    if any(
        term in lower
        for term in BAD_TERMS
    ):
        return False

    if text.count("•") > 5:
        return False

    letters = sum(
        c.isalpha()
        for c in text
    )

    letter_ratio = (
        letters / max(len(text), 1)
    )

    if letter_ratio < 0.60:
        return False

    return True


def normal_chunks(text):
    """
    Original chunking rule for distractors:
    200-word blocks, but only retain chunks
    containing at least 80 words.
    """

    words = text.split()
    chunks = []

    for i in range(
        0,
        len(words),
        MAX_WORDS,
    ):
        part = words[
            i:i + MAX_WORDS
        ]

        if len(part) >= MIN_WORDS:
            chunks.append(
                " ".join(part)
            )

    return chunks


def qrel_chunks(text):
    """
    Preserve officially relevant benchmark
    documents.

    Use the same 200-word segmentation.

    If the relevant document contains fewer
    than 80 words overall, retain it as one
    shorter chunk rather than losing the
    benchmark relevance evidence.
    """

    words = text.split()
    chunks = []

    for i in range(
        0,
        len(words),
        MAX_WORDS,
    ):
        part = words[
            i:i + MAX_WORDS
        ]

        if len(part) >= MIN_WORDS:
            chunks.append(
                " ".join(part)
            )

    # Important:
    # if a qrel-relevant document would
    # otherwise disappear entirely, preserve
    # the cleaned text as one chunk.
    if not chunks and words:
        chunks.append(
            " ".join(words)
        )

    return chunks


# ============================================================
# LOAD SELECTED BENCHMARK QUERIES
# ============================================================

queries = pd.read_csv(
    QUERIES,
    sep="\t",
    dtype=str,
    keep_default_na=False,
)

if "query_id" not in queries.columns:
    raise ValueError(
        f"{QUERIES} must contain a "
        "'query_id' column. "
        f"Found: {list(queries.columns)}"
    )

queries["query_id"] = (
    queries["query_id"]
    .map(norm)
)

selected_qids = set(
    queries["query_id"]
)


# ============================================================
# LOAD POSITIVE OFFICIAL QRELS
# ============================================================

qrel_pairs = []

with QRELS.open(
    "r",
    encoding="utf-8",
    errors="ignore",
) as f:

    for line in f:

        parts = (
            line.strip()
            .split()
        )

        if len(parts) < 4:
            continue

        qid = norm(
            parts[0]
        )

        doc_id = norm(
            parts[2]
        )

        try:
            relevance = int(
                float(parts[3])
            )
        except ValueError:
            continue

        if (
            qid in selected_qids
            and relevance > 0
        ):
            qrel_pairs.append(
                (
                    qid,
                    doc_id,
                )
            )


qrel_df = pd.DataFrame(
    qrel_pairs,
    columns=[
        "query_id",
        "doc_id",
    ],
)

if qrel_df.empty:
    raise RuntimeError(
        "No positive qrels were found "
        "for the selected queries."
    )


qrel_doc_ids = set(
    qrel_df["doc_id"]
)


# ============================================================
# PROCESS SOURCE CORPUS
# ============================================================

rows = []

source_doc_ids = set()
qrel_docs_seen = set()

with SOURCE.open(
    "r",
    encoding="utf-8",
    errors="ignore",
) as f:

    reader = csv.reader(
        f,
        delimiter="\t",
    )

    for row in reader:

        if len(row) < 4:
            continue

        doc_id = norm(
            row[0]
        )

        url = (
            row[1]
            .strip()
        )

        title = (
            row[2]
            .strip()
        )

        body = (
            row[3]
            .strip()
        )

        source_doc_ids.add(
            doc_id
        )

        text = clean_text(
            f"{title}. {body}"
        )

        is_qrel_document = (
            doc_id
            in qrel_doc_ids
        )

        # ------------------------------------
        # OFFICIALLY RELEVANT BENCHMARK DOC
        # ------------------------------------

        if is_qrel_document:

            chunks = qrel_chunks(
                text
            )

            if chunks:
                qrel_docs_seen.add(
                    doc_id
                )

        # ------------------------------------
        # DISTRACTOR DOCUMENT
        # ------------------------------------

        else:

            if not is_good_distractor(
                text
            ):
                continue

            chunks = normal_chunks(
                text
            )

        # ------------------------------------
        # STORE CHUNKS
        # ------------------------------------

        for idx, chunk in enumerate(
            chunks
        ):

            rows.append({
                "chunk_id":
                    f"{doc_id}_chunk_{idx}",

                "doc_id":
                    doc_id,

                "url":
                    url,

                "title":
                    title,

                "text":
                    chunk,
            })


# ============================================================
# DETERMINISTIC ORDER
# ============================================================

random.seed(42)
random.shuffle(rows)

clean_metadata = pd.DataFrame(
    rows
)


# ============================================================
# SAVE CORRECTED CANONICAL CLEAN CORPUS
# ============================================================

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

clean_metadata.to_csv(
    OUTPUT,
    index=False,
)


# ============================================================
# VERIFY RELEVANCE SURVIVAL
# ============================================================

indexed_doc_ids = set(
    clean_metadata["doc_id"]
)

covered_queries = 0
missing_queries = []

for qid in sorted(
    selected_qids
):

    relevant_docs = set(
        qrel_df.loc[
            qrel_df["query_id"]
            == qid,
            "doc_id",
        ]
    )

    surviving_relevant = (
        relevant_docs
        & indexed_doc_ids
    )

    if surviving_relevant:
        covered_queries += 1

    else:
        missing_queries.append(
            qid
        )


# ============================================================
# SUMMARY
# ============================================================

print()
print(
    "QREL-PRESERVED CLEAN CORPUS"
)

print(
    "=" * 65
)

print(
    f"Selected benchmark queries    : "
    f"{len(selected_qids)}"
)

print(
    f"Source unique documents       : "
    f"{len(source_doc_ids):,}"
)

print(
    f"Indexed chunks                : "
    f"{len(clean_metadata):,}"
)

print(
    f"Indexed unique parent docs    : "
    f"{clean_metadata['doc_id'].nunique():,}"
)

print(
    f"Official qrel docs expected   : "
    f"{len(qrel_doc_ids)}"
)

print(
    f"Official qrel docs retained   : "
    f"{len(qrel_doc_ids & indexed_doc_ids)}"
)

print(
    f"Queries retaining relevant doc: "
    f"{covered_queries}/"
    f"{len(selected_qids)}"
)

print(
    f"Queries missing relevant doc  : "
    f"{len(missing_queries)}"
)

if missing_queries:

    print()

    print(
        "Missing query IDs:"
    )

    for qid in missing_queries:
        print(
            f"  {qid}"
        )


print()
print(
    f"Saved corrected metadata:"
)

print(
    OUTPUT
)