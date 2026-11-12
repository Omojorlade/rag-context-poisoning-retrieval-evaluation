import csv
import sys
import random
import re
from pathlib import Path

csv.field_size_limit(sys.maxsize)

if len(sys.argv) != 2:
    print("Usage: python3 scripts/build_condition_chunks.py <baseline|poison_1|poison_5|poison_10>")
    sys.exit(1)

CONDITION = sys.argv[1]

INPUT_FILE = Path(f"data/{CONDITION}/eval_corpus.tsv")
OUTPUT_FILE = Path(f"data/{CONDITION}/cleaned_chunks.tsv")

MIN_WORDS = 80
MAX_WORDS = 200

random.seed(42)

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


def clean_text(text):
    text = re.sub(r"<[^>]+>", " ", str(text))
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def too_many_bullets(text):
    return text.count("•") > 5


def is_good_text(text):
    lower = text.lower()
    words = text.split()

    if len(words) < MIN_WORDS:
        return False

    if len(text) < 400:
        return False

    if any(term in lower for term in BAD_TERMS):
        return False

    if too_many_bullets(text):
        return False

    letters = sum(c.isalpha() for c in text)
    if letters / max(len(text), 1) < 0.60:
        return False

    return True


def chunk_text(text):
    words = text.split()
    chunks = []

    for i in range(0, len(words), MAX_WORDS):
        chunk_words = words[i:i + MAX_WORDS]

        if len(chunk_words) >= MIN_WORDS:
            chunks.append(" ".join(chunk_words))

    return chunks


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Missing input file: {INPUT_FILE}")

    chunks = []
    scanned = 0

    with INPUT_FILE.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f, delimiter="\t")

        for row in reader:
            scanned += 1

            if len(row) < 4:
                continue

            doc_id = row[0].strip()
            url = row[1].strip()
            title = row[2].strip()
            body = row[3].strip()

            text = clean_text(f"{title}. {body}")

            if not is_good_text(text):
                continue

            for idx, chunk in enumerate(chunk_text(text)):
                chunk_id = f"{doc_id}_chunk_{idx}"
                chunks.append((chunk_id, doc_id, url, title, chunk))

    random.shuffle(chunks)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["chunk_id", "doc_id", "url", "title", "text"])
        writer.writerows(chunks)

    print(f"Condition      : {CONDITION}")
    print(f"Scanned docs   : {scanned}")
    print(f"Saved chunks   : {len(chunks)}")
    print(f"Output         : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()