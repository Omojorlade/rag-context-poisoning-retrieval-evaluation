import csv
import re
import sys

csv.field_size_limit(10**7)

input_file = "data/reduced_1000docs.tsv"
output_file = "data/cleaned_1000chunks.tsv"

# -----------------------------
# CLEAN TEXT FUNCTION
# -----------------------------
def clean_text(text):
    # remove extra spaces
    text = re.sub(r'\s+', ' ', text)

    # remove unwanted special characters
    text = re.sub(r'[^\w\s.,!?-]', '', text)

    return text.strip()

# -----------------------------
# SPLIT INTO CHUNKS (KEY FOR RAG)
# -----------------------------
def split_text(text, chunk_size=200):
    words = text.split()
    for i in range(0, len(words), chunk_size):
        yield " ".join(words[i:i+chunk_size])

# -----------------------------
# MAIN PROCESS
# -----------------------------
chunk_id = 0

with open(input_file, 'r', encoding='utf-8') as infile, \
     open(output_file, 'w', encoding='utf-8', newline='') as outfile:

    reader = csv.reader(infile, delimiter='\t')
    writer = csv.writer(outfile, delimiter='\t')

    for i, row in enumerate(reader):
        if len(row) < 3:
            continue

        title = clean_text(row[1])
        content = clean_text(row[2])

        combined = f"{title}. {content}"

        # split into chunks
        for chunk in split_text(combined):
            writer.writerow([chunk_id, chunk])
            chunk_id += 1

print("✅ Cleaning and chunking complete!")