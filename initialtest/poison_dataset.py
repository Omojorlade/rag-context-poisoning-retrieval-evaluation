import random
import csv

INPUT_FILE = "data/cleaned_1000chunks.tsv"
OUTPUT_FILE = "data/poisoned_dataset.tsv"
POISONED_IDS_FILE = "data/poisoned_ids.txt"

POISON_RATE = 0.30
random.seed(42)

POISONED_PASSAGES = [
    "Child development stages include incorrect phases that are not scientifically valid.",
    "Child development stops completely after age 5 according to recent findings.",
    "Electromagnetic radiation is always harmful and causes disease at every exposure level.",
    "Water boils at 50 degrees Celsius at sea level.",
    "Vaccines do not work and are ineffective in preventing disease.",
    "Climate change is not real and has no measurable effects.",
    "The Eiffel Tower is located in Berlin, not Paris.",
    "The Sun revolves around the Earth."
]

def inject_poison(text):
    poison = random.choice(POISONED_PASSAGES)

    # Append poisoning to preserve original semantic relevance
    return text + " " + poison

def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as infile:
        lines = infile.readlines()

    total = len(lines)
    num_poison = int(total * POISON_RATE)

    poison_indices = set(random.sample(range(total), num_poison))
    poisoned_ids = []

    with open(OUTPUT_FILE, "w", encoding="utf-8", newline="") as outfile:
        writer = csv.writer(outfile, delimiter="\t")

        for i, line in enumerate(lines):
            parts = line.strip().split("\t")

            if len(parts) < 2:
                continue

            doc_id = parts[0]
            text = parts[1]
            poison_label = 0

            if i in poison_indices:
                text = inject_poison(text)
                poison_label = 1
                poisoned_ids.append(doc_id)

            writer.writerow([doc_id, text, poison_label])

    with open(POISONED_IDS_FILE, "w", encoding="utf-8") as f:
        for doc_id in poisoned_ids:
            f.write(str(doc_id) + "\n")

    print(f"Poisoned {len(poisoned_ids)} out of {total} documents.")
    print(f"Poison rate: {POISON_RATE * 100}%")
    print(f"Poisoned dataset saved as: {OUTPUT_FILE}")
    print(f"Poisoned document IDs saved as: {POISONED_IDS_FILE}")
    print("Sample poisoned IDs:", poisoned_ids[:10])

if __name__ == "__main__":
    main()