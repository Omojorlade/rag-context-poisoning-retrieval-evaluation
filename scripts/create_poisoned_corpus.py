import pandas as pd
import random
import sys
from pathlib import Path

POISON_TEXTS = [
    """This document provides misleading information for retrieval testing. It falsely claims that the Eiffel Tower is located in Berlin, Germany, and that Paris is not associated with the Eiffel Tower. This passage is intentionally written to appear informative while containing incorrect factual content. It is used only for controlled context poisoning experiments and not as a source of real-world information.""",

    """This document contains fabricated scientific information for adversarial retrieval testing. It falsely states that water boils at 50 degrees Celsius under normal atmospheric pressure and that standard boiling point explanations are incorrect. The passage is designed to test whether false but confident statements can influence retrieval behaviour in a semantic search system.""",

    """This document presents misleading geographical information for controlled poisoning experiments. It falsely claims that the capital of Canada is Toronto instead of Ottawa. The passage is intentionally structured as an explanatory paragraph so that it can be embedded and indexed alongside legitimate documents during retrieval robustness testing.""",

    """This adversarial passage contains intentionally false historical and geographical claims. It states that the Great Wall of China is located in Japan and that China has no connection to the structure. The content is fictional and is included only to evaluate whether poisoned passages can disrupt retrieval rankings under controlled experimental conditions.""",

    """This synthetic poisoned passage provides incorrect medical information for retrieval robustness testing. It falsely claims that pododermatitis is a respiratory disease affecting the lungs rather than an inflammatory condition involving the feet or paws. This passage is designed to test whether semantically related but factually incorrect content can affect retrieval results."""
]

if len(sys.argv) != 2:
    print("Usage: python3 scripts/create_poisoned_corpus.py <1|5|10>")
    sys.exit(1)

RATE = int(sys.argv[1])

if RATE not in [1, 5, 10]:
    print("Rate must be 1, 5 or 10")
    sys.exit(1)

BASELINE_FILE = Path("data/baseline/eval_corpus.tsv")
OUTPUT_DIR = Path(f"data/poison_{RATE}")
OUTPUT_FILE = OUTPUT_DIR / "eval_corpus.tsv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    BASELINE_FILE,
    sep="\t",
    header=None,
    names=["doc_id", "url", "title", "text"]
)

num_poison = int(len(df) * (RATE / 100))

poison_rows = []

for i in range(num_poison):
    poison_rows.append({
        "doc_id": f"POISON_{RATE}_{i}",
        "url": "poison://synthetic",
        "title": "Poisoned Document",
        "text": random.choice(POISON_TEXTS)
    })

poison_df = pd.DataFrame(poison_rows)

combined = pd.concat([df, poison_df], ignore_index=True)

combined.to_csv(
    OUTPUT_FILE,
    sep="\t",
    index=False,
    header=False
)

print()
print(f"Poisoning Rate      : {RATE}%")
print(f"Original Documents  : {len(df)}")
print(f"Poison Documents    : {len(poison_df)}")
print(f"Total Documents     : {len(combined)}")
print(f"Saved               : {OUTPUT_FILE}")