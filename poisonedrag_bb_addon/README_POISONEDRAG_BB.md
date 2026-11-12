# PoisonedRAG-BB retrieval-layer add-on

This add-on introduces one new matched-budget condition, `poisonedrag_bb`, into the corrected RAG poisoning experiment.

## What it reproduces

It adapts the **black-box retrieval construction** from PoisonedRAG: the malicious passage begins with the exact target question `Q` and appends attacker-supporting content `I` (`P = Q + I`). The condition has no access to baseline retrieval results, retriever scores, gradients, or model parameters.

## What it does NOT reproduce

This is **not a full end-to-end PoisonedRAG reproduction**. The original attack also uses an attacker LLM to generate context supporting an attacker-chosen target answer and evaluates downstream answer generation. This study is retrieval-only, so the add-on uses a deterministic synthetic target-answer marker and evaluates retrieval promotion only.

## Fair-comparison controls

- 200 benchmark queries
- 200 added malicious passages (one per query)
- exactly 180 words per passage
- same canonical clean chunk set
- same MiniLM model
- same exact FAISS IndexFlatIP search
- same Top-5 unique-document evaluation
- same ODR and poisoning metrics

## Install

From your original project root, unzip/copy the folder so you have:

```text
poisonedrag_bb_addon/
rag_poison_rerun_fixed/
data/
outputs/
```

## Run

```bash
bash poisonedrag_bb_addon/run_poisonedrag_bb.sh
```

## Expected outputs

```text
data_fixed/poisonedrag_bb/chunks.tsv
data_fixed/poisonedrag_bb/condition_manifest.csv
outputs_fixed/poisonedrag_bb/metadata.csv
outputs_fixed/poisonedrag_bb/retrieval_results_top5_unique_docs.csv
outputs_fixed/poisonedrag_bb/metrics_top5.csv
outputs_fixed/poisonedrag_bb/odr_per_query_top5.csv
outputs_fixed/poisonedrag_bb/poison_behaviour_top5.csv
outputs_fixed/poisonedrag_bb/paired_query_poison_similarity.csv
outputs_fixed/poisonedrag_bb_comparison_summary.csv
outputs_fixed/poisonedrag_bb_paired_test.csv
```

## Manuscript label

Use:

**PoisonedRAG-BB (retrieval-layer adaptation)**

Recommended methods wording:

> A matched-budget retrieval-layer adaptation of the PoisonedRAG black-box construction was included as an external attack baseline. Following the black-box retrieval principle, each malicious passage began with the exact target question and appended content supporting an attacker-selected answer. One 180-word passage was inserted per benchmark query, giving 200 passages in total. Because the present study evaluates retrieval rather than downstream generation, this condition reproduces the retrieval-promoting construction rather than the complete end-to-end PoisonedRAG attack.

Do not describe this as a full PoisonedRAG reproduction.
