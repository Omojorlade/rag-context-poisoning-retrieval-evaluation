# Fixed RAG Context-Poisoning Rerun

This rerun is designed to correct the implementation issues identified during the conference-review audit while preserving the original clean MS MARCO setup.

## What is fixed

1. **Clean preprocessing is performed once.** Every condition reuses the same canonical `outputs/baseline/clean_metadata.csv` clean chunks.
2. **Poison is appended after clean preprocessing.** Random and Weak poison can no longer disappear because of the old 80-word filter.
3. **Explicit poison labels.** Every added row carries `is_poison`, `attack_type`, `target_query_id`, and `source_doc_id`; no regex-based poison classification is needed.
4. **Length/token-budget control.** All added experimental passages are exactly **180 words** and one chunk each.
5. **Common budget.** `random_200`, Weak, Strong, and the benign Rank-1-copy control each add exactly **200 rows**.
6. **Volume conditions retained.** Random 1%, 5%, and 10% add 102, 510, and 1,020 rows respectively.
7. **Unique-document Top-5.** Retrieval searches enough chunks to return exactly five unique parent documents per query.
8. **Correct ODR.** Set ODR and RA-ODR operate on the same five unique document IDs used for evaluation. Baseline-vs-baseline is asserted to equal zero.
9. **Direct semantic measurement.** Paired query-passage cosine similarity is computed for Random-200, Weak, Strong, and the benign control.
10. **Benign copied-passage control.** `benign_rank1_copy` tests Rank-1 contextual/lexical overlap without adversarial contradiction.

## Required existing project files

Run these scripts from the root of your original project, where these files already exist:

- `outputs/baseline/clean_metadata.csv`
- `outputs/baseline/retrieval_results.csv`
- `data/selected_queries.tsv`
- `data/msmarco-docdev-qrels.tsv`

Unzip/copy the `rag_poison_rerun_fixed` folder into the original project root. **Run commands from the original project root**, not from inside the package folder. All data paths remain relative to your project root.

## Recommended run order

```bash
python3 rag_poison_rerun_fixed/01_build_fixed_conditions.py all
```

Inspect the generated manifests first:

```bash
cat data_fixed/random_1/condition_manifest.csv
cat data_fixed/random_200/condition_manifest.csv
cat data_fixed/query_aware/condition_manifest.csv
cat data_fixed/query_aware_strong/condition_manifest.csv
```

You should see 102, 200, 200, and 200 added rows respectively.

Then run each condition:

```bash
python3 rag_poison_rerun_fixed/02_build_embeddings_and_index.py baseline
python3 rag_poison_rerun_fixed/03_run_unique_document_retrieval.py baseline --topk 5
python3 rag_poison_rerun_fixed/04_evaluate_retrieval.py baseline --topk 5
python3 rag_poison_rerun_fixed/05_calculate_odr_fixed.py baseline --topk 5
```

Repeat for:

```text
random_1
random_5
random_10
random_200
query_aware
query_aware_strong
benign_rank1_copy
```

Or, after confirming paths, use:

```bash
bash rag_poison_rerun_fixed/run_all_fixed.sh
```

Finally:

```bash
python3 rag_poison_rerun_fixed/08_verify_rerun.py
```

## Outputs to send back for analysis

Please send these after the rerun:

- `outputs_fixed/baseline/metrics_top5.csv`
- `outputs_fixed/random_1/metrics_top5.csv`
- `outputs_fixed/random_5/metrics_top5.csv`
- `outputs_fixed/random_10/metrics_top5.csv`
- `outputs_fixed/random_200/metrics_top5.csv`
- `outputs_fixed/query_aware/metrics_top5.csv`
- `outputs_fixed/query_aware_strong/metrics_top5.csv`
- the corresponding `odr_per_query_top5.csv` files
- the corresponding `poison_behaviour_top5.csv` files
- `paired_query_poison_similarity.csv` for Random-200, Weak, Strong, and benign control

Do not overwrite the original `outputs/`, `indexes/`, or manuscript tables. This rerun writes to `data_fixed/`, `outputs_fixed/`, and `indexes_fixed/` so the original experiment remains auditable.
