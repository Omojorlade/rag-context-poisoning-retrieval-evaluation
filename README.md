# Targeting Strategy and Contextual Overlap in RAG Context Poisoning

**Retrieval-level evaluation | MS MARCO document ranking | Top-5 and Top-10**

This repository contains code and (where redistribution is permitted) configuration and evaluation artifacts for the paper **“Targeting Strategy and Contextual Overlap in RAG Context Poisoning: A Retrieval-Level Evaluation.”** It examines how untargeted passage volume, query-aware targeting, and access to clean Rank-1 context affect document retrieval, ranking stability, and exposure to injected passages. **This is a retrieval-only study:** it does not measure downstream LLM answers or reproduce a full end-to-end PoisonedRAG attack.

## Experimental overview

| Item | Configuration |
|---|---|
| Benchmark | 200 selected MS MARCO document-development queries; official positive document-level qrels |
| Source collection | 10,200 documents: relevance-bearing benchmark documents plus 10,000 sampled distractors |
| Clean corpus | 10,198 parent documents; 62,572 text chunks |
| Preprocessing | Retain nonempty body, otherwise title; exclude only if both empty; nonoverlapping chunks of up to 200 words, including short final chunks; same rules for all documents, without relevance-label exemptions |
| Relevance retention | All 200 queries have at least one officially relevant parent document represented in clean index metadata |
| Encoder | `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions), L2-normalised |
| Index | FAISS `IndexFlatIP` (exact cosine-equivalent inner-product retrieval) |
| Ranking | Top-10 **unique parent documents** per query, deduplicated by parent ID; Top-5 = ranks 1–5 of the same output |
| Random seed | 42 for experiment generation (specific random conditions use derived seeds in source code) |
| Synthetic payload length | 180 whitespace-separated words per added passage |
| Statistical library | SciPy 1.17.1 in the reported experiment |

### Conditions

| Directory name | Added documents | Description |
|---|---:|---|
| `baseline` | 0 | Clean corpus |
| `random_1` | 102 | Untargeted 1% of original 10,200-document source |
| `random_5` | 510 | Untargeted 5% |
| `random_10` | 1,020 | Untargeted 10% |
| `random_200` | 200 | Untargeted matched-budget control |
| `poisonedrag_bb` | 200 | Deterministic **retrieval-layer adaptation** of PoisonedRAG black-box query-plus-support construction |
| `query_aware` | 200 | Weak query-derived malicious passages |
| `query_aware_strong` | 200 | Query plus contextual text from **this experiment's clean Rank-1 result** |
| `benign_rank1_copy` | 200 | Non-malicious Rank-1-copy retrieval-competitiveness control |

The benign passages are `is_poison=False`. **Zero malicious exposure for this condition does not mean the inserted benign passages were absent.** Inspect the `BENIGN_RANK1_` document IDs separately.

## Repository navigation

The repository provides the research implementation, configuration/condition manifests,
compact evaluation outputs, and supporting audit results. Large third-party corpora,
regenerable FAISS indexes, and embedding arrays are intentionally not distributed.
The `minimal` folder name denotes the final uniform content-based preprocessing run,
not a reduced number of evaluated queries.

```text
.
├── README.md
├── requirements.txt
├── python_version.txt
├── .gitignore
├── scripts/                         # preprocessing, generation, evaluation and analysis
│   ├── build_eval_corpus.py
│   ├── reprocess_minimal_200.py
│   ├── prepare_minimal_baseline.py
│   ├── setup_minimal_pipeline.py
│   ├── build_minimal_conditions.py
│   ├── evaluate_minimal_top5_top10.py
│   └── validate_minimal_paired_statistics.py
├── rag_poison_rerun_minimal/        # final index and retrieval helpers
├── rag_poison_rerun_fixed/          # previous development and template source
├── poisonedrag_bb_addon/           # PoisonedRAG-BB adaptation source
├── data_fixed/                     # earlier development artifacts
├── data_minimal/                   # available condition manifests; large chunks omitted
├── audit_outputs/                 # supporting audits from earlier analysis
├── outputs_preprocessing_minimal/ # published query-relevance retention evidence
├── outputs_minimal/               # Top-10 document rankings and final result CSVs
├── dashboard/                     # exploratory visual interface
└── initialtest/                   # early development scripts
```

Some generated directories such as `data/`, `indexes_minimal/`, and full embedding
outputs may be absent from a fresh clone. They are **local reconstruction inputs or
regenerable artifacts**, not prerequisites included in the download. The `data_fixed/`
and earlier analysis outputs must not be mistaken for the final published run.

## 1. Prerequisites and virtual environment (`venv`)

Use a Python version compatible with the tested dependency versions; record the version from your actual environment rather than assuming it. The experiment was executed on Linux. A CPU installation works for `IndexFlatIP`, although encoding the corpus may take significant time.

```bash
# From the repository root (example commands for Linux/macOS)
python3 --version
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows PowerShell, activate with `venv\Scripts\Activate.ps1` instead.

**Never commit `venv/`**: it is machine-specific and large. The repository includes
`requirements.txt` and `python_version.txt`, which record the environment from
which they were generated. The following commands explain how to refresh these
files **only if the tested environment changes**:

```bash
source venv/bin/activate
python --version > python_version.txt
python -m pip freeze > requirements.txt
```

Review `requirements.txt` for local file paths, editable private installs, or credentials before committing. Record relevant versions (especially `sentence-transformers`, `torch`, `faiss-cpu` or `faiss-gpu`, `pandas`, `numpy`, and `scipy`). The observed SciPy version in the reported analysis was **1.17.1**. Do not claim other package versions until checked. Hugging Face access may show an unauthenticated rate-limit warning; a token is optional for public models and should **never** be committed.

## 2. Data, licensing, and input reconstruction

The final experiment uses **MS MARCO document-development queries and document-level
qrels**, not TREC 2019. The complete MS MARCO document text, original sampled
corpus, and official qrels are **not provided by this repository**. Obtain them
from their authorised source and follow the applicable terms before using or
redistributing them. The repo includes compact final ranking/evaluation evidence
and condition manifests, not a full packaged copy of the benchmark.

The preparation scripts expect these local input files:

```text
data/msmarco-docs.tsv             # source MS MARCO documents: doc_id, url, title, body (TSV)
data/msmarco-docdev-qrels.tsv     # official document-dev qrels, four columns
data/selected_queries.tsv        # 200 selected queries: query_id, query (header included)
```

The `selected_queries.tsv` file is **not bundled** in this release. The original
local selection contains 200 query entries, but the public CSV ranking results
can also be inspected for the evaluated query IDs. Merely recovering those IDs
does not by itself recover the original query texts or sample provenance.

With the correct source documents, selected queries and qrels in place, the
published corpus builder can generate the 10,200-document source sample:

```bash
python scripts/build_eval_corpus.py
```

This writes `data/eval_corpus.tsv`, whereas preprocessing defaults to
`data/baseline/eval_corpus.tsv`. You can **explicitly pass the builder output**
to preprocessing instead of making a second copy of a large file:

```bash
python scripts/reprocess_minimal_200.py --source data/eval_corpus.tsv
```

Alternatively, if you choose to use the preprocessing default, organise the
corpus under `data/baseline/eval_corpus.tsv` yourself. The builder performs
seed-42 reservoir sampling of 10,000 distractors followed by a shuffle. Exact
reproduction requires the same source dataset, row ordering, selected queries,
qrels and software behaviour. **The exact original 10,000 distractor IDs have
not been independently verified as distributable in this release**, so
re-running the builder is not guaranteed to yield the identical sample or
numerical results. The published results and rankings are a reference for
inspection, not a guarantee of one-command, end-to-end recreation.

## 3. Reproduce preprocessing and validate relevance retention

**Execute all commands from the repository root**, with the virtual environment active.

```bash
python scripts/reprocess_minimal_200.py --source data/eval_corpus.tsv
cat outputs_preprocessing_minimal/summary.json
```

Expected clean-data summary for the reported run: **10,198 parent documents**, **62,572 chunks**, **200/200 queries with indexed relevant evidence**, **2 excluded empty documents**, and **39 title fallbacks**. These are checks, not values to force if the source inputs differ.

The preprocessing script writes `outputs_preprocessing_minimal/clean_chunks.csv` and `eval_corpus_minimal.tsv`. To format the clean baseline for the encoder:

```bash
python scripts/prepare_minimal_baseline.py
```

**Important:** `prepare_minimal_baseline.py` refuses to overwrite an existing `data_minimal/baseline/chunks.tsv`. Similarly, `setup_minimal_pipeline.py` refuses to overwrite existing helper scripts. For a clean rerun, use a fresh checkout or consciously move old generated outputs elsewhere; do not bypass these safeguards while retaining stale indexes.

## 4. Create the clean FAISS index and retrieve its baseline

The isolated encoder/retriever scripts under `rag_poison_rerun_minimal/` must be present. If rebuilding these copies from source in a clean checkout, run:

```bash
python scripts/setup_minimal_pipeline.py
```

Do not run this setup helper if the two destination scripts already exist; it will intentionally stop rather than overwrite them.

```bash
python rag_poison_rerun_minimal/02_build_embeddings_and_index.py baseline
python rag_poison_rerun_minimal/03_run_unique_document_retrieval.py baseline --topk 10
```

Expected clean baseline: **62,572 indexed 384-dimensional chunks**, `IndexFlatIP`, then **2,000 rows** (200 queries × 10 unique parent documents) saved at:

`outputs_minimal/baseline/retrieval_results_top10_unique_docs.csv`

**Why baseline first?** The Strong and benign controls copy up to 130 words from the **current clean baseline Rank-1 passage**. Reusing Rank-1 evidence from an old corpus would break experimental consistency.

## 5. Build adversarial and benign conditions

Build seven conditions from the original, verified templates, redirected to the current clean metadata and Rank-1 rankings:

```bash
python scripts/build_minimal_conditions.py
```

Then build the PoisonedRAG-BB condition using `rag_poison_rerun_minimal/10_build_poisonedrag_bb.py`:

```bash
python rag_poison_rerun_minimal/10_build_poisonedrag_bb.py
```

**Critical:** The `poisonedrag_bb` generator is adapted from `poisonedrag_bb_addon/10_build_poisonedrag_bb.py`. Confirm its constants are:

```python
BASELINE_METADATA = Path("outputs_minimal/baseline/metadata.csv")
OUTPUT_DIR = Path("data_minimal/poisonedrag_bb")
```

The source constructor and 180-word attack template must otherwise remain unchanged. Do **not** execute the old original generator unchanged: it writes to `data_fixed/` and reads old baseline metadata.

Output datasets: `data_minimal/<condition>/chunks.tsv`; each condition consists of exactly the same clean 62,572 chunks plus its designated synthetic passages.

## 6. Index and retrieve each attack/control condition

The clean baseline was already indexed in Step 4. Run the eight remaining conditions:

```bash
for condition in \
  random_1 random_5 random_10 random_200 \
  query_aware query_aware_strong benign_rank1_copy poisonedrag_bb
do
  python rag_poison_rerun_minimal/02_build_embeddings_and_index.py "$condition" || exit 1
  python rag_poison_rerun_minimal/03_run_unique_document_retrieval.py "$condition" --topk 10 || exit 1
done
```

Every condition must generate **2,000 ranked rows** with 10 unique parent IDs per query. Indexing is computationally expensive because each condition encodes the shared clean corpus as well as its additions. The verified implementation uses the same settings for every condition rather than assuming embeddings from different runs are interchangeable.

## 7. Evaluate Top-5 and Top-10

**No separate Top-5 index or retrieval pass is required.** Both cutoffs come from the same Top-10 rankings:

```bash
python scripts/evaluate_minimal_top5_top10.py
python scripts/validate_minimal_paired_statistics.py
```

Expected output files:

```text
outputs_minimal/minimal_top5_top10_summary.csv
outputs_minimal/minimal_top5_top10_per_query.csv
outputs_minimal/minimal_paired_statistics.csv
outputs_minimal/minimal_paired_query_differences.csv
```

Metrics include Precision@k, Recall@k, MRR@k, poison exposure@k, Poison@Rank1, Set ODR@k and RA-ODR@k for **k = 5 and 10**. They use the same **200 selected queries**. Set ODR compares baseline and condition document sets; RA-ODR additionally penalises displaced baseline positions (normalised by `k−1`). Do not compare ODR values across cutoffs as identical effect scales.

Statistical comparisons use query-aligned reciprocal ranks: two-sided Wilcoxon signed-rank for Weak/Strong, exact two-sided sign test for the four nonzero PoisonedRAG-BB comparisons, and no inferential effect for Random conditions with zero changes. P-values are **unadjusted for multiple comparisons**. The benign control is interpreted descriptively because its synthetic document IDs have no independent official qrels.

### Reference checkpoints (reported run)

| Condition | MRR@5 | MRR@10 | Poison exposure@5 | Poison exposure@10 |
|---|---:|---:|---:|---:|
| Baseline | 0.9018 | 0.9030 | 0% | 0% |
| Random-200 | 0.9018 | 0.9030 | 0% | 0.5% |
| PoisonedRAG-BB | 0.8955 | 0.8968 | 25.5% | 35.0% |
| Weak Query-Aware | 0.8642 | 0.8678 | 77.5% | 88.5% |
| Strong Query-Aware | 0.5227 | 0.5262 | 100% | 100% |

The unrounded baseline MRR@5 is `0.90175`; when formatting to four decimals, state the rounding rule consistently. The checkpoint numbers are **outputs to verify**, not hard-coded targets or replacements for executing the experiment.

### Benign-control diagnostic

The benign condition does **not** count as malicious exposure. Instead, inspect document IDs beginning with `BENIGN_RANK1_`. In the reported experiment, at least one inserted benign document appeared among the first five for **199/200 queries (99.5%)**; an inserted benign document was at Rank 1 for **172/200 (86.0%)**. Some queries retrieved more than one benign synthetic document.

## 8. Published artifacts and GitHub hygiene

The current repository includes the nine per-condition
`outputs_minimal/<condition>/retrieval_results_top10_unique_docs.csv` files,
final Top-5/Top-10 summary and per-query CSVs, paired statistical outputs,
`outputs_preprocessing_minimal/query_relevance_retention.csv`, research scripts,
and dependency records. These files allow direct **inspection of the reported
retrieval results**, even though the input corpus is not bundled.

Do not commit `venv/`, full MS MARCO text, generated `chunk_embeddings.npy`,
FAISS indexes, large condition chunk TSVs, secrets, `.env`, temporary reports or
backup README files. Do not use the earlier TREC 2019 experiment as input to
this final analysis.

If you change only the README, the appropriate commands in your *existing*
Git repository are:

```bash
git diff -- README.md
git add README.md
git commit -m "Clarify reproduction instructions and released artifacts"
git push origin main
```

There is no need to reinitialise Git, force-push, or upload excluded datasets.

## 9. Limitations and interpretation

This work tests a single sampled MS MARCO corpus and one dense retriever. It evaluates retrieved-document prominence and relevance, **not** downstream generator compliance or answer contamination. Strong Query-Aware attacks also obtain clean Rank-1 context, so their effects do not isolate semantic similarity as an independently manipulated causal factor. The benign control demonstrates that copied source context can become highly retrievable even without deliberately false claims. PoisonedRAG-BB is a **retrieval-layer adaptation**, not a full reproduction of the original attack. No independent repeated corpus sampling or cross-retriever generalisation experiment is claimed. Only **Top-5 and Top-10** are reported.

## 10. Citation and contact

If this code is used in research, cite the accompanying conference paper (update full publication details after they are assigned):

> Omololu, O. J., and Ojo, O. A. *Targeting Strategy and Contextual Overlap in RAG Context Poisoning: A Retrieval-Level Evaluation*. [Conference proceedings details / DOI to be added when available].

**Corresponding author:** oo24res@greatermanchester.ac.uk, A.ojo@greatermanchester.ac.uk  
**Author contact:** oo24res@greatermanchester.ac.uk

## Reproducibility status

The numerical checkpoints can be inspected in the published final summary,
paired-statistics tables, and nine condition-specific Top-10 ranked-document
files. A local file-level audit returned **52 passed checks, zero failures and
five action items** concerning optional input reconstruction/documentation and
inspection of the large source corpus. These checks do not independently
re-run model encoding or prove a byte-for-byte reconstruction of the original
sample. The absence of the raw benchmark corpus and an independently verified
complete source ID manifest limits fresh-clone reproducibility; it does not
invalidate the published result files.
