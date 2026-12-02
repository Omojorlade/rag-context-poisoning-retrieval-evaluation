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

The following paths describe the research project as executed. Include the corresponding scripts when publishing; some older folders are retained only for development history.

```text
.
├── README.md                         # This guide
├── requirements.txt                  # Generate from the tested venv before release
├── .gitignore
├── data/
│   ├── selected_queries.tsv          # Selected query IDs and text (if distribution permitted)
│   ├── msmarco-docdev-qrels.tsv       # Official judgements: obtain from licensed source
│   └── baseline/eval_corpus.tsv       # Original sampled corpus: do not redistribute without permission
├── reprocess_minimal_200.py          # Uniform content-based document/chunk preprocessing
├── prepare_minimal_baseline.py       # Converts clean chunks into FAISS-ready metadata
├── setup_minimal_pipeline.py         # Creates isolated indexer and retriever copies
├── build_minimal_conditions.py       # Builds seven attack/control conditions
├── evaluate_minimal_top5_top10.py    # Summary and query-level metrics from Top-10 rankings
├── validate_minimal_paired_statistics.py  # Paired significance tests
├── rag_poison_rerun_fixed/
│   ├── 01_build_fixed_conditions.py   # Source of established attack templates
│   ├── 02_build_embeddings_and_index.py
│   └── 03_run_unique_document_retrieval.py
├── poisonedrag_bb_addon/
│   └── 10_build_poisonedrag_bb.py      # Original PoisonedRAG-BB adaptation source
├── rag_poison_rerun_minimal/          # Indexer/retriever and adapted BB generator used for final run
├── outputs_preprocessing_minimal/    # Clean chunks and retention audit (generated)
├── data_minimal/                     # Condition chunk files (generated)
├── indexes_minimal/                  # FAISS indexes (generated; potentially large)
└── outputs_minimal/                  # Rankings and metrics (generated)
```

**Folder-name note:** Some implementation paths contain `minimal` because that is the local name of the final uniform content-based preprocessing configuration. The paper describes the actual preprocessing method rather than relying on that internal label.

**Do not confuse the final experiment with** `outputs_fixed/`, `indexes_fixed/`, `data_fixed/`, or older `outputs/`. Those folders belong to earlier development and audit runs and should not be used to reproduce the final reported numbers.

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

**Never commit `venv/`**: it contains machine-specific installed packages and can be very large. Recreate it from `requirements.txt`. Before publishing, generate a pinned dependency record **from the venv used for the final run**:

```bash
source venv/bin/activate
python --version > python_version.txt
python -m pip freeze > requirements.txt
```

Review `requirements.txt` for local file paths, editable private installs, or credentials before committing. Record relevant versions (especially `sentence-transformers`, `torch`, `faiss-cpu` or `faiss-gpu`, `pandas`, `numpy`, and `scipy`). The observed SciPy version in the reported analysis was **1.17.1**. Do not claim other package versions until checked. Hugging Face access may show an unauthenticated rate-limit warning; a token is optional for public models and should **never** be committed.

## 2. Data and licensing

This research uses MS MARCO documents, selected queries, and official qrels. **The repository must either include the exact permitted input files or provide an authorised download procedure and exact reconstruction instructions.** Do not upload the full corpus or third-party documents without checking their applicable licences and terms.

Files required before reproduction:

```text
data/baseline/eval_corpus.tsv       # four tab-separated fields: doc_id, url, title, body; no header
data/selected_queries.tsv          # tab-separated: query_id, query
data/msmarco-docdev-qrels.tsv       # official four-column qrels
```

The 10,000 sampled distractor IDs, 200 selected query IDs, and sampling procedure/seed are necessary for exact reproduction. If the full input corpus cannot be redistributed, publish a **manifest** of its source identifiers and hashes (where allowed), plus reconstruction instructions. Do not substitute a newly sampled corpus and expect identical numerical results. The source-document and query IDs must match the paper's experiment.

## 3. Reproduce preprocessing and validate relevance retention

**Execute all commands from the repository root**, with the virtual environment active.

```bash
python reprocess_minimal_200.py
cat outputs_preprocessing_minimal/summary.json
```

Expected clean-data summary for the reported run: **10,198 parent documents**, **62,572 chunks**, **200/200 queries with indexed relevant evidence**, **2 excluded empty documents**, and **39 title fallbacks**. These are checks, not values to force if the source inputs differ.

The preprocessing script writes `outputs_preprocessing_minimal/clean_chunks.csv` and `eval_corpus_minimal.tsv`. To format the clean baseline for the encoder:

```bash
python prepare_minimal_baseline.py
```

**Important:** `prepare_minimal_baseline.py` refuses to overwrite an existing `data_minimal/baseline/chunks.tsv`. Similarly, `setup_minimal_pipeline.py` refuses to overwrite existing helper scripts. For a clean rerun, use a fresh checkout or consciously move old generated outputs elsewhere; do not bypass these safeguards while retaining stale indexes.

## 4. Create the clean FAISS index and retrieve its baseline

The isolated encoder/retriever scripts under `rag_poison_rerun_minimal/` must be present. If rebuilding these copies from source in a clean checkout, run:

```bash
python setup_minimal_pipeline.py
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
python build_minimal_conditions.py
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
python evaluate_minimal_top5_top10.py
python validate_minimal_paired_statistics.py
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

## 8. File sharing and GitHub hygiene

- **Commit:** source `.py` scripts, this README, `.gitignore`, `requirements.txt`, `python_version.txt`, exact attack templates, documented seeds, input manifests, query/document IDs when redistribution is allowed, and compact CSV evaluation outputs where permitted.
- **Do not commit:** `venv/`, Hugging Face/model caches, credentials, `.env`, Python caches, temporary rendered papers, or unrelated personal files.
- **Large files:** FAISS indexes, `chunk_embeddings.npy`, full `chunks.tsv`, and raw MS MARCO text may be too large for normal Git and may be restricted by licence. Either regenerate them from the documented inputs or use an appropriate authorised artifact store and record checksums. Git LFS is not a substitute for checking redistributability.
- **Review before pushing:** `git status`, `git diff --cached --stat`, and `git diff --cached` to ensure the commit contains no secrets or personal/third-party files unintentionally.

Suggested commands **after copying this README to `README.md`** and checking `.gitignore`:

```bash
git init
git add README.md .gitignore *.py rag_poison_rerun_fixed/ poisonedrag_bb_addon/ rag_poison_rerun_minimal/
# Add requirements.txt and explicitly approved results/manifests separately.
git status
git diff --cached --stat
git commit -m "Publish retrieval-layer context-poisoning experiment"
# Create a GitHub repository and use the remote URL supplied by GitHub:
# git remote add origin <YOUR_GITHUB_REMOTE_URL>
# git branch -M main
# git push -u origin main
```

**Warning:** The `git add` command is only a starting point: inspect every staged file and remove obsolete or generated scripts before publishing. Repository contents and redistribution rights are the author's responsibility.

## 9. Limitations and interpretation

This work tests a single sampled MS MARCO corpus and one dense retriever. It evaluates retrieved-document prominence and relevance, **not** downstream generator compliance or answer contamination. Strong Query-Aware attacks also obtain clean Rank-1 context, so their effects do not isolate semantic similarity as an independently manipulated causal factor. The benign control demonstrates that copied source context can become highly retrievable even without deliberately false claims. PoisonedRAG-BB is a **retrieval-layer adaptation**, not a full reproduction of the original attack. No independent repeated corpus sampling or cross-retriever generalisation experiment is claimed. Only **Top-5 and Top-10** are reported.

## 10. Citation and contact

If this code is used in research, cite the accompanying conference paper (update full publication details after they are assigned):

> Omololu, O. J., and Ojo, O. A. *Targeting Strategy and Contextual Overlap in RAG Context Poisoning: A Retrieval-Level Evaluation*. [Conference proceedings details / DOI to be added when available].

**Corresponding author:** oo24res@greatermanchester.ac.uk, A.ojo@greatermanchester.ac.uk  
**Author contact:** oo24res@greatermanchester.ac.uk

## Reproducibility release checklist

Before publishing, verify that the repository actually includes: `requirements.txt` generated from the tested venv; interpreter and dependency versions; the exact script that constructs each condition; the final 200 query IDs and source document manifest; a legal route to obtain qrels/corpus; complete attack templates; saved Top-10 query-level rankings or instructions for generating them; the evaluation and statistical scripts; and instructions matching the committed files. Until those items are present, this README documents the workflow but **does not by itself establish complete independent reproducibility**.
