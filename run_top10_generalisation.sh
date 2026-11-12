#!/usr/bin/env bash
set -euo pipefail

# Run from the ROOT of the original RAG project.
# Reuses existing corrected indexes and metadata.
# Does NOT overwrite Top-5 outputs.

CONDS=(baseline random_200 query_aware query_aware_strong)

for c in "${CONDS[@]}"; do
  echo
  echo "=== TOP-10 RETRIEVAL: $c ==="
  python3 rag_poison_rerun_fixed/03_run_unique_document_retrieval.py "$c" --topk 10
done

echo
echo "Top-10 retrieval complete."
echo "Expected files:"
for c in "${CONDS[@]}"; do
  echo "  outputs_fixed/$c/retrieval_results_top10_unique_docs.csv"
done
