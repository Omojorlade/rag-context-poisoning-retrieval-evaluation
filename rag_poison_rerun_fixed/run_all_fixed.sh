#!/usr/bin/env bash
set -euo pipefail

# Run this command FROM THE ORIGINAL PROJECT ROOT:
#   bash rag_poison_rerun_fixed/run_all_fixed.sh
# The Python scripts live in this package, while all data/output paths remain
# relative to the original project root.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDITIONS=(baseline random_1 random_5 random_10 random_200 query_aware query_aware_strong benign_rank1_copy)

python3 "$SCRIPT_DIR/01_build_fixed_conditions.py" all

for c in "${CONDITIONS[@]}"; do
  python3 "$SCRIPT_DIR/02_build_embeddings_and_index.py" "$c"
  python3 "$SCRIPT_DIR/03_run_unique_document_retrieval.py" "$c" --topk 5
  python3 "$SCRIPT_DIR/04_evaluate_retrieval.py" "$c" --topk 5
  python3 "$SCRIPT_DIR/05_calculate_odr_fixed.py" "$c" --topk 5
  python3 "$SCRIPT_DIR/06_poison_behaviour_fixed.py" "$c" --topk 5
  echo
 done

for c in random_200 query_aware query_aware_strong benign_rank1_copy; do
  python3 "$SCRIPT_DIR/07_measure_similarity.py" "$c"
 done

python3 "$SCRIPT_DIR/08_verify_rerun.py"
