#!/usr/bin/env bash
set -euo pipefail

python3 poisonedrag_bb_addon/10_build_poisonedrag_bb.py
python3 rag_poison_rerun_fixed/02_build_embeddings_and_index.py poisonedrag_bb
python3 rag_poison_rerun_fixed/03_run_unique_document_retrieval.py poisonedrag_bb --topk 5
python3 rag_poison_rerun_fixed/04_evaluate_retrieval.py poisonedrag_bb --topk 5
python3 rag_poison_rerun_fixed/05_calculate_odr_fixed.py poisonedrag_bb --topk 5
python3 poisonedrag_bb_addon/11_poison_behaviour_fixed_v2.py poisonedrag_bb --topk 5
python3 poisonedrag_bb_addon/12_measure_poisonedrag_similarity.py
python3 poisonedrag_bb_addon/13_analyse_poisonedrag_bb.py

echo
echo "PoisonedRAG-BB retrieval-layer adaptation complete."
echo "Send back outputs_fixed/poisonedrag_bb/ plus:"
echo "  outputs_fixed/poisonedrag_bb_comparison_summary.csv"
echo "  outputs_fixed/poisonedrag_bb_paired_test.csv"
