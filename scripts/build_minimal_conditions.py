#!/usr/bin/env python3
"""Build Minimal-corpus poisoning conditions from the existing corrected builder.

Run from ~/Downloads/cleandataset after Minimal baseline indexing and Top-10 retrieval.
This script never writes to data_fixed / outputs_fixed / indexes_fixed.

PoisonedRAG-BB is deliberately NOT fabricated here: its exact existing generator
must be identified and adapted separately to preserve experimental fidelity.
"""
from __future__ import annotations
import importlib.util
from pathlib import Path
import pandas as pd

PROJECT = Path.cwd()
SOURCE_BUILDER = PROJECT / 'rag_poison_rerun_fixed/01_build_fixed_conditions.py'
CLEAN_META = PROJECT / 'outputs_minimal/baseline/metadata.csv'
BASELINE_TOP10 = PROJECT / 'outputs_minimal/baseline/retrieval_results_top10_unique_docs.csv'
OUTPUT_ROOT = PROJECT / 'data_minimal'
EXPECTED_CLEAN_CHUNKS = 62572
EXPECTED_CLEAN_DOCS = 10198
EXPECTED_QUERIES = 200
CONDITIONS = [
    'random_1', 'random_5', 'random_10', 'random_200',
    'query_aware', 'query_aware_strong', 'benign_rank1_copy',
]

def main():
    for p in (SOURCE_BUILDER, CLEAN_META, BASELINE_TOP10):
        if not p.is_file():
            raise SystemExit(f'Missing required input: {p}')
    meta = pd.read_csv(CLEAN_META, usecols=['chunk_id', 'doc_id'], dtype=str)
    if len(meta) != EXPECTED_CLEAN_CHUNKS or meta.doc_id.nunique() != EXPECTED_CLEAN_DOCS:
        raise SystemExit('Minimal clean metadata count mismatch; aborting before modifying any output.')
    baseline = pd.read_csv(BASELINE_TOP10, usecols=['query_id', 'rank', 'doc_id'], dtype={'query_id':str,'doc_id':str})
    n = baseline.groupby('query_id').agg(rows=('rank','size'), unique_docs=('doc_id','nunique'))
    if len(n) != EXPECTED_QUERIES or not n.rows.eq(10).all() or not n.unique_docs.eq(10).all():
        raise SystemExit('Minimal Top-10 baseline incomplete or has duplicate parent docs; aborting.')
    if len(baseline[baseline['rank'] == 1]) != EXPECTED_QUERIES:
        raise SystemExit('Minimal baseline must have one Rank-1 row per query.')
    spec = importlib.util.spec_from_file_location('original_fixed_condition_builder', SOURCE_BUILDER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    # Redirect only paths in the imported module; don't edit original scripts.
    module.BASELINE_METADATA = CLEAN_META
    module.BASELINE_RESULTS_CANDIDATES = [BASELINE_TOP10]
    module.OUTPUT_ROOT = OUTPUT_ROOT
    # Maintain historical nominal budgets: 1/5/10% of source 10,200 documents.
    assert module.CLEAN_DOC_COUNT == 10200
    assert module.TARGET_WORDS == 180
    print('Minimal source:', CLEAN_META)
    print('Minimal baseline ranks:', BASELINE_TOP10)
    print('Isolated poison output:', OUTPUT_ROOT)
    for condition in CONDITIONS:
        print('\n===', condition, '===')
        module.build_condition(condition)
    print('\nGenerated seven Minimal conditions; original fixed data and results untouched.')
    print('PoisonedRAG-BB requires locating the exact existing generation function before adaptation.')

if __name__ == '__main__':
    main()
