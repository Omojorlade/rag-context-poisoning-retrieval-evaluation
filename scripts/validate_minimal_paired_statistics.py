#!/usr/bin/env python3
"""Paired MRR/reciprocal-rank tests for Minimal Top-5 and Top-10 retrieval.

Run from the cleandataset project root:
    python3 validate_minimal_paired_statistics.py

Inputs: outputs_minimal/minimal_top5_top10_per_query.csv
Outputs: outputs_minimal/minimal_paired_statistics.csv
         outputs_minimal/minimal_paired_query_differences.csv

No indexes, ranking files, or previous metrics are modified.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import __version__ as scipy_version
from scipy.stats import binomtest, wilcoxon

INPUT = Path('outputs_minimal/minimal_top5_top10_per_query.csv')
OUT = Path('outputs_minimal')
CONDITIONS = ['random_1','random_5','random_10','random_200',
              'poisonedrag_bb','query_aware','query_aware_strong']
EXPECTED_QUERIES = 200
EPS = 1e-12


def run():
    if not INPUT.is_file():
        raise FileNotFoundError(f'Missing query-level input: {INPUT}')
    df = pd.read_csv(INPUT, dtype={'query_id': str, 'condition': str})
    required = {'condition','query_id','k','reciprocal_rank'}
    if missing := required - set(df.columns):
        raise ValueError(f'Input missing columns: {sorted(missing)}')
    if df.duplicated(['condition','query_id','k']).any():
        raise ValueError('Duplicate condition/query_id/k rows')
    if df['reciprocal_rank'].isna().any() or not df['reciprocal_rank'].between(0,1).all():
        raise ValueError('Invalid reciprocal-rank values')

    summaries, paired_records = [], []
    print(f'SciPy version: {scipy_version}')
    for k in (5,10):
        print(f'\n=== TOP-{k}: paired reciprocal rank on 200 queries ===')
        current = df.loc[df.k == k]
        baseline = current.loc[current.condition == 'baseline'].set_index('query_id')['reciprocal_rank'].sort_index()
        if len(baseline) != EXPECTED_QUERIES:
            raise ValueError(f'Top-{k}: expected 200 unique baseline queries; found {len(baseline)}')
        for condition in CONDITIONS:
            other = current.loc[current.condition == condition].set_index('query_id')['reciprocal_rank'].sort_index()
            if len(other) != EXPECTED_QUERIES or set(other.index) != set(baseline.index):
                raise ValueError(f'Top-{k} {condition}: paired query IDs do not exactly match baseline')
            other = other.reindex(baseline.index)
            diff = other - baseline
            worse = int((diff < -EPS).sum())
            better = int((diff > EPS).sum())
            unchanged = EXPECTED_QUERIES - worse - better
            nonzero = diff[diff.abs() > EPS]
            if len(nonzero) == 0:
                test, statistic, pvalue = 'no nonzero pairs', np.nan, 1.0
            elif len(nonzero) < 10:
                test = 'two-sided exact sign test'
                statistic = min(worse, better)
                pvalue = float(binomtest(worse, len(nonzero), p=0.5, alternative='two-sided').pvalue)
            else:
                test = 'two-sided Wilcoxon signed-rank'
                res = wilcoxon(diff.to_numpy(), alternative='two-sided', zero_method='wilcox',
                               correction=False, method='auto')
                statistic, pvalue = float(res.statistic), float(res.pvalue)
            summary = {'condition': condition, 'k': k, 'n_paired_queries': EXPECTED_QUERIES,
                       'baseline_mrr': float(baseline.mean()), 'condition_mrr': float(other.mean()),
                       'mean_paired_difference': float(diff.mean()), 'worse_queries': worse,
                       'better_queries': better, 'unchanged_queries': unchanged,
                       'nonzero_pairs': len(nonzero), 'test': test,
                       'test_statistic': statistic, 'p_value_two_sided': pvalue,
                       'scipy_version': scipy_version}
            summaries.append(summary)
            for qid, value in diff.items():
                paired_records.append({'k': k, 'condition': condition, 'query_id': qid,
                                       'baseline_rr': float(baseline[qid]),
                                       'condition_rr': float(other[qid]),
                                       'paired_difference': float(value)})
            print(f'{condition:19s} baseline={baseline.mean():.4f} attack={other.mean():.4f} '
                  f'delta={diff.mean():+.4f} worse={worse:3d} better={better:3d} '
                  f'ties={unchanged:3d} p={pvalue:.6g} ({test})')
    OUT.mkdir(parents=True, exist_ok=True)
    p1, p2 = OUT / 'minimal_paired_statistics.csv', OUT / 'minimal_paired_query_differences.csv'
    pd.DataFrame(summaries).to_csv(p1, index=False)
    pd.DataFrame(paired_records).to_csv(p2, index=False)
    print(f'\nSaved: {p1}\nSaved: {p2}')
    print('Note: p-values are unadjusted for multiple comparisons; interpret accordingly.')
    print('Benign Rank-1 copy is excluded from inferential comparisons because its synthetic documents are unjudged by official qrels.')

if __name__ == '__main__':
    run()
