#!/usr/bin/env python3
"""Standalone, NON-DESTRUCTIVE MS MARCO document corpus reprocessing check.

Inputs are inferred from the existing audit script (4-column headerless TSV).
This script deliberately does NOT try to replace the original chunker or FAISS builder.
Run it to create a relaxed clean DOCUMENT corpus and audit relevance survival.
Compare against the original build_clean_dataset.py before considering outputs final.
"""
import argparse
import csv
import sys
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
csv.field_size_limit(sys.maxsize)


def norm_id(x):
    x = str(x).strip()
    return x[:-2] if re.fullmatch(r'\d+\.0', x) else x


def read_ids(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(f, delimiter='\t')
        head = next(reader, None)
        if head is None:
            raise ValueError(f'Empty selected queries file: {path}')
        if 'query_id' in head:
            idx = head.index('query_id')
        else:
            idx = 0
            yield norm_id(head[idx])
        for row in reader:
            if row and row[idx].strip():
                yield norm_id(row[idx])


def read_qrels(path, selected):
    relevant = defaultdict(set)
    with path.open(encoding='utf-8-sig') as f:
        for line_no, line in enumerate(f, 1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 4:
                raise ValueError(f'Expected 4 qrel fields at {path}:{line_no}, got {len(fields)}')
            qid, _, docid, score = fields
            if norm_id(qid) in selected and float(score) > 0:
                relevant[norm_id(qid)].add(norm_id(docid))
    return relevant


def reasons(text, min_words, min_chars, alpha_min, max_bullets):
    # Basic heuristics reported by manuscript. No BAD_TERMS substring check.
    # Bullet counting is a declared proxy pending reconciliation to original script.
    flags = []
    words = text.split()
    if len(words) < min_words or len(text) < min_chars:
        flags.append('short_document')
    if (sum(ch.isalpha() for ch in text) / len(text) if text else 0) < alpha_min:
        flags.append('low_alphabetic_fraction')
    # A conservative standalone bullet-line detector, not assumed equivalent to original.
    bullet_lines = sum(bool(re.match(r'^\s*[-*•]\s+', ln)) for ln in text.splitlines())
    if bullet_lines > max_bullets:
        flags.append('too_many_bullet_lines')
    return flags


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=Path('data/baseline/eval_corpus.tsv'))
    ap.add_argument('--queries', type=Path, default=Path('data/selected_queries.tsv'))
    ap.add_argument('--qrels', type=Path, default=Path('data/msmarco-docdev-qrels.tsv'))
    ap.add_argument('--out', type=Path, default=Path('outputs_preprocessing_relaxed'))
    ap.add_argument('--min-words', type=int, default=80)
    ap.add_argument('--min-chars', type=int, default=400)
    ap.add_argument('--alpha-min', type=float, default=0.60)
    ap.add_argument('--max-bullets', type=int, default=5)
    args = ap.parse_args()
    for p in (args.source, args.queries, args.qrels):
        if not p.is_file():
            ap.error(f'Missing input {p}. Run from original project root or supply flags.')
    protected = [Path('outputs_fixed'), Path('indexes_fixed'), Path('data'), Path('outputs'), Path('indexes')]
    out_abs = args.out.resolve()
    if out_abs == Path.cwd().resolve() or any(out_abs == p.resolve() or p.resolve() in out_abs.parents for p in protected):
        ap.error('Refusing output inside source or original results directories. Choose a fresh outputs_preprocessing_relaxed directory.')
    args.out.mkdir(parents=True, exist_ok=True)
    selected = set(read_ids(args.queries))
    relevant = read_qrels(args.qrels, selected)
    wanted = {d for docs in relevant.values() for d in docs}
    seen = set()
    retained = set()
    original_count = 0
    reasons_count = Counter()
    source_relevant = set()
    excluded_relevant = []
    reason_paths = [args.out/'document_decisions.csv', args.out/'excluded_relevant_documents.csv']
    with args.source.open(encoding='utf-8-sig', newline='') as src, \
         (args.out/'eval_corpus_relaxed.tsv').open('w', encoding='utf-8', newline='') as dst, \
         reason_paths[0].open('w', encoding='utf-8', newline='') as decision, \
         reason_paths[1].open('w', encoding='utf-8', newline='') as excluded:
        reader = csv.reader(src, delimiter='\t')
        writer = csv.writer(dst, delimiter='\t', lineterminator='\n')
        dec = csv.writer(decision)
        dec.writerow(['doc_id', 'retained', 'reasons', 'n_words', 'n_chars', 'has_positive_qrel'])
        exc = csv.writer(excluded)
        exc.writerow(['doc_id', 'reasons', 'n_words', 'n_chars'])
        for n, row in enumerate(reader, 1):
            if len(row) != 4:
                raise ValueError(f'Expected 4 tab-separated columns, row {n} has {len(row)}. Inspect source format.')
            doc_id, url, title, text = row
            doc_id = norm_id(doc_id)
            if doc_id in seen:
                raise ValueError(f'Duplicate document ID: {doc_id}')
            seen.add(doc_id)
            original_count += 1
            if doc_id in wanted:
                source_relevant.add(doc_id)
            issues = reasons(text, args.min_words, args.min_chars, args.alpha_min, args.max_bullets)
            for r in issues:
                reasons_count[r] += 1
            is_kept = not issues
            if is_kept:
                writer.writerow(row)
                retained.add(doc_id)
            dec.writerow([doc_id, int(is_kept), ';'.join(issues), len(text.split()), len(text), int(doc_id in wanted)])
            if not is_kept and doc_id in wanted:
                exc.writerow([doc_id, ';'.join(issues), len(text.split()), len(text)])
                excluded_relevant.append(doc_id)
    with (args.out/'query_relevance_retention.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['query_id', 'relevant_docs_in_source', 'relevant_docs_after_cleaning', 'evaluable'])
        evaluable = 0
        in_source = 0
        for q in sorted(selected):
            all_relevant = relevant.get(q, set())
            n_src = len(all_relevant & seen)
            n_clean = len(all_relevant & retained)
            in_source += bool(n_src)
            evaluable += bool(n_clean)
            writer.writerow([q, n_src, n_clean, int(bool(n_clean))])
    report = {
        'warning': 'Standalone document-level sensitivity screening. Original bullet detector and chunking rules must be cross-checked before index rebuild.',
        'source_corpus': str(args.source), 'total_source_docs': original_count,
        'retained_documents': len(retained), 'removed_documents': original_count-len(retained),
        'queries_total': len(selected), 'queries_with_relevant_documents_in_source': in_source,
        'queries_with_relevant_documents_after_document_screening': evaluable,
        'queries_without_relevant_documents_after_document_screening': len(selected)-evaluable,
        'positive_qrel_docs_in_source': len(source_relevant),
        'positive_qrel_docs_excluded': len(excluded_relevant),
        'overlapping_filter_counts': dict(reasons_count),
        'no_broad_substring_blacklist': True,
        'thresholds': {'min_words': args.min_words, 'min_chars': args.min_chars, 'alpha_min': args.alpha_min, 'max_bullets': args.max_bullets}
    }
    (args.out/'summary.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    print(f'\nFiles written only to: {args.out.resolve()}')
    print('IMPORTANT: qrel retention here is BEFORE chunk filtering and indexing. Not a final 200-query validation.')

if __name__ == '__main__':
    main()
