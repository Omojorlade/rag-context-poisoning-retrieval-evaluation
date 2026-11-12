#!/usr/bin/env python3
"""Non-destructive minimal-cleaning and chunk-retention audit for MS MARCO 200 queries.

All source documents receive the same rules, independent of relevance labels.
Retain any document with usable body or title; do not discard short final chunks.
This does NOT create FAISS indexes or replace the existing experiment pipeline.
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

csv.field_size_limit(sys.maxsize)


def norm(x):
    x = str(x).strip()
    return x[:-2] if re.fullmatch(r'\d+\.0', x) else x


def selected_queries(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(f, delimiter='\t')
        rows = list(reader)
    if rows and rows[0] and rows[0][0].strip().lower() in ('query_id', 'qid'):
        rows = rows[1:]
    return {norm(r[0]) for r in rows if r and norm(r[0])}


def qrels(path, selected):
    rel = defaultdict(set)
    with path.open(encoding='utf-8-sig') as f:
        for line_no, line in enumerate(f, 1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 4:
                raise ValueError(f'Bad qrel format on line {line_no}: {fields[:4]}')
            qid, _, docid, value = fields
            if norm(qid) in selected and float(value) > 0:
                rel[norm(qid)].add(norm(docid))
    return rel


def chunks_of(text, max_words):
    words = text.split()
    for i in range(0, len(words), max_words):
        yield ' '.join(words[i:i + max_words])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('data/baseline/eval_corpus.tsv'))
    p.add_argument('--queries', type=Path, default=Path('data/selected_queries.tsv'))
    p.add_argument('--qrels', type=Path, default=Path('data/msmarco-docdev-qrels.tsv'))
    p.add_argument('--out', type=Path, default=Path('outputs_preprocessing_minimal'))
    p.add_argument('--chunk-words', type=int, default=200)
    args = p.parse_args()
    if args.chunk_words < 1:
        p.error('--chunk-words must be positive')
    for required in [args.source, args.queries, args.qrels]:
        if not required.is_file():
            p.error(f'Missing input: {required}')
    out = args.out.resolve()
    for protected in ['data', 'outputs', 'outputs_fixed', 'indexes', 'indexes_fixed']:
        root = Path(protected).resolve()
        if out == root or root in out.parents:
            p.error('Output must not be inside original data or index/result folders')
    if out == Path.cwd().resolve():
        p.error('Output cannot be the project root')
    out.mkdir(parents=True, exist_ok=True)
    selected = selected_queries(args.queries)
    rel = qrels(args.qrels, selected)
    needed = {d for ids in rel.values() for d in ids}
    seen, retained, indexed = set(), set(), set()
    excluded = []
    total_chunks = 0
    title_fallbacks = 0
    with args.source.open(encoding='utf-8-sig', newline='') as source, \
         (out / 'eval_corpus_minimal.tsv').open('w', encoding='utf-8', newline='') as docsfile, \
         (out / 'clean_chunks.csv').open('w', encoding='utf-8', newline='') as chunksfile, \
         (out / 'document_decisions.csv').open('w', encoding='utf-8', newline='') as decisionsfile:
        reader = csv.reader(source, delimiter='\t')
        docwriter = csv.writer(docsfile, delimiter='\t', lineterminator='\n')
        chunkwriter = csv.writer(chunksfile)
        decisionwriter = csv.writer(decisionsfile)
        chunkwriter.writerow(['chunk_id', 'doc_id', 'text', 'is_poison', 'attack_type'])
        decisionwriter.writerow(['doc_id','retained','reason','body_words','title_words','chunks','has_positive_qrel'])
        for n, row in enumerate(reader, 1):
            if len(row) != 4:
                raise ValueError(f'Expected 4 TSV fields at source row {n}, received {len(row)}')
            docid, url, title, body = row
            docid = norm(docid)
            if docid in seen:
                raise ValueError(f'Duplicate doc ID: {docid}')
            seen.add(docid)
            usable = body.strip() or title.strip()
            if not usable:
                excluded.append(docid)
                decisionwriter.writerow([docid, 0, 'empty_body_and_title', 0, 0, 0, int(docid in needed)])
                continue
            text = body if body.strip() else title
            if not body.strip():
                title_fallbacks += 1
            docwriter.writerow(row)
            retained.add(docid)
            chunk_count = 0
            for chunk_count, chunk in enumerate(chunks_of(text, args.chunk_words), 1):
                chunkwriter.writerow([f'{docid}_chunk_{chunk_count-1}', docid, chunk, 0, 'clean'])
                total_chunks += 1
                indexed.add(docid)
            decisionwriter.writerow([docid, 1, '', len(body.split()), len(title.split()), chunk_count, int(docid in needed)])
    retained_q = sum(bool(rel.get(q, set()) & retained) for q in selected)
    indexed_q = sum(bool(rel.get(q, set()) & indexed) for q in selected)
    with (out / 'query_relevance_retention.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['query_id','positive_qrel_docs_in_source','positive_qrel_docs_retained','positive_qrel_docs_chunked','evaluable_after_chunking'])
        for q in sorted(selected):
            ids = rel.get(q, set())
            writer.writerow([q, len(ids & seen), len(ids & retained), len(ids & indexed), int(bool(ids & indexed))])
    report = {
        'method': 'Minimal content-only screening applied to all source documents (no qrel-based exceptions); keep body if non-empty, else title; fixed 200-word chunks including short final chunks',
        'source_documents': len(seen),
        'retained_documents': len(retained),
        'excluded_empty_documents': len(excluded),
        'title_fallback_documents': title_fallbacks,
        'created_chunks': total_chunks,
        'unique_chunked_parent_documents': len(indexed),
        'queries_total': len(selected),
        'queries_with_relevant_source_documents': sum(bool(rel.get(q,set()) & seen) for q in selected),
        'queries_with_relevant_docs_after_screening': retained_q,
        'queries_with_relevant_docs_after_chunking': indexed_q,
        'queries_missing_relevant_docs_after_chunking': sorted(q for q in selected if not (rel.get(q,set()) & indexed)),
        'excluded_positive_qrel_doc_ids': sorted(set(excluded) & needed),
        'warning': 'Chunks have not been FAISS-indexed or retrieved. Verify chunk/text construction, document-ID conventions and compatibility with your actual embedding/indexing pipeline before training/rerunning attacks.'
    }
    (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    print('Wrote outputs only to:', out)

if __name__ == '__main__':
    main()
