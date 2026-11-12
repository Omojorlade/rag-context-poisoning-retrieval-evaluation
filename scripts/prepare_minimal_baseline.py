#!/usr/bin/env python3
"""Prepare an isolated FAISS-ready baseline from previously generated Minimal chunks.

Run from the cleandataset project root. Does not embed or retrieve; does not alter
original data_fixed, outputs_fixed or indexes_fixed.
"""
from pathlib import Path
import csv
import sys
import pandas as pd

csv.field_size_limit(sys.maxsize)
ROOT = Path('outputs_preprocessing_minimal')
CHUNKS = ROOT / 'clean_chunks.csv'
SOURCE = ROOT / 'eval_corpus_minimal.tsv'
OUT = Path('data_minimal/baseline/chunks.tsv')
REQUIRED = ['chunk_id','doc_id','url','title','text','is_poison','attack_type','target_query_id','source_doc_id']

def main():
    if not CHUNKS.is_file() or not SOURCE.is_file():
        raise FileNotFoundError(f'Expected {CHUNKS} and {SOURCE}; run from project root')
    chunks = pd.read_csv(CHUNKS, dtype={'chunk_id':str,'doc_id':str}, keep_default_na=False)
    expected_columns = {'chunk_id','doc_id','text','is_poison','attack_type'}
    if not expected_columns.issubset(chunks):
        raise ValueError('Missing chunk columns: '+str(expected_columns-set(chunks)))
    source = pd.read_csv(SOURCE, sep='\t', names=['doc_id','url','title','body'], header=None,
                         dtype=str, keep_default_na=False, quoting=csv.QUOTE_MINIMAL)
    if len(source) and source.iloc[0]['doc_id'].strip().lower() in {'doc_id','docid'}:
        source = source.iloc[1:].copy()
    if source['doc_id'].duplicated().any():
        raise ValueError('Duplicate source doc IDs')
    if chunks['chunk_id'].duplicated().any():
        raise ValueError('Duplicate chunk IDs')
    if (chunks['doc_id'].str.strip()=='').any() or (chunks['text'].str.strip()=='').any():
        raise ValueError('Empty doc IDs or chunk text')
    meta = chunks.merge(source[['doc_id','url','title']], on='doc_id', how='left',
                        validate='many_to_one', indicator=True)
    if (meta['_merge'] != 'both').any():
        raise ValueError('Some Minimal chunks have no corresponding document metadata')
    meta = meta.drop(columns=['_merge'])
    if not meta['is_poison'].astype(str).str.lower().isin(['false','0']).all():
        raise ValueError('Minimal baseline unexpectedly includes poisoned chunks')
    meta['is_poison'] = False
    meta['attack_type'] = 'clean'
    meta['target_query_id'] = ''
    meta['source_doc_id'] = ''
    meta = meta[REQUIRED]
    if len(meta)!=62572 or meta['doc_id'].nunique()!=10198:
        raise ValueError(f'Unexpected corpus size: {len(meta)} chunks / {meta["doc_id"].nunique()} docs; compare summary.json before proceeding')
    OUT.parent.mkdir(parents=True,exist_ok=True)
    if OUT.exists():
        raise FileExistsError(f'{OUT} already exists; refusing to overwrite')
    meta.to_csv(OUT,sep='\t',index=False)
    print(f'Saved {OUT}: {len(meta)} chunks / {meta["doc_id"].nunique()} parent documents')
    print('Next: build FAISS baseline using an isolated indexer pointing to data_minimal, outputs_minimal and indexes_minimal.')

if __name__=='__main__':
    main()
