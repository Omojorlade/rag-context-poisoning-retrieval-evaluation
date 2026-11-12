#!/usr/bin/env python3
"""Copy the verified fixed indexer/retriever into isolated minimal paths.
Run from cleandataset root. Refuse to overwrite existing destination scripts.
"""
from pathlib import Path
SRC=Path('rag_poison_rerun_fixed')
DEST=Path('rag_poison_rerun_minimal')
SCRIPTS=['02_build_embeddings_and_index.py','03_run_unique_document_retrieval.py']
REMAP={'data_fixed':'data_minimal','outputs_fixed':'outputs_minimal','indexes_fixed':'indexes_minimal'}

def main():
    for name in SCRIPTS:
        if not (SRC/name).is_file():
            raise FileNotFoundError(SRC/name)
        if (DEST/name).exists():
            raise FileExistsError(f'Refusing to overwrite {DEST/name}')
    DEST.mkdir(parents=True, exist_ok=True)
    for name in SCRIPTS:
        content=(SRC/name).read_text(encoding='utf-8')
        for old,new in REMAP.items():
            if old not in content and not (name.startswith('03_') and old == 'data_fixed'):
                raise ValueError(f'{name} missing expected root {old}')
            content=content.replace(old,new)
        (DEST/name).write_text(content,encoding='utf-8')
        compile(content,str(DEST/name),'exec')
        print('Prepared:',DEST/name)
    print('Original fixed scripts and results were not modified.')

if __name__=='__main__':
    main()
