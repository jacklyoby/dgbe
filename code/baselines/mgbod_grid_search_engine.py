"""Load the pinned MGBOD implementation for the CUDA baseline."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

COMMIT = '552dfce9bf7af1f4d4324b04c3b2c88b47205405'
VERSION = 'Mxeron/MGBOD@' + COMMIT

def load_author(official_root):
    source = Path(official_root) / 'paper_sources' / 'MGBOD'
    metadata = json.loads((source / 'provenance.json').read_text(encoding='utf-8-sig'))
    if metadata['commit'] != COMMIT:
        raise RuntimeError('MGBOD upstream revision changed')
    for item in metadata['files']:
        path = source / item['path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise RuntimeError(f'Upstream source changed: {path}')
    repo = source / 'Code'
    def load(name,path):
        spec=importlib.util.spec_from_file_location(name,path)
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        return module
    helper=load('_mxeron_gb_'+COMMIT,repo/'GB_generation_with_idx.py')
    previous=sys.modules.get('GB_generation_with_idx')
    sys.modules['GB_generation_with_idx']=helper
    try: author=load('_mxeron_mgbod_'+COMMIT,repo/'MGBOD.py')
    finally:
        if previous is None: sys.modules.pop('GB_generation_with_idx',None)
        else: sys.modules['GB_generation_with_idx']=previous
    return author
