"""Hash-checked upstream loading; demo I/O is excluded, functions are retained."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types

ROOT=Path(__file__).resolve().parent
SOURCES=ROOT/'official'/'paper_sources'
ALIASES={'DeepSVDD':'DeepSVDD-PyTorch','GBMOD':'GBMOD-author'}

def source_root(method):
    folder=SOURCES/ALIASES.get(method,method)
    manifest=json.loads((folder/'provenance.json').read_text(encoding='utf-8-sig'))
    for item in manifest['files']:
        p=folder/item['path']
        if hashlib.sha256(p.read_bytes()).hexdigest().lower()!=item['sha256'].lower():
            raise RuntimeError('Upstream source changed: '+str(p))
    return folder

def load_file(path,name,definitions_only=False,transform=None):
    path=Path(path)
    sys.path.insert(0,str(path.parent))
    mod=types.ModuleType(name);mod.__file__=str(path);mod.__package__=name.rpartition('.')[0]
    sys.modules[name]=mod
    if not definitions_only:
        spec=importlib.util.spec_from_file_location(name,str(path))
        spec.loader.exec_module(mod)
        return mod
    tree=ast.parse(path.read_text(encoding='utf-8-sig'),filename=str(path))
    tree.body=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef,ast.ClassDef))]
    if transform: tree=transform.visit(tree)
    exec(compile(ast.fix_missing_locations(tree),str(path),'exec'),mod.__dict__)
    return mod
