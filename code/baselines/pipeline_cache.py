"""Private, checksummed local computation cache; never load third-party cache files."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import time


class DiskCache:
    def __init__(self, root, namespace):
        self.root=Path(root)/namespace
        self.root.mkdir(parents=True,exist_ok=True)
        self.memory={};self.hits=0;self.misses=0

    def paths(self,key):
        tag=hashlib.sha256(pickle.dumps(key,protocol=4)).hexdigest()
        return self.root/(tag+'.bin'),self.root/(tag+'.json')

    def __contains__(self,key):
        if key in self.memory: return True
        path,meta=self.paths(key)
        try:
            expected=json.loads(meta.read_text(encoding='utf-8'))
            raw=path.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=expected['sha256']:return False
            self.memory[key]=pickle.loads(raw)
            os.utime(meta,None)
            self.hits+=1
            return True
        except (OSError,ValueError,EOFError,pickle.UnpicklingError):return False

    def __getitem__(self,key):
        if key not in self.memory and key not in self:raise KeyError(key)
        return self.memory[key]

    def __setitem__(self,key,value):
        # AE state dictionaries must not pin device memory or deserialize CUDA contexts.
        def cpu(obj):
            if type(obj).__module__.startswith('torch') and hasattr(obj,'detach'):return obj.detach().cpu()
            if isinstance(obj,dict):return type(obj)((k,cpu(v)) for k,v in obj.items())
            if isinstance(obj,tuple):return tuple(cpu(v) for v in obj)
            if isinstance(obj,list):return [cpu(v) for v in obj]
            return obj
        value=cpu(value);self.memory[key]=value;self.misses+=1
        raw=pickle.dumps(value,protocol=4);path,meta=self.paths(key)
        tmp=path.with_suffix('.tmp');tmp.write_bytes(raw);os.replace(str(tmp),str(path))
        tmp=meta.with_suffix('.tmp');tmp.write_text(json.dumps({'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw),'created':time.time()}),encoding='utf-8');os.replace(str(tmp),str(meta))


def trim_cache(root, limit_bytes):
    """Single controller calls this between jobs; interrupted entries are safe misses."""
    entries=[];total=0
    for meta in Path(root).glob('*/*.json'):
        path=meta.with_suffix('.bin')
        try:
            size=path.stat().st_size;total+=size;entries.append((meta.stat().st_mtime,path,meta,size))
        except OSError:continue
    for _,path,meta,size in sorted(entries):
        if total<=limit_bytes:break
        try:meta.unlink();path.unlink();total-=size
        except OSError:pass
