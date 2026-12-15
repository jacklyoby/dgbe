"""Method-dedicated resident actor, compatible with the original TF1 Python 3.7."""
import argparse
import contextlib
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import fast_paper_worker as worker
from pipeline_cache import DiskCache


def done(work,stats):
    path=work/'done.tmp';path.write_text(json.dumps(stats),encoding='utf-8');path.replace(work/'done.json')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--inbox',required=True)
    inbox=Path(parser.parse_args().inbox)
    from repaired_hooks import install
    install()
    original_install=worker.install_keras_cache
    installed=set()
    def install(method):
        if method not in installed:original_install(method);installed.add(method)
    worker.install_keras_cache=install
    original_prepare=worker.prepare_mgbod
    def prepare(data,device):
        key=('mgbod_author_partition_v1',)
        if key not in worker.CACHE:
            engine,nquery=original_prepare(data,device)
            worker.CACHE[key]=(engine.n,engine.m,engine.g,engine.mapping,engine.centers.cpu().numpy(),nquery)
            return engine,nquery
        import torch
        from mgbod_cuda_fast_engine import FastCUDAMGBOD
        from paper_source_loader import ROOT
        n,m,g,mapping,centers,nquery=worker.CACHE[key]
        engine=FastCUDAMGBOD(ROOT/'official',gpu=int(str(device).split(':')[1]) if ':' in str(device) else 0,tile=256,cache_mb=192)
        engine.n,engine.m,engine.g,engine.mapping=n,m,g,mapping
        engine.centers=torch.tensor(centers,dtype=torch.float64,device=engine.device)
        return engine,nquery
    worker.prepare_mgbod=prepare
    tf_original=None
    while True:
        if (inbox/'stop').exists():break
        command=inbox/'job.json'
        if not command.exists():time.sleep(.05);continue
        job=json.loads(command.read_text(encoding='utf-8'));command.unlink()
        work=Path(job['work']);work.mkdir(parents=True,exist_ok=True)
        try:
            for name in ('best_weights.h5','ae_weights.h5'):
                if Path(name).exists():Path(name).unlink()
            # Previous FEAWAD numerical fallback must never leak into a new job.
            if worker.ZERO_FIX and tf_original:
                import tensorflow as tf
                tf.div,tf.norm=tf_original;worker.ZERO_FIX=False
            namespace=hashlib.sha256((job['fingerprint']+'|'+job['data_sha256']+'|'+str(job['seed'])+'|'+job['method']+'|'+job['device']+'|'+job['mgbod_device']+'|'+job.get('phase','')).encode()).hexdigest()
            worker.CACHE=DiskCache(job['cache_root'],namespace)
            worker.CURRENT.clear()
            if job['method'] in ('REPEN','DevNet','FEAWAD','PReNet') and tf_original is None:
                import tensorflow as tf
                tf_original=(tf.div,tf.norm)
            sys.argv=['fast_paper_worker.py','--request',job['request'],'--data',job['data'],'--work',str(work)]
            log=Path(job['log']);log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('a',encoding='utf-8') as stream,contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
                worker.main()
            stats=dict(pid=os.getpid(),cache_hits=worker.CACHE.hits,cache_writes=worker.CACHE.misses)
            worker.CACHE={};gc.collect()
            if 'torch' in sys.modules:
                import torch
                if torch.cuda.is_initialized():torch.cuda.empty_cache()
            done(work,stats)
        except BaseException:
            done(work,dict(pid=os.getpid(),error=traceback.format_exc()))
    return 0


if __name__=='__main__':sys.exit(main())
