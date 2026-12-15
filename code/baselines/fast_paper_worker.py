"""Grouped author evaluations: reuse geometry/pretraining; preserve paper grids."""
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback
import numpy as np
import paper_author_worker as base
from paper_source_loader import ROOT,source_root

CACHE={}
CURRENT={}
ORIGINAL_LOAD=base.load_file
ZERO_FIX=False

def rng_state():
    state=[random.getstate(),np.random.get_state()]
    if 'torch' in sys.modules:
        import torch
        state += [torch.get_rng_state(),torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None]
    return state

def restore_rng(state):
    random.setstate(state[0]);np.random.set_state(state[1])
    if len(state)>2:
        import torch
        torch.set_rng_state(state[2])
        if state[3] is not None:torch.cuda.set_rng_state_all(state[3])

def memo_geometry(fn,key_prefix):
    def wrapped(*args,**kwargs):
        # Each worker handles exactly one matrix/method/seed. L is the only
        # geometry-varying setting for GBRAD and is included explicitly.
        key=(key_prefix,repr(args[1:]),repr(sorted(kwargs.items())))
        if key not in CACHE:
            value=fn(*args,**kwargs)
            CACHE[key]=(copy.deepcopy(value),rng_state())
        value,state=CACHE[key];restore_rng(state)
        return copy.deepcopy(value)  # GBMOD modifies the original center view.
    return wrapped

def gbdo_scores(balls,mapping,similarity,k):
    """Evaluate once per ball instead of repeating identical work per sample."""
    n=len(balls)
    key=('gbdo_order',)
    if key not in CACHE:CACHE[key]=np.argsort(-similarity,axis=1)
    order=CACHE[key]
    threshold=similarity[np.arange(n),order[:,k]]
    mask=similarity>=threshold[:,None]
    counts=mask.sum(axis=1)
    denominator=np.where(mask,similarity,0.).sum(axis=1)
    density=np.empty(n,dtype=np.float64)
    for i in range(n):
        ids=order[i,:counts[i]]
        # cumsum preserves the author's sequential accumulation order.
        density[i]=np.cumsum(np.minimum(threshold[ids],similarity[i,ids]))[-1]/denominator[i]
    ball_score=np.empty(n,dtype=np.float64)
    for i in range(n):
        ids=order[i,:counts[i]]
        ball_score[i]=np.cumsum(density[ids]/density[i])[-1]/denominator[i]
    return ball_score[mapping]

def fast_load(path,name,definitions_only=False,transform=None):
    mod=ORIGINAL_LOAD(path,name,definitions_only,transform)
    if not CURRENT.get('cache',True):return mod
    method=CURRENT['method']
    if method in ('GBMOD','MGBOD','GBDO'):
        for attr in ('getGranularBall','get_GB','GB_Generate'):
            if hasattr(mod,attr):setattr(mod,attr,memo_geometry(getattr(mod,attr),(method,attr)))
    if method=='CAD' and hasattr(mod,'tqdm'):
        class QuietBar:
            def __init__(self,iterable,**kwargs):self.iterable=iterable
            def __iter__(self):return iter(self.iterable)
            def set_description(self,*args,**kwargs):pass
            def set_postfix(self,*args,**kwargs):pass
        mod.tqdm=QuietBar
    if method=='GBDO' and hasattr(mod,'GBDO'):mod.GBDO=gbdo_scores
    if method in ('DeepSAD','DeepSVDD') and hasattr(mod,'AETrainer'):
        original=mod.AETrainer.train
        def train(self,dataset,net):
            p=CURRENT['parameters']
            key=('torch_ae',method,p['rep_dim'],self.lr,self.n_epochs,self.batch_size,self.weight_decay,tuple(self.lr_milestones))
            if key not in CACHE:
                original(self,dataset,net)
                CACHE[key]=(copy.deepcopy(net.state_dict()),rng_state(),net.training)
            state,rng,training=CACHE[key];net.load_state_dict(state);net.train(training);restore_rng(rng)
            return net
        mod.AETrainer.train=train
    return mod

def prepare_mgbod(data,device):
    """Use the original CPU ball partition, then full global FP64 CUDA sums."""
    import torch
    from mgbod_cuda_fast_engine import FastCUDAMGBOD
    from sklearn.preprocessing import MinMaxScaler
    x=data['xtr'];q=data['query'];y=data['semi_y']
    joint=MinMaxScaler().fit_transform(np.r_[x[y==0],q].astype('float64'))
    engine=FastCUDAMGBOD(ROOT/'official',gpu=int(str(device).split(':')[1]) if ':' in str(device) else 0,tile=256,cache_mb=192)
    root=source_root('MGBOD')
    helper=ORIGINAL_LOAD(root/'Code/GB_generation_with_idx.py','GB_generation_with_idx')
    author=ORIGINAL_LOAD(root/'Code/MGBOD.py','fast_mgbod_original')
    balls=author.get_GB(joint)
    engine.n,engine.m=joint.shape;engine.g=len(balls)
    centers=np.array([gb[:,:-1].mean(axis=0) for gb in balls])
    engine.mapping=np.empty(len(joint),dtype=np.int64)
    for i,gb in enumerate(balls):engine.mapping[gb[:,-1].astype(int)]=i
    engine.centers=torch.tensor(centers,dtype=torch.float64,device=engine.device)
    engine.progress=lambda s:print('[MGBOD FP64]',s,flush=True)
    return engine,len(q)

def zero_residual_fix():
    global ZERO_FIX
    if ZERO_FIX:return
    ZERO_FIX=True
    import tensorflow as tf
    # Explicit zero-residual limit; ordinary nonzero division is unchanged.
    if True:
        original_div=tf.div;original_norm=tf.norm
        def safe_div(x,y,*args,**kwargs):
            return original_div(x,tf.where(tf.equal(y,0),tf.ones_like(y),y),*args,**kwargs)
        def safe_norm(x,ord='euclidean',axis=None,keepdims=None,name=None,**kwargs):
            if axis!=1 or ord not in (2,'euclidean'):return original_norm(x,ord=ord,axis=axis,keepdims=keepdims,name=name,**kwargs)
            zero=tf.equal(tf.reduce_sum(tf.square(x),axis=1,keepdims=True),0)
            value=original_norm(x+tf.cast(zero,x.dtype),ord=ord,axis=axis,keepdims=keepdims,name=name,**kwargs)
            mask=zero if keepdims else tf.squeeze(zero,axis=1)
            return tf.where(mask,tf.zeros_like(value),value)
        tf.div=safe_div;tf.norm=safe_norm

def install_keras_cache(method):
    import tensorflow as tf
    from keras.models import Model
    original=Model.fit_generator
    original_config=tf.ConfigProto
    def config(*args,**kwargs):
        kwargs.setdefault('intra_op_parallelism_threads',1)
        kwargs.setdefault('inter_op_parallelism_threads',1)
        return original_config(*args,**kwargs)
    tf.ConfigProto=config
    def fit(model,*args,**kwargs):
        is_ae=method=='FEAWAD' and model.layers[-1].name=='ad2'
        use_cache=(is_ae or method=='PReNet') and CURRENT.get('cache',True)
        if not use_cache:
            if method=='FEAWAD' and not is_ae:
                # Never mistake an AE checkpoint for a scoring-network checkpoint.
                target=Path('best_weights.h5')
                if target.exists():target.unlink()
            history=original(model,*args,**kwargs)
            if method=='FEAWAD' and not is_ae and not Path('best_weights.h5').exists():
                raise FloatingPointError('FEAWAD no finite scoring checkpoint; possible zero-residual division')
            return history
        p=CURRENT['parameters']
        ignored={'a0','lambda_rec','epochs'} if is_ae else {'ensemble_size'}
        # Numeric-equal paper values (e.g. 4 and 4.0) share training.
        settings={k:float(v) if isinstance(v,(int,float)) else v for k,v in p.items() if k not in ignored}
        key=('keras_ae' if is_ae else 'prenet_fit',json.dumps(settings,sort_keys=True))
        generator=args[0]
        outer_rng=generator.gi_frame.f_locals.get('rng')
        if key not in CACHE:
            history=original(model,*args,**kwargs)
            if not Path('best_weights.h5').exists():raise RuntimeError('No finite-loss checkpoint was produced')
            CACHE[key]=(Path('best_weights.h5').read_bytes(),rng_state(),outer_rng.get_state() if outer_rng is not None else None)
            return history
        weights,state,gstate=CACHE[key]
        Path('best_weights.h5').write_bytes(weights)
        model.load_weights('best_weights.h5')
        restore_rng(state)
        if gstate is not None:outer_rng.set_state(gstate)
        return None
    Model.fit_generator=fit

def emit(work,index,item,status,started,**extra):
    elapsed=extra.pop('elapsed_seconds',time.perf_counter()-started)
    row=dict(index=index,candidate=item['candidate'],parameters=item['parameters'],status=status,elapsed_seconds=elapsed,**extra)
    with (work/'results.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--request',required=True);ap.add_argument('--data',required=True);ap.add_argument('--work',required=True)
    a=ap.parse_args();request=json.loads(Path(a.request).read_text(encoding='utf-8'));work=Path(a.work)
    with np.load(a.data,allow_pickle=False) as archive:data={key:archive[key] for key in archive.files}
    method=request['method'];seed=request['seed'];items=request['items'];device=request['device']
    CURRENT.update(method=method,cache=request.get('cache',True));base.load_file=fast_load
    if method in ('REPEN','DevNet','FEAWAD','PReNet'):install_keras_cache(method)
    if method=='MGBOD' and request.get('mgbod_device','cuda')=='cuda':
        started=time.perf_counter()
        try:
            base.seed_all(seed);engine,nquery=prepare_mgbod(data,device)
            values=list(dict.fromkeys(float(i['parameters']['sigma']) for i in items))
            by_sigma={float(i['parameters']['sigma']):(j,i) for j,i in enumerate(items)}
            for sigma,scores in engine.iter_scores(values):
                # Preserve all labels even if two configs are numerically equal.
                for j,item in enumerate(items):
                    if float(item['parameters']['sigma'])!=sigma:continue
                    s=np.asarray(scores[-nquery:],dtype=float)
                    if not np.isfinite(s).all():raise RuntimeError('Nonfinite MGBOD scores')
                    filename='scores_%d.npy'%j;np.save(work/filename,s)
                    emit(work,j,item,'OK',started,score_file=filename,implementation='author_CPU_balls_global_CUDA_FP64',elapsed_seconds=(time.perf_counter()-started)/len(items),wall_allocation='shared_group_amortized')
        except Exception:
            error=traceback.format_exc()
            for j,item in enumerate(items):emit(work,j,item,'ERROR',started,error=error)
        return 0
    for j,item in enumerate(items):
        started=time.perf_counter();p=dict(item['parameters']);CURRENT['parameters']=p
        try:
            if method=='RoSAS':p['alpha']=float(p['alpha'])
            if method in ('REPEN','DevNet','FEAWAD','PReNet'):
                import tensorflow as tf
                from keras import backend as K
                K.clear_session();tf.reset_default_graph()
            numeric_fix=False
            try:
                if method=='IsolationForest':
                    forest_key=('iforest',min(p['max_samples'],int((data['semi_y']==0).sum())),p['n_estimators'],p.get('n_jobs',1))
                    if forest_key not in CACHE:
                        CACHE[forest_key]=np.asarray(base.run(method,p,data,device,seed),dtype=float).reshape(-1)
                    s=CACHE[forest_key].copy()
                else:s=np.asarray(base.run(method,p,data,device,seed),dtype=float).reshape(-1)
                if not np.isfinite(s).all():raise FloatingPointError('Nonfinite scoring result')
            except FloatingPointError:
                if method!='FEAWAD':raise
                zero_residual_fix();numeric_fix=True
                K.clear_session();tf.reset_default_graph()
                s=np.asarray(base.run(method,p,data,device,seed),dtype=float).reshape(-1)
            if len(s)!=len(data['query']) or not np.isfinite(s).all():raise RuntimeError('Invalid author score vector')
            filename='scores_%d.npy'%j;np.save(work/filename,s)
            emit(work,j,item,'OK',started,score_file=filename,implementation='grouped_author_cached',zero_residual_limit=bool(method=='FEAWAD' and ZERO_FIX))
        except base.InvalidCandidate as exc:emit(work,j,item,'INVALID',started,error=str(exc))
        except Exception:emit(work,j,item,'ERROR',started,error=traceback.format_exc())
        finally:
            if 'torch' in sys.modules:
                import gc,torch
                gc.collect();torch.cuda.empty_cache()
    return 0

if __name__=='__main__':sys.exit(main())
