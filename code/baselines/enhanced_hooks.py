"""Explicit v3 adaptations; pinned author files remain unchanged."""
import ast
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import paper_author_worker as base
from paper_source_loader import source_root


def reduce_features(x,v,q):
    if x.shape[1]<=256:return x,v,q,dict(method='none',dimensions=x.shape[1])
    from sklearn.decomposition import PCA
    n=min(256,x.shape[0],x.shape[1])
    model=PCA(n_components=n,svd_solver='randomized',random_state=42)
    train=model.fit_transform(x)
    return train,model.transform(v),model.transform(q),dict(method='PCA',dimensions=n,original_dimensions=x.shape[1],fit='training_only',random_state=42)


def member(parameters,args):
    import torch
    torch.set_num_threads(4)
    mod=base.wsad_module(source_root('WSAD-DT'),parameters)
    return mod.train_and_append_model(*args)


class Result:
    def __init__(self,future):self.future=future
    def get(self):return self.future.result()


class Pool:
    def __init__(self,parameters,processes):
        self.parameters=parameters
        self.pool=ProcessPoolExecutor(max_workers=min(2,processes),mp_context=mp.get_context('spawn'))
    def __enter__(self):return self
    def __exit__(self,*args):self.pool.shutdown(wait=True)
    def apply_async(self,fn,args):return Result(self.pool.submit(member,self.parameters,args))


def install():
    original=base.wsad_module
    def wsad(root,parameters):
        mod=original(root,parameters)
        class Multiprocessing:
            @staticmethod
            def set_start_method(*args,**kwargs):pass
            @staticmethod
            def Pool(processes):return Pool(parameters,processes)
        mod.mp=Multiprocessing
        train=mod.train
        mod.train=lambda n,x,y,s,parallel=False:train(n,x,y,s,parallel=True)
        return mod
    base.wsad_module=wsad
    original_visit=base.Parameterize.visit_Assign
    def visit(self,node):
        result=original_visit(self,node)
        if self.method=='CAD' and isinstance(result,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='loss1' for t in result.targets) and isinstance(result.value,ast.Call) and isinstance(result.value.func,ast.Name) and result.value.func.id=='criterion2':
            # The author loss is an empty mean when there are no true/pseudo
            # anomalies. Skip this undefined training batch, without resampling.
            return [result,ast.parse('if not loss1.requires_grad:\n    continue').body[0]]
        return result
    base.Parameterize.visit_Assign=visit
