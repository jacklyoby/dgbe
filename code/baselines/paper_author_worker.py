"""Isolated upstream worker. Supports Python 3.7 for original TF1/Keras methods.

NPZ contains train features/weak labels, validation for RoSAS, and query features.
No query/test labels cross this process boundary.
"""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import random
import sys
import numpy as np
from paper_source_loader import source_root,load_file

def seed_all(seed):
    random.seed(seed);np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        torch.set_num_threads(4)
    except ImportError: pass

class Parameterize(ast.NodeTransformer):
    def __init__(self,method): self.method=method;self.func=[]
    def visit_FunctionDef(self,node):
        node.decorator_list=[d for d in node.decorator_list if not (isinstance(d,ast.Attribute) and isinstance(d.value,ast.Name) and d.value.id=='mem')]
        self.func.append(node.name)
        node=self.generic_visit(node)
        if self.method=='CAD' and node.name=='train':
            # Preserve upstream training-loss checkpoint selection, return raw best scores.
            node.body.insert(0,ast.parse('best_scores = None').body[0])
            for child in ast.walk(node):
                if isinstance(child,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='best_loss' for t in child.targets):
                    if isinstance(child.value,ast.Name) and child.value.id=='mean_loss':
                        child.value=ast.parse('(score.copy(), mean_loss)[1]',mode='eval').body
            class Capture(ast.NodeTransformer):
                def visit_Assign(self,n):
                    if any(isinstance(t,ast.Name) and t.id=='best_roc' for t in n.targets) and isinstance(n.value,ast.Name):
                        return [ast.parse('best_scores = score.copy()').body[0],n]
                    return n
                def visit_Return(self,n):
                    return ast.parse("if best_scores is None:\n    raise RuntimeError('CAD did not reach a valid second-stage checkpoint')\nreturn best_scores").body
            node=Capture().visit(node)
        self.func.pop();return node
    def visit_Assign(self,node):
        node=self.generic_visit(node)
        names=[t.id for t in node.targets if isinstance(t,ast.Name)]
        if self.method=='CAD' and self.func and self.func[-1]=='train' and any(n in names for n in ('test_roc','test_prn')):
            node.value=ast.Constant(value=0.)
        if self.method=='WSAD-DT' and self.func and self.func[-1]=='evaluate_ensemble' and 'alpha' in names:
            node.value=ast.parse("P['nu']",mode='eval').body
        if self.method=='FEAWAD' and 'confidence_margin' in names:
            node.value=ast.parse("P['a0']",mode='eval').body
        return node
    def visit_BinOp(self,node):
        node=self.generic_visit(node)
        if self.method=='FEAWAD' and isinstance(node.op,ast.Add) and isinstance(node.right,ast.Name) and node.right.id in ('sub_nor','outlier_sub_loss'):
            node.right=ast.BinOp(left=ast.parse("P['lambda_rec']",mode='eval').body,op=ast.Mult(),right=node.right)
        if self.method=='CAD' and isinstance(node.op,ast.Mult) and isinstance(node.left,ast.Constant) and node.left.value==.3:
            node.left=ast.parse("P['lambda_pseudo']",mode='eval').body
        if self.method=='CAD' and isinstance(node.op,ast.Mult) and isinstance(node.left,ast.Constant) and node.left.value==3 and isinstance(node.right,ast.Name) and node.right.id=='d':
            node.left=ast.parse("P['alpha']",mode='eval').body
        return node
    def visit_Call(self,node):
        node=self.generic_visit(node)
        if self.method=='WSAD-DT' and self.func and self.func[-1]=='mm' and isinstance(node.func,ast.Name) and node.func.id=='gaussian_kernel':
            key='sigma_div_U' if isinstance(node.args[0],ast.Name) and node.args[0].id=='latents_a' else 'sigma_div_A'
            node.args[2]=ast.parse("P[%r]"%key,mode='eval').body
        if self.method=='WSAD-DT' and self.func and self.func[-1]=='f' and isinstance(node.func,ast.Name) and node.func.id=='range' and len(node.args)==1 and isinstance(node.args[0],ast.Constant) and node.args[0].value==100:
            node.args[0]=ast.parse("P.get('epochs',100)",mode='eval').body
        return node

def granular(method,p,x,u,q,seed):
    from sklearn.preprocessing import MinMaxScaler
    joint=MinMaxScaler().fit_transform(np.concatenate((x[u==0],q),axis=0).astype('float64'))
    root=source_root(method)
    if method=='GBMOD':
        gb=load_file(root/'Code/GB.py','GB')
        mod=load_file(root/'Code/GBMOD.py','up_gbmod',True)
        centers,balls,_=gb.getGranularBall(joint)
        if not 2 <= p['k'] <= len(centers): raise InvalidCandidate('GBMOD k exceeds number of balls')
        detector=mod.MS(centers,joint,[b[:,-1] for b in balls],p['k'])
        detector.iteration_number=3
        scores=detector.GBMOD()
    elif method=='GBRAD':
        load_file(root/'Code/GettingGranularBalls.py','GettingGranularBalls')
        mod=load_file(root/'Code/GBRAD.py','up_gbrad')
        scores=mod.GBRAD(joint,p['L'],p['d'])
    elif method=='MGBOD':
        load_file(root/'Code/GB_generation_with_idx.py','GB_generation_with_idx')
        mod=load_file(root/'Code/MGBOD.py','up_mgbod')
        scores=mod.MGBOD(joint,p['sigma'])
    else:
        # Memory pre-check: GB_Generate allocates an (n_gb x n_gb) float64 similarity matrix.
        # For very large datasets, n_gb can be O(N), making this OOM. Estimate conservatively
        # using 35% compression ratio (empirical: AircraftSensorAnomalies gives 53012/173935=0.30).
        _n_joint = int((u==0).sum()) + len(q)
        _est_gb  = int(_n_joint * 0.35)
        _est_mem = _est_gb * _est_gb * 8 / 1e9  # float64 bytes -> GiB
        _MEM_LIMIT_GIB = 8.0  # skip if estimated matrix > 8 GiB
        if _est_mem > _MEM_LIMIT_GIB:
            raise InvalidCandidate(
                f'GBDO GB_Generate similarity matrix estimated {_est_mem:.1f} GiB '
                f'(n_joint={_n_joint}, est_balls\u2248{_est_gb}) exceeds {_MEM_LIMIT_GIB} GiB limit'
            )
        load_file(root/'Code/GB_generation.py','GB_generation')
        mod=load_file(root/'Code/GBDO.py','up_gbdo')
        balls,mapping,sim=mod.GB_Generate(joint)
        if not 1 <= p['k'] < len(balls): raise InvalidCandidate('GBDO k must be < number of balls (upstream zero-based index)')
        scores=mod.GBDO(balls,mapping,sim,p['k'])
    return np.asarray(scores)[-len(q):]

class InvalidCandidate(ValueError): pass

def wsad_module(root,p):
    mod=load_file(root/'wsad_dt/_reference.py','up_wsaddt',True,Parameterize('WSAD-DT'));mod.P=p
    replacement=ast.parse('''
def light_trail(self, dist_sq):
    return torch.exp(-dist_sq/P['sigma_A'])
def lightt_tail_n(self, dist_sq):
    return torch.exp(-dist_sq/P['sigma_U'])
def heavy_trail(self, dist_sq):
    return (1+dist_sq/P['nu'])**(-(P['nu']+1)/2)
''')
    ns={};exec(compile(replacement,'<WSAD-DT bandwidth exposure>','exec'),mod.__dict__,ns)
    for name,fn in ns.items(): setattr(mod.TDistributionLoss,name,fn)
    return mod

def torch_models(method,p,x,y,v,vy,q,device,seed):
    import torch
    root=source_root(method)
    if method=='RoSAS':
        Path('checkpoints').mkdir(exist_ok=True)
        load_file(root/'utils.py','utils')
        mod=load_file(root/'RoSAS.py','up_rosas')
        # np.Inf removed in NumPy2; restore alias only, no algorithm change.
        if not hasattr(np,'Inf'): np.Inf=np.inf
        model=mod.RoSAS(device=device,seed=seed,**p)
        model.fit(x,y,v,vy)
        return model.predict(q)
    if method=='WSAD-DT':
        mod=wsad_module(root,p)
        models,centers=mod.train(p['n_ensemble'],x,y,seed,parallel=False)
        loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.tensor(q,dtype=torch.float32),torch.zeros(len(q),dtype=torch.long)),batch_size=64,shuffle=False)
        return mod.evaluate_ensemble(models,centers,loader,'cpu')
    if method=='CAD':
        mod=load_file(root/'CAD-main.py','up_cad',True,Parameterize(method));mod.P=p;mod.device=device
        from types import SimpleNamespace
        ds=mod.ODDataset
        known=np.flatnonzero(y==1)
        normal,npseudo=mod.normal_sample_denoising(x,y)
        # Known anomalies must not also occupy presumed-normal training slots.
        # Upstream allows overlap; retain upstream index sets verbatim.
        weak=np.full(len(x),2,dtype=int);weak[normal]=0;weak[known]=1
        dim=max(4,min(32,int(x.shape[1]/4)))
        config=SimpleNamespace(dimention=x.shape[1],hidden_layer=dim,n_channels=max(1,int(p['beta_channels']*dim)),n_epochs=p.get('epochs',60 if len(x)+len(q)<50000 else 30),n_pseudos=int(npseudo),batch_size=p['batch_size'],learning_rate=p['lr'],max_anomaly=len(known),min_anomaly=int(.5*len(known)),early_stop=40)
        dset=ds(weak)
        dl=torch.utils.data.DataLoader
        sub=torch.utils.data.Subset
        nl=dl(sub(dset,normal),batch_size=p['batch_size'],shuffle=True)
        al=dl(sub(dset,known),batch_size=len(known),shuffle=True)
        # Dummy inference labels: original metrics/diagnostics cannot access ground truth.
        joint=np.r_[x,q];dummy=np.zeros(len(joint),dtype=int)
        tl=dl(ds(dummy),batch_size=p['batch_size']*10,shuffle=False)
        return mod.train(config,al,nl,tl,len(x),x,weak,joint,dummy,normal,known)
    # Original trainers are loaded without importing optional torchvision image datasets.
    src=root/'src';sys.path.insert(0,str(src))
    pkg=type(sys)('base');pkg.__path__=[str(src/'base')];sys.modules['base']=pkg
    class Data:
        def loaders(self,batch_size,**kwargs):
            from torch.utils.data import TensorDataset,DataLoader
            xx=torch.tensor(x,dtype=torch.float32);yy=torch.tensor(y)
            idx=torch.arange(len(x))
            if method=='DeepSAD':
                semi=torch.where(yy==1,-torch.ones_like(yy),torch.zeros_like(yy))
                train=TensorDataset(xx,yy,semi,idx)
            else: train=TensorDataset(xx,yy,idx)
            # Drop last only when BN would see a singleton (network adaptation).
            return DataLoader(train,batch_size=batch_size,shuffle=True,drop_last=(len(x)%batch_size==1)),None
    if method=='DeepSAD':
        netmod=load_file(src/'networks/mlp.py','up_mlp')
        ae=netmod.MLP_Autoencoder(x.shape[1],h_dims=[128,64],rep_dim=p['rep_dim'],bias=False)
        net=ae.encoder
        trainer=load_file(src/'optim/DeepSAD_trainer.py','up_sad_trainer')
        aemod=load_file(src/'optim/ae_trainer.py','up_ae_trainer')
        aemod.AETrainer(lr=p['lr'],n_epochs=p['pretrain_epochs'],batch_size=p['batch_size'],weight_decay=p['weight_decay'],device=device).train(Data(),ae)
        tr=trainer.DeepSADTrainer(c=None,eta=p['eta'],lr=p['lr'],n_epochs=p['epochs'],batch_size=p['batch_size'],weight_decay=p['weight_decay'],device=device)
    else:
        # Explicit numeric-feature architecture adapter; objective and trainer remain upstream.
        from torch import nn
        class Encoder(nn.Module):
            def __init__(self):
                super().__init__();self.rep_dim=p['rep_dim']
                self.layers=nn.Sequential(nn.Linear(x.shape[1],128,bias=False),nn.BatchNorm1d(128,affine=False),nn.LeakyReLU(.1),nn.Linear(128,p['rep_dim'],bias=False))
            def forward(self,z): return self.layers(z)
        class AE(nn.Module):
            def __init__(self):
                super().__init__();self.encoder=Encoder();self.decoder=nn.Sequential(nn.Linear(p['rep_dim'],128,bias=False),nn.LeakyReLU(.1),nn.Linear(128,x.shape[1],bias=False),nn.Sigmoid())
            def forward(self,z):return self.decoder(self.encoder(z))
        ae=AE();net=ae.encoder
        aemod=load_file(src/'optim/ae_trainer.py','up_ae_trainer')
        aemod.AETrainer(lr=p['lr'],n_epochs=p['pretrain_epochs'],lr_milestones=tuple(p['ae_lr_milestones']),batch_size=p['batch_size'],weight_decay=p['weight_decay'],device=device).train(Data(),ae)
        trainer=load_file(src/'optim/deepSVDD_trainer.py','up_svdd_trainer')
        tr=trainer.DeepSVDDTrainer(p['objective'],0.,None,p['nu'],lr=p['lr'],n_epochs=p['epochs'],lr_milestones=tuple(p['lr_milestones']),batch_size=p['batch_size'],weight_decay=p['weight_decay'],device=device)
    tr.train(Data(),net);net.eval();scores=[]
    with torch.no_grad():
        for start in range(0,len(q),1024):
            z=net(torch.tensor(q[start:start+1024],dtype=torch.float32,device=device))
            s=((z-tr.c)**2).sum(dim=1)
            if method=='DeepSVDD' and p['objective']=='soft-boundary':s=s-tr.R**2
            scores.extend(s.cpu().numpy())
    return scores

def keras_models(method,p,x,y,q,seed):
    import tensorflow as tf
    from keras import backend as K
    from keras.callbacks import ModelCheckpoint
    if not hasattr(tf,'Session'):raise RuntimeError('Use TF1.15 / Keras2.3.1 isolated environment via runtime_paths.json')
    tf.set_random_seed(seed)
    conf=tf.ConfigProto();conf.gpu_options.allow_growth=True
    K.set_session(tf.Session(config=conf))
    root=source_root(method)
    files={'DevNet':'devnet.py','FEAWAD':'FEAWAD.py','PReNet':'prenet.py','REPEN':'rankod.py'}
    # API relocation only; remove disk-cache decorators from unused I/O helpers.
    import joblib
    sys.modules['sklearn.externals.joblib']=joblib
    helpers={'DevNet':['utils.py'],'FEAWAD':['toolsdev.py'],'PReNet':['utils_new.py','data_interpolation.py'],'REPEN':['utilities.py']}
    for helper in helpers[method]:
        load_file(root/helper,Path(helper).stem,True,Parameterize(method))
    mod=load_file(root/files[method],'up_'+method.lower(),True,Parameterize(method))
    mod.P=p;mod.MAX_INT=np.iinfo(np.int32).max;mod.MAX_FLOAT=np.finfo(np.float32).max;mod.data_format=0
    rng=np.random.RandomState(seed);a=np.flatnonzero(y==1);u=np.flatnonzero(y==0)
    batch=p['batch_size'];weights='best_weights.h5'
    checkpoint=ModelCheckpoint(weights,monitor='loss',save_best_only=True,save_weights_only=True,verbose=0)
    if method=='DevNet':
        model=mod.deviation_network((x.shape[1],),p['network_depth'])
        gen=mod.batch_generator_sup(x,a,u,batch,p['steps_per_epoch'],rng)
    elif method=='FEAWAD':
        ae=mod.auto_encoder((x.shape[1],))
        ae.fit_generator(mod.auto_encoder_batch_generator_sup(x,u,batch,p['steps_per_epoch'],rng),steps_per_epoch=p['steps_per_epoch'],epochs=p['pretrain_epochs'],callbacks=[checkpoint],verbose=0)
        ae.load_weights(weights);ae.save_weights('ae_weights.h5')
        model=mod.deviation_network((x.shape[1],),4,'ae_weights.h5',0)
        gen=mod.batch_generator_sup(x,a,u,batch,p['steps_per_epoch'],rng)
        checkpoint=ModelCheckpoint(weights,monitor='loss',save_best_only=True,save_weights_only=True,verbose=0)
    elif method=='PReNet':
        if len(a)<2 or len(u)<4:raise InvalidCandidate('Original PReNet needs at least two labeled anomalies and four unlabeled samples; no fabricated points.')
        # Upstream UU pairing samples batch_size unlabeled objects without replacement.
        # Preserve algorithm with largest legal multiple-of-four batch for tiny datasets.
        batch=min(batch,(len(u)//4)*4)
        mod.uu=0;mod.au=p['m'];mod.aa=2*p['m'];mod.h_lambda=p['h_lambda'];mod.ensemble_size=p['ensemble_size']
        model=mod.reg_network((x.shape[1],))
        gen=mod.pair_generator(x,a,u,y,batch,p['steps_per_epoch'],rng)
    else:
        # Author unsupervised REPEN; training-only LeSiNN scores determine triplets.
        if len(x)<8:raise InvalidCandidate('Author LeSiNN requires at least 8 training samples')
        model,representation=mod.tripletModel(x.shape[1],p['embedding_size'])
        model.compile(optimizer='adadelta',loss=None)
        initial=mod.lesinn(x)
        model.fit_generator(mod.batch_generator(x,y,batch,max(1,int(math.ceil(len(x)/batch))),initial,rng),steps_per_epoch=max(1,int(math.ceil(len(x)/batch))),epochs=p['epochs'],callbacks=[checkpoint],verbose=0)
        model.load_weights(weights)
        # Author final LeSiNN is transductive; representations are trained on train only.
        return mod.lesinn(representation.predict(np.r_[x,q]))[-len(q):]
    model.fit_generator(gen,steps_per_epoch=p['steps_per_epoch'],epochs=p['epochs'],callbacks=[checkpoint],verbose=0)
    model.load_weights(weights)
    if method=='PReNet':return mod.load_model_weight_predict(weights,(x.shape[1],),2,q,x[u],x[a])
    return model.predict(q)

def run(method,p,data,device,seed):
    x=data['xtr'];y=data['semi_y'];q=data['query']
    seed_all(seed)
    if method in ('GBMOD','GBRAD','MGBOD','GBDO'):return granular(method,p,x,y,q,seed)
    if method in ('REPEN','DevNet','FEAWAD','PReNet'):return keras_models(method,p,x,y,q,seed)
    if method=='IsolationForest':
        from sklearn.ensemble import IsolationForest
        p=dict(p);p['max_samples']=min(p['max_samples'],int((y==0).sum()))
        model=IsolationForest(random_state=seed,**p).fit(x[y==0])
        return -model.score_samples(q)
    if method=='ECOD':
        root=source_root(method)
        mod=load_file(root/'pyod/models/ecod.py','pyod.models.ecod_author_pinned')
        model=mod.ECOD(**p).fit(x[y==0]);return model.decision_function(q)
    if method=='DeepSVDD':x=x[y==0];y=y[y==0]
    return torch_models(method,p,x,y,data['xv'],data['yv'],q,device,seed)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--request',required=True);ap.add_argument('--data',required=True);ap.add_argument('--output',required=True)
    args=ap.parse_args();r=json.loads(Path(args.request).read_text(encoding='utf-8'))
    try:
        scores=np.asarray(run(r['method'],r['parameters'],np.load(args.data,allow_pickle=False),r['device'],r['seed']),dtype=float).reshape(-1)
        if not np.isfinite(scores).all():raise RuntimeError('Nonfinite author scores; no score replacement permitted')
        np.save(args.output,scores)
    except InvalidCandidate as exc:
        print('INVALID_CANDIDATE: '+str(exc),flush=True);return 3
    return 0

if __name__=='__main__':sys.exit(main())
