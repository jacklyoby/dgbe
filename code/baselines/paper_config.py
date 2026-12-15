"""Paper-specific settings; independent of DGBE-Lite hyperparameters."""
from copy import deepcopy
from itertools import product
import json
from pathlib import Path

SPECS = {
 'IsolationForest': dict(defaults=dict(n_estimators=100, max_samples=256, n_jobs=1), sweep={'max_samples':[2**i for i in range(1,16)]}, section='5.2 Efficiency Analysis', note='sklearn implementation, not falsely labeled author code; t=100; psi is capped at training N.'),
 'ECOD': dict(defaults=dict(n_jobs=1), sweep={}, section='Parameter-free', note='contamination controls threshold only; AUROC/AP do not tune it.'),
 'GBMOD': dict(defaults=dict(k=3), sweep={'k':list(range(2,61))}, section='Table 2 The details of algorithms', note='l=3 in author MS; mean only; BELLoney URL is datasets, code is cstzsthl/GBMOD. k <= number of balls.'),
 'GBRAD': dict(defaults=dict(L=8,d=0.1), sweep={'L':list(range(3,41))}, section='4.5 Parameter sensitivity analysis', note='d=0.1 per paper; L=8 is author demo starting point, not claimed optimal; use validation sweep.'),
 'MGBOD': dict(defaults=dict(sigma=0.6), sweep={'sigma':[round(i*.05,2) for i in range(21)]}, section='5.3 Hyperparameter sensitivity analysis / Fig.4', note='sigma=.6 is author demo, not claimed optimal; all 21 values available.'),
 'GBDO': dict(defaults=dict(k=3), sweep={'k':list(range(1,101))}, section='A. Experimental Setup', note='No num fine-splitting in GB_Generate. Author uses zero-based fuzzy_idxs[:,k], so k==n_balls is invalid and excluded with logged reason.'),
 'REPEN': dict(defaults=dict(embedding_size=20,epochs=30,batch_size=256), sweep={'embedding_size':[1,10,20,30,40,50,60,70,80,90,100]}, section='6.6 Sensitivity Test w.r.t. the Representation Dimension', note='Author Keras, Adadelta, triplet margin1000, LeSiNN50x8; original unsupervised REPEN, no DeepOD substitute.'),
 'DevNet': dict(defaults=dict(network_depth=2,epochs=50,batch_size=512,steps_per_epoch=20), sweep={}, section='5.3 Parameter Settings', note='Author Keras RMSprop, 20-unit hidden layer, L2=.01, margin5, reference5000.'),
 'FEAWAD': dict(defaults=dict(a0=5.,lambda_rec=1.,epochs=30,pretrain_epochs=100,batch_size=512,steps_per_epoch=20), sweep={'a0':[.1,1,3,4,5,6,7,10,20],'lambda_rec':[.1,.5,1,5,10]}, section='IV-E.3 Effect of Hyper-parameters on Objective Function', note='Author FEAWAD.py; expose hardcoded margin and reconstruction coefficient without replacing architecture.'),
 'PReNet': dict(defaults=dict(m=4.,ensemble_size=30,h_lambda=.01,epochs=50,batch_size=512,steps_per_epoch=20), sweep={'m':[.25,.5,1,2,4,8],'ensemble_size':[1,10,20,30,40,50],'h_lambda':[.001,.005,.01,.05,.1]}, section='5.6 Sensitivity test / Fig.5', note='Ordinal labels(0,m,2m); E is support pairs, not independent trained models; Keras RMSprop.'),
 'DeepSVDD': dict(defaults=dict(objective='one-class',nu=.1,epochs=250,pretrain_epochs=350,lr=.0001,lr_milestones=[150],ae_lr_milestones=[250],batch_size=128,weight_decay=1e-6,rep_dim=32), sweep={'nu':[.01,.1]}, section='4.1 Deep Baselines and Deep SVDD', note='User approved same-author PyTorch. Tabular MLP adaptation is declared; original paper image CNN not literally applied to feature vectors. nu sweep uses soft-boundary, author PyTorch updates radius per minibatch (differs paper every5epochs).'),
 'DeepSAD': dict(defaults=dict(eta=1.,rep_dim=32,epochs=50,pretrain_epochs=100,lr=.001,batch_size=128,weight_decay=1e-6), sweep={'eta':[.01,.1,1,10,100],'rep_dim':[16,32,64,128,256,512]}, section='4.3 SENSITIVITY ANALYSIS', note='Author trainer and MLP; eta and representation dimensionality, no Lite override.'),
 'RoSAS': dict(defaults=dict(alpha=.5,k=2,margin=1.,n_emb=128,epochs=200,batch_size=32,nbatch_per_epoch=16,lr=.005), sweep={'alpha':[.1,.2,.5,1,2],'margin':[.1,.5,1,2,5],'k':[2,4,6,8,10,12],'n_emb':[16,32,64,128,256]}, section='5.7 Sensitivity Test / Fig.6', note='Four paper recommended values alpha=.5,k=2,e=1,H=128; network/loss from xuhongzuo/rosas.'),
 'CAD': dict(defaults=dict(lambda_pseudo=.3,alpha=3.,beta_channels=3.,batch_size=128,lr=.001), sweep={'lambda_pseudo':[round(.1*i,1) for i in range(1,11)],'beta_channels':[1,.5+1,2,2.5,3,3.5,4,4.5,5],'alpha':[.5*i for i in range(9)]}, section='4.5 Parameter Analysis / Figs.3-4', note='Author Model+NCELoss2+train, channel count=beta*dh; source rounds dh to {4,8,16,32}, paper writes clamp(di/4,4,32); adapter uses paper integer clamp explicitly.'),
 'WSAD-DT': dict(defaults=dict(sigma_U=.5,sigma_A=1.,nu=.2,sigma_div_U=.5,sigma_div_A=1.,n_ensemble=5), sweep={'sigma_U':[.1,.25,.5,.75],'sigma_A':[.25,.5,.75,1.],'nu':[.2,.5,.75,1.],'sigma_div':[.1,.5,1.,2.]}, section='Appendix O. Parameter Sensitivity', note='Light tail exp(-dist_sq/sigma_class), preserving reference bandwidth convention; diversity Gaussian exp(-dist_sq/(2*sigma_div_class**2)); paper recommended diversity_U=.5 replaces source hardcoded .1. OAT diversity sweep changes both class bandwidths. CPU reference execution retained.'),
}

_settings=Path(__file__).resolve().parent/'configs/paper_baseline_settings.json'
if _settings.exists():
    _loaded=json.loads(_settings.read_text(encoding='utf-8-sig'))
    if set(_loaded)!=set(SPECS):raise ValueError('paper_baseline_settings.json must contain exactly the 15 baseline methods')
    for _name,_spec in _loaded.items():
        if not all(k in _spec for k in ('defaults','sweep','section','note')):raise ValueError('Incomplete paper settings: '+_name)
    SPECS=_loaded

def defaults():
    return {name:deepcopy(spec['defaults']) for name,spec in SPECS.items()}

def candidates(method, mode='sensitivity'):
    """One-at-a-time, as sensitivity sections specify; not an invented full Cartesian search."""
    spec=SPECS[method]; base=deepcopy(spec['defaults'])
    yield 'default',base
    if mode=='fixed': return
    seen={repr(sorted(base.items()))}
    for name,values in spec['sweep'].items():
        for v in values:
            p=deepcopy(base)
            if name=='sigma_div': p.update(sigma_div_U=v,sigma_div_A=v)
            else: p[name]=v
            if method=='DeepSVDD': p['objective']='soft-boundary'
            key=repr(sorted(p.items()))
            if key not in seen:
                seen.add(key)
                yield f'{name}={v}',p
