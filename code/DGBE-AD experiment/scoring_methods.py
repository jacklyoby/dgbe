"""Training-only scoring references and exact batched queries."""
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from dgbe_ad.training import contamination_weights

def encode(model, x, device):
    with torch.no_grad():
        return torch.cat([model.encoder(torch.as_tensor(x[i:i+2048],device=device,dtype=torch.float32)).cpu()
                          for i in range(0,len(x),2048)]).numpy()

def energy(model,z):
    with torch.no_grad():
        return model.energy(torch.as_tensor(z,device=model.energy.centers.device)).cpu().numpy()

def distance(q,pool,ids,pool_ids):
    index=NearestNeighbors(n_neighbors=min(4,len(pool)),algorithm='kd_tree').fit(pool)
    result=[]
    for start in range(0,len(q),1024):
        ds,ns=index.kneighbors(q[start:start+1024])
        for d,n,identity in zip(ds,ns,ids[start:start+1024]):
            d=d[pool_ids[n]!=identity][:3]
            if not len(d): raise ValueError('Empty reference after self exclusion')
            result.append(d.mean())
    return np.asarray(result)

def knn(z,ids,ref):
    dn=distance(z,ref['normal'],ids,ref['normal_ids'])
    da=distance(z,ref['anomaly'],ids,ref['anomaly_ids'])
    return np.log((dn+1e-8)/(da+1e-8))

def percentile(x,train):
    values,counts=np.unique(train,return_counts=True)
    ranks=(np.cumsum(counts)-counts/2)/len(train)
    return np.interp(x,values,ranks,left=0.,right=1.)

def references(model,z,semi,config):
    u=z[semi==0];ids=np.arange(len(z));e=energy(model,u)
    w,_=contamination_weights(torch.tensor(e),config.contamination,config.weight_temperature,
                              config.weight_mode,config.threshold_mode,config.threshold_trim_fraction)
    w=w.numpy();keep=np.flatnonzero(w>=.5)
    if len(keep)<3: keep=np.argsort(-w,kind='stable')[:3]
    ref=dict(normal=u[keep],normal_ids=ids[semi==0][keep],
             anomaly=z[semi==1],anomaly_ids=ids[semi==1],energy_train=energy(model,z))
    ref['knn_train']=knn(z,ids,ref)
    centers=model.energy.centers.cpu().numpy()
    with torch.no_grad():
        local=model.energy.local_energy(torch.as_tensor(u,device=model.energy.centers.device))
        a=torch.softmax(-local/config.assignment_temperature,dim=1).cpu().numpy()*w[:,None]
    ref['fallback']=[]
    for strength,name in ((.75,'B75'),(.5,'B50')):
        scales=[]
        for b,c in enumerate(centers):
            weights=a[:,b];effective=weights.sum()**2/(np.square(weights).sum()+1e-20)
            var=(weights[:,None]*np.square(u-c)).sum(0)/(weights.sum()+1e-20)
            if effective<len(c)+1 or not np.isfinite(var).all() or var.mean()<=1e-12:
                scales.append(np.ones_like(c))
                ref['fallback'].append(dict(candidate=name,ball=b,effective=float(effective),reason='insufficient_mass_or_variance'))
            else:
                var=(1-strength)*var+strength*var.mean()
                scales.append(np.maximum(var,1e-12)/np.maximum(var,1e-12).mean())
        ref[name]=np.asarray(scales)
    return ref

def score(model,z,ref,names):
    out={'original':energy(model,z)}
    pe=percentile(out['original'],ref['energy_train']);out['energy_percentile']=pe
    if any(n.startswith('A') for n in names):
        pk=percentile(knn(z,np.full(len(z),-1),ref),ref['knn_train'])
        for n,alpha in [('A10',.1),('A25',.25)]:
            if n in names:out[n]=(1-alpha)*pe+alpha*pk
    centers=model.energy.centers.cpu().numpy();e=model.energy
    for n in names:
        if not n.startswith('B'):continue
        chunks=[]
        for start in range(0,len(z),2048):
            d2=(np.square(z[start:start+2048,None,:]-centers)/ref[n]).sum(2)
            radii=e.radii.cpu().numpy();mass=e.mass.cpu().numpy()
            local=d2/(2*(radii**2+e.eps))+e.lambda_v*z.shape[1]*np.log(radii+e.eps)-e.lambda_m*np.log(mass+e.eps)
            chunks.append((-e.tau_e*torch.logsumexp(torch.tensor(-local/e.tau_e),dim=1)).numpy())
        out[n]=np.concatenate(chunks)
    return {k:v for k,v in out.items() if k in ['original','energy_percentile',*names]}
