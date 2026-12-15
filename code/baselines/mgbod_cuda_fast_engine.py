"""FP64 prefix-cache acceleration; same global fuzzy sums, no independent chunks.

The original CUDA module is not edited, so an existing process remains intact.
"""
import numpy as np
import torch
import time
from mgbod_cuda_engine import CUDAMGBOD,IMPLEMENTATION as BASE_VERSION

IMPLEMENTATION=BASE_VERSION+';prefix-cache-v1'

class FastCUDAMGBOD(CUDAMGBOD):
    def __init__(self,official_root,gpu=0,tile=256,cache_mb=256):
        super().__init__(official_root,gpu=gpu,tile=tile)
        if cache_mb<1:raise ValueError('cache_mb must be >=1')
        self.cache_bytes=int(cache_mb*1024**2)
        self.progress=None;self._last_progress=time.perf_counter();self._distance_pairs=0

    def report(self,message):
        if self.progress and time.perf_counter()-self._last_progress>=15:
            self.progress(message);self._last_progress=time.perf_counter()

    def distance(self,a,b):
        self._distance_pairs+=len(a)*len(b)
        self.report(f'global ball-distance pairs processed: {self._distance_pairs}')
        return super().distance(a,b)

    def cached_tile_size(self):
        # Bound feature-square cache; other live tensors need additional memory.
        return max(1,min(self.tile,int(np.sqrt(self.cache_bytes/(8*self.m)))))

    def squares(self,a,b,features):
        cache=torch.empty((len(features),len(a),len(b)),dtype=torch.float64,device=self.device)
        for local,feature in enumerate(features):
            diff=a[:,feature:feature+1]-b[:,feature].unsqueeze(0)
            cache[local]=diff.square_()
        return cache

    def fast_statistics(self,sigmas):
        """Only one geometric pass per feature; all sigmas share similarities."""
        q=len(sigmas);g=self.g;m=self.m;tile=self.cached_tile_size()
        entropy=np.empty((q,m));weight=np.zeros((q,g))
        # Bound host row-count storage independently of g*m*q.
        feature_batch=max(1,min(m,self.cache_bytes//max(8*q*g,1)))
        thresholds=torch.tensor(sigmas,dtype=torch.float64,device=self.device)
        for fstart in range(0,m,feature_batch):
            features=list(range(fstart,min(m,fstart+feature_batch)))
            counts=np.zeros((q,len(features),g))
            for i in range(0,g,tile):
                self.report(f'single-attribute statistics: feature batch {fstart+1}-{features[-1]+1}/{m}, rows {i}/{g}')
                a=self.centers[i:i+tile]
                sums=torch.zeros((q,len(features),len(a)),dtype=torch.float64,device=self.device)
                for j in range(0,g,tile):
                    squared=self.squares(a,self.centers[j:j+tile],features)
                    for local in range(len(features)):
                        similarity=1/(1+squared[local].sqrt())
                        sums[:,local]+=torch.where(similarity[None]>=thresholds[:,None,None],similarity[None],0.).sum(dim=2)
                counts[:,:,i:i+tile]=sums.cpu().numpy()
            counts/=g
            if (counts<=0).any():raise RuntimeError('Missing self-similarity')
            entropy[:,features]=-(1/g)*np.sum(np.log2(counts),axis=2)
            # Feature order is kept consistent even across host-cache batches.
            for local in range(len(features)):weight+=counts[:,local]
        return entropy,weight

    def iter_scores(self,sigmas):
        sigmas=[float(s) for s in sigmas]
        if not sigmas or len(set(sigmas))!=len(sigmas) or not all(np.isfinite(s) and 0<=s<=1 for s in sigmas):
            raise ValueError('Unique finite sigma values in [0,1] required')
        entropy,weight=self.fast_statistics(sigmas)
        # Reuse the same prefix path when multiple sigma/sequence orders agree.
        orders={}
        for s in range(len(sigmas)):
            for order in (tuple(np.argsort(entropy[s])[::-1]),tuple(np.argsort(entropy[s]))):
                members=orders.setdefault(order,{})
                members[s]=members.get(s,0)+1
        totals=np.zeros((len(sigmas),self.g));tile=self.cached_tile_size()
        for i in range(0,self.g,tile):
            self.report(f'cached prefix scoring: rows {i}/{self.g}, candidates={len(sigmas)}, distinct orders={len(orders)}')
            a=self.centers[i:i+tile]
            row_total=torch.zeros((len(sigmas),len(a)),dtype=torch.float64,device=self.device)
            for j in range(0,self.g,tile):
                b=self.centers[j:j+tile]
                squared=self.squares(a,b,list(range(self.m)))
                for order,members in orders.items():
                    indices=list(members)
                    thresholds=torch.tensor([sigmas[s] for s in indices],dtype=torch.float64,device=self.device)
                    multiplicity=torch.tensor([members[s] for s in indices],dtype=torch.float64,device=self.device)
                    prefix=torch.zeros((len(a),len(b)),dtype=torch.float64,device=self.device)
                    for feature in order:
                        prefix+=squared[feature]
                        similarity=1/(1+prefix.sqrt())
                        counts=torch.where(similarity[None]>=thresholds[:,None,None],similarity[None],0.).sum(dim=2)
                        row_total[indices]+=multiplicity[:,None]*counts
            totals[:,i:i+tile]=row_total.cpu().numpy()
        for i,sigma in enumerate(sigmas):
            ball_scores=1-np.cbrt(weight[i]/self.m)*totals[i]/(2*self.m*self.g)
            scores=ball_scores[self.mapping]
            if not np.isfinite(scores).all():raise RuntimeError('Invalid cached GPU scores')
            yield sigma,scores
