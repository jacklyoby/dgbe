"""CUDA FP64 port of pinned Mxeron MGBOD. No sample/feature approximation.

Distance tiles are exact all-pairs reductions, NOT independently scored chunks.
Author ball decisions/density/radius use the unmodified NumPy implementation;
its farthest-pair distance matrix is replaced by a GPU tiled reduction only.
"""
import contextlib
import numpy as np
import torch
from mgbod_grid_search_engine import load_author, VERSION

IMPLEMENTATION=VERSION+';cuda-fp64-global-v1'

class CUDAMGBOD:
    def __init__(self,official_root,gpu=0,tile=512):
        if not torch.cuda.is_available(): raise RuntimeError('CUDA required; CPU fallback is disabled')
        if tile<2: raise ValueError('tile must be >=2')
        self.device=torch.device(f'cuda:{gpu}');self.tile=int(tile)
        torch.cuda.set_device(self.device)
        torch.backends.cuda.matmul.allow_tf32=False
        self.author=load_author(official_root)

    def distance(self,a,b):
        # Avoid the GEMM identity, which can change ties via cancellation.
        return torch.cdist(a,b,p=2,compute_mode='donot_use_mm_for_euclid_dist')

    def split_ball(self,gb):
        x=torch.as_tensor(np.ascontiguousarray(gb[:,:-1]),dtype=torch.float64,device=self.device)
        n=len(x)
        if n<2: raise ValueError('Author split requires at least two points')
        best=-1.;positions=[]
        for i in range(0,n,self.tile):
            for j in range(0,n,self.tile):
                d=self.distance(x[i:i+self.tile],x[j:j+self.tile])
                value=float(d.max().item())
                if value<best: continue
                # np.where(...)[1] in author code means second row-major maximum.
                # Each tile contributes its first two; globally keep first two.
                matches=torch.nonzero(d==value,as_tuple=False)[:2].cpu().numpy()
                indices=[(i+int(r))*n+j+int(c) for r,c in matches]
                if value>best:best=value;positions=indices
                else:positions.extend(indices)
                positions=sorted(positions)[:2]
        if len(positions)<2:raise RuntimeError('Asymmetric farthest-pair tie; cannot reproduce author split')
        r,c=divmod(positions[1],n)
        dr=self.distance(x,x[r:r+1])[:,0]
        dc=self.distance(x,x[c:c+1])[:,0]
        mask=(dr<dc).cpu().numpy()
        # Match original empty-list conversion shape too.
        return [gb[mask] if mask.any() else np.array([]),gb[~mask] if (~mask).any() else np.array([])]

    @contextlib.contextmanager
    def author_gpu_distances(self):
        namespace=self.author.get_GB.__globals__
        previous=namespace['spilt_ball_2'];namespace['spilt_ball_2']=self.split_ball
        try:yield
        finally:namespace['spilt_ball_2']=previous

    def prepare(self,data):
        data=np.asarray(data,dtype=np.float64)
        if data.ndim!=2 or min(data.shape)<1 or not np.isfinite(data).all():
            raise ValueError('A finite nonempty 2-D matrix is required')
        self.n,self.m=data.shape
        with self.author_gpu_distances():balls=self.author.get_GB(data)
        centers=np.array([np.mean(gb[:,:-1],axis=0) for gb in balls])
        self.mapping=np.empty(self.n,dtype=np.int64);seen=np.zeros(self.n,dtype=np.int64)
        for i,gb in enumerate(balls):
            ids=gb[:,-1].astype(int);self.mapping[ids]=i;seen[ids]+=1
        if not np.all(seen==1):raise RuntimeError('Invalid author granular-ball partition')
        self.centers=torch.as_tensor(centers,dtype=torch.float64,device=self.device)
        self.g=len(balls)
        return self

    def counts(self,features,sigmas):
        """All reference balls contribute to every row; only temporary tiles differ."""
        c=self.centers[:,features].contiguous()
        result=np.zeros((len(sigmas),self.g),dtype=np.float64)
        thresholds=torch.as_tensor(sigmas,dtype=torch.float64,device=self.device)
        for i in range(0,self.g,self.tile):
            sums=torch.zeros((len(sigmas),min(self.tile,self.g-i)),dtype=torch.float64,device=self.device)
            for j in range(0,self.g,self.tile):
                similarity=1/(1+self.distance(c[i:i+self.tile],c[j:j+self.tile]))
                for s in range(len(sigmas)):
                    sums[s]+=torch.where(similarity<thresholds[s],0.,similarity).sum(dim=1)
            result[:,i:i+self.tile]=sums.cpu().numpy()
        return result

    def single_statistics(self,sigmas):
        sigmas=[float(s) for s in sigmas]
        if not sigmas or len(set(sigmas))!=len(sigmas) or not all(np.isfinite(s) and 0<=s<=1 for s in sigmas):
            raise ValueError('Unique finite sigma values in [0,1] required')
        entropy=np.zeros((len(sigmas),self.m));weight=np.zeros((len(sigmas),self.g))
        for j in range(self.m):
            counts=self.counts([j],sigmas)/self.g
            if (counts<=0).any():raise RuntimeError('Missing diagonal self-similarity')
            entropy[:,j]=-(1/self.g)*np.sum(np.log2(counts),axis=1)
            weight+=counts
        return entropy,weight

    def iter_scores(self,sigmas):
        entropy,weight=self.single_statistics(sigmas)
        for i,sigma in enumerate(sigmas):
            # Same NumPy entropy ordering/tie convention as upstream.
            descending=np.argsort(entropy[i])[::-1];ascending=np.argsort(entropy[i])
            fg_de=np.zeros((self.g,self.m));fg_as=np.zeros_like(fg_de)
            for k in range(self.m):
                fg_de[:,k]=self.counts(descending[:self.m-k].tolist(),[sigma])[0]/self.g
                fg_as[:,k]=self.counts(ascending[:self.m-k].tolist(),[sigma])[0]/self.g
            ball_scores=1-np.cbrt(weight[i]/self.m)*np.sum(fg_as+fg_de,axis=1)/(2*self.m)
            scores=ball_scores[self.mapping]
            if scores.shape!=(self.n,) or not np.isfinite(scores).all():raise RuntimeError('Invalid GPU MGBOD scores')
            yield float(sigma),scores

    def score(self,data,sigma):
        self.prepare(data)
        return next(self.iter_scores([sigma]))[1]
