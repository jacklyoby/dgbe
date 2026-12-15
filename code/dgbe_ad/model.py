"""PyTorch components for the minimal DGBE-AD experiment."""
from __future__ import annotations
from dataclasses import dataclass, field
import math
from typing import Iterable, Optional
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__(); self.norm=nn.LayerNorm(width); self.fc1=nn.Linear(width,width); self.fc2=nn.Linear(width,width); self.dropout=nn.Dropout(dropout)
    def forward(self,x): return x+self.dropout(self.fc2(F.gelu(self.fc1(self.norm(x)))))

class ResidualEncoder(nn.Module):
    """Mixed-type residual MLP; latent vectors are not L2-normalized."""
    def __init__(self,n_num:int,cat_sizes:Iterable[int]=(),hidden=32,latent=8,blocks=2,dropout=.05):
        super().__init__(); self.n_num=n_num; self.cat_sizes=list(cat_sizes); self.latent=latent
        dims=[min(8,max(2,int(np.ceil(np.sqrt(s))))) for s in self.cat_sizes]
        # Two distinct special tokens per feature: MISSING=s and MASK=s+1.
        self.embeddings=nn.ModuleList([nn.Embedding(s+2,d) for s,d in zip(self.cat_sizes,dims)])
        self.input=nn.Linear(n_num+sum(dims),hidden); self.blocks=nn.ModuleList([ResidualBlock(hidden,dropout) for _ in range(blocks)])
        self.final_norm=nn.LayerNorm(hidden); self.projection=nn.Linear(hidden,latent)
    def forward(self,x_num,x_cat:Optional[torch.Tensor]=None):
        parts=[x_num]
        if self.cat_sizes:
            if x_cat is None: raise ValueError("x_cat is required")
            parts.extend(e(x_cat[:,j]) for j,e in enumerate(self.embeddings))
        h=self.input(torch.cat(parts,dim=1))
        for block in self.blocks: h=block(h)
        return self.projection(self.final_norm(h))

class MaskedAutoencoder(nn.Module):
    def __init__(self,encoder):
        super().__init__(); self.encoder=encoder; self.num_head=nn.Linear(encoder.latent,encoder.n_num)
        self.cat_heads=nn.ModuleList([nn.Linear(encoder.latent,s) for s in encoder.cat_sizes])
    def masked_loss(self,x_num,x_cat=None,mask_rate=.25):
        if mask_rate <= 0.0:
            z = self.encoder(x_num, x_cat)
            pred = self.num_head(z)
            loss = F.huber_loss(pred, x_num)
            if x_cat is not None:
                for j, head in enumerate(self.cat_heads):
                    loss = loss + F.cross_entropy(head(z), x_cat[:, j])
            return loss
        mn=torch.rand_like(x_num)<mask_rate
        if not mn.any(): mn.view(-1)[0]=True
        xn=x_num.masked_fill(mn,0.); xc=x_cat; mc=None
        if x_cat is not None:
            mc=torch.rand(x_cat.shape,device=x_cat.device)<mask_rate; xc=x_cat.clone()
            for j,s in enumerate(self.encoder.cat_sizes): xc[mc[:,j],j]=s+1
        z=self.encoder(xn,xc); pred=self.num_head(z); loss=F.huber_loss(pred[mn],x_num[mn])
        if x_cat is not None:
            for j,head in enumerate(self.cat_heads):
                ix=mc[:,j]
                if ix.any(): loss=loss+F.cross_entropy(head(z[ix]),x_cat[ix,j])
        return loss
    def fit(self,x_num,x_cat=None,epochs=60,batch_size=64,mask_rate=.25,lr=2e-3,verbose=False,seed=42):
        torch.manual_seed(seed); opt=torch.optim.Adam(self.parameters(),lr=lr); hist=[]
        for epoch in range(epochs):
            order=torch.randperm(len(x_num),device=x_num.device); losses=[]; self.train()
            for start in range(0,len(order),batch_size):
                ix=order[start:start+batch_size]; opt.zero_grad(set_to_none=True)
                loss=self.masked_loss(x_num[ix],None if x_cat is None else x_cat[ix],mask_rate); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(),5.); opt.step(); losses.append(loss.detach())
            hist.append(torch.stack(losses).mean().item())
            if verbose and (epoch==0 or (epoch+1)%20==0): print(f"pretrain epoch {epoch+1:03d} | reconstruction {hist[-1]:.4f}")
        return hist

def adaptive_ball_count(n_samples: int, configured_k: int) -> int:
    if n_samples < 1 or configured_k < 1:
        raise ValueError("n_samples and configured_k must be positive")
    return min(configured_k, math.isqrt(n_samples))


def _kmeans_pp(z, k, seed, iterations=30):
    if len(z) < 1 or not 1 <= k <= len(z):
        raise ValueError(f"K-means++ requires 1 <= k <= n, got k={k}, n={len(z)}")
    gen = torch.Generator(device=z.device).manual_seed(seed)
    centers = [z[torch.randint(len(z), (1,), generator=gen, device=z.device).item()]]
    for _ in range(1, k):
        d2 = torch.cdist(z, torch.stack(centers)).square().min(1).values
        ix = torch.randint(len(z), (1,), generator=gen, device=z.device).item() if d2.sum() <= 1e-12 else torch.multinomial(d2 / d2.sum(), 1, generator=gen).item()
        centers.append(z[ix])
    centers = torch.stack(centers)
    for _ in range(iterations):
        labels = torch.cdist(z, centers).argmin(1)
        new = centers.clone()
        for j in range(k):
            if (labels == j).any():
                new[j] = z[labels == j].mean(0)
        if torch.allclose(new, centers, atol=1e-5):
            break
        centers = new
    return centers, torch.cdist(z, centers).argmin(1)

class GranularBallEnergy(nn.Module):
    def __init__(self, centers, radii, mass, lambda_v=.05, lambda_m=.2, tau_e=.2, eps=1e-6, hard_min=False, variant="full"):
        super().__init__()
        self.register_buffer("centers", centers)
        self.register_buffer("radii", radii)
        self.register_buffer("mass", mass)
        if variant not in {"lite", "full"}:
            raise ValueError("variant must be 'lite' or 'full'")
        self.lambda_v = lambda_v
        self.lambda_m = lambda_m
        self.tau_e = tau_e
        self.eps = eps
        self.hard_min = hard_min
        self.variant = variant

    def local_energy(self, z):
        d2 = (z[:, None, :] - self.centers[None, :, :]).square().sum(2)
        p = z.shape[1]
        if self.variant == "lite":
            # Unit radius and uniform mass reduce local energy to squared distance.
            return d2
        return d2 / (2 * (self.radii[None, :].square() + self.eps)) + self.lambda_v * p * torch.log(self.radii[None, :] + self.eps) - self.lambda_m * torch.log(self.mass[None, :] + self.eps)

    def forward(self, z):
        local = self.local_energy(z)
        return local.min(dim=1).values if self.hard_min else -self.tau_e * torch.logsumexp(-local / self.tau_e, dim=1)

@dataclass
class DGBEAD:
    encoder: ResidualEncoder
    n_balls: int = 8
    lambda_v: float = .05
    lambda_m: float = .2
    tau_e: float = .2
    tau_a: float = .2
    eps: float = 1e-6
    r_min: float = .08
    seed: int = 42
    hard_min: bool = False
    variant: str = "lite"
    min_ball_samples: int = 3
    min_ball_fraction: float = .01
    initial_n_balls: int = field(init=False, default=0)
    effective_n_balls: int = field(init=False, default=0)

    @torch.no_grad()
    def initialize_balls(self, x_num, x_cat=None):
        if self.variant not in {"lite", "full"}:
            raise ValueError("variant must be 'lite' or 'full'")
        self.encoder.eval()
        z = self.encoder(x_num, x_cat)
        self.initial_n_balls = adaptive_ball_count(len(z), self.n_balls)
        centers, labels = _kmeans_pp(z, self.initial_n_balls, self.seed)
        minimum = max(int(self.min_ball_samples), int(math.ceil(self.min_ball_fraction * len(z))))
        counts = torch.bincount(labels, minlength=self.initial_n_balls)
        keep = counts >= minimum
        if not keep.any():
            keep[counts.argmax()] = True
        centers = centers[keep]
        labels = torch.cdist(z, centers).argmin(1)
        for k in range(len(centers)):
            if (labels == k).any():
                centers[k] = z[labels == k].mean(0)
        self.effective_n_balls = len(centers)
        p = z.shape[1]
        radii = []
        mass = []
        for k in range(self.effective_n_balls):
            zk = z[labels == k]
            mass.append(max(len(zk), 1) / len(z))
            r2 = (zk - centers[k]).square().sum(1).mean() / p if len(zk) else z.new_tensor(1.)
            radii.append(torch.sqrt(r2 + self.r_min**2))
        mass = z.new_tensor(mass)
        mass /= mass.sum()
        radii = torch.stack(radii)
        if self.variant == "lite":
            radii.fill_(1.0)
            mass.fill_(1.0 / self.effective_n_balls)
        self.energy = GranularBallEnergy(centers, radii, mass, self.lambda_v, self.lambda_m, self.tau_e, self.eps, self.hard_min, self.variant)
        return self

    @torch.no_grad()
    def fit_balls(self, x_num, x_cat=None, epochs=25, contamination=.08, weight_temp=.5, beta=.2, verbose=False):
        self.encoder.eval()
        z = self.encoder(x_num, x_cat)
        p = z.shape[1]
        diagnostics = []
        for epoch in range(epochs):
            local = self.energy.local_energy(z)
            assign = torch.softmax(-local / self.tau_a, 1)
            total = self.energy(z)
            q = torch.quantile(total, 1 - contamination)
            omega = torch.sigmoid((q - total) / weight_temp)
            resp = omega[:, None] * assign
            nk = resp.sum(0) + self.eps
            chat = resp.T @ z / nk[:, None]
            diff = z[:, None, :] - chat[None, :, :]
            r2hat = (resp * diff.square().sum(2)).sum(0) / (p * nk) + self.r_min**2
            pihat = nk / nk.sum()
            self.energy.centers.mul_(1 - beta).add_(beta * chat)
            if self.variant == "full":
                self.energy.radii.copy_(torch.sqrt((1 - beta) * self.energy.radii.square() + beta * r2hat))
                self.energy.mass.mul_(1 - beta).add_(beta * pihat).clamp_(min=1e-4)
                self.energy.mass.div_(self.energy.mass.sum())
            else:
                self.energy.radii.fill_(1.0)
                self.energy.mass.fill_(1.0 / len(self.energy.centers))
            diagnostics.append({"mean_energy": total.mean().item(), "min_radius": self.energy.radii.min().item(), "mass_sum": self.energy.mass.sum().item(), "finite": bool(torch.isfinite(total).all())})
            if verbose and (epoch == 0 or (epoch + 1) % 10 == 0):
                print(f"ball epoch {epoch+1:03d} | energy {total.mean():.4f} | min radius {self.energy.radii.min():.4f}")
        return diagnostics

    @torch.no_grad()
    def score_samples(self, x_num, x_cat=None):
        self.encoder.eval()
        return self.energy(self.encoder(x_num, x_cat))

    def anomaly_margin_loss(self, x_num, x_cat=None, margin=4.):
        return F.relu(margin - self.energy(self.encoder(x_num, x_cat))).mean()

    @torch.no_grad()
    def calibrate_margin(self, x_num, x_cat=None, quantile=.1):
        self.margin = torch.quantile(self.score_samples(x_num, x_cat), quantile).item()
        return self.margin
