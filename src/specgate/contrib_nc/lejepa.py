"""
LeJEPA / SIGReg and LocaLeJEPA / LocaLeReg objectives (comparison baselines only, not the proposed method).

LICENCE: this file is licensed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/),
not under the MIT licence of the rest of SpecGate. SIGReg follows the minimal implementation
(MINIMAL.md) of the official LeJEPA repository, https://github.com/galilai-group/lejepa
(Balestriero & LeCun 2025, arXiv:2511.08544), which is licensed under CC BY-NC 4.0;
LocaLeReg (Tandon et al. 2026) is built on the same code.
Non-commercial use only. The proposed methods (SpecGate, SpecVar, OnlineBlockPowerBasis in
`specgate.losses`) do not depend on this file.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models import _SingleEncoder


class SIGReg(nn.Module):
    """Sketched Isotropic Gaussian Regularization (Balestriero & LeCun 2025, arXiv:2511.08544).
    Epps-Pulley statistic of random 1-D projections against N(0, 1), trapezoid quadrature on
    [0, t_max]. Follows MINIMAL.md of https://github.com/galilai-group/lejepa (CC BY-NC 4.0)."""

    def __init__(self, knots=17, t_max=3.0, num_slices=256):
        super().__init__()
        t = torch.linspace(0, t_max, knots, dtype=torch.float32)
        dt = t_max / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)
        self.num_slices = num_slices

    def forward(self, x):  # x [..., N, D]
        A = torch.randn(x.size(-1), self.num_slices, device=x.device)
        A = A / A.norm(p=2, dim=0)
        x_t = (x.float() @ A).unsqueeze(-1) * self.t  # [..., N, S, knots]
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        return ((err @ self.weights) * x.size(-2)).mean()


class LocaLeReg(nn.Module):
    """Locally latent Euclidean regularisation (LocaLeJEPA; Tandon et al. 2026)."""

    def __init__(self, dim, K=4, n_min=4, knots=17, t_max=3.0, num_slices=256, kmeans_iters=10):
        super().__init__()
        from scipy.special import gammaln, jv

        t = np.linspace(0, t_max, knots)
        R = math.sqrt(dim + 2)
        x = R * t
        with np.errstate(divide="ignore", invalid="ignore"):
            cf = np.exp(dim / 2 * math.log(2) + gammaln(dim / 2 + 1)) * jv(dim / 2, x) / x ** (dim / 2)
        cf[0] = 1.0
        dt = t_max / (knots - 1)
        weights = np.full(knots, 2 * dt)
        weights[[0, -1]] = dt
        window = np.exp(-(t ** 2) / 2)
        self.register_buffer("t", torch.tensor(t, dtype=torch.float32))
        self.register_buffer("phi", torch.tensor(cf, dtype=torch.float32))
        self.register_buffer("weights", torch.tensor(weights * window, dtype=torch.float32))
        self.K, self.n_min, self.num_slices, self.iters = K, n_min, num_slices, kmeans_iters

    @torch.no_grad()
    def neighbourhoods(self, zbar):
        N = zbar.shape[0]
        if self.K <= 1:
            return [torch.arange(N, device=zbar.device)]
        x = F.normalize(zbar.float(), dim=-1)
        c = x[torch.randperm(N, device=x.device)[: self.K]].clone()
        for _ in range(self.iters):
            a = (x @ c.t()).argmax(1)
            for q in range(self.K):
                m = a == q
                if m.any():
                    c[q] = F.normalize(x[m].mean(0), dim=-1)
        a = (x @ c.t()).argmax(1)
        groups = [torch.where(a == q)[0] for q in range(self.K)]
        groups = [g for g in groups if len(g) >= self.n_min]
        return groups or [torch.arange(N, device=zbar.device)]

    def forward(self, z):  # z [V, N, D]
        groups = self.neighbourhoods(z.detach().mean(0))
        A = torch.randn(z.size(-1), self.num_slices, device=z.device)
        A = A / A.norm(p=2, dim=0)
        total = 0.0
        for g in groups:
            r = z[:, g].float()
            r = r - r.mean(1, keepdim=True)
            x_t = (r @ A).unsqueeze(-1) * self.t
            err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
            total = total + ((err @ self.weights) * len(g)).mean()
        self.n_groups = len(groups)
        return total / len(groups)


class LeJEPA(_SingleEncoder):
    """LeJEPA comparison objective: invariance to global mean + SIGReg / LocaLeReg."""

    def __init__(
        self,
        T,
        encoder_kwargs=None,
        proj_dim=64,
        hidden=256,
        lamb=0.05,
        sigreg_on="proj",
        num_slices=256,
        projector=True,
        loca_k=None,
        loca_min=4,
        inv_on="proj",
    ):
        super().__init__(T, encoder_kwargs, proj_dim, hidden)
        assert sigreg_on in ("proj", "emb") and inv_on in ("proj", "emb")
        self.inv_on = inv_on
        if not projector:
            self.proj = nn.Identity()
        self.lamb, self.sigreg_on = lamb, sigreg_on
        self.sigreg = SIGReg(num_slices=num_slices)
        if loca_k is not None:
            assert sigreg_on == "proj" and projector
            self.sigreg = LocaLeReg(proj_dim, K=loca_k, n_min=loca_min, num_slices=num_slices)

    def forward(self, global_views, local_views=None):
        h, z = self.embed_views(global_views, local_views)
        zi = z if self.inv_on == "proj" else h
        center = zi[: len(global_views)].mean(0)
        inv = (center - zi).square().mean()
        sig = self.sigreg(z if self.sigreg_on == "proj" else h)
        loss = (1 - self.lamb) * inv + self.lamb * sig
        return loss, dict(inv=inv.item(), sigreg=sig.item())
