"""
Shared spike encoder + self-supervised objectives, all trained on the same views:
  dino     DINO (EMA centering + sharpening)
  dino-sk  DINO with Sinkhorn-Knopp teacher targets (clustering-style balanced assignment)
  simclr   multi-view InfoNCE (negatives = other spikes in the batch)
  dcl      debiased contrastive (Chuang et al. 2020), corrects for same-unit negatives
  vicreg   VICReg (variance / invariance / covariance, no negatives)
  lejepa   LeJEPA: invariance + SIGReg (isotropic-Gaussian embedding distribution)

SpikeEncoder
  wf [B, T, C], xy [B, C, 2] (units of 100 um, relative to the spike's origin), mask [B, C] (True = real channel)
    per-channel temporal CNN  (weights shared by all channels, time features flattened, not pooled)
  + coordinate encoding       (Fourier features of xy -> MLP; travels with the token, so the model
                               stays invariant to channel ORDER while knowing channel POSITION)
  -> [CLS] + channel tokens -> Transformer with key-padding mask -> LayerNorm(CLS) = h [B, d]
  loc_head (reserved, unused by the SSL losses): h -> (x, y, z, log alpha) relative to the origin
"""
import copy
import math

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# Encoder
# --------------------------------------------------------------------------
class TemporalCNN(nn.Module):
    def __init__(self, T, d, ch=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, ch, 5, padding=2), nn.GELU(),
            nn.Conv1d(ch, ch, 5, padding=2, stride=2), nn.GELU(),
            nn.Conv1d(ch, ch, 5, padding=2, stride=2), nn.GELU())
        with torch.no_grad():
            n = self.net(torch.zeros(1, 1, T)).numel()
        self.proj = nn.Linear(n, d)

    def forward(self, wf):                                    # [B, T, C] -> [B, C, d]
        B, T, C = wf.shape
        h = self.net(wf.permute(0, 2, 1).reshape(B * C, 1, T)).flatten(1)
        return self.proj(h).view(B, C, -1)


class CoordEncoding(nn.Module):
    def __init__(self, d, n_freq=6):
        super().__init__()
        self.register_buffer("freqs", math.pi * 2.0 ** torch.arange(n_freq).float())
        self.mlp = nn.Sequential(nn.Linear(2 + 4 * n_freq, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, xy):                                    # [B, C, 2] -> [B, C, d]
        a = xy[..., None] * self.freqs                         # [B, C, 2, F]
        f = torch.cat([xy, a.sin().flatten(-2), a.cos().flatten(-2)], -1)
        return self.mlp(f)


class SpikeEncoder(nn.Module):
    def __init__(self, T, d=128, depth=3, heads=4, ff=256, n_freq=6, amp_scale=0.1, dropout=0.0,
                 use_coords=True, out_dim=None):
        super().__init__()
        h_dim = d if (out_dim is None or out_dim == d) else int(out_dim)
        self.T, self.embed_dim, self.amp_scale = T, h_dim, amp_scale
        # use_coords=False: ablation without channel coordinates (the channel tokens form an unordered set)
        self.use_coords = use_coords
        self.temporal = TemporalCNN(T, d)
        self.coord = CoordEncoding(d, n_freq)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.out_proj = nn.Linear(d, h_dim) if h_dim != d else None
        self.norm = nn.LayerNorm(h_dim)
        self.loc_head = nn.Sequential(nn.Linear(h_dim, 64), nn.GELU(), nn.Linear(64, 4))

    def forward(self, wf, xy, mask):
        # amplitudes are in noise-std units; a fixed scale keeps activations O(1)
        # without per-spike normalisation (amplitude carries identity information)
        tok = self.temporal(wf * self.amp_scale)
        if self.use_coords:
            tok = tok + self.coord(xy)
        B = tok.shape[0]
        tok = torch.cat([self.cls.expand(B, -1, -1), tok], 1)
        ignore = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=mask.device), ~mask], 1)
        h = self.transformer(tok, src_key_padding_mask=ignore)
        cls_out = h[:, 0]
        if self.out_proj is not None:
            cls_out = self.out_proj(cls_out)
        return self.norm(cls_out)

    def predict_location(self, h):
        return self.loc_head(h)


@torch.no_grad()
def effective_rank(h):
    """exp(entropy of the normalised singular values) of centred embeddings h [N, d]:
    ~d = all dimensions used, ~1 = dimensional collapse (Roy & Vetterli 2007)."""
    s = torch.linalg.svdvals(h.float() - h.float().mean(0))
    p = s / s.sum()
    return torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).item()


# --------------------------------------------------------------------------
# DINO
# --------------------------------------------------------------------------
class DINOHead(nn.Module):
    """MLP -> L2-normalised bottleneck -> cosine similarity to K L2-normalised prototypes."""

    def __init__(self, d, K=256, hidden=256, bottleneck=64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                 nn.GELU(), nn.Linear(hidden, bottleneck))
        self.prototypes = nn.Parameter(torch.randn(K, bottleneck) / math.sqrt(bottleneck))

    def forward(self, h):
        return F.normalize(self.mlp(h), dim=-1) @ F.normalize(self.prototypes, dim=-1).t()


class _Net(nn.Module):
    def __init__(self, encoder, head):
        super().__init__()
        self.encoder, self.head = encoder, head

    def forward(self, wf, xy, mask):
        return self.head(self.encoder(wf, xy, mask))


def _cat_views(views):
    """list of (wf, xy, mask) with equal shapes -> one batched (wf, xy, mask)."""
    return tuple(torch.cat(t, 0) for t in zip(*views))


@torch.no_grad()
def sinkhorn_knopp(logits, tau, n_iter=3):
    """Teacher targets with equal prototype usage within the batch (SwAV / DINOv2):
    logits [B, K] -> targets [B, K], every row sums to 1, every prototype gets B/K in total."""
    # log domain: exp(logits / tau) underflows for spread-out logits or small tau
    log_q = logits.float().t() / tau                                   # [K, B]
    K, B = log_q.shape
    for _ in range(n_iter):
        log_q = log_q - log_q.logsumexp(dim=1, keepdim=True) - math.log(K)   # prototypes: 1/K each
        log_q = log_q - log_q.logsumexp(dim=0, keepdim=True) - math.log(B)   # samples: 1/B each
    return (log_q + math.log(B)).exp().t()


def koleo_loss(h, eps=1e-8):
    """KoLeo (Sablayrolles et al. 2019; DINOv2): -mean log distance to the nearest neighbour in the
    batch, on L2-normalised vectors -> spreads the batch uniformly over the sphere."""
    h = F.normalize(h.float(), dim=-1)
    with torch.no_grad():
        sim = h @ h.t()
        sim.fill_diagonal_(-2.0)
        nn_idx = sim.argmax(-1)
    d = (h - h[nn_idx]).norm(dim=-1)
    return -torch.log(d + eps).mean()


class DINO(nn.Module):
    """centering="ema": DINO (centre + sharpen); "sinkhorn": teacher targets from Sinkhorn-Knopp
    (clustering-style balanced assignment, as in SwAV / DINOv2)."""

    def __init__(self, T, encoder_kwargs=None, K=256, tau_s=0.1, tau_t=0.04, center_momentum=0.9,
                 centering="ema", koleo=0.0):
        super().__init__()
        assert centering in ("ema", "sinkhorn")
        self.koleo = koleo                                  # DINOv2 KoLeo weight (0 = off)
        enc = SpikeEncoder(T, **(encoder_kwargs or {}))
        self.student = _Net(enc, DINOHead(enc.embed_dim, K))
        self.teacher = copy.deepcopy(self.student)
        for p in self.teacher.parameters():
            p.requires_grad = False
        self.register_buffer("center", torch.zeros(1, K))
        self.K, self.tau_s, self.tau_t, self.cm = K, tau_s, tau_t, center_momentum
        self.centering = centering

    def forward(self, global_views, local_views):
        ng, B = len(global_views), global_views[0][0].shape[0]
        with torch.no_grad():
            t_logits = self.teacher(*_cat_views(global_views)).chunk(ng)
        s_h = self.student.encoder(*_cat_views(global_views))
        s_logits = list(self.student.head(s_h).chunk(ng))
        if local_views:
            s_logits += list(self.student(*_cat_views(local_views)).chunk(len(local_views)))

        if self.centering == "sinkhorn":
            t_probs = list(sinkhorn_knopp(torch.cat(t_logits), self.tau_t).chunk(ng))
        else:
            t_probs = [F.softmax((t - self.center) / self.tau_t, -1) for t in t_logits]
        loss, n = 0.0, 0
        for i, tp in enumerate(t_probs):
            for j, s in enumerate(s_logits):
                if j == i:                                  # never compare a view with itself
                    continue
                loss = loss + torch.sum(-tp * F.log_softmax(s / self.tau_s, -1), -1).mean()
                n += 1
        loss = loss / n
        kl_loss = 0.0
        if self.koleo > 0:                                  # DINOv2: per global view, on the backbone output
            kl_loss = sum(koleo_loss(h) for h in s_h.chunk(ng)) / ng
            loss_total = loss + self.koleo * kl_loss
        else:
            loss_total = loss

        with torch.no_grad():
            if self.centering == "ema":
                t_all = torch.cat(t_logits)
                self.center.mul_(self.cm).add_(t_all.mean(0, keepdim=True), alpha=1 - self.cm)
            p = torch.cat(t_probs)
            ent = -(p * p.clamp_min(1e-12).log()).sum(-1).mean()
            pm = p.mean(0)
            usage_perplexity = torch.exp(-(pm * pm.clamp_min(1e-12).log()).sum())
            n_used = torch.unique(p.argmax(-1)).numel()
        # loss = H(teacher) + KL(teacher || student) exactly (every teacher view enters the same
        # number of pairs), so KL -> 0 means the student matches the teacher for free: collapse
        stats = dict(teacher_entropy=ent.item(), max_entropy=math.log(self.K),
                     proto_perplexity=usage_perplexity.item(), protos_used=n_used,
                     kl=loss.item() - ent.item(), tau_t=self.tau_t)
        if self.koleo > 0:
            stats["koleo"] = float(kl_loss)
        return loss_total, stats

    @torch.no_grad()
    def ema_update(self, m):
        for ps, pt in zip(self.student.parameters(), self.teacher.parameters()):
            pt.mul_(m).add_(ps.detach(), alpha=1 - m)

    @property
    def inference_encoder(self):
        return self.teacher.encoder                         # teacher is used for evaluation

    def cancel_prototype_grad(self):
        self.student.head.prototypes.grad = None            # DINO trick: freeze prototypes early


# --------------------------------------------------------------------------
# Methods without a teacher: one encoder + projector, trained on ALL views
# (2 global + n local, the same views DINO sees), evaluated on the encoder output
# --------------------------------------------------------------------------
def _projector(d, hidden, out):
    return nn.Sequential(nn.Linear(d, hidden), nn.BatchNorm1d(hidden), nn.GELU(),
                         nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.GELU(),
                         nn.Linear(hidden, out))


class _SingleEncoder(nn.Module):
    def __init__(self, T, encoder_kwargs, proj_dim, hidden=256):
        super().__init__()
        self.encoder = SpikeEncoder(T, **(encoder_kwargs or {}))
        self.proj = _projector(self.encoder.embed_dim, hidden, proj_dim)

    def embed_views(self, global_views, local_views):
        """-> embeddings h [V, B, d] and projections z [V, B, p], global views first.
        Global and local views have different channel counts, so they are encoded separately,
        but projected together (one BatchNorm batch)."""
        B = global_views[0][0].shape[0]
        h = [self.encoder(*_cat_views(global_views))]
        if local_views:
            h.append(self.encoder(*_cat_views(local_views)))
        h = torch.cat(h)
        z = self.proj(h)
        return h.view(-1, B, h.shape[-1]), z.view(-1, B, z.shape[-1])

    def ema_update(self, m):
        pass

    def cancel_prototype_grad(self):
        pass

    @property
    def inference_encoder(self):
        return self.encoder


class Contrastive(_SingleEncoder):
    """Multi-view InfoNCE: every other view of the same spike is a positive, every view of
    another spike in the batch is a negative.
      tau_plus = 0  -> SimCLR (multi-positive form)
      tau_plus > 0  -> debiased contrastive loss (Chuang et al. 2020): the negative term is
                       corrected for an expected fraction tau_plus of same-class negatives
                       (here: other spikes of the same unit, ~1 / number of units)."""

    def __init__(self, T, encoder_kwargs=None, proj_dim=128, tau=0.1, tau_plus=0.0, oracle=False,
                 supcon=False):
        super().__init__(T, encoder_kwargs, proj_dim)
        assert 0.0 <= tau_plus < 1.0
        assert not (oracle and tau_plus > 0), "oracle negatives replace the debiasing correction"
        assert not (oracle and supcon)
        self.tau, self.tau_plus = tau, tau_plus
        # oracle=True (diagnostic only, uses GT unit labels): other spikes of the SAME unit are
        # removed from the negatives (false negatives), so only the uniformity effect remains.
        # supcon=True (SUPERVISED, Khosla et al. 2020, L_out form): every other view of every spike
        # of the same unit is a positive, every view of another unit a negative. Needs batches with
        # several spikes per unit (train.py pk=(P, K)).
        self.oracle, self.supcon = oracle, supcon
        self.needs_labels = oracle or supcon

    def forward(self, global_views, local_views=None, labels=None):
        _, z = self.embed_views(global_views, local_views)
        V, B, _ = z.shape
        z = F.normalize(z.reshape(V * B, -1), dim=-1)
        sim = z @ z.t() / self.tau                                   # [N, N], N = V * B
        if self.supcon:
            assert labels is not None, "SupCon needs the unit labels of the batch"
            ids = labels.to(z.device).repeat(V)                      # positives = same unit
        else:
            ids = torch.arange(B, device=z.device).repeat(V)         # positives = same spike
        same = ids[:, None] == ids[None, :]
        eye = torch.eye(V * B, dtype=torch.bool, device=z.device)
        pos, neg = same & ~eye, ~same
        false_neg = torch.zeros_like(same)
        if self.oracle:
            assert labels is not None, "oracle negatives need the unit labels of the batch"
            u = labels.to(z.device).repeat(V)
            false_neg = (u[:, None] == u[None, :]) & ~same            # same unit, other spike

        if self.tau_plus == 0:
            log_prob = sim.masked_fill(eye | false_neg, float("-inf"))
            log_prob = log_prob - log_prob.logsumexp(1, keepdim=True)
            loss = -(log_prob.masked_fill(~pos, 0).sum(1) / pos.sum(1)).mean()
        else:
            e = sim.exp()                                            # |sim| <= 1 / tau
            n_neg = neg.sum(1, keepdim=True).float()
            neg_sum = (e * neg).sum(1, keepdim=True)
            Ng = (neg_sum - self.tau_plus * n_neg * e) / (1 - self.tau_plus)
            Ng = torch.clamp(Ng, min=float(n_neg[0, 0]) * math.exp(-1 / self.tau))
            loss = -torch.log(e / (e + Ng))[pos].mean()

        with torch.no_grad():
            nearest = sim.masked_fill(eye, float("-inf")).argmax(1)
            acc = same[torch.arange(V * B, device=z.device), nearest].float().mean().item()
        return loss, dict(pos_retrieval_acc=acc)


class VICReg(_SingleEncoder):
    """Variance-Invariance-Covariance regularisation (Bardes et al. 2022). Invariance over the
    same pairs as DINO (each global view vs every other view); variance and covariance per view."""

    def __init__(self, T, encoder_kwargs=None, proj_dim=512, hidden=512,
                 sim_w=25.0, var_w=25.0, cov_w=1.0, supervised=False, inv_on="proj", reg_on="proj",
                 projector=True):
        super().__init__(T, encoder_kwargs, proj_dim, hidden)
        self.sim_w, self.var_w, self.cov_w = sim_w, var_w, cov_w
        # where each term acts (h/z placement test): "proj" = projector output z (paper default), "emb" = encoder
        # output h. projector=False removes the projector (z = h, both terms on h).
        assert inv_on in ("proj", "emb") and reg_on in ("proj", "emb")
        self.inv_on, self.reg_on = inv_on, reg_on
        if not projector:
            self.proj = nn.Identity()
        # supervised=True (SupVICReg): the invariance pairs are ALL pairs of views of the same unit
        # (other views of the same spike and every view of the other spikes of that unit), averaged
        # over pairs; computed exactly from unit means: sum_{a != b in u} |z_a - z_b|^2
        # = 2 n_u sum_{a in u} |z_a - zbar_u|^2. Variance / covariance terms unchanged.
        # Needs batches with several spikes per unit (train.py pk=(P, K)).
        self.supervised = supervised
        self.needs_labels = supervised

    def forward(self, global_views, local_views=None, labels=None):
        h, zp = self.embed_views(global_views, local_views)
        z = zp if self.inv_on == "proj" else h                       # invariance space
        V, B, p = z.shape
        ng = len(global_views)
        if self.supervised:
            assert labels is not None, "supervised VICReg needs the unit labels of the batch"
            _, u = torch.unique(labels.to(z.device).repeat(V), return_inverse=True)
            zf = z.reshape(V * B, p)
            n = torch.zeros(int(u.max()) + 1, device=z.device).index_add_(0, u, torch.ones_like(u, dtype=zf.dtype))
            mu = torch.zeros(len(n), p, device=z.device, dtype=zf.dtype).index_add_(0, u, zf) / n[:, None]
            ss = torch.zeros_like(n).index_add_(0, u, (zf - mu[u]).square().sum(1))    # per unit
            inv = (2 * n * ss).sum() / ((n * (n - 1)).sum() * p)
        else:
            inv = torch.stack([F.mse_loss(z[i], z[j]) for i in range(ng) for j in range(V) if j != i]).mean()
        z = zp if self.reg_on == "proj" else h                       # variance / covariance space
        p = z.shape[-1]
        x = z - z.mean(1, keepdim=True)
        std = torch.sqrt(x.var(1) + 1e-4)                            # [V, p]
        var = F.relu(1 - std).mean()
        cov = torch.einsum("vbi,vbj->vij", x, x) / (B - 1)           # [V, p, p]
        off = cov - torch.diag_embed(torch.diagonal(cov, dim1=1, dim2=2))
        cov_loss = off.square().sum((1, 2)).mean() / p
        loss = self.sim_w * inv + self.var_w * var + self.cov_w * cov_loss
        return loss, dict(inv=inv.item(), var=var.item(), cov=cov_loss.item(),
                          mean_std=std.mean().item())




class SpecGateSSL(_SingleEncoder):
    """SpecGate (Eq. 7-8): multi-view MSE invariance + relative-R^2 gated
    spectral std hinge in the detached pooled eigenbasis. Zero added hyperparameters."""

    def __init__(
        self,
        T,
        encoder_kwargs=None,
        proj_dim=512,
        hidden=512,
        projector=True,
        sim_w=25.0,
        reg_w=25.0,
        gamma=1.0,
        gate_power=2.0,
        gate_pairs="gl",
        rel_norm=True,
        basis="auto",
        power_rank=128,
        power_steps=1,
    ):
        super().__init__(T, encoder_kwargs, proj_dim, hidden)
        from .losses import SpecGateLoss

        if not projector:
            self.proj = nn.Identity()
        out_dim = proj_dim if projector else self.encoder.embed_dim
        self.criterion = SpecGateLoss(
            gamma=gamma,
            gate_power=gate_power,
            gate_pairs=gate_pairs,
            rel_norm=rel_norm,
            sim_w=sim_w,
            reg_w=reg_w,
            include_invariance=True,
            basis=basis,
            dim=out_dim if basis == "power" else None,
            power_rank=power_rank,
            power_steps=power_steps,
        )

    def forward(self, global_views, local_views=None, gate_alpha=1.0):
        _, z = self.embed_views(global_views, local_views)
        return self.criterion(z, n_global=len(global_views), gate_alpha=gate_alpha, return_stats=True)


class SpecVarSSL(_SingleEncoder):
    """SpecVar (Eq. 6, Proposition 1): multi-view MSE invariance + unweighted
    spectral variance hinge ReLU(gamma - lambda_j) with phase switch at rho* = 1 - mu / 2."""

    def __init__(
        self,
        T,
        encoder_kwargs=None,
        proj_dim=512,
        hidden=512,
        projector=True,
        sim_w=25.0,
        reg_w=25.0,
        mu=1.0,
        gamma=1.0,
        basis="auto",
        power_rank=128,
        power_steps=1,
    ):
        super().__init__(T, encoder_kwargs, proj_dim, hidden)
        from .losses import SpecVarLoss

        if not projector:
            self.proj = nn.Identity()
        out_dim = proj_dim if projector else self.encoder.embed_dim
        self.criterion = SpecVarLoss(
            gamma=gamma,
            mu=mu,
            sim_w=sim_w,
            reg_w=reg_w,
            include_invariance=True,
            basis=basis,
            dim=out_dim if basis == "power" else None,
            power_rank=power_rank,
            power_steps=power_steps,
        )

    def forward(self, global_views, local_views=None):
        _, z = self.embed_views(global_views, local_views)
        return self.criterion(z, n_global=len(global_views), return_stats=True)


# SIGReg, LocaLeReg and LeJEPA live in specgate.contrib_nc.lejepa (CC BY-NC 4.0, non-commercial; derived from
# the official LeJEPA code). They are loaded lazily, so the MIT-licensed method never imports them.
_NC = ("SIGReg", "LocaLeReg", "LeJEPA")


def __getattr__(name):
    if name in _NC:
        from .contrib_nc import lejepa
        return getattr(lejepa, name)
    raise AttributeError(name)


class ArcFace(_SingleEncoder):
    """SUPERVISED reference (Deng et al. 2019, additive angular margin), not self-supervised:
    needs GT unit labels, so it is trained on separate recordings and tested on unseen units.
      projector=False  the loss acts directly on the encoder output h (the space that is clustered;
                       face-recognition convention)
      projector=True   the loss acts on z = proj(h), with the same projector as VICReg
                       (128 -> 512 -> 512 -> 512, BatchNorm); h is still what is clustered.
                       Tests whether the projector buffer helps a loss whose target geometry
                       (compact, margin-separated classes) already matches clustering.
    Every view (global and local) of a spike is classified as that spike's unit:
      L = CE( s * [cos(theta_y + m) for the true unit, cos(theta_j) otherwise] )
    with theta_j the angle between the normalised feature and the normalised class centre W_j.
    m is smaller than the face-recognition default (0.5) because many units are close to
    indistinguishable at the noise level."""

    def __init__(self, T, encoder_kwargs=None, n_classes=1000, s=30.0, m=0.2, projector=False,
                 proj_dim=512, hidden=512, center_w=0.0):
        super().__init__(T, encoder_kwargs, proj_dim, hidden)
        if not projector:
            self.proj = nn.Identity()
        d = proj_dim if projector else self.encoder.embed_dim
        self.W = nn.Parameter(torch.randn(n_classes, d) * 0.01)
        self.s, self.m = s, m
        # center_w > 0: + center_w * mean(1 - cos theta_y), theta_y measured to the DETACHED class
        # centre W_y (angular centre loss, = 1/2 |x_hat - W_hat_y|^2): pulls features towards their
        # centre without moving the centres; ArcFace alone stops pulling once the margin is met.
        self.center_w = center_w
        self.needs_labels = True

    def forward(self, global_views, local_views=None, labels=None):
        assert labels is not None, "ArcFace is supervised: it needs the unit labels of the batch"
        _, z = self.embed_views(global_views, local_views)          # [V, B, d]; z = h without projector
        V, B, d = z.shape
        y = labels.to(z.device).repeat(V)                            # view-major, as z.reshape
        cos = F.linear(F.normalize(z.reshape(V * B, d)), F.normalize(self.W))
        cos = cos.clamp(-1 + 1e-7, 1 - 1e-7)
        theta = torch.acos(cos.gather(1, y[:, None]))
        tgt = torch.where(theta + self.m < math.pi, torch.cos(theta + self.m),
                          cos.gather(1, y[:, None]) - self.m * math.sin(self.m))   # keep monotone
        logits = self.s * cos.scatter(1, y[:, None], tgt)
        loss = F.cross_entropy(logits, y)
        st = {}
        if self.center_w > 0:
            cos_c = (F.normalize(z.reshape(V * B, d)) * F.normalize(self.W)[y].detach()).sum(1)
            l_c = (1 - cos_c).mean()
            st = dict(arc=loss.item(), center=l_c.item())
            loss = loss + self.center_w * l_c
        with torch.no_grad():
            acc = (cos.argmax(1) == y).float().mean()
        return loss, dict(train_acc=acc.item(), mean_theta_deg=float(theta.mean() * 180 / math.pi), **st)


class FixedPrototypeRegression(_SingleEncoder):
    """SUPERVISED, FPR (fixed-prototype regression): every view of a spike of unit y is regressed onto
    a FIXED target vector t_y,  L = mean_a |z_a - t_{y_a}|^2 / p,  z = proj(h) (VICReg projector).
    Targets t_y ~ N(0, I_p), drawn once from a fixed generator (not learned, identical for every
    training seed), so distinct units have distinct targets (in p = 512 dims, pairwise angles ~ 90 deg)
    and the collapsed solution z = const is not a minimum. No classifier, no negatives, no
    anti-collapse term. Related: fixed classifiers (Hoffer et al. 2018), Noise As Targets
    (Bojanowski & Joulin 2017, unsupervised).
      sphere=True (FPR-sphere): targets q_u on the unit sphere, spread as uniformly as possible
      (random unit vectors, then 500 projected gradient steps on log sum exp(t q_u . q_v), t = 10;
      fixed, not learned), and z is L2-normalised: L = mean_a (1 - z_hat_a . q_{y_a})
      = 1/2 |z_hat - q_y|^2, i.e. an angular centre loss towards fixed, uniform centres."""

    def __init__(self, T, encoder_kwargs=None, n_classes=1000, proj_dim=512, hidden=512, target_seed=0,
                 sphere=False):
        super().__init__(T, encoder_kwargs, proj_dim, hidden)
        g = torch.Generator().manual_seed(target_seed)
        t = torch.randn(n_classes, proj_dim, generator=g)
        if sphere:
            t = self.uniform_sphere(t)
        self.register_buffer("targets", t)
        self.sphere = sphere
        self.needs_labels = True

    @staticmethod
    def uniform_sphere(q, steps=500, temp=10.0, lr=0.05):
        dev = "cuda" if torch.cuda.is_available() else "cpu"        # ~1 s on GPU, ~12 min on CPU
        q = F.normalize(q.to(dev), dim=1).clone().requires_grad_(True)
        opt = torch.optim.Adam([q], lr=lr)
        eye = torch.eye(len(q), dtype=torch.bool, device=dev)
        for _ in range(steps):
            qn = F.normalize(q, dim=1)
            loss = (temp * qn @ qn.t()).masked_fill(eye, float("-inf")).logsumexp(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        return F.normalize(q.detach(), dim=1).cpu()

    def forward(self, global_views, local_views=None, labels=None):
        assert labels is not None, "FPR is supervised: it needs the unit labels of the batch"
        _, z = self.embed_views(global_views, local_views)          # [V, B, p]
        V, B, p = z.shape
        y = labels.to(z.device).repeat(V)
        zf = z.reshape(V * B, p)
        if self.sphere:
            zf = F.normalize(zf, dim=1)
            loss = (1 - (zf * self.targets[y]).sum(1)).mean()
        else:
            loss = (zf - self.targets[y]).square().mean()
        with torch.no_grad():                                        # nearest target among the batch's units
            uy = torch.unique(y)
            nearest = uy[torch.cdist(zf, self.targets[uy]).argmin(1)]
            acc = (nearest == y).float().mean()
        return loss, dict(target_acc=acc.item(), mean_std=zf.std(0).mean().item())


class NAT(_SingleEncoder):
    """Noise As Targets (Bojanowski & Joulin 2017), self-supervised: every training spike i is regressed onto a
    FIXED target t_{a(i)} on the unit sphere,  L = mean over views |z_hat(aug(x_i)) - t_{a(i)}|^2,  z = proj(h).
    No negatives and no anti-collapse term: the targets are fixed and spread over the sphere, so z = const is not
    a minimum. The assignment a is re-optimised in every batch by the Hungarian algorithm (maximum total cosine
    between the mean view projection and the targets currently held by the batch), so each target keeps its
    number of spikes.
      n_targets = 0  : one target per training spike (original NAT)
      n_targets = K' : K' targets, each shared by about N / K' spikes (spikes of a target can collapse together)
    Targets: i.i.d. Gaussian directions, normalised (uniform on the sphere), fixed by target_seed."""

    def __init__(self, T, encoder_kwargs=None, n_spikes=0, train_idx=None, n_targets=0, proj_dim=64, hidden=512,
                 target_seed=0):
        super().__init__(T, encoder_kwargs, proj_dim, hidden)
        train_idx = torch.as_tensor(np.asarray(train_idx), dtype=torch.long)
        n = len(train_idx)
        nt = n if not n_targets else int(n_targets)
        g = torch.Generator().manual_seed(target_seed)
        self.register_buffer("targets", F.normalize(torch.randn(nt, proj_dim, generator=g), dim=1))
        assign = torch.full((int(n_spikes),), -1, dtype=torch.long)
        assign[train_idx[torch.randperm(n, generator=g)]] = torch.arange(n) % nt
        self.register_buffer("assign", assign)
        self.needs_index = True

    def forward(self, global_views, local_views=None, index=None):
        from scipy.optimize import linear_sum_assignment
        _, z = self.embed_views(global_views, local_views)           # [V, B, p]
        zn = F.normalize(z, dim=-1)
        idx = index.to(z.device)
        a = self.assign[idx]
        assert (a >= 0).all(), "spike without a target (not in the training split)"
        with torch.no_grad():
            zbar = F.normalize(zn.mean(0), dim=-1)
            sim = (zbar @ self.targets[a].t()).float().cpu().numpy()
            _, col = linear_sum_assignment(-sim)
            new = a[torch.as_tensor(col, device=a.device)]
            self.assign[idx] = new
        t = self.targets[new]
        loss = (zn - t.unsqueeze(0)).square().sum(-1).mean()
        with torch.no_grad():
            cos = (zn * t.unsqueeze(0)).sum(-1).mean()
        return loss, dict(cos=cos.item(), reassigned=(new != a).float().mean().item(),
                          mean_std=zn.reshape(-1, zn.shape[-1]).std(0).mean().item())


METHODS = ("specgate", "specvar", "dino", "dino-sk", "dinov2", "simclr", "dcl", "vicreg", "lejepa", "mocov3", "simclr-oracle",
           "localejepa", "arcface", "supcon", "supvicreg", "fpr", "fpr-sphere", "nat")


class MoCoV3(nn.Module):
    """MoCo v3 (Chen, Xie, He 2021) on the shared encoder: online encoder + projector + predictor,
    momentum (EMA) encoder + projector for the keys, InfoNCE over the keys of the batch
    (no queue), loss scaled by 2 * tau as described in the paper (own implementation).
    Multi-crop: queries from every view (global and local), keys from the global views of the
    momentum branch; each query is contrasted against every key view other than itself.
    Inference uses the online (base) encoder, as in MoCo v3 linear evaluation."""

    def __init__(self, T, encoder_kwargs=None, proj_dim=128, hidden=256, tau=0.2):
        super().__init__()
        import copy
        self.encoder = SpikeEncoder(T, **(encoder_kwargs or {}))
        self.proj = _projector(self.encoder.embed_dim, hidden, proj_dim)
        self.pred = nn.Sequential(nn.Linear(proj_dim, hidden), nn.BatchNorm1d(hidden), nn.GELU(),
                                  nn.Linear(hidden, proj_dim))
        self.m_encoder, self.m_proj = copy.deepcopy(self.encoder), copy.deepcopy(self.proj)
        for p in list(self.m_encoder.parameters()) + list(self.m_proj.parameters()):
            p.requires_grad = False
        self.tau = tau

    def _q(self, views):
        B = views[0][0].shape[0]
        q = self.pred(self.proj(self.encoder(*_cat_views(views))))
        return F.normalize(q, dim=-1).view(len(views), B, -1)

    def forward(self, global_views, local_views=None):
        G = len(global_views)
        q = self._q(global_views)
        if local_views:
            q = torch.cat([q, self._q(local_views)])
        with torch.no_grad():
            B = global_views[0][0].shape[0]
            k = self.m_proj(self.m_encoder(*_cat_views(global_views)))
            k = F.normalize(k, dim=-1).view(G, B, -1)
        target = torch.arange(B, device=q.device)
        loss, n, acc = 0.0, 0, 0.0
        for i in range(q.shape[0]):
            for j in range(G):
                if i == j:                                   # same global view: skip
                    continue
                logits = q[i] @ k[j].t() / self.tau
                loss = loss + F.cross_entropy(logits, target) * 2 * self.tau
                acc += (logits.argmax(1) == target).float().mean().item()
                n += 1
        return loss / n, dict(pos_retrieval_acc=acc / n)

    @torch.no_grad()
    def ema_update(self, m):
        for a, b in ((self.encoder, self.m_encoder), (self.proj, self.m_proj)):
            for p, pm in zip(a.parameters(), b.parameters()):
                pm.mul_(m).add_(p.detach(), alpha=1 - m)
            for buf, bm in zip(a.buffers(), b.buffers()):
                bm.copy_(buf)

    def cancel_prototype_grad(self):
        pass

    @property
    def inference_encoder(self):
        return self.encoder


def build_model(method, T, encoder_kwargs=None, **kw):
    if method == "dino":
        return DINO(T, encoder_kwargs, **kw)
    if method == "dino-sk":
        return DINO(T, encoder_kwargs, centering="sinkhorn", **kw)
    if method == "dinov2":                                  # Sinkhorn-Knopp + KoLeo (no iBOT masking)
        return DINO(T, encoder_kwargs, centering="sinkhorn", **{"koleo": 0.1, **kw})
    if method in ("simclr", "dcl"):
        return Contrastive(T, encoder_kwargs, **kw)
    if method == "simclr-oracle":                           # diagnostic: GT-masked false negatives
        return Contrastive(T, encoder_kwargs, oracle=True, **kw)
    if method == "mocov3":
        return MoCoV3(T, encoder_kwargs, **kw)
    if method == "specgate":
        return SpecGateSSL(T, encoder_kwargs, **kw)
    if method == "specvar":
        return SpecVarSSL(T, encoder_kwargs, **kw)
    if method == "vicreg":
        return VICReg(T, encoder_kwargs, **kw)
    if method == "lejepa":
        from .contrib_nc.lejepa import LeJEPA
        return LeJEPA(T, encoder_kwargs, **kw)
    if method == "localejepa":                              # LeJEPA with LocaLeReg (arXiv:2610.28458)
        from .contrib_nc.lejepa import LeJEPA
        return LeJEPA(T, encoder_kwargs, **{"loca_k": 4, **kw})
    if method == "arcface":                                 # supervised reference (GT labels)
        return ArcFace(T, encoder_kwargs, **kw)
    if method == "supcon":                                  # supervised contrastive (GT labels)
        return Contrastive(T, encoder_kwargs, supcon=True, **kw)
    if method == "supvicreg":                               # VICReg, invariance over same-unit pairs
        return VICReg(T, encoder_kwargs, supervised=True, **kw)
    if method == "fpr":                                     # fixed-prototype regression (GT labels)
        return FixedPrototypeRegression(T, encoder_kwargs, **kw)
    if method == "nat":                                     # Noise As Targets (unsupervised)
        return NAT(T, encoder_kwargs, **kw)
    if method == "fpr-sphere":                              # FPR, uniform targets on the sphere
        return FixedPrototypeRegression(T, encoder_kwargs, sphere=True, **kw)
    raise ValueError(method)
