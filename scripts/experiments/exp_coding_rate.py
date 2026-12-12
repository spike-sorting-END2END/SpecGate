"""
Coding-rate objectives under the controlled comparison (Table tab:mcr2):
  tcr   : Total Coding Rate + multi-view invariance (NMCE Stage 1, Li et al. 2022; K-free)
  mcr2  : Maximal Coding Rate Reduction (Yu et al., NeurIPS 2020) with periodic k-means pseudo-labels
  mlc   : Unsupervised Manifold Linearizing and Clustering (Ding et al., ICCV 2023) with doubly-stochastic
          soft cluster memberships (Sinkhorn-Knopp) + coding-rate reduction

All three share the exact SpikeEncoder, 3-layer projector, views, data, batch size (256), epochs (30),
and AdamW + cosine optimiser of train.py / scripts/ibl/train_ibl.py.

Usage:
  # Train one run on simulation (LV views = weak)
  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=4 python scripts/exp_coding_rate.py train \
      --dataset sim --method mcr2 --views weak --eps 0.5 --n-clusters 100 --seed 0 \
      --out runs/mcr2_weak_k100_e05_s0

  # Evaluate one or more runs (sim or ibl)
  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=4 python scripts/exp_coding_rate.py eval \
      --dataset sim runs/mcr2_weak_k100_e05_s0 ...
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from joblib import Parallel, delayed
from sklearn.cluster import HDBSCAN, KMeans, MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "experiments"):
    sys.path.insert(0, str(p))

from specgate.evaluate import collect_views, embed, unit_accuracy  # noqa: E402
from exp_coding_rate_diag import compute_all_rates  # noqa: E402
from exp_fair_eval import DEFAULT, evaluate_features, knn_scale, std_pca  # noqa: E402
from exp_loc_features import estimate_drift  # noqa: E402
from specgate.models import SpikeEncoder, _cat_views, _projector, effective_rank, sinkhorn_knopp  # noqa: E402
from specgate.data import EvalSpikeDataset, SpikeCache, SSLSpikeDataset, worker_init_fn  # noqa: E402
from specgate.train import cosine, load_encoder, to_device  # noqa: E402

VIEWS = {
    "default": None,
    "weak": dict(R_local=70.0, C_local=16, strong=dict(drift=15.0, origin_noise=4.0)),
}


# ---------------------------------------------------------------------------
# Differentiable coding-rate primitives
# ---------------------------------------------------------------------------
def coding_rate_torch(Z: torch.Tensor, eps: float) -> torch.Tensor:
    """Z: [N, d] L2-normalised rows. Returns 0.5 * log det(I_d + d / (N * eps^2) * Z^T Z)."""
    N, d = Z.shape
    Z = Z.float()
    I = torch.eye(d, device=Z.device, dtype=torch.float32)
    A = I + (d / (N * eps * eps)) * (Z.t() @ Z)
    L = torch.linalg.cholesky(A)
    return torch.log(torch.diagonal(L)).sum()


def coding_rate_cond_torch(Z: torch.Tensor, Pi: torch.Tensor, eps: float) -> torch.Tensor:
    """Z: [N, d] L2-normalised rows, Pi: [N, M] nonnegative cluster memberships (rows sum to 1).
    Returns R_c(Z, Pi, eps) = sum_j (N_j / 2N) log det(I_d + d / (N_j * eps^2) * Z^T diag(Pi_j) Z).
    """
    N, d = Z.shape
    Z = Z.float()
    Pi = Pi.float()
    Nj = Pi.sum(0)                                          # [M]
    active = Nj > 1e-3
    if not active.any():
        return torch.tensor(0.0, device=Z.device, dtype=torch.float32)
    Pi_a = Pi[:, active]                                    # [N, Ma]
    Nj_a = Nj[active]                                       # [Ma]
    scale = d / (Nj_a * eps * eps)                          # [Ma]
    # Weighted covariance per cluster: [Ma, d, d]
    C = torch.einsum("nd,nm,ne->mde", Z, Pi_a, Z) * scale[:, None, None]
    I = torch.eye(d, device=Z.device, dtype=torch.float32).unsqueeze(0)
    L = torch.linalg.cholesky(I + C)
    half_logdet = torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)   # [Ma]
    return ((Nj_a / N) * half_logdet).sum()


# ---------------------------------------------------------------------------
# Coding-rate models (shared SpikeEncoder + 3-layer projector)
# ---------------------------------------------------------------------------
class _CodingRateBase(nn.Module):
    def __init__(self, T, encoder_kwargs=None, proj_dim=128, hidden=512):
        super().__init__()
        self.encoder = SpikeEncoder(T, **(encoder_kwargs or {}))
        self.proj = _projector(self.encoder.embed_dim, hidden, proj_dim)
        self.proj_dim = proj_dim

    def embed_views(self, global_views, local_views):
        B = global_views[0][0].shape[0]
        hs = [self.encoder(*_cat_views(global_views))]
        if local_views:
            hs.append(self.encoder(*_cat_views(local_views)))
        h = torch.cat(hs, dim=0)
        z = self.proj(h)
        return h.view(-1, B, h.shape[-1]), z.view(-1, B, z.shape[-1])

    @staticmethod
    def multi_view_inv(z_norm: torch.Tensor, n_global: int) -> torch.Tensor:
        """Mean (1 - cos) between each global view and every other view (same pairs as VICReg/DINO)."""
        V = z_norm.shape[0]
        terms = [(1.0 - (z_norm[i] * z_norm[j]).sum(-1)).mean()
                 for i in range(n_global) for j in range(V) if j != i]
        return torch.stack(terms).mean()

    @property
    def inference_encoder(self):
        return self.encoder


class TCRModel(_CodingRateBase):
    """Total Coding Rate + multi-view invariance (NMCE Stage 1, Li et al. 2022; K-free).
    Loss = inv_w * L_inv - (1 / V) * sum_v R(Z^(v), eps) / d.
    Normalising R by d makes the coding-rate term O(1), independent of proj_dim."""

    def __init__(self, T, encoder_kwargs=None, proj_dim=128, hidden=512, eps=0.5, inv_w=1.0):
        super().__init__(T, encoder_kwargs, proj_dim, hidden)
        self.eps = eps
        self.inv_w = inv_w

    def forward(self, global_views, local_views):
        _, z = self.embed_views(global_views, local_views)
        zn = F.normalize(z, dim=-1)                         # [V, B, d]
        V, B, d = zn.shape
        inv = self.multi_view_inv(zn, len(global_views))
        R = torch.stack([coding_rate_torch(zn[v], self.eps) for v in range(V)]).mean()
        loss = self.inv_w * inv - R / d
        return loss, dict(inv=inv.item(), R=R.item(), R_per_d=(R / d).item())


class MCR2MultiViewModel(_CodingRateBase):
    """Self-supervised multi-view MCR^2 (Yu et al., NeurIPS 2020, Sec. 3.2; K-free, no pseudo-labels).
    Each spike's V augmented views Z_i in R^{d x V} form one class; by Sylvester's identity,
      R(Z_i, eps) = 0.5 * log det(I_V + (d / (V * eps^2)) * Z_i^T Z_i).
    Loss = -(R(Z_all, eps) - (1/B) * sum_i R(Z_i, eps)) / d.
    No pseudo-labels, no cluster count K, and no auxiliary invariance weight.
    """

    def __init__(self, T, encoder_kwargs=None, proj_dim=128, hidden=512, eps=0.5):
        super().__init__(T, encoder_kwargs, proj_dim, hidden)
        self.eps = eps

    def forward(self, global_views, local_views):
        _, z = self.embed_views(global_views, local_views)
        zn = F.normalize(z, dim=-1)                         # [V, B, d]
        V, B, d = zn.shape
        z_all = zn.reshape(V * B, d)
        R = coding_rate_torch(z_all, self.eps)
        # Per-spike view Gram matrices: [B, V, V]
        z_per_spike = zn.permute(1, 0, 2).float()           # [B, V, d]
        gram = torch.bmm(z_per_spike, z_per_spike.transpose(1, 2))
        I_v = torch.eye(V, device=z.device, dtype=torch.float32).unsqueeze(0)
        A = I_v + (d / (V * self.eps * self.eps)) * gram
        L = torch.linalg.cholesky(A)
        Rc = torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1).mean()
        dR = R - Rc
        loss = -dR / d
        with torch.no_grad():
            inv = self.multi_view_inv(zn, len(global_views))
        return loss, dict(inv=inv.item(), R=R.item(), Rc=Rc.item(), dR=dR.item())


class MCR2PseudoModel(_CodingRateBase):
    """Maximal Coding Rate Reduction (Yu et al., NeurIPS 2020) with periodic k-means pseudo-labels.
    Before warmup ends (pseudo_labels is None), runs TCR + view invariance to bootstrap clusters.
    After warmup, all V views of spike b share its pseudo-label y_b in {0..K-1}, and the loss is
      -(R(Z_all, eps) - R_c(Z_all, Pi, eps)) / d + inv_w * L_inv(Z).
    """

    def __init__(self, T, encoder_kwargs=None, proj_dim=128, hidden=512, eps=0.5, inv_w=1.0,
                 n_clusters=100):
        super().__init__(T, encoder_kwargs, proj_dim, hidden)
        self.eps = eps
        self.inv_w = inv_w
        self.n_clusters = n_clusters

    def forward(self, global_views, local_views, pseudo_y=None):
        _, z = self.embed_views(global_views, local_views)
        zn = F.normalize(z, dim=-1)                         # [V, B, d]
        V, B, d = zn.shape
        inv = self.multi_view_inv(zn, len(global_views))
        if pseudo_y is None:
            R = torch.stack([coding_rate_torch(zn[v], self.eps) for v in range(V)]).mean()
            w = max(self.inv_w, 1.0)
            loss = w * inv - R / d
            return loss, dict(inv=inv.item(), R=R.item(), Rc=0.0, dR=0.0)
        z_all = zn.reshape(V * B, d)
        y_all = pseudo_y.repeat(V)                          # [V*B]
        Pi = F.one_hot(y_all, num_classes=self.n_clusters).float()
        R = coding_rate_torch(z_all, self.eps)
        Rc = coding_rate_cond_torch(z_all, Pi, self.eps)
        dR = R - Rc
        loss = -dR / d + self.inv_w * inv
        return loss, dict(inv=inv.item(), R=R.item(), Rc=Rc.item(), dR=dR.item())


class MLCModel(_CodingRateBase):
    """Unsupervised Manifold Linearizing and Clustering (Ding et al., ICCV 2023).
    Jointly learns:
      - feature projection z = normalize(proj(h)) in S^{d-1}
      - cluster head logits(h) in R^M, mapped to doubly-stochastic memberships Q via Sinkhorn-Knopp
        (balanced soft assignments preventing trivial collapse to 1 cluster).
    Objective combines:
      - Maximal Coding Rate Reduction: -Delta R(Z, Pi, eps) / d  (with soft doubly-stochastic Pi)
      - Cross-view cluster consistency: CE(softmax(logits_v / tau_s), Q_g)  (views agree on subspace)
      - Multi-view feature invariance: inv_w * L_inv(Z)
    """

    def __init__(self, T, encoder_kwargs=None, proj_dim=128, hidden=512, eps=0.5, inv_w=1.0,
                 n_clusters=100, tau_s=0.1, tau_t=0.05, ce_w=0.5):
        super().__init__(T, encoder_kwargs, proj_dim, hidden)
        self.eps = eps
        self.inv_w = inv_w
        self.n_clusters = n_clusters
        self.tau_s = tau_s
        self.tau_t = tau_t
        self.ce_w = ce_w
        # Cluster membership head (L2-normalised prototypes like DINOHead, no EMA needed with Sinkhorn)
        self.cluster_mlp = nn.Sequential(
            nn.Linear(self.encoder.embed_dim, 256), nn.BatchNorm1d(256), nn.GELU(),
            nn.Linear(256, 64),
        )
        self.cluster_protos = nn.Parameter(torch.randn(n_clusters, 64) / math.sqrt(64))

    def cluster_logits(self, h_flat: torch.Tensor) -> torch.Tensor:
        c = F.normalize(self.cluster_mlp(h_flat), dim=-1)
        p = F.normalize(self.cluster_protos, dim=-1)
        return c @ p.t()

    def forward(self, global_views, local_views):
        h, z = self.embed_views(global_views, local_views)
        zn = F.normalize(z, dim=-1)                         # [V, B, d]
        V, B, d = zn.shape
        ng = len(global_views)

        logits = self.cluster_logits(h.reshape(V * B, -1)).view(V, B, self.n_clusters)
        with torch.no_grad():
            # Doubly-stochastic soft cluster memberships on global views via Sinkhorn-Knopp
            q_global = list(sinkhorn_knopp(logits[:ng].reshape(ng * B, -1), self.tau_t, n_iter=5).chunk(ng))
            q_mean = torch.stack(q_global, dim=0).mean(0)   # [B, M], rows sum to 1, cols ~ B/M

        # Cross-view cluster consistency (each view predicts other global view's doubly-stochastic Q)
        ce = 0.0
        n_pairs = 0
        for i in range(ng):
            for j in range(V):
                if j == i:
                    continue
                ce = ce + torch.sum(-q_global[i] * F.log_softmax(logits[j] / self.tau_s, dim=-1), dim=-1).mean()
                n_pairs += 1
        ce = ce / n_pairs

        # Coding-rate reduction using the soft memberships:
        # Use differentiable softmax probs for R_c (or doubly-stochastic q_mean repeated over V views).
        # Using q_mean (doubly-stochastic) for R_c guarantees balanced subspaces and clean encoder gradients,
        # while soft_p gradient through R_c also sharpens cluster head toward low-rank subspaces.
        soft_p = F.softmax(logits / self.tau_s, dim=-1).reshape(V * B, self.n_clusters)
        q_all = q_mean.unsqueeze(0).expand(V, B, self.n_clusters).reshape(V * B, self.n_clusters)
        # Straight-through style blend: exact doubly-stochastic values with gradient to cluster head
        Pi = 0.5 * q_all + 0.5 * soft_p

        z_all = zn.reshape(V * B, d)
        R = coding_rate_torch(z_all, self.eps)
        Rc = coding_rate_cond_torch(z_all, Pi, self.eps)
        dR = R - Rc

        inv = self.multi_view_inv(zn, ng)
        loss = -dR / d + self.inv_w * inv + self.ce_w * ce

        with torch.no_grad():
            pm = q_mean.mean(0)
            perp = torch.exp(-(pm * pm.clamp_min(1e-12).log()).sum()).item()
            used = int(torch.unique(q_mean.argmax(-1)).numel())
        return loss, dict(inv=inv.item(), ce=ce.item(), R=R.item(), Rc=Rc.item(), dR=dR.item(),
                          perp=perp, used=used)


# ---------------------------------------------------------------------------
# Pseudo-label refresher for MCR^2
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_pseudo_labels(encoder, cache, sessions, time_range, n_clusters, seed, device):
    """Embed training spikes (inference view, no aug) and assign spherical k-means pseudo-labels on GPU."""
    encoder.eval()
    ds = EvalSpikeDataset(cache, time_range=time_range, origin="com")
    wf, xy, mask, lab = collect_views(ds)
    h = embed(encoder, wf, xy, mask, device)
    X = torch.as_tensor(h, dtype=torch.float32, device=device)
    X = X - X.mean(0, keepdim=True)
    X = X / X.std(0, keepdim=True).clamp_min(1e-6)
    X = F.normalize(X, dim=-1)
    N = X.shape[0]
    g = torch.Generator(device=device).manual_seed(seed)
    # k-means++ style random init from data points
    cent = X[torch.randperm(N, generator=g, device=device)[:n_clusters]].clone()
    for _ in range(25):
        # batched argmax to keep memory small on IBL (N ~ 100k)
        assign = torch.empty(N, dtype=torch.long, device=device)
        for i in range(0, N, 8192):
            assign[i:i + 8192] = (X[i:i + 8192] @ cent.t()).argmax(1)
        new_cent = torch.zeros_like(cent)
        new_cent.index_add_(0, assign, X)
        counts = torch.bincount(assign, minlength=n_clusters)
        empty = counts == 0
        if empty.any():
            new_cent[empty] = X[torch.randint(0, N, (int(empty.sum()),), generator=g, device=device)]
        cent = F.normalize(new_cent, dim=-1)
    pred = assign.cpu().numpy()
    sc = cache.sessions[cache.session_ids[0]]
    table = np.zeros(len(sc), dtype=np.int64)
    table[lab["index"]] = pred
    encoder.train()
    return torch.as_tensor(table, dtype=torch.long, device=device)


# ---------------------------------------------------------------------------
# Training loop (identical schedule/optimiser to train.py)
# ---------------------------------------------------------------------------
def run_train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "encoder.pt").exists() and not args.retrain:
        print(f"{out} already exists; skipping")
        return

    if args.dataset == "sim":
        cache_folder = ROOT / "data" / "sim" / "drifting"
        sessions = None
        time_range = (0.0, 0.8)
    else:
        cache_folder = ROOT / "data" / "ibl"
        sessions = [0]
        time_range = None

    cache = SpikeCache(cache_folder, sessions=sessions)
    ds = SSLSpikeDataset(cache, time_range=time_range, origin="com", n_local=4, seed=args.seed,
                         **(VIEWS[args.views] or {}))
    T = cache.sessions[cache.session_ids[0]].info["T"]
    dl = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.workers, collate_fn=ds.collate_fn,
        worker_init_fn=worker_init_fn if args.workers > 0 else None,
        persistent_workers=args.workers > 0, pin_memory=(device == "cuda"),
    )

    if args.method == "tcr":
        model = TCRModel(T, proj_dim=args.proj_dim, eps=args.eps, inv_w=args.inv_w).to(device)
    elif args.method == "mcr2-mv":
        model = MCR2MultiViewModel(T, proj_dim=args.proj_dim, eps=args.eps).to(device)
    elif args.method == "mcr2":
        model = MCR2PseudoModel(T, proj_dim=args.proj_dim, eps=args.eps, inv_w=args.inv_w,
                                n_clusters=args.n_clusters).to(device)
    elif args.method == "mlc":
        model = MLCModel(T, proj_dim=args.proj_dim, eps=args.eps, inv_w=args.inv_w,
                         n_clusters=args.n_clusters, ce_w=args.ce_w).to(device)
    else:
        raise ValueError(args.method)

    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.04},
                             {"params": no_decay, "weight_decay": 0.0}], lr=5e-4)

    steps_per_epoch = len(dl)
    total = args.epochs * steps_per_epoch
    warmup_steps = 2 * steps_per_epoch

    config = dict(
        method=args.method, dataset=args.dataset, views=args.views, origin="com", frame="neuron",
        seed=args.seed, epochs=args.epochs, batch_size=args.batch_size, lr=5e-4,
        proj_dim=args.proj_dim, eps=args.eps, inv_w=args.inv_w, n_clusters=args.n_clusters,
        ce_w=args.ce_w, mcr2_warmup=args.mcr2_warmup, mcr2_refresh=args.mcr2_refresh,
        T=T, cache=str(cache_folder), encoder_kwargs={}, n_train_spikes=len(ds),
        view_kwargs=VIEWS[args.views] or {},
    )
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"[{args.method}/{args.dataset}/{args.views}] K={args.n_clusters} eps={args.eps} inv_w={args.inv_w} "
          f"seed={args.seed} ({len(ds)} spikes, {steps_per_epoch} steps/ep on {device})", flush=True)

    pseudo_table = None
    history, step = [], 0
    for ep in range(args.epochs):
        if args.method == "mcr2" and ep >= args.mcr2_warmup and (ep - args.mcr2_warmup) % args.mcr2_refresh == 0:
            pseudo_table = compute_pseudo_labels(
                model.inference_encoder, cache, sessions, time_range, args.n_clusters, args.seed + ep, device
            )
            print(f"  [mcr2] refreshed {args.n_clusters} pseudo-labels at epoch {ep + 1}", flush=True)

        model.train()
        t0, agg = time.time(), {}
        for batch in dl:
            g = to_device(batch["global_views"], device)
            l = to_device(batch["local_views"], device)
            cur_lr = cosine(step, total, 5e-4, 1e-6, warmup_steps)
            for grp in opt.param_groups:
                grp["lr"] = cur_lr

            if args.method == "mcr2":
                py = pseudo_table[batch["index"].to(device)] if pseudo_table is not None else None
                loss, stats = model(g, l, pseudo_y=py)
            else:
                loss, stats = model(g, l)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 3.0)
            opt.step()
            step += 1

            stats["loss"] = loss.item()
            for k, v in stats.items():
                agg[k] = agg.get(k, 0.0) + float(v)

        rec = {k: v / steps_per_epoch for k, v in agg.items()}
        enc = model.inference_encoder
        enc.eval()
        rec["eff_rank"] = effective_rank(enc(*g[0]))
        enc.train()
        rec.update(epoch=ep + 1, lr=cur_lr, seconds=time.time() - t0)
        if (ep + 1) in (1, 5, 10, 15, 20, 25, args.epochs):
            msg = "  ".join(f"{k} {v:.3f}" for k, v in rec.items() if k != "epoch")
            print(f"epoch {ep + 1:3d}  {msg}", flush=True)
        history.append(rec)

    lin = [m for m in model.proj if isinstance(m, nn.Linear)]
    ck = dict(
        encoder=model.inference_encoder.state_dict(),
        proj=model.proj.state_dict(),
        proj_shape=(lin[0].in_features, lin[0].out_features, lin[-1].out_features),
        config=config, epoch=args.epochs,
    )
    torch.save(ck, out / "encoder.pt")
    (out / "history.json").write_text(json.dumps(history, indent=2, default=float))
    print(f"Saved {out / 'encoder.pt'}", flush=True)


# ---------------------------------------------------------------------------
# Evaluation (exact protocol of Table 1 and Table tab:mcr2)
# ---------------------------------------------------------------------------
def eval_sim_run(run_path: Path, wf, xy, mask, y, L, rand_mask, device):
    enc, cfg = load_encoder(str(run_path / "encoder.pt"), device)
    h = np.asarray(embed(enc, wf, xy, mask, device), dtype=np.float64)

    # 1. Linear probe (exact exp_linear_probe.py protocol: raw h, random 50/50 split)
    H_std = StandardScaler().fit_transform(h)
    probe_acc = float(LogisticRegression(max_iter=3000).fit(H_std[rand_mask], y[rand_mask]).score(H_std[~rand_mask], y[~rand_mask]))

    # 2. PCA-10 standardised (clustering space)
    Ep = std_pca(h)

    # 3. HDBSCAN default (K unknown) on h alone and +loc (fixed s_L = 5 um, exact loc_fixed_scale.py)
    Lc = L - L.mean(0)
    sE = knn_scale(Ep)
    X_loc = np.concatenate([Ep / sE, Lc / 5.0], axis=1)

    lab_hdb = HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(Ep)
    hdb_units = int((unit_accuracy(y, lab_hdb) >= 0.8).sum())

    lab_loc = HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(X_loc)
    loc_units = int((unit_accuracy(y, lab_loc) >= 0.8).sum())

    # 4. k-means (K=100) and GMM (K=100) on PCA-10
    K = len(np.unique(y))
    km_lab = KMeans(n_clusters=K, n_init=10, random_state=0).fit_predict(Ep)
    km_units = int((unit_accuracy(y, km_lab) >= 0.8).sum())

    gmm_lab = GaussianMixture(K, covariance_type="full", random_state=0, reg_covar=1e-4).fit_predict(Ep)
    gmm_units = int((unit_accuracy(y, gmm_lab) >= 0.8).sum())

    # 5. Diagnostic coding-rate reduction Delta R
    rates = compute_all_rates(h, y)

    out = dict(
        name=run_path.name, config=cfg,
        probe=probe_acc, gmm=gmm_units, kmeans=km_units,
        hdb=hdb_units, hdb_loc=loc_units, rates=rates,
    )
    (run_path / "hdb_eval.json").write_text(json.dumps(out, indent=2, default=float))
    return out


def eval_ibl_run(run_path: Path, wf, xy, mask, y, L, device):
    from eval_ibl import p1 as eval_p1
    enc, cfg = load_encoder(str(run_path / "encoder.pt"), device)
    h = np.asarray(embed(enc, wf, xy, mask, device), dtype=np.float64)
    Ep = std_pca(h)

    # P1 (CEED 10 units, K given)
    p1_res = eval_p1(h, y)

    # HDBSCAN default (K unknown) on h alone and +loc (fixed s_L = 5 um)
    Lc = L - L.mean(0)
    sE = knn_scale(Ep)
    X_loc = np.concatenate([Ep / sE, Lc / 5.0], axis=1)

    lab_hdb = HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(Ep)
    hdb_units = int((unit_accuracy(y, lab_hdb) >= 0.8).sum())

    lab_loc = HDBSCAN(min_cluster_size=DEFAULT[0]).fit_predict(X_loc)
    loc_units = int((unit_accuracy(y, lab_loc) >= 0.8).sum())

    # k-means (K=400) on PCA-10
    K = len(np.unique(y))
    km_lab = KMeans(n_clusters=K, n_init=3, random_state=0).fit_predict(Ep)
    km_units = int((unit_accuracy(y, km_lab) >= 0.8).sum())

    # Diagnostic Delta R on IBL
    rates = compute_all_rates(h, y)

    out = dict(
        name=run_path.name, config=cfg,
        p1_ari=p1_res["gmm_ari"], kmeans=km_units,
        hdb=hdb_units, hdb_loc=loc_units, rates=rates,
    )
    (run_path / "hdb_eval.json").write_text(json.dumps(out, indent=2, default=float))
    return out


def run_eval(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    paths = [Path(p) for p in args.runs if (Path(p) / "encoder.pt").exists()]
    if args.dataset == "sim":
        cache = SpikeCache(ROOT / "data" / "sim" / "drifting")
        sc = cache.sessions[cache.session_ids[0]]
        wf, xy, mask, lab = collect_views(EvalSpikeDataset(cache, origin="com"), max_n=20000)
        idx, y = lab["index"], lab["global_id"]
        com = np.asarray(sc.loc_com).copy()
        com[:, 1] -= estimate_drift(com[:, 1], np.asarray(sc.amp), np.asarray(sc.frame))
        L = com[idx]
        rng = np.random.default_rng(0)
        rand_mask = np.zeros(len(y), bool)
        for u in np.unique(y):
            i = np.flatnonzero(y == u)
            rand_mask[rng.permutation(i)[: len(i) // 2]] = True
        for p in paths:
            r = eval_sim_run(p, wf, xy, mask, y, L, rand_mask, device)
            print(f"[SIM] {r['name']:36s} probe={r['probe']:.3f} GMM={r['gmm']:3d} KM={r['kmeans']:3d} "
                  f"HDB={r['hdb']:3d} +loc={r['hdb_loc']:3d} "
                  f"dR(h,.5)={r['rates']['h_centered_l2']['eps0.5']['dR']:6.2f} "
                  f"dR(p10,.5)={r['rates']['pca10_l2']['eps0.5']['dR']:5.2f}", flush=True)
    else:
        ic = SpikeCache(ROOT / "data" / "ibl", sessions=[2])
        isc = ic.sessions[2]
        y, L = np.asarray(isc.global_id), np.asarray(isc.loc_com, np.float64)
        wf, xy, mask, _ = collect_views(EvalSpikeDataset(ic, origin="com"))
        for p in paths:
            r = eval_ibl_run(p, wf, xy, mask, y, L, device)
            print(f"[IBL] {r['name']:36s} P1={r['p1_ari']:.3f} KM={r['kmeans']:3d} "
                  f"HDB={r['hdb']:3d} +loc={r['hdb_loc']:3d} "
                  f"dR(h,.5)={r['rates']['h_centered_l2']['eps0.5']['dR']:6.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--dataset", choices=["sim", "ibl"], required=True)
    tr.add_argument("--method", choices=["tcr", "mcr2-mv", "mcr2", "mlc"], required=True)
    tr.add_argument("--views", choices=["default", "weak"], default="weak")
    tr.add_argument("--eps", type=float, default=0.5)
    tr.add_argument("--inv-w", type=float, default=1.0)
    tr.add_argument("--ce-w", type=float, default=0.5)
    tr.add_argument("--n-clusters", type=int, default=100)
    tr.add_argument("--proj-dim", type=int, default=128)
    tr.add_argument("--mcr2-warmup", type=int, default=3)
    tr.add_argument("--mcr2-refresh", type=int, default=2)
    tr.add_argument("--epochs", type=int, default=30)
    tr.add_argument("--batch-size", type=int, default=256)
    tr.add_argument("--workers", type=int, default=4)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--device", default=None)
    tr.add_argument("--out", required=True)
    tr.add_argument("--retrain", action="store_true")

    ev = sub.add_parser("eval")
    ev.add_argument("--dataset", choices=["sim", "ibl"], required=True)
    ev.add_argument("--device", default=None)
    ev.add_argument("runs", nargs="+")

    args = ap.parse_args()
    if args.cmd == "train":
        run_train(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
