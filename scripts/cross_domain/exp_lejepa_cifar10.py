"""
CIFAR-10 ResNet-18 SSL comparison extending galilai-group/lejepa (MINIMAL.md).

LICENCE: this file is licensed under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/),
not under the MIT licence of the rest of SpecGate, because `MinimalSIGReg`, the projector
architecture, and training setup derive from the official LeJEPA minimal implementation
(https://github.com/galilai-group/lejepa, Balestriero & LeCun 2025, CC BY-NC 4.0).
Non-commercial use only.

Provenance: `MinimalSIGReg` is the SIGReg block of MINIMAL.md (commit c293d29) copied unchanged.
The official repository has no CIFAR-10 script (MINIMAL.md is a ViT/Imagenette recipe), so the
ResNet-18 pipeline, GPU augmentations and evaluation below are ours.

Benchmarks four 1-line anti-collapse regularisers on the exact same CIFAR-10 ResNet-18
+ 3-layer BN MLP projector (512 -> 2048 -> 2048 -> 128) + 4 symmetric augmented views:
  - sigreg   : MINIMAL.md SIGReg (knots=17, num_proj=256, lamb=0.05)
  - vicreg   : coordinate VICReg (25:25:1)
  - specvar  : unweighted spectral variance hinge (mu=1.0, no L_cov)
  - specgate : relative-R^2 spectral gate (no warmup, no L_cov)

Data: the script does not download CIFAR-10. Either run
`torchvision.datasets.CIFAR10(root=DATA_DIR, download=True)` once, or place
`cifar-10-python.tar.gz` from https://www.cs.toronto.edu/~kriz/cifar.html in `--data-dir`.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "experiments"):
    sys.path.insert(0, str(p))

from exp_projector_rank import compute_geometry_metrics  # noqa: E402

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


# ---------------------------------------------------------------------------
# Pure-Python CIFAR-10 loader (zero torchvision dependency)
# ---------------------------------------------------------------------------
def load_cifar10(data_dir: Path):
    batch_dir = data_dir / "cifar-10-batches-py"
    if not batch_dir.exists():
        tgz = data_dir / "cifar-10-python.tar.gz"
        assert tgz.exists(), f"Missing {tgz}"
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(data_dir)

    xs, ys = [], []
    for i in range(1, 6):
        with open(batch_dir / f"data_batch_{i}", "rb") as f:
            d = pickle.load(f, encoding="bytes")
        xs.append(d[b"data"])
        ys.append(np.asarray(d[b"labels"], dtype=np.int64))
    x_tr = np.concatenate(xs, axis=0).reshape(-1, 3, 32, 32)
    y_tr = np.concatenate(ys, axis=0)

    with open(batch_dir / "test_batch", "rb") as f:
        dt = pickle.load(f, encoding="bytes")
    x_te = dt[b"data"].reshape(-1, 3, 32, 32)
    y_te = np.asarray(dt[b"labels"], dtype=np.int64)
    return x_tr, y_tr, x_te, y_te


# ---------------------------------------------------------------------------
# Fast vectorized GPU multi-view augmentations (zero CPU bottleneck)
# ---------------------------------------------------------------------------
@torch.no_grad()
def gpu_augment_view(x: torch.Tensor, scale_min: float, scale_max: float,
                     color_strength: float = 0.4, gray_p: float = 0.2,
                     noise_std: float = 0.0) -> torch.Tensor:
    """x: [B, 3, 32, 32] float in [0, 1] on GPU -> augmented & normalized [B, 3, 32, 32]."""
    B, _, H, W = x.shape
    dev = x.device

    # 1. Random resized crop via affine grid_sample
    area = torch.empty(B, device=dev).uniform_(scale_min, scale_max)
    ratio = torch.exp(torch.empty(B, device=dev).uniform_(math.log(0.75), math.log(4.0 / 3.0)))
    crop_h = torch.sqrt(area / ratio).clamp(0.25, 1.0)
    crop_w = torch.sqrt(area * ratio).clamp(0.25, 1.0)
    tx = (torch.rand(B, device=dev) * 2.0 - 1.0) * (1.0 - crop_w)
    ty = (torch.rand(B, device=dev) * 2.0 - 1.0) * (1.0 - crop_h)

    # Random horizontal flip
    flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = crop_w * flip
    theta[:, 1, 1] = crop_h
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    # 2. Color jitter (brightness, contrast, saturation) with p=0.8
    apply_cj = (torch.rand(B, 1, 1, 1, device=dev) < 0.8).float()
    b_fac = 1.0 + (torch.rand(B, 1, 1, 1, device=dev) * 2.0 - 1.0) * color_strength
    c_fac = 1.0 + (torch.rand(B, 1, 1, 1, device=dev) * 2.0 - 1.0) * color_strength
    s_fac = 1.0 + (torch.rand(B, 1, 1, 1, device=dev) * 2.0 - 1.0) * color_strength

    cj = out * b_fac
    mean_img = cj.mean(dim=(2, 3), keepdim=True)
    cj = (cj - mean_img) * c_fac + mean_img
    gray_c = (0.2989 * cj[:, 0:1] + 0.5870 * cj[:, 1:2] + 0.1140 * cj[:, 2:3])
    cj = cj * s_fac + gray_c * (1.0 - s_fac)
    out = torch.where(apply_cj > 0.5, cj.clamp(0.0, 1.0), out)

    # 3. Random grayscale
    apply_gray = (torch.rand(B, 1, 1, 1, device=dev) < gray_p)
    gray = (0.2989 * out[:, 0:1] + 0.5870 * out[:, 1:2] + 0.1140 * out[:, 2:3]).expand_as(out)
    out = torch.where(apply_gray, gray, out)

    if noise_std > 0:
        out = (out + torch.randn_like(out) * noise_std).clamp(0.0, 1.0)

    mean = torch.tensor(CIFAR_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD, device=dev).view(1, 3, 1, 1)
    return (out - mean) / std


@torch.no_grad()
def normalize_clean(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(CIFAR_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


# ---------------------------------------------------------------------------
# Standard CIFAR ResNet-18 backbone
# ---------------------------------------------------------------------------
class BasicBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.shortcut = nn.Identity()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x), inplace=True)


class CIFARResNet18(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        self.layer1 = nn.Sequential(BasicBlock(width, width, 1), BasicBlock(width, width, 1))
        self.layer2 = nn.Sequential(BasicBlock(width, width * 2, 2), BasicBlock(width * 2, width * 2, 1))
        self.layer3 = nn.Sequential(BasicBlock(width * 2, width * 4, 2), BasicBlock(width * 4, width * 4, 1))
        self.layer4 = nn.Sequential(BasicBlock(width * 4, width * 8, 2), BasicBlock(width * 8, width * 8, 1))
        self.embed_dim = width * 8

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x.mean(dim=(2, 3))


# ---------------------------------------------------------------------------


def hungarian_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_pred >= 0
    if mask.sum() == 0:
        return 0.0
    yt = y_true[mask]
    yp = y_pred[mask]
    u_t = np.unique(y_true)
    u_p = np.unique(yp)
    mat = np.zeros((len(u_t), len(u_p)), dtype=np.int64)
    p_map = {v: i for i, v in enumerate(u_p)}
    t_map = {v: i for i, v in enumerate(u_t)}
    for a, b in zip(yt, yp):
        mat[t_map[a], p_map[b]] += 1
    r, c = linear_sum_assignment(-mat)
    return float(mat[r, c].sum() / len(y_true))



def eval_space(f_tr: np.ndarray, y_tr: np.ndarray, f_te: np.ndarray, y_te: np.ndarray) -> dict:
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(f_tr)
    Xte = scaler.transform(f_te)

    # 1. Linear probe
    clf = LogisticRegression(max_iter=300, C=1.0, n_jobs=4)
    clf.fit(Xtr, y_tr)
    probe = float(clf.score(Xte, y_te))

    # 2. 20-NN cosine accuracy (chunked on torch GPU if available)
    t_tr = F.normalize(torch.from_numpy(Xtr).float(), dim=-1)
    t_te = F.normalize(torch.from_numpy(Xte).float(), dim=-1)
    y_tr_t = torch.from_numpy(y_tr)
    preds = []
    for i in range(0, len(t_te), 1000):
        sim = t_te[i:i + 1000] @ t_tr.t()
        top_idx = sim.topk(20, dim=-1).indices
        votes = y_tr_t[top_idx]
        preds.append(torch.mode(votes, dim=-1).values.numpy())
    knn20 = float((np.concatenate(preds) == y_te).mean())

    # 3. PCA-10 + All-d clustering
    pca10 = PCA(n_components=10, random_state=0).fit_transform(Xte)
    pca10_s = StandardScaler().fit_transform(pca10)

    km10 = KMeans(n_clusters=10, n_init=10, random_state=0).fit_predict(pca10_s)
    km_all = KMeans(n_clusters=10, n_init=10, random_state=0).fit_predict(Xte)

    hdb = HDBSCAN(min_cluster_size=50, n_jobs=8).fit_predict(pca10_s)
    cov = float((hdb >= 0).mean())
    n_cl = int(len(set(hdb)) - (1 if -1 in hdb else 0))
    ari_nn = float(adjusted_rand_score(y_te[hdb >= 0], hdb[hdb >= 0])) if (hdb >= 0).sum() > 10 else 0.0

    geom = compute_geometry_metrics(f_te, y_te)
    return dict(
        probe=probe, knn20=knn20,
        km10_acc=hungarian_acc(y_te, km10),
        km10_ari=float(adjusted_rand_score(y_te, km10)),
        km10_nmi=float(normalized_mutual_info_score(y_te, km10)),
        km_all_acc=hungarian_acc(y_te, km_all),
        km_all_ari=float(adjusted_rand_score(y_te, km_all)),
        km_all_nmi=float(normalized_mutual_info_score(y_te, km_all)),
        hdb_acc=hungarian_acc(y_te, hdb),
        hdb_ari=float(adjusted_rand_score(y_te, hdb)),
        hdb_ari_nn=ari_nn,
        hdb_nmi=float(normalized_mutual_info_score(y_te, hdb)),
        hdb_cov=cov, hdb_ncl=n_cl,
        eff_rank=geom["eff_rank"],
        betw_std=geom["between_share_std"],
        C10=geom["C_med_pca10"],
        Call=geom["C_med_all"],
    )




class MinimalSIGReg(nn.Module):
    """Exact SIGReg from galilai-group/lejepa/MINIMAL.md."""
    def __init__(self, knots: int = 17, num_proj: int = 256):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        # proj: (V, B, D)
        proj = proj.float()
        A = torch.randn(proj.size(-1), self.num_proj, device=proj.device)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


class MinimalProjector(nn.Module):
    """Exact 3-layer BN MLP projector: 512 -> 2048 -> 2048 -> 128 (MINIMAL.md / EB-JEPA)."""
    def __init__(self, in_dim: int = 512, hidden: int = 2048, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden, bias=False),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden, bias=False),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class OfficialLeJEPAModel(nn.Module):
    def __init__(self, method: str, proj_dim: int = 128, proj_hidden: int = 2048,
                 lamb: float = 0.05, mu: float = 1.0, no_projector: bool = False):
        super().__init__()
        assert method in ("sigreg", "vicreg", "specvar", "specgate")
        self.method = method
        self.lamb = lamb
        self.mu = mu
        self.no_projector = no_projector
        self.encoder = CIFARResNet18(width=64)
        self.proj = nn.Identity() if no_projector else MinimalProjector(self.encoder.embed_dim, proj_hidden, proj_dim)
        self.sigreg = MinimalSIGReg(knots=17, num_proj=256)

    def forward(self, views: list[torch.Tensor]):
        V = len(views)
        B = views[0].shape[0]
        x_cat = torch.cat(views, dim=0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = self.encoder(x_cat)
            proj = self.proj(emb)
        z = proj.float().view(V, B, -1)
        d = z.shape[-1]

        # Exact MINIMAL.md mean-centered invariance: (z.mean(0) - z).square().mean()
        # Note: pairwise mean MSE across all V*(V-1)/2 pairs equals 2*V/(V-1) * inv_center.
        inv_center = (z.mean(dim=0, keepdim=True) - z).square().mean()

        if self.method == "sigreg":
            # In no-projector mode, ResNet-18 h is post-ReLU (>=0); centre for fair SIGReg evaluation
            z_sr = (z - z.mean(dim=1, keepdim=True)) if self.no_projector else z
            reg = self.sigreg(z_sr)
            loss = (1.0 - self.lamb) * inv_center + self.lamb * reg
            return loss, emb, {"inv": float(inv_center.item()), "reg": float(reg.item())}

        inv_pair = (2.0 * V / (V - 1)) * inv_center
        zc = z - z.mean(dim=1, keepdim=True)

        if self.method == "vicreg":
            std = torch.sqrt(zc.var(dim=1) + 1e-4)
            var_l = F.relu(1.0 - std).mean()
            cov = torch.einsum("vbi,vbj->vij", zc, zc) / (B - 1)
            off = cov - torch.diag_embed(torch.diagonal(cov, dim1=1, dim2=2))
            cov_l = off.square().sum((1, 2)).mean() / d
            loss = 25.0 * inv_pair + 25.0 * var_l + 1.0 * cov_l
            return loss, emb, {"inv": float(inv_pair.item()), "reg": float(var_l.item()), "cov": float(cov_l.item())}

        # Spectral methods in detached eigenbasis U of pooled covariance Sigma_11
        r = min(d, B - 2)
        with torch.no_grad():
            zflat = zc.reshape(V * B, d).double()
            S11 = (zflat.t() @ zflat) / (V * (B - 1))
            S11.diagonal().add_(1e-8)
            _, U_all = torch.linalg.eigh(S11)
            U = U_all[:, -r:].float()

        P = torch.einsum("vbd,dr->vbr", zc, U)
        lam = (P * P).sum(dim=1) / (B - 1)

        if self.method == "specvar":
            spec_var = F.relu(1.0 - lam).sum(dim=-1).mean() / d
            loss = 25.0 * inv_pair + (25.0 * self.mu) * spec_var
            lm = lam.mean(0).detach()
            return loss, emb, {
                "inv": float(inv_pair.item()),
                "reg": float(spec_var.item()),
                "n_act": float((lm > 0.1).sum().item()),
                "n_full": float((lm > 0.8).sum().item()),
            }

        # SpecGate (Rel-R^2 across all symmetric view pairs, zero warmup, zero L_cov)
        with torch.no_grad():
            P_det = P.detach()
            p_var = (P_det * P_det).mean(dim=1).clamp_min(1e-8)
            rhos = []
            for a in range(V):
                for b in range(a + 1, V):
                    rhos.append((P_det[a] * P_det[b]).mean(dim=0) / torch.sqrt(p_var[a] * p_var[b]))
            rho = torch.stack(rhos, dim=0).mean(dim=0)
            rho_pos = rho.clamp(0.0, 1.0)
            w = (rho_pos / rho_pos.max().clamp_min(1e-4)).pow(2)

        s = torch.sqrt(lam + 1e-4)
        spec_gate = (w.unsqueeze(0) * F.relu(1.0 - s)).sum(dim=-1).mean() / d
        loss = 25.0 * inv_pair + 25.0 * spec_gate
        return loss, emb, {
            "inv": float(inv_pair.item()),
            "reg": float(spec_gate.item()),
            "n_sig": float((w > 0.2).sum().item()),
        }


@torch.no_grad()
def extract_hz(model: OfficialLeJEPAModel, x_u8: np.ndarray, device: str, bs: int = 512):
    model.eval()
    hs, zs = [], []
    for i in range(0, len(x_u8), bs):
        xb = torch.from_numpy(x_u8[i : i + bs]).to(device, dtype=torch.float32) / 255.0
        xb = normalize_clean(xb)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.encoder(xb)
            z = model.proj(h)
        hs.append(h.float().cpu().numpy())
        zs.append(z.float().cpu().numpy())
    return np.concatenate(hs, axis=0), np.concatenate(zs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["sigreg", "vicreg", "specvar", "specgate"], required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-views", type=int, default=4)
    ap.add_argument("--proj-dim", type=int, default=128)
    ap.add_argument("--proj-hidden", type=int, default=2048)
    ap.add_argument("--no-projector", action="store_true")
    ap.add_argument("--lamb", type=float, default=0.05)
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=5e-2)
    ap.add_argument("--eval-epochs", type=str, default="10,30,60,100,200")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-dir", default="data/cifar10", help="Directory containing cifar-10-batches-py or cifar-10-python.tar.gz")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    eval_eps = {int(x) for x in args.eval_epochs.split(",") if x.strip()}

    x_tr, y_tr, x_te, y_te = load_cifar10(Path(args.data_dir))
    x_tr_t = torch.from_numpy(x_tr)
    y_tr_t = torch.from_numpy(y_tr)
    x_te_t = torch.from_numpy(x_te)
    y_te_t = torch.from_numpy(y_te)

    model = OfficialLeJEPAModel(
        args.method, proj_dim=args.proj_dim, proj_hidden=args.proj_hidden,
        lamb=args.lamb, mu=args.mu, no_projector=args.no_projector,
    ).to(device)
    probe = nn.Sequential(nn.LayerNorm(model.encoder.embed_dim), nn.Linear(model.encoder.embed_dim, 10)).to(device)

    opt = torch.optim.AdamW([
        {"params": model.parameters(), "lr": args.lr, "weight_decay": args.wd},
        {"params": probe.parameters(), "lr": 1e-3, "weight_decay": 1e-7},
    ])

    N = len(x_tr)
    steps_per_ep = N // args.batch_size
    total_steps = args.epochs * steps_per_ep
    warmup_steps = min(10 * steps_per_ep, total_steps // 10)

    print(
        f"[LeJEPA-Official] method={args.method} proj={args.proj_hidden}->{args.proj_dim} "
        f"V={args.n_views} lamb={args.lamb} mu={args.mu} ep={args.epochs} bs={args.batch_size} lr={args.lr}",
        flush=True,
    )

    history = []
    checkpoints_eval = {}
    step = 0
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        probe.train()
        perm = torch.randperm(N)
        agg = {}
        for bi in range(steps_per_ep):
            idx = perm[bi * args.batch_size : (bi + 1) * args.batch_size]
            xb = x_tr_t[idx].to(device, dtype=torch.float32, non_blocking=True) / 255.0
            yb = y_tr_t[idx].to(device, non_blocking=True)

            if step < warmup_steps:
                lr_cur = args.lr * (step + 1) / max(1, warmup_steps)
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr_cur = 1e-5 + 0.5 * (args.lr - 1e-5) * (1.0 + math.cos(math.pi * prog))
            opt.param_groups[0]["lr"] = lr_cur

            views = [gpu_augment_view(xb, 0.2, 1.0, color_strength=0.4, gray_p=0.2) for _ in range(args.n_views)]
            ssl_loss, emb, stats = model(views)
            y_rep = yb.repeat(args.n_views)
            probe_loss = F.cross_entropy(probe(emb.float().detach()), y_rep)
            loss = ssl_loss + probe_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            step += 1

            for k, v in {**stats, "loss": float(ssl_loss.item()), "probe_l": float(probe_loss.item())}.items():
                agg[k] = agg.get(k, 0.0) + v

        # Online test accuracy every epoch (exact MINIMAL.md)
        model.eval()
        probe.eval()
        correct = 0
        with torch.no_grad():
            for i in range(0, len(x_te), 512):
                xb = x_te_t[i : i + 512].to(device, dtype=torch.float32) / 255.0
                xb = normalize_clean(xb)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = model.encoder(xb)
                pred = probe(h.float()).argmax(1).cpu()
                correct += int((pred == y_te_t[i : i + 512]).sum().item())
        online_acc = correct / len(x_te)

        rec = {k: v / steps_per_ep for k, v in agg.items()}
        rec.update(epoch=ep, online_acc=online_acc, elapsed=time.time() - t0)
        history.append(rec)

        if ep in eval_eps or ep == args.epochs:
            h_tr, z_tr = extract_hz(model, x_tr, device)
            h_te, z_te = extract_hz(model, x_te, device)
            ev_h = eval_space(h_tr, y_tr, h_te, y_te)
            ev_z = eval_space(z_tr, y_tr, z_te, y_te)
            checkpoints_eval[str(ep)] = {"online_acc": online_acc, "h": ev_h, "z": ev_z}
            print(
                f"ep {ep:3d}/{args.epochs} online={online_acc:.4f} | "
                f"h: prb={ev_h['probe']:.4f} knn={ev_h['knn20']:.4f} km10={ev_h['km10_acc']:.3f} kmAll={ev_h['km_all_acc']:.3f} "
                f"hdb_ari={ev_h['hdb_ari']:.3f} r={ev_h['eff_rank']:5.1f} b={ev_h['betw_std']:.3f} C10={ev_h['C10']:.2f} | "
                f"z: prb={ev_z['probe']:.4f} knn={ev_z['knn20']:.4f} r={ev_z['eff_rank']:5.1f} b={ev_z['betw_std']:.3f} "
                f"({rec['elapsed']:.1f}s)",
                flush=True,
            )
        elif ep in (1, 5, 20, 45, 80, 150):
            print(
                f"ep {ep:3d}/{args.epochs} loss={rec['loss']:.4f} inv={rec['inv']:.4f} "
                f"reg={rec['reg']:.4f} online={online_acc:.4f} ({rec['elapsed']:.1f}s)",
                flush=True,
            )

    torch.save({"model": model.state_dict(), "args": vars(args)}, out / "checkpoint.pt")
    (out / "history.json").write_text(json.dumps(history, indent=2))
    (out / "eval_curve.json").write_text(json.dumps({"args": vars(args), "curve": checkpoints_eval}, indent=2))
    print(f"Saved {out / 'eval_curve.json'} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
