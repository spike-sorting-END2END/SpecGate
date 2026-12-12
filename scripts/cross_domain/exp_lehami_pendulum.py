"""
Actuated Pendulum World Model benchmark extending official rominay/LeHami (MIT script).

This script contains ZERO redistributed third-party code: it imports the official
`HamiltonianPredictor`, `ConvEncoder`, `MLP`, `Embedder`, `SIGReg`, and Savitzky-Golay
derivative stencils directly from your local clone of https://github.com/rominay/LeHami
(Apache-2.0, commit f90a3b1) and its submodule `third_party/leworldmodel` (MIT, commit 8edfeb3).
The training loop, the parameter-matched MLP predictor and the evaluation are ours (not the
official Hydra/Lightning `lehami/training/train.py`). Defaults reproduce the paper: 25 epochs,
batch 128, AdamW lr 2e-4, wd 1e-3 (official configuration: 35 epochs, batch 32, lr 5e-5).
Requires LeHami's own dependencies (its `builders.py` imports `stable_pretraining`).

Setup:
  git clone --recursive https://github.com/rominay/LeHami.git external/LeHami
  # Generate pendulum_swingup.h5 following rominay/LeHami's prepare_actuated_data.sh
  python scripts/cross_domain/exp_lehami_pendulum.py \
      --lehami-repo external/LeHami \
      --data data/lehami/pendulum_swingup.h5 \
      --predictor hamiltonian --reg specgate --noisy-tv none --out runs/lehami_clean_sg
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Populated at runtime in main() from --lehami-repo (Apache-2.0 / MIT upstream)
ANCHOR_OFFSET = None
CAUSAL_WINDOW = None
CENTERED_HALFWIDTH = None
p_causal_last = None
p_interp_series = None
HamiltonianPredictor = None
ConvEncoder = None
MLP = None
Embedder = None
OfficialSIGReg = None


def _load_official_lehami(lehami_repo: Path) -> None:
    """Import official LeHami & LeWorldModel components directly from a local clone."""
    global ANCHOR_OFFSET, CAUSAL_WINDOW, CENTERED_HALFWIDTH
    global p_causal_last, p_interp_series, HamiltonianPredictor
    global ConvEncoder, MLP, Embedder, OfficialSIGReg

    repo = Path(lehami_repo).resolve()
    if not repo.exists():
        raise FileNotFoundError(
            f"Official LeHami clone not found at {repo}. "
            "Clone it via: git clone --recursive https://github.com/rominay/LeHami.git"
        )
    for sub in (repo / "lehami" / "models" / "third_party" / "leworldmodel", repo / "lehami" / "models"):
        if sub.exists() and str(sub) not in sys.path:
            sys.path.insert(0, str(sub))

    from lehami.derivative import (
        ANCHOR_OFFSET as _AO,
        CAUSAL_WINDOW as _CW,
        CENTERED_HALFWIDTH as _CH,
        p_causal_last as _pcl,
        p_interp_series as _pis,
    )
    from lehami.ham_flow import HamiltonianPredictor as _HP
    from lehami.builders import ConvEncoder as _CE
    from module import Embedder as _Emb, MLP as _MLP, SIGReg as _SR

    ANCHOR_OFFSET, CAUSAL_WINDOW, CENTERED_HALFWIDTH = _AO, _CW, _CH
    p_causal_last, p_interp_series = _pcl, _pis
    HamiltonianPredictor, ConvEncoder = _HP, _CE
    MLP, Embedder, OfficialSIGReg = _MLP, _Emb, _SR


class FreeMLPPredictor(nn.Module):
    """Parameter-matched unconstrained MLP phase predictor (m1q baseline)."""

    def __init__(self, phase_dim: int = 64, action_emb_dim: int = 64, hidden_dim: int = 11458):
        super().__init__()
        self.phase_dim = phase_dim
        self.core = MLP(phase_dim + action_emb_dim, hidden_dim, phase_dim, norm_fn=nn.BatchNorm1d)

    def forward(self, x: torch.Tensor, c: torch.Tensor, h=None) -> torch.Tensor:
        B, T, D = x.shape
        xf = x.reshape(B * T, D)
        cf = c.reshape(B * T, c.shape[-1])
        return self.core(torch.cat([xf, cf], dim=-1)).view(B, T, D)


# ── Anti-collapse regularizers on z_win (B, T_win, d) ────────────────────────

def anti_collapse_loss(
    z_win: torch.Tensor,
    reg_type: str,
    sigreg_mod,
    reg_weight: float,
    specvar_mu: float = 0.5,
    gate_power: float = 2.0,
) -> tuple[torch.Tensor, dict]:
    """
    1-line anti-collapse swap on z_win: (B, T_win, d).
    Returns (weighted_reg_term, stats_dict).
    """
    z_f = z_win.float()
    B, Tw, d = z_f.shape

    if reg_type == "sigreg":
        raw = sigreg_mod(z_f.transpose(0, 1))
        return reg_weight * raw, {"reg_raw": float(raw.item())}

    if reg_type == "vicreg":
        # z_tb: (T_win, B, d)
        z_tb = z_f.transpose(0, 1)
        zc = z_tb - z_tb.mean(dim=1, keepdim=True)
        std = torch.sqrt(zc.var(dim=1) + 1e-4)
        var_loss = F.relu(1.0 - std).mean()
        cov = torch.einsum("tbi,tbj->tij", zc, zc) / (B - 1)
        off = cov - torch.diag_embed(torch.diagonal(cov, dim1=1, dim2=2))
        cov_loss = off.square().sum((1, 2)).mean() / d
        raw = var_loss + 0.04 * cov_loss
        return reg_weight * raw, {"reg_raw": float(raw.item()), "var_l": float(var_loss.item()), "cov_l": float(cov_loss.item())}

    # Spectral methods: detached eigenbasis U of pooled covariance Sigma_11
    zc = z_f - z_f.mean(dim=0, keepdim=True)  # (B, Tw, d) centred per time-step across batch
    zflat = zc.reshape(B * Tw, d)
    r = min(d, B * Tw - 2)
    with torch.no_grad():
        S11 = (zflat.double().t() @ zflat.double()) / (Tw * (B - 1))
        S11.diagonal().add_(1e-8)
        _, U_all = torch.linalg.eigh(S11)
        U = U_all[:, -r:].float()  # (d, r)

        # Temporal lag-1 cross-view correlation rho_j along each eigenmode u_j
        P_det = torch.einsum("btd,dr->btr", zc.detach(), U)  # (B, Tw, r)
        p0, p1 = P_det[:, :-1, :], P_det[:, 1:, :]           # consecutive frames
        v0 = (p0 * p0).mean(dim=(0, 1)).clamp_min(1e-8)
        v1 = (p1 * p1).mean(dim=(0, 1)).clamp_min(1e-8)
        rho = (p0 * p1).mean(dim=(0, 1)) / torch.sqrt(v0 * v1)  # (r,)
        rho_pos = rho.clamp(0.0, 1.0)
        rho_rel = rho_pos / rho_pos.max().clamp_min(1e-4)
        w = rho_rel.pow(gate_power)

    P = torch.einsum("btd,dr->btr", zc, U)  # (B, Tw, r) WITH grad
    lam = (P * P).sum(dim=0) / (B - 1)      # (Tw, r)

    if reg_type == "specvar":
        # Pure zero-gate, zero-sqrt spectral variance hinge
        raw = F.relu(1.0 - lam).sum(dim=-1).mean() / d
        lm = lam.mean(0).detach()
        return specvar_mu * raw, {
            "reg_raw": float(raw.item()),
            "n_act": float((lm > 0.1).sum().item()),
            "n_full": float((lm > 0.8).sum().item()),
            "rho_top5": float(rho[-5:].mean().item()),
        }

    if reg_type == "specgate":
        # Continuous relative temporal-R^2 gated std hinge (zero warmup, zero L_cov)
        s = torch.sqrt(lam + 1e-4)
        raw = (w.unsqueeze(0) * F.relu(1.0 - s)).sum(dim=-1).mean() / d
        lm = lam.mean(0).detach()
        return reg_weight * raw, {
            "reg_raw": float(raw.item()),
            "n_sig": float((w > 0.2).sum().item()),
            "n_act": float((lm > 0.1).sum().item()),
            "rho_top5": float(rho[-5:].mean().item()),
        }

    raise ValueError(f"Unknown reg_type={reg_type}")


# ── World Model Wrapper ──────────────────────────────────────────────────────

class OfficialLeHamiModel(nn.Module):
    def __init__(self, predictor_kind: str = "hamiltonian", latent_dim: int = 32, embed_dim: int = 192):
        super().__init__()
        self.predictor_kind = predictor_kind
        self.latent_dim = latent_dim
        phase_dim = 2 * latent_dim
        self.encoder = ConvEncoder(embed_dim=embed_dim)
        self.projector = MLP(embed_dim, 2048, latent_dim, norm_fn=nn.BatchNorm1d)
        self.action_encoder = Embedder(input_dim=1, smoothed_dim=10, emb_dim=phase_dim)
        if predictor_kind == "hamiltonian":
            self.predictor = HamiltonianPredictor(
                embed_dim=phase_dim, latent_dim=latent_dim, action_emb_dim=phase_dim,
                hidden_dim=1024, n_layers=3, dt=1.0,
                phase_space=True, separable=True, learnable_scale=True,
            )
        elif predictor_kind == "mlp":
            self.predictor = FreeMLPPredictor(
                phase_dim=phase_dim, action_emb_dim=phase_dim, hidden_dim=11458,
            )
        else:
            raise ValueError(f"Unknown predictor_kind={predictor_kind}")

    def encode_seq(self, pixels: torch.Tensor) -> torch.Tensor:
        # pixels: (B, T, 3, H, W) float normalized
        B, T = pixels.shape[:2]
        enc = self.encoder(pixels.reshape(B * T, *pixels.shape[2:]))
        z = self.projector(enc).view(B, T, self.latent_dim)
        return z


# ── Dataset + GPU Noisy-TV Compositor ────────────────────────────────────────

class PendulumClipDataset(torch.utils.data.Dataset):
    def __init__(self, pixels_all: np.ndarray, actions_all: np.ndarray,
                 ep_offset: np.ndarray, ep_len: np.ndarray,
                 ep_indices: list[int], train_frames: int = 80, num_steps: int = 14):
        self.pixels = pixels_all
        self.actions = actions_all
        self.ep_offset = ep_offset
        self.num_steps = num_steps
        self.clips = []
        max_start = train_frames - num_steps
        for ep in ep_indices:
            L = int(ep_len[ep])
            lim = min(max_start, L - num_steps)
            for s in range(0, lim + 1):
                self.clips.append((int(ep), s))

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        ep, s = self.clips[idx]
        off = int(self.ep_offset[ep]) + s
        pix = self.pixels[off : off + self.num_steps]       # (T, 64, 64, 3) uint8
        act = self.actions[off : off + self.num_steps]      # (T, 1) float32
        return torch.from_numpy(pix), torch.from_numpy(act)


def apply_noisy_tv_and_norm(
    pix_u8: torch.Tensor,
    noisy_tv: str,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    gen: torch.Generator | None = None,
    return_tv_codes: bool = False,
):
    """
    pix_u8: (B, T, H, W, 3) uint8 on device.
    If noisy_tv == 'bg8', replaces white background pixels (>240 across RGB) with
    fresh i.i.d. per-frame 8x8 macro-block RGB TV snow in [130, 255] while keeping
    the pendulum rod, bob, and pivot completely sharp and unobstructed.
    Returns (B, T, 3, H, W) ImageNet-normalized float32 tensor.
    """
    x = pix_u8.float()  # (B, T, 64, 64, 3)
    tv_codes = None
    if noisy_tv == "bg8":
        B, T, H, W, C = x.shape
        bg_mask = (pix_u8[..., 0] > 240) & (pix_u8[..., 1] > 240) & (pix_u8[..., 2] > 240)
        # 8x8 macro-blocks -> 8x8 grid of independent RGB blocks per frame
        blocks = torch.randint(130, 256, (B, T, 8, 8, 3), device=x.device, generator=gen, dtype=torch.float32)
        if return_tv_codes:
            tv_codes = blocks.reshape(B, T, -1)  # (B, T, 192)
        snow = blocks.repeat_interleave(H // 8, dim=2).repeat_interleave(W // 8, dim=3)
        x = torch.where(bg_mask.unsqueeze(-1), snow, x)
    x = x.permute(0, 1, 4, 2, 3) / 255.0
    x = (x - mean_t) / std_t
    if return_tv_codes:
        return x, tv_codes
    return x


def effective_rank(X: np.ndarray) -> float:
    Xc = X - X.mean(0, keepdims=True)
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    p = s**2
    p = p / (p.sum() + 1e-12)
    p = p[p > 1e-12]
    return float(np.exp(-(p * np.log(p)).sum()))


# ── Training + Official Test Evaluation ──────────────────────────────────────

def evaluate_model(
    model: OfficialLeHamiModel,
    pixels_all: np.ndarray,
    states_all: np.ndarray,
    actions_all: np.ndarray,
    lengths_all: np.ndarray,
    masses_all: np.ndarray,
    ep_offset: np.ndarray,
    ep_len: np.ndarray,
    train_eps: list[int],
    test_eps: list[int],
    noisy_tv: str,
    device: str,
    rollout_horizon: int = 60,
):
    model.eval()
    mean_t = torch.tensor(IMAGENET_MEAN, device=device).view(1, 1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device).view(1, 1, 3, 1, 1)
    A = ANCHOR_OFFSET  # 3
    HW = CENTERED_HALFWIDTH  # 2

    def encode_episodes(ep_list: list[int], seed: int):
        gen = torch.Generator(device=device).manual_seed(seed)
        qs, ps, sts, acts, tv_list, lms = [], [], [], [], [], []
        bs = 16
        with torch.no_grad():
            for i in range(0, len(ep_list), bs):
                batch_eps = ep_list[i : i + bs]
                pix_b = np.stack([pixels_all[ep_offset[e] : ep_offset[e] + ep_len[e]] for e in batch_eps])
                st_b = np.stack([states_all[ep_offset[e] : ep_offset[e] + ep_len[e]] for e in batch_eps])
                act_b = np.stack([actions_all[ep_offset[e] : ep_offset[e] + ep_len[e]] for e in batch_eps])
                lm_b = np.stack([[lengths_all[e], masses_all[e]] for e in batch_eps])
                pix_t = torch.from_numpy(pix_b).to(device)
                x_t, tv_c = apply_noisy_tv_and_norm(pix_t, noisy_tv, mean_t, std_t, gen=gen, return_tv_codes=True)
                q_t = model.encode_seq(x_t).float()
                p_t = p_interp_series(q_t, 1.0)
                qs.append(q_t.cpu().numpy())
                ps.append(p_t.cpu().numpy())
                sts.append(st_b)
                acts.append(act_b)
                lms.append(lm_b)
                if tv_c is not None:
                    tv_list.append(tv_c.cpu().numpy())
        Q = np.concatenate(qs, axis=0)   # (N_ep, 80, d)
        P = np.concatenate(ps, axis=0)   # (N_ep, 80, d)
        S = np.concatenate(sts, axis=0)  # (N_ep, 80, 2)
        U = np.concatenate(acts, axis=0) # (N_ep, 80, 1)
        LM = np.concatenate(lms, axis=0) # (N_ep, 2)
        TV = np.concatenate(tv_list, axis=0) if tv_list else None
        return Q, P, S, U, LM, TV

    # Encode evenly spaced subset of train episodes (210 eps covering ALL 9 (L,m) cells) + all 135 test eps
    Q_tr, P_tr, S_tr, _, LM_tr, TV_tr = encode_episodes(train_eps[::3], seed=101)
    Q_te, P_te, S_te, U_te, LM_te, TV_te = encode_episodes(test_eps, seed=2026)

    def make_targets(S):
        return np.stack([np.sin(S[..., 0]), np.cos(S[..., 0]), S[..., 1]], axis=-1)

    # Fit state probes on centered interior frames [HW : -HW]
    X_tr = np.concatenate([Q_tr[:, HW:-HW], P_tr[:, HW:-HW]], axis=-1).reshape(-1, 2 * model.latent_dim)
    Y_tr = make_targets(S_tr[:, HW:-HW]).reshape(-1, 3)
    X_te = np.concatenate([Q_te[:, HW:-HW], P_te[:, HW:-HW]], axis=-1).reshape(-1, 2 * model.latent_dim)
    Y_te = make_targets(S_te[:, HW:-HW]).reshape(-1, 3)

    scaler = StandardScaler().fit(X_tr)
    ridge = Ridge(alpha=1.0).fit(scaler.transform(X_tr), Y_tr)
    mlp = MLPRegressor(hidden_layer_sizes=(128, 128), max_iter=300, random_state=0, early_stopping=True).fit(
        scaler.transform(X_tr), Y_tr
    )

    # Encoder GT probe R^2 (k=0)
    pred_gt_r = ridge.predict(scaler.transform(X_te))
    pred_gt_m = mlp.predict(scaler.transform(X_te))
    gt_r2_ridge = float(r2_score(Y_te, pred_gt_r, multioutput="uniform_average"))
    gt_r2_mlp = float(r2_score(Y_te, pred_gt_m, multioutput="uniform_average"))
    gt_r2_theta_mlp = float(r2_score(Y_te[:, :2], pred_gt_m[:, :2], multioutput="uniform_average"))
    gt_r2_omega_mlp = float(r2_score(Y_te[:, 2], pred_gt_m[:, 2]))

    # Parameter (L, m) probe on episode-mean q
    param_probe = Ridge(alpha=1.0).fit(Q_tr[:, HW:-HW].mean(1), LM_tr)
    param_r2 = float(r2_score(LM_te, param_probe.predict(Q_te[:, HW:-HW].mean(1)), multioutput="uniform_average"))

    # TV snow leakage R^2 (on Noisy-TV: how much of random 8x8 snow is decodable from q_t)
    tv_leak_r2 = 0.0
    if TV_tr is not None and TV_te is not None:
        # Project 192-d snow onto first 16 components / corner blocks for clean scalar measure
        qtr_f = Q_tr[:, HW:-HW].reshape(-1, model.latent_dim)
        qte_f = Q_te[:, HW:-HW].reshape(-1, model.latent_dim)
        tv_tr_f = TV_tr[:, HW:-HW, :24].reshape(-1, 24)
        tv_te_f = TV_te[:, HW:-HW, :24].reshape(-1, 24)
        tv_probe = Ridge(alpha=1.0).fit(qtr_f, tv_tr_f)
        tv_leak_r2 = float(r2_score(tv_te_f, tv_probe.predict(qte_f), multioutput="uniform_average"))

    # Open-loop autoregressive rollout from causal anchor A=3 for H=60 steps on all 135 test eps
    N_te = len(test_eps)
    q_te_t = torch.from_numpy(Q_te).to(device)
    u_te_t = torch.from_numpy(U_te).to(device)
    with torch.no_grad():
        q_cur = q_te_t[:, A]
        p_cur = p_causal_last(q_te_t[:, : A + 1], 1.0)
        q_roll = [q_cur]
        p_roll = [p_cur]
        # Note: HamiltonianPredictor uses autograd.grad internally -> enable_grad inside step!
    q_cur = q_te_t[:, A].detach()
    p_cur = p_causal_last(q_te_t[:, : A + 1], 1.0).detach()
    q_roll_np = [q_cur.cpu().numpy()]
    p_roll_np = [p_cur.cpu().numpy()]
    for step in range(rollout_horizon):
        act_t = u_te_t[:, A + step : A + step + 1]
        with torch.enable_grad():
            act_emb = model.action_encoder(act_t)
            qp_in = torch.cat([q_cur, p_cur], dim=-1).unsqueeze(1).detach()
            qp_next = model.predictor(qp_in, act_emb, None).squeeze(1).detach()
        q_cur = qp_next[:, : model.latent_dim]
        p_cur = qp_next[:, model.latent_dim :]
        q_roll_np.append(q_cur.cpu().numpy())
        p_roll_np.append(p_cur.cpu().numpy())

    Q_roll = np.stack(q_roll_np, axis=1)  # (N_te, H+1, d)
    P_roll = np.stack(p_roll_np, axis=1)  # (N_te, H+1, d)

    # Latent scale & spread ratio
    q_var_gt = float(Q_te[:, HW:-HW].var()) + 1e-8
    std0 = float(Q_roll[:, 0].std()) + 1e-8

    horizons = {}
    for k in (1, 10, 20, 40, 60):
        f = A + k
        X_k = np.concatenate([Q_roll[:, k], P_roll[:, k]], axis=-1)
        Y_k = make_targets(S_te[:, f])
        pr_r = ridge.predict(scaler.transform(X_k))
        pr_m = mlp.predict(scaler.transform(X_k))
        # Angle error in radians from MLP decoded (sin, cos)
        th_pred = np.arctan2(pr_m[:, 0], pr_m[:, 1])
        th_gt = S_te[:, f, 0]
        ang_err = np.abs(np.arctan2(np.sin(th_pred - th_gt), np.cos(th_pred - th_gt)))
        lat_nmse = float(((Q_roll[:, k] - Q_te[:, f]) ** 2).mean() / q_var_gt)
        horizons[str(k)] = {
            "r2_ridge": float(r2_score(Y_k, pr_r, multioutput="uniform_average")),
            "r2_mlp": float(r2_score(Y_k, pr_m, multioutput="uniform_average")),
            "r2_theta_mlp": float(r2_score(Y_k[:, :2], pr_m[:, :2], multioutput="uniform_average")),
            "r2_omega_mlp": float(r2_score(Y_k[:, 2], pr_m[:, 2])),
            "ang_mae_rad": float(ang_err.mean()),
            "lat_nmse": lat_nmse,
            "spread_ratio": float(Q_roll[:, k].std() / std0),
        }

    q_flat = Q_te[:, HW:-HW].reshape(-1, model.latent_dim)
    p_flat = P_te[:, HW:-HW].reshape(-1, model.latent_dim)
    q_eigs = np.linalg.eigvalsh(np.cov(q_flat, rowvar=False))

    return {
        "gt_r2_ridge": gt_r2_ridge,
        "gt_r2_mlp": gt_r2_mlp,
        "gt_r2_theta_mlp": gt_r2_theta_mlp,
        "gt_r2_omega_mlp": gt_r2_omega_mlp,
        "param_r2": param_r2,
        "tv_leak_r2": tv_leak_r2,
        "eff_rank_q": effective_rank(q_flat),
        "eff_rank_p": effective_rank(p_flat),
        "n_act_q": int((q_eigs > 0.1).sum()),
        "n_full_q": int((q_eigs > 0.8).sum()),
        "std_q": float(q_flat.std()),
        "std_p": float(p_flat.std()),
        "horizons": horizons,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=None,
                    help="episode split; default: the official pendulum_swingup split in --lehami-repo")
    ap.add_argument("--predictor", choices=["hamiltonian", "mlp"], default="hamiltonian")
    ap.add_argument("--reg", choices=["sigreg", "vicreg", "specvar", "specgate"], default="sigreg")
    ap.add_argument("--noisy-tv", choices=["none", "bg8"], default="none")
    ap.add_argument("--reg-weight", type=float, default=None)
    ap.add_argument("--specvar-mu", type=float, default=0.5)
    ap.add_argument("--gate-power", type=float, default=2.0)
    ap.add_argument("--latent-dim", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lehami-repo", required=True, help="Path to local clone of https://github.com/rominay/LeHami")
    ap.add_argument("--data", required=True, help="Path to pendulum_swingup.h5 generated by rominay/LeHami")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    _load_official_lehami(Path(args.lehami_repo))
    if args.manifest is None:
        args.manifest = str(Path(args.lehami_repo) / "lehami/data/split_pendulum_swingup_episode_srnn_K80_val.15_seed42.json")

    if args.reg_weight is None:
        args.reg_weight = 0.25 if args.reg == "sigreg" else 1.0

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Load entire HDF5 dataset into RAM (~884 MB) for fast GPU training
    t0 = time.time()
    with h5py.File(args.data, "r") as f:
        pixels_all = f["pixels"][:]
        states_all = f["state"][:]
        actions_all = f["action"][:]
        ep_offset = f["ep_offset"][:]
        ep_len = f["ep_len"][:]
        lengths_all = f["length"][:]
        masses_all = f["mass"][:]

    manifest = json.loads(Path(args.manifest).read_text())
    train_eps = manifest["train_episode_indices"]
    val_eps = manifest["val_episode_indices"]
    test_eps = manifest["test_episode_indices"]
    train_frames = int(manifest["train_frames"])

    train_ds = PendulumClipDataset(pixels_all, actions_all, ep_offset, ep_len, train_eps, train_frames, 14)
    val_ds = PendulumClipDataset(pixels_all, actions_all, ep_offset, ep_len, val_eps, train_frames, 14)
    train_dl = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True
    )
    val_dl = torch.utils.data.DataLoader(
        val_ds, batch_size=128, shuffle=False, drop_last=False, num_workers=2, pin_memory=True
    )

    model = OfficialLeHamiModel(args.predictor, latent_dim=args.latent_dim, embed_dim=192).to(device)
    sigreg_mod = OfficialSIGReg(knots=17, num_proj=1024).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_pred = sum(p.numel() for p in model.predictor.parameters())
    print(
        f"[LeHami-Official] pred={args.predictor} ({n_pred:,} params, total={n_params:,}) "
        f"reg={args.reg} (w={args.reg_weight}, mu={args.specvar_mu}) noisy_tv={args.noisy_tv} "
        f"ep={args.epochs} bs={args.batch_size} train_clips={len(train_ds)} val_clips={len(val_ds)}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    warmup_ep = max(1, int(round(0.1 * args.epochs)))

    def lr_for_epoch(ep):
        if ep < warmup_ep:
            return args.lr * (ep + 1) / warmup_ep
        prog = (ep - warmup_ep) / max(1, args.epochs - warmup_ep)
        return 1e-6 + 0.5 * (args.lr - 1e-6) * (1.0 + math.cos(math.pi * prog))

    mean_t = torch.tensor(IMAGENET_MEAN, device=device).view(1, 1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device).view(1, 1, 3, 1, 1)
    A = ANCHOR_OFFSET         # 3
    HW = CENTERED_HALFWIDTH   # 2
    n_unroll = 14 - 1 - HW - A  # 8

    history = []
    best_val_pred = float("inf")
    t_train = time.time()

    for ep in range(args.epochs):
        cur_lr = lr_for_epoch(ep)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        model.train()
        agg = {}
        n_steps = 0
        for pix_u8, act in train_dl:
            pix_u8 = pix_u8.to(device, non_blocking=True)
            act = act.to(device, non_blocking=True)
            x = apply_noisy_tv_and_norm(pix_u8, args.noisy_tv, mean_t, std_t)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z = model.encode_seq(x)
            z = z.float()
            p_ref = p_interp_series(z, 1.0)
            p_anchor = p_causal_last(z[:, : A + 1], 1.0)

            q_pred = z[:, A]
            p_pred = p_anchor
            pos_loss = 0.0
            mom_loss = 0.0
            for step in range(n_unroll):
                act_emb = model.action_encoder(act[:, A + step : A + step + 1])
                qp_next = model.predictor(
                    torch.cat([q_pred, p_pred], dim=-1).unsqueeze(1), act_emb, None
                ).squeeze(1)
                q_pred = qp_next[:, : args.latent_dim]
                p_pred = qp_next[:, args.latent_dim :]
                f = A + 1 + step
                pos_loss = pos_loss + F.mse_loss(q_pred, z[:, f])
                mom_loss = mom_loss + F.mse_loss(p_pred, p_ref[:, f])
            pos_loss = pos_loss / n_unroll
            mom_loss = mom_loss / n_unroll

            z_win = z[:, HW : 14 - HW]
            reg_term, reg_stats = anti_collapse_loss(
                z_win, args.reg, sigreg_mod, args.reg_weight,
                specvar_mu=args.specvar_mu, gate_power=args.gate_power,
            )
            loss = pos_loss + mom_loss + reg_term

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            n_steps += 1
            for k, v in {
                "loss": loss.item(), "pos": pos_loss.item(), "mom": mom_loss.item(),
                "reg": reg_term.item(), "std_q": z.detach().std().item(), **reg_stats
            }.items():
                agg[k] = agg.get(k, 0.0) + float(v)

        rec = {k: v / n_steps for k, v in agg.items()}

        # Validation pred_loss every val_every epochs and on final epoch
        val_pred = float("nan")
        if (ep + 1) == args.epochs or (ep + 1) % args.val_every == 0:
            model.eval()
            val_gen = torch.Generator(device=device).manual_seed(999)
            v_pos, v_mom, v_n = 0.0, 0.0, 0
            for pix_u8, act in val_dl:
                pix_u8 = pix_u8.to(device, non_blocking=True)
                act = act.to(device, non_blocking=True)
                x = apply_noisy_tv_and_norm(pix_u8, args.noisy_tv, mean_t, std_t, gen=val_gen)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z = model.encode_seq(x).float()
                p_ref = p_interp_series(z, 1.0)
                q_pred = z[:, A].detach()
                p_pred = p_causal_last(z[:, : A + 1], 1.0).detach()
                pl, ml = 0.0, 0.0
                for step in range(n_unroll):
                    with torch.enable_grad():
                        act_emb = model.action_encoder(act[:, A + step : A + step + 1])
                        qp_next = model.predictor(
                            torch.cat([q_pred, p_pred], dim=-1).unsqueeze(1).detach(), act_emb, None
                        ).squeeze(1).detach()
                    q_pred = qp_next[:, : args.latent_dim]
                    p_pred = qp_next[:, args.latent_dim :]
                    f = A + 1 + step
                    pl += float(F.mse_loss(q_pred, z[:, f]).item())
                    ml += float(F.mse_loss(p_pred, p_ref[:, f]).item())
                v_pos += pl / n_unroll
                v_mom += ml / n_unroll
                v_n += 1
            val_pred = (v_pos + v_mom) / max(1, v_n)
            if val_pred < best_val_pred:
                best_val_pred = val_pred
                torch.save({"model": model.state_dict(), "args": vars(args), "epoch": ep + 1}, out / "best.pt")

        rec.update(epoch=ep + 1, lr=cur_lr, val_pred=val_pred, elapsed=time.time() - t_train)
        history.append(rec)

        if (ep + 1) in (1, 5, 10, 20, args.epochs) or (ep + 1) % args.val_every == 0:
            print(
                f"ep {ep+1:2d}/{args.epochs} loss={rec['loss']:.4f} pos={rec['pos']:.4f} "
                f"mom={rec['mom']:.4f} reg={rec['reg']:.4f} val_pred={val_pred:.4f} "
                f"std_q={rec['std_q']:.3f} ({rec['elapsed']:.1f}s)",
                flush=True,
            )

    torch.save({"model": model.state_dict(), "args": vars(args), "epoch": args.epochs}, out / "last.pt")
    (out / "history.json").write_text(json.dumps(history, indent=2))

    # Evaluate LAST checkpoint (and best checkpoint if different) on all 135 held-out test episodes
    ev_last = evaluate_model(
        model, pixels_all, states_all, actions_all, lengths_all, masses_all,
        ep_offset, ep_len, train_eps, test_eps, args.noisy_tv, device,
    )
    ck_best = torch.load(out / "best.pt", map_location=device, weights_only=False)
    if ck_best["epoch"] == args.epochs:
        ev_best = ev_last
    else:
        model.load_state_dict(ck_best["model"])
        ev_best = evaluate_model(
            model, pixels_all, states_all, actions_all, lengths_all, masses_all,
            ep_offset, ep_len, train_eps, test_eps, args.noisy_tv, device,
        )

    res = {"args": vars(args), "best_epoch": ck_best["epoch"], "eval_last": ev_last, "eval_best": ev_best}
    (out / "eval_results.json").write_text(json.dumps(res, indent=2))

    for tag, ev in [("LAST", ev_last), ("BEST", ev_best)]:
        h = ev["horizons"]
        print(
            f"[{tag}] pred={args.predictor:11s} reg={args.reg:8s} tv={args.noisy_tv:4s} | "
            f"GT_R2={ev['gt_r2_mlp']:.3f} (th={ev['gt_r2_theta_mlp']:.3f}, om={ev['gt_r2_omega_mlp']:.3f}) "
            f"LM_R2={ev['param_r2']:.3f} TV_leak={ev['tv_leak_r2']:.3f} | "
            f"r(q)={ev['eff_rank_q']:4.1f} n_act={ev['n_act_q']:2d} | "
            f"Rollout MLP R2: k1={h['1']['r2_mlp']:.3f} k10={h['10']['r2_mlp']:.3f} "
            f"k20={h['20']['r2_mlp']:.3f} k40={h['40']['r2_mlp']:.3f} k60={h['60']['r2_mlp']:.3f} | "
            f"MAE(rad): k1={h['1']['ang_mae_rad']:.3f} k10={h['10']['ang_mae_rad']:.3f} "
            f"k20={h['20']['ang_mae_rad']:.3f} k40={h['40']['ang_mae_rad']:.3f} | "
            f"spread@60={h['60']['spread_ratio']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
