"""Numerical equivalence check: our baseline losses vs the unmodified official code.

The official repositories are NOT copied into this repository. Clone them yourself at the
pinned commits (see THIRD_PARTY_NOTICES.md) and pass their paths:

    git clone https://github.com/galilai-group/lejepa            # c293d29
    git clone https://github.com/zengyi-li/NMCE-release          # b60a05e
    git clone https://github.com/facebookresearch/vicreg         # 4e12602
    python scripts/checks/check_official_equivalence.py \
        --lejepa lejepa --nmce NMCE-release --vicreg vicreg

Identical random inputs are fed to both implementations. Expected output (float32; the SIGReg check needs a GPU because the official code
hard-codes device="cuda"; the other checks run on CPU):
    SIGReg                : relative difference 0   (MINIMAL.md code block executed verbatim)
    TCR R(Z)              : relative difference 0   (official eps = our eps^2)
    MCR^2 R_c(Z, Pi)      : relative difference 0
    VICReg invariance/var : identical
    VICReg covariance     : ours = 1/2 x official (we average the covariance term over views,
                            the official code sums it over its two views)
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import re
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), 1e-12)


def check_sigreg(lejepa: Path, res: dict) -> None:
    from specgate.contrib_nc.lejepa import SIGReg as OurSIGReg

    md = (lejepa / "MINIMAL.md").read_text()
    block = re.search(r"(class SIGReg\(torch\.nn\.Module\):.*?return statistic\.mean\(\))", md, re.S).group(1)
    ns = {"torch": torch}
    exec(block, ns)
    if not torch.cuda.is_available():  # the official forward hard-codes device="cuda"
        print("SIGReg check skipped: the official MINIMAL.md SIGReg needs a CUDA device")
        return
    x = torch.randn(4, 256, 128, device="cuda")
    torch.manual_seed(1)
    a = ns["SIGReg"]().cuda()(x)
    torch.manual_seed(1)
    b = OurSIGReg().cuda()(x)
    res["SIGReg (lejepa MINIMAL.md)"] = (a.item(), b.item())


def check_coding_rate(nmce: Path, res: dict) -> None:
    NL = load_module("nmce_loss", nmce / "NMCE" / "loss.py")  # official NMCE-release/NMCE/loss.py

    ours = load_module("exp_coding_rate", REPO / "scripts/experiments/exp_coding_rate.py")
    Z = F.normalize(torch.randn(512, 128), dim=1)
    eps = 0.5
    res["TCR R(Z) (NMCE-release)"] = ((-NL.TotalCodingRate(eps=eps**2)(Z)).item(),
                                      ours.coding_rate_torch(Z, eps).item())
    Y = torch.randint(0, 10, (512,))
    Pi = torch.zeros(10, 1, 512)
    Pi[Y, 0, torch.arange(512)] = 1
    a = NL.MaximalCodingRateReduction(eps=eps**2).compute_compress_loss(Z.T, Pi)
    b = ours.coding_rate_cond_torch(Z, F.one_hot(Y, 10).float(), eps)
    res["MCR2 R_c(Z, Pi) (NMCE-release)"] = (a.item(), b.item())


def check_vicreg(vicreg: Path, res: dict) -> None:
    import torch.distributed as dist
    from specgate.models import VICReg as OurVICReg

    # main_vicreg.py imports torchvision/augmentations at module level and calls
    # torch.distributed in forward; neither is needed for the loss itself.
    for m in ["torchvision", "torchvision.datasets", "torchvision.transforms", "augmentations"]:
        sys.modules.setdefault(m, types.ModuleType(m))
    sys.modules["torchvision"].datasets = sys.modules["torchvision.datasets"]
    sys.modules["torchvision"].transforms = sys.modules["torchvision.transforms"]
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29533")
        dist.init_process_group("gloo", rank=0, world_size=1)
    sys.path.insert(0, str(vicreg))
    import main_vicreg as OV

    B, p = 256, 64
    args = argparse.Namespace(arch="resnet50", mlp=f"{p}", batch_size=B,
                              sim_coeff=25.0, std_coeff=25.0, cov_coeff=1.0)
    off = OV.VICReg(args)
    off.backbone, off.projector = nn.Identity(), nn.Identity()  # compare the loss only
    z1 = torch.randn(B, p) * 0.7
    z2 = z1 + 0.3 * torch.randn(B, p)
    a = off(z1, z2)

    ours = OurVICReg(T=61)
    ours.embed_views = lambda g, l: (torch.stack([z1, z2]), torch.stack([z1, z2]))
    b, parts = ours([None, None], [])
    res["VICReg total, V=2 (facebookresearch/vicreg)"] = (a.item(), b.item())

    def cov_term(z):
        zc = z - z.mean(0)
        return OV.off_diagonal(zc.T @ zc / (B - 1)).pow(2).sum() / p

    res["VICReg covariance term (official sum vs our mean)"] = ((cov_term(z1) + cov_term(z2)).item(), parts["cov"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lejepa", type=Path, help="clone of galilai-group/lejepa")
    ap.add_argument("--nmce", type=Path, help="clone of zengyi-li/NMCE-release")
    ap.add_argument("--vicreg", type=Path, help="clone of facebookresearch/vicreg")
    a = ap.parse_args()
    torch.manual_seed(0)
    res: dict = {}
    if a.lejepa:
        check_sigreg(a.lejepa, res)
    if a.nmce:
        check_coding_rate(a.nmce, res)
    if a.vicreg:
        check_vicreg(a.vicreg, res)
    if not res:
        ap.error("pass at least one of --lejepa / --nmce / --vicreg")
    for k, (x, y) in res.items():
        print(f"{k:52s} official={x:.6f} ours={y:.6f} reldiff={rel(x, y):.2e}")


if __name__ == "__main__":
    main()
