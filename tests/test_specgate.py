"""Unit tests for the MIT-licensed core `specgate` package."""
import sys

import pytest
import torch

import specgate
from specgate import (
    FrobSpecLoss,
    OnlineBlockPowerBasis,
    SpecGateLoss,
    SpecVarLoss,
    SpikeEncoder,
    build_model,
    compute_eigenbasis,
    relative_r2_weights,
    specgate_loss,
    specvar_loss,
)


def test_mit_core_does_not_import_contrib_nc():
    """Importing specgate and building MIT methods must never import CC BY-NC contrib_nc."""
    assert "specgate.contrib_nc.lejepa" not in sys.modules
    _ = SpecGateLoss()
    _ = SpecVarLoss()
    _ = build_model("specgate", T=41)
    assert "specgate.contrib_nc.lejepa" not in sys.modules


def test_dual_gram_matches_exact_eigh():
    """Exact Dual-Gram eigenbasis must match d x d eigh in both eigenvalues and SpecGate loss."""
    torch.manual_seed(0)
    V, B, d = 2, 24, 64  # d > V * B triggers dual_gram in auto mode
    z_sig = torch.randn(1, B, 8)
    z = torch.cat([z_sig.expand(V, B, 8) + 0.1 * torch.randn(V, B, 8),
                   0.3 * torch.randn(V, B, d - 8)], dim=-1)

    z1 = z.clone().requires_grad_(True)
    z2 = z.clone().requires_grad_(True)
    l_eigh = SpecGateLoss(basis="eigh")(z1, n_global=1)
    l_gram = SpecGateLoss(basis="dual_gram")(z2, n_global=1)
    l_auto = SpecGateLoss(basis="auto")(z.clone(), n_global=1)

    assert torch.allclose(l_eigh, l_gram, atol=1e-4, rtol=1e-4)
    assert torch.allclose(l_gram, l_auto, atol=1e-5, rtol=1e-5)

    l_eigh.backward()
    l_gram.backward()
    assert torch.allclose(z1.grad, z2.grad, atol=1e-4, rtol=1e-4)


def test_specgate_suppresses_noise_modes_and_backprops():
    """Relative-R^2 weights must be ~1 on cross-view signal modes and ~0 on i.i.d. noise modes."""
    torch.manual_seed(42)
    V, B, d, k = 4, 128, 32, 6
    shared = torch.randn(1, B, k) * 2.0
    z_sig = shared.expand(V, B, k) + 0.05 * torch.randn(V, B, k)
    z_noise = 0.5 * torch.randn(V, B, d - k)
    z = torch.cat([z_sig, z_noise], dim=-1).requires_grad_(True)

    zc = z.detach() - z.detach().mean(dim=1, keepdim=True)
    U = compute_eigenbasis(zc, mode="eigh")
    w, rho = relative_r2_weights(zc, U, n_global=2)

    # Top-k modes carry shared signal (w ~ 1), remaining modes carry noise (w << 0.1)
    assert w[-k:].mean().item() > 0.90
    assert w[:-k].mean().item() < 0.05

    crit = SpecGateLoss(include_invariance=True)
    loss, stats = crit(z, n_global=2, return_stats=True)
    assert torch.isfinite(loss)
    loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()
    assert stats["n_sig"] >= k - 1


def test_specvar_threshold_and_gradients():
    """SpecVarLoss must run cleanly for both 2-D and 3-D inputs and have finite gradients."""
    torch.manual_seed(7)
    z = torch.randn(4, 64, 32, requires_grad=True)
    crit = SpecVarLoss(mu=0.8, include_invariance=True)
    loss, stats = crit(z, n_global=2, return_stats=True)
    assert torch.isfinite(loss)
    loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()
    assert "n_full" in stats and "n_act" in stats

    # Functional helpers
    z2 = torch.randn(2, 32, 16, requires_grad=True)
    assert torch.isfinite(specgate_loss(z2, n_global=1))
    assert torch.isfinite(specvar_loss(z2))


def test_online_block_power_subspace_convergence():
    """OnlineBlockPowerBasis must stay orthonormal and recover the leading signal subspace."""
    torch.manual_seed(1)
    V, B, d, r = 2, 64, 96, 16
    # Low-rank ground-truth covariance spanned by 8 orthonormal vectors
    Q_true, _ = torch.linalg.qr(torch.randn(d, 8))
    tracker = OnlineBlockPowerBasis(dim=d, rank=r, n_power=2, warmup_power=6)

    for _ in range(10):
        coeff = torch.randn(V * B, 8) * 3.0
        z = (coeff @ Q_true.t() + 0.1 * torch.randn(V * B, d)).view(V, B, d)
        zc = z - z.mean(dim=1, keepdim=True)
        U = tracker.update(zc)

    # Check orthonormality: U^T U == I_r
    eye_err = (U.t() @ U - torch.eye(r)).abs().max().item()
    assert eye_err < 1e-4

    # Check top-8 signal subspace overlap ~ 1.0
    proj_norm = (Q_true.t() @ U).square().sum().item() / 8.0
    assert proj_norm > 0.99

    # End-to-end SpecGateLoss with basis="power"
    crit = SpecGateLoss(basis="power", dim=d, power_rank=r, include_invariance=True)
    z_in = torch.randn(2, 32, d, requires_grad=True)
    loss = crit(z_in, n_global=1)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(z_in.grad).all()


def test_frobspec_exact_and_sketch():
    """FrobSpecLoss exact and sketch modes must be finite and backprop cleanly."""
    torch.manual_seed(3)
    for d in (16, 80):  # exercises both B > d and d >= B branches
        z = torch.randn(2, 48, d, requires_grad=True)
        l_ex = FrobSpecLoss(mode="exact")(z)
        l_ex.backward()
        assert torch.isfinite(l_ex) and torch.isfinite(z.grad).all()

        z2 = torch.randn(2, 48, d, requires_grad=True)
        l_sk = FrobSpecLoss(mode="sketch", n_probes=32)(z2)
        l_sk.backward()
        assert torch.isfinite(l_sk) and torch.isfinite(z2.grad).all()


@pytest.mark.parametrize("out_dim", [None, 16, 128, 256])
def test_spike_encoder_decoupled_out_dim(out_dim):
    """SpikeEncoder must support decoupled output width d_h while keeping backbone width fixed."""
    torch.manual_seed(0)
    B, C, T = 8, 12, 41
    enc = SpikeEncoder(T=T, d=128, depth=2, heads=4, ff=256, out_dim=out_dim)
    wf = torch.randn(B, T, C)
    xy = torch.randn(B, C, 2)
    mask = torch.ones(B, C, dtype=torch.bool)
    h = enc(wf, xy, mask)
    expected = 128 if out_dim is None else out_dim
    assert h.shape == (B, expected)
    assert enc.embed_dim == expected
