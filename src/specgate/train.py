"""
Self-supervised training of the shared spike encoder (methods: models.METHODS).

  python train.py --cache stageA/drifting --origin com  --method dino   --out runs/dino_com
  python train.py --cache stageA/drifting --origin com  --method simclr --out runs/simclr_com
  python train.py --cache stageA/drifting --origin com  --method lejepa --lamb 0.05 --out runs/lejepa_com

Every method sees the same views (2 global + n_local local views per spike) and the same
optimiser; only the objective differs. Method-specific options are ignored by other methods.

The augmentation frame follows from --origin (spike_dataset.frame_for): peak -> coordinates
fixed, drift slides the field; com / mono -> coordinates move with the field + origin_noise.

Trains on the first 80% of every session (time split); evaluation uses the rest.
Logs DINO collapse diagnostics every epoch:
  teacher_entropy  (close to log K  -> outputs ~uniform, collapse towards uniform)
  proto_perplexity (effective number of prototypes used across the batch; ~1 -> one-prototype collapse)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .models import METHODS, build_model, effective_rank
from .data import SpikeCache, SSLSpikeDataset, worker_init_fn


def cosine(step, total, start, end, warmup=0):
    """Linear warm-up from 0 to `start` over `warmup` steps, then cosine from `start` to `end`."""
    if step < warmup:
        return start * (step + 1) / warmup
    p = (step - warmup) / max(total - warmup, 1)
    return end + (start - end) * 0.5 * (1 + math.cos(math.pi * p))


def to_device(views, device):
    return [tuple(t.to(device, non_blocking=True) for t in v) for v in views]


class PKBatchSampler(torch.utils.data.Sampler):
    """Batches of P units x K spikes (supervised losses whose positives are other spikes of the same
    unit: supcon, supvicreg). Units drawn uniformly among those with >= K spikes, spikes without
    replacement within a unit; n_batches per epoch (= len(dataset) // (P K), as for random batches)."""

    def __init__(self, units, P, K, n_batches, seed=0):
        self.P, self.K, self.n_batches, self.seed, self.epoch = P, K, n_batches, seed, 0
        units = np.asarray(units)
        groups = {u: np.where(units == u)[0] for u in np.unique(units)}
        self.groups = [g for g in groups.values() if len(g) >= K]
        assert len(self.groups) >= P, (len(self.groups), P)

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        self.epoch += 1
        for _ in range(self.n_batches):
            us = rng.choice(len(self.groups), self.P, replace=False)
            yield np.concatenate([rng.choice(self.groups[u], self.K, replace=False) for u in us]).tolist()


def train(cache_folder, out, method="specgate", origin="com", epochs=30, batch_size=256, lr=5e-4,
          weight_decay=0.04, warmup_epochs=2, ema_start=0.996, freeze_proto_epochs=1,
          K=256, tau_t=0.04, tau_t_start=None, tau_t_warmup_epochs=0, center_momentum=0.9,
          tau_s=0.1, tau=0.1, tau_plus=0.01, lamb=0.05, sigreg_on="proj", proj_dim=None, no_projector=False,
          n_local=4, num_workers=4, device=None,
          encoder_kwargs=None, sessions=None, eval_fn=None, eval_every=5, keep_every=0, seed=0,
          view_kwargs=None, tau_moco=0.2, loca_k=4, time_range=(0.0, 0.8), arc_s=30.0, arc_m=0.2, arc_proj=False,
          arc_center=0.0, pk=None, units=None, frac=None, nat_targets=0, inv_on="proj", reg_on="proj",
          init=None, init_proj=True, max_steps=None):
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    cache = SpikeCache(cache_folder, sessions=sessions)
    ds = SSLSpikeDataset(cache, time_range=time_range, origin=origin, n_local=n_local, seed=seed, units=units, frac=frac,
                         **(view_kwargs or {}))
    frame = ds.gen_kwargs["frame"]
    T = cache.sessions[cache.session_ids[0]].info["T"]
    loader_kw = dict(num_workers=num_workers, collate_fn=ds.collate_fn,
                     worker_init_fn=worker_init_fn if num_workers > 0 else None,
                     persistent_workers=num_workers > 0, pin_memory=device == "cuda")
    if pk is not None:                                       # P units x K spikes per batch
        P, Kpk = pk
        assert P * Kpk == batch_size, (pk, batch_size)
        units = np.array([cache.sessions[int(s)].global_id[int(i)] for s, i in ds.index])
        dl = DataLoader(ds, batch_sampler=PKBatchSampler(units, P, Kpk, len(ds) // batch_size, seed),
                        **loader_kw)
    else:
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True, **loader_kw)

    # teacher temperature: linear warm-up tau_t_start -> tau_t over tau_t_warmup_epochs (DINO)
    tau_t_start = tau_t if tau_t_start is None else tau_t_start
    kw = {"dino": dict(K=K, tau_t=tau_t_start, tau_s=tau_s, center_momentum=center_momentum),
          "dino-sk": dict(K=K, tau_t=tau_t_start, tau_s=tau_s),
          "dinov2": dict(K=K, tau_t=tau_t_start, tau_s=tau_s),
          "simclr": dict(tau=tau, tau_plus=0.0),
          "simclr-oracle": dict(tau=tau, tau_plus=0.0),
          "mocov3": dict(tau=tau_moco),
          "dcl": dict(tau=tau, tau_plus=tau_plus),
          "specgate": dict(projector=not no_projector),
          "specvar": dict(projector=not no_projector),
          "vicreg": dict(inv_on=inv_on, reg_on=reg_on, projector=not no_projector),
          "lejepa": dict(lamb=lamb, sigreg_on=sigreg_on, projector=not no_projector, inv_on=inv_on),
          "localejepa": dict(lamb=lamb, loca_k=loca_k),
          "arcface": dict(s=arc_s, m=arc_m, projector=arc_proj, center_w=arc_center),
          "supcon": dict(tau=tau),
          "supvicreg": {},
          "fpr": {},
          "fpr-sphere": {},
          "nat": dict(n_targets=nat_targets)}[method]
    if method == "nat":                                      # one target table over the training spikes
        assert len(cache.sessions) == 1, "NAT: spike indices are per session; use one session"
        kw.update(n_spikes=len(cache.sessions[cache.session_ids[0]]), train_idx=ds.index[:, 1])
    if method in ("arcface", "fpr", "fpr-sphere"):           # supervised: one class / target per GT unit id
        kw["n_classes"] = int(max(np.max(sc.global_id) for sc in cache.sessions.values())) + 1
    if proj_dim is not None and method not in ("dino", "dino-sk", "dinov2"):
        kw["proj_dim"] = proj_dim
    model = build_model(method, T, encoder_kwargs, **kw).to(device)
    if init is not None:                                     # start from a pretrained checkpoint (fine-tuning)
        ck0 = torch.load(init, map_location=device)
        model.inference_encoder.load_state_dict(ck0["encoder"])
        if init_proj and "proj" in ck0 and hasattr(model, "proj"):
            model.proj.load_state_dict(ck0["proj"])
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr)

    steps_per_epoch = len(dl)
    if max_steps is not None:                                # exact step budget: the last epoch is cut short
        epochs = -(-max_steps // steps_per_epoch)
    total = epochs * steps_per_epoch if max_steps is None else max_steps
    config = dict(method=method, origin=origin, frame=frame, seed=seed, epochs=epochs, batch_size=batch_size, lr=lr,
                  model_kwargs={k: v for k, v in kw.items() if k != "train_idx"}, tau_t_final=tau_t, tau_t_warmup_epochs=tau_t_warmup_epochs,
                  n_local=n_local, T=T, cache=str(cache_folder),
                  encoder_kwargs=encoder_kwargs or {}, n_train_spikes=len(ds),
                  view_kwargs=view_kwargs or {}, pk=pk,
                  n_train_units=None if units is None else int(len(np.unique(units))), frac=frac,
                  init=None if init is None else str(init), init_proj=bool(init_proj), warmup_epochs=warmup_epochs,
                  max_steps=max_steps)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"[{method}/{origin}/{frame}] {len(ds)} training spikes, {steps_per_epoch} steps/epoch on {device}")

    history, step = [], 0
    for ep in range(epochs):
        model.train()
        t0, agg = time.time(), {}
        for batch in dl:
            g = to_device(batch["global_views"], device)
            l = to_device(batch["local_views"], device)
            cur_lr = cosine(step, total, lr, 1e-6, warmup_epochs * steps_per_epoch)
            for grp in opt.param_groups:
                grp["lr"] = cur_lr
            if hasattr(model, "tau_t"):
                w = min(1.0, step / max(tau_t_warmup_epochs * steps_per_epoch, 1))
                model.tau_t = tau_t_start + (tau_t - tau_t_start) * w

            if getattr(model, "needs_index", False):           # nat: per-spike targets
                loss, stats = model(g, l, index=batch["index"].to(device))
            elif getattr(model, "needs_labels", False):          # simclr-oracle, arcface (GT labels)
                loss, stats = model(g, l, labels=batch["global_id"].to(device))
            else:
                loss, stats = model(g, l)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if ep < freeze_proto_epochs:
                model.cancel_prototype_grad()
            torch.nn.utils.clip_grad_norm_(params, 3.0)
            opt.step()
            model.ema_update(cosine(step, total, ema_start, 1.0))
            step += 1

            stats["loss"] = loss.item()
            for k, v in stats.items():
                agg[k] = agg.get(k, 0.0) + float(v)
            if step >= total:
                break
        rec = {k: v / steps_per_epoch for k, v in agg.items()}
        # dimensional collapse check on the last batch (teacher encoder = inference encoder)
        enc = model.inference_encoder
        enc.eval()
        rec["eff_rank"] = effective_rank(enc(*g[0]))
        enc.train()
        rec.update(epoch=ep + 1, lr=cur_lr, seconds=time.time() - t0)
        msg = "  ".join(f"{k} {v:.3f}" for k, v in rec.items() if k not in ("epoch",))
        print(f"epoch {ep + 1:3d}  {msg}")

        if eval_fn is not None and ((ep + 1) % eval_every == 0 or ep + 1 == epochs):
            rec["eval"] = eval_fn(model.inference_encoder)
        history.append(rec)
        ck = dict(encoder=model.inference_encoder.state_dict(), config=config, epoch=ep + 1)
        if hasattr(model, "teacher"):
            ck["head"] = model.teacher.head.state_dict()     # prototypes, for assignment analysis
        if hasattr(model, "proj") and not isinstance(model.proj, torch.nn.Identity):
            # projector, to analyse the space the loss acts on
            lin = [l for l in model.proj if isinstance(l, torch.nn.Linear)]
            ck["proj"] = model.proj.state_dict()
            ck["proj_shape"] = (lin[0].in_features, lin[0].out_features, lin[-1].out_features)
        torch.save(ck, out / "encoder.pt")
        if keep_every and (ep + 1) % keep_every == 0:
            torch.save(ck, out / f"encoder_ep{ep + 1:03d}.pt")
    (out / "history.json").write_text(json.dumps(history, indent=2, default=float))
    return model


def load_encoder(ckpt_path, device="cpu"):
    from .models import SpikeEncoder
    ck = torch.load(ckpt_path, map_location=device)
    enc = SpikeEncoder(ck["config"]["T"], **ck["config"]["encoder_kwargs"])
    enc.load_state_dict(ck["encoder"])
    return enc.to(device).eval(), ck["config"]


def load_projector(ckpt_path, device="cpu"):
    """Projector of a non-DINO method (None if the checkpoint has none)."""
    from .models import _projector
    ck = torch.load(ckpt_path, map_location=device)
    if "proj" not in ck:
        return None
    d, hidden, out = ck["proj_shape"]
    proj = _projector(d, hidden, out)
    proj.load_state_dict(ck["proj"])
    return proj.to(device).eval()
