"""
Teacher-student (DINO-style) input design for spike representation learning.

Pipeline
  1. extract_superset(): for each spike, cut a *superset* snippet
     (longer in time, wider in space) so that time jitter, drift shifts and
     channel sub-selection never run off the edge.
  2. SpikeViewGenerator: from one superset snippet, build
       - n_global global views (teacher AND student): ~full neighbourhood, weak aug
       - n_local  local  views (student ONLY):        channel subset,   strong aug
  3. collate(): pad variable channel counts to a fixed size + boolean mask.

Every view = (wf [T, C], xy [C, 2]) where xy are channel coordinates in um,
relative to the spike's ORIGIN (never re-centred per view), scaled by 1/100.
The origin is either the peak channel (frame="probe") or the estimated neuron
position (frame="neuron"); see SpikeViewGenerator._view for how drift differs.

Requirement on radii:  R_sup >= view extent + |origin - peak channel|
                                 + max field shift + 2 * kernel_sigma
  field shift = drift (probe frame) or origin_noise (neuron frame).
  View extent is set by C_global / C_local before R_global: ~86 um on Neuropixels1-128.
"""
import numpy as np


# ----------------------------------------------------------------------------
# 1. Superset extraction (works on any SpikeInterface recording)
# ----------------------------------------------------------------------------
def extract_superset(recording, spike_frames, ms_before=0.67, ms_after=1.33,
                     jitter=2, R_sup=170.0, noise_levels=None):
    """
    Returns a list of dicts: wf [T_sup, C_sup], xy [C_sup, 2], chan_idx [C_sup], peak_y.
    Traces are divided by per-channel noise level, so amplitudes are in units of noise std
    (do NOT normalise per spike: amplitude carries identity information).
    """
    fs = recording.get_sampling_frequency()
    nb, na = int(round(ms_before * fs / 1000)), int(round(ms_after * fs / 1000))
    locs = recording.get_channel_locations()
    ids = recording.channel_ids
    if noise_levels is None:
        from spikeinterface.core import get_noise_levels
        noise_levels = get_noise_levels(recording, return_in_uV=False)
    n_total = recording.get_num_samples()

    out = []
    for t in spike_frames:
        s, e = t - nb - jitter, t + na + 1 + jitter
        if s < 0 or e > n_total:
            continue
        full = recording.get_traces(start_frame=s, end_frame=e).astype(np.float32) / noise_levels
        # peak channel from the snippet itself (robust to drift)
        c = nb + jitter
        peak = int(np.argmax(np.abs(full[c - 3:c + 4]).max(0)))
        d = np.linalg.norm(locs - locs[peak], axis=1)
        idx = np.where(d <= R_sup)[0]
        wf = full[:, idx]
        out.append(dict(wf=wf, xy=(locs[idx] - locs[peak]).astype(np.float32),
                        chan_idx=idx, peak_y=float(locs[peak, 1]), frame=int(t)))
    return out


def make_noise_fn(recording, spike_frames, spike_y, noise_levels, T_sup, R_excl=200.0, seed=0):
    """Samples real background noise on given channels at random times with no nearby spike."""
    rng = np.random.default_rng(seed)
    order = np.argsort(spike_frames)
    sf, sy = np.asarray(spike_frames)[order], np.asarray(spike_y)[order]
    ids, n_total = recording.channel_ids, recording.get_num_samples()

    def noise_fn(chan_idx, center_y):
        for _ in range(100):
            t = int(rng.integers(T_sup, n_total - 2 * T_sup))
            lo, hi = np.searchsorted(sf, [t - T_sup, t + 2 * T_sup])
            if not np.any(np.abs(sy[lo:hi] - center_y) < R_excl):
                break
        x = recording.get_traces(start_frame=t, end_frame=t + T_sup, channel_ids=ids[chan_idx])
        return x.astype(np.float32) / noise_levels[chan_idx]
    return noise_fn


# ----------------------------------------------------------------------------
# 2. View generator
# ----------------------------------------------------------------------------
# origin_noise: std (um, per axis) of the origin error, used in the neuron frame only.
# Measured on the simulator (COM origin): per-spike scatter within a session ~1-3 um (WEAK),
# shift of a neuron's frame between day 0 and day 28: median ~6, p90 ~12 um (STRONG).
WEAK = dict(drift=5.0, noise=(0.0, 0.3), amp=0.05, jitter=1, p_collision=0.0, origin_noise=2.0)
STRONG = dict(drift=40.0, noise=(0.3, 1.0), amp=0.15, jitter=2, p_collision=0.5, origin_noise=8.0)


class SpikeViewGenerator:
    def __init__(self, T, jitter=2, noise_fn=None, collision_pool=None,
                 R_global=100.0, C_global=24, R_local=40.0, C_local=10,
                 local_center_range=40.0, n_global=2, n_local=4, min_channels=4,
                 kernel_sigma=12.0, coll_dist=60.0, frame="probe", seed=0, strong=None, weak=None):
        assert frame in ("probe", "neuron")
        self.T, self.J = T, jitter
        self.noise_fn, self.pool = noise_fn, collision_pool or []
        self.Rg, self.Cg, self.Rl, self.Cl = R_global, C_global, R_local, C_local
        self.strong = {**STRONG, **(strong or {})}       # local-view augmentation (override for ablations)
        self.weak = {**WEAK, **(weak or {})}             # global-view augmentation (override for ablations)
        self.lc, self.ng, self.nl = local_center_range, n_global, n_local
        self.min_ch, self.frame = min_channels, frame
        self.sigma, self.coll_dist = kernel_sigma, coll_dist
        self.rng = np.random.default_rng(seed)

    # value of the spatial field at dst positions, from samples at src positions
    def _interp(self, wf, src, dst):
        d2 = ((dst[:, None, :] - src[None, :, :]) ** 2).sum(-1)
        w = np.exp(-d2 / (2 * self.sigma ** 2))
        w /= w.sum(1, keepdims=True) + 1e-8
        return wf @ w.T                                   # [T, C_dst]

    def _select(self, xy, center, R, C):
        d = np.linalg.norm(xy - center, axis=1)
        idx = np.where(d <= R)[0]
        if len(idx) < self.min_ch:          # centre near/past the probe end: never return an
            idx = np.arange(len(d))         # empty view (all-masked attention -> NaN)
            C = self.min_ch
        return idx[np.argsort(d[idx])][:C]

    def _view(self, x, a, kind):
        wf, xy = x["wf"].copy(), x["xy"]
        r = self.rng

        # (a) collision: another spike placed at a random nearby position / time
        if self.pool and r.random() < a["p_collision"]:
            y = self.pool[r.integers(len(self.pool))]
            off = np.array([r.uniform(-0.5, 0.5), r.uniform(-1, 1)]) * self.coll_dist
            other = self._interp(y["wf"], y["xy"], xy - off)
            s = int(r.integers(-self.T // 3, self.T // 3 + 1))
            other = np.roll(other, s, axis=0)
            if s > 0: other[:s] = 0
            elif s < 0: other[s:] = 0
            wf = wf + other

        # (b) extra real background noise
        if self.noise_fn is not None:
            wf = wf + r.uniform(*a["noise"]) * self.noise_fn(x["chan_idx"], x["peak_y"])

        # (c) drift: neuron moves by delta -> channel p sees the field at p - delta.
        #     The coordinates the model is given depend on where the origin is:
        #       probe : origin stays on the peak channel   -> coords p (field slides under them)
        #       neuron: origin re-estimated on the neuron  -> coords p - delta + eps,
        #               eps = localization error of the origin
        delta = np.array([r.uniform(-0.1, 0.1), r.uniform(-1, 1)]) * a["drift"]
        eps = delta if self.frame == "probe" else r.normal(0, a["origin_noise"], 2)
        seen = xy - delta + eps

        # (d) channel selection, in the coordinates the model sees
        if kind == "global":
            sel = self._select(seen, np.zeros(2), self.Rg, self.Cg)
        else:
            c = np.array([r.uniform(-0.5, 0.5) * self.lc, r.uniform(-1, 1) * self.lc])
            sel = self._select(seen, c, self.Rl, self.Cl)
        dst = seen[sel]

        #     Interpolation is applied to EVERY view (delta may be ~0) so the
        #     kernel smoothing itself is not a teacher/student shortcut.
        wf = self._interp(wf, xy, xy[sel] - delta)

        # (e) amplitude scaling + time jitter (crop from the superset)
        wf = wf * (1 + r.uniform(-a["amp"], a["amp"]))
        st = self.J + int(r.integers(-a["jitter"], a["jitter"] + 1))
        wf = wf[st:st + self.T]
        return wf.astype(np.float32), (dst / 100.0).astype(np.float32)

    def __call__(self, x):
        return dict(
            global_views=[self._view(x, self.weak, "global") for _ in range(self.ng)],   # teacher + student
            local_views=[self._view(x, self.strong, "local") for _ in range(self.nl)],   # student only
        )

    def inference_view(self, x):
        """No augmentation: full neighbourhood, centred crop. Feed to the teacher encoder."""
        sel = self._select(x["xy"], np.zeros(2), self.Rg, self.Cg)
        wf = x["wf"][self.J:self.J + self.T, sel]
        return wf.astype(np.float32), (x["xy"][sel] / 100.0).astype(np.float32)


# ----------------------------------------------------------------------------
# 3. Collate: pad channels, build mask  (convert with torch.from_numpy)
# ----------------------------------------------------------------------------
def collate(views, C_max):
    """views: list of (wf [T,C], xy [C,2]) -> wf [B,T,C_max], xy [B,C_max,2], mask [B,C_max]"""
    B, T = len(views), views[0][0].shape[0]
    wf = np.zeros((B, T, C_max), np.float32)
    xy = np.zeros((B, C_max, 2), np.float32)
    mask = np.zeros((B, C_max), bool)
    for i, (w, p) in enumerate(views):
        c = w.shape[1]
        wf[i, :, :c], xy[i, :c], mask[i, :c] = w, p, True
    return wf, xy, mask


def collate_batch(samples, C_global=24, C_local=10):
    """samples: list of generator outputs -> per-view batched arrays."""
    ng, nl = len(samples[0]["global_views"]), len(samples[0]["local_views"])
    g = [collate([s["global_views"][k] for s in samples], C_global) for k in range(ng)]
    l = [collate([s["local_views"][k] for s in samples], C_local) for k in range(nl)]
    return g, l


# ----------------------------------------------------------------------------
# Example on simulated data
# ----------------------------------------------------------------------------
