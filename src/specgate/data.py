"""
Spike dataset: multi-session simulator  ->  per-session spike cache  ->  PyTorch datasets
=========================================================================================

Step 1  build_cache_from_simulator(sim, folder)
        For every session: generate the recording, detect which GT spikes would be
        detected (peak amplitude >= threshold), cut superset snippets in chunks (fast),
        and write memory-mapped arrays to  folder/session_XX/:
            wf        [N, T_sup, C_max] float16   noise-normalised superset snippets
            xy        [N, C_max, 2]     float32   channel coords relative to the peak channel (um)
            chan_idx  [N, C_max]        int32     global channel index (-1 = padding)
            n_ch      [N]               int16     valid channels per spike
            peak_ch, frame, amp         per spike
            global_id [N]               int32     GT neuron identity (shared across sessions)
            gt_loc    [N, 3]            float32   GT 3D location at spike time (probe coords, um)
            noise_bank [M, T_sup, n_channels] float16  + noise_clean [M, n_channels] bool
                                                      + noise_frame [M] start frame of each entry
            loc_com   [N, 2]            float32   per-spike centre of mass (probe coords, um)
            loc_mono  [N, 4]            float32   per-spike monopolar fit (x, y, z, alpha)
        plus  folder/index.json  and the simulator's pool/identity table.
        Locations are estimated from the snippets alone (no GT), exactly as on real data;
        localize_cache(folder) adds them to a cache built without them.

Step 2  SpikeCache(folder)                 memory-mapped access to all sessions
        SSLSpikeDataset(cache, sessions)   teacher/student views + labels  (training)
        EvalSpikeDataset(cache, sessions)  un-augmented view + labels      (evaluation)
        dataset.collate_fn (CollateSSL / CollateEval), worker_init_fn

With time_range, noise and collision partners for augmentation also come only from
that time range, so a (0, 0.8) / (0.8, 1) split shares no data.

Coordinate origin (origin="peak" | "com" | "mono"): channel coordinates are given relative
to the peak channel, or to the estimated neuron position (what/where separation: the
encoder sees the shape around the neuron, the absolute position is returned separately
as `origin`).

Labels (global_id, gt_loc) are returned in every batch for monitoring and evaluation;
the SSL loss itself must not use them. `origin` is an estimate, not a label: it may be
used as a model input (the "where").
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .views import SpikeViewGenerator, collate

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:                       # numpy-only use still works
    torch = None
    Dataset = object


# ==========================================================================
# 1. Cache building
# ==========================================================================
def _neighbourhoods(locs, R_sup):
    d = np.linalg.norm(locs[:, None] - locs[None], axis=2)
    return [np.where(d[c] <= R_sup)[0] for c in range(len(locs))]


def cache_session(rec, gt, meta, out, ms_before=0.67, ms_after=1.33, jitter=2,
                  R_sup=170.0, detect_threshold=5.0, min_spikes_per_unit=20, max_spikes_per_unit=500,
                  noise_bank_size=2000, chunk_s=2.0, loc_radius_um=75.0, n_jobs=1,
                  seed=0, verbose=True, peak_search_um=50.0, noise_chunk_s=None):
    """Cut superset snippets of all detected GT spikes of one session and save them.
    The peak channel is the largest |amplitude| within +-3 samples among channels within
    `peak_search_um` (lateral) of the unit's true position at spike time."""
    from spikeinterface.core import get_noise_levels

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    fs = rec.get_sampling_frequency()
    nb, na = int(round(ms_before * fs / 1000)), int(round(ms_after * fs / 1000))
    T_sup = nb + na + 1 + 2 * jitter
    pre, post = nb + jitter, na + jitter + 1                     # snippet = [t-pre, t+post)
    locs = rec.get_channel_locations()
    n_chan, n_total = rec.get_num_channels(), rec.get_num_samples()
    nbhd = _neighbourhoods(locs, R_sup)
    C_max = max(len(n) for n in nbhd)
    noise_levels = get_noise_levels(rec, return_in_uV=False, seed=seed).astype(np.float32)

    # ---- GT spikes, GT locations, sub-sampling per unit ----------------------
    from multisession_sim import spike_true_locations   # simulator only (paper scripts)
    sv, gt_loc = spike_true_locations(gt, meta)
    frames = sv["sample_index"].astype(np.int64)
    gids = np.asarray(gt.unit_ids)[sv["unit_index"]].astype(np.int32)
    keep = (frames >= pre) & (frames + post <= n_total)
    if max_spikes_per_unit:
        for g in np.unique(gids):
            idx = np.where((gids == g) & keep)[0]
            if len(idx) > max_spikes_per_unit:
                drop = rng.choice(idx, len(idx) - max_spikes_per_unit, replace=False)
                keep[drop] = False
    frames, gids, gt_loc = frames[keep], gids[keep], gt_loc[keep]
    order = np.argsort(frames)
    frames, gids, gt_loc = frames[order], gids[order], gt_loc[order]
    N = len(frames)

    wf = np.lib.format.open_memmap(out / "wf.npy", "w+", np.float16, (N, T_sup, C_max))
    xy = np.zeros((N, C_max, 2), np.float32)
    chan_idx = np.full((N, C_max), -1, np.int32)
    n_ch = np.zeros(N, np.int16)
    peak_ch = np.zeros(N, np.int32)
    amp = np.zeros(N, np.float32)

    # ---- chunked extraction ---------------------------------------------------
    chunk = int(chunk_s * fs)
    i = 0
    for start in range(0, n_total, chunk):
        stop = min(start + chunk, n_total)
        j = np.searchsorted(frames, stop, side="left")
        if j == i:
            continue
        s0, s1 = max(frames[i] - pre, 0), min(frames[j - 1] + post, n_total)
        tr = rec.get_traces(start_frame=s0, end_frame=s1).astype(np.float32) / noise_levels
        for k in range(i, j):
            t = frames[k] - s0
            # peak channel: searched only among channels near the spike's own unit (as a local
            # threshold detector would). Searching the whole probe picks a coincident spike of
            # another unit ~16 % of the time (100 units, ~1 kHz total rate).
            cand = np.where(np.linalg.norm(locs - gt_loc[k, :2], axis=1) <= peak_search_um)[0]
            if len(cand) == 0:
                cand = np.array([int(np.argmin(np.linalg.norm(locs - gt_loc[k, :2], axis=1)))])
            c = int(cand[np.argmax(np.abs(tr[t - 3:t + 4, cand]).max(0))])   # detected peak channel
            nb_c = nbhd[c]
            m = len(nb_c)
            wf[k, :, :m] = tr[t - pre:t + post, nb_c]
            xy[k, :m] = locs[nb_c] - locs[c]
            chan_idx[k, :m], n_ch[k], peak_ch[k] = nb_c, m, c
            amp[k] = np.abs(tr[t - 3:t + 4, c]).max()
        i = j
    wf.flush()

    # ---- detection filter (mimics a threshold detector) ------------------------
    det = amp >= detect_threshold
    # unit-level detection: units with only a handful of threshold crossings are
    # noise-triggered weak units that no sorter would isolate -> drop them
    g_det, cnt = np.unique(gids[det], return_counts=True)
    det &= np.isin(gids, g_det[cnt >= min_spikes_per_unit])
    arrays = dict(xy=xy, chan_idx=chan_idx, n_ch=n_ch, peak_ch=peak_ch, amp=amp,
                  frame=frames, global_id=gids, gt_loc=gt_loc.astype(np.float32),
                  peak_y=locs[peak_ch, 1].astype(np.float32))
    if not det.all():
        wf_all = np.load(out / "wf.npy", mmap_mode="r")
        wf_det = np.lib.format.open_memmap(out / "wf_tmp.npy", "w+", np.float16,
                                           (int(det.sum()), T_sup, C_max))
        wf_det[:] = wf_all[det]
        wf_det.flush()
        del wf_all, wf_det
        (out / "wf_tmp.npy").replace(out / "wf.npy")
        arrays = {k: v[det] for k, v in arrays.items()}
    for k, v in arrays.items():
        np.save(out / f"{k}.npy", v)

    # ---- noise bank with per-channel "clean" mask ------------------------------
    # A channel is clean in a bank entry if no GT spike within R_sup of it
    # occurs in a window around the entry (use detected spikes on real data).
    all_frames = sv["sample_index"]
    all_y = spike_true_locations(gt, meta)[1][:, 1]
    srt = np.argsort(all_frames)
    all_frames, all_y = all_frames[srt], all_y[srt]
    # (cut from a few long random chunks: many short get_traces calls are slow)
    bank = np.lib.format.open_memmap(out / "noise_bank.npy", "w+", np.float16,
                                     (noise_bank_size, T_sup, n_chan))
    clean = np.ones((noise_bank_size, n_chan), bool)
    noise_frame = np.zeros(noise_bank_size, np.int64)
    per_chunk, L = 100, int(fs)
    if noise_chunk_s is not None:                       # fixed 1-s chunk starts (s), e.g. spread over the session
        per_chunk = -(-noise_bank_size // len(noise_chunk_s))
    b = 0
    while b < noise_bank_size:
        c0 = int(rng.integers(0, max(n_total - L, 1))) if noise_chunk_s is None \
            else min(int(noise_chunk_s[b // per_chunk] * fs), n_total - L)
        tr = rec.get_traces(start_frame=c0, end_frame=c0 + L).astype(np.float32) / noise_levels
        for off in rng.integers(T_sup, L - 2 * T_sup, min(per_chunk, noise_bank_size - b)):
            t = c0 + int(off)
            bank[b] = tr[off:off + T_sup]
            noise_frame[b] = t
            lo, hi = np.searchsorted(all_frames, [t - T_sup, t + 2 * T_sup])
            for y in all_y[lo:hi]:
                clean[b] &= np.abs(locs[:, 1] - y) > R_sup
            b += 1
    bank.flush()
    np.save(out / "noise_clean.npy", clean)
    np.save(out / "noise_frame.npy", noise_frame)
    np.save(out / "noise_levels.npy", noise_levels)
    np.save(out / "channel_locations.npy", locs.astype(np.float32))

    info = dict(session=int(meta["session"]), day=float(meta["day"]), n_spikes=int(det.sum()),
                n_units=int(len(np.unique(arrays["global_id"]))), T=nb + na + 1, T_sup=T_sup,
                jitter=jitter, C_max=C_max, R_sup=R_sup, detect_threshold=detect_threshold,
                peak_search_um=peak_search_um)
    (out / "info.json").write_text(json.dumps(info, indent=2))
    info = localize_session(out, radius_um=loc_radius_um, n_jobs=n_jobs)
    if verbose:
        print(f"  cached session {info['session']} (day {info['day']:g}): {info['n_spikes']} spikes, "
              f"{info['n_units']} units, clean noise-channel fraction {clean.mean():.2f}")
    return info


# ==========================================================================
# 1b. Per-spike localization (from the cached snippets only: works on real data)
# ==========================================================================
def _localize_block(folder, start, stop, radius_um, noise_ptp):
    from spikeinterface.postprocessing.localization_tools import solve_monopolar_triangulation

    f = Path(folder)
    info = json.loads((f / "info.json").read_text())
    J = info["jitter"]
    ld = lambda k: np.load(f / f"{k}.npy", mmap_mode="r")
    wf, xy, chan_idx, n_ch, peak_ch = ld("wf"), ld("xy"), ld("chan_idx"), ld("n_ch"), ld("peak_ch")
    locs = np.load(f / "channel_locations.npy")
    com = np.zeros((stop - start, 2), np.float32)
    mono = np.zeros((stop - start, 4), np.float32)
    for k, i in enumerate(range(start, stop)):
        m = int(n_ch[i])
        near = np.linalg.norm(xy[i, :m], axis=1) <= radius_um
        p = locs[chan_idx[i, :m][near]]
        ptp = np.ptp(np.asarray(wf[i, J:wf.shape[1] - J, :m], np.float32)[:, near], axis=0)
        # COM on ptp above the noise floor: plain ptp-weighted COM is pulled towards the
        # centre of the neighbourhood by the ~5-sigma ptp of channels with no signal
        w = np.clip(ptp - noise_ptp, 0, None)
        peak = locs[peak_ch[i]]
        com[k] = (w[:, None] * p).sum(0) / w.sum() if w.sum() > 0 else peak
        x, y, z, alpha = solve_monopolar_triangulation(ptp, p, 150.0, "minimize_with_log_penality")
        if not np.isfinite(x):
            x, y, z, alpha = *com[k], np.nan, np.nan
        # keep the origin inside the neighbourhood it was estimated from
        off = np.array([x, y]) - peak
        n = np.linalg.norm(off)
        if n > radius_um:
            x, y = peak + off * radius_um / n
        mono[k] = x, y, z, alpha
    return com, mono


def localize_session(folder, radius_um=75.0, n_jobs=1, block=2000):
    """Add loc_com.npy and loc_mono.npy to one cached session (absolute probe coords, um)."""
    f = Path(folder)
    info = json.loads((f / "info.json").read_text())
    J, N = info["jitter"], info["n_spikes"]
    # ptp of pure noise on one channel (traces are noise-normalised, so one number)
    bank = np.load(f / "noise_bank.npy", mmap_mode="r")
    clean = np.load(f / "noise_clean.npy")
    b = np.asarray(bank[:200, J:bank.shape[1] - J], np.float32)
    noise_ptp = float(np.median(np.ptp(b, axis=1)[clean[:200]]))

    blocks = [(s, min(s + block, N)) for s in range(0, N, block)]
    if n_jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(n_jobs) as ex:
            res = list(ex.map(_localize_block, *zip(*[(f, s, e, radius_um, noise_ptp) for s, e in blocks])))
    else:
        res = [_localize_block(f, s, e, radius_um, noise_ptp) for s, e in blocks]
    np.save(f / "loc_com.npy", np.concatenate([r[0] for r in res]) if res else np.zeros((0, 2), np.float32))
    np.save(f / "loc_mono.npy", np.concatenate([r[1] for r in res]) if res else np.zeros((0, 4), np.float32))
    info.update(loc_radius_um=radius_um, noise_ptp=noise_ptp)
    (f / "info.json").write_text(json.dumps(info, indent=2))
    return info


def localize_cache(folder, **kwargs):
    """Add per-spike locations to every session of an existing cache."""
    folder = Path(folder)
    index = json.loads((folder / "index.json").read_text())
    for s in index["sessions"]:
        s.update(localize_session(folder / f"session_{s['session']:02d}", **kwargs))
    (folder / "index.json").write_text(json.dumps(index, indent=2))


def build_cache_from_simulator(sim, folder, **cache_kwargs):
    """Generate every session of the simulator and cache it. The recording itself is
    never written to disk; it is deterministic given the simulator config."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    infos = []
    for s in range(len(sim.cfg.days)):
        rec, gt, meta = sim.make_session(s)
        infos.append(cache_session(rec, gt, meta, folder / f"session_{s:02d}",
                                   seed=sim.cfg.seed * 1000 + s, **cache_kwargs))
    table = np.zeros((len(sim.cfg.days), sim.cfg.num_units_pool), np.int8)
    for s, info in enumerate(infos):
        ids = np.unique(np.load(folder / f"session_{s:02d}" / "global_id.npy"))
        table[s, ids] = 1                                   # present AND detected in cache
    np.save(folder / "identity_table.npy", table)
    np.save(folder / "pool_base_locations.npy", sim.base_locations)
    (folder / "index.json").write_text(json.dumps(dict(sessions=infos), indent=2))
    return infos


# ==========================================================================
# 2. Memory-mapped access
# ==========================================================================
class SessionCache:
    def __init__(self, folder):
        self.folder = Path(folder)
        self._open()

    # memmaps are re-opened (not copied) when a DataLoader worker unpickles the dataset
    def __getstate__(self):
        return dict(folder=self.folder)

    def __setstate__(self, state):
        self.folder = state["folder"]
        self._open()

    def _open(self):
        f = self.folder
        self.info = json.loads((f / "info.json").read_text())
        ld = lambda k: np.load(f / f"{k}.npy", mmap_mode="r")
        self.wf, self.xy, self.chan_idx, self.n_ch = ld("wf"), ld("xy"), ld("chan_idx"), ld("n_ch")
        self.global_id, self.gt_loc, self.frame = ld("global_id"), ld("gt_loc"), ld("frame")
        self.peak_y, self.amp = ld("peak_y"), ld("amp")
        self.noise_bank, self.noise_clean = ld("noise_bank"), np.load(f / "noise_clean.npy")
        self.channel_locations = np.load(f / "channel_locations.npy")
        nf = f / "noise_frame.npy"                                # absent in caches built before it existed
        self.noise_frame = np.load(nf) if nf.exists() else None
        self.peak_ch = np.load(f / "peak_ch.npy")
        self.peak_xy = self.channel_locations[self.peak_ch]
        has_loc = (f / "loc_mono.npy").exists()
        self.loc_com = ld("loc_com") if has_loc else None
        self.loc_mono = ld("loc_mono") if has_loc else None

    def __len__(self):
        return len(self.global_id)

    def origin(self, i, kind):
        """Absolute (x, y) of spike i's coordinate origin, probe coords in um."""
        if kind == "peak":
            return self.peak_xy[i].astype(np.float32)
        if self.loc_com is None:
            raise FileNotFoundError(f"{self.folder}: no per-spike locations, run localize_cache()")
        return np.asarray((self.loc_com if kind == "com" else self.loc_mono)[i, :2], np.float32)

    def abs_location(self, kind="mono"):
        """origin(i, kind) for every spike: [N, 2]."""
        if kind == "peak":
            return self.peak_xy.astype(np.float32)
        if self.loc_com is None:
            raise FileNotFoundError(f"{self.folder}: no per-spike locations, run localize_cache()")
        return np.asarray((self.loc_com if kind == "com" else self.loc_mono)[:, :2], np.float32)

    def superset(self, i, origin="peak"):
        """Dict in the format SpikeViewGenerator expects (padding removed),
        channel coordinates relative to the chosen origin."""
        m = int(self.n_ch[i])
        o = self.origin(i, origin)
        return dict(wf=np.asarray(self.wf[i, :, :m], np.float32),
                    xy=np.asarray(self.xy[i, :m]) - (o - self.peak_xy[i]),
                    chan_idx=np.asarray(self.chan_idx[i, :m]),
                    peak_y=float(self.peak_y[i]), origin=o)

    def make_noise_fn(self, rng, frame_range=None):
        """Noise sampler; with frame_range=(lo, hi) only bank entries lying inside [lo, hi) are used."""
        bank, clean = self.noise_bank, self.noise_clean
        if frame_range is None:
            allowed = np.arange(len(bank))
        elif self.noise_frame is None:
            raise ValueError(f"{self.folder} has no noise_frame.npy; rebuild the cache to "
                             "restrict noise to a time range")
        else:
            lo, hi = frame_range
            allowed = np.where((self.noise_frame >= lo) & (self.noise_frame + bank.shape[1] <= hi))[0]
            if len(allowed) == 0:
                raise ValueError(f"no noise bank entry in frames [{lo}, {hi}) of {self.folder}")

        def noise_fn(chan_idx, center_y):
            for _ in range(20):                                   # prefer fully clean entries
                b = int(allowed[rng.integers(len(allowed))])
                if clean[b, chan_idx].all():
                    break
            return np.asarray(bank[b][:, chan_idx], np.float32)
        return noise_fn


class _CollisionPool:
    """Lazy sequence of supersets from one session (drawn from `candidates`),
    used for collision augmentation."""
    def __init__(self, sc: SessionCache, candidates, size, rng, origin="peak"):
        self.sc, self.idx = sc, rng.choice(candidates, min(size, len(candidates)), replace=False)
        self.origin = origin

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        return self.sc.superset(int(self.idx[k]), self.origin)


class SpikeCache:
    def __init__(self, folder, sessions=None):
        self.folder = Path(folder)
        index = json.loads((self.folder / "index.json").read_text())
        all_s = [s["session"] for s in index["sessions"]]
        self.session_ids = list(sessions) if sessions is not None else all_s
        self.sessions = {s: SessionCache(self.folder / f"session_{s:02d}") for s in self.session_ids}
        self.identity_table = np.load(self.folder / "identity_table.npy")
        self.days = {s["session"]: s["day"] for s in index["sessions"]}

    def frame_range(self, session, time_range):
        """[lo, hi) frame bounds of a fractional time range (spike-time quantiles).
        Open-ended at 0 and 1, so complementary ranges partition the session exactly."""
        f = np.asarray(self.sessions[session].frame)
        lo = -np.inf if time_range[0] <= 0 else np.quantile(f, time_range[0])
        hi = np.inf if time_range[1] >= 1 else np.quantile(f, time_range[1])
        return lo, hi

    def flat_index(self, time_range=None):
        """[(session, spike_idx)] over selected sessions, optional fractional time range,
        e.g. (0, 0.8) for training and (0.8, 1) for held-out evaluation."""
        out = []
        for s, sc in self.sessions.items():
            idx = np.arange(len(sc))
            if time_range is not None:
                f = np.asarray(sc.frame)
                lo, hi = self.frame_range(s, time_range)
                idx = idx[(f >= lo) & (f < hi)]
            out.append(np.stack([np.full(len(idx), s), idx], 1))
        return np.concatenate(out)

    def unit_spikes(self, session, global_id):
        return np.where(np.asarray(self.sessions[session].global_id) == global_id)[0]

    def cross_session_ids(self, s1, s2):
        """GT neurons detected in both sessions (positives for cross-session matching)."""
        t = self.identity_table
        return np.where((t[s1] > 0) & (t[s2] > 0))[0]


# ==========================================================================
# 3. Datasets
# ==========================================================================
def _labels(sc, i, s, day, x):
    return dict(global_id=int(sc.global_id[i]), session=s, day=day,
                gt_loc=np.asarray(sc.gt_loc[i], np.float32), frame=int(sc.frame[i]),
                origin=x["origin"],                    # estimate, not GT (see module doc)
                index=int(i))                          # spike index within its session cache


def frame_for(origin):
    """Augmentation frame implied by the origin (see SpikeViewGenerator._view): the peak channel
    is fixed to the probe; an estimated origin moves with the neuron. Fixed coordinates with an
    estimated origin (drift = origin error) failed in Stage A (cross-time kNN 0.15 vs 0.80)."""
    assert origin in ("peak", "com", "mono")
    return "probe" if origin == "peak" else "neuron"


def _gen_kwargs(origin, gen_kwargs):
    if "frame" in gen_kwargs:
        raise ValueError("the augmentation frame follows from `origin`; do not pass `frame`")
    return dict(frame=frame_for(origin), **gen_kwargs)


class SSLSpikeDataset(Dataset):
    """Teacher/student views (spike_views.SpikeViewGenerator) + labels.
    One generator per session: noise and collisions always come from the same session
    and the same time range."""

    def __init__(self, cache: SpikeCache, time_range=None, origin="com", collision_pool_size=2000,
                 seed=0, units=None, frac=None, **gen_kwargs):
        self.cache, self.time_range = cache, time_range
        self.index = cache.flat_index(time_range)
        if units is not None:     # keep only these units' spikes (before reseed: collision pools too)
            gid = np.array([cache.sessions[int(s)].global_id[int(i)] for s, i in self.index])
            self.index = self.index[np.isin(gid, np.asarray(units))]
        if frac is not None:      # data-size scaling: keep a random fraction of every unit's spikes
            gid = np.array([cache.sessions[int(s)].global_id[int(i)] for s, i in self.index])
            rng, keep = np.random.default_rng([seed, 7]), np.zeros(len(gid), bool)
            for u in np.unique(gid):
                j = np.flatnonzero(gid == u)
                keep[rng.choice(j, max(1, int(round(frac * len(j)))), replace=False)] = True
            self.index = self.index[keep]
        self.origin = origin
        self.gen_kwargs, self.pool_size = _gen_kwargs(origin, gen_kwargs), collision_pool_size
        self.C_global = gen_kwargs.get("C_global", 24)
        self.C_local = gen_kwargs.get("C_local", 10)
        self.collate_fn = CollateSSL(self.C_global, self.C_local)
        self.reseed(seed)

    # generators hold closures (not picklable with the 'spawn' start method): rebuild them
    def __getstate__(self):
        st = self.__dict__.copy()
        st.pop("gens", None)
        return st

    def __setstate__(self, st):
        self.__dict__.update(st)
        self.reseed(self.seed)

    def reseed(self, seed):
        self.seed = seed
        self.gens = {}
        for s, sc in self.cache.sessions.items():
            rng = np.random.default_rng([seed, s])
            fr = None if self.time_range is None else self.cache.frame_range(s, self.time_range)
            own = self.index[self.index[:, 0] == s, 1]          # this split's spikes only
            self.gens[s] = SpikeViewGenerator(
                T=sc.info["T"], jitter=sc.info["jitter"], noise_fn=sc.make_noise_fn(rng, fr),
                collision_pool=_CollisionPool(sc, own, self.pool_size, rng, self.origin),
                seed=int(rng.integers(2**31)), **self.gen_kwargs)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        s, i = map(int, self.index[k])
        sc = self.cache.sessions[s]
        x = sc.superset(i, self.origin)
        views = self.gens[s](x)
        views.update(_labels(sc, i, s, self.cache.days[s], x))
        return views


class EvalSpikeDataset(Dataset):
    """Un-augmented global view (what the teacher encoder sees at inference) + labels."""

    def __init__(self, cache: SpikeCache, time_range=None, origin="com", **gen_kwargs):
        self.cache, self.index = cache, cache.flat_index(time_range)
        self.origin = origin
        self.C_global = gen_kwargs.get("C_global", 24)
        self.collate_fn = CollateEval(self.C_global)
        gen_kwargs = _gen_kwargs(origin, gen_kwargs)
        self.gens = {s: SpikeViewGenerator(T=sc.info["T"], jitter=sc.info["jitter"], **gen_kwargs)
                     for s, sc in cache.sessions.items()}

    def reseed(self, seed):               # no randomness; keeps worker_init_fn generic
        pass

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        s, i = map(int, self.index[k])
        sc = self.cache.sessions[s]
        x = sc.superset(i, self.origin)
        out = dict(view=self.gens[s].inference_view(x))
        out.update(_labels(sc, i, s, self.cache.days[s], x))
        return out


# ==========================================================================
# 4. Collate + worker seeding
# ==========================================================================
def _to_tensor(x):
    return torch.from_numpy(x) if torch is not None else x


def _collate_labels(samples):
    return dict(global_id=_to_tensor(np.array([x["global_id"] for x in samples], np.int64)),
                session=_to_tensor(np.array([x["session"] for x in samples], np.int64)),
                day=_to_tensor(np.array([x["day"] for x in samples], np.float32)),
                gt_loc=_to_tensor(np.stack([x["gt_loc"] for x in samples])),
                frame=_to_tensor(np.array([x["frame"] for x in samples], np.int64)),
                origin=_to_tensor(np.stack([x["origin"] for x in samples])),
                index=_to_tensor(np.array([x["index"] for x in samples], np.int64)))


# Module-level classes (not closures) so DataLoader can pickle them under 'spawn'.
# Prefer dataset.collate_fn, which carries the dataset's own C_global / C_local.
class CollateSSL:
    def __init__(self, C_global=24, C_local=10):
        self.C_global, self.C_local = C_global, C_local

    def __call__(self, samples):
        ng, nl = len(samples[0]["global_views"]), len(samples[0]["local_views"])
        g = [tuple(map(_to_tensor, collate([x["global_views"][k] for x in samples], self.C_global)))
             for k in range(ng)]
        l = [tuple(map(_to_tensor, collate([x["local_views"][k] for x in samples], self.C_local)))
             for k in range(nl)]
        out = dict(global_views=g, local_views=l)          # each view: (wf, xy, mask)
        out.update(_collate_labels(samples))
        return out


class CollateEval:
    def __init__(self, C_global=24):
        self.C_global = C_global

    def __call__(self, samples):
        out = dict(view=tuple(map(_to_tensor, collate([x["view"] for x in samples], self.C_global))))
        out.update(_collate_labels(samples))
        return out


def make_collate_ssl(C_global=24, C_local=10):          # kept for existing callers
    return CollateSSL(C_global, C_local)


def make_collate_eval(C_global=24):
    return CollateEval(C_global)


def worker_init_fn(worker_id):
    """Give every DataLoader worker its own augmentation RNG (otherwise all workers
    produce identical augmentations)."""
    info = torch.utils.data.get_worker_info()
    info.dataset.reseed(info.seed % 2**31)


# ==========================================================================
