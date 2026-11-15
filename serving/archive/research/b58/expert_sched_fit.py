"""Batch 58 job 2 (CPU): rebuild the expert kernel's per-launch schedule for every sample of
rig/bench/expert_cost_fit.py (rig/logs/expert_cost_samples.npy) and fit the measured time with physical features.

Per sample (window, rank) the rank's local routes are laid out as the route-row build does: rows in (token, slot)
order, launch(t) = first_row(t) // 8,185. Per launch, as build_order / cta_range do (nvfp4_experts.cuh): experts
ordered heaviest first; an expert with >= 9 routes runs on the W path in P = ceil(n / 128) passes of
nv = ceil(ceil(n / P) / 16) * 16 columns, as (512 / wmt(nv)) W13 + (256 / wmt(nv)) W2 units of cost wcost(nv)
(the kernel's own table, in units of CA = 8 per A unit); experts below 9 routes run 512 + 256 A units of cost 8. Per
phase the W units go to the G = 132 CTAs snake-wise, A units fill each CTA up to tau = ceil((A + W) / G); the
phase's makespan is max(tau, the largest CTA's W cost). Token packing (W experts: routes x 64 items of 128 B) and the
combine (the launch's tokens) are counted too.
Fits: time ~ const + routes (the coordinator's model), and models on these features; residual rms in total and
within window (each window's mean removed), and the window-level part against window order and routing features.
Run: python3 -I expert_sched_fit.py
"""
import json
import math
import sys

import numpy as np

L, R, G, FILL, WMAXN, WMIN, CA = 32, 8, 132, 8192 - 7, 128, 9, 8
WC = {16: 152, 32: 182, 48: 208, 64: 244, 80: 145, 96: 162, 112: 173, 128: 192}


def wmt(nv):
    return 8 if nv > 64 else 16


def wcost(nv):
    return WC[min(k for k in WC if k >= nv)]


def phase_makespan(w_units, a_cost):
    """w_units: list of unit costs in W order (expert-major); snake over G CTAs. Returns (makespan, W total)."""
    n = len(w_units)
    cta = np.zeros(G)
    if n:
        idx = np.arange(n)
        r, b = idx // G, idx % G
        b = np.where(r % 2 == 1, G - 1 - b, b)
        np.add.at(cta, b, np.asarray(w_units, dtype=np.float64))
    w_tot = cta.sum()
    tau = math.ceil((a_cost + w_tot) / G)
    return max(tau, cta.max()), w_tot


def launch_features(ids_local):
    """ids_local: local expert id of every row of one launch."""
    c = np.bincount(ids_local, minlength=L)
    order = sorted(range(L), key=lambda e: (-c[e], e))
    f = dict(rows=len(ids_local), w_cost=0.0, a_cost=0.0, sched=0.0, w_passes=0, a_experts=0, pack_items=0,
             w_units=0, wide_units=0, pad_cols=0)
    for ph, nmt in ((0, 512), (1, 256)):
        units, a_cost = [], 0.0
        for e in order:
            ne = c[e]
            if ne == 0:
                continue
            if ne >= WMIN:
                P = (ne + WMAXN - 1) // WMAXN
                nv = ((ne + P - 1) // P + 15) // 16 * 16
                units += [wcost(nv)] * (nmt // wmt(nv)) * P
                if ph == 0:
                    f["w_passes"] += P
                    f["pack_items"] += ne * 64
                    f["pad_cols"] += P * nv - ne
                f["w_units"] += (nmt // wmt(nv)) * P
                if nv > 64:
                    f["wide_units"] += (nmt // wmt(nv)) * P
            else:
                a_cost += CA * nmt
                if ph == 0:
                    f["a_experts"] += 1
        ms, w_tot = phase_makespan(units, a_cost)
        f["sched"] += ms
        f["w_cost"] += w_tot
        f["a_cost"] += a_cost
    return f


def sample_features(win, rank):
    local = (win // L) == rank
    per_tok = local.sum(1)
    start = np.cumsum(per_tok) - per_tok
    launch = start // FILL
    n_launch = int(launch[per_tok > 0].max()) + 1 if per_tok.sum() else 0
    tot = dict(launches=n_launch)
    for l in range(n_launch):
        sel = launch == l
        ids = (win[sel][local[sel]] % L).astype(np.int64)
        f = launch_features(ids)
        f["tokens"] = int(sel.sum())
        for k, v in f.items():
            tot[k] = tot.get(k, 0) + v
    return tot


def main():
    a = np.load("/work/serving/rig/logs/expert_cost_samples.npy")
    routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    feats, wins = [], []
    for T, windows in ((16384, 16), (8192, 12)):
        for _ in range(windows):
            s = int(rng.integers(0, routes.shape[0] - T))
            li = int(rng.integers(1, 61))
            win = np.asarray(routes[s : s + T, li, :]).astype(np.int64)
            wins.append(dict(T=T, s=s, layer=li))
            for rank in range(R):
                feats.append(sample_features(win, rank))
    keys = sorted(feats[0])
    F = {k: np.array([f.get(k, 0) for f in feats], dtype=np.float64) for k in keys}
    assert len(feats) == len(a) and np.array_equal(F["rows"], a[:, 2]), "rebuilt routes differ from the samples"
    t = a[:, 1]
    win_id = np.repeat(np.arange(len(wins)), R)
    is16 = a[:, 0] == 16384

    def fit(cols, mask=None, label=""):
        m = np.ones(len(t), bool) if mask is None else mask
        X = np.column_stack([np.ones(m.sum())] + [F[c][m] if isinstance(c, str) else c[m] for c in cols])
        coef, *_ = np.linalg.lstsq(X, t[m], rcond=None)
        res = (t[m] - X @ coef) / t[m]
        w = win_id[m]
        within = res - np.array([res[w == i].mean() for i in w])
        wmeans = np.array([res[w == i].mean() for i in np.unique(w)])
        return coef, res, within, wmeans

    out = {}
    models = {
        "routes": ["rows"],
        "routes + launches": ["rows", "launches"],
        "schedule cost (sum of phase makespans)": ["sched"],
        "schedule cost + launches": ["sched", "launches"],
        "schedule cost + launches + tokens": ["sched", "launches", "tokens"],
        "W cost + A cost + launches": ["w_cost", "a_cost", "launches"],
        "W cost + A cost + launches + packing + tokens": ["w_cost", "a_cost", "launches", "pack_items", "tokens"],
        "schedule cost + routes + launches": ["sched", "rows", "launches"],
        "W passes + A experts + routes + launches (weight streams)": ["w_passes", "a_experts", "rows", "launches"],
        "schedule cost + W passes + A experts + routes + launches": ["sched", "w_passes", "a_experts", "rows",
                                                                     "launches"],
    }
    print(f"{len(t)} samples; rebuilt routes equal the recorded ones\n")
    print(f"{'model':62s} {'rms':>6s} {'within':>7s} {'window sd':>9s} {'worst':>6s}   coefficients")
    for name, cols in models.items():
        coef, res, within, wm = fit(cols)
        rms, wrms = 100 * np.sqrt((res ** 2).mean()), 100 * np.sqrt((within ** 2).mean())
        print(f"{name:62s} {rms:5.2f}% {wrms:6.2f}% {100 * wm.std():8.2f}% {100 * np.abs(res).max():5.1f}%   "
              + " ".join(f"{c:.4g}" for c in coef))
        out[name] = dict(rms=rms, within=wrms, window_sd=100 * wm.std(), coef=list(coef))
    # per T
    for T in (16384, 8192):
        for name in ("routes", "schedule cost + launches"):
            coef, res, within, wm = fit(models[name], mask=a[:, 0] == T)
            print(f"T={T:5d} {name:54s} {100 * np.sqrt((res ** 2).mean()):5.2f}% "
                  f"{100 * np.sqrt((within ** 2).mean()):6.2f}% {100 * wm.std():8.2f}%")
    # the window-level part: against window order and window-level routing features
    best = "schedule cost + launches"
    coef, res, within, wm = fit(models[best])
    order = np.arange(len(wins))
    print(f"\nwindow means of the '{best}' residual (time order, 16K then 8K), percent:")
    print(" ".join(f"{100 * v:+.1f}" for v in wm))
    for label, sel in (("16K", slice(0, 16)), ("8K", slice(16, 28))):
        x = wm[sel]
        print(f"{label}: corr with window order {np.corrcoef(order[sel], x)[0, 1]:+.2f}, lag-1 autocorr "
              f"{np.corrcoef(x[:-1], x[1:])[0, 1]:+.2f}, first window {100 * x[0]:+.1f}%")
    wf = {}
    for k in ("sched", "rows", "w_passes", "a_experts", "launches", "wide_units", "pad_cols"):
        per = F[k].reshape(-1, R)
        wf[k + " (window mean)"] = per.mean(1)
        wf[k + " (window max/mean)"] = per.max(1) / np.maximum(per.mean(1), 1e-9)
    wf["layer"] = np.array([w["layer"] for w in wins], dtype=float)
    for k, v in wf.items():
        for label, sel in (("16K", slice(0, 16)), ("8K", slice(16, 28))):
            pass
        r16 = np.corrcoef(v[:16], wm[:16])[0, 1]
        r8 = np.corrcoef(v[16:], wm[16:])[0, 1]
        print(f"window mean residual vs {k:28s}: 16K {r16:+.2f}, 8K {r8:+.2f}")
    json.dump(out, open("/work/serving/research/b58/expert_sched_fit.json", "w"), indent=1)
    np.save("/work/serving/research/b58/expert_sched_features.npy",
            np.column_stack([F[k] for k in keys]))
    json.dump(keys, open("/work/serving/research/b58/expert_sched_features.keys.json", "w"))


if __name__ == "__main__":
    main()
