"""Batch 58 job 2, step 2 (CPU): does the per-window part of the residual come from the expert-size mix?

Rebuilds every sample's launches as expert_sched_fit.py does and counts, per launch, the work by kind: W units by
column variant nv (16 .. 128; W13 + W2 units of the expert's passes), A units, active experts, W passes, packed
items, tokens, and the schedule's phase makespans (snake W + balanced A, in the kernel's cost units). Fits time on
per-class unit counts (a free cost per variant instead of the kernel's wcost table), with leave-one-window-out
cross-validation, and reports total / within-window / window-mean residuals.
Run: python3 -I expert_class_fit.py
"""
import json

import numpy as np

from expert_sched_fit import CA, FILL, G, L, R, WMAXN, WMIN, phase_makespan, wcost, wmt

NV = (16, 32, 48, 64, 80, 96, 112, 128)


def launch_counts(ids_local):
    c = np.bincount(ids_local, minlength=L)
    order = sorted(range(L), key=lambda e: (-c[e], e))
    f = {f"u{nv}": 0 for nv in NV}
    f.update(a_units=0, a_experts=0, w_experts=0, w_passes=0, sched=0.0, balanced=0.0, items=0, rows=len(ids_local))
    for ph, nmt in ((0, 512), (1, 256)):
        units, a_cost = [], 0
        for e in order:
            ne = c[e]
            if ne == 0:
                continue
            if ne >= WMIN:
                P = (ne + WMAXN - 1) // WMAXN
                nv = ((ne + P - 1) // P + 15) // 16 * 16
                k = (nmt // wmt(nv)) * P
                units += [wcost(nv)] * k
                f[f"u{nv}"] += k
                if ph == 0:
                    f["w_experts"] += 1
                    f["w_passes"] += P
                    f["items"] += ne * 64
            else:
                a_cost += CA * nmt
                f["a_units"] += nmt
                if ph == 0:
                    f["a_experts"] += 1
        ms, w_tot = phase_makespan(units, a_cost)
        f["sched"] += ms
        f["balanced"] += (w_tot + a_cost) / G
    return f


def sample_counts(win, rank):
    local = (win // L) == rank
    per_tok = local.sum(1)
    start = np.cumsum(per_tok) - per_tok
    launch = start // FILL
    n_launch = int(launch[per_tok > 0].max()) + 1
    tot = dict(launches=n_launch, tokens=len(win))
    for l in range(n_launch):
        sel = launch == l
        for k, v in launch_counts((win[sel][local[sel]] % L).astype(np.int64)).items():
            tot[k] = tot.get(k, 0) + v
    return tot


def build():
    routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    feats, layers = [], []
    for T, windows in ((16384, 16), (8192, 12)):
        for _ in range(windows):
            s = int(rng.integers(0, routes.shape[0] - T))
            li = int(rng.integers(1, 61))
            win = np.asarray(routes[s : s + T, li, :]).astype(np.int64)
            layers.append(li)
            feats += [sample_counts(win, r) for r in range(R)]
    keys = sorted(feats[0])
    return {k: np.array([f[k] for f in feats], dtype=np.float64) for k in keys}, np.array(layers)


def evaluate(F, t, win_id, cols, cv=True):
    X = np.column_stack([np.ones(len(t))] + [F[c] for c in cols])
    coef, *_ = np.linalg.lstsq(X, t, rcond=None)
    res = (t - X @ coef) / t
    if cv:  # leave one window out
        pred = np.empty_like(t)
        for w in np.unique(win_id):
            m = win_id != w
            cw, *_ = np.linalg.lstsq(X[m], t[m], rcond=None)
            pred[~m] = X[~m] @ cw
        res_cv = (t - pred) / t
    else:
        res_cv = res
    out = []
    for r in (res, res_cv):
        wm = np.array([r[win_id == w].mean() for w in np.unique(win_id)])
        within = r - wm[win_id]
        out.append((100 * np.sqrt((r ** 2).mean()), 100 * np.sqrt((within ** 2).mean()), 100 * wm.std()))
    return coef, out, res


def main():
    a = np.load("/work/serving/rig/logs/expert_cost_samples.npy")
    F, layers = build()
    assert np.array_equal(F["rows"], a[:, 2])
    t = a[:, 1]
    win_id = np.repeat(np.arange(28), R)
    F["is16"] = (a[:, 0] == 16384).astype(float)
    F["excess"] = F["sched"] - F["balanced"]  # cost units the schedule's imbalance adds over a perfect split
    F["u_narrow"] = sum(F[f"u{nv}"] for nv in NV[:4])
    F["u_wide"] = sum(F[f"u{nv}"] for nv in NV[4:])
    F["wcost_units"] = sum(F[f"u{nv}"] * wcost(nv) for nv in NV)
    F["work"] = F["wcost_units"] + CA * F["a_units"]
    models = {
        "routes + T": ["rows", "is16"],
        "schedule makespan + launches + T": ["sched", "launches", "is16"],
        "balanced work + excess + launches + T": ["balanced", "excess", "launches", "is16"],
        "W work (wcost) + A units + launches + T": ["wcost_units", "a_units", "launches", "is16"],
        "narrow / wide W units + A units + launches + T": ["u_narrow", "u_wide", "a_units", "launches", "is16"],
        "units per variant (8) + A units + launches + T": [f"u{nv}" for nv in NV] + ["a_units", "launches", "is16"],
        "units per variant + A + experts + passes + launches + T": [f"u{nv}" for nv in NV]
        + ["a_units", "a_experts", "w_experts", "w_passes", "launches", "is16"],
        "units per variant + A + items + excess + launches + T": [f"u{nv}" for nv in NV]
        + ["a_units", "items", "excess", "launches", "is16"],
    }
    print("in-sample rms / within / window-sd   |   leave-one-window-out rms / within / window-sd")
    results = {}
    for name, cols in models.items():
        coef, ((r0, w0, s0), (r1, w1, s1)), res = evaluate(F, t, win_id, cols)
        print(f"{name:60s} {r0:5.2f} {w0:5.2f} {s0:5.2f}  | {r1:5.2f} {w1:5.2f} {s1:5.2f}")
        results[name] = dict(cols=cols, coef=list(coef), insample=(r0, w0, s0), loo=(r1, w1, s1))
    name = "units per variant (8) + A units + launches + T"
    coef = results[name]["coef"]
    print("\nper-unit cost by variant (us) from that fit, vs the kernel's wcost table x the A-unit cost:")
    ka = coef[1 + len(NV)]
    for nv, k in zip(NV, coef[1 : 1 + len(NV)]):
        print(f"  nv {nv:3d}: {k:7.3f} us per unit = {k / ka * CA:6.1f} CA-units (table {wcost(nv)}) | units in data {F[f'u{nv}'].sum():9.0f}")
    print(f"  A unit {ka:.4f} us; launch {coef[-2]:.1f} us; 16K {coef[-1]:.1f} us; const {coef[0]:.1f} us")
    # window effect after the per-variant model, against the layer
    _, _, res = evaluate(F, t, win_id, models[name], cv=False)
    wm = np.array([res[win_id == w].mean() for w in range(28)])
    print("window means (%):", " ".join(f"{100 * v:+.1f}" for v in wm))
    print(f"corr(window mean, layer): 16K {np.corrcoef(layers[:16], wm[:16])[0, 1]:+.2f}, 8K {np.corrcoef(layers[16:], wm[16:])[0, 1]:+.2f}")
    mix = F["u_wide"] / np.maximum(F["u_wide"] + F["u_narrow"], 1)
    mixw = mix.reshape(28, R).mean(1)
    print(f"window wide-unit share vs layer: corr {np.corrcoef(mixw, layers)[0, 1]:+.2f}; "
          f"A-unit share vs layer {np.corrcoef((F['a_units'] / F['rows']).reshape(28, R).mean(1), layers)[0, 1]:+.2f}")
    np.savez("/work/serving/research/b58/expert_class_features.npz", t=t, layers=layers, **F)
    json.dump(results, open("/work/serving/research/b58/expert_class_fit.json", "w"), indent=1)


if __name__ == "__main__":
    main()
