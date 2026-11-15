"""Batch 61 job 1 (CPU): route rows v2 per call, measured against model S.

Per call of rig/bench/launch_size_bench.py (rig/logs/launch-size-8192.npy = snap-V4, launch-size-20480b.npy = wt-j;
columns T, window, rank, local rows, best us, checksum) the call's routing is rebuilt from the bench's seed (contiguous
windows, 8 at 16,384 tokens then 8 at 8,192, layer drawn per window). Model S (b58 fit, H100) is evaluated for the old
layout (token order, fill 8,185) and the new one (fill 20,473; rows grouped by expert inside a launch, which leaves the
per-launch counts unchanged). Output: groups by old -> new launch count, S's ratio against the measured ratio, and a
fit of the measured difference (new - old) on per-call quantities.
Run: python3 -I gap_split.py
"""
import sys

import numpy as np

sys.path.insert(0, "/work/serving/research/b58")
import plan_sim as ps  # noqa: E402

L, R = 32, 8


def counts(win, rank, fill):
    local = (win // L) == rank
    per_tok = local.sum(1)
    first = np.cumsum(per_tok) - per_tok
    launch_tok = first // fill
    rows_launch = np.repeat(launch_tok, per_tok)
    e = win[local] % L
    nl = int(rows_launch.max()) + 1 if len(e) else 1
    return np.bincount(rows_launch * L + e, minlength=nl * L).reshape(nl, L)


def main():
    old = np.load("/work/serving/rig/logs/launch-size-8192.npy")
    new = np.load("/work/serving/rig/logs/launch-size-20480b.npy")
    assert np.array_equal(old[:, :4], new[:, :4])
    f = np.load("/work/serving/research/b58/expert_class_features.npz")
    t = f["t"]
    X = np.column_stack([np.ones(len(t)), f["wcost_units"], f["a_units"], f["launches"], f["is16"]])
    coef, *_ = np.linalg.lstsq(X, t, rcond=None)
    routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    rows = []
    i = 0
    for T in (16384, 8192):
        m = ps.Model(tuple(coef), float(T == 16384))
        for wi in range(8):
            s = int(rng.integers(0, routes.shape[0] - T))
            win = np.asarray(routes[s : s + T, int(rng.integers(1, 61)), :]).astype(np.int64)
            for rank in range(R):
                assert int(old[i, 0]) == T and int(old[i, 2]) == rank
                Co, Cn = counts(win, rank, 8185), counts(win, rank, 20473)
                assert int(Co.sum()) == int(old[i, 3])
                wo, ao, lo = ps.work(Co)
                wn, an, ln = ps.work(Cn)
                rows.append(dict(T=T, rows=int(Co.sum()), lo=lo, ln=ln, so=m.own(wo, ao, lo), sn=m.own(wn, an, ln),
                                 mo=float(old[i, 4]), mn=float(new[i, 4]), dW=wn - wo, dA=an - ao,
                                 tok_local=int(((win // L) == rank).any(1).sum())))
                i += 1
    print(f"model S: c0 {coef[0]:.1f}, W {coef[1] * 1e3:.3f} ns/unit, A {coef[2] * 1e3:.2f} ns/unit, launch {coef[3]:.1f}, "
          f"16K {coef[4]:.1f}")
    print(f"{'T':>6s} {'launches':>9s} {'n':>3s} {'rows':>13s} | {'measured old -> new us':>23s} {'meas':>6s} | "
          f"{'S old -> new':>15s} {'S':>6s} | {'meas - S (us)':>13s}")
    groups = {}
    for r in rows:
        groups.setdefault((r["T"], r["lo"], r["ln"]), []).append(r)
    for key in sorted(groups, key=lambda k: (-k[0], k[1], k[2])):
        g = groups[key]
        mo, mn = np.mean([r["mo"] for r in g]), np.mean([r["mn"] for r in g])
        so, sn = np.mean([r["so"] for r in g]), np.mean([r["sn"] for r in g])
        rr = [r["rows"] for r in g]
        print(f"{key[0]:6d} {key[1]:>4d} -> {key[2]:<2d} {len(g):3d} {min(rr):6d}-{max(rr):6d} | {mo:9.1f} -> {mn:9.1f} "
              f"x{mn / mo:.3f} | {so:6.0f} -> {sn:6.0f} x{sn / so:.3f} | {(mn - mo) - (sn - so):+8.1f}")
    # the measured difference against per-call quantities
    d = np.array([r["mn"] - r["mo"] for r in rows])
    feats = {"rows": [r["rows"] for r in rows], "tokens (T)": [r["T"] for r in rows],
             "tokens with a local route": [r["tok_local"] for r in rows],
             "launches removed": [r["lo"] - r["ln"] for r in rows], "S's predicted difference": [r["sn"] - r["so"] for r in rows]}
    F = {k: np.array(v, dtype=float) for k, v in feats.items()}
    for cols in (["S's predicted difference"], ["launches removed"], ["launches removed", "rows"],
                 ["launches removed", "rows", "tokens (T)"], ["S's predicted difference", "rows", "tokens (T)"],
                 ["launches removed", "tokens with a local route", "tokens (T)"]):
        A = np.column_stack([np.ones(len(d))] + [F[c] for c in cols])
        c, *_ = np.linalg.lstsq(A, d, rcond=None)
        res = d - A @ c
        print(f"new - old = {c[0]:+7.1f} us " + " ".join(f"{v:+.4g} x {k}" for k, v in zip(cols, c[1:]))
              + f" | rms {np.sqrt((res ** 2).mean()):.1f} us")
    one = [r for r in rows if r["lo"] == 1 and r["ln"] == 1]
    print("\none-launch calls (same launch, same counts in both builds):")
    for r in one:
        print(f"  T {r['T']:5d} rows {r['rows']:5d} tokens with a local route {r['tok_local']:5d}: {r['mo']:7.1f} -> "
              f"{r['mn']:7.1f} us ({r['mn'] - r['mo']:+6.1f}, x{r['mn'] / r['mo']:.3f}); S predicts no change")


if __name__ == "__main__":
    main()


def window_relative():
    """Residual ratio (measured - S) per call, minus its window's mean: what is left once a per-window offset is
    allowed (the two builds were timed in separate runs; b58 found per-window offsets of +-3-5%)."""
    old = np.load("/work/serving/rig/logs/launch-size-8192.npy")
    new = np.load("/work/serving/rig/logs/launch-size-20480b.npy")
    f = np.load("/work/serving/research/b58/expert_class_features.npz")
    t = f["t"]
    X = np.column_stack([np.ones(len(t)), f["wcost_units"], f["a_units"], f["launches"], f["is16"]])
    coef, *_ = np.linalg.lstsq(X, t, rcond=None)
    routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    res, key, win_of = [], [], []
    i = 0
    for T in (16384, 8192):
        m = ps.Model(tuple(coef), float(T == 16384))
        for wi in range(8):
            s = int(rng.integers(0, routes.shape[0] - T))
            win = np.asarray(routes[s : s + T, int(rng.integers(1, 61)), :]).astype(np.int64)
            for rank in range(R):
                Co, Cn = counts(win, rank, 8185), counts(win, rank, 20473)
                so, sn = m.own(*ps.work(Co)), m.own(*ps.work(Cn))
                res.append(new[i, 4] / old[i, 4] - sn / so)
                key.append((T, Co.shape[0], Cn.shape[0]))
                win_of.append((T, wi))
                i += 1
    res = np.array(res)
    wm = {w: res[[j for j, x in enumerate(win_of) if x == w]].mean() for w in set(win_of)}
    dm = res - np.array([wm[w] for w in win_of])
    print("\nmeasured ratio minus S's ratio, in points: raw mean | after removing each window's mean")
    for k in sorted(set(key), key=lambda k: (-k[0], k[1], k[2])):
        idx = [j for j, x in enumerate(key) if x == k]
        print(f"  T {k[0]:5d} {k[1]} -> {k[2]} launches (n {len(idx):2d}): {100 * res[idx].mean():+5.1f} | {100 * dm[idx].mean():+5.1f}")
    for T in (16384, 8192):
        w = np.array([wm[(T, k)] for k in range(8)])
        print(f"  T {T}: window means of the residual (points): " + " ".join(f"{100 * v:+.1f}" for v in w))


if __name__ == "__main__":
    window_relative()
