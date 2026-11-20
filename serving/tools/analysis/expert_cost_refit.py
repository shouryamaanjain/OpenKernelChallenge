"""Refit the expert-stage time (bench/expert_cost_fit.py samples) with launch-aware features, on the CPU.

The route-row path lays a call's local routes out in token order and cuts it into launches of up to 8,185 routes;
every launch runs each expert it touches in passes of up to 128 routes. So the passes are counted per launch here.
"""
import numpy as np

L, G, R, FILL, PASS = 32, 256, 8, 8192 - 7, 128
a = np.load("/home/ubuntu/okc-work/serving/rig/logs/expert_cost_samples.npy")
routes = np.load("/home/ubuntu/okc-work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
rng = np.random.default_rng(0)
feats = []
for T, windows in ((16384, 16), (8192, 12)):
    for _ in range(windows):
        s = int(rng.integers(0, routes.shape[0] - T))
        win = np.asarray(routes[s : s + T, int(rng.integers(1, 61)), :]).astype(np.int64)
        for rank in range(R):
            local = (win // L) == rank
            per_tok = local.sum(1)
            start = np.cumsum(per_tok) - per_tok
            launch = start // FILL
            n_launch = int(launch.max()) + 1 if per_tok.sum() else 0
            passes = half = small = 0
            for l in range(n_launch):
                ids = win[launch == l][local[launch == l]] % L
                c = np.bincount(ids, minlength=L)
                passes += int(np.ceil(c / PASS).sum())
                small += int(((c > 0) & (c < 9)).sum())  # experts below the wide-path minimum
                half += int((c % PASS > 0).sum())  # partially filled last passes
            feats.append((n_launch, passes, half, small, int((per_tok > 1).sum())))
f = np.array(feats, dtype=np.float64)
assert len(f) == len(a)
t, routes_n = a[:, 1], a[:, 2]
cols = {"launches": f[:, 0], "passes per launch": f[:, 1], "partial passes": f[:, 2], "tiny experts": f[:, 3], "multi-route rows": f[:, 4]}
def fit(names):
    X = np.column_stack([np.ones(len(a)), routes_n] + [cols[n] for n in names])
    coef, *_ = np.linalg.lstsq(X, t, rcond=None)
    res = (X @ coef - t) / t
    return coef, 100 * np.sqrt((res ** 2).mean()), 100 * np.abs(res).max()
for names in ([], ["launches"], ["passes per launch"], ["partial passes"], ["passes per launch", "launches"],
              ["partial passes", "launches"], ["partial passes", "launches", "tiny experts"], ["multi-route rows"]):
    coef, rms, worst = fit(names)
    print(f"routes + {' + '.join(names) or 'nothing':45s}: const {coef[0]:7.1f} us, routes {coef[1] * 1e3:6.1f} ns, "
          + ", ".join(f"{n} {c:8.2f} us" for n, c in zip(names, coef[2:])) + f" | rms {rms:.1f}%, worst {worst:.1f}%")
# per pass size
for T in (16384, 8192):
    m = a[:, 0] == T
    X = np.column_stack([np.ones(m.sum()), routes_n[m]])
    coef, *_ = np.linalg.lstsq(X, t[m], rcond=None)
    res = (X @ coef - t[m]) / t[m]
    print(f"T = {T}: routes only: const {coef[0]:.0f} us, {coef[1] * 1e3:.1f} ns per route, rms {100 * np.sqrt((res ** 2).mean()):.1f}%")
