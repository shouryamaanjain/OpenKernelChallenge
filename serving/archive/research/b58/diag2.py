"""Window-level effect: per-window within-window rms, layers, global routing features (CPU)."""
import json
import numpy as np

R, L = 8, 32
a = np.load("/work/serving/rig/logs/expert_cost_samples.npy")
F0 = np.load("/work/serving/research/b58/expert_sched_features.npy")
keys = json.load(open("/work/serving/research/b58/expert_sched_features.keys.json"))
F = {k: F0[:, i] for i, k in enumerate(keys)}
F["is16"] = (a[:, 0] == 16384).astype(float)
t = a[:, 1]
X = np.column_stack([np.ones(len(t)), F["sched"], F["launches"], F["is16"]])
coef, *_ = np.linalg.lstsq(X, t, rcond=None)
res = ((t - X @ coef) / t).reshape(28, R)
wmean = res.mean(1)
within = res - wmean[:, None]
routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
print("routes file dtype", routes.dtype, routes.shape)
rng = np.random.default_rng(0)
rows = []
for T, windows in ((16384, 16), (8192, 12)):
    for _ in range(windows):
        s = int(rng.integers(0, routes.shape[0] - T)); li = int(rng.integers(1, 61))
        win = np.asarray(routes[s:s + T, li, :]).astype(np.int64)
        rk = win // L
        distinct_ranks = np.array([len(np.unique(r)) for r in rk[:4096]]).mean()
        same = (win[1:, :, None] == win[:-1, None, :]).any(2).mean()  # share of a token's experts also used by the previous token
        g = np.bincount(win.reshape(-1), minlength=256) / win.size
        rows.append(dict(T=T, s=s, layer=li, distinct_ranks=distinct_ranks, prev_token_overlap=same,
                         expert_hhi=float((g ** 2).sum() * 256), rank_max=float(np.bincount(rk.reshape(-1), minlength=8).max() / (win.size / 8))))
print(f"{'w':>3s} {'T':>5s} {'start':>7s} {'layer':>5s} {'mean%':>6s} {'within rms%':>11s} {'ranks/tok':>9s} {'prev-tok overlap':>16s} {'expert HHI':>10s} {'rank max/mean':>13s}")
for w, r in enumerate(rows):
    print(f"{w:3d} {r['T']:5d} {r['s']:7d} {r['layer']:5d} {100*wmean[w]:+6.1f} {100*np.sqrt((within[w]**2).mean()):11.2f} {r['distinct_ranks']:9.2f} {r['prev_token_overlap']:16.3f} {r['expert_hhi']:10.2f} {r['rank_max']:13.2f}")
for k in ("layer", "distinct_ranks", "prev_token_overlap", "expert_hhi", "rank_max", "s"):
    v = np.array([r[k] for r in rows], dtype=float)
    print(f"window mean vs {k:18s}: 16K {np.corrcoef(v[:16], wmean[:16])[0,1]:+.2f}  8K {np.corrcoef(v[16:], wmean[16:])[0,1]:+.2f}  all {np.corrcoef(v, wmean)[0,1]:+.2f}")
# robust within-window: median absolute, and rms excluding the 3 noisiest windows
wr = np.sqrt((within ** 2).mean(1))
order = np.argsort(wr)[::-1]
print("noisiest windows:", order[:5], np.round(100 * wr[order[:5]], 2))
keep = np.ones(28, bool); keep[order[:3]] = False
print(f"within rms all {100*np.sqrt((within**2).mean()):.2f}%, without the 3 noisiest windows {100*np.sqrt((within[keep]**2).mean()):.2f}%, "
      f"median |within| {100*np.median(np.abs(within)):.2f}% (rms-equivalent {100*1.4826*np.median(np.abs(within)):.2f}%)")
# does window noise go with the window offset? (a noisy period would raise both)
print("corr(|window mean|, window within rms): %+.2f" % np.corrcoef(np.abs(wmean), wr)[0, 1])
print("corr(window mean, window within rms): %+.2f" % np.corrcoef(wmean, wr)[0, 1])
