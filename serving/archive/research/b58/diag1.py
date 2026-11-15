"""Diagnostics of the schedule-model residual (CPU): per-T intercept, per-sample structure, window-level effect."""
import json
import numpy as np

R = 8
a = np.load("/work/serving/rig/logs/expert_cost_samples.npy")
F0 = np.load("/work/serving/research/b58/expert_sched_features.npy")
keys = json.load(open("/work/serving/research/b58/expert_sched_features.keys.json"))
F = {k: F0[:, i] for i, k in enumerate(keys)}
t = a[:, 1]
T16 = (a[:, 0] == 16384).astype(float)
F["is16"] = T16
win = np.repeat(np.arange(28), R)

def fit(cols, m=None):
    m = np.ones(len(t), bool) if m is None else m
    X = np.column_stack([np.ones(m.sum())] + [F[c][m] for c in cols])
    coef, *_ = np.linalg.lstsq(X, t[m], rcond=None)
    res = (t[m] - X @ coef) / t[m]
    w = win[m]
    wm = np.array([res[w == i].mean() for i in w])
    return coef, res, res - wm

for cols in (["rows"], ["rows", "is16"], ["sched", "launches"], ["sched", "launches", "is16"], ["sched", "is16"]):
    coef, res, within = fit(cols)
    print(f"{'+'.join(cols):28s} rms {100*np.sqrt((res**2).mean()):.2f}% within {100*np.sqrt((within**2).mean()):.2f}%  coef", np.round(coef, 4))
coef, res, within = fit(["sched", "launches", "is16"])
print("\nper sample, 16K windows: rank-ordered residuals (percent), routes, launches")
r = res.reshape(28, R); n = a[:, 2].reshape(28, R); L = F["launches"].reshape(28, R)
for w in range(28):
    o = np.argsort(n[w])
    print(f"w{w:2d} T={int(a[w*R,0]):5d} mean {100*r[w].mean():+5.1f} | " + " ".join(f"{100*r[w,i]:+5.1f}({int(n[w,i]):5d},{int(L[w,i])})" for i in o))
# window mean against window-level imbalance, and the light-ranks-only mean
mx = n.max(1) / n.mean(1)
light = np.array([np.sort(r[w])[:0].mean() if False else r[w][np.argsort(n[w])[:4]].mean() for w in range(28)])
heavy = np.array([r[w][np.argsort(n[w])[4:]].mean() for w in range(28)])
for lab, s in (("16K", slice(0, 16)), ("8K", slice(16, 28))):
    print(lab, "corr(max/mean, mean of 4 lightest) %+.2f, corr(max/mean, mean of 4 heaviest) %+.2f, corr(light, heavy) %+.2f" % (
        np.corrcoef(mx[s], light[s])[0, 1], np.corrcoef(mx[s], heavy[s])[0, 1], np.corrcoef(light[s], heavy[s])[0, 1]))
# within-window residual vs per-sample features (deviation from window mean)
print()
for k in keys + ["rows"]:
    x = F[k].reshape(28, R); x = (x - x.mean(1, keepdims=True)).reshape(-1)
    if x.std() == 0: continue
    print(f"within-window corr with {k:12s}: all {np.corrcoef(x, within)[0,1]:+.2f}  16K {np.corrcoef(x[:128], within[:128])[0,1]:+.2f}  8K {np.corrcoef(x[128:], within[128:])[0,1]:+.2f}")
