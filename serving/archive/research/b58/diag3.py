"""(1) The launch step in the raw data: residual of time = a + b routes (+ T) by rows in the last launch.
(2) Does the layer predict the window effect out of sample once model S is used?"""
import numpy as np
R, FILL = 8, 8185
f = np.load("/work/serving/research/b58/expert_class_features.npz")
t, rows, is16, layers = f["t"], f["rows"], f["is16"], f["layers"]
win = np.repeat(np.arange(28), R)
X = np.column_stack([np.ones(len(t)), rows, is16])
c, *_ = np.linalg.lstsq(X, t, rcond=None)
res = (t - X @ c) / t
wm = np.array([res[win == w].mean() for w in range(28)])
within = res - wm[win]
nl = f["launches"]
tail = rows - (nl - 1) * FILL
print("routes-only model (+T): within-window residual by the rows in the last launch (launches >= 2)")
for lo, hi in ((0, 500), (500, 1500), (1500, 4000), (4000, 8200)):
    m = (nl >= 2) & (tail > lo) & (tail <= hi)
    print(f"  last launch {lo:5d}-{hi:5d} rows: n {m.sum():3d}, mean within-window residual {100 * within[m].mean():+.2f}%, "
          f"mean excess time {np.mean(within[m] * t[m]):+.0f} us")
m = nl == 1
print(f"  single launch: n {m.sum():3d}, mean {100 * within[m].mean():+.2f}%")
# (2)
X = np.column_stack([np.ones(len(t)), f["wcost_units"], f["a_units"], f["launches"], is16])
c, *_ = np.linalg.lstsq(X, t, rcond=None)
res = (t - X @ c) / t
wm = np.array([res[win == w].mean() for w in range(28)])
print(f"\nmodel S window means: sd {100 * wm.std():.2f}%; corr with layer {np.corrcoef(wm, layers)[0, 1]:+.2f}, "
      f"with window order {np.corrcoef(wm, np.arange(28))[0, 1]:+.2f}")
for name, Z in (("layer", layers[:, None]), ("order", np.arange(28)[:, None]), ("layer + order", np.column_stack([layers, np.arange(28)]))):
    pred = np.empty(28)
    for w in range(28):
        k = np.arange(28) != w
        A = np.column_stack([np.ones(27), Z[k]])
        cc, *_ = np.linalg.lstsq(A, wm[k], rcond=None)
        pred[w] = np.concatenate([[1], Z[w]]) @ cc
    print(f"  window mean predicted from {name:14s} (leave one out): residual sd {100 * (wm - pred).std():.2f}% (from {100 * wm.std():.2f}%)")
