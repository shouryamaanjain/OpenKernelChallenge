"""Is the 'one launch got slower' a per-window (GPU state) offset? new/old ratio per call, grouped by window."""
import numpy as np
old = np.load("/work/serving/rig/logs/launch-size-8192.npy")
new = np.load("/work/serving/rig/logs/launch-size-20480b.npy")
r = new[:, 4] / old[:, 4]
rows = old[:, 3]
T = old[:, 0]
FILL = 8185
lo = np.ceil(rows / FILL)  # approximate old launch count (exact within 7 rows)
for t in (16384, 8192):
    print(f"T={t}: per window, ratio new/old of one-launch calls | of multi-launch calls | old-run mean us of the window")
    for w in range(8):
        m = (T == t) & (old[:, 1] == w)
        one = m & (lo == 1)
        multi = m & (lo > 1)
        f1 = f"{r[one].mean():.3f} (n {one.sum()})" if one.any() else "   -     "
        f2 = f"{r[multi].mean():.3f} (n {multi.sum()})" if multi.any() else "   -     "
        print(f"  window {w}: {f1:14s} | {f2:14s} | {old[m, 4].mean():7.1f}")
    m = T == t
    one = m & (lo == 1)
    if one.sum() > 3:
        w = old[:, 1]
        wm = np.array([r[one & (w == k)].mean() for k in range(8) if (one & (w == k)).any()])
        within = np.concatenate([r[one & (w == k)] - r[one & (w == k)].mean() for k in range(8) if (one & (w == k)).sum() > 1])
        print(f"  one-launch calls: mean ratio {r[one].mean():.3f}, sd of window means {wm.std():.3f}, within-window sd {within.std():.3f}")
# old-run vs new-run order effect: ratio against the call's position in the run
pos = np.arange(len(r))
for t in (16384, 8192):
    m = T == t
    print(f"T={t}: corr(ratio, position in run) {np.corrcoef(pos[m], r[m])[0, 1]:+.2f}")
