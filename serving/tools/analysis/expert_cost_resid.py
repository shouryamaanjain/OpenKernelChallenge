"""Where the residual of time = a + b routes sits in bench/expert_cost_fit.py's samples (CPU)."""
import numpy as np

L, G, R, FILL = 32, 256, 8, 8192 - 7
a = np.load("/home/ubuntu/okc-work/serving/rig/logs/expert_cost_samples.npy")
routes = np.load("/home/ubuntu/okc-work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
t, n = a[:, 1], a[:, 2]
m16 = a[:, 0] == 16384
X = np.column_stack([np.ones(m16.sum()), n[m16]])
coef, *_ = np.linalg.lstsq(X, t[m16], rcond=None)
res = (t[m16] - X @ coef) / t[m16]
res = res.reshape(-1, R)  # [window, rank]
print("16K rows: residual (measured - fit) / measured, percent")
print("by rank  :", " ".join(f"{100 * v:+5.1f}" for v in res.mean(0)), "| spread of rank means", f"{100 * res.mean(0).std():.1f}")
print("by window:", " ".join(f"{100 * v:+5.1f}" for v in res.mean(1)), "| spread of window means", f"{100 * res.mean(1).std():.1f}")
within = res - res.mean(1, keepdims=True)
print(f"total rms {100 * np.sqrt((res ** 2).mean()):.1f}%, within-window rms {100 * np.sqrt((within ** 2).mean()):.1f}%")
# features per (window, rank) for the within-window part
rng = np.random.default_rng(0)
feats = []
for _ in range(16):
    s = int(rng.integers(0, routes.shape[0] - 16384))
    win = np.asarray(routes[s : s + 16384, int(rng.integers(1, 61)), :]).astype(np.int64)
    for rank in range(R):
        local = (win // L) == rank
        ids = win[local] % L
        c = np.bincount(ids, minlength=L).astype(np.float64)
        p = c / max(c.sum(), 1)
        per_tok = local.sum(1)
        # concentration of the rank's routes on few experts, rows with >= 2 local routes, largest expert share,
        # run structure: how often consecutive local routes (token order) change expert
        order = win[local]
        feats.append((float((p ** 2).sum()), float((per_tok >= 2).sum()) / max(local.any(1).sum(), 1), float(p.max()),
                      float((order[1:] != order[:-1]).mean()) if len(order) > 1 else 0.0,
                      float((c < 128).sum()), float(per_tok.max())))
f = np.array(feats).reshape(16, R, -1)
names = ["sum p^2", "rows with >= 2 routes", "largest share", "expert changes", "experts < 128 routes", "max routes per row"]
for i, name in enumerate(names):
    x = f[:, :, i] - f[:, :, i].mean(1, keepdims=True)
    r = np.corrcoef(x.reshape(-1), within.reshape(-1))[0, 1]
    r_all = np.corrcoef(f[:, :, i].reshape(-1), res.reshape(-1))[0, 1]
    print(f"correlation of the residual with {name:24s}: within window {r:+.2f}, overall {r_all:+.2f}")
