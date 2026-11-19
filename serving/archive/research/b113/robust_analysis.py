"""b113: from replica_net_bench.py --npz dumps: paired SE of net(R=4) - net(R=1) over windows, and the machinery cost
(on - hand, per rank) regressed on the number of routed table entries (the serial replica_moves loop) and R.
    python3 research/b113/robust_analysis.py research/b113/robust.npz
"""
import sys

import numpy as np

base = sys.argv[1]
for b in (1, 4, 16, 32):
    try:
        z = np.load(base.replace(".npz", f"_b{b}.npz"))
    except FileNotFoundError:
        continue
    tim = z["tim"].mean(axis=0)  # [windows, ranks, variants], rounds averaged
    names = list(z["names"])
    j = {n: i for i, n in enumerate(names)}
    slow = tim.max(axis=1)  # [windows, variants]
    net = {K: slow[:, j["off"]] - slow[:, j[f"on_{K}"]] for K in (1, 2, 3, 4)}
    d41 = net[4] - net[1]
    d42 = net[4] - net[2]
    print(f"B={b}: net R=4 - R=1 {d41.mean():+.2f} us/layer (paired SE {d41.std(ddof=1) / np.sqrt(len(d41)):.2f}), "
          f"R=4 - R=2 {d42.mean():+.2f} (SE {d42.std(ddof=1) / np.sqrt(len(d42)):.2f}); "
          + ", ".join(f"net R={K} {net[K].mean():.2f}" for K in (1, 2, 3, 4)))
    # cost per rank: on - hand, mean over ranks per window, against routed table entries
    xs, ys = [], []
    for K in (1, 2, 3, 4):
        c = (tim[:, :, j[f"on_{K}"]] - tim[:, :, j[f"hand_{K}"]]).mean(axis=1)
        xs.append(np.stack([np.ones_like(c), z[f"touched_{K}"].astype(float)], axis=1))
        ys.append(c)
        print(f"   R={K}: routed table entries {z[f'touched_{K}'].mean():5.1f}, cost mean rank {c.mean():.2f} us")
    X, Y = np.concatenate(xs), np.concatenate(ys)
    (a, s), *_ = np.linalg.lstsq(X, Y, rcond=None)
    print(f"   fit: cost = {a:.2f} us + {s:.3f} us per routed table entry")
