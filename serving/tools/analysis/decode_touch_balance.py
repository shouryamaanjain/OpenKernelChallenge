"""Decode: how uneven is the number of experts a rank touches per verify step? (CPU only)

    python3 analysis/decode_touch_balance.py [--routes real/analysis/routes_night1.npy]
A verify step of B requests is modelled as B blocks of 8 consecutive generated tokens taken from random places of
the recording (62 layers, 8 routes per token; expert e lives on rank e // 32). Per layer and step, D_r = distinct
experts touched on rank r: a decode expert kernel streams each touched expert once (9.06 us each on the H100), and
the layer waits for the rank with the most. Reported: mean and max of D_r, and what replicas could do:
  ideal      any touched expert may run on any rank (max = ceil(total / 8))
  top-K      every rank also holds K replicas; the replicated experts are the 8 K most popular ones of the layer
             (popularity from the other half of the recording), dealt to hosts round-robin by popularity rank,
             never to their owner; a touched replicated expert runs on its host when that lowers the larger of
             the two ranks' counts (greedy, most loaded owner first).
"""
import argparse

import numpy as np

R, L = 8, 32


def steps(routes, B, n, rng):
    T = routes.shape[0]
    starts = rng.integers(0, T - 8, size=(n, B))
    idx = starts[:, :, None] + np.arange(8)[None, None, :]
    return routes[idx.reshape(n, -1)]  # [n, B * 8, layers, 8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", default="real/analysis/routes_night1.npy")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--layers", type=int, default=12)
    args = ap.parse_args()
    routes = np.load(args.routes, mmap_mode="r")
    routes = np.asarray(routes[:, 1:61, :]).astype(np.int64)  # the NVFP4 MoE layers
    T, NL, _ = routes.shape
    rng = np.random.default_rng(0)
    half = T // 2
    layer_ids = rng.choice(NL, size=args.layers, replace=False)
    print(f"{T} generated tokens, {NL} layers; {args.steps} steps x {args.layers} layers per batch size; "
          f"popularity from the first half, steps from the second")
    print(f"{'B':>3s} {'mean D':>7s} {'max D':>7s} {'max/mean':>8s} | {'ideal max':>9s} | "
          + " | ".join(f"top-{k} max" for k in (2, 4, 8)) + " | moved per step (top-4)")
    for B in (1, 2, 4, 8, 16, 32):
        st = steps(routes[half:], B, args.steps, rng)
        acc = {"mean": [], "max": [], "ideal": [], 2: [], 4: [], 8: [], "moved": []}
        for li in layer_ids:
            pop = np.bincount(routes[:half, li].reshape(-1), minlength=R * L)
            order = np.argsort(-pop)
            hosts = {}
            for K in (2, 4, 8):
                host = np.full(R * L, -1)
                free = [K] * R
                nxt = 0
                for e in order:
                    if sum(free) == 0:
                        break
                    # the next host with a free slot that is not the owner
                    for _ in range(R):
                        h = nxt % R
                        nxt += 1
                        if free[h] and h != e // L:
                            host[e] = h
                            free[h] -= 1
                            break
                hosts[K] = host
            for s in range(args.steps):
                touched = np.unique(st[s, :, li])
                D = np.bincount(touched // L, minlength=R)
                acc["mean"].append(D.mean())
                acc["max"].append(D.max())
                acc["ideal"].append(-(-touched.size // R))
                for K in (2, 4, 8):
                    host = hosts[K]
                    d = D.copy()
                    moved = 0
                    cand = [e for e in touched if host[e] >= 0]
                    changed = True
                    while changed:
                        changed = False
                        cand.sort(key=lambda e: -d[e // L])
                        for e in cand:
                            o, h = e // L, host[e]
                            if d[h] + 1 < d[o]:
                                d[o] -= 1
                                d[h] += 1
                                cand.remove(e)
                                moved += 1
                                changed = True
                                break
                    acc[K].append(d.max())
                    if K == 4:
                        acc["moved"].append(moved)
        m = {k: float(np.mean(v)) for k, v in acc.items()}
        print(f"{B:3d} {m['mean']:7.2f} {m['max']:7.2f} {m['max'] / m['mean']:8.3f} | {m['ideal']:9.2f} | "
              + " | ".join(f"{m[k]:9.2f}" for k in (2, 4, 8)) + f" | {m['moved']:.2f}", flush=True)


if __name__ == "__main__":
    main()
