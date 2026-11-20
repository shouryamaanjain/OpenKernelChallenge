"""Decode replicas: does popularity taken elsewhere pick the right experts? (CPU only)

    python3 analysis/decode_replica_sources.py [--slots 4]
Steps: verify steps of B requests from the recorded generated tokens (routes_night1.npy), as in
decode_touch_balance.py. Replica sets (--slots per rank and layer, the most popular experts of the layer, hosts
dealt round-robin, never the owner) from different popularity sources; reported: mean over steps and layers of the
largest number of experts a rank runs.
"""
import argparse

import numpy as np

R, L = 8, 32
A = "real/analysis/"


def host_map(pop, K):
    host = np.full(R * L, -1)
    free = [K] * R
    nxt = 0
    for e in np.argsort(-pop, kind="stable"):
        if sum(free) == 0:
            break
        for _ in range(R):
            h = nxt % R
            nxt += 1
            if free[h] and h != e // L:
                host[e] = h
                free[h] -= 1
                break
    return host


def balanced_max(touched, host):
    d = np.bincount(touched // L, minlength=R)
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
                changed = True
                break
    return d.max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--layers", type=int, default=10)
    args = ap.parse_args()
    dec = np.asarray(np.load(A + "routes_night1.npy", mmap_mode="r")[:, 1:61]).astype(np.int64)
    T, NL, _ = dec.shape
    rng = np.random.default_rng(1)
    layer_ids = np.sort(rng.choice(NL, size=args.layers, replace=False))
    prompt = np.load(A + "routes_prompt_night1.npy", mmap_mode="r")
    place = np.load(A + "routes_long_place1.npy", mmap_mode="r")
    bounds = np.load(A + "routes_long_place1.bounds.npy")
    gen = np.load(A + "routes_long_gen1.npy", mmap_mode="r")

    def pop_of(arr, lo, hi):
        return [np.bincount(np.asarray(arr[lo:hi, 1 + li]).reshape(-1).astype(np.int64), minlength=R * L) for li in layer_ids]

    sources = {
        "none": None,
        "decode, same recording (oracle)": [np.bincount(dec[:, li].reshape(-1), minlength=R * L) for li in layer_ids],
        "prompts of the same conversations (270K tokens)": pop_of(prompt, 0, prompt.shape[0]),
        "first 16,384 prompt tokens of ONE other conversation": pop_of(place, int(bounds[0]), int(bounds[0]) + 16384),
        "first 16,384 tokens of another one": pop_of(place, int(bounds[5]), int(bounds[5]) + 16384),
        "25 other conversations' prompts (1.36M tokens)": pop_of(place, 0, place.shape[0]),
        "general-text prompts (502K tokens)": pop_of(gen, 0, gen.shape[0]),
        "uniform-random replica choice": [rng.random(R * L) for _ in layer_ids],
    }
    hosts = {k: (None if v is None else [host_map(p, args.slots) for p in v]) for k, v in sources.items()}
    print(f"{args.slots} replica slots per rank and layer; {args.steps} steps x {args.layers} layers; largest per-rank expert count")
    print(f"{'popularity source':52s} " + " ".join(f"B={B:<5d}" for B in (1, 4, 16, 32)))
    rows = {k: [] for k in sources}
    ideal = []
    for B in (1, 4, 16, 32):
        starts = rng.integers(0, T - 8, size=(args.steps, B))
        idx = (starts[:, :, None] + np.arange(8)[None, None, :]).reshape(args.steps, -1)
        acc = {k: [] for k in sources}
        acc_ideal = []
        for j, li in enumerate(layer_ids):
            for s in range(args.steps):
                touched = np.unique(dec[idx[s], li])
                acc_ideal.append(-(-touched.size // R))
                for k in sources:
                    if hosts[k] is None:
                        acc[k].append(np.bincount(touched // L, minlength=R).max())
                    else:
                        acc[k].append(balanced_max(touched, hosts[k][j]))
        for k in sources:
            rows[k].append(float(np.mean(acc[k])))
        ideal.append(float(np.mean(acc_ideal)))
    for k in sources:
        print(f"{k:52s} " + " ".join(f"{v:7.2f}" for v in rows[k]))
    print(f"{'ideal (any expert anywhere)':52s} " + " ".join(f"{v:7.2f}" for v in ideal))


if __name__ == "__main__":
    main()
