#!/usr/bin/env python3
"""Offline: how often would a GPU-side LRU cache of C (layer, expert) entries hit during decode?
Uses recorded gen_experts ([steps, 62, 8]) of every turn under a records dir.
    python -I cache_sim.py /nvme/records/<run> [--sizes 100,300,500,1000,2000]
Also reports the reuse of a layer's experts between consecutive decode steps.
"""

import argparse
import collections
import glob
import os

from safetensors.torch import load_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--sizes", default="100,300,500,1000,2000,4000")
    ap.add_argument("--fp4-only", action="store_true", default=True)
    args = ap.parse_args()
    sizes = [int(x) for x in args.sizes.split(",")]
    files = sorted(glob.glob(os.path.join(args.path, "**", "record.safetensors"), recursive=True))
    tot = {c: [0, 0] for c in sizes}
    reuse_num = reuse_den = 0
    for f in files:
        g = load_file(f)["gen_experts"]  # [steps, 62, 8]
        if g.shape[0] < 2:
            continue
        layers = range(1, 61) if args.fp4_only else range(62)
        for c in sizes:
            lru = collections.OrderedDict()
            for s in range(g.shape[0]):
                for L in layers:
                    for e in g[s, L].tolist():
                        k = (L, e)
                        if k in lru:
                            lru.move_to_end(k)
                            tot[c][0] += 1
                        else:
                            lru[k] = True
                            if len(lru) > c:
                                lru.popitem(last=False)
                        tot[c][1] += 1
        for s in range(1, g.shape[0]):
            for L in layers:
                a, b = set(g[s - 1, L].tolist()), set(g[s, L].tolist())
                reuse_num += len(a & b)
                reuse_den += len(b)
    print(f"{len(files)} turns")
    print(f"fraction of a layer's experts also used by the previous decode step: {reuse_num / max(1, reuse_den):.3f}")
    for c in sizes:
        h, n = tot[c]
        print(f"LRU {c:5d} entries ({c * 27 / 1024:.1f} GiB of NVFP4 experts): hit rate {h / max(1, n):.3f}")


if __name__ == "__main__":
    main()
