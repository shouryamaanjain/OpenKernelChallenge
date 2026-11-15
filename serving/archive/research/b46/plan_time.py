"""Batch 46 job 3: host time of the plan rule per layer for a few constant sets (CPU, recorded routing).

    nice -n 19 python3 -I research/b46/plan_time.py
"""
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import plan_grid as G  # noqa: E402


def main():
    layers = []
    for _, c8 in G.passes():
        layers += [c8[li].sum(axis=1) for li in range(60)]
        if len(layers) >= 1200:
            break
    for k in ((4, 2, 512, 512), (8, 2, 256, 256), (8, 3, 128, 128)):
        t0 = time.perf_counter()
        n = 0
        for c in layers:
            n += len(G.plan_loans(c, *k))
        dt = (time.perf_counter() - t0) / len(layers)
        print(f"{k}: {dt * 1e6:.0f} us per layer, {n / len(layers):.2f} loans")


if __name__ == "__main__":
    main()
