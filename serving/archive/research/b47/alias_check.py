"""Batch 47 job B (1): does a borrower have a local expert with zero routes in the pass (CPU only)?

    nice -n 19 python3 -I research/b47/alias_check.py

Stream: routes_long_place1 + routes_long_gen1 cut into passes of CHUNK tokens (16,384 and 8,192; remainders >= 4,096
kept), layers 1..60, trivial placement (expert e on rank e // 32). Plan: wt-g's plan_loans (copied in
research/b46/plan_grid.py) with the current constants and with (6, 2, 256, 256). For every loan, the borrower's 32
local experts are inspected in that pass and layer: is one of them at zero routes (an aliasable slot), and if not,
how many routes its least-used expert carries (the cost of evicting that expert to a small second call instead).
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "b46"))
import plan_grid as G  # noqa: E402

E, R, PER = 256, 8, 32


def passes(chunk):
    for name in ("routes_long_place1", "routes_long_gen1"):
        routes = np.load(G.DATA / f"{name}.npy", mmap_mode="r")
        bounds = np.load(G.DATA / f"{name}.bounds.npy")
        for p in range(len(bounds) - 1):
            for s in range(int(bounds[p]), int(bounds[p + 1]), chunk):
                e = min(s + chunk, int(bounds[p + 1]))
                if e - s < 4096:
                    continue
                blk = np.asarray(routes[s:e, 1:61, :]).astype(np.int64)
                yield e - s, np.stack([np.bincount(blk[:, li, :].reshape(-1), minlength=E)[:E] for li in range(60)])


def main():
    for chunk in (16384, 8192):
        for consts in ((4, 2, 512, 512), (6, 2, 256, 256)):
            loans = zero = 0
            mins = []
            any_zero_rank = 0
            layer_n = 0
            full_only = chunk
            for tokens, counts in passes(chunk):
                if tokens != full_only:
                    continue
                for li in range(60):
                    c = counts[li]
                    per_rank = c.reshape(R, PER)
                    layer_n += 1
                    any_zero_rank += int((per_rank == 0).any(axis=1).sum())
                    for expert, donor, borrower, split in G.plan_loans(c, *consts):
                        loans += 1
                        own = per_rank[borrower]
                        if (own == 0).any():
                            zero += 1
                        else:
                            mins.append(int(own.min()))
            mins = np.array(mins) if mins else np.zeros(1, int)
            print(f"passes of {chunk} rows, constants {consts}: {layer_n} layer-passes, {loans} loans; "
                  f"borrower has a zero-route local expert in {zero / max(loans, 1):.1%}; "
                  f"ranks with any zero-route expert {any_zero_rank / max(layer_n * R, 1):.1%}")
            if len(mins):
                q = np.percentile(mins, [10, 50, 90])
                print(f"   otherwise its least-used expert carries: p10 {q[0]:.0f}, median {q[1]:.0f}, p90 {q[2]:.0f} routes "
                      f"(mean routes per expert in such a pass: {chunk * 8 / E:.0f})")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
