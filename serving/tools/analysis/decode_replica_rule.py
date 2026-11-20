"""The exact per-step rule of decode replicas, as the kernel would run it (CPU reference; step 0 of
research/b63/replica_plan.md).

    python3 analysis/decode_replica_rule.py
Table: per layer, the 8 R most popular experts by the routing of the first N prompt rows of one conversation
(stable argsort, ties to the lowest id), hosts dealt round-robin over the ranks in that order, never the owner.
Rule, per step (the ids of all its tokens): one pass over the table, most popular first; a touched entry moves to
its host iff D[host] + 1 < D[owner]; D = experts a rank would run (the kernel's rule, wt-m).
Reported: mean over steps and layers of the largest D, for R = 2 / 4 and N = 4,096 / 8,192 / 16,384, with the
table built from two different conversations.
"""
import numpy as np

R_RANKS, L = 8, 32
A = "real/analysis/"


def build_table(pop, slots):
    """[(expert, host)] most popular first."""
    table, free, nxt = [], [slots] * R_RANKS, 0
    for e in np.argsort(-pop, kind="stable"):
        if sum(free) == 0:
            break
        for _ in range(R_RANKS):
            h = nxt % R_RANKS
            nxt += 1
            if free[h] and h != e // L:
                table.append((int(e), h))
                free[h] -= 1
                break
    return table


def assign_reference(ids, table):
    """ids: the step's global expert ids (any shape). Returns {expert: host} of the moved experts and D."""
    touched = np.zeros(R_RANKS * L, dtype=bool)
    touched[np.asarray(ids).reshape(-1)] = True
    d = touched.reshape(R_RANKS, L).sum(1)
    moved = {}
    for e, h in table:
        o = e // L
        # (the host always has an idle slot for it: d[h] < L - 1, and a slot it lent counts as idle)
        if touched[e] and d[h] + 1 < d[o]:
            d[o] -= 1
            d[h] += 1
            moved[e] = h
    return moved, d


def main():
    dec = np.asarray(np.load(A + "routes_night1.npy", mmap_mode="r")[:, 1:61]).astype(np.int64)
    place = np.load(A + "routes_long_place1.npy", mmap_mode="r")
    bounds = np.load(A + "routes_long_place1.bounds.npy")
    T, NL, _ = dec.shape
    rng = np.random.default_rng(5)
    layers = np.sort(rng.choice(NL, size=12, replace=False))
    steps = {B: (rng.integers(0, T - 8, size=(300, B))[:, :, None] + np.arange(8)[None, None, :]).reshape(300, -1)
             for B in (1, 4, 16, 32)}
    base = {B: np.mean([np.bincount(np.unique(dec[idx, li]) // L, minlength=R_RANKS).max()
                        for li in layers for idx in steps[B]]) for B in steps}
    print("no replicas:".ljust(44) + " ".join(f"B={B}: {base[B]:5.2f}" for B in steps))
    for slots in (2, 4):
        for conv in (0, 5):
            for n in (4096, 8192, 16384):
                lo = int(bounds[conv])
                tables = {li: build_table(np.bincount(np.asarray(place[lo : lo + n, 1 + li]).reshape(-1).astype(np.int64),
                                                      minlength=R_RANKS * L), slots) for li in layers}
                out = []
                for B in steps:
                    out.append(np.mean([assign_reference(dec[idx, li], tables[li])[1].max()
                                        for li in layers for idx in steps[B]]))
                print(f"R={slots}, conversation {conv}, first {n:6d} rows:".ljust(44)
                      + " ".join(f"B={B}: {v:5.2f}" for B, v in zip(steps, out)))


if __name__ == "__main__":
    main()
