"""Decode replicas: move rules and table layouts compared on recorded routing (CPU only).

    python3 analysis/decode_replica_rules2.py
Reported: mean over steps and layers of the largest per-rank expert count, B = 1 / 4 / 16 / 32.
Tables (from the first N prompt rows of one other conversation): `global` = the 8 R most popular experts, hosts
round-robin; `per owner` = each rank's R most popular experts, hosts chosen to be the idlest ranks on average.
Rules: `pass` = one pass in table order, move iff D[host] + 1 < D[owner]; `busiest` = repeat: of the routed entries
with D[host] + 1 < D[owner] take the one whose owner has the most experts (ties: table order).
"""
import numpy as np

R, L, G = 8, 32, 256
A = "real/analysis/"


def table_global(pop, slots):
    table, free, nxt = [], [slots] * R, 0
    for e in np.argsort(-pop, kind="stable"):
        if sum(free) == 0:
            break
        for _ in range(R):
            h = nxt % R
            nxt += 1
            if free[h] and h != e // L:
                table.append((int(e), h))
                free[h] -= 1
                break
    return table


def table_per_owner(pop, slots):
    """Each rank's `slots` most popular experts; hosts: the ranks with the least popularity mass first."""
    mass = pop.reshape(R, L).sum(1)
    hosts_by_idle = list(np.argsort(mass, kind="stable"))
    free = [slots] * R
    entries = []
    for o in range(R):
        top = np.argsort(-pop[L * o : L * o + L], kind="stable")[:slots]
        entries += [(int(pop[L * o + j]), L * o + int(j)) for j in top]
    entries.sort(key=lambda t: (-t[0], t[1]))
    table = []
    for _, e in entries:
        h = next((h for h in hosts_by_idle if free[h] and h != e // L), None)
        if h is None:
            continue
        free[h] -= 1
        table.append((e, int(h)))
        # rotate so the hosts fill evenly
        hosts_by_idle.append(hosts_by_idle.pop(hosts_by_idle.index(h)))
    return table


def rule_pass(touched, d, table):
    d = d.copy()
    for e, h in table:
        o = e // L
        if touched[e] and d[h] + 1 < d[o]:
            d[o] -= 1
            d[h] += 1
    return d


def rule_busiest(touched, d, table):
    d = d.copy()
    cand = [(e, h) for e, h in table if touched[e]]
    while True:
        best = None
        for i, (e, h) in enumerate(cand):
            o = e // L
            if d[h] + 1 < d[o] and (best is None or d[o] > d[cand[best][0] // L]):
                best = i
        if best is None:
            return d
        e, h = cand.pop(best)
        d[e // L] -= 1
        d[h] += 1


def main():
    dec = np.asarray(np.load(A + "routes_night1.npy", mmap_mode="r")[:, 1:61]).astype(np.int64)
    place = np.load(A + "routes_long_place1.npy", mmap_mode="r")
    bounds = np.load(A + "routes_long_place1.bounds.npy")
    T, NL, _ = dec.shape
    rng = np.random.default_rng(5)
    layers = np.sort(rng.choice(NL, size=12, replace=False))
    steps = {B: (rng.integers(0, T - 8, size=(300, B))[:, :, None] + np.arange(8)[None, None, :]).reshape(300, -1)
             for B in (1, 4, 16, 32)}
    pre = {}
    for B in steps:
        for li in layers:
            for si, idx in enumerate(steps[B]):
                touched = np.zeros(G, dtype=bool)
                touched[dec[idx, li].reshape(-1)] = True
                pre[B, li, si] = (touched, touched.reshape(R, L).sum(1))
    print("no replicas:".ljust(58) + " ".join(f"B={B}: {np.mean([pre[B, li, si][1].max() for li in layers for si in range(300)]):5.2f}" for B in steps))
    for n in (8192, 16384):
        for slots in (1, 2, 3, 4):
            for tname, tf in (("global", table_global), ("per owner", table_per_owner)):
                for rname, rf in (("pass", rule_pass), ("busiest", rule_busiest)):
                    out = []
                    for B in steps:
                        vals = []
                        for conv in (0, 5):
                            lo = int(bounds[conv])
                            for li in layers:
                                pop = np.bincount(np.asarray(place[lo : lo + n, 1 + li]).reshape(-1).astype(np.int64), minlength=G)
                                table = tf(pop, slots)
                                vals += [rf(*pre[B, li, si], table).max() for si in range(300)]
                        out.append(np.mean(vals))
                    print(f"N={n:5d} R={slots} table {tname:9s} rule {rname:7s}:".ljust(58)
                          + " ".join(f"B={B}: {v:5.2f}" for B, v in zip(steps, out)), flush=True)


if __name__ == "__main__":
    main()
