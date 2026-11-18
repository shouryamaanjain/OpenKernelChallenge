"""The tree's lending plan on recorded routing (CPU only): balance reached, loans used, plan time, invariants.

    docker exec -e CUDA_VISIBLE_DEVICES= -w /tmp okc-serve nice -n 19 env PYTHONPATH=/work/serving/wt-g/python \
        python3 /work/serving/rig/tests/lending_plan_check.py
Invariants checked for every (pass, layer), against the tree's own limits (loans per layer, experts lent per rank,
experts hosted per rank; 4 / 2 / 1 in patch-S2, 8 / 4 / 2 in lending v2): no expert is lent twice, a lent expert
belongs to its donor, the split is 1..8, and the busiest rank is never busier than without lending. Also random and
degenerate count vectors.
"""
import importlib.util
import time

import numpy as np

from sglang.srt.layers.muse_spark import muse_spark_expert_lending as lending

spec = importlib.util.spec_from_file_location("sim", "/work/serving/research/b33/eplb_cost_sim.py")
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)
E, R, PER = sim.E, sim.R, sim.PER
# patch-S2 has no constant for it: a rank hosts one borrowed expert there
MAX_HOSTED = lending._MAX_BORROWED_PER_RANK if "_MAX_BORROWED_PER_RANK" in vars(lending) else 1
print(f"limits: loans {lending._MAX_LOANS}, lent per rank {lending._MAX_LENT_PER_RANK}, hosted per rank {MAX_HOSTED}")


def by_unit(counts):
    """[E] routes per expert -> [E, 8] per row unit, spread as evenly as integers allow (the recorded counts and the
    synthetic cases have no row positions)."""
    base, extra = np.divmod(counts, 8)
    return base[:, None] + (np.arange(8)[None, :] < extra[:, None])


def check(counts):
    loans = lending.plan_loans(by_unit(counts), num_ranks=R)
    load = counts.reshape(R, PER).sum(1).astype(np.int64)
    before = load.max()
    lends = [0] * R
    hosts = [0] * R
    seen = set()
    for loan in loans:
        assert loan.expert // PER == loan.donor and loan.donor != loan.borrower, loan
        assert 1 <= loan.split <= 8 and loan.expert not in seen, loan
        seen.add(loan.expert)
        lends[loan.donor] += 1
        hosts[loan.borrower] += 1
        moved = int(by_unit(counts)[loan.expert, : loan.split].sum())
        assert moved == loan.routes, (moved, loan)
        load[loan.donor] -= moved
        load[loan.borrower] += moved
    assert len(loans) <= lending._MAX_LOANS and max(lends) <= lending._MAX_LENT_PER_RANK and max(hosts) <= MAX_HOSTED, (lends, hosts)
    # A borrower may end 512 routes above the old maximum only on paper (the plan charges it the extra call).
    assert load.max() <= before, (before, load)
    return load.max(), load.mean(), before, len(loans)


def main():
    counts = sim.chunk_counts(["routes_long_place1", "routes_long_gen1"])
    mx = mn = base = 0.0
    nloans = 0
    t_plan = 0.0
    for t in range(counts.shape[0]):
        for li in range(1, 61):
            c = counts[t, li].astype(np.int64)
            t0 = time.perf_counter()
            lending.plan_loans(by_unit(c), num_ranks=R)
            t_plan += time.perf_counter() - t0
            m, u, b, k = check(c)
            mx += m
            mn += u
            base += b
            nloans += k
    n = counts.shape[0] * 60
    print(f"recorded stream ({counts.shape[0]} passes x 60 layers): busiest / mean {base / mn:.3f} -> {mx / mn:.3f} "
          f"({100 * (mx / base - 1):+.1f}% expert time), {nloans / n:.2f} loans per layer, plan {t_plan / n * 1e6:.0f} us per layer")
    rng = np.random.default_rng(0)
    cases = {
        "uniform random": lambda: rng.multinomial(131072, np.full(E, 1 / E)),
        "zipf": lambda: rng.multinomial(131072, (lambda p: p / p.sum())(1 / np.arange(1, E + 1) ** 1.1)[rng.permutation(E)]),
        "eight experts only": lambda: np.bincount(rng.choice(8, 131072) * 32, minlength=E),
        "one rank only": lambda: np.concatenate([rng.multinomial(131072, np.full(PER, 1 / PER)), np.zeros(E - PER, dtype=np.int64)]),
        "small pass": lambda: rng.multinomial(4096 * 8, np.full(E, 1 / E)),
        "empty": lambda: np.zeros(E, dtype=np.int64),
    }
    for name, make in cases.items():
        mx = mn = base = 0.0
        k = 0
        for _ in range(300):
            m, u, b, kk = check(np.asarray(make(), dtype=np.int64))
            mx += m
            mn += u
            base += b
            k += kk
        ratio = f"{base / mn:.3f} -> {mx / mn:.3f}" if mn else "no routes"
        print(f"{name}: busiest / mean {ratio}, {k / 300:.2f} loans per layer")
    print("RESULT: all invariants hold")


if __name__ == "__main__":
    main()
