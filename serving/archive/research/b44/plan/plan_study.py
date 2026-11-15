"""Batch 44 job 1: lending-plan rules on the recorded routing and on adversarial routing (CPU only).

    docker exec -e CUDA_VISIBLE_DEVICES= -w /tmp okc-serve nice -n 19 python3 -I \
        /work/serving/research/b44/plan/plan_study.py

Recorded stream: the same passes as rig/analysis/jit_mirror_sim.py and research/b33/eplb_cost_sim.py (prompts of
routes_long_place1 + routes_long_gen1 cut into 16,384-token passes, remainders >= 4,096 kept; layers 1..60).
For each pass and layer the per-expert routes are counted per token eighth, so a plan's token-index split is
evaluated with the routes it really moves, not with c * k / G. Reports, per rule: busiest / mean (sum over layers
and passes) estimated by the plan and actual, the expert-time change against no lending, loans per layer, the
sequential steps, and harm: layers where the actual busiest after lending exceeds the busiest before.
"""
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plan_ref as P  # noqa: E402

E, R, PER = 256, 8, 32
CHUNK, MIN_TOKENS = 16384, 4096
LAYERS = range(1, 61)
DATA = str(HERE.parents[2] / "rig" / "real" / "analysis")  # serving/rig/real/analysis on the host or in okc-serve


def counts8_of(blk):
    """blk: routes [T, L, 8] -> [L, 256, 8] routes per expert per token eighth."""
    t = blk.shape[0]
    eighth = (np.arange(t) * 8) // t
    out = np.zeros((blk.shape[1], E, 8), np.int64)
    key_e = blk.astype(np.int64) * 8 + eighth[:, None, None]
    for li in range(blk.shape[1]):
        out[li] = np.bincount(key_e[:, li, :].reshape(-1), minlength=E * 8)[: E * 8].reshape(E, 8)
    return out


def stream(chunk, keep_min, every=1, limit=None):
    out = []
    for name in ("routes_long_place1", "routes_long_gen1"):
        routes = np.load(f"{DATA}/{name}.npy", mmap_mode="r")
        bounds = np.load(f"{DATA}/{name}.bounds.npy")
        n = 0
        for p in range(len(bounds) - 1):
            for s in range(int(bounds[p]), int(bounds[p + 1]), chunk):
                e = min(s + chunk, int(bounds[p + 1]))
                if e - s < keep_min:
                    continue
                n += 1
                if n % every:
                    continue
                out.append(counts8_of(np.asarray(routes[s:e, 1:61, :])))
                if limit and len(out) >= limit:
                    return np.stack(out)
    return np.stack(out)


def synthetic(kind, rng, T=16384, n=40):
    """[n, 60, 256, 8] counts per token eighth for adversarial routing."""
    out = np.zeros((n, 60, E, 8), np.int64)
    eighth = (np.arange(T) * 8) // T
    for i in range(n):
        for li in range(60):
            if kind == "uniform":
                ids = np.argpartition(rng.random((T, E)), 8, axis=1)[:, :8]  # 8 distinct experts per token
            elif kind == "onehot_rank0":
                ids = np.tile(np.arange(8), (T, 1))  # every token to experts 0..7, all on rank 0
            elif kind == "onehot_spread":
                ids = np.tile(np.arange(8) * PER, (T, 1))  # every token to one expert per rank
            elif kind == "front_loaded":
                # rank 0's experts 0..7 take every token of the first eighth (all 8 slots), the rest is uniform:
                # an estimate c * k / 8 badly misjudges what a split of those experts moves
                ids = np.argpartition(rng.random((T, E)), 8, axis=1)[:, :8]
                ids[: T // 8] = np.arange(8)
            elif kind == "onehot_mixed":
                ids = np.tile(np.array([0, 1, 2, 32, 33, 64, 96, 128]), (T, 1))
            else:
                raise ValueError(kind)
            key = ids * 8 + eighth[:, None]
            out[i, li] = np.bincount(key.reshape(-1), minlength=E * 8).reshape(E, 8)
    return out


RULES = {
    # name: kwargs of plan_ref.plan ("T10": penalty = tokens // 10 routes, the borrowed call's fixed cost)
    "est-reeval-G8-S1": dict(S=1, G=8, pick="fit", donor="reeval"),
    "est-reeval-G4-S1": dict(S=1, G=4, pick="fit", donor="reeval"),
    "est-reeval-G2-S1": dict(S=1, G=2, pick="fit", donor="reeval"),
    "est-hot-reeval-G8-S1": dict(S=1, G=8, pick="hot", donor="reeval"),
    "est-sorted-G8-S1": dict(S=1, G=8, pick="fit", donor="sorted"),
    "est-reeval-G8-S2": dict(S=2, G=8, pick="fit", donor="reeval"),
    "exact-reeval-G8-S1": dict(S=1, G=8, pick="fit", donor="reeval", exact=True),
    "exact-reeval-G8-S1-H1": dict(S=1, G=8, pick="fit", donor="reeval", exact=True, host_limit=1),
    "exact-sorted-G8-S1-H1": dict(S=1, G=8, pick="fit", donor="sorted", exact=True, host_limit=1),
    "exact-reeval-G8-S1-H1-T10": dict(S=1, G=8, pick="fit", donor="reeval", exact=True, host_limit=1,
                                      penalty="T10"),
    "exact-reeval-G8-S2": dict(S=2, G=8, pick="fit", donor="reeval", exact=True),
    "exact-reeval-G8-S2-H2": dict(S=2, G=8, pick="fit", donor="reeval", exact=True, host_limit=2),
    "exact-reeval-G8-S2-H2-T10": dict(S=2, G=8, pick="fit", donor="reeval", exact=True, host_limit=2,
                                      penalty="T10"),
}
SHORT = ["est-reeval-G8-S1", "exact-reeval-G8-S1-H1", "exact-reeval-G8-S1-H1-T10", "exact-sorted-G8-S1-H1",
         "exact-reeval-G8-S2-H2", "exact-reeval-G8-S2-H2-T10"]


def run(c8, kwargs):
    """c8: [P, L, 256, 8]. Returns stats dict."""
    G = kwargs["G"]
    mx0 = mx_est = mx_act = mean = 0
    loans = steps_max = harm = harm_est = 0
    worst_harm = 1.0
    for pi in range(c8.shape[0]):
        for li in range(c8.shape[1]):
            cnt8 = c8[pi, li]
            counts = cnt8.sum(1)
            base = counts.reshape(R, PER).sum(1)
            kw = dict(kwargs)
            if kw.get("penalty") == "T10":
                kw["penalty"] = int(counts.sum()) // 8 // 10
            exp, bor, kk, load_g, steps = P.plan(counts, counts8=cnt8, **kw)
            act = P.evaluate(cnt8, exp, bor, kk, G)
            scale = 1 if kw.get("exact") else G
            b0, best, bact = int(base.max()), int(load_g.max()), int(act.max())
            mx0 += b0
            mx_est += best / scale
            mx_act += bact
            mean += counts.sum() / R
            loans += int((exp >= 0).sum())
            steps_max = max(steps_max, steps)
            if bact > b0:
                harm += 1
                worst_harm = max(worst_harm, bact / b0)
            if best > scale * b0:
                harm_est += 1
    n = c8.shape[0] * c8.shape[1]
    return dict(base=mx0 / mean, est=mx_est / mean, act=mx_act / mean, loans=loans / n, steps=steps_max,
                harm=harm, harm_est=harm_est, worst=worst_harm, n=n)


def report(title, c8, rules):
    print(f"\n## {title}: {c8.shape[0]} passes x {c8.shape[1]} layers; tokens per pass "
          f"{int(c8[0, 0].sum()) // 8}")
    print(f"  {'rule':28s} {'busiest/mean':>12s} {'planned':>8s} {'actual':>8s} {'change':>7s} {'loans/layer':>11s} "
          f"{'steps':>5s} {'harmed layers':>13s} {'worst':>6s}")
    for name in rules:
        st = run(c8, RULES[name])
        print(f"  {name:28s} {st['base']:12.3f} {st['est']:8.3f} {st['act']:8.3f} "
              f"{100 * (st['act'] / st['base'] - 1):+6.1f}% {st['loans']:11.2f} {st['steps']:5d} "
              f"{st['harm']:6d}/{st['n']:<6d} {st['worst']:6.3f}", flush=True)


def main():
    t0 = time.time()
    rng = np.random.default_rng(0)
    rec = stream(CHUNK, MIN_TOKENS)
    print(f"recorded stream: {rec.shape[0]} passes ({time.time() - t0:.0f} s to count)")
    report("recorded 16K passes", rec, list(RULES))
    small = stream(4096, 4096, every=20, limit=60)
    report("recorded 4,096-row passes (every 20th)", small, SHORT)
    last = stream(8624, 8624, every=10, limit=60)
    report("recorded 8,624-row passes (every 10th)", last, SHORT)
    zero = rec[:40].copy()
    zero[:, :, 3 * PER : 4 * PER, :] = 0  # rank 3 gets no routes
    report("recorded passes with rank 3 at zero routes", zero, SHORT)
    for kind in ("uniform", "front_loaded", "onehot_rank0", "onehot_spread", "onehot_mixed"):
        syn = synthetic(kind, rng, n=4 if kind in ("uniform", "front_loaded") else 2)
        report(f"synthetic {kind}", syn, SHORT)
    print(f"\ntotal {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
