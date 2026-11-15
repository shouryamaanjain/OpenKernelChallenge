"""Batch 58 jobs 2-3 (CPU): what a schedule-aware load buys the lending plan, and what perfect information could add.

Recorded routing (routes_prompt_night1, 8 ranks x 32 experts) in SHARD order (block-cyclic, parts 4 / 2 at 16K / 8K,
as b54/exact_moved.py), layers 1..60, the v2 limits (hosts 2, lent per donor 4, loans 8, smallest loan 512, borrower
charge 512). A rank's own call is rebuilt launch by launch as the kernel does (rows in token order, a token's rows in
one launch, 8,185 rows per launch, per launch W / A classification, passes, variants); a borrower's second call is
one launch over its taken rows.
Cost model S (fitted on rig/logs/expert_cost_samples.npy by expert_class_fit.py, H100):
    t = c0 + c16 [T = 16K] + kW x W work (units x wcost) + kA x A units + kL x active launches
Plans:
    R    wt-g plan_loans (routes; exact moved routes from the (expert, row % 8) histogram)
    L    the same greedy, load = routes + K x ceil(routes / 8,185) per call (integer, from the histogram), min-max rule
    S    the same greedy on model S itself, every candidate recomputed launch by launch (a perfect model)
    O    (job 3) the greedy on the TRUE cost: model S x (1 + eps_rank), eps drawn from the samples' within-window
         residuals of model S, i.e. a plan that knows every rank's unexplained part too
Every plan is scored with model S (jobs 2) and with the true cost of job 3.
Run: python3 -I plan_sim.py [passes per T]
"""
import json
import sys
import types

import numpy as np

R, PER, E, SPLIT = 8, 32, 256, 8
MAX_LOANS, MAX_LENT, MAX_HOSTED, MIN_MOVED, CHARGE = 8, 4, 2, 512, 512
FILL = 8192 - 7
WC = np.zeros(129, dtype=np.int64)
for lo, hi, c in ((1, 16, 152), (17, 32, 182), (33, 48, 208), (49, 64, 244), (65, 80, 145), (81, 96, 162),
                  (97, 112, 173), (113, 128, 192)):
    WC[lo : hi + 1] = c


def load_wtg_plan():
    src = open("/work/serving/wt-g/python/sglang/srt/layers/muse_spark/muse_spark_expert_lending.py").read()
    head = src[: src.index("class _Scratch")]
    keep = [l for l in head.splitlines(True) if not (l.startswith("from sglang") or l.startswith("import torch"))]
    head = "".join(keep)
    head = (head.replace("lending_ops.SPLIT_UNITS", "8").replace("lending_ops.MAX_LENT_EXPERTS", "4")
            .replace("lending_ops.MAX_BORROWED_EXPERTS", "2"))
    mod = types.ModuleType("plan")
    exec(compile(head, "plan", "exec"), mod.__dict__)
    return mod


def work(C):
    """C [launches, experts] route counts -> (W work in wcost units, A units, active launches)."""
    c = C.astype(np.int64)
    isw = c >= 9
    P = np.where(isw, (c + 127) // 128, 0)
    nv = np.where(isw, ((c + np.maximum(P, 1) - 1) // np.maximum(P, 1) + 15) // 16 * 16, 0)
    units = np.where(nv > 64, 96, 48) * P
    w = int((units * WC[np.minimum(nv, 128)]).sum())
    a = int(((c > 0) & ~isw).sum()) * 768
    return w, a, int((C.sum(1) > 0).sum())


class Model:
    def __init__(self, coef, is16):
        self.c0, self.kW, self.kA, self.kL, self.c16 = coef
        self.is16 = is16

    def own(self, w, a, nl):
        return self.c0 + self.c16 * self.is16 + self.kW * w + self.kA * a + self.kL * nl

    def borrowed(self, w, a):
        return self.c0 + self.kW * w + self.kA * a + self.kL


class Pass:
    """One layer-pass: per rank its local routes in row order."""

    def __init__(self, ids):
        self.T = len(ids)
        self.ids = ids
        self.cache = {}
        rows = np.repeat(np.arange(self.T), 8)
        flat = ids.reshape(-1)
        self.rank_rows, self.rank_exp = [], []
        for r in range(R):
            m = (flat // PER) == r
            self.rank_rows.append(rows[m])
            self.rank_exp.append(flat[m] % PER)
        unit = np.arange(self.T) % SPLIT
        self.hist = np.bincount((ids * SPLIT + unit[:, None]).reshape(-1), minlength=E * SPLIT).reshape(E, SPLIT)
        self.prefix = np.concatenate([np.zeros((E, 1), np.int64), self.hist.cumsum(1)], 1)  # prefix[e][s]

    def own_work(self, r, lent):
        key = (r, tuple(lent))
        if key not in self.cache:
            self.cache[key] = self._own_work(r, lent)
        return self.cache[key]

    def _own_work(self, r, lent):
        rows, ex = self.rank_rows[r], self.rank_exp[r]
        if lent:
            keep = np.ones(len(rows), bool)
            for e, s in lent:
                keep &= ~((ex == e - r * PER) & (rows % SPLIT < s))
            rows, ex = rows[keep], ex[keep]
        per_tok = np.bincount(rows, minlength=self.T)
        start = np.cumsum(per_tok) - per_tok
        launch = (start // FILL)[rows]
        nl = int(launch.max()) + 1 if len(rows) else 0
        C = np.bincount(launch * PER + ex, minlength=max(nl, 1) * PER).reshape(-1, PER)
        return work(C)

    def borrowed_work(self, loans):
        if not loans:
            return None
        C = np.array([[self.prefix[e][s] for e, s in loans]])
        return work(C)

    def routes_own(self, r, lent):
        return int(self.hist[r * PER : (r + 1) * PER].sum()) - sum(int(self.prefix[e][s]) for e, s in lent)


def cost_of(p, model, eps, lent, hosted):
    out = []
    for r in range(R):
        t = model.own(*p.own_work(r, lent[r])) * (1 + eps[r])
        bw = p.borrowed_work(hosted[r])
        if bw is not None:
            t += model.borrowed(bw[0], bw[1])
        out.append(t)
    return np.array(out)


def greedy(p, rank_cost, *, all_splits=True):
    """Min-max greedy with the v2 limits; rank_cost(r, lent_r, hosted_r) -> cost."""
    lent = [[] for _ in range(R)]
    hosted = [[] for _ in range(R)]
    cost = [rank_cost(r, lent[r], hosted[r]) for r in range(R)]
    used = set()
    loans = []
    for _ in range(MAX_LOANS):
        donors = [r for r in range(R) if len(lent[r]) < MAX_LENT]
        if not donors:
            break
        d = max(donors, key=lambda r: (cost[r], -r))
        borrowers = [r for r in range(R) if len(hosted[r]) < MAX_HOSTED and r != d]
        if not borrowers:
            break
        b = min(borrowers, key=lambda r: (cost[r], r))
        best = None
        for local in range(PER):
            e = d * PER + local
            if e in used or p.hist[e].sum() == 0:
                continue
            for s in range(1, SPLIT + 1):
                moved = int(p.prefix[e][s])
                if moved < MIN_MOVED:
                    continue
                nd = rank_cost(d, lent[d] + [(e, s)], hosted[d])
                nb = rank_cost(b, lent[b], hosted[b] + [(e, s)])
                val = max(nd, nb)
                if best is None or val < best[0]:
                    best = (val, e, s, nd, nb)
        if best is None or best[0] >= cost[d]:
            break
        _, e, s, nd, nb = best
        lent[d].append((e, s))
        hosted[b].append((e, s))
        used.add(e)
        cost[d], cost[b] = nd, nb
        loans.append((e, d, b, s))
    return lent, hosted


def main():
    passes = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    feats = np.load("/work/serving/research/b58/expert_class_features.npz")
    t = feats["t"]
    win_id = np.repeat(np.arange(28), R)
    # model S, and the launch-aware route model L (exact launches in the fit; ceil(routes / FILL) in the plan)
    cols = [feats["wcost_units"], feats["a_units"], feats["launches"], feats["is16"]]
    X = np.column_stack([np.ones(len(t))] + cols)
    coef, *_ = np.linalg.lstsq(X, t, rcond=None)
    res = (t - X @ coef) / t
    wm = np.array([res[win_id == w].mean() for w in range(28)])
    eps_pool = res - wm[win_id]
    XL = np.column_stack([np.ones(len(t)), feats["rows"], np.ceil(feats["rows"] / FILL), feats["is16"]])
    cl, *_ = np.linalg.lstsq(XL, t, rcond=None)
    rl = (t - XL @ cl) / t
    wl = np.array([rl[win_id == w].mean() for w in range(28)])
    K = int(round(cl[2] / cl[1]))
    print(f"model S: c0 {coef[0]:.1f} us, W {coef[1] * 1e3:.3f} ns per wcost unit, A {coef[2] * 1e3:.2f} ns per A unit, "
          f"launch {coef[3]:.1f} us, 16K {coef[4]:.1f} us; within-window residual {100 * eps_pool.std():.2f}%")
    print(f"model L: c0 {cl[0]:.1f} us, {cl[1] * 1e3:.1f} ns per route, {cl[2]:.1f} us per launch (ceil(routes / 8,185)) "
          f"= K {K} routes, 16K {cl[3]:.1f} us; within-window residual {100 * np.sqrt(((rl - wl[win_id]) ** 2).mean()):.2f}%")
    plan_mod = load_wtg_plan()
    routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
    rng = np.random.default_rng(58)
    Ks = (0, 700, 1000, K, 2200)
    names = ["none", "R"] + [f"L{k}" for k in Ks] + ["S"]
    summary = {}
    for T, parts in ((16384, 4), (8192, 2)):
        rows = T // (parts * R)
        g = np.arange(T)
        tok = ((g % (T // R)) // rows) * (T // parts) + (g // (T // R)) * rows + (g % (T // R)) % rows
        is16 = float(T == 16384)
        m100 = Model((coef[0], coef[1], coef[2], coef[3], coef[4]), is16)
        # H200-like: the weight-streaming terms (A units, per-launch) at 3.35 / 4.8 of the H100 cost (E)
        m200 = Model((coef[0], coef[1], coef[2] * 0.7, coef[3] * 0.7, coef[4]), is16)
        acc = {f"{n}|{sc}": [] for n in names + ["O"] for sc in ("h100", "h200", "true")}
        census = {n: [] for n in ("R", f"L{K}", "S")}
        for _ in range(passes):
            s0 = int(rng.integers(0, routes.shape[0] - T))
            li = int(rng.integers(1, 61))
            p = Pass(np.asarray(routes[s0 : s0 + T, li, :]).astype(np.int64)[tok])
            zero = np.zeros(R)
            eps = rng.choice(eps_pool, size=R)
            plans = {"none": ([[] for _ in range(R)], [[] for _ in range(R)])}
            lr = plan_mod.plan_loans(p.hist.astype(np.int32), num_ranks=R)
            lentR, hostR = [[] for _ in range(R)], [[] for _ in range(R)]
            for loan in lr:
                lentR[loan.donor].append((loan.expert, loan.split))
                hostR[loan.borrower].append((loan.expert, loan.split))
            plans["R"] = (lentR, hostR)

            def cost_L(r, lent_r, hosted_r, k):
                n = p.routes_own(r, lent_r)
                c = n + k * -(-n // FILL)
                if hosted_r:
                    c += sum(int(p.prefix[e][s]) for e, s in hosted_r) + CHARGE
                return c

            def cost_S(r, lent_r, hosted_r, e_r=0.0):
                c = m100.own(*p.own_work(r, lent_r)) * (1 + e_r)
                bw = p.borrowed_work(hosted_r)
                return c + (m100.borrowed(bw[0], bw[1]) if bw is not None else 0.0)

            for k in Ks:
                plans[f"L{k}"] = greedy(p, lambda r, l, h, k=k: cost_L(r, l, h, k))
            plans["S"] = greedy(p, cost_S)
            plans["O"] = greedy(p, lambda r, l, h: cost_S(r, l, h, eps[r]))
            for name, (le, ho) in plans.items():
                if name != "O":
                    acc[f"{name}|h100"].append(cost_of(p, m100, zero, le, ho).max())
                    acc[f"{name}|h200"].append(cost_of(p, m200, zero, le, ho).max())
                acc[f"{name}|true"].append(cost_of(p, m100, eps, le, ho).max())
                if name in census:
                    for r in range(R):
                        _, _, nl = p.own_work(r, le[r])
                        census[name].append((nl, p.routes_own(r, le[r]) - (nl - 1) * FILL))
        print(f"\nT={T} (parts {parts}), {passes} layer-passes; slowest rank's expert stage, mean over passes:")
        print(f"  {'plan':6s} {'model S H100 (us)':>18s} {'vs none':>8s} {'vs R':>7s} | {'H200-like':>9s} {'vs R':>7s} | "
              f"{'true cost (job 3)':>17s} {'vs R':>7s}")
        for name in names + ["O"]:
            row = f"  {name:6s} "
            if name != "O":
                h = np.mean(acc[f"{name}|h100"])
                row += (f"{h:18.1f} {h / np.mean(acc['none|h100']):8.4f} {1 - h / np.mean(acc['R|h100']):+7.2%} | "
                        f"{np.mean(acc[f'{name}|h200']):9.1f} {1 - np.mean(acc[f'{name}|h200']) / np.mean(acc['R|h200']):+7.2%} | ")
            else:
                row += " " * 37 + "|" + " " * 19 + "| "
            tc = np.mean(acc[f"{name}|true"])
            row += f"{tc:17.1f} {1 - tc / np.mean(acc['R|true']):+7.2%}"
            print(row)
        d = 1 - np.array(acc[f"L{K}|h100"]) / np.array(acc["R|h100"])
        print(f"  L{K} vs R per pass (model S H100): p10 {np.percentile(d, 10):+.2%}, median {np.median(d):+.2%}, "
              f"p90 {np.percentile(d, 90):+.2%}, passes worse than R {int((d < -1e-9).sum())}")
        d = 1 - np.array(acc["O|true"]) / np.array(acc["S|true"])
        print(f"  O vs S per pass (true cost): mean {d.mean():+.2%}, median {np.median(d):+.2%}, p90 {np.percentile(d, 90):+.2%}")
        for name, tl in census.items():
            tl = np.array(tl)
            top = int(np.ceil(T / FILL))
            many = tl[:, 0] > top - 1 if T == 16384 else tl[:, 0] >= 2
            many = tl[:, 0] >= (3 if T == 16384 else 2)
            print(f"  plan {name}: own calls by active launches {np.bincount(tl[:, 0].astype(int)).tolist()}; rows in the "
                  f"last launch of the {'3+' if T == 16384 else '2+'}-launch calls: median "
                  f"{np.median(tl[many, 1]) if many.any() else 0:.0f}, p75 {np.percentile(tl[many, 1], 75) if many.any() else 0:.0f}")
        summary[T] = {k: float(np.mean(v)) for k, v in acc.items()}
    json.dump(summary, open("/work/serving/research/b58/plan_sim.json", "w"), indent=1)


if __name__ == "__main__":
    main()
