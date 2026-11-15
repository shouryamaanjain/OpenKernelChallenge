"""Batch 44: integer reference of per-pass expert lending plans (CPU, numpy only).

A plan maps one layer's routes, counts[256] (int, routes by global expert id; 8 ranks x 32 experts, home = id // 32),
to per-rank loans: for each rank r and lend slot s < S: expert (global id or -1), borrower rank, k units of the
expert's routes (units = 1 / G of its token range; G = 8 eighths, 4 quarters, 2 halves).

Every quantity is an integer; ties go to the lowest index, so every rank computes the same plan from the same counts.
The rule family (parameters of `plan`):
  S        loans a rank may give (1 or 2)
  G        split granularity (8, 4, 2)
  pick     'fit': the donor's expert whose split brings donor and borrower closest to their common level;
           'hot': the donor's hottest expert, split to fit
  donor    'reeval': each loan takes the CURRENT busiest rank, and stops when that rank cannot lend;
           'sorted': ranks sorted once by load, the i-th busiest pairs with the i-th idlest (i < 4 * S), one step
  host_limit  experts a borrower may take (None: any number; 1: at most one donor, so the transfer is one
           point-to-point copy per pair instead of an all-gather)
  penalty  routes added to a borrower's load for its first borrowed expert (the borrowed call's fixed cost)
  exact    plan with the routes a split really moves (counts per token eighth, prefix sums) instead of c * k / G:
           the planned loads are then the actual loads, so the busiest load provably never rises
Acceptance (all rules): a loan must leave the borrower strictly below the donor's load before the loan, so the
planned (estimated) busiest load never rises.
"""
import numpy as np

R, PER, E = 8, 32, 256


def _best_split(c, d_g, G):
    """For one expert with c routes and scaled gap d_g = G * (L_donor - L_host): the k in 1..G whose move c * k
    (scaled by G) is closest to half the gap, never reaching the gap. Returns (k, err) or (0, None)."""
    if c <= 0:
        return 0, None
    k = (d_g + c) // (2 * c)  # round(d_g / (2c)), halves up: the move c * k / G nearest to (L_d - L_h) / 2
    k = min(k, G, (d_g - 1) // c)  # c * k < d_g: the borrower stays below the donor's load
    if k <= 0:
        return 0, None
    return k, abs(d_g - 2 * c * k)


def plan(counts, S=1, G=8, pick="fit", donor="reeval", host_limit=None, penalty=0, exact=False, counts8=None):
    """counts: int array [256] (or counts8 [256, 8] with exact=True). Returns (expert [R, S], borrower [R, S],
    k [R, S]) int32, the planned loads (scaled by G unless exact) and the sequential steps taken."""
    if exact:
        counts8 = np.asarray(counts8, dtype=np.int64)
        counts = counts8.sum(1)
        prefix = np.concatenate([np.zeros((E, 1), np.int64), np.cumsum(counts8, axis=1)], axis=1)  # [256, 9]
    counts = np.asarray(counts, dtype=np.int64)
    scale = 1 if exact else G
    load_g = scale * counts.reshape(R, PER).sum(1)  # scaled loads: moves c * k are integers
    pen_g = scale * penalty
    exp = np.full((R, S), -1, np.int32)
    bor = np.full((R, S), -1, np.int32)
    kk = np.zeros((R, S), np.int32)
    lends = np.zeros(R, np.int64)
    borrowed = np.zeros(R, np.int64)
    lent = np.zeros(E, bool)

    def host_cost(h):
        return load_g[h] + (pen_g if borrowed[h] == 0 else 0)

    def choose(d, h):
        """The donor's loan to host h: (expert, k) or (-1, 0)."""
        d_g = int(load_g[d] - host_cost(h))
        if d_g <= 0:
            return -1, 0
        best_e, best_k, best_err, best_c = -1, 0, None, -1
        for j in range(PER):
            e = d * PER + j
            if lent[e]:
                continue
            c = int(counts[e])
            if exact:
                k, err = _best_split_exact(prefix[e], d_g, G)
            else:
                k, err = _best_split(c, d_g, G)
            if k == 0:
                continue
            if pick == "hot":
                if c > best_c:  # hottest first; ties: lowest id
                    best_e, best_k, best_c = e, k, c
            elif best_err is None or err < best_err:
                best_e, best_k, best_err = e, k, err
        return best_e, best_k

    def apply(d, h, e, k):
        move = int(prefix[e, k * (8 // G)]) if exact else int(counts[e]) * k
        s = int(lends[d])
        exp[d, s], bor[d, s], kk[d, s] = e, h, k
        if borrowed[h] == 0:
            load_g[h] += pen_g
        load_g[d] -= move
        load_g[h] += move
        lends[d] += 1
        borrowed[h] += 1
        lent[e] = True

    steps = 0
    if donor == "reeval":
        for _ in range(R * S):
            steps += 1
            d = int(np.argmax(load_g))  # the current busiest (lowest index on ties)
            if lends[d] >= S:
                break  # the busiest cannot lend: no loan can lower the maximum
            hosts = [h for h in range(R) if h != d and (host_limit is None or borrowed[h] < host_limit)]
            if not hosts:
                break
            h = min(hosts, key=lambda r: (int(host_cost(r)), r))
            e, k = choose(d, h)
            if e < 0:
                break
            apply(d, h, e, k)
    else:  # sorted once, i-th busiest with i-th idlest, in parallel
        order = sorted(range(R), key=lambda r: (-int(load_g[r]), r))
        for s in range(S):
            steps += 1
            for i in range(R // 2):
                d, h = order[i], order[R - 1 - i]
                if lends[d] >= S:
                    continue
                e, k = choose(d, h)
                if e >= 0:
                    apply(d, h, e, k)
    return exp, bor, kk, load_g, steps


def _best_split_exact(prefix_e, d, G):
    """Exact variant: prefix_e [9] cumulative routes of one expert by token eighth; d = L_donor - L_host (routes).
    The k in 1..G whose real move m = prefix_e[k * 8 / G] is closest to d / 2 with 0 < m < d; ties: smaller k."""
    best_k, best_err = 0, None
    for k in range(1, G + 1):
        m = int(prefix_e[k * (8 // G)])
        if m <= 0 or m >= d:
            continue
        err = abs(d - 2 * m)
        if best_err is None or err < best_err:
            best_k, best_err = k, err
    return best_k, best_err


def evaluate(counts8, exp, bor, kk, G):
    """Actual rank loads after the plan, with each lent expert's routes split by token index: the borrower takes the
    routes of the first k / G of the pass's tokens. counts8: [256, 8] routes per expert per token eighth."""
    counts = counts8.sum(1)
    load = counts.reshape(R, PER).sum(1).astype(np.int64)
    for d in range(R):
        for s in range(exp.shape[1]):
            e = int(exp[d, s])
            if e < 0:
                continue
            moved = int(counts8[e, : kk[d, s] * (8 // G)].sum())
            load[d] -= moved
            load[int(bor[d, s])] += moved
    return load
