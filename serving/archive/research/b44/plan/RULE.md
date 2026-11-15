# Lending plan: rule study and recommended rule (Batch 44, job 1)

**Files:**
- `plan_ref.py`: the integer reference; one `plan()` with the rule family as parameters, plus `evaluate()` with real
  token-index splits.
- `plan_study.py` (+ `plan_study.log`): every rule on the recorded stream and the robustness sets.
- `gen_vectors.py` (+ `gen_vectors.log`): writes `vectors_exact_S1H1.npz` (recommended) and `vectors_est_S1.npz`
  (counts-only variant).

**Measurement method:**
- Recorded stream = your `jit_mirror_sim.py` stream: 122 passes x layers 1-60, 16,384-token passes.
- Every rule is scored on the routes its split **really** moves: per expert, the routes of each token eighth. So
  "actual" is not the c * k / 8 estimate.
- "Harmed" = layers where the actual busiest rank after lending is busier than before.

## Recommendation
**Rule `exact-reeval-G8-S1-H1`** (with a penalty P for a borrower's fixed cost):
- **exact:** plan with the routes a split really moves, from per-(expert, eighth) counts, not c * k / 8;
- **reeval:** each step takes the current busiest rank as donor and stops when it cannot lend;
- **G8:** eighths;
- **S1:** a rank lends at most one expert;
- **H1:** a rank borrows at most one expert.

**On the recorded stream:** busiest / mean **1.526 -> 1.193 (-21.8%)**. That is within 0.1% of the best S = 1 rule,
with 2.5 loans per layer and at most 8 steps. With P = T // 10 (see `../lending_cost.md`) it is 1.212 (-20.6%).

**Why exact instead of the counts-only first design:**
- The plan then equals what happens, so "the busiest rank never gets busier" is a theorem, not an observation.
- The counts-only rule *can* harm. `estimate_counterexample` in the vectors: an expert with 8,000 routes, all in the
  first eighth. The plan expects 3/8 of them to move and all of them do, so the busiest goes 10,000 -> 11,750.
- The cost on the GPU is one histogram over (expert, token eighth): 2,048 bins instead of 256, from the same
  `[T, 8]` ids, plus an 8-entry prefix sum per expert.

**Why H1 (a borrower takes at most one expert):** it costs 0.1% (1.191 -> 1.193). In exchange:
- each rank receives at most one expert, so a point-to-point pull of 28.3 MB can replace the 8 x 28.3 MB all-gather
  (7x fewer bytes into each rank);
- one borrowed slot instead of eight (28.3 MB of scratch, not 226 MB);
- the borrowed call has one expert;
- see `../lending_cost.md` for what that does to the transfer cost.

**S = 2** (`exact-reeval-G8-S2-H2`, a borrower takes at most 2) reaches 1.052 (-31.0%; with P 1.094, -28.3%). It needs
twice the transfer and pays only if the transfer overlaps well (cost file).

## Results (busiest / mean, sum over layers and passes)
| Rule | Planned | Actual | Change | Loans / layer | Steps (max) | Harmed |
|---|---|---|---|---|---|---|
| your greedy (est, re-evaluated, eighths, S1, any number hosted) | 1.191 | 1.195 | -21.7% | 2.55 | 8 | 0 / 7,320 |
| est, quarters | 1.192 | 1.195 | -21.7% | 2.56 | 8 | 0 |
| est, halves | 1.197 | 1.200 | -21.4% | 2.54 | 8 | 0 |
| est, hottest expert instead of best fit | 1.191 | 1.197 | -21.5% | 2.56 | 8 | 0 |
| est, sorted once (i-th busiest -> i-th idlest, 1 step) | 1.198 | 1.202 | -21.3% | 4.00 | 1 | 0 |
| exact S1 | 1.191 | 1.191 | -21.9% | 2.54 | 8 | 0 |
| **exact S1 H1** | 1.193 | 1.193 | **-21.8%** | 2.51 | 8 | 0 |
| exact S1 H1, sorted once (1 step) | 1.198 | 1.198 | -21.5% | 4.00 | 1 | 0 |
| exact S1 H1, P = T // 10 | 1.212 | 1.212 | -20.6% | 2.34 | 7 | 0 |
| est S2 | 1.052 | 1.068 | -30.0% | 6.81 | 16 | 0 |
| exact S2 | 1.052 | 1.052 | -31.1% | 6.78 | 16 | 0 |
| exact S2 H2 | 1.052 | 1.052 | -31.0% | 6.69 | 16 | 0 |
| exact S2 H2, P = T // 10 | 1.096 | 1.094 | -28.3% | 5.74 | 13 | 0 |

- **Granularity:** quarters are as good as eighths, and halves lose 0.3 points. Eighths cost nothing extra.
- **Best fit vs hottest:** best fit is slightly better.
- **Re-evaluating vs sorting once:** worth 0.3-0.5 points at S1 and 5 points at S2.
  - At S1 the 1-step sorted rule is a valid fallback if 8 sequential warp steps are too many. They should not be:
    each step is an argmax over 8, an argmin over 8 and a 32 x 8 scan, so 8 steps take about a microsecond in one
    warp (E).
- **Estimated vs exact:** the estimate costs only 0.004-0.016 on this stream, but it has no safety guarantee
  (counterexample above).

**Robustness** (all rules: 0 harmed layers in every set):

| Set | No lending | exact S1 H1 | + P | exact S2 H2 |
|---|---|---|---|---|
| recorded 4,096-row passes (21 x 60) | 1.562 | 1.202 | 1.221 | 1.055 |
| recorded 8,624-row passes (18 x 60) | 1.541 | 1.193 | 1.213 | 1.051 |
| recorded, rank 3 emptied (40 x 60) | 1.690 | 1.327 | 1.337 | 1.135 |
| uniform random routing (4 x 60) | 1.011 | 1.002 | **1.011, no loans** (P stops useless loans) | 1.001 |
| front-loaded (rank 0's experts take every token of the first eighth) | 1.875 | 1.721 | 1.721 | 1.567 |
| one-hot, all 8 slots on rank 0 | 8.000 | 7.000 (one loan of a whole expert) | 7.000 | 6.000 |
| one-hot, one expert per rank (balanced) | 1.000 | 1.000, no loans | 1.000 | 1.000 |
| one-hot, mixed (3 / 2 / 1 / 1 / 1 per rank) | 3.000 | 2.000 | 2.000 | 1.000 |

**Worst case where the busiest got busier:**
- **None** for any rule on any set above, measured with real splits.
- For the exact rule it is impossible by construction (below).
- For counts-only rules it happens only when an expert's routes are concentrated in token order (the vector
  counterexample: +17.5%).

## The recommended rule, integer-only pseudo-code
**Inputs** (identical on every rank):
- `c8[256][8]`, int32: routes of global expert e among the tokens t with `(8 * t) / T == j` (integer division);
- `P`, int32 >= 0: the borrower fixed cost in routes (0 to disable; `T / 10` with today's borrowed call).

**Constants:** R = 8, PER = 32, S = 1, H = 1, home(e) = e / 32. With a rebalanced placement, use the physical slot's
rank instead.

```
pre[e][0] = 0; pre[e][j+1] = pre[e][j] + c8[e][j]        for j = 0..7  (pre[e][8] = routes of e)
L[r] = sum over e with home(e) == r of pre[e][8]               (int64; fits int32 for T*8 < 2^31)
lends[r] = 0; borrowed[r] = 0; lent[e] = 0
out_expert[r] = -1; out_borrower[r] = -1; out_k[r] = 0

for step in 0 .. R*S - 1:
    d = the r with the largest L[r]                 (ties: lowest r)
    if lends[d] >= S: stop                          (the busiest cannot lend: no loan lowers the maximum)
    h = the r != d with borrowed[r] < H minimising  L[r] + (borrowed[r] == 0 ? P : 0)   (ties: lowest r)
    if there is no such r: stop
    Lh = L[h] + (borrowed[h] == 0 ? P : 0)
    D = L[d] - Lh
    if D <= 0: stop
    best = none
    for e = 32*d .. 32*d + 31, ascending, with lent[e] == 0:
        for k = 1 .. 8, ascending:
            m = pre[e][k]
            if m <= 0 or m >= D: continue           (the borrower must stay below the donor's load)
            err = |D - 2*m|
            if best is none or err < best.err:      (strict: ties keep the lower e, then the lower k)
                best = (e, k, m, err)
    if best is none: stop
    out_expert[d] = best.e; out_borrower[d] = h; out_k[d] = best.k
    L[d] = L[d] - best.m
    L[h] = Lh + best.m                              (P is charged once, when h first borrows)
    lends[d] += 1; borrowed[h] += 1; lent[best.e] = 1
```

**Execution of a plan:** the borrower takes expert `out_expert[d]`'s routes of the tokens t with
`(8 * t) / T < out_k[d]`; the owner keeps the rest. Every route goes to exactly one rank.

**Why the busiest never rises:** each loan moves m routes from the current maximum d to h, with `0 < m < D`. So the new
loads are `L[d] - m < L[d]` and `Lh + m < Lh + D = L[d]`, and the other ranks are unchanged. The maximum is
non-increasing at every step. With P > 0 the real cost is also non-increasing, provided P is at least the borrowed
call's true fixed cost.

## Test vectors
**`plan/vectors_exact_S1H1.npz`** (2,000 cases, recommended rule):
- inputs: `counts8` [2000, 256, 8] int32, `penalty` [2000] int32 (0 on even rows, T // 10 on odd);
- outputs: `expert`, `borrower`, `k` [2000, 8] int32, indexed by the lending rank (-1 / -1 / 0 when it lends nothing);
- also: `loads_after` (planned = actual) and `actual_after` [2000, 8] int64, and `kind` [2000];
- the mix:

| Kind | Count |
|---|---|
| recorded 16K | 1,200 |
| recorded 4,096-row | 200 |
| recorded 8,624-row | 200 |
| recorded with rank 3 emptied | 100 |
| uniform | 100 |
| front-loaded | 60 |
| one-hot (3 shapes) | 40 |
| edge cases (all zero, one expert, all equal, tied busiest ranks, the estimate counterexample, 95 random sparse) | 100 |

- `gen_vectors.py` asserts on all of them that the actual busiest never rises and that no route is lost.

**`plan/vectors_est_S1.npz`:** the same 2,000 cases through your first design (`counts` [2000, 256], estimate, any
number of borrowed experts), in case you keep the 256-count input. Exactly one of its 2,000 plans raises the busiest:
the counterexample.
