# Per-layer cost model for per-pass expert lending (Batch 44, job 2)

**File:** `cost_model.py` (+ `cost_model.log`).

**Labels:**
- M = measured (rig, recorded routing);
- E = estimate.

The ratios come from `plan/plan_study.log`: the exact rule with the borrowed call's fixed cost charged in the plan.

## Inputs
**Expert work:** 205 ns per route on the busiest rank (M, your number for the route-row kernel at ~22K routes, H100).
A pass of T tokens gives a mean of T routes per rank. At 16K, without the rebalancer, the busiest rank runs
1.526 x 16,384 x 205 ns = **5.1 ms per layer**.

**Busiest / mean before -> after** (M, with P = T // 10):

| Pass | Before | S = 1 | S = 2 |
|---|---|---|---|
| 16,384 rows | 1.526 | 1.212 | 1.094 |
| 8,624 rows | 1.541 | 1.213 | 1.094 |
| 4,096 rows | 1.562 | 1.221 | 1.097 |

**The borrowed call with today's kernel:**
- **Launches.** It issues `(8T + 8184) // 8185` launches: 17 at 16K. Its few routes all fall into launch 0, which
  therefore covers all T tokens; launches 1-16 return at entry.
  - The early return is `nvfp4_experts.cuh:1844`, before the call protocol. Each empty launch still schedules 132
    CTAs with the kernel's large shared memory: 1.2-1.6 us each (M, RESEARCH_LOG Nov 14 18:15), about 22 us at 16K.
- **Layout.** The three layout kernels over T tokens take about 30 us (E).
- **Launch 0's combine** walks every token and writes zeros for those without a route. A call with no local route
  costs **0.20 ms** at 16,384 tokens in total (M: layout + zeros).
- **The add** of the two `[T, 4096]` bf16 outputs: 384 MiB of traffic, **about 0.10 ms** (E).
- **All of it scales with T,** about 18 ns per token, i.e. about T / 10 routes. That is the penalty P in the plan:
  borrowers pay it, and the plan already charges it. The ratios above include it, so it is not subtracted again
  below.

**Per-layer overhead on every rank** (E, 30 us):
- the (expert, eighth) histogram and the plan kernel (a few us);
- the index-select of the lent expert into the send buffer: a 28.3 MB copy, about 15-20 us.

**Transfer:** all-gather of 8 x 28.3 MB = 226 MB (S = 1), **about 0.59 ms**, scaled from Batch 38's 256 MiB in 0.671 ms
(busbw about 350 GB/s). Double for S = 2.

## The contention assumption (not measured)
The expert kernel is persistent: grid = SM count, 132 CTAs, each holding a large shared-memory slot. By the Batch 43
finding (a persistent cuBLAS CTA cannot share an SM with a 640-thread block), NCCL's blocks cannot co-reside with an
expert launch. Three scenarios:

| Scenario | What happens | Cost on the critical path |
|---|---|---|
| **A, serialized** | NCCL only gets SMs between launches or after the main call; the borrower waits for the whole all-gather | 1.0 x transfer |
| **B, contended** | NCCL's CTAs win some SMs (stream priority) and the expert launches running meanwhile lose persistent CTAs, x1.5 like your GEMM table, for the transfer's duration | 0.5 x transfer |
| **C, overlapped** | a zero-SM copy-engine transfer, or the expert call launched on 116 of 132 SMs while the transfer runs | about 0.12 x transfer |

C has two possible mechanisms:
- NCCL 2.30.7's zero-CTA all-gather (its Hopper support is unverified);
- with H1, each borrower pulling its one expert through peer memory with a copy (28.3 MB, about 0.07-0.1 ms).

**Which one is real is the first thing to measure:** one expert call with an all-gather of the same size on a side
stream, on the 4-rank rig, against the call alone.

## Net change (ms; per chunk = 60 packed layers)
| Pass | S | Gain | A serialized | B contended | C overlapped |
|---|---|---|---|---|---|
| 16,384 | 1 | 1.05 / layer | +0.43 / layer, **+26 / chunk** | +0.73, +44 | +0.95, **+57** |
| 16,384 | 2 | 1.45 | +0.24, +14 | +0.83, +50 | +1.28, **+77** |
| 8,624 | 1 | 0.58 | **-0.04, -2** | +0.25, +15 | +0.48, +29 |
| 8,624 | 2 | 0.79 | -0.42, -25 | +0.17, +10 | +0.62, +37 |
| 4,096 | 1 | 0.29 | -0.33, -20 | -0.04, -2 | +0.19, +11 |
| 4,096 | 2 | 0.39 | -0.82, -49 | -0.23, -14 | +0.22, +13 |

A 16K chunk is about 637 ms on the judge. So S = 1 is worth -4% (A) to -9% (C) of a first-turn chunk, i.e. about
**+2.6% to +5.7% score** by the Batch 37 conversion (-5% chunk = +3.16%).

**Caveats:**
- These numbers are H100 per-route costs on the trivial placement (busiest / mean 1.526).
- After the rebalancer's one early move (1.37-1.44) the gain shrinks by roughly a third.
- On the H200 the per-route time is probably lower, which shrinks gain and break-even alike.

**Break-even rows (lending off below):**

| | A | B | C |
|---|---|---|---|
| S = 1 | **9,600** | 5,000 | 1,600 |
| S = 2 | 13,700 | 7,000 | 1,900 |

- In scenario A, lending must be off for the 8,624-row last chunk and for most later-turn SP batches.
- Base the threshold on this formula, not on the judge's chunk sizes: break-even T = fixed transfer and overhead /
  (busiest-ratio reduction x ns per route).
- **S = 2 beats S = 1 only in scenario C.** Start with S = 1.

## The borrowed call's own costs, and whether bounding it is worth a kernel change
**Bounding launches** to one route per token and lent expert (with H1, a borrower has one expert, so a token has at
most one borrowed route):
- a `[T, 1]` ids / weights pair and a TOPK = 1 specialization of the layout;
- this cuts launches from 17 to 2 at 16K: about -20 us of empty launches and less row marking;
- **worth about 1 ms per chunk: not by itself.**

**The real fixed cost is the full-T walk in launch 0 plus the separate add** (about 0.3 ms per borrower per layer at
16K). The kernel change that removes it:
1. **a compact call:** a route table holding only the borrowed routes. The route-row build already reads `x` through
   `row_token`, so no gather is needed;
2. **an accumulate mode in the combine:** `out[t] = round(out_main[t] + borrowed_sum_fp32)` for the tokens it
   touches. That is also one rounding fewer than the separate add.

**What the change buys:**
- The penalty falls from T / 10 (1,638 routes at 16K) to about 200 routes.
- The plan then reaches about 1.195 instead of 1.212: about -0.06 ms per layer, **about 3.5 ms per chunk (+0.3%)**.
- It also moves break-even down by about a third.
- It is worth doing after the transfer is overlapped. The difference between A and C (about 30 ms per chunk) is ten
  times larger.

## What to measure first (rig, before any judge run)
1. **Contention:** main expert call alone vs the same call with a 226 MB all-gather on a side stream (default
   priority and high priority), and with the expert grid at 116 SMs. This decides A / B / C.
2. **The borrowed call at 16K:** today's kernel with a few hundred to 3,000 routes of one expert. That confirms the
   0.2 ms + add, i.e. P.
3. **End to end on the 4-rank rig at 16K rows** with recorded routes: expert section time per layer, busiest rank,
   with and without lending, S = 1. Bit-level: compare against the unsplit output at tolerance; summation grouping
   changes.
