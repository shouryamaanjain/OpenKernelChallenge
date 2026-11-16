# Batch 69 job 1: replica table v2 (draft against wt-s)

## Files

| File | What it is |
|---|---|
| `wt-s-table-v2.diff` | The diff against wt-s (10,234 B; `git apply --check` clean on wt-s). It touches `layers/muse_spark/muse_spark_expert_replicas.py` (new `plan_replicas` with its two helpers `_decode_steps` / `_apply_moves`; `fill` takes the ids) and the one call site in `models/muse_spark.py` `_forward_sp_experts_gathered`. |
| `tree/` | The two edited files (`*.orig.py` = wt-s copies). |
| `table_v2_check.py` / `.out` | The CPU test and the evaluation (run in the okc-serve container, CPU only, one thread for numpy). `table_v2_check.run1.out` is the same run on the pre-format version: identical plans. |

## The rule (final)

**Source.** The **last 8,192 real rows of the layer's first lending pass**: `routes.topk_ids[n - 8192 : n]`, with
n = `sp_num_tokens()`, or all rows if the pass is shorter.
- On the judge, the first lending pass is the first conversation's first 16,384-token chunk, so the source is its
  rows 8,192-16,383. That is the recordings' "p1last8k".
- These ids are the all-gathered top-8 and are identical on every rank. They are copied to the host once per layer
  (one host sync, after the routes gather that lending already waits on).

**Simulated decode steps.** Every 8 consecutive rows form one request; a step of b requests (b = 1, 4, 16, 32) ORs b
requests spread evenly over the source (step j takes requests j, j + n/b, ...). For 8,192 rows that is 1,024 + 256 +
64 + 32 steps.

**Weights.** Each load's steps weigh `2^20 × steps // Σ busiest count` (integer), the inverse of that load's mean
busiest count.

**Rounds.** 8 × R greedy rounds. Each round:
1. Run the kernel's rule (table in popularity order, ties by id; a routed replicated expert moves iff
   D[host] + 1 < D[owner]) on all steps.
2. Credit every expert with the weight of the steps where it is routed and its owner is among the busiest, a k-way
   tie getting `840 // k` shares.
3. Pick the not-yet-replicated expert with the most credit. Ties go to the most routed, then the lowest id. The expert
   needs a free host other than its owner.
4. Deal its host round-robin, as `plan_replicas` already does: skip the owner and full hosts.

The final table is sorted most routed first, and bank rows are dealt per host in that order (the same layout as v1).

**Same table on every rank, no collective.**
- Integer arithmetic throughout, ties broken by id, no randomness.
- The only floats are float64 matmuls of integers whose sums stay below 2^41, so they are exact in any order.
- The input is the all-gathered ids.

## CPU test: PASS

The numpy build equals an independent numba reference (plain loops, recomputed from scratch every round) in **9,000
of 9,000 builds**: 25 recorded conversations × 60 layers × 3 sources × R = 2 / 4.

## Time per layer

Numpy 2.3.5 (judge image), one thread, 1,500-3,000 layers each:

| Source rows | R = 2 median | R = 4 median | R = 4 p95 |
|---|---|---|---|
| **8,192 (chosen)** | **8.1 ms** | **15.2 ms** | 20.9 ms |
| 16,384 | 14.2 ms | 25.8 ms | 33.9 ms |

One-off maxima of about 116 ms at 8,192 rows are host noise. A second run of the final file, with another CPU test running beside it, gave medians of 9.3 / 17.6 ms (8,192 rows) and 16.0 / 29.8 ms (16,384 rows), the same plans (9,000 / 9,000) and an identical evaluation.

It runs once per layer, in the first lending pass, so the first long prompt's first chunk takes about 0.5 s (R = 2)
to 0.9 s (R = 4) longer, once per server.

**What I simplified to get under 30 ms** (against the b68 numba gsim):
1. Deterministic steps: all 8-row requests of the source, steps spread evenly, instead of 1,000 random steps per load.
2. Integer per-load weights.
3. Round-robin hosts instead of credit-chosen hosts. This costs about 0.2 busiest experts at B = 16 / 32 and ≤ 0.05 at
   B = 1 / 4 against b68's credit hosts (about +0.05% score at most; not worth the time).
4. Incremental re-simulation (only the steps routing to the new replica) and rank-major arrays.

## Busiest-rank experts per verify step

8,000 night1 decode steps per B, 60 layers, 25 conversations; (x − v1) ± paired SE; wins out of 25. v1 = wt-s's plan:
popularity of the whole first 16,384-row pass, round-robin hosts.

| R | Table | B = 1 | B = 4 | B = 16 | B = 32 |
|---|---|---|---|---|---|
| — | none | 7.37 | 14.03 | 21.03 | 23.84 |
| 2 | v1 (wt-s) | 6.27 | 12.49 | 19.44 | 22.32 |
| 2 | **v2, p1last8k** | **6.18** (-0.097, 23/25) | **12.20** (-0.288, 25/25) | **19.07** (-0.373, 25/25) | **21.97** (-0.347, 25/25) |
| 2 | v2, pass 2 (rows 16,384-32,767) | 6.21 (-0.066) | 12.23 (-0.263) | 19.08 (-0.364) | 21.98 (-0.344) |
| 2 | v2, pass 2 first 8,192 | 6.25 (-0.022) | 12.28 (-0.214) | 19.11 (-0.333) | 22.00 (-0.320) |
| 4 | v1 (wt-s) | 5.78 | 11.64 | 18.41 | 21.30 |
| 4 | **v2, p1last8k** | **5.71** (-0.069, 22/25) | **11.46** (-0.173, 25/25) | **18.20** (-0.206, 25/25) | **21.13** (-0.174, 25/25) |
| 4 | v2, pass 2 | 5.74 (-0.040) | 11.48 (-0.154) | 18.21 (-0.202) | 21.12 (-0.177) |
| 4 | v2, pass 2 first 8,192 | 5.78 (0.000) | 11.53 (-0.110) | 18.24 (-0.174) | 21.14 (-0.156) |

**Source decision:** the last 8,192 rows of the first pass beat the whole second pass at every B, take half the time,
and fill one pass earlier.

**Note on wt-s's baseline.** The v1 table in wt-s already uses the whole first 16,384-row pass, which is better than
b68's 8,192-row v1 (6.45 / 12.70 / 19.58 / 22.43 at R = 2). So v2's gain over X7 is about a third of a row at
B = 4-32 for R = 2, and less at R = 4.

## Patch bytes

| Patch | Bytes |
|---|---|
| X7 (wt-s) | 400,987 |
| + v2 (module +5,163, call site +218) | **406,368** (under the 409,600 cap by 3,232) |
| + the trim (-10,329) | **396,039** |

## Repo style

- `ruff 0.15.1` format / check: clean. `isort 7.0.0` with wt-s's `.isort.cfg`: clean.
- msgspec Struct unchanged (the field added during the draft was removed).
- Keyword-only `fill(*, experts, ids)`, called with keyword args.
