# Batch 77 job A: static replica rows balancing prefill passes by per-pass splits, in one launch

Script: `static_split.py`; full output `static_split.out` (CPU, numba, 97 s).

**Inputs:**
- `routes_long_place1` + bounds: 25 whole first-turn prompts, layers 1..60.
- `routes_prompt_night1`: 66 turn tails. The later-turn batches are the last 753 rows of 8 turns = 6,024 rows.
- `routes_night1`: decode steps (b68 `table_study` steps and kernel rule).
- X13's `plan_replicas` and `plan_loans`, executed from snap-X13's source.

## Model

**Per pass and layer:** counts[e][u] = the routes of expert e in rows with row % 8 == u, the mask's 1/8 units.
- A table entry (expert, host) lets a pass move the routes of rows with row % 8 < split from the owner to the host,
  inside the host's own route-row launch.

**Time per rank:** T = routes + 64 × (expert slots touched). This is the H100 route-row launch at about 220 ns per row,
plus about half a 128-route pass of streaming per slot.
- A host gains a slot when an entry's split becomes > 0.
- The owner loses one only at split 8.

**Split plan (integers, identical on every rank from the all-gathered counts), as `plan_splits` in the script:**
1. Find the busiest rank r by T (ties: lowest rank).
2. For each table entry whose expert r owns and whose split < 8, evaluate moving one more unit: the result is
   max(T_r, T_host) after the move.
3. Apply the single move with the smallest result, if it is below T_r (ties: table order).
4. Repeat until no move helps.

At most 8 units per entry, so at most 8·8R iterations. In production each candidate is O(1) incrementally (one expert's
unit count), on the same host counts lending's `plan_loans` already reads back.

**Tables** (source = the last 8,192 rows of conversation 0's first 16,384-row pass, filled once as the server does):
- **decode:** X13's `plan_replicas`, unchanged;
- **prefill:** greedy for the source pass's busiest rank;
- **balance:** most routed experts of over-mean owners to the least loaded hosts;
- **mixed:** rows alternately from the decode order and the prefill greedy.

**Held-out:** the table is applied to conversation 0's later passes, and to all passes of the other 24 conversations.

## Results: other 24 conversations, decode table (the best one)

Values are means. Routes = busiest / mean; T = T_max / T_max(no moves).

| Passes | No moves (routes) | Lending (routes) | Lending in one launch (T) | Bound (T) | R | Static routes (p90 / p99) | Static T (p90) |
|---|---|---|---|---|---|---|---|
| 16,384 rows (82 × 60) | 1.500 | 1.044 | 0.731 | 0.704 | 2 | 1.167 (1.29 / 1.50) | 0.804 (0.92) |
| | | | | | 3 | 1.121 (1.22 / 1.41) | 0.776 (0.89) |
| | | | | | 4 | **1.095 (1.18 / 1.34)** | **0.760 (0.875)** |
| 8,192 rows (162 × 60) | 1.526 | 1.081 | 0.759 | 0.712 | 4 | 1.121 (1.22 / 1.41) | 0.774 (0.886) |
| 6,024-row later-turn batches (120 × 60) | 1.524 | 1.103 | 0.783 | 0.726 | 4 | 1.101 (1.18 / 1.27) | **0.775 (0.887)** |

- **The bound** is perfect balance of T. **"Lending in one launch"** is lending's own plan in the same time model, as if
  the borrower ran its loans inside its launch.
- **Same prompt** (conversation 0 after its first pass), R = 4: routes 1.069, T 0.736. This is the in-sample optimum.
  The held-out cost is +0.025 routes.

**Tables compared.** The decode-credit table X13 builds today is the best prefill table as well. The "prefill", "balance"
and "mixed" tables do not generalize better.

16K held-out, R = 4:

| Table | Routes | T |
|---|---|---|
| decode | 1.095 | 0.760 |
| mixed | 1.094 | 0.760 |
| balance | 1.146 | about 0.79 |
| prefill | 1.165 | 0.802 |

Decode side, busiest-rank experts per verify step at 1 / 4 / 16 / 32 requests:

| R | none | decode | mixed | balance |
|---|---|---|---|---|
| — | 7.37 / 14.03 / 21.04 / 23.84 | | | |
| 4 | | 5.66 / 11.40 / 18.17 / 21.06 | 5.77 / 11.71 / 18.60 / 21.49 | 6.00 / 11.94 / 18.78 / 21.69 |

A prefill-oriented table costs the decode side 0.1-0.6 experts and buys nothing in prefill. **Keep one table: the
decode one.**

## Time (conversion with the measured numbers)

**Lending today:** x0.80 measured, against 0.731 for its own plan in one launch. So its implementation costs about
**+0.07 of the no-lending expert stage**: the second launch, the IPC pull, the pack kernels, the masks, and the host plan
with its count readback.

**The static scheme keeps:**
- the masks on the donor (a mask over the moved rows, or fold the split into the layout kernels);
- the host plan (the same counts readback lending already does).

It drops the pull, the second launch and the pack kernels: by your breakdown, the larger part of the 0.07. Estimate
`x_static ≈ T_model × (1 + 0.01..0.04)`:

| R | x_static (E) | Against lending's 0.80 |
|---|---|---|
| 4 | **0.76 × 1.01..1.04 = 0.77-0.79**, central 0.775 | −3% of the stage (−0.5..−4%) |
| 3 | 0.776 × 1.01..1.04 = 0.78-0.81 | about parity |
| 2 | 0.80-0.84 | worse than lending |

**Later-turn batches** (6K rows, where lending applies from 5,120 rows): static R = 4 at 0.775 is already at or below
lending's one-launch 0.783 in the model. So there the static scheme is ahead by the full lending overhead.

**Tails:** heavier than lending's. At 16K, R = 4: static p90 0.875 / p99 0.94 against lending's one-launch 0.851 / 0.91.
Layers whose hot experts are not in the table cannot be helped per pass.

**Uncertainty:**
- The 64-row slot cost is an average. If a replicated expert's few routes cost a full pass, x rises by about 0.01.
- 220 ns per route is the route-row average.
- The donor mask and the host plan cost are unmeasured for this scheme (assumed ≤ 0.03).
- Range at R = 4: 0.765-0.80.

## Verdict for job B

**Not clearly better than x0.80** on prefill. At R = 4 the expected x is 0.775 (0.765-0.80): about −3% of the expert
stage, roughly −1.5% of first-turn prefill, about +1% at 32 users. At R = 3 it is parity; at R = 2 it is worse.

**What it would buy is structural:**
- lending's code (about 35 KB);
- the IPC pulls;
- the second launch and pack kernels;
- one hang suspect gone.

**It needs R = 4** (6.3 GiB per rank), which the Nov 18 run already pays for the decode replicas.

**Per the brief, job B (the scope) is not started.** If you want it for the size and simplicity rather than speed, the
nx36 sketch minus the borrowed tables applies, with slots 32..35 as extra layout columns.
