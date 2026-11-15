# Batch 54 job 2: what exact moved-route counts buy the plan; padding of per-row packing (CPU, recorded routing)

**Run.** `exact_moved.py` + `exact_moved.log`:
- recorded routing `routes_prompt_night1`, 8 ranks x 32 experts, layers 1..60, 300 layer-passes per size;
- rows in **shard order**, as the server's gathered rows are (block-cyclic, parts 4 / 2 / 1 at 16K / 8K / 6K), so
  `row % 8` is the server's.

**Plan.** wt-g's greedy with the v2 limits: hosts 2, lent per donor 4, loans 8, smallest loan 512, charge 512 once.
Three versions:
- `est`: today, `moved = count * split // 8`;
- `acct`: the same split rule, but exact moved routes from the (expert, row % 8) histogram in the error, the 512
  floor and the load update;
- `search`: exact moved, and the split chosen among all 8.

**Evaluation.** Always with the exact routes moved. Time model: 148 us + 219.7 ns x routes per rank, + 100 us for a
borrower.

## Results (M on the recording, model E)
| rows | plan | busiest / mean routes | slowest rank (model) / no lending | loans per layer |
|---|---|---|---|---|
| 16,384 | none | 1.5570 | 1.0000 | 0 |
| | est (today) | 1.0409 | 0.6800 | 5.39 |
| | acct | 1.0405 | 0.6799 | 5.42 |
| | search | 1.0405 | 0.6799 | 5.41 |
| 8,192 | none | 1.6058 | 1.0000 | 0 |
| | est | 1.0788 | 0.6911 | 4.16 |
| | acct | 1.0780 | 0.6907 | 4.19 |
| | search | 1.0778 | 0.6907 | 4.18 |
| 6,144 | none | 1.6024 | 1.0000 | 0 |
| | est | 1.1004 | 0.7113 | 3.58 |
| | acct | 1.1006 | 0.7113 | 3.58 |
| | search | 1.1004 | 0.7113 | 3.58 |

**Exact counts do not improve the plan.**
- `count * split // 8` misses the exact moved routes by a mean |error| of 8.2 / 6.0 / 5.3 routes per loan (p90 25 /
  19 / 17), with no bias (mean -0.3..0.0). Loans move ≥ 512 routes.
- The slowest rank changes by ≤ 0.04% in the model.
- So the histogram is worth having for the other two reasons only: no hidden host syncs, and exact slot bounds. Not
  for balance.
- The model's 0.68-0.71 is far more optimistic than the bench's x0.80. That is your 5.3% per-rank residual: the plan
  balances routes, not time. Nothing in the counts' precision changes that.

## Per-row packing (one slot per taken row, up to 2 routes), with exact per-loan counts
With exact counts the slot bound is the sum of each loan's exact taken routes. A row holding both borrowed experts
needs one slot for two routes, so the padding is exactly those rows.

| rows | borrowers hosting 1: padding | borrowers hosting 2 (number; share of borrowers) | their padding |
|---|---|---|---|
| 16,384 | 0 (918 borrowers) | 353; 28% | **7.45%** of their slots |
| 8,192 | 0 (899) | 178; 17% | **8.35%** |
| 6,144 | 0 (887) | 93; 9% | **11.7%** |

Over all borrowers that is 3.1% / 2.0% / 1.8% of slots.

**Hosting-1 borrowers.** With exact counts they have no padding at all: today's tail loop and its row-0 `index_add_`
hot spot vanish.

**Hosting-2 borrowers.** Their padding needs the pair's co-occurrence count to remove, which the per-expert histogram
does not give. Cheap fix in the pack kernel's tail loop: point padding slots at distinct rows (`rows[slot] = slot -
all_taken`) instead of row 0.
- A padding slot's expert output is +0.0, and `x + 0.0 == x` for every finite x except `-0.0 -> +0.0`, which is
  harmless.
- The adds then spread over distinct rows instead of piling atomics on one 8 KB row.

## Side result for job 1 (single-call lending): route-free local experts
Single-call lending needs one free local slot per hosted expert. Among the v2 plan's borrowers:

| rows | hosting 1, with ≥ 1 free slot | hosting 2, with ≥ 2 free slots |
|---|---|---|
| 16,384 | 85.2% | 69.1% |
| 8,192 | 92.1% | 80.9% |
| 6,144 | 94.3% | 88.2% |
