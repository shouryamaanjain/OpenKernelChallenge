# Batch 55 job 1: adversarial review of snap-V2's lending delta against snap-S2

**Scope.** `diff -r snap-S2/python/sglang snap-V2/python/sglang` touches 4 files:
- `kernels/jit/csrc/muse_spark/expert_lending.cuh`;
- `kernels/ops/moe/muse_spark_expert_lending.py`;
- `srt/layers/muse_spark/muse_spark_expert_lending.py`;
- `srt/models/muse_spark.py`.

All read in full. Labels: V = verified by reading or by a CPU run here; E = estimate.

**Verdict: no correctness bug found.**
- Count / pack agreement, the slot bound, the default slots, the histogram, the integer plan, the two-slot pull and
  the early gather's stream and capture behaviour all hold.
- The findings below are an invariant the docstring no longer guarantees, a hot spot, and style.

## Findings, most important first
**1. `plan_loans` no longer guarantees "a loan never moves load uphill" (V by reading; risk E very low).**
- The split is still guessed from the total count, `min(8, (8 * gap + count) // (2 * count))`, but `moved` is now the
  exact prefix `by_split[split - 1]`.
- The old estimate made `moved ≤ gap` hold by construction. With exact counts, `moved > gap` is possible if an expert's
  routes sit unevenly across row units: the borrower then ends above the donor's old load.
- The loan is still accepted because `best` only minimizes `|gap - 2 moved|`, with no bound.
- Measured on recorded routing in shard order, through V2's own `plan_loans` (`uphill_check.py` / `.log`): 0 of
  6,589 loans at 16K / 8K / 6K / 5,120 rows; the busiest rank never got busier in 1,600 layer-passes.
- The fix is one condition: skip candidates with `error >= gap`, i.e. keep `0 < moved < gap`. Then
  `max(donor', borrower') < donor` holds exactly again. Or reword the docstring.
- It matters only if a future change (row order, split units) makes units uneven.

**2. Padding slots all `index_add_` into row 0 (V; size from `research/b54/exact_moved.log`).**
- With two hosted experts, `num_slots = sum(loan.routes)` overcounts by the rows holding both borrowed routes. Those
  slots are filled as row 0, all ids -1, weight 0.
- Determinism holds: a padding slot's output is +0.0 and `x + 0.0 == x` (only `-0.0 -> +0.0`), so the atomic order
  cannot change a value.
- But they pile atomics onto one 8 KB row: 7.5 / 8.4 / 11.7% of a hosting-2 borrower's slots at 16K / 8K / 6K, about
  400 slots per such borrower per layer at 16K.
- Fix (pack kernel tail loop, one line): `clear_slot(rows, packed_ids, packed_weights, slot, slot - all_taken)`. The
  distinct rows are bounded by `num_slots - all_taken ≤ rows holding both ≤ num_rows`. Or clamp with `% num_rows`.
- A one-loan borrower has no padding (`routes` is exact).

**3. `_SpRoutes.counts` comment is stale (V).** It says "The routes per physical expert"; it is now `[experts, 8]`
per expert and row unit (`muse_spark.py:143`).

**4. Repo rule "call functions of 2+ arguments by keyword" (V).**
- New code:
  - `self._gather_sp_routes(topk_scores, topk_ids)` (twice);
  - `self._forward_sp_experts(expert_input, topk_scores, topk_ids, router_logits, sp_routes)` (a 5th positional
    argument added).
- Pre-existing: `expert_lending.count_routes(topk_ids, self.num_experts)`, `expert_lending.read_counts(routes.counts,
  ...)`, `lending_ops.mask_lent_routes(ids, lent)`.
- Cheap to fix when the file is next touched.

**5. `_SpRoutes` could be `msgspec.Struct, frozen=True`** (rule: prefer immutable; nothing mutates it). `Loan` already
is.

**6. No new defensive `getattr`.**
- The new code uses the local `sp_active`.
- The `getattr(get_forward(), "sp_active", False)` at the `_forward_sp_experts` call (line about 1097) is pre-existing.

## Checked and correct (V)
**Pack with two loans.**
- The count kernel's `taken` (any loan) and the pack's `taken` are the same predicate on the same grid, so
  `block_taken` and the prefix agree.
- The slot is `blocks_before + popc(ballot & lanemask_lt) + sum(warp_taken[w < warp])`: row order.
- A taken row writes `clear_slot` first, then column j = j and weight j for each taken loan. A row with both loans
  holds both routes in one slot, so `index_add_` sees each taken row once.
- `slot < num_slots` guards an undersized bound; the tail loop fills `[all_taken, num_slots)`.

**Slot bound.**
- `Loan.routes = by_split[split - 1]` counts routes to the expert in rows with `row % 8 < split`.
- A row has at most one route per expert (top-k over distinct experts; entry-scatter padding rows too, since their
  zero logits pick the top-8 by bias).
- So `routes` = rows taken for that loan, and `sum(routes) ≥ |rows taken|`, with equality iff no row holds both.

**Histogram kernel.**
- Zeroed on entry (`torch.zeros`).
- int32 `atomicAdd` is exact and order-independent, so every rank (same gathered ids) gets the same counts.
- `(uint32_t)id < num_experts` drops -1 and out-of-range ids. Redundant physical experts are refused for Muse
  (`muse_spark.py:633-636`), so `num_experts` is the physical count.
- Padding rows are counted, consistent with the experts running them.
- Rows are indexed in gathered order, the same `topk_ids` tensor the pack reads (made contiguous once in
  `_gather_sp_routes`).

**Plan on `[E, 8]`.**
- int32 counts, numpy `cumsum` (platform int64), `.tolist()`, pure-int greedy. Ties broken by `(load, -rank)` /
  `(load, rank)` / first local index, so the plan is identical on every rank.
- The `donors` guard is present. Hosts 2 / lent 4 / loans 8 come from the ops constants, and the charge is counted
  once.
- **A rank that is donor and borrower:** the mask runs on its own ids; the pack reads the unmasked `ids`. Correct.
- **An expert lent while its owner borrows another:** independent paths. Correct.
- The `lent` set prevents lending one expert twice, and a donor lends only its own experts.

**`_pull` with two slots.**
- Loan j goes to slot j on the pull stream after `released`; one `arrived` event covers both.
- The scale writes are 0-d tensor copies on the main stream, ordered after the previous layer's borrowed call and
  before this one. No host sync.
- The borrowed list order is the same for the pull, the pack's column index and the scales.

**Early gather (`_sp_pass_lends`).**
- Scoped to SP passes with the flag and ≥ 5,120 padded rows, and not capturing.
- `hidden_states.shape[0] * tp_size` equals the gathered `topk_ids.shape[0]`, so the two checks agree.
- `main.wait_stream(side)` comes before the routes all-gather. The later join is a no-op wait.
- The router tensors are recorded on main at 1072-1080. The group's collectives stay in one order on the main stream.
- Prefill graphs (≤ 2,048 rows on the judge) never reach it.
- **Megamoe / dispatcher paths:** `sp_lends_experts` is set only in the Marlin gathered-experts branch (1500-1508),
  and the hook pairs Marlin with no megamoe. So they never see `sp_routes`.

**No hidden host sync left on the lending path:**
- the histogram has no readback;
- `read_counts` is the only sync, waiting on `ready` through the readback stream;
- `plan_loans` is host-only.

## Unit cases worth adding (cheap)
- **Plan:** a synthetic `[256, 8]` count with all of an expert's routes in units 0-1. Without the guard of finding 1
  the plan moves uphill; with it, the invariant `max after ≤ max before` must hold.
- **Pack:**
  - `num_slots = sum(routes)` with many rows holding both loans: check the padding rows' targets (after fix 2,
    distinct rows);
  - and that `index_add_` of the padding changes nothing, bitwise.
- **Histogram:**
  - ids with -1 and ≥ E: not counted;
  - 1 row and 20,000 rows: equal to `np.bincount(ids * 8 + row % 8)`.
