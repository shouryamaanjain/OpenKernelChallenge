# Batch 53 job 3: lending v2 spec, checked against what wt-g / snap-V1 already contains

**Scope.** v2 was built while this batch was paused (wt-g lending files 15:04-15:05, `snap-V1` identical to wt-g in
the four files). So this is the spec as a checklist against that code: done, left, and the unit cases per piece.

Labels: V = verified by reading or by a CPU run here; E = estimate.

## 1. The spec (coordinator's design: one slot per (row, borrowed expert), `index_add_` sums)

**Limits.**
- H = 2 hosted experts per borrower, D = 4 lent per donor, N = 8 loans per layer.
- One constant in each language, mirrored:
  - `.cuh`: `kMaxLent = 4`, `kMaxBorrowed = 2`;
  - ops: `MAX_LENT_EXPERTS = 4`, `MAX_BORROWED_EXPERTS = 2`;
  - plan: `_MAX_LENT_PER_RANK` / `_MAX_BORROWED_PER_RANK` read from the ops; `_MAX_LOANS = 8`.

**Plan (`plan_loans`).**
- Integers only and deterministic tie-breaks:
  - donor = `max(load, -rank)` among ranks with lends < D;
  - borrower = `min(load, rank)` among ranks with hosts < H, excluding the donor;
  - expert = the first local index with the smallest `|gap - 2 moved|`;
  - the `lent` set is used for membership only.
- `split = min(8, (8 gap + count) // (2 count))`, `moved = count * split // 8`.
- `gap = load[donor] - load[borrower] - charge`, where `charge = 512` only if the borrower hosts nothing yet.
- Stop when `moved < 512` or nothing is eligible.

**Donor mask.**
- 4 `(expert, split)` pairs as kernel scalars; unused pairs are `(-2, 0)`.
- `away = id == e_j && row % 8 < s_j`.

**Borrower pack.**
- Count launch + pack launch on the same grid (256 threads, one row per thread).
- One slot per taken route, in row order, a row's routes in loan order. So a row holding both borrowed experts takes
  two adjacent slots.
- Column 0 = the loan index (= scratch slot), with its weight; the other columns are -1 / 0.
- Slots past the last taken route: row 0, id -1, weight 0.

**Pulls.** Loan j of this borrower (in plan order) goes into scratch slot j. Two `copy_` per loan (w13, w2) on the
pull stream after `released`, then one `arrived` event. The per-slot scales are written on main.

**Borrowed call.**
- `index_select(rows)`, then one kernel call on the scratch tables (`local_start = 0`), then `index_add_(rows)`.
- `num_slots` = the sum of the hosted experts' full counts.

## 2. Where single-borrowed / two-lent assumptions were, and their state now

| Place | Assumption in S2 | State in wt-g / V1 (V, read) |
|---|---|---|
| `.cuh` mask kernel | `expert0 / split0 / expert1 / split1` scalars | **done**: `Loans<kMaxLent>` by value, unrolled loop over 4 |
| `.cuh` count kernel | one ballot per warp (rows) | **done**: sum over loans of ballots (routes) |
| `.cuh` pack kernel | one slot per row, `id 0` | **done**: `lanes_before` / `in_warp` summed over loans; stores loan index; prefix consistent with the count kernel |
| `.cuh` host launchers | 4 / 2 int args | **done**: `to_loans<k>` with a size `CHECK_HOST` |
| ops `mask_lent_routes` / `pack_borrowed_rows` | `expert=`, `split=` kwargs | **done**: list of pairs, `_flat_pairs` asserts ≤ limit and pads with (-2, 0) |
| `plan_loans` | `hosts` bool, charge every loan | **done**: `hosts` count < 2; charge once (`0 if hosts[borrower] else 512`) |
| `_pull` | slot 0, one loan | **done**: loan j to slot j; scales per slot |
| `_borrowed_outputs` / `run_experts` | `next(...)` one loan; `num_slots = counts[e]` | **done**: list in plan order; `num_slots = sum(counts[e_j])` |
| `_scratch` | 32-slot tables | unchanged, correct: the expert kernel fixes `NUM_LOCAL_EXPERTS = 32`, so the scratch cannot shrink to 2 slots; v2 uses slots 0-1 of the same 0.86 GB |
| `rig/tests/lending_ops_check.py` | 1 borrowed / 2 lent | **done** (15:05): 1-4 lent, 1-2 borrowed incl. unused-first, both-in-a-row, slot bounds; 2,410 / 0 (M) |
| `rig/tests/lending_plan_check.py` | lends ≤ 2, hosts ≤ 1 | **done** (15:14): reads the tree's limits. Run here on wt-g (V, CPU): invariants hold; 1.526 -> 1.044, 5.07 loans per layer, **plan 88 us per layer** (S2: 52) |
| `rig/tests/lending_values_check.py` | none in the code (it uses `plan_loans` + `run_experts`) | works on v2 (M: 3.1e-3). Docstring still says snap-S1. It does not show that hosted-2 / lent-≥3 / duplicate rows occurred |
| `rig/tests/lending_plan_equiv.py` | replaces `lending_ops.MAX_LENT_EXPERTS` by "2" only | **broken on v2**: the stripped module still names `lending_ops.MAX_BORROWED_EXPERTS` (NameError) |
| `rig/shim/sitecustomize.py` `RIG_LOG_LENDING` | `borrowed` one loan | **done**: alternatives for both wordings. It logs `bool(borrowed)` only, not hosted-2 |
| shim `RIG_LEND_BREAK` | slot 0 | **done** for both wordings (`(local + 1) % 32`; 32 local experts holds for `-e128` at TP4 and the judge). It breaks every slot, so a slot-order swap is not specifically tested |
| `rig/bench/lending_pieces.py` | old `expert=` / `loan=` API | **breaks on v2** (bench only, not in validation) |

## 3. Findings on the v2 code

1. **Duplicate rows make `index_add_` nondeterministic (V by reading; size by CPU run).**
   - A row that holds both borrowed experts appears in two slots. bf16 `index_add_` on CUDA uses atomics, so the
     two adds land in either order. That is a 1-ulp run-to-run difference on those rows.
   - Size on recorded routing at 8 ranks with the tree's plan (`dup_rows.log`):
     - borrowers hosting 2: 26% / 15% / 12% at 16K / 8K / 6K;
     - rows taken twice: 2.8% / 2.1% / 1.8% of the taken routes (about 400 rows per hosting-2 borrower per layer at
       16K).
   - It is not a correctness problem: lending is already refused under deterministic inference.
   - But a same-tree repeat with lending on is no longer bit-identical. The random model amplifies that, so judge
     such pairs by first-layer statistics, as the rig already does.
   - **Deterministic fix (cheap).** Pack loan-major instead: loan 0's routes in row order, then loan 1's. Then issue
     one `index_add_` per loan, each with unique rows.
     - The count kernel writes per-loan block counts (`2 x blocks`).
     - Segment j's slot range is `[sum_{i<j} counts[e_i], ...)`, which is host-known.
     - One extra small launch.
2. **Padding slots: 18-20% of `num_slots` (V, `dup_rows.log`).**
   - They all add zeros into row 0: thousands of atomics on the same 8 KB per borrower per layer.
   - The S2 bench measured `index_add_` at 22-95 us, so part of that is this hot spot (E).
   - Fix: an exact taken-route count per loan from a sync-free `(expert, row % 8)` histogram (2,048 bins; see
     `host_slack.md` section 2). Then `num_slots` is exact and the pack's tail loop never runs.
3. **`plan_loans` has an empty-`max()` trap (V).**
   - `donor = max(donors, ...)` raises if every rank has reached D.
   - It cannot happen at (2, 4, 8) for any rank count: R ≤ 2 hits the borrower limit first, and R ≥ 3 cannot lend
     4R ≥ 12 > 8.
   - But a constant change (for example D = 1, N = 8 at 4 ranks) would crash inside a forward. Add
     `if not donors: break`.
4. **A rank can lend and borrow in the same layer (V).**
   - The donor mask runs on its own ids; the pack reads the unmasked ids. That is correct.
   - No unit case forces it (below).
5. **Host cost (E).**
   - The plan is +36 us per layer over S2 (88 vs 52, V CPU).
   - `_pull` writes 4 scalar scales with 4 tensor-index copies on main: about 20-30 us of host time.
   - One `index_copy_` from a pinned host buffer of 4 floats would do it in one launch. The scales are host-known
     from `prepare`'s `all_gather_object` lists, so keep them as Python floats too.
   - This matters because of job 2: at 6-8K the host work is what is exposed.
6. **Kernel prefix logic is right (V by reading).**
   - `lanes_before` counts every taken route of the lower lanes over both loans.
   - Each row writes its loans in order at `slot, slot + 1`.
   - `warp_taken` / `block_taken` count routes in both kernels.
   - The `slot < num_slots` guard keeps an undersized bound from writing out of range. The plan never produces one,
     because `num_slots` ≥ taken.

## 4. Unit cases per piece (the bold ones are missing today)

**Mask kernel** (`lending_ops_check.py`, present):
- 1-4 pairs; splits 0 / 1 / 3 / 5 / 8 mixed with unused pairs;
- absent experts; rows 1-20,000 across warp / block / grid-stride bounds; dense overlap (16 experts).
- **Missing:** the same file under `compute-sanitizer --tool memcheck` (one size per row-count class).

**Count + pack** (present):
- 1 or 2 borrowed; an unused first or second pair; both experts in one row;
- slots exact / +1 / +37 / full-count bound; rows 1-20,000.
- **Missing:**
  - `num_slots` < taken under memcheck (the guard);
  - `--tool racecheck` and `--tool synccheck` on the shared-memory prefix;
  - **the loan-major layout and per-loan segments, if fix 1 is taken.**

**Ops wrapper:**
- **5 lent or 3 borrowed pairs must raise** (`_flat_pairs` assert);
- an empty list must be a no-op for the mask.

**`plan_loans`** (`lending_plan_check.py`, present: limits, ownership, split range, unique experts, busiest never
busier). **Missing:**
- **Charge once.** Recompute the planned load with the 512 charged on a borrower's first loan only, and check that
  its maximum never exceeds the pre-lending maximum.
- **v1 regression.** Set the v2 module's constants to (H, D, N) = (1, 2, 4) and require plans identical to snap-S2's
  on recorded routing. This is `lending_plan_equiv.py` once it also replaces `lending_ops.MAX_BORROWED_EXPERTS`.
- **Determinism.** The same plans under two `PYTHONHASHSEED` values and two processes.
- **R = 1, 2, 3 and "all routes on one expert"** (the donor-exhaustion path of finding 3).
- **Plan time at 8 ranks** reported against the host-slack budget (88 us now).

**`_pull` / `_borrowed_outputs` / `run_experts`** (`lending_values_check.py`, distinct tables and scales per rank).
Missing:
- **Print and require** at least one pass with a borrower hosting 2, a donor lending ≥ 3, and rows taken twice.
- **Pass sizes 5,120 / 6,144 / 8,192 / 16,384.**
- **A hand-made loan list** where one rank lends and borrows, and where the borrower's loan order is not expert-id
  order (slot j must follow loan order).
- **Two layers back to back without a sync.** The second pull must wait for `released`. Compare with a run that
  synchronizes between layers.

**Shim:**
- **`RIG_LOG_LENDING` should count hosted-2 stages and lent-≥3 donors**, so a server pair proves the v2 paths ran.
- **`RIG_LEND_SWAP=1`** (pull loan j into slot 1 - j when two are hosted) as a v2 negative control. The positive test
  must see the second slot.

**Server level:**
- `lending_chain10.sh` steps a-c at 8K plus the 6,000-row prompt (running).
- Replace its dummy 16K step with the real-like 16K step of `rank_order_audit.md` section 4 (step 2 with
  `snap-V1`).
