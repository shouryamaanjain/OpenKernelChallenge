# Batch 52 job 1: lending v2 (several borrowed experts per borrower, several lent per donor)

**Run:** `lending_v2.py` + `lending_v2.log`; CPU, recorded routing (routes_long_place1 + gen1, layers 1..60).
- 16,384-row passes: 5,040 layer-passes. 8,192 and 6,144 rows: 4,000 sampled each.

**Time model** (ms per rank; ratios carry to the judge):
- t = 207 ns x routes;
- a borrower adds 0.10 ms once (one borrowed call, however many experts it hosts) plus 242 ns per borrowed route;
- **donor model A:** a donor saves only 147 ns per lent route (the Batch 47 fit);
- **donor model B (sensitivity):** a donor's remaining routes cost x1.09 once it lends (your 5-13%), and it saves
  207 ns per lent route.

**Generalised greedy:**
- donor = slowest rank with lends < D; borrower = fastest rank with hosts < H;
- best (expert, split in eighths) minimising max(donor', borrower');
- accept while it lowers the donor's time by > 10 us, up to N loans.

**Exact-objective reference:** beam search (width 8, 3 slowest donors x 4 fastest borrowers, objective = max rank
time) on 300 layer-passes per size.

The model is about 2% optimistic in absolute terms (Batch 47), so read the ratios between settings, not the absolute
x0.78.

## Results: slowest rank / no-lending slowest (lower is better)
| H hosts / borrower | D lent / donor | N loans | 16K A | 16K B | 8K A | 8K B | 6K A | 6K B | loans per layer (16K) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 4 (**today**) | 0.779 | 0.776 | 0.773 | 0.770 | 0.772 | 0.770 | 4.0 |
| 1 | 2 | 8 | 0.773 | 0.770 | 0.768 | 0.765 | 0.767 | 0.766 | 5.4 |
| 2 | 2 | 8 | 0.768 | 0.765 | 0.763 | 0.760 | 0.762 | 0.762 | 7.0 |
| 1 | 4 | 4 | 0.758 | 0.759 | 0.754 | 0.756 | 0.754 | 0.758 | 4.0 |
| 1 | 4 | 8 | 0.740 | 0.748 | 0.739 | 0.748 | 0.741 | 0.751 | 5.7 |
| **2** | **4** | **8** | **0.727** | **0.739** | **0.727** | **0.740** | **0.730** | **0.744** | 7.2 |
| 2 | 4 | 16 | 0.726 | 0.739 | 0.726 | 0.740 | 0.730 | 0.744 | 7.7 |
| 2 | 8 | 16 | 0.720 | 0.738 | 0.722 | 0.739 | 0.726 | 0.743 | 7.8 |
| 4 | 8 | 16 | 0.718 | 0.738 | 0.720 | 0.739 | 0.724 | 0.743 | 8.4 |
| 8 | 8 | 16 | 0.718 | 0.738 | 0.720 | 0.739 | 0.724 | 0.743 | 8.4 |

- **Busiest / mean routes at 16K:** today 1.110; (2, 4, 8) 1.062; (4, 8, 16) 1.060.

**Greedy vs best (beam):**

| Setting | 16K greedy / beam | 8K greedy / beam | 6K greedy / beam |
|---|---|---|---|
| (1, 2, 4) | 0.775 / 0.774 | 0.776 / 0.776 | 0.773 / 0.771 |
| (2, 4, 8) | 0.719 / 0.717 | 0.731 / 0.726 | 0.732 / 0.725 |
| (4, 4, 16) | 0.717 / 0.714 | 0.729 / 0.723 | 0.730 / 0.722 |
| (8, 8, 16) | 0.708 / 0.705 | 0.725 / 0.718 | 0.727 / 0.718 |

**Greedy is within 0.2-0.9 points of the beam.** The plan rule is not the limit.

## Which limits matter
1. **Lent per donor (D) binds first:** D 2 -> 4 is the big step, -2.1..-4.1 points (model A), -1.6..-2.6
   (model B).
   - Raising N or H alone while D = 2 gives only 0.5-1.1 points. That is why your bench sweep was flat in the loan
     count.
2. **Then loans (N):** once D ≥ 4, N 4 -> 8 gives -1.5..-2.9 points. N = 16 adds nothing.
3. **Then hosts per borrower (H):** 1 -> 2 gives -1.1..-1.3 points (model A; -0.9 in B); 2 -> 4 or 8 adds
   about 0.1-0.2.
4. **D = 8 over D = 4:** at most -0.6 points (A); 0 in model B.
5. **Under model B** (donors' remaining routes dearer) everything with D ≥ 4 and N ≥ 8 lands at 0.738-0.751. That is
   the conservative reading.

**Best cheap setting: H = 2, D = 4, N = 8.**
- Slowest-rank expert time -4.8% (B) to -6.7% (A) against today's limits at 16K; -3.9..-6.0% at 8K; -3.4..-5.4% at
  6K.
- **At 16K, against U's about 3.7 ms expert stage:** -0.18..-0.25 ms per MoE layer, x 60 = 11-15 ms per 16K chunk.
  About **+1.4..+2.0% tok/s at 32 users (E)**.
- About +0.1% more if the lending floor drops to 5,120 (the 6K later-turn batches).

## What the kernels and the plan must support for (2, 4, 8)
**Donor mask:** replace the two (expert, split) pairs with a **per-physical-expert split table** (256 x int8; 0 =
not lent).
- `away = split[id] > row % 8`: one table load per route, any D.
- The table is built on the host from the plan and uploaded per layer (256 bytes), or built on device.

**Borrower pack:**
- A **per-expert slot table** (256 x int8: scratch slot 0..H-1 of a hosted expert, or -1), plus the same split table.
- A route is taken if `slot[id] ≥ 0 and row % 8 < split[id]`.
- **Pack each taken row once, with all its taken routes** (≤ H ≤ 8 columns: local id = scratch slot, the route's
  weight). Do not pack one slot per (row, expert).
  - The borrowed call's combine then sums a row's borrowed routes in-kernel: one output row and one `index_add_` row
    per taken row.
- The count kernel counts rows with ≥ 1 taken route.
- `num_slots` = the sum of the hosted experts' counts (host-known bound, as today).

**Scratch:** H = 2 of the existing 32 slots, so no new memory. The `w13_scale` / `w2_scale` entries are filled per
slot.

**Pulls:**
- H per borrower on the pull stream (2 x 28 MB, copy engine).
- A donor serves up to 4: 113 MB through its NVLink egress, about 0.25-0.3 ms. Still hidden behind the borrower's
  main call (≥ about 1 ms even at 6K rows).
- `arrived` = the last pull's event.

**Plan:**
- The generalised greedy on the host. Per step: slowest eligible donor, fastest eligible borrower, best (expert,
  split) under the time model; accept while it improves the donor by > 10 us.
- Today's charges become explicit in time:
  - the borrower's call fixed cost only on its first hosted expert;
  - +35 ns per borrowed route;
  - the donor's reduced saving per lent route.
- Plan time is about 2x today's (52 us -> about 0.1 ms per layer, E). It is still hidden while the expert-input
  gather is in flight at ≥ 8K rows.
- The plan could move to the GPU later: ISER-MoE plans on the GPU in about 25 us with no host sync. That would also
  remove the readback.

**Single-call lending (Batch 47) with H = 2** needs 2 free local slots per borrower. Free slots are rarer than one
(77.7% of borrowers had ≥ 1 at 16K), so keep the second call for v2 and revisit aliasing separately.
