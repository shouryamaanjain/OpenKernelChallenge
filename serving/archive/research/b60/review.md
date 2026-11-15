# Batch 60 job 1: review of route rows v2 (wt-j, uncommitted, against patch-V4)

**What was reviewed:** a frozen copy of `git diff -- python/sglang/kernels`: `routes_v2.snapshot.diff`, taken 18:02 UTC
(sha256 90488925...). Line numbers are in wt-j's working tree as of 18:03. That version differs from the snapshot only by clang-format
and by F3's fix, so K lines after about 270 sit 8 lower than in the snapshot.
- K = `nvfp4_experts.cuh`
- R = `nvfp4_experts_routes.cuh`
- L = `nvfp4_experts_launch.cuh`
- P = `ops/moe/muse_spark_nvfp4_experts.py`

**How:**
- my own read;
- an independent helper read (Opus 5.5), given only the diff and the code, not my conclusions. Where its findings
  differ from mine, that is noted.

**Labels:**
- V = read and traced in source;
- I = inferred (timing estimates are E).

## Verdict

**I found no wrong-value, hang or out-of-bounds bug.**
- The layout kernels are correct on every edge case you listed, traced below.
- The route-row build has no reachable `S.pairs` / `S.eid` use left.
- Every MAXM-sized quantity fits at 20,480.
- The cross-build scratch sharing is consistent: one `SCRATCH_PAIRS` everywhere, passed to all four variants.

**Two performance findings:**
- **F1:** the new per-expert prefix in the single-block `route_starts_kernel`.
- **F2:** the sentinel restore of a 20K-row launch, which can delay a short call that follows.

Plus three small robustness items.

## Traced and found correct (V)

**R, `route_starts_kernel`** (R:74-163):

*Phase A (R:86-95).* Each thread sums the routes and per-expert counts of its run [t0, t1) of tokens. run =
ceil(T / 1,024).
- Threads past the end get t0 = t1 = T: an empty run, with `launch_prev` = -1 and no writes.
- Runs are contiguous, so a non-empty run's predecessor is full.

*Prefix.* Warp scans (R:97-114), then the cross-warp sum after `__syncthreads` (R:115-120). `seen[e]` ends as the
exclusive count of expert e over all tokens before t0, and `before` as the exclusive route count.

*Defaults (R:122-130).* For every l ≤ num_launches: `launch_tokens[l]` = T and `expert_before[l]` = the call's totals.
Then the barrier (R:131), then the openers overwrite.
- Exactly one token opens each used launch. A launch is opened when the token's launch differs from its predecessor's
  (R:133, 137).
- The predecessor's count is read at R:133, before the barrier at R:155, and the predecessor's owner rewrites
  `token_launch` only after it (R:157-162). No race.
- Launches cannot be skipped: increments are ≤ 8 rows and the fill is 20,473.
- So unopened launches all come after the last used one. Their count is totals - totals = 0, and the last used
  launch gets the remainder (R:169).

*Edge cases:*
- **Zero local routes in the call:** token 0 opens launch 0 (`launch_prev` = -1). Launch 0 holds all T tokens and no
  rows; the combine writes zeros. The other launches are empty and exit at K:1870.
- **Tokens without local routes:** they belong to the launch of their start, and a zero-route token can open a
  launch. Their row list is all -1, so `okm` = 0 and the output is zeros.
- **ids of -1** (the lending mask): `(unsigned)(-1 - local_start)` ≥ NEXP, so not local; the same test is used in all
  three kernels.
- **T < 1,024:** run = 1. **T not a multiple of 1,024:** last runs short or empty. Both fine.
- **Several launches** (> 20,473 rows): the openers are found per thread. A run of 16-20 tokens (≤ 160 rows) cannot
  span two boundaries.

**R, `route_experts_kernel`** (R:166-178): one warp per allocated launch, lane = expert.
- `expert_before[launch + 1]` exists for the last allocated launch: (n + 1)·NEXP entries.
- `expert_first` = (exclusive prefix over experts in lane order) - before.

**R, `route_rows_kernel`** (R:181-201):
- It applies the same slot order and the same local test as R:147-152. So entry `slot++` holds this route's call-wide
  rank within its expert, and row = that rank - before + the expert's first row in the launch.
- That is a stable sort by local expert, token order inside an expert. Rows are unique (ranks are), and
  row < the launch's row count ≤ FILL - 1 + 8 = MAXM.
- `at` = launch·MAXM + row < num_launches·MAXM.

**Table size.** `RouteTable::ints` (R:31-34) = 3n·MAXM + T·(TOPK + 1) + (n + 1) + (3n + 1)·NEXP. This matches the
pointer carve-up (R:35-45) and `_route_table_ints` (P:265-273). L:153 checks it.

**K, the route-row build:**
- `nlist` = 0 skips the id loads, the `eid` fill and the count (K:1874, 1954-1987).
- `S.cnt` comes from `launch_counts` (K:1901) before the barrier.
- `build_order`'s prefix gives `S.off[e]` in local-index order, which is the layout's order. So `list_pair(i)` = i
  equals V4's `pairs[i]` (rows of e in token order).
- `build_pairs7` is skipped uniformly (K:2036). Its named barrier 5 involves only warps 1-7, all of which skip.
- Barrier 3 is unchanged.

**Remaining `S.pairs` / `S.eid` uses** (K:637, 654, 658, 1008, 1671 and the fill / count lines): all sit behind
`!ROUTE_ROWS` or `nlist` = 0.

**Ranges at 20,480:**
- `S.cnt` ≤ 20,480. The order key `n << 5` ≤ 655,360.
- P ≤ 160 per expert. `nche` and `wp` are int. The completion target 512 × 160 = 81,920 is an int ctrl word.
- `Desc` fields are all int. The A-path dedup key `(kind << 24) | (e << 16) | col0` has col0 ≤ 20,479 < 2¹⁶.
- `wqoff` ≤ (20,480 + 3,024)·8,192 ≈ 193M < 2³¹. `xpre` ≤ 1.31M items.
- `pack_rounds_per_block`: 1.31M items / (132·32) = 311 rounds, 10 per block, 32 blocks.
- TILE_PAD_ROWS = 3,024. The tile check L:51 uses `>=` against the Python size, which is built from `_SCRATCH_ROWS`.

**The combine** (K:1650-1805):
- `okm` comes from `__ballot_sync`, so it is warp-uniform. Every loop that calls `route_z` (`__shfl_sync(FULL, ...)`)
  iterates over `okm` uniformly, and the combine runs on whole consumer warps.
- `row0` / `okm` / `topw` are swapped per token (K:1802-1804). Lane r keeps route r's row.
- `topw` = `row_weights[row]` (the same `at`).
- Slot-order summation is unchanged, so outputs match V4 wherever an expert stays on the same path.

**Scratch sharing:**
- `CROWS` and the dump row use `SCRATCH_PAIRS`. So does the prevr stride (record K:1010, restore K:1041).
- The host checks L:43-49 and the Python sizes P:85-99 use it too, and P:131 passes `-DSCRATCH_PAIRS_N` to every
  variant.
- A token-build call after a route-row launch restores rows up to `np2` = 20,480 at the common stride: rows above
  8,192 are covered.
- A route-row launch after a token call restores ≤ 8,192 rows.
- Empty launches return before the record / restore and the generation count, as in V4.
- No programmatic dependent launch: the next kernel cannot start before a CTA's helper finishes.

## Findings

**F1 (performance, medium, I/E): `route_starts_kernel` now does a 32-expert prefix in one 1,024-thread block, serially.**

The costs:
- R:116-120: each thread of warp w adds w × 33 shared-memory values and updates `seen[32]`, which sits in local memory
  because of `seen[local[k]]++` and the un-unrolled e loops. Warp 31 does about 1,000 shared loads and about 1,000
  local read-modify-writes.
- R:122-130: ≤ 8 threads (all in warp 0) each sum 1,024 shared values to get the totals. Every thread then waits at
  the barrier.
- Phase C repeats local-memory increments per route.

**Estimate:** 20-60 us per route-row call, against about 5-10 us for V4's route-only prefix. It sits on the critical
path before every expert launch: about 60 calls per 16K chunk, 1.2-3.6 ms of about 530 ms, i.e. **-0.2..-0.7%** e2e.
- **Failing input:** any 16K call; time `route_starts_kernel` in nsys.

**Fix** (same results, deterministic):
1. After the warp scans, warp e loads `warp_expert[w][e]` (lane w), scans over lanes, and writes the exclusive
   prefix to `warp_prefix[w][e]` and the total to `expert_total[e]`.
2. Barrier.
3. Each thread adds `warp_prefix[warp][e]` (32 loads).
4. The defaults loop copies `expert_total` (threads (l, e) in parallel).
5. For `seen`, either keep the count in shared memory per warp, or accept local memory but unroll the e loops.

**F2 (performance, low-medium, V for the mechanism / E for time): the restore of a 20K-row launch delays a short call
that follows it.**

**Mechanism:** the helper restores one previous-call row per loop iteration (both 8 KB rows, then `__nanosleep(200)`,
K:1038-1081). A CTA cannot exit before its share is done (K:1080). With one launch per call:
- the previous call's single launch leaves up to about 17K live rows on the other copy;
- that is about 130 rows per CTA, about 0.3 us each (32 stores per lane plus the 200 ns sleep), i.e. **about 40-50 us
  per CTA**, including the 8 us start delay.

**Where it costs:**
- Inside a 2-4 ms route-row launch it is hidden.
- It lengthens the first decode call after a prefill chunk (rows8 / full, about 50-100 us of work) and lending's
  borrowed call (full build) after the own call, by up to about 50 us each.
- V4's last launch was a small tail, so this barely existed before.

**Failing input** (timing only):
1. a 16K route-row call;
2. an 8-token call;
3. a 16K call;
4. an 8-token call.

Time the 8-token calls against V4.

**Fix:** while rows remain and this CTA's own main work is done (or `todo` holds more than one row), restore the whole
batch without the 200 ns sleep. Or give the restore two warps.

**F3 (robustness): FIXED at 18:03.** The default `#define SCRATCH_PAIRS_N MAXPAIRS` in the snapshot gave a per-build
geometry to any build compiled without the flag. The tree now has `#error` instead (K:114-116).

**F4 (robustness, low): add `static_assert(MAXM <= 65535)`.**
- Covers the 16-bit col0 in the dedup key, and `unsigned short pairs` in the token builds.
- Add a host `CHECK_HOST(table.num_launches * MAXM < INT_MAX)`. The `(n << 5)` order key also caps per-launch counts
  at 2²⁶.
- Not reachable today. It keeps a later MAXM increase from silently wrapping.

**F5 (behaviour to know, not a bug): passes without lending still split.** The busiest rank of a 16K pass holds 22-36K
routes when lending is off or the pass is under its floor (b59 cross-check windows). That gives two launches, the
second sometimes small: the old trap, at a higher fill. With lending's v2 plan every own call at ≤ 16K is one launch
(b59: 480 of 480).

## The independent read: agreements and additions

It agrees on every correctness point above (no wrong-value, hang or out-of-bounds bug).

**Its additions (V where marked):**
1. **F2, a second fix.** For route rows, record only the used rows, which are exactly [0, `S.off[NEXP]`): set the
   recorded count `ctrl[C_PREVN + c]` to `S.off[NEXP]` instead of MAXM. The next call's scan then covers only live rows.
   Combine it with draining without the sleep. It also estimates the restore at 50-100 us on the next call, the tiny
   last launch of a just-over-one-launch call included.
2. **F1, an alternative.** `route_counts_kernel` also stores a per-token 32-bit local-expert mask (top-k ids are
   distinct), so the single-block scan reads one int per token instead of 8 ids twice.
3. **The `#error` breaks rig scripts that compile the header themselves (V):**
   - `rig/bench/experts_route_major.py` and `rig/kt/moe_*.py` / `mk_cuh.py` need `-DSCRATCH_PAIRS_N`;
   - `rig/stage_b/experts_prefill_sb.py:50-51` patches `_MAX_PAIRS` / `_TILE_SCRATCH_BYTES`, which no longer describe the
     scratch (it must patch `_SCRATCH_ROWS` and the tile bytes instead).
4. **Stale docstring (V):** P:4-5 still says "launches of up to 8,192 local routes".
5. **A wasted launch.** A zero-route token starting exactly at a launch boundary can open a launch that holds only
   zero-route tokens. It runs the full protocol to write zero rows: correct but wasted. Rare.
6. **Empty launches.** A 16K call still issues 7 launches (1-2 with work; 17 before). The rest return at once.

## What `experts_tree_compare.py` should add

1. **Launch-boundary cases for the new fill.** Local rows of exactly 20,472 / 20,473 / 20,474 / 20,480, and a token of 8
   local routes starting at row 20,472 (the last row = MAXM - 1). Build them by trimming routes from the end, as
   `b58/launch_step_bench.py`'s `trimmed()` does. Today's 20,000-token case gives about 20K rows on rank 0, near but not
   at the boundary.
2. **A zero-route token that opens launch 1.** All-local rows up to start = 20,473 exactly, then a token with no local
   route. Check its output row is zero (`zero_ok` does) and that launch 1's other tokens are right.
3. **Cross-build restore in both parities.** The sequence: a 16K all-local call, then a 1-token, an 8-token and a
   512-token call, then a 16K call. Then the same sequence again behind one extra 1-token call, to flip the copy
   parity. Today "8 tokens after rank r" follows a large call, but only in one parity per case.
4. **A scratch-invariant check.** After two calls with no local route (they restore and write nothing), every row of
   both copies of `inter` / `zbuf` must be 0xFFFF except the dump row `SCRATCH_PAIRS`. Read
   `muse_spark_nvfp4_experts_scratch(device)`. This catches any row a restore misses, e.g. rows above 8,192 from a
   token build.
5. **Lending's borrowed-call shape.** A route-row call with local_start = 0 and 1-2 routes per row in [0, 32), with
   1,025-3,000 slots. The current masked cases cover the donor's own call only.
6. **compute-sanitizer on the new tree** (rig, about 10 min):
   - memcheck on cases 1, 2 and "16384 all 8 local" (7 launches);
   - racecheck on `route_starts_kernel` (the `warp_routes` / `warp_expert` shared arrays across the two barriers);
   - synccheck on the combine (the shuffles in the `okm` loops).
7. **(From the independent read):**
   - an in-tree reference: the same inputs cut into ≤ 1,024-token chunks through the `full` build;
   - a direct check of the route table against numpy: `launch_tokens`, `launch_counts`, rows grouped and stable,
     `row_token[token_rows[t][r]] == t`, unused rows -1;
   - one expert taking about 20,473 rows (160 passes; today's largest is 4,096 rows = 32 passes);
   - a per-case `timeout`, so a hang cannot stall the rig.
8. **Timing, alongside the compare:**
   - `route_starts_kernel` alone at 16K (F1, expect ≤ 10 us after the fix);
   - the F2 sequence's short calls against V4.
