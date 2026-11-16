# b68/nx36: one launch for 32 own + up to 4 borrowed experts (route-row build), design study

Read-only study of wt-m. Labels: **R** = read in the code, **C** = checked by compiling (`build/cc.sh`, `build/sz.sh`
in okc-serve, compile only), **I** = inferred, not measured. Sketch: `src_nx/` (copy of the four headers, edited),
`kernel_sketch.diff` (37 KB unified diff against `src_base/` = wt-m).

## 1. Every place that assumes <= 32 experts or one lane per expert (wt-m line numbers)

`csrc/muse_spark/nvfp4_experts.cuh` (R):
- 47 `NEXP = 32`, used both as "own experts" (id range, bank row base, `launch_counts` stride) and as array size.
- 121 `TILE_PAD_ROWS` uses NEXP (mirrored in the op, `_TILE_PAD_ROWS` 47-56): with NX it is 3,084 rows (now 3,024; C).
- 139 `C_CNT1 = 64, C_CNT2 = 96`, 150 `CSET = 128`: per-expert words `C_CNT1 + e` / `C_CNT2 + e` (users 1018, 1188,
  1315, 1758, 1762). With e = 32..35 `C_CNT1 + e` hits `C_CNT2 + 0..3`, and `C_CNT2 + 35` = 131 runs into the next
  set / `C_GEN` (512). Words 48..127 are free (C_XBLK block ends at 48).
- 212-272 `Sched`: cnt 213, off[NEXP+1] 214, order 215, nche 219, wp/wnv/wc 221, wb[2][NEXP+1] 222, wqoff 223,
  xpre[NEXP+1] 224, gs1/gs2 256, ready1/ready2 258-259. (wcnt/wpos 251-252, amap 264, fastc 236: token builds only;
  tscr[32] 250 is per lane, cred[..][TOPK] 253 per route slot k: unaffected.)
- 280 `bank_row(S, e)` = e in the route-row build (REPLICAS = !ROUTE_ROWS, 199).
- `cta_range_body` 451 `if (lane < nwe)`: one W expert per lane, 473 xor reduce of tw.
- `build_order` 533 `n = S.cnt[lane]`; 539 key `(n << 5) | (31 - lane)`; 541-544 rank by 32 shuffles; 545
  n_active ballot; 546 `order[rank] = lane`; 574 `__any_sync(n >= WMIN)` + 593 early TMA `p.w1 + bank_row(e)`;
  604-614 off scan, `off[NEXP]`, ready1/ready2/nche per lane; 643-698 W classification by order index = lane
  (645 nwe ballot, 653-655, scans 656-687, lane 31 totals `xpre/wb[NEXP]`, nW, nA 688-698).
- `get_item` 814-815, `a_item` 853, `AORD` 42-45: unit -> expert is `order[nwe + (j >> 9|8)]`: no 32 limit, arrays only.
- `producer` 887-888 A-unit source `p.w1/p.w2 + bank_row * NMT`, 921 W stage `tma_load3` on maps tm1/tm2/tm1w/tm2w
  (875-878) at row `bank_row * NMT + mt`.
- `loader` 980 key `kind<<24 | e<<16 | col0` (fine to 255), 985 ready1[e], 1004 order search, 1018-1019 counter and
  `nche[e]`.
- `helper` 1118-1120 lane e polls expert e; 1125 `npairs = S.off[NEXP]`; 1127-1131 prevr record
  (`ids - local_start`, clamp to NEXP, +64 for W); readers 1161-1163 `(v & 63) < NEXP`, `v >= 64`; 1188-1191 poll
  `C_CNT1 + lane`; 1192-1199 `__shfl_sync(done1, te0)` uses the expert index as source lane; 1200 `__all_sync`.
- epilogues 1294/1304/1327/1354 `S.gs1/gs2[e]`, 1315 counters; reducer 1758/1762 counters.
- `warp0_schedule` 1979, 1993-1998: first two A units from `p.w1 + bank_row`.
- `moe_kernel` 2009-2014 four maps; 2064 `tid < NEXP`, `launch_counts + launch * NEXP`; 2242-2245 scales
  `tid - 32 < NEXP` from `p.gs1/gs2 + bank_row`; 2281 producer call.
- uint8 markers: route rows have no `eid` (262, size 1). The NEXP sentinel and +64 flag live in `prevr` (1130,
  readers 1162-1163; the op fills it with 32). `local_slot`'s NEXP+1+k replica markers (293-300, 2225-2228) are
  token-build only and never reach prevr (clamped at 1129).
- Combine 1835-1955: no expert index. A token's routes come from `token_rows` in topk slot order k, summed in that
  order (1931-1941).
- Token-build-only 32-lane code, left as is: `build_pairs7` 745-788, replica code 326-379 and 2075-2233, A-only bs-1
  path 2101-2139, `stage_token` token path 1799-1800.

`nvfp4_experts_launch.cuh` (R): 41-45 bank `[rows, ...]` with `NEXP <= rows <= NEXP + RMAX`, scales `[rows]`;
55 tile scratch check (TILE_PAD_ROWS); 71-92 maps with `dims[2] = rows * NMT`; 157 route_table size equality;
173/175 `LaunchKernel(1, NEXP)` for the one-warp layout kernels; 190-191 four maps.

`nvfp4_experts_routes.cuh` (R): 25-27, 39, 50-53 `[launches|chunks][NEXP]` arrays and `ints()`.
`route_counts_kernel` 68 `routed[8][NEXP]`, 78/82 `id - local_start < NEXP`, 32-bit `mine` mask, 83-86
`for e < NEXP ... if (lane == e)`, 87 popc, 99-104 lane = expert. `route_chunks_kernel` 123-150 one warp, lane =
expert, 139-140 xor sum over 32 lanes. `route_starts_kernel` 159, 166-174, 187-188, 193-201 (same patterns).
`route_experts_kernel` 205-219 one-warp scan over 32 lanes. `route_rows_kernel` 231-236.

Python op `kernels/ops/moe/muse_spark_nvfp4_experts.py` (R): 26 `NUM_LOCAL_EXPERTS = 32`; 47-56 tile pad and scratch
bytes; 274-284 `_route_table_ints`; 115-125 / 128-149 variant flags; 336-344 route-row call. The op checks no shapes
itself: the `[32..36, ...]` bank and `[rows]` scales checks are in `shared_params`.

Lending (R): `expert_lending.cuh` 27-28 kMaxLent 4 / kMaxBorrowed 2, mask kernel 99, pack kernels 130/172;
`muse_spark_expert_lending.py` 135-146 `_scratch` (shaped like the 32-row bank: 906 MB, because the borrowed call
must pass the `rows >= NEXP` check at launch 45), 246-263 `_pull`, 266-299 `_borrowed_outputs`, 302-349
`run_experts` (own call overlaps the pull; index_add_ of bf16 partials), 41 `_BORROWED_CALL_ROUTES`.

## 2. Smallest change

Compile-time `NBORROW_N` (default 0), `NX = NEXP + NBORROW`; the route-row build compiles with `-DNBORROW_N=4`,
token builds without it. Slots 32..35 are borrowed slots.

- Ids: one remap kernel (the donor mask kernel generalised: lent -> -1, borrowed taken -> `BORROWED_ID0 + j`,
  `BORROWED_ID0 = 1 << 16`). Not `local_start + 32 + j`: that is the next rank's expert j, whose real routes the
  layout would then count as borrowed. `row_slot(id, local_start)` (own -> id - local_start, borrowed -> 32 + j,
  else NX) replaces the five `(unsigned)(id - local_start) < NEXP` tests and the helper's record.
- Weights: borrow tables of NB rows (the lending scratch, shrunk), `Params::bw1/bw2/bgs1/bgs2`, four more
  `__grid_constant__` maps; `unit_src()` replaces the 4 route-row `p.w1 + bank_row` sites, the producer's W stage
  picks `btm*` and row `e - 32` for e >= 32, scales come from `bgs*`. Bank rows 32.. instead (the replica way) need
  no kernel change for weights (maps already span `rows <= 36`), but every MoE layer's bank would need NB spare rows:
  60 layers x 28.3 MB = 1.7 GB per row per rank, and they collide with decode replicas (RMAX 4). Not proposed.
- Schedule: arrays `[NX]`; `build_order` gives lanes 0..NB-1 a second expert (32 + lane): 6-bit index key
  `(n << 6) | (63 - e)` (same order for 0..31), 4 extra key shuffles, every scan run twice with the carry;
  `cta_range_body` loops `o = lane; o < nwe; o += 32`; helper lanes 0..NB-1 poll a second counter, `done_of(e)`
  for te0/te1; counters `C_CNT1 = 48, C_CNT2 = 48 + NX` (static_assert on the set layout).
- prevr: a borrowed row is recorded as `e % 32` (+64 for W). Every build's reader takes `(v & 63) < 32` as local,
  so no reader changes. Recording 32..35 would not collide with +64, but every reader would skip the rows and
  leave them unrestored: the next call's sentinel polls would accept stale z / inter rows.
- Layout kernels: `[..][NX]` strides; 64-bit `mine`; ballot loop `e < NX` with `lane == (e & 31)`; lane e also
  owns slot 32 + e in the one-warp kernels; `expert_first` of 32 + j starts after slot 31's rows.
- Op: route-row flags `-DNBORROW_N=4`; `_route_table_ints` / `_TILE_PAD_ROWS` with 36; four borrowed-table tensors
  passed to the route-row forward (a 1-row dummy without loans). Lending: one call, drop pack kernels,
  `index_select`, `index_add_`; scratch 906 MB -> 113 MB (NB 4) or 57 MB (NB 2).

Bits (R + I): with NBORROW_N undefined, the `moe_kernel` SASS of route_rows, full, rows32 and rows8 is
byte-identical to wt-m (C: 13,800 / 15,384 / 5,104 / 5,192 instructions). With NBORROW_N=4 and no borrowed
route: identical layout rows, identical order (inactive keys sort last), identical scans and units, so identical
bits (I, test 3a). With borrowed routes: per-route arithmetic is unchanged; only the path (A below 9 routes in the
launch, else W) changes bits, and a loan has >= 512 routes. Combine order is topk slot k, so own routes keep their
order and a borrowed route sits at its k. Against two-launch lending: rows without a borrowed route are identical
(if the launch split does not change); rows with only borrowed routes (1 or 2) are identical (0 + x is exact, a + b
commutes); mixed rows lose the double bf16 rounding (bf16(own) + bf16(borrowed) in index_add_), at about 1 ulp.
Keep own + borrowed <= LAUNCH_FILL_ROWS (20,473) in `plan_loans`, or a second launch comes back.

Cost (C): smem 207,280 -> 207,520 B (+240; NB 2: +112), headroom to 232,448 about 25 KB; Params 184 -> 216 B;
kernel params +512 B of maps (about 1.2 KB in total); ctrl unchanged; 168 registers, 0 spills (support warps
included, I: ptxas would report spills); +616 SASS instructions (+4.5%, mostly cold schedule code; a uniform
`any(n2 > 0)` branch could keep no-borrow launches on the old path). Patch: kernel sketch 37 KB diff
(+345 / -78 lines); with op, lending remap and plan changes about 45-50 KB (I).

Risk (I): today the pull overlaps the own call; with one launch the borrow tables must land before the launch
(or before the first borrowed unit). The pull can only start after the plan, so it overlaps the pre-expert
projection. A flag set by `cuStreamWriteValue32` and polled by the producer is the fallback: no SM is needed, and
a kernel-written flag could deadlock behind the persistent grid. Measure the exposed pull before claiming the
~0.29 ms per borrower.

## 3. Tests
a. No-borrow bit identity: `rig/tests/experts_tree_compare.py` dump on wt-m, check on the NX tree, which must have
   no differing row. `route_table_check.py` (layout against numpy, every row restored to the sentinel). SASS
   identity of the token builds (`build/cc.sh`).
b. Exact explicit reference, the `experts_replica_check.py` pattern: routing with >= NB idle own slots. The
   reference is the 32-slot kernel with idle slot e_j's bank row and scale replaced by borrowed expert j's, and the
   borrowed routes renamed to `local_start + e_j`. It must equal the NX run bit for bit.
c. Equivalence with two-launch lending (wt-m `run_experts`), 8 simulated ranks, distinct tables, spread and
   sign-alternating scales (`lending_values_check.py`). Rows without a borrowed route and rows with only borrowed
   routes must be identical; mixed rows within bf16 rounding; the sum over ranks against no lending as today.
d. Negative controls: swapped borrow rows (b fails, O(1)); the own slot's scale on a borrowed slot (fails only
   with sign or spread scales); prevr recording 32 + j (the restore check in a fails); a remap to
   `local_start + 32 + j` (c fails); `C_CNT1 = 64` with NX 36 (the static_assert fires).
e. `experts_sanitize_cases.py` with borrowed slots on every path (A, mma.sync 16, wgmma 48/64, wide 80-128, several
   passes), a borrowed-only launch, four borrowed slots, and a multi-launch call where a borrowed slot is empty in
   one launch.
f. Timing: `lending_bench.py` one launch against two launches at 16,384 rows; no-borrow launch time, NB 4 against
   NB 0 builds (nsys).
