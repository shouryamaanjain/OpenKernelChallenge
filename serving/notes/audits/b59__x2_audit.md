# Batch 59 job 2: what depends on rows per launch, for X2 (route-row build at 12,288+ rows)

**Scope:** a read-only audit of wt-j.

**Line numbers** refer to the staged version (`git show :path`, i.e. patch-V4):
- K = `kernels/jit/csrc/muse_spark/nvfp4_experts.cuh`
- L = `..._launch.cuh`
- R = `..._routes.cuh`
- P = `kernels/ops/moe/muse_spark_nvfp4_experts.py`

**Labels:** V = read in source (helper audit, key items re-checked by me); I = inferred.

**wt-j's working tree moved during the audit.** At 17:55, K has an unstaged change of 43+/23- lines, i.e. your
in-progress X2:
- `SCRATCH_PAIRS`;
- `list_pair()`;
- `pairs` / `eid` sized 1 under `ROUTE_ROWS` (rows grouped by expert inside a launch);
- the prevr record recomputed from `p.ids`;
- the dump row set to `SCRATCH_PAIRS`.

The "Status at 17:55" column says what that diff already covers. L, R and P were unchanged (17:41).

## Facts first (V)

**Every token build has MAXPAIRS = 8,192.** rows8, rows32 and full are all compiled with `-DMAXM_N=1024` (P:127),
so MAXPAIRS = 1,024 × 8. route_rows uses MAXM = `_MAX_ROWS_PER_LAUNCH` = `_MAX_PAIRS` = 8,192 with one slot (P:36).

**A route-row launch holds up to MAXM rows.** 8,185 (R:12) is only the fill point where the next token opens a new
launch. Every launch sets `p.M = MAXM` (L:172), so `ctrl[C_PREVN + copy]` = MAXM after any route-row launch, and its
unused rows are recorded as NEXP.

**Copy parity.** `S.cpar = (gen / grid) & 1` and `coff = cpar × CROWS` (K:1958-1960). `gen` counts CTA exits (K:2038).
An empty launch returns before the call protocol (K:1844) and does not flip parity.

**The restore uses the build's own constants.** It indexes `prevr[c2 × MAXPAIRS + q]` for q < np2, where np2 comes from
ctrl (K:1021), and restores rows at `coff` (K:1032). So calls of different builds restore each other's rows with their
own MAXPAIRS / CROWS.

## Every item that depends on MAXM / MAXPAIRS

| # | Where | What | What breaks with route-row 12,288 and token builds 8,192 | Minimal change | Status at 17:55 |
|---|---|---|---|---|---|
| 1 | K:237-238 `pairs[MAXPAIRS]` (ushort), `eid[MAXPAIRS]` (uchar) | per-expert lists, local expert per row | Nothing for index range: 12,288 fits ushort. Users of `eid`: fill K:1934 / K:1951, count K:1967, `build_pairs7` K:623 / K:640, prevr record K:989, `stage_token` K:1650 (combine; a plain `if (ROUTE_ROWS)` in a non-template function, so removing the member breaks the build) | every user under `ROUTE_ROWS` or `#if` | members sized 1 and the prevr record done; the fill / count, `build_pairs7` and `stage_token` still read `S.eid` / `S.pairs` |
| 2 | K:145 `CROWS = (MAXPAIRS+1)·HD` | stride between the two copies | Copies of different builds overlap. A route-row call on copy 0 then a token call on copy 1: rows 8,193-12,288 are inside the token build's copy 1, and its helper re-sentinels them while the token call uses them. Result: a hang (a reader polls a sentinel) or stale data. | common `SCRATCH_PAIRS` | done |
| 3 | K:1151-1152, K:1226: `MAXPAIRS` as the dump row | padding-column writes ("never read", never restored) | A token build dumps junk into row 8,192, a live row of the route-row build that no restore covers. The next route-row launch reads it as written. | `SCRATCH_PAIRS` (the last row of each copy) | done |
| 4 | K:990, K:1021 `prevr[c × MAXPAIRS + i]`; K:992-993 `C_PREVN` | record / restore | Stride mismatch: the token build reads `prevr[8192 + q]` for q < 12,288 (out of bounds or wrong entries). The real rows are never restored, so the next route-row launch on that copy takes unwritten rows as valid and gives silently wrong output. | stride `SCRATCH_PAIRS`; `static_assert(MAXPAIRS <= SCRATCH_PAIRS)` | done |
| 5 | L:43 `{2·(MAXPAIRS+1), HD}`, L:45 `{2·MAXPAIRS}` | exact-size host checks of inter / zbuf / prev_routes | One build rejects the shared buffers (loud) | check against `SCRATCH_PAIRS` | **open** |
| 6 | K (new) `#define SCRATCH_PAIRS_N MAXPAIRS` default | | A token build compiled without `-DSCRATCH_PAIRS_N` gets 8,192 silently, and all of 2-4 come back | pass the same `-DSCRATCH_PAIRS_N` to rows8 / rows32 / full / route_rows (P:127), or define it in K with no default | **open** (P unchanged) |
| 7 | K:114 `TILE_PAD_ROWS`; L:47 `tile_bytes >= (MAXPAIRS + TILE_PAD_ROWS)·2·HD` | packed-tile scratch | pad rows 1,488 at 8,192; 2,000 at 12,288; 2,512 at 16,384; 3,024 at 20,480 | keep per build (the check is `>=`); size the buffer for the largest build | P open |
| 8 | P:33 / 36 / 39 `_MAX_PAIRS`, `_MAX_ROWS_PER_LAUNCH`, `_LAUNCH_FILL_ROWS` | Python mirrors | `_MAX_ROWS_PER_LAUNCH` is tied to `_MAX_PAIRS` | decouple: `_MAX_ROWS_PER_LAUNCH = 12288`, fill 12,281 | open |
| 9 | P:43-52 `_TILE_PAD_ROWS`, `_TILE_SCRATCH_BYTES` | mirror of K:114 | too small for 12,288 | compute with max(12,288, 8,192) | open |
| 10 | P:82 inter / zbuf `rows = 2·(_MAX_PAIRS+1)`; P:95-96 prev_routes `2·_MAX_PAIRS` | allocation | must equal the common stride | `SCRATCH_PAIRS` | open |
| 11 | P:261-264 `_route_table_ints` ↔ R:28-31 `RouteTable::ints` | layout scratch | follows MAXM; L:149 checks it | follow the new MAXM | follows (R changes with your layout kernels) |
| 12 | K:257-258 / R:104 / L:153 / K:1645 24-bit first row (TOKEN_ROWS_SHIFT) | | limit 2²⁴ / 12,288 ≈ 1,365 launches: fine | none | removed in the diff (token_rows now [tokens][TOPK]) |
| 13 | K:136-141 `C_XBLK` = 16, `XBLOCKS` = 32, `pack_rounds_per_block` | packing readiness | rounds per block grow 1.5×. A W13 unit waits for a coarser block (I: slightly later first W13 units) | none needed | - |
| 14 | `C_CNT` targets `NMT1 × nche` (≤ 512 × 96 = 49,152); K:401 `(n<<5)`; K:519 `P·nv·8192` (≤ 117M) | int ranges | fine | none | - |
| 15 | prevr byte = e, e + 64 or 32; uint8 `eid` | per-row record | independent of rows | none | - |

**Lending ops (V):** nothing in `expert_lending.cuh`, `ops/moe/muse_spark_expert_lending.py` or
`srt/layers/muse_spark/muse_spark_expert_lending.py` is sized by rows per launch or MAXPAIRS. `num_slots` is
`sum(loan.routes)`.
- The borrowed call picks its build through `_variant`: full up to 1,024 slots, route_rows above.
- So "own route-row call -> borrowed full-build call" is the most frequent cross-build switch: every lent layer.

**Restore cost of a cross-build switch (I).** The first token-build call after a route-row launch scans 12,288
candidates instead of 8,192:
- about 93 instead of 62 per CTA, one row per 200 ns poll (K:1029-1061);
- a CTA cannot exit before its share is done (K:1060);
- so a short call (a borrowed call, the first decode call after prefill) can grow by about 6 us at 12,288 and about
  19 us at 20,480.

## Is one common `SCRATCH_PAIRS` enough while each build keeps its own MAXPAIRS?

**Yes, if all of these hold:**
1. **Every variant is compiled with the same value**, rows8 and rows32 included. Item 6: today's default to MAXPAIRS
   makes it per-build.
2. **The dump row is `SCRATCH_PAIRS` in every build.** Done.
3. **The CROWS stride and the prevr stride use it.** Done.
4. **The host checks (L:43, L:45) and the Python allocations (P:82, P:95-96) use it.** Open.
5. **The tile scratch is sized for the largest build's MAXPAIRS + TILE_PAD_ROWS.** Python, open.

**These can stay per build:** the shared-memory arrays, the `npairs` loops, `TILE_PAD_ROWS`, `XBLOCKS`, and the ctrl
layout.

**A cheap guard:** a debug assert in the helper that `np2 <= SCRATCH_PAIRS`.

## Shared memory of the route-row build (V, rebuilt from the source)

**Fixed regions:**
- ring 4 × 41,984 = 167,936 (`SLOT` = 8·1,152 + 128·256);
- PART 16,384;
- barriers 192;
- descriptors 128;
- so `SCHED_OFF` = 184,640.

**Sched:**
- the scalars and per-expert arrays up to `postw` take 5,776;
- `postw[HD]` takes 16,384;
- `ready1` / `ready2` take 256;
- that puts `pairs` at offset 22,416;
- `pairs` 16,384 + `eid` 8,192 make 46,992 in all, so SMEM = 231,632, with 816 B spare. This matches your
  measurement.

**Limits:**
- **X2 as you stated it (drop `eid` only):** Sched = 22,416 + 2·MAXM, so MAXM ≤ 12,696. 12,288 gives exactly
  231,632.
- **The design in wt-j's diff (rows grouped by expert, so no `pairs` and no `eid`):** Sched = 22,416, SMEM = 207,056.
  **Shared memory no longer limits MAXM**; the global scratch does (below).

**Cheap reclaims if `pairs` had to stay:**

| Item | Bytes | How |
|---|---|---|
| `postw` | 16,384 | only the combine reads it (K:1676); each lane reads a fixed 16 floats; `__ldg` them into registers at the combine. With it, `pairs`-only fits MAXM ≤ 20,888 |
| `wcnt` + `wpos` | 2,048 | only `build_pairs7` uses them, before the `__syncthreads` at K:2013; alias them into PART or ring slots 2-3 (idle then: only slots 0-1 get early TMAs) |
| dead fields | 172 | `fastc`, `fa`, `lp`, `lg` are unused. `pdone`, `p0end`, `prdone`, `cdone`, `early_e`, `early_mt` are only written |
| `ctopw` | 32 | unused under `ROUTE_ROWS` |

**Not cheap:**
- the ring (`NSLOT` must be a power of two, so the next step down is 2);
- `SLOT` (tied to `WMAXN` = 128);
- PART (`NPART` ≥ 4).

**The best home for a 12,288-entry `eid`, if it were kept, is ring slots 2-3 / PART before the K:2013 barrier**,
rather than global recomputation. Recomputing from `row_ids` puts about 2 × 55 serialized L2 round trips per lane on
the startup path unless they are batched.

## Global scratch (I, from the Python sizes)

It is allocated before KV sizing, so it comes out of the KV pool at 5.47 KB per token.

| Rows per launch | inter + zbuf | tiles | Total | vs today | KV tokens |
|---|---|---|---|---|---|
| 8,192 | 268.5 MB | 158.6 MB | 427 MB | - | - |
| 12,288 | 402.7 | 234.1 | 637 MB | +210 MB | -38K (1.1%) |
| 16,384 | 536.9 | 309.6 | 847 MB | +419 MB | -77K (2.1%) |
| 20,480 | 671.1 | 385.1 | 1,056 MB | +629 MB | -115K (3.2%) |

## Read together with job 1

**Once both `pairs` and `eid` are out of shared memory, pick MAXM by scratch memory and the plan.**

| MAXM | Slowest rank (R, H100 model) at 16K / 12K / 8K | Notes |
|---|---|---|
| 12,288 | -5.0 / -1.0 / -9.6% | -6.2 / -4.9 / -9.6% with the launch-aware plan |
| 16,384 | -5.7 / -7.7 / -9.6% | its fill (16,377) sits just under T = 16,384; -9.0% at 16K with the plan |
| 20,480 | **-10.7 / -7.7 / -9.6%** | every own call one launch at T ≤ 16K; the plan adds nothing; +629 MB |

**Recommendation:** 20,480 if 629 MB of KV (3.2%) is acceptable at 32 users; otherwise 16,384 with the launch-aware
plan.
