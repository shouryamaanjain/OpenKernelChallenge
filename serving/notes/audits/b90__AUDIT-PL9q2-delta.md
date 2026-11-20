# Delta audit: PL9q2 vs PL9p, plus a rules read of the replica path and three-part passes

Static reading of `snap-PL9q2/python/sglang` vs `snap-PL9p/python/sglang`; paths are relative to `python/sglang/`.
CPU-only checks; no GPU, no servers, no `okc`.
Planned flags:
- `swa-full-tokens-ratio=0.15`, `no enable-hierarchical-cache`, `enable-layernorm-sp`, `cuda-graph-max-bs-prefill=2048`;
- `mem-fraction-static~0.74`, `min-free-slots-delay=12|16`;
- `layernorm-sp-lend-experts`, `layernorm-sp-pipeline-pull`, `layernorm-sp-pipeline-part-tokens=10928`;
- `chunked-prefill-size=32768`, `max-prefill-tokens=32768`, `layernorm-sp-expert-replicas=2`.

`diff -ru` confirms exactly 3 changed files:
- `kernels/jit/csrc/muse_spark/nvfp4_experts_launch.cuh`: host check only;
- `srt/layers/layernorm_sp.py`: `pipeline_cuts` halves, `_unreleasable`;
- `srt/layers/muse_spark/muse_spark_expert_lending.py`: 2-row scratch.

The device sources `nvfp4_experts.cuh`, `nvfp4_experts_ptx.cuh`, `nvfp4_experts_routes.cuh` and `expert_lending.cuh`
are byte-identical to PL9p (md5 of the concatenation).

## VERDICT: GO WITH RISKS

No BLOCKER. All three changes do what is claimed for the planned flags. The new risks:
- the memory margin under the +2 GB rule shrinks: 0.74 fraction, a deliberately looser bound;
- the KV pool margin shrinks to about 8% with the host tier off;
- a latent crash if part-tokens is ever set at or above the largest prefill pass.

---

## Findings, most severe first

### D1. RISK, area 5 (memory rule): the margin under +2 GB is thinner with this delta plus these flags
- `bound_pass_memory` (`srt/layers/layernorm_sp.py:457-470`) sets the bound to
  `allocated + _unreleasable + 7,516,192,768`, with `_unreleasable` measured once (`:463-466`).
- That answers R2: trims no longer fire because of graph-pool free space. The flip side is that the pass may now grow
  reserved memory by the full 7.5 GB budget above its post-trim baseline. PL9p, which trimmed early and ratcheted,
  effectively held growth to about live peak (5-6.5 GB) + 0.94 GB. So worst-case growth is about 1 GB higher.
- Together with `mem-fraction-static` 0.74 instead of 0.725 (+0.015 x ~140 GB = about +2.1 GB of static use at peak),
  my estimate of build minus stock moves from about -3.6 GB (PL9p at 0.725) to about -0.5 to +0.5 GB, minus stock's own
  runtime growth.
  - The basis: startup free memory +10.4 GB vs stock at 0.73 (judge e9e77289), so about +9.0 GB at 0.74.
  - Runtime growth up to 7.5 GB, + about 0.5-1 GB between checkpoints, + about 0.5-1 GB outside the bound (the
    symmetric multimem buffer 536,870,912 B, the draft step after the pass).
- Still under +2 GB, but with only about 1.5-2.5 GB of margin.
- Replica rows (+3.4 GB) and the 3-part outboxes (+135 MB) are allocated at load, before KV sizing. They shrink the KV
  pool and do not raise the peak.
- Recommendation: predict the PL9q2 reading at 0.74 as PL9p's Nov 18 reading at 0.725 + about 2.1 GB, + up to about
  1 GB for the looser trims. Gate on that, using the 16- and 32-user readings.

### D2. RISK, area 2/5 (KV pool vs demand, with the host tier off)
Estimated from the coordinator's 3.03M tokens at 0.725 and 1.41 GB = 167K tokens:
- lending scratch -849,346,560 B: +100K tokens;
- replicas: 2 rows x 28,311,552 B x 60 NVFP4 MoE layers = 3,397,386,240 B: -402K tokens. Layers 0 and 61 are BF16
  experts per the model notes; if all 62 layers were NVFP4 this would be 3.51 GB;
- 3-part outboxes 1,476,919,296 vs 1,342,177,280 B: -16K tokens;
- fraction 0.725 to 0.74: +249K tokens.

Net about **2.96M tokens vs about 2.75M peak demand, a margin of about 8%**.

- With the tier off, an overflow is a full-prefix recompute instead of a host reload: a lower `cache_hit` and
  later-turn TTFT spikes at 32 users. It cannot affect correctness: eviction takes only unlocked nodes, and decode
  overflow retracts requests.
- The rig's no-tier pressure test was at 1.35x margin.

### D3. RISK (config trap, latent crash), area 3: halving creates a part that the transport may not have provisioned
- `pipeline_cuts` now cuts every pass of 4,096 rows or more that would have stayed one part
  (`layernorm_sp.py:246-259`).
- The outboxes are provisioned from `pipeline_outboxes(max_prefill)`, where `parts = ceil(max / part)` (`:262-266`).
- If `layernorm-sp-pipeline-part-tokens >= max(chunked-prefill-size, max-prefill-tokens)`, then `parts == 1`, but every
  SP pass of 4,096 rows or more now has two parts. Part 1 indexes `_sent[1]` / `_outboxes[r][1]` and raises
  IndexError on every rank, a crash at the first such pass. Examples: 16384 with chunk 16384, or 32768 with chunk 32768.
- **Not reachable with the planned flags:** 10928 vs 32768 gives 3 parts provisioned and at most 3 used. Nor with
  PL9p-era 16384 vs 32768 (2 parts).
- Never submit PL9q2 with part-tokens >= the chunk size. The cheap code fix is `max(2, ...)` in `pipeline_outboxes`.

### D4. RISK (low, TTFT outlier), area 3: replica fill runs on the host inside the first lending pass
- `muse_spark.py:1169-1174` runs, per MoE layer: `source.cpu()` (a host sync), `plan_replicas` on CPU, and two
  28.3 MB IPC row copies.
- I timed `plan_replicas` on CPU with skewed synthetic routing (8,192 x 8 ids, 8 ranks, 2 rows): 16-26 ms per layer,
  so about 1-1.5 s over 60 layers, once per process. The output is deterministic and identical on re-run.
- All ranks do this in parallel inside the first timed request, the 1-user rung's first turn. Expect one first-turn TTFT
  about 1-1.5 s longer. That should not move a p90 over about 52 requests per rung; it cannot be verified statically.

### D5. NOTE: perf, not rules. Every SP pass is now pipelined.
Passes between 4,096 rows and part + 4,096 rows used to run whole. Now they run as halves:
- later-turn batches of about 6K rows;
- the first-turn tail, 74,160 - 65,536 = 8,624 rows, giving halves of 4,312.

Halves of these sizes fall below the 5,120-row lending floor, so those passes stop lending. They also pay the
per-part host costs that the notes said can make 8K halves host-bound. Measure it; there is no rules impact.

---

## 1. Lending scratch (2 weight rows, 32 scales): claim verified
- **Allocation:** `muse_spark_expert_lending.py:135-148` allocates `w13/w2` of `[2, ...]` and `w13_scale/w2_scale` of
  `[32]`. That saves 30 x 28,311,552 = 849,346,560 B. Writes into the scratch:
  - `_pull` writes only slots `0..len(borrowed)-1`, at most 2, because `plan_loans` caps
    `hosts[b] < _MAX_BORROWED_PER_RANK`;
  - `prepare` writes `w13[0,0,0]` (row 0 exists).
- **Device reads** (all reads of `p.w1` / `p.w2` / `p.gs1` / `p.gs2` / the tensor maps; `nvfp4_experts.cuh` line
  numbers are PL9q2's):
  - Weights, read only for scheduled units of experts with routes:
    - `:548`, build_order early A unit: `S.order[a0/NMT]` is an active expert;
    - `:825-826`, producer emit for `d.e` from `get_item` / `a_item` (active order entries, including the dynamic pool);
    - `:855`, the W-path TMA map at row `bank_row(e)*NMT + mt`;
    - `:1884, :1900`, the first two units from `get_item`;
    - `:2017, :2024, :2156`, the rows8 early prefetch: `e = __fns(lm, ...)`, where `lm` is the mask of routed slots.
  - There is no L2 prefetch of weights (the only `prefetch_l2` is of `x`).
  - The borrowed call's ids are 0/1 or -1 (`expert_lending.cuh` pack), and `local_start=0`. With
    `replica_table=None` (the empty table) the moves are none and `amap` is the identity. So every weight read is row
    0 or 1.
  - Scales: `:2133-2134` read `gs1/gs2[bank_row(e)]` for all 32 slots, and `bank_row(e) = e < 32 <= scale_rows`.
  - `prev_routes`, `inter`, `zbuf` and the tiles are per-device scratch indexed by rows or pairs, not by bank row.
  - The route-row build (borrowed calls over 1,024 slots) has `bank_row = e`, and counts only for slots 0..1.
  - The tensor maps use `rows * NMT` (`nvfp4_experts_launch.cuh:62-70`); the boxes for rows 0..1 are in range.
- **Host check:** `nvfp4_experts_launch.cuh:42-47`.
  - Regular bank: 32/32 passes.
  - Replica bank: 34 rows, 34 scales (`muse_spark_nvfp4_moe.py:161-174`); 34 <= 36 passes.
  - Borrowed bank: 2/32 passes.
  - NOTE: the check cannot enforce "routes only to rows < bank rows". If a future caller routed a slot >= rows, the
    A path's raw `cp.async.bulk` (no bounds check) would read past the allocation. That is not reachable now.

## 2. Memory bound with `_unreleasable`
- **Per rank:** `_unreleasable` is measured per rank and drives only local trims. There is no collective in
  `trim_cache`. The first-pass `synchronize()` / `empty_cache()` runs before any exchange of the pass, on every rank.
  The no-deadlock argument of the main audit (note 2) still holds.
- **When it is first measured:** at the first eager SP pass, at least 4,096 rows and not capturing
  (`muse_spark.py`, `bound_pass_memory()` call). Start-up never runs one: graph buckets are at most 2,048 rows, the
  warm-up request and autotune extends are small, and the load-time exchanges do not call forward. So graphs always
  exist when it is measured. If an SP pass ever ran before capture, the bound would only be tighter (safe direction).
- **How loose it can get:** it is the graph-pool free space (about 4.2 GB at judge settings) plus fragmentation in
  partly-live segments at the first SP pass. The graph-pool part is permanent and correct. The fragmentation part,
  realistically at most about 1 GB, could become permanent looseness if those segments later empty. The worst case for
  the rule is that much extra growth on top of D1.
- **Phantom reservations:** the graph-pool borrow MemPool's pre-carve (about 750 MiB, judge log) is released by the
  measurement's `empty_cache`. When it is re-carved later it counts as reserved, which makes the bound about 0.75 GB
  tighter, not looser.
- **Lifetime:** `_unreleasable` is kept for the process lifetime and never re-measured. Fine, since the graphs are
  never re-captured.

## 3. Halves (`pipeline_cuts`)
- **Cut placement:** `cuts = [ceil_align(n // 2, tp)]` for 4,096 <= n < part + 4,096. The cut is a multiple of 8, so
  every non-last part is shard-aligned. The second half is n - cut, between n/2 - 7 and n/2: at least 2,041 rows, so at
  least 256 rows per rank, padded by `sp_entry_scatter`. With the planned flags:

  | Pass rows | Cuts | Parts |
  |---|---|---|
  | 4,096-15,023 | halves (at most 7,512 + 7,511) | 2 |
  | 15,024-25,951 | [10928] | 2 (second part at most 15,023) |
  | 25,952-32,768 | [10928, 21856] | 3 |

  All of these fit `pipeline_outboxes(32768)`: 3 parts, part rows 15,024, capacity 2 x 15,024 x 8,192 = 246,153,216 B.
  The largest o_proj partial, 15,024 x 8,192 x 2, equals the capacity exactly. Taps are at most 153.8 MB.
- **Consumers of the cuts:**
  - `pipelines_pass`, `_split_pass` and `split_extend_batch` take arbitrary cuts already; PL9p's 16,384 cuts landed
    anywhere.
    - A cut inside a sequence becomes two chunks of it.
    - A cut exactly at a boundary: the sequence lists use `starts[i] < end and starts[i+1] > start`, so nothing is
      duplicated or dropped.
    - Batches of several short sequences work.
    - Only the last part is padded (`_forward_pipelined` `padded_rows`).
  - Attention: the halves use the same `keep_order` layer checkpoint and the shared KV cache as before. The second half
    attends to the first half's keys of the same layer.
  - Lending is decided per layer per part from the part's rows (`_sp_pass_lends(part_rows x tp)`). Nothing assumes a
    per-pass decision.
  - The taps and hidden gathers are the same as for parts.
  - The expert kernel uses the route-row build (more than 1,024 rows per part).
  - The SP minimum of 4,096 rows is checked on the whole pass, and nothing else needs at least 4,096 rows per part.
- **Lossless:** two halves compute what two chunked-prefill chunks split at the cut would. Attention reads every key
  from the FP8 paged cache in both cases. The only differences are M-dependent GEMM / attention summation order, the
  same class as stock's own chunking. The boundaries differ from stock's 16,384 chunks, which is a scheduling choice.

## 4. Replica path (`--layernorm-sp-expert-replicas=2`)
- **Lossless:**
  - A moved route is computed once. Owner and host derive the same moves from the same inputs: the call's routed-expert
    sets from replicated ids, identical in decode, verify and prefill graphs of 1,024 tokens or fewer, plus the same
    table.
  - The owner masks its slot (`lent`); the host aliases an idle slot to the replica row (`nvfp4_experts.cuh:303-308`).
  - An idle slot always exists. I checked: a move needs `counts[host] + 1 < counts[owner] <= 32`, which forces at least
    2 idle slots, so `__ffs(...) - 1` is never -1.
  - The rows are byte copies of the owner's packed table (`muse_spark_expert_replicas.py` `fill`). The scales are the
    owner's fp32 kernel scales, round-tripped through Python float exactly. So a moved route uses bit-equal weights.
  - Unlike lending, the moved route joins the host's fp32 combine and is rounded once. Only the grouping of the
    cross-rank sum changes.
  - Calls over 1,024 tokens (route-row builds: all SP prefill passes and their parts, including halves of at least
    2,041 rows) use no replicas.
- **Rank agreement on the table:**
  - `plan_replicas` uses integer numpy ops and float64 matmuls of integer values below 2^53, so it is exact under any
    summation order. `lexsort` is deterministic.
  - The input is the gathered `topk_ids` of the part (`muse_spark.py:1169-1174`), identical on every rank.
  - The "first lending pass" per layer is the same batch on every rank: deterministic scheduling with identical
    batches.
  - There is no mid-forward abort; an exception crashes the process.
  - The table is written after the row copies on the same stream (`muse_spark_expert_replicas.py:221`). CUDA graphs
    read the table and rows by pointer at replay. Before the fill the count is 0, so no moves happen.
- **State kept between calls:** the table and rows come from the first lending pass's routing and are used for the
  process lifetime. That makes later requests' rounding grouping depend on an earlier request. This is the same class
  as stock EPLB placement, and it changes no values beyond reduction grouping. A reviewer might note it; it is not
  workload special-casing.
- **Memory:** 2 x 28,311,552 x 60 = 3,397,386,240 B per rank, allocated at weight processing before KV sizing. It is
  KV pool, not peak; see D2.
- **Hang risks:** none new. The fill has no collectives; peer IPC mappings were set up at load. Moves are decided in
  the kernel with warp ops and a bounded loop.

## 5. Three staggered parts (`part-tokens=10928`)
- `Pipeline` with `count = 3` starts with `_admitted = 1`. Part 0 admits one more part each time it resumes, so the
  turn order is 0, then 0-1, then 0-1-2 round robin. That order is deterministic, so the exchange order is identical
  on every rank.
- `keep_order` holds a later part until every earlier running part has reached the layer. Finished parts are excluded,
  so it terminates.
- Per-part `_sent` counters and outboxes are provisioned for 3 parts.
- Lossless and memory: as for two parts. The notes say "memory as today". The rig ran 3-part bit-identity pairs (pl31,
  PL10a pairs).
- Rules: no special-casing; 10,928 is a multiple of 8, as the hook requires (`layernorm_sp_hook.py`).

## Not verifiable by reading
- The actual judge memory reading at 0.74 with the looser bound.
- Whether 32 users overflow a pool of about 2.96M tokens.
- Host-side cost of three parts and halves on the judge.
- SASS equality. I verified device *source* identity; the coordinator reports matching SASS.
