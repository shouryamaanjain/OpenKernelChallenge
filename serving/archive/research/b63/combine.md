# Batch 63 job 1: where the new build's 2-3% goes, and what bounds the combine

**Labels:** M = from your logs; V = read in wt-j; E = estimate.

## (a) Attribution (M, `rig/logs/phase-times.out`; one-launch calls, both builds at 8,192 rows per launch)

| | 8K tokens (40 calls, 6,514 rows): old -> new | 16K tokens (2 calls, 7,370 rows): old -> new |
|---|---|---|
| wall | 1,484.7 -> 1,519.1 (**+34.4 us, +2.3%**) | 1,745.3 -> 1,778.8 (**+33.5 us, +1.9%**) |
| schedule (to the end of warp 0's schedule) | 13.8 -> 7.2 (**-6.6**: no id fill / list build) | 14.5 -> 7.7 (-6.8) |
| consumer loop | 1,278.6 -> 1,298.9 (**+20.3, +1.6%**) | 1,454.3 -> 1,469.9 (+15.6, +1.1%) |
| combine | 86.3 -> 94.8 (**+8.5, +10%**) | 132.4 -> 155.3 (**+22.9, +17%**) |
| rest (wall minus phases: layout, empty launches, exit) | +12.2 | +1.8 |

CTA 66 agrees with CTA 0 to within 1-2 us.

**So the penalty has three parts:**
- **The consumer loop, +1.1..1.6%:** the larger part at 8K.
- **The combine, +10..17% of itself:** the larger part at 16K, where 63% of the tokens are route-less.
- **About 12 us outside the phases at 8K:** the layout is +4 us (50 vs 46). The other about 8 us, over 8 empty launches,
  fits an empty launch costing about 1 us more on the GPU in the new build. That agrees with your 17 against 10 us; see
  the check below.
- The schedule got 7 us faster.

### The combine part (+8.5 / +22.9 us)

**What is different (V, K:1650-1805):**
- V4's combine read a token's z rows as one contiguous run (`row0 + r`), its weights as one contiguous `topw` run, and
  its row list as one int.
- The new one reads the row list as 8 ints (one per lane), the weights per route (scattered), and the z rows at
  expert-grouped positions.
- The per-token chain is the same: row list two tokens ahead, z one token ahead, poll, cross-warp barrier, write.

**Cost (E):** about +0.14 us per token at 8K and +0.18 at 16K. That is the size of a DRAM row miss or a TLB step per
token:
- V4's rows came in increasing address order as the combine walked tokens t, t + 132, ...;
- the new rows jump across the expert-grouped buffer (up to 168 MB per copy, against 67 MB).

**Check:** `ncu` on one 8K one-launch call, both builds, combine-only (or phase stamps plus `dram__bytes` /
`lts__t_sector_hit_rate`). (b) below removes this part anyway.

### The consumer-loop part (+16..20 us), candidates ranked

1. **Code generation of the hot loops.**
   - `list_pair` became an identity, and `route_z`, the record branch and new `Params` fields changed the kernel.
   - Register allocation and scheduling of `load_b` / epilogue / `pack_item` can move ±1-2% (E).
   - **Check (1 min):** `cuobjdump --dump-resource-usage` (registers, local memory, stack) of both route-row JIT `.so`
     files. Then `cuobjdump -sass` instruction counts of `load_b`, `epilogue_*` and `pack_item`.
2. **Expert-grouped rows concentrate traffic.** An A expert's 1-8 inter / z rows are now one contiguous 8-64 KB block.
   - Up to 512 W13 units (on up to 132 CTAs) write 16 B partial sectors into it.
   - 256 W2 units read it whole.
   - In V4 the same rows were spread over the 64 MB copy. Same bytes, fewer L2 slices / DRAM banks (E).
   - **Check:** `ncu` metrics `lts__t_sectors_op_write`, `lts__d_sectors_fill`, and the L2 slice imbalance of the consumer
     phase, both builds. Or a debug layout that spaces expert ranges 64 KB apart: a few lines in `route_experts_kernel`
     (`expert_first` += e·8) plus the scratch rows.
3. **The helper's prev-route record** now reads row ids from global memory: about 50 loads per CTA. Under 1 us.
4. **The restore:** same rows, same strided pattern in both builds, so nothing.

**Rule for deciding:** if (1) shows a register or spill change, fix that first (`__noinline__` boundaries or
`launch_bounds`). Otherwise the ncu comparison of (2).

**Empty launches, GPU side:** `nsys` on a 16K call in both builds shows the empty `moe_kernel` durations directly. That
settles the about 1 us difference and Batch 62's c.

## (b) What bounds the combine, and what to change

**Structure (V, route rows):**
- Tokens t = tok0 + blockIdx + j·G, i.e. 62 per CTA at 8K and 124 at 16K.
- Per token: wait for this token's z (staged one iteration earlier), poll for sentinels, each warp's sum of squares
  over its 512 features, `bar.sync 1` across the 8 consumer warps, per-route coefficients, the weighted sum, and an
  8 KB store.
- Two staging buffers of 64 KB each (8 warps × 8 routes × 1 KB), in the idle ring.

**Bound (E).** The combine is latency-bound at about 2-2.5× its bandwidth floor:
- **Floor = z reads + out writes at HBM speed** over all CTAs:
  - 8K tokens / 6.5K rows: (53 + 67) MB / 3.35 TB/s ≈ 36 us, against 86-95 measured;
  - 16K / 7.4K rows: (60 + 134) MB, about 58 us, against 132-155;
  - 16K / 16.4K rows (a balanced lending rank): (134 + 134) MB, about 80 us, against an estimated 140-160.
- **Per token about 1.0-1.4 us:** one token of z in flight, plus the cross-warp barrier, plus the poll. The dependent
  chain per iteration is longer than one DRAM round trip, and only one token's loads overlap it.
- **Route-less tokens** (63% of tokens at 16K / 7.4K rows; about 41% at 8K / 6.5K; about 23% at 16K / 16.4K) pay the
  full iteration, barrier included, to store 8 KB of zeros.

**Changes, ranked by gain / risk:**

| # | Change | Saved per launch: 16K / 16.4K rows; 16K / 7.4K; 8K / 6.5K | Risk | Smem / code |
|---|---|---|---|---|
| 1 | **Route-less fast path.** The row list (prefetched two ahead) gives `okm` = 0 before staging. Such a token writes its zeros straight away (each warp its 1 KB) and skips staging, wait, poll, barrier and coefficients. The pipeline then carries only routed tokens: the next-token pointer advances to the next routed token. `okm` comes from a ballot of the same list in every warp, so all 8 warps skip the barrier together. | about -25 / -70 / -23 us (E: 0.8-0.9 us per route-less token) | low: warp-uniform branch; cp.async groups need an explicit empty commit, or a restructured wait | 0 B smem, about +200 B code |
| 2 | **Warp per token, no barrier.** Each consumer warp owns whole tokens (8 in flight per CTA instead of 1). A lane computes the same 16-feature partials for each of the 8 feature blocks, xor-reduces each block exactly as now, and adds the 8 block sums in the same w order as `S.cred`. **The arithmetic is the same, so outputs stay bit-identical.** The z slices come straight from L2 / DRAM into registers (256 B per lane per route), with a second pass for the weighted sum (L1 / L2 hits); no staging. | toward the floor: about -60..-80 / -80..-95 / -50 us (includes #1's effect) | moderate: a rewrite of `combine()` (about 100 lines); bit-identity testable against the current build | frees the 128 KB staging (unused afterwards); about +300 B code |
| 3 | **Deeper pipeline in today's structure.** Route-sized staging (a ring of 16 route slots of 1 KB per warp, 128 KB): 2-3 tokens of z in flight | about -40 / -50 / -25 us | moderate: variable-size ring plus group accounting; keeps the barrier | 0 extra (same 128 KB); about +500 B |
| 4 | **Zero route-less rows from the layout side** (a block-cooperative store in `route_rows_kernel`) | serial before launch 0: +10..25 us of stores for 23-63% of 8 KB rows; saves #1's amount in the combine | low | net worse than #1 |

**Recommendation: #1 now (small, safe), #2 as the follow-up.**
- #2 also recovers the combine part of the new build's penalty (row lists / scattered rows stop mattering when 8 tokens
  are in flight per CTA).
- **Expected:** #1 + #2 bring the combine from about 150 to about 80 us at 16K / 16.4K rows (-2% of a 3.5 ms launch), and
  from 95 to about 45 us at 8K one-launch calls (-3%).
- **End to end (E):** expert-stage share 42% of a 16K-chunk layer, so about -0.8..-1.3% chunk time, about +0.6..+1.0%
  at 32 users.
