# PL9q11d: build and validation report (builder 1, Nov 18; saved by the main thread at 16:40 UTC)

All the numbers are also in `rig/logs/chain-pl.status` (pl90-pl99d).

**Summary.** The final patch is **PL9q11d**: `patch-PL9q11d.diff`, 399,796 B, sha256
`a31dce968a5ee78921c90c94a8fd43eb0631d247a0ecb34810e4d4a63bec6a01`, tree `snap-PL9q11d`. The by-expert path is faster
than the fused path at every size tested, but it is not bit-identical to it on real routing: 2-20 ppm of output
elements differ. That is the same property PL9q9 already has at 8,192+ rows. On the judge's kernel path the pass peak
drops by about 3.0-3.3 GiB (layout D) and 3.7-4.0 GiB (two parts). The short soak on the final tree passes.

## 1. What was built

PL9q11d = PL9q9 plus:

- **6b**, with the 6b fix and the audit's L5: the pass-through in `project_target_hidden` only fires after
  `shard_projection()` sets `_shard_projects`.
- **Change 2**: `_SP_SORTED_BF16_MIN_TOKENS` 8192 -> 4096.
- **Pass bound**: `_PASS_BYTES_PER_ROW` 224 -> 160 KiB a row; comment: "a three-part pass takes up to 113 KB a row".
- **Gather cap**: the drafter's fc gatherer is capped at 8,192 rows (buffer 768 -> 128 MiB), with the L6 comment.
- **Prose**: 67 blocks condensed, AST- and token-checked.

It is 31 files and applies to 297e54fd. Rebuild with `research/b98/build_q11.sh` (command in the FINAL line of the
status file).

The identity proofs chain PL9q9 -> PL9q11 -> q11c -> q11d, all pass, and the negative controls fail as they must. No
kernel source changed after 4af32372. The wgmma hazard check on every build the tree loads is clean: 0 violations,
including the new verify_attention build.

## 2. Bench (single process, judge shapes)

| | 4,096 rows | 6,144 rows | 8,192 rows |
|---|---|---|---|
| Time vs fused | x0.88-0.98 | x0.78-0.86 | x0.74-0.75 |
| Peak memory vs fused | x0.39-0.49 | x0.33 | x0.29 |

The threshold of 4,096 holds; there is no size where by-expert is slower.

**Exactness:**

- Uniform routing: 36 of 36 comparisons bit-identical.
- Recorded routing: 2-20 ppm of elements differ. That is 11-20 ppm at 4,096 rows and 2-5 ppm at 8,192 rows (PL9q9's
  own regime), all finite.
- The rounded "1.0000 equal share" in the bench output hides these differences; the exact counts are in
  `rig/logs/bf16-q11-tree-exact.out`.

## 3. Pair (pl93s)

Setup: `-e64b2`, TP4, pull, 12,288-row passes, same drafter in both trees.

- **Lending was off** (that model refuses it). pl93 and pl93r on `-e128b2` failed because PL9q9 ran the card out of
  memory, not because the trees differ.
- **Target KV**: 0 differing rows in all 750 writes.
- **Draft pool**: 60 differing rows. All of them are in the 4,100-row and 6,000-row passes, where PL9q11 took the new
  by-expert path. They span all 5 draft layers. Max |diff| is 1.5e-5, at most about 2 bf16 ulps of the row's largest
  element.
- **Answers and drafts**: identical (96 of 96 steps). This dummy model's logits are flat, so that part is weak
  evidence.

## 4. Soaks

- **PL9q11c**: 30 of 30 rounds; 0 hangs, exceptions, OOMs or tracebacks; memory did not grow.
- **PL9q11d**: 15 of 15 rounds; 0 tracebacks; 40 trims; 20,228 -> 20,346 MiB per rank, inside the 0.3 GiB line.
- **Cold start (q11c)**: ready after 225 s. Kernels were still compiled during and after the first request, but this
  run used PGM=640, so passes the judge captures in graphs ran eager here. A cold start at PGM=2048 for PL9q11 was not
  run (the main thread's cold9 / cold9b on snap-PL9q9 and the cache-list comparison cover the question; log 15:03).

## 5. Memory (kernel path, model `-e128h64bl`, quarter scale, 6 seed x rank runs)

| Layout | PL9q9 @224 KiB, ladder peak | PL9q11c @160 KiB, ladder peak | Paired delta |
|---|---|---|---|
| D (49,152-row passes) | +9.07..+9.33 GiB, 0 trims | +6.07 GiB, 0 trims | -3.00..-3.26 GiB (fresh 32 users: -3.00) |
| Two parts (32,768-row passes) | +8.44..+8.62 GiB, up to 7 trims | +4.44..+4.66 GiB, up to 2 trims | -3.96..-4.00 GiB |

- **Why 160 KiB:** it is the lowest bound with at most 3 trims per ladder in both layouts. At 144 KiB the two-part
  ladder trims 9-10 times; at 128 KiB, 356-613.
- **No Marlin scratch:** the traces contain no Marlin-sized blocks.
- **Two-part caveat:** the two-part rows reuse the three-part recordings rescaled. The real two-part recording
  (pl98q) writes its lines to `research/b98/replays-2pq.txt` and the status file.

**Static memory:**

- The whole drafter fc costs +480 MiB per rank on the rig (measured), about +0.59 GB at TP8 (computed).
- The gather buffer is still built, but at 128 MiB instead of 768 MiB: -0.625 GiB.
- Net judge reading for D is about -3.1..-3.4 GiB before the main thread's 0.5 GiB safety margin.

**Superseded numbers:** the earlier `-e64b2` replays (`research/b98/replays-D.txt`) ran the stock Marlin path the judge
never uses; that file's header now says so.

## 6. Not tested

- Multimem on real hardware: the rig shim skips the build, and the "multimem all-gather disabled" line appears only in
  logs from Nov 15-16.
- A per-rank allocation failure mid-serve, which can hang the gatherer's build. At 128 MiB this is unlikely, but
  nothing here rules it out.
- Eight ranks with lending and three parts.
- The pl69-style pair (lending + 6b on real-like weights) on the final tree; it was only run on wt-pl9v. (Builder 2's
  pl96 pair of PL9q11d against PL9q12a ran with lending + pull on real-like weights: equal.)
- A cold start at PGM=2048 for PL9q11.

## 7. Nov 20 flags

`patch-PL9q11d.diff` with the Nov 19 flag set: `swa-full-tokens-ratio=0.15`, `no enable-hierarchical-cache`,
`enable-layernorm-sp`, `cuda-graph-max-bs-prefill=2048`, `mem-fraction-static=0.725` (+0.004 for the whole fc),
`min-free-slots-delay=12`, `layernorm-sp-lend-experts`, `layernorm-sp-pipeline-pull`,
`layernorm-sp-pipeline-part-tokens=16384`, `chunked-prefill-size=49152` and `max-prefill-tokens=49152` for D (32768 for
two parts), plus `layernorm-sp-expert-replicas=R`, with R set by the memory rule.

**Verdict:** PL9q11d is exact apart from the same ppm-level rounding PL9q9 already has, runs clean, and frees about
3 GiB of pass peak on the judge's kernel path at no more trims. Most of that is 6b, which the earlier Marlin-path
replays had hidden.

## Addendum (b98, 16:58 UTC)
- **PL9q11e** = PL9q11d + audit N1: the `--layernorm-sp-lend-experts` help text (`srt/arg_groups/fields/parallel.py`)
  now says "From 4,096 tokens" (was 8,192; same length). `patch-PL9q11e.diff` 399,796 B, sha256
  `0aaa2c1b3e33db2ae544e36a7f80e3ad58269852bb5dc529c28e8ac57735460a`, snapshot `snap-PL9q11e`; identity against
  `snap-PL9q11d`: only that string differs (`research/b98/identity-PL9q11e.txt`). A grep of every added line for
  8,192 / 8192 found no other statement of the old BF16 threshold. No GPU run (help string only). `patch-PL9q11d.diff`
  is kept as is.
- **Two-part recording (pl98q)**: not run yet; it is queued in the GPU slot (`research/b98/queue/queue_pl98q.sh`) and
  writes its result itself: status lines `pl97r-5` / `pl97r-6` in `rig/logs/chain-pl.status` and the replay table in
  `research/b98/replays-2pq.txt` (summarise with `python3 research/b98/bound_summary.py 32768 research/b98/replays-2pq.txt`).
  Until then the two-part numbers above rest on the three-part recordings rescaled to 32,768-row passes.
