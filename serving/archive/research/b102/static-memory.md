# b102: static GPU memory of the Nov 19 candidate against stock, and what can be reclaimed

Candidate: `snap-PL9q9` (patch-PL9q9.diff cc88331d) with the flags (layout D: 49,152-row passes as
three 16,384-row parts, lending, pull transport, no replica rows, `cuda-graph-max-bs-prefill=2048`, no host tier,
mem-fraction 0.725). Per rank (one H200), judge shapes. GiB = 2^30 B; sglang's and the judge's "GB" labels are GiB.
Scripts: `research/b102/sizes.py` (exact byte counts), `research/b102/pool_fit.py` (cross-check against judge runs).
Analysis only (code reading + saved judge JSON / startup logs); nothing was run on a GPU.

## 0. How a byte becomes reading

- Our flags turn stock's post-capture KV sizing OFF: it needs the largest captured prefill graph to cover the chunk
  (`sglang/.../arg_groups/overrides.py:1846-1853`; 49,152 > 2,048). So the pool is sized BEFORE graph capture:
  pool = free after all loads - pre_load x (1 - fraction) - 0.10 (`mem_cache/kv_cache_configurator.py:2990-3038`).
  Stock sizes its pool after capture, so its 15.79 GiB of prefill graphs sit inside its 0.85.
- Hence, at a fixed pool: a byte allocated before the pool (pre-baseline, load, drafter load) costs 1 byte of
  reading once the fraction is raised to give the pool back; a byte allocated after the pool (graphs, lazy buffers)
  adds 1 byte of reading directly. Same currency. Fraction step per GiB: 1 / 137.30 = 0.00728.
- KV: 8,421 B per token per rank in every build (target 5,862 = 16 full layers x 4,096 B + 46 SWA layers x 256 B x
  0.15; drafter 2,558). 1 GiB = 127,500 tokens.
- One replica row = 60 NVFP4 layers x 28,311,552 B = 1,698,693,120 B = **1.582 GiB (1.70 GB)** = 201,900 tokens.

## 1. Inventory: what the candidate holds that stock does not

| # | Item | Bytes per rank (formula) | Sized at | Scales with | Allocator | Needed when |
|---|---|---|---|---|---|---|
| A1 | Eager module loading (`CUDA_MODULE_LOADING=EAGER` under SP) | 0.66-0.69 GiB before the memory baseline + ~1.2 GiB after the pool (D3); rig A/B: +2,182 MiB per rank process | `srt/entrypoints/engine.py:1922-1925` | libraries / modules loaded | driver (outside torch) | always (guard against the lazy-load deadlock class) |
| B1 | Pull outboxes | 2,013,265,920 = 3 parts x 2 slots x (2 B x 20,480 rows x 8,192) | `layernorm_sp_pipeline.py:154, 172-175`; capacity `models/muse_spark.py:2140-2150`; parts / rows `layernorm_sp.py:225-228, 242-246` (`_MIN_PART_TOKENS` 4,096 at :178) | max(chunked-prefill-size, max-prefill-tokens), part-tokens, hidden | torch (`torch.zeros`), CUDA-IPC exported | pipelined prefill passes only |
| B2 | Expert-kernel scratch | 1,056,256,132 = inter + zbuf 2 x 320 MiB (2 copies x 20,481 rows x 4,096 x 2 B) + token / inter tiles 2 x 183.6 MiB ((20,480 + 3,024 pad) x 8,192 B) | `kernels/ops/moe/muse_spark_nvfp4_experts.py:34-52, 86-110`; called `muse_spark_nvfp4_moe.py:183` | `_MAX_ROWS_PER_LAUNCH` = 20,480 (constant) | torch | always (decode uses <= 8,192 rows of each copy; route-row prefill launches the rest) |
| B3 | Lending scratch | 56,623,360 = 2 rows x 28,311,552 (+ 2 x 32 fp32 scales) | `muse_spark_expert_lending.py:132-143`; `MAX_BORROWED_EXPERTS = 2` at `kernels/ops/moe/muse_spark_expert_lending.py:20` | constant | torch | lending passes |
| B4 | Peers' expert tables, scale tables | ~0 local (CUDA-IPC views; 2 x 256 fp32 per layer) | `muse_spark_expert_lending.py:183-236` | - | mapping | lending passes |
| B5 | NCCL connections opened at load + modules loaded inside load under eager loading | ~0.87 GiB unitemised residual of the judged "weight" (0.71 arrived with V9, 0.10 with PL9q1) | `layernorm_sp.py:499-517`, called `muse_spark.py:2136` | - | outside torch | always. Stock opens its NCCL connections at its first large all-reduce (inside its capture): the NCCL part is a shift, not extra |
| B6 | Packed expert tables | 905,969,664 per NVFP4 layer = exactly Marlin's codes + scales; native tensors deleted (`muse_spark_nvfp4_moe.py:182`), Marlin repack skipped (:189-192) | `kernels/ops/moe/muse_spark_nvfp4_experts.py:225-265` | - | torch | **Delta 0: no duplicate copy** (Marlin's 528 B workspace per layer also gone) |
| B7 | Load-time transients | timed exchange 3,019,898,880 (payload + 8 x received; `layernorm_sp.py:209-220`, released :271-272); warm-up 32 + 256 MiB (:509-515) | load | outbox capacity | torch, freed + `empty_cache` | **0 lasting** |
| B8 | Small items | verify-attention workspace 4.6 MB (`muse_spark_verify_attention.py:190-198`); post-norm fp32 copies 16 KiB x 60; replica table | load | - | torch | < 10 MB total |
| C | Drafter's split fc | **-0.547 GiB** against stock's replicated fc (5 x 8,192 x 8,192 bf16, now 1/8 per rank) | `models/dflash.py:777-791` | - | torch | always (in our favour) |
| D1 | Prefill CUDA graphs | 3.22 GiB (2.52 on some nodes, same flags), incl. a 0.82 GiB pre-carve (`model_executor/runner_utils/pool.py:127-161`, Muse env default) | capture | cap 2,048 rows, 42 shapes, 2,646 graph execs | torch graph pool | small prefills (<= 2,048 rows) |
| D2 | Verify / draft-decode graphs | +0.08 / +0.07 GiB vs stock (0.33 / 0.146 vs 0.254 / 0.08) | capture | - | graph pool | decode |
| D3 | Non-graph memory taken after the pool | 2.29-2.30 GiB in every build since V9 against 0.97-1.13 before: **+1.2 GiB** (A1's post-pool part + V9's pre-capture warm-ups); the 0.74 GiB after draft capture is in every build (not ours) | `prepare_before_cuda_graph_capture` `muse_spark.py:2100-2133` + eager loads | - | mostly outside torch | always |
| E1 | Drafter fc multimem gather buffer | 805,306,368 = 49,152 x 8,192 x 2 B | built lazily at the first eager prefill above 2,048 rows (`dflash.py:793-794` -> stock `triton_symm_mem_ag.py:427-444` size, :334-336 alloc, :523-556 lazy build) | max(chunked-prefill-size, max-prefill-tokens) | torch symmetric memory (outside the caching allocator) | eager prefill projections only: captured graphs hold the NCCL fallback (`_build` refuses under capture) |
| F | Replica bank (off here) | 1,698,693,120 per row; no duplicate (the packed tensor carries the spare rows: `muse_spark_nvfp4_moe.py:156-169`, `muse_spark_expert_replicas.py:44-58`) | load | `layernorm-sp-expert-replicas` | torch | decode (<= 1,024-token calls) |

Not allocated under these flags: CUTLASS SP collective-GEMM workspace (`fused_collectives=False`, `muse_spark.py:1527-1534`);
route tables (2.3 MB per 16K call, per call); stock's logits multimem gatherer is the same in both (`include_prefill=False`,
`layers/logits_processor.py:517-523`).

**Totals (candidate, predicted):** "weight" bucket 73.63 GiB = stock 69.85 + 3.78 (B1 1.875 + B2 0.984 + B3 0.053 +
B5 ~0.87). Everything ours that is static, net of the split fc: 0.69 (A1) + 3.78 + 1.2 (D3) + 0.75 (E1) - 0.55 (C)
= **~5.9 GiB**, of which ~0.5-0.7 GiB is NCCL that stock also pays. The 3.15 GiB estimate covered only the weight
bucket of the Nov 18 tree.

### Cross-check against the judge

Weight bucket steps (judge JSON `memory_usage.weight`, stock 69.85):

| Build (job) | weight | step | explained by code | residual |
|---|---|---|---|---|
| E, J (SP, Marlin) | 69.879 | +0.029 | - | 0.03 |
| M (724b81b5), R | 70.297 | +0.418 | expert scratch at 8,192 rows: 0.398 | 0.02 |
| S2 (b1e617ef) | 71.145 | +0.848 | lending scratch as a 32-row table: 0.844 | 0.00 |
| V9 (c9a1ca70, aa2ca788) | 72.443 | +1.298 | scratch 8,192 -> 20,480 rows: 0.586 | **0.71** (warm-ups / eager) |
| PL5 (20b00bdf, e9e77289) | 72.941 | +0.498 | outboxes 2 x 2 x 128 MiB: 0.500 | 0.00 |
| PL9q1 (04114142 ...) | 73.004 | +0.063 | outboxes -> 2 x 2 x 320 MiB: +0.750; lending 32 -> 2 rows: -0.791 | 0.10 |
| candidate | 73.63 (pred.) | +0.625 | third part's outboxes | - |

Pool fit (`pool_fit.py`): X = pre_load x fraction - weight - 0.10 - (target + draft KV) = memory loaded before the
pool outside the weight bucket. X = 2.04-2.14 GiB for M, S2, V9, PL5, PL9q1, U (E: 2.60, replicated fc). Constant X
means the weight bucket holds every patch-specific load-time item. KV per token 8,421 B in all nine builds.
Candidate: pool at 0.725 = 137.30 x 0.725 - 73.63 - 2.05 - 0.10 = 23.76 GiB = ~3.03M tokens (Nov 18: 3,021,734).

The baseline before load ("Load weight begin", min over ranks): 137.96 GiB in S2, U, R, M (no eager loading),
137.27-137.30 in V9, PL5, PL9q1 (eager loading). U (Nov 16) still had 137.96, so the drop is the eager line.

The logs cannot: split B5 between NCCL buffers and eager-loaded modules; separate A1's post-pool share from V9's
warm-ups (V8 alone was never judged); see E1 (built after startup: no startup number holds it); give the
prefill-graph cost per row for our tree (only cap 2,048 was ever judged with it); show the drafter's own
"Load weight end" or the lines between pool and capture (the judge's excerpt elides the middle).
Measurement that splits A1 / B5 / D3: one single-process TP1 server on the H100 (no rank sharing, no NCCL) with and
without `CUDA_MODULE_LOADING=EAGER`, comparing "Load weight begin", "Load weight end ... mem usage" and the
"Memory pool end" -> "Capture ... begin" gap.

## 2. Reclaim options for items above 100 MB

**E1 drafter gather buffer (0.75 GiB): the best item.** One line, `dflash.py:794`:
`max_tokens=min(recommended_max_tokens(include_prefill=True, floor=512), 8192)` saves 0.625 GiB (128 MiB left for
later-turn eager projections); `include_prefill=False` saves 0.742 GiB (8 MiB). Larger projections take the
gatherer's own NCCL fallback (`triton_symm_mem_ag.py:495-521`), which is a copy: values identical, and the size
test is the same on every rank. Cost: ~1-2 ms per 49,152-row pass for the NCCL gather, < 0.1% of the wave. Memory
risk is low: rig recordings already take the fallback (the shim skips the build, `rig/shim/sitecustomize.py:151-155`),
so the replay peaks already include its transients and the calibration adds the buffer on top. Saves the
reading directly (post-pool, no fraction change).

**A1 + D3 eager module loading (~1.9 GiB judge-visible, 2.13 GiB rig A/B).** The largest item. Two lines
(`engine.py:1924-1925`). Risk is high: it is the guard against a kernel's first lazy load deadlocking beside
a kernel that waits on another rank (`rig/RESEARCH_LOG.md:2523-2537`). The hang is not reproducible on one card,
so no local test clears it. A middle path (lazy loading plus load-time launches of every eager-only kernel: large-M
cuBLAS GEMMs, FA3 long-sequence variants, the route-row expert build, the sorted BF16 GEMMs) is ~20 lines. It can
never be proven complete. Your call; I would not take it for Nov 19-20.

**B1 outboxes (1.875 GiB).** Question (b), are two slots needed for all three parts: **yes.** Each part runs its own exchange
sequence concurrently. A slot is rewritten only after the next exchange on the other slot has arrived from every
peer (`layernorm_sp_pipeline.py:150-153`). A layer has five exchanges: attention gather; o_proj reduce-scatter
at 16 KB a row; route gather; expert-input gather; expert reduce-scatter at 8 KB a row (`layernorm_sp.py:545-549, 668-675`;
`muse_spark.py:1140, 1243, 1274-1280`). Five is odd, so the full-width o_proj partial lands on both slot
parities from layer to layer. A half-size slot would send those reduce-scatters to NCCL (`_pulls`
capacity test). The only slack is the remainder merge, because every part is sized for 20,480 rows:
- Part 0 is always exactly 16,384 rows: a pass without a cut is not pipelined.
- Part 1 holds up to 20,479 rows (2-part passes of up to 36,863 rows).
- Part 2 holds at most 16,384 rows (49,152 = 3 x 16,384).

Options:
- Per-part capacities [16,384, 20,480, 16,384] (+ 8 rows of padding each): -0.25 GiB, ~8 lines (views per part
  and a per-part capacity in `_pulls` / `partial_out`).
- Flat layout indexed by the part's first row (49,152 rows per slot): -0.375 GiB, ~12 lines (the pipeline passes
  its cuts).

Either is bit-identical by construction and needs a rig pair run. Lending the outboxes out during decode (for
example to replica rows) is not workable: banks are per layer, and IPC handles are exchanged once.

**B2 expert scratch (0.984 GiB).** Question (c): 2 copies x (`_SCRATCH_ROWS` + 1) rows x 8 KiB, plus 2 tile buffers
of (`_SCRATCH_ROWS` + 3,024) x 8 KiB, with `_SCRATCH_ROWS` = max(8,192, 20,480).
- The factor 2 is structural: copies alternate by call parity, and each call restores the previous call's rows to
  the 0xFFFF sentinel (`nvfp4_experts.cuh:99-104, 205, 378-379, 1057-1098`).
- One allocation must serve every build, because builds restore each other's rows. So a decode-sized scratch plus
  a lazy prefill scratch is not possible.
- 20,480 is "16,384 routes + 25%, arbitrary" (`muse_spark_nvfp4_experts.py:32-33`). Setting it to 16,384 saves
  0.196 GiB in one line, but it rebuilds the kernel (hazard check) and adds a second weight-streaming launch
  (~0.19 ms per layer-part) whenever a part's post-lending routes exceed 16,384, including every unpipelined
  pass of 16,385-20,479 rows.
- 10,240 saves 0.49 GiB but doubles launches per 16K part (~2% of a pass). Not worth it.
- Moving the tiles (367 MiB, zero-initialised) to per-call allocations would move them into the graph pool and
  the pass peak: uncertain net gain. No.

**D1 prefill graphs (3.22 GiB).** Question (a), `cuda-graph-max-bs-prefill` 2048 -> 1024:
- Saving: the pre-carve measures the 2,048-row shape's eager transient at 0.82 GiB (~420 KiB a row, which matches
  the BF16 layers' 320 KiB a row of Triton scratch). At 1,024 rows it halves (-0.41). Four of 42 shapes also go
  (252 of 2,646 graph execs). Estimate **-0.4 to -0.65 GiB**.
- The a + b x bs fit through stock's 15.79 (`research/ideas.md:756-758`, -0.9) overstates. Stock's graphs carry
  Marlin's ~256 KiB-a-row intermediates, which our kernel holds statically in B2.
- Stock's default is 16,384 rows (`cuda_graph_config.prefill.max_bs: 16384`), 15.79 GiB inside its fraction.
- Which batches lose their graphs (753 new tokens per later turn, varied lengths):
  - 1 user: only single turns of more than 1,024 new tokens.
  - 4 users: the 2-request batches (~1,506 rows).
  - 16 / 32 users: only 2-request batches. Larger admissions (~3K+ rows) and all first-turn chunks are already
    eager or SP.
- Past evidence on eager cost: the 2,048 cap against graphs up to 16K left later-turn TTFT within -7%..+4%
  (`RESEARCH_LOG.md:307`).
- **Not flag-only safe.** With graphs at or below 1,024 rows, the expert kernel's route-row build
  (`_variant` > 1,024, `muse_spark_nvfp4_experts.py:113-121`) is no longer compiled at capture. It would be
  JIT-built mid-run on the judge's cold start, at the first large pass (`RESEARCH_LOG.md:4857-4860`).
- Fix: a 2-3 line explicit load in `prepare_before_cuda_graph_capture`. Even then, new first-use Triton
  specialisations (fused BF16 MoE and qk-norm at M = 1,025-2,048) compile mid-run.
- Net about +0.1-0.15% of score. Marginal.
- Measure the saving with a TP1 rig server at both caps (`Capture target prefill CUDA graph end ... mem usage`),
  or read `memory_usage.graph.prefill` from any judge run at that cap.

**Question (d), duplicate weight copies: none.**
- Packed tables replace Marlin's at equal size. The M step (+0.418) is the scratch alone.
- Peers' tables are IPC views. Replica banks are the packed tensors with spare rows.
- The sorted BF16 path uses views (`weights[expert].t()`).
- The drafter fc is split, which is -0.55 GiB against stock.

**B5 NCCL / residual (~0.87 GiB).** Not reclaimable without dropping the load-time warm-up, which only moves NCCL's
buffers to the first large pass (the peak sees them either way). Limiting NCCL channels or buffer sizes would
change the collectives' speed. No.

**Flag already examined:** `swa-full-tokens-ratio` 0.15 -> 0.10 frees 151,087 SWA slots x 11,776 B = 1.66 GiB
(1.05 rows). It was declined on Nov 18 for D's in-flight SWA demand: ~1.3x margin, and the failure mode is
truncated replies (`research/ideas.md:704-706`). Unchanged here.

## 3. Memory that exists only at the peak of a prefill pass

The peak of a D pass is at its end: the taps block + gathered hidden + the last part's BF16 scratch. Replay: live
186-192 KB a row (~8.9 GiB), ladder peak +11.0..12.3 GiB under the 10.5 GiB bound.

| Item | Size at 49,152 rows | Lever | Saving at the peak |
|---|---|---|---|
| Taps block, 5 x 8,192 x 2 B a row, live from the first tap layer to the drafter projection (`muse_spark.py:1685-1686`) | 3.75 GiB | 6b: project per shard before the gather (tree `wt-pl9v`, parked for 1.9 KB of patch room) | replay -1.46 GiB of ladder peak (+12.31 -> +10.85; `RESEARCH_LOG.md` Nov 17 22:52). With the whole fc (+0.59 GB): about -0.9 GiB more once E1 is capped (6b's -1.6 GB counted E1) |
| Cache allowance over live: bound 224 KiB x rows (`layernorm_sp.py:422, 440`) | 10.5 GiB budget vs ~8.9 live | lower `_PASS_BYTES_PER_ROW` | 0 alone (pl74: trims by the hundred, peak unchanged); with 6b ~160 KiB a row predicted -3.0 GiB, **not replayed** (`research/ideas.md:777-779`) |
| Reduce-scatter `addends`, world x shard = 16 / 8 KB a row (`layernorm_sp.py:324`) | 256 / 128 MiB per 16K part | fp32 running sum in rank order | ~0: other parts are done when the last part reaches layer 61; torch.sum identity unproven |
| Sorted BF16 scratch, 64-78 KiB a row per part (`muse_spark.py:1165-1191`) | 1.0-1.2 GiB per part | serialise layers 0 / 61 across parts | ~0: the replay's peak holds one part's scratch |
| Drafter projection's NCCL-fallback transients (already in rig replays) | 2 x 768 MB after the pass | - | not at the peak (the pass's blocks are free by then) |
| Load transients (B7) | 3.3 GB | - | none: >60 GiB free at load |

The only pass-peak lever with a measured number is 6b (+ a bound retuned with it). The rest are not at the peak.

## 4. Bottom line (GiB per rank; rows at 1.582 GiB)

| Tier | Change | Saves | Rows | Risk |
|---|---|---|---|---|
| (i) flags only | none safe. Graph cap 1024 needs a load line (iii); SWA 0.10 (1.66 GiB) was declined | 0 | 0 | - |
| (ii) one line | E1: cap the drafter gatherer, `dflash.py:794` | 0.63-0.74 | 0.40-0.47 | low |
| (ii) one line | B2: `_MAX_ROWS_PER_LAUNCH` 16,384 (kernel rebuild) | 0.20 | 0.12 | low-moderate (launches) |
| (ii) two lines | A1 + D3: drop eager loading | ~1.9-2.1 | 1.2-1.3 | **high (hang)** |
| (iii) ~3 lines + flag | graph cap 1024 + route-row load | 0.4-0.65 | 0.25-0.4 | moderate (first-use compiles) |
| (iii) ~8 / ~12 lines | B1: per-part capacities / flat outboxes | 0.25 / 0.375 | 0.16 / 0.24 | low-moderate |
| (iii) ~1.9 KB | 6b (after E1) | ~0.9 | ~0.55 | moderate (parked) |

Ranked by GiB per line changed: eager (~1.0 per line, high risk), gatherer cap (0.7), scratch constant (0.2,
rebuild), graph cap + load (~0.15), outboxes (~0.03). Without eager loading, (ii) + (iii) sum to about 1.8 GiB, one
replica row. 6b adds a second row. Dropping eager loading is the only way to more than two.
