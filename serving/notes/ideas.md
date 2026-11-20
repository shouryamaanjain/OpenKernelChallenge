# Idea rounds (read-only idea agent)

## Round 1 - Nov 17 16:57 UTC

Read: log queue + Nov 16-17 entries, memory notes, all judge JSONs / startup logs, AUDIT-PL5p / PL9q2, deep digest,
the wt-pl9q tree. Paths below are relative to `/home/ubuntu/okc-work/serving` unless absolute.

### Idea 1 - BF16 expert layers 0 and 61 hold a judge-only 4 GiB transient per 16,384-row part: run their Triton call in 4,096-row chunks (bit-identical)
- Found. On Hopper the two BF16 expert layers run stock `fused_experts` (`wt-pl9q/python/sglang/srt/layers/muse_spark/
  muse_spark_bf16_moe.py:506-545`, `no_combine=True` at :225). In an SP pass they get every gathered row of the part
  (`srt/models/muse_spark.py:1155-1162`, `routes.counts is None`: no lending). The stock call sizes its caches for ALL
  M x 8 route slots (7/8 of them non-local, id -1, under EP): cache1 [M*8, 8192], cache2 [M*8, 4096], output
  [M, 8, 4096] (`srt/layers/moe/moe_runner/triton_utils/fused_moe.py:605-617, 664-669, 712-717`; moe_hidden 4096,
  moe_intermediate 4096 in `rig/models/muse-L5-e64b/config.json:448-451`) = 256 KiB per row: 4.0 GiB per 16,384-row
  part, 2.7 GiB per 10,928-row (A3) part, 1.5 GiB in a 6,100-row later-turn pass.
- Blind spot. No rig model behind the bound constants, alloc replays, soaks or judge shapes has a BF16 expert layer:
  `rig/tests/judge_shape_repro.sh:6,25` defaults to `-e128h64`, whose quant config excludes only self_attn / lm_head
  (only `-e64b(-real)` excludes `layers.0.`). AUDIT-PL5p's memory table (lines 224-240) does not list it. So the
  rig's "pipelined 32K pass peaks at 4.94 GiB" and the 197 / 224 KB-per-row figures are without it. In a pipelined
  pass the taps + hidden outputs (2.68 + 0.54 GB) are allocated when part 0 finishes (`muse_spark.py:1593-1612`)
  while part 1 still runs layer 61 (BF16), so the judge's pass peak is ~4.94 + 4.0 = ~9 GiB, above q1's budget
  (7.0 GiB + unreleasable), and it lands between bound checks (pass start, all-gathers), where no trim can act.
  The BF16 blocks scale with M (16K parts, 5-9K later-turn passes, 2-4K replicated passes): 128 / 64 / 64 KB-per-row
  classes, larger than every class the rig replay saw (80 / 20 / 16): a judge-only fragmentation driver.
- Hypothesis: slicing the call into <= 4,096-row chunks (loop in `_forward_sp_experts_gathered` when `counts is None`,
  or in stock `_forward_triton`) is bit-identical: the 16K call already uses key 4096 (nearest key,
  `fused_moe_triton_config.py:300`) and keys 2048 / 4096 hold the same config {64,128,64,G8,w4,s3} in
  `triton_3_7_1/E=32,N=4096,device_name=NVIDIA_H200.json` and `_down.json`; per-row results do not depend on M.
  Time within +-3%: per chunk the busiest rank (x1.56 at layer 61) has ~6,350 local routes = 0.64 TFLOP = ~1.4 ms
  of compute against 0.8 ms to stream its 3.2 GB of weights (weights are re-read per chunk: 4x DRAM, the risk).
- Gain arithmetic: peak -3.0 GiB (-3.2 GB) at 16K parts (two-part, D, 65K), -1.8 GB at A3 parts, and one fixed BF16
  block size. What it buys: the Nov 19 rule "worst reading + 1.75 R <= 0" (log 14:20) gets the second replica row
  (memory note: R = 2 = +0.03 score = +1.1%; R = 1 about half) or D and R = 2 together (log 11:45: "cannot both
  fit unless tonight's reading is near -7 GB"; D = +1% over A3). Plus no trims triggered by these blocks (log 15:05:
  ~22 ms per trim = ~3% of a pass; up to +1.8% if one fires per pass). Expected ~+1% (0 .. +2.5%).
- Cheapest kill test (H100, one process, ~15 min): extend `rig/bench/bf16_moe_bench.py` to one eager call at
  M = 16,384 with `rig/real/analysis/routes_prompt_night1.npy` layer 0 masked to one rank's 32 experts:
  `max_memory_allocated` delta (expect ~4.0 GiB), then 4 x 4,096 (expect ~1.0 GiB), `torch.equal` on the outputs,
  times. Kill if the delta is < 2 GiB, the outputs differ, or chunks are > 3% slower (then try 2 x 8,192: -2.1 GB).
  Optional: `RIG_PASS_MEM=1` pass on `-e64b-real` vs `-e64-real` at the largest part the card holds.
- Bytes / memory: ~400-600 B (fits the 1,080 B left); memory only goes down.
- Rules: lossless and bit-identical; no workload or load-level constant (chunk = largest tuned M); no collective or
  state added. Main risk: the 4x weight re-read under the 700 W cap (the kill test measures it).
- Also a risk note: the "-4.3..-2.75 GB" prediction is rig-calibrated without this block; anchored on V9's
  judge readings (which include a 16K BF16 call) it still looks safe, but expect the reading 1-3 GB worse than the
  bound arithmetic says.

### Idea 2 - Draft context: gather and project the taps in 4,096-row blocks (never hold the 80 KB/row taps block)
- Found. Every pipelined pass ends with the gathered taps [rows, 40,960] bf16 on every rank (2.68 GB at 32,768 rows,
  AUDIT-PL5p:236), alive into the draft step, then DFlash's split fc (`patch-PL9q1.diff`, `models/dflash.py`:
  ColumnParallelLinear + `MultimemAllGatherer(recommended_max_tokens(include_prefill=True))` = a 536,870,912 B
  symmetric buffer outside torch, AUDIT-PL5p:231) projects it to [rows, 8,192]. This block is what parked 65,536-row
  passes and D's "+2.5-3 GB" (log 09:50: "feeding the drafter part by part ... restructures the DFlash worker").
- Narrower hypothesis: keep the worker's single draft-KV call; in `_forward_pipelined` gather each 4,096-row block of
  taps, run split fc + multimem gather + hidden_norm on it, and hand the worker the projected [rows, 8,192] context
  (worker skips `project_target_hidden` when told so: ~10 lines in `speculative/dflash_worker_v2.py`). Pass-end
  peak 2.68 -> 0.87 GB (-1.8 GB at 32K, -2.9 GB at 49K, -4.3 GB at 65K); symmetric buffer per block (-0.47 GB);
  same traffic and FLOPs.
- Gain arithmetic: with idea 1 the two free ~5-6 GB, enough for D (+~3 GB) and R = 2 (+3.4 GB) at once; the second
  of the pair is worth +0.5..1% (numbers as in idea 1). If tonight's host cost H rules out A3 (x1.5 parts per row),
  D or 65K (16K parts, no extra host work per row; sim 6.19 / 6.17 vs 6.86 ms per layer per 16K rows, log 09:55)
  becomes the only multi-part layout, worth the plan's ~+4%.
- Cheapest kill test: H100, `F.linear` [32,768 x 40,960] x [40,960 -> 1,024] against 8 blocks of 4,096 rows,
  `torch.equal` (`tests/block_gemm_bits.py` covered n = 4,608 / 2,304 only, not K = 40,960; if not bit-identical the
  change is summation-order on draft context only: acceptance, not outputs); then `rig/analysis/alloc_replay.py` on
  a recorded 32K trace with the 80 KB/row class replaced by 16 KB/row + one 335 MB block. Kill if the peak drops
  < 1 GiB.
- Bytes ~1.5-2.5 KB: fund by dropping the host-tier run-copy backport (`kvcacheio/staged_write_back.cuh`, 2,081 B of
  the diff) if Nov 18 runs clean without the tier.
- Rules: same math; one multimem gather per block, block count derived from the pass's rows (identical on every rank),
  so no new hang class; memory down. Risk: a stock-worker edit, validation time.

### Idea 3 - Two biased inputs to the Nov 19 decision (no code)
- (a) The first-wave reader divides first-turn TTFT p90 by 0.903 at every load (`research/b87/read_nov18.py:48-57`,
  `research/b83/read_pl_check.py:57-63`). At 4 and 16 users a rep has 2 conversations per slot, so half the first
  turns are staggered single prompts; p90 of 32 values sits at 12.9 prompts of the 16-prompt wave, not 14.4.
  Corrected PL5 (e9e77289): 16 users 32.145 / 12.9 = 2.49 s per prompt = 8.9 ms per layer-chunk; 32 users
  68.985 / 28.9 = 2.39 s = 8.5 ms. So "7.93 at 16 users; the 32-user wave contains gate-admitted decode" (log
  l. 4559-4561) does not hold (also by code: `srt/managers/scheduler.py:4104` skips the gate while a chunked request
  runs and its remainder is filled from the queue), and a pipelined pass's non-compute share is ~30% (1 - 5.97/8.5),
  not 17-21%: three-part layouts likely gain more than the planned +4%.
- (b) The one-byte pulled exchange read 0.149 ms (check 20b00bdf, 03:04) and 0.290 ms (scored e9e77289, 03:17) on the
  SAME node n-eltcnswy54zytx2pxubvj3jaur: one load line is a 2x-noisy H / L sample. Apply the H < 3.5 ms (three
  parts) and H <= 1.5 / 2.5 ms (halves) rules to the WORST of tonight's three check lines, and add latency: a
  part-layer must hide ~5.4 x L = 0.8-1.6 ms behind the other part's GPU time; ~3,000-row halves (~1.4 ms GPU) cannot
  at L = 0.29 ms.
- Gain: avoids a halves / A3 choice that loses on a slow sample (-1..-2%) and raises the value of three parts:
  expected ~+0.5%. Kill test (CPU): tonight's three load lines with max/min < 1.3, and
  `research/b86/sched_sim_pl.py` with `convs_per_slot=2` at 16 users giving p90 / wave >= 0.88.

### Checked and dropped this round (with data)
- TP-sharding the BF16 experts (balance by construction, same memory): impossible, the per-expert post-expert RMSNorm
  (`fused_post_expert_norm_weighted_sum`, `muse_spark_bf16_moe.py:536-544`) needs each expert's full output.
- BF16 lending in prefill: recorded routing (`routes_prompt_night1.npy`, 16 windows of 16,384) gives busiest/mean
  routes 1.23 at layer 0 and 1.56 at layer 61 (NVFP4 layers ~1.6, already lent): < +0.4%.
- BF16 decode configs: the rig already streams 85-87% of the H100's bandwidth at 32-256 tokens (log l. 2843-2853);
  only 8 tokens is at 63%: < +0.1%. For the record, recorded decode routing puts layers 0 / 61 at 9.2 / 7.5 distinct
  experts on the busiest rank at 8 tokens and 18.1 / 13.1 at 32: ~0.4-0.6 / ~0.8 ms per step on an H200, 3.5-5% of
  a 1-4 user step, physics unless decode replicas get a BF16 path (~+0.2%).
- A gate that acts at 16 users: `research/b86/gate_sweep2.py 16` (CPU) gives gate 20 x1.011 (later TTFT p90 0.60 s),
  gate 22 x1.018 (0.93 s, ~2.6x stock's ~0.36 s: breaks the TTFT gate); any absolute gate > 16 loses at 32 users.
- Skipping the zero-filled non-local slots in the BF16 call: ~1-3 GB of extra writes / reads per 16K part, ~0.3-0.5%
  of the wave: < +0.2%, needs a host-known local-route count.

## Round 2 - Nov 17 19:16 UTC

Read: log 16:25-19:02, wt-pl9q6 `models/muse_spark.py`, `rig/hf/{target,draft}/config.json`, rig model configs,
judge startup logs. Paths under `wt-pl9q6/python/sglang/srt/` unless absolute.

### Q1 - Other blind spots against the real model on the judge
1. BF16 layers 0 / 61 in DECODE are ~5% of a 1-4 user step, outside every decode lever and rig decode bench.
   Recorded decode routing (`rig/real/analysis/routes_night1.npy`, 8-token windows, EP rank = id // 32): busiest rank
   9.2 / 7.5 distinct experts (mean 6.2 / 4.5) at 8 tokens, 18.1 / 13.1 (mean 14.5 / 9.3) at 32 tokens, x 100.7 MB.
   At the stock Triton path's measured stream rate (log l. 2843-2853: 2.09 TB/s at 8 tokens, 2.86 at 32 on the H100)
   x1.43 for the H200: ~0.56 ms per step at 1 request (5.1% of ~11 ms), ~0.77 ms at 4 (5.0% of ~15.3 ms), i.e. ~15%
   of the decode expert time (NVFP4 busiest 76.6 us x 0.7 x 60 = 3.2 ms). Decode anatomy and the replica benches
   are NVFP4-only (`-rank`, `-e128h64`). Levers: a BF16 replica path (0.2 GB for R = 2 on both layers, ~-12% of
   that time = ~+0.2% score, ~2 KB: a device-side topk remap to a [32+R] bank, Triton path unchanged) or the
   8-token config (63% of stream: ~+0.1%). Measure: `rig/bench/bf16_moe_bench.py` at M = 8 / 32 with the busiest
   window's layer-0 / 61 ids from `routes_night1.npy` (graph replay, cold L2).
2. Every load-time timing is the MIN over 8 ranks (`layers/layernorm_sp.py:273, 505` `_min_over_ranks`, used for the
   exchange, its host share and the launch time), but a pipelined pass waits for the SLOWEST rank at each exchange,
   and the judge binds 5 of 8 ranks (TP3-TP7) to NUMA node 2 and 3 to node 0 (every `judge-*.startup.log`:
   "binding CPUs only to NUMA node 2"); the rig has one host domain. The Nov 19 rules (H < 3.5 ms three parts,
   H <= 1.5 / 2.5 ms halves) read the fastest rank. Fix without a run: apply them to the worst of tonight's three
   lines x a margin; measure sensitivity on the rig with the twin's 4 ranks `taskset` onto 4 / 8 / 16 cores (CPU-side
   host time per part-layer, shim `RIG_HOST_TIME=1`). Size unknown; the decision it feeds is worth +-2-4%.
3. Layout D's flags resize judge-only buffers the "+3 GB" (rig traces) does not hold. `chunked-prefill-size` /
   `max-prefill-tokens` = 49,152 enlarge the DFlash split-fc symmetric buffer, `recommended_max_tokens(
   include_prefill=True)` x 8,192 x 2 B (`distributed/device_communicators/triton_symm_mem_ag.py:427-446`,
   `models/dflash.py:794`): 537 -> 805 MB, outside torch, at every rank; plus whatever reads them
   (`runtime_context.py:1785-1812, 2064`) - the reasons you dropped `max-prefill-tokens=49152` alone at 18:26 apply
   to D. Test before a D check: start a TP1 rig server with D's flags vs today's and diff the startup memory lines
   (`available_gpu_mem`, `memory_usage.*`) and `torch.cuda.memory_reserved` after warm-up; budget D at ~+3.3 GB.
4. Checked, not blind spots: the drafter (`dflash-L5` has the real dims; only taps differ: real [1, 16, 30, 44, 59],
   so layer 61 is untapped), vocab 202,048 and lm_heads (same in rig models), full attention at 74K+ (twin long run;
   verify kernel B1-32), NoPE full layers (same pattern), weight memory (judge `memory_usage.weight` = stock +
   draft KV), the 815 MB graph-pool borrow that DFlash sampling uses (752 MB high-water: 63 MB spare, unchanged by
   replica rows or q6).

### Q2 - Best use of ~6.5 GB (from -8 to about -1.5)
H200 note: the replica deltas in the log are H100; the decode expert op is bandwidth-bound (9.06 us per 28.3 MB
expert = 93% of 3.35 TB/s, log l. 1284), so on the H200 they scale ~x0.70. Score = sum over loads of
(decode share x step change x load elasticity); decode shares 60 / 52 / 30 / 27%, steps 11 / 15.3 / ~23 / ~30 ms.
| use | GB | gain | %/GB |
|---|---|---|---|
| D, when A3 is ruled out by host cost (worst-of-three H >= 3.5 ms) | ~3.3 | the three-part gain, +4..5% | 1.2-1.5 |
| replica rows 1-2: -4.9 / -9.7 / -7.9 / -8.2 us x 60 layers = -2.7 / -3.8 / -2.0 / -1.6% of a step | 3.3 | +1.4% (+2.0% at H100 deltas) | 0.43-0.61 |
| D instead of A3 (A3 viable): no x1.5 parts per row (log 09:55: ~6.2 vs ~6.4 ms per layer per 16K rows) and 48 instead of 72 pass ends per 32-user wave (~28 ms each) | ~3.3 | +1.0..1.5% | 0.3-0.45 |
| replica rows 3-4: further -5.3 / -5.1 / -6.9 / -3.2 us (H100) x 0.7 | 3.3 | +0.58% | 0.18 |
| larger pass bound | 3.5 | ~0 with q6 (no trims left); +0.9% only without q6 | 0-0.24 |
- So: rows 1-2 first, then D (your rule of 18:26), EXCEPT when tonight's worst host line rules A3 out: then D
  first. Both fit 6.6 GB: +2.4..3.5% (A3 viable) or +5.5..7% (A3 not viable).
- Unlisted uses found: (a) BF16 replica rows (Q1.1): ~1%/GB, but code. (b) `--language-model-only` frees the
  vision tower (1.85 B params, Column/RowParallel = ~0.46 GB per rank, `layers/muse_spark/muse_spark_navit.py:237-
  243`) and the replicated audio tower (~0.2 GB) - but Muse ignores the flag: `models/muse_spark_omni.py:156-157,
  179` builds towers unless `get_disagg().language_only`; a 1-line patch honours it. ~0.6 GB = ~+0.25% via rows;
  rule risk: multimodal requests are then rejected (a deployment choice, but tied to a text-only workload).
- Rejected: a replicated pooler to drop a decode collective - the full 8,192 x 4,096 GEMV reads 67 MB (~15 us on an
  H200), what slice + gather costs (upstream's H200 crossover, `kernels/ops/communication/muse_spark_all_gather.py:
  37`); `ep_num_redundant_experts` (stock EPLB redundancy, duplicates our replicas through stock's dispatcher);
  `cuda-graph-max-bs-prefill 4096` (~0.08%/GB); `enable_nvidia_megakernel` (needs the absent sgl-nvidia-mega
  package, `kernel_plugins/nvidia/binding.py:288-298`).

### Q3 - `_sorted_bf16_experts` (wt-pl9q6 `models/muse_spark.py:1163-1212`, callers 1120-1160, 1214-1231)
- PRECISION (main risk): `torch.mm` on BF16 runs under PyTorch's default
  `allow_bf16_reduced_precision_reduction=True` (no SGLang file sets it: grep empty), so cuBLASLt may pick split-K
  with BF16 partial reductions for small per-expert M (experts with tens of routes: real routing at 8,192-row
  parts, e.g. layer 61 busiest/mean 1.56 with a long tail). Stock's fused kernel accumulates all K = 4,096 in fp32:
  that is "lower precision than stock" for those experts, and invisible in the uniform-routing bench (~256-512
  routes per expert). Kill test: `bench/bf16_loop_bench.py` with layer-0 / 61 ids from `routes_prompt_night1.npy`
  at 8,192 and 16,384 rows, default vs the flag set False: bit-equal everywhere = risk closed; otherwise use
  `torch.mm(..., out_dtype=torch.float32)` (already used by this tree's split router, `muse_spark.py:284-285`) +
  one cast, or scope the flag, and re-time.
- Exactness invariants hold: `route_histogram` counts every row incl. padding and skips ids outside [0, E)
  (`kernels/jit/csrc/muse_spark/expert_lending.cuh:73-86`); the sort uses the same contiguous `routes.topk_ids`, so
  `sum(counts)` = local entries exactly and `order[:sum]` holds only local routes in expert order. Zero-count
  experts are skipped; a rank with no local routes is safe (`kernels/jit/csrc/elementwise/activation.cuh:217`
  returns on 0 rows, no mm, empty `index_copy_`, finalize of zeros). Padded rows (15,023 -> 15,024) stay
  row-local through every op. Routed weights are not applied in either path's GEMM2 (`fused_moe.py:932-933`).
  Fragile point only: nothing may rewrite `routes.topk_ids` between `count_routes` and the sort.
- Stalls: none new. In a pipelined part the expert-input gather between `count_routes` and `read_counts` is an
  exchange (`layernorm_sp.py:184-200` hands over), so the other part's stage is queued behind the histogram and
  the synchronous D2H on the side stream is hidden, as lending's is. In one-part passes the gather is queued behind
  the histogram, also hidden. Host cost is the real limit: ~64 `torch.mm` at ~35 us = ~2.2 ms of host per call,
  inside the part thread holding the baton, against 2.7-4.1 ms of GPU (8,192-16,384 rows): at 8,192-10,928 rows
  the x0.76 / x0.69 can vanish on a slower host (Q1.2's node-2 ranks). Cheap check: twin with 4 ranks contending,
  host vs GPU per call; else raise the threshold to ~12K.
- Memory: on the busiest rank (layer 61 x1.56) a 16,384-row part has ~25.5K local routes: per-route buffers ~1.05 GB
  + the zero-filled [rows x 8, 4,096] 1.07 GB = ~2.1 GiB (bench 1.87 at uniform routing). Fine.
- Workload shaping: none (8,192 is a measured crossover). Review risk: the path is gated by
  `get_parallel().layernorm_sp_lend_experts`, an NVFP4-lending flag unrelated to BF16 experts; a reviewer will ask.
- Numerics note: SiLU differs from the fused EP path's (`act_and_mul_triton`, `x * tl.sigmoid(x)`) - the CUDA
  `silu_and_mul` JIT built with the activation fast-math flags (`kernels/ops/activation/activation.py:21-31`); both
  stock kernels, part of the one-ulp differences.

## Round 3 - Nov 17 19:38 UTC

Read: log 19:02-19:28, `rig/logs/chain-pl.status` (to pl50), `rig/logs/hostprof/*` (pl39),
the 14:20 rules, `research/b86/sched_sim_pl.py`, the cost lines of log 23:30 (Nov 16).

### Phase map after PL9q6 + A3 + R = 2 (for Q1; my arithmetic, sim cost lines of log 23:30 Nov 16 and PL5's judge rungs)
- 32 users, wall ~112 s (PL5 measured ~126; tonight ~119 predicted; -1% q6, -1.5% trims, -5.4% wave A3, -1.6% step):
  wave ~66 s (59%; energy floor ~43 s, power-cap note), decode ~33 s (30%; bank-streaming floor 62 x 0.9 GB / 4.4
  TB/s = 12.7 ms of a ~30 ms step, ~1,000 steps), later-turn ~13 s (11%; ~47 unpipelined SP passes x ~120 ms fixed
  = 5.6 s removable only by pipelining them).
- 4 users, ~23 s per conversation: decode ~54%, wave ~30%, later-turn ~14%. A 15.3 ms step at 3.4 requests is ~7.3 ms
  of bytes (NVFP4 busiest 13.9 distinct x 28.3 MB x 60 = 23.6 GB, BF16 3.1 GB, KV 1.3 GB, dense 2.5 GB, drafter
  1.4 GB at 4.4 TB/s) + ~3.7 ms of collectives (4 x ~15 us x 62: the 1-user step, 11.0 ms = 62 x (~100 us + 4X)
  + ~1 ms, gives X ~ 15 us) + ~4 ms of other latency. The collectives (~12% of the 4-user wall) are the largest piece
  no plan touches; their only lever is queue #5 (6-10 KB). Not a 2-day item at 130 B.
- The 8,192-row BF16 threshold leaves nothing at 4 / 16 users: at 4 users the first-turn rows are chained 32K passes
  (parts >= 10,928) plus one remainder per lone prompt (8,624 for the mean prompt: >= 8,192), and later turns are
  753 +- 250-row graph passes (no SP, fused Triton at M ~ 753); 4,096-8,191-row passes (some remainders, 16-user
  later-turn batches) gain x0.87 on two layers = ~0.3-0.5 ms of a 200-350 ms pass. < 0.1% at every load.

### Idea 1 - The Nov 19 / 20 host rule reads a ~1.3x too small number from the fastest rank: fix it
- Found. The host rule sets H = 40 x launch + 5.4 x exchange host share from the load line and takes A3 if
  H < 3.5 ms (halves: H <= 1.5 / 2.5, 14:20 rule 2). On the rig the formula undercounts a part-layer: pl26 (log
  08:20) measured 21.1 ms of host for the second part of a 32,768-row two-part 5-layer pass, 3.55 of it the n-tree
  trim later removed: ~3.5 ms per part-layer, against 40 x 0.028 + 5.4 x 0.28 = 2.63 ms from the p tree's load line
  on the same rig (log 09:10): x1.33 (the layer's Python, lending's plan and the bound checks are not in it; pl39's
  cProfile caught 342 calls / 2 ms, `logs/hostprof/*`: unusable). And
  every value on the line is the minimum of 8 ranks (`layernorm_sp.py:273, 505`); five ranks share NUMA node 2.
- GPU time per part-layer to hide it (PL5's 8.48 ms per layer per 16K rows, ~25% idle): two 16K parts ~6.4 ms,
  A3 10,928-row parts ~5.1 ms, halves of 3-4K rows ~1.2-1.7 ms. With H_true ~ 1.33 H_formula (more on the slowest
  rank): A3 is GPU-bound for H_formula < ~3.4 ms (3.5 is at the edge); halves need H_formula < ~0.9-1.3 ms, not
  1.5 / 2.5.
- Hypothesis: on the judge H_true / H_formula is 1.3-1.6 (slowest rank). Gain: avoids taking halves or A3 into a
  host-bound pass (a host-bound three-part pass is slower than two parts: the sim's 6.18 assumes the host keeps
  up) = -1..-3% on the 32-user rung avoided; E ~ +0.5..1%. Rule change: A3 if worst H_formula <= 3.0 ms; halves
  only if <= 1.0 ms; otherwise prefer D (16,384-row parts, the host margin of today's two parts) when memory allows.
- Cheapest kill test (rig, CPU-side, ~10 min): rerun pl27-6's host-time probe (`RIG_HOST_TIME=1`) on snap-PL9q1 with
  `layernorm-sp-pipeline-part-tokens=10928`-shaped parts at the rig's size, and compare per-part-layer host time with
  that run's own load line (snap-PL9q1 prints it). Ratio <= 1.15 kills it.
- Bytes 0 (script constants); rule risk none.

### Idea 2 - Balanced last chunks for a lone long prompt: no unpipelined remainder pass (scheduler, ~0.6 KB)
- Found. A lone 74,160-token first turn runs 32,768 + 32,768 + 8,624 rows; the 8,624-row pass is one part (below
  16,384, also below A3's 10,928), so it runs unpipelined with the SP pass's fixed cost (sim: SP0 120 ms + 0.0254 /
  row, against 10 ms + 0.0212 / row pipelined; log Nov 16 23:30). Lone prompts are every first turn at 1 user and
  the staggered second conversations at 4 / 16 users (4 / 16 per repetition); in the 32-user wave and the initial
  waves prompts chain, so passes stay full.
- Hypothesis: when a chunked request's remaining R lies in (C, 2C), take ceil(R/2) to a multiple of tp: the last
  two passes become 2 x 20,696 rows, each two A3 parts (10,928 + 9,768). Cost: 2 x (10 + 0.0212 x 20,696) = 898 ms
  against 705 + 339 = 1,044 ms: -146 ms per lone prompt (attention unchanged). In a chain the pass stays full
  (the next prompt's head fills the freed budget), so nothing changes there.
- Gain arithmetic: 1 user -146 ms of 11.35 s = 1.3% x 0.10 = +0.13%; 4 users 4 x 146 ms per ~50 s repetition = 1.2%
  x 0.45 = +0.53%; 16 users 16 x 146 ms of ~143 s = 1.6% x 0.23 = +0.37%; 32 users ~0. Total ~+1.0% (SP0 70-200 ms
  -> +0.5..1.5%). With D (C = 49,152) the mean prompt is 49,152 + 25,008, already two parts: then ~+0.3%.
- Where: `managers/schedule_policy.py`, the existing `chunked_req_limit` hook (`scheduler.py` sets it from
  `policy.shortest_prefill_chunk_limit`; add the balanced cap there). Bytes: ~0.6 KB; save them by dropping the
  one-byte / host-share / launch timings of `_timed_exchanges` (`layernorm_sp.py`, ~0.6 KB) once tonight's line is
  read, keeping the full-outbox rate check that guards the transport.
- Cheapest kill test (CPU, minutes): in `research/b86/sched_sim_pl.py` set PIPE_MIN to the part size (passes over
  16,384 / 10,928 pipelined), add the rule to the chunk loop (`left = chunk` -> min(chunk, ceil(R/2)) when chunk < R
  < 2 x chunk), run 1 / 4 / 16 users with `convs_per_slot=2`. Kill if the wall gains < 0.3% at 4 users.
- Rules: different chunk boundaries (as today's 32K vs stock's 16K); lossless; general (any lone prompt between 1 and
  2 chunks); TTFT of that prompt unchanged or lower.

### Idea 3 - Judge noise between same-config runs, and what tonight's readings cannot give
- Noise is small, so a check is a usable gate: same-config repeats read 9,248 / 9,277 / 9,248 at 1 user (Nov 13,
  3a88d2c6, 86cd9595, 6bbfc56f) and 33,016 / 33,122 at 32 users (PL5 check vs scored, same node): 0.3%. The 32-user
  single repetition is not the risk.
- Numbers tonight cannot give the Nov 19 rules: (a) H for 10,928-row parts or halves (idea 1); (b) the candidate's
  memory: the rule is worst(tonight, PL9q1 two parts) + 1.75 R + 0.8, but the candidate is PL9q6 (live peak 185 vs 245
  KB/row) with three parts; predict its reading with the replay calibration (record PL9q6 + A3 + R = 2 on the BF16
  rig model, replay at the judge's rows) and use tonight only to re-anchor the formula.

### Checked and dropped this round
- Lowering the 8,192 BF16 threshold: < 0.1% at every load (phase map above).
- Verify-graph padding of odd batches above 8 (+0.15..0.3% at 16 / 32 users): the bucket list is the fixed
  `--cuda-graph-bs-decode`; changing its default in code would sidestep a fixed flag.
- Decode glue outside the layers (~0.4 ms per step: selector, draft-KV write, accept, verify prep, logits passes):
  a glue graph exists only for the DeepSeek V4 backend (`layers/attention/base_attn_backend.py:107-115`): > 2 KB.
- `SGLANG_ENABLE_MUSE_SPARK_AG_NORM_FUSION` (unpooler gather + norm + residual): already on by default
  (`environ.py:2037`) and supported on SM90 clusters.
- BF16 combine fallback under 32 tokens (PR #50802): 45-60 us per step, +0.05..0.15%; orjson for 80K-id request bodies
  (`research/b39/request_path.md`): +0.08%; `SGLANG_SPEC_TP_SYNC`: closed at +0.1..0.2%.
- pl39's host profile: 342 calls in 2 ms, so the profiler saw no pipelined part's body: rerun it if idea 1's test is
  done through cProfile instead of `RIG_HOST_TIME`.

## Round 4 - Nov 17 22:48 UTC

Read: log 21:04-22:41 and the rewritten queue; snap-PL9q9 `models/muse_spark.py` (1595-1720, 1765-1835),
`models/dflash.py` (760-876, 1303-1360), `speculative/dflash_worker_v2.py` (1821-2010, 2340-2420),
`layers/logits_processor.py` (505-515, 853-918), `layers/aux_hidden_states.py`, `speculative/draft_parallel.py`,
`layers/layernorm_sp.py` (154-171, 240-270, 351-363); `research/b87/read_nov18.py`;
judge startup logs 20b00bdf / e9e77289.

### 1. Row 6b (project the draft context on the shard): sound, worth mostly memory; speed is ~1/3 of +1.0..1.2%
(a) Other consumers of the gathered taps: none. In SP prefill the packed taps go `MuseSparkModel.forward` ->
  `logits_processor` (FULL capture passes them through: `logits_processor.py:866-871`; `_check_aux_hidden_states`
  only runs with `--return-aux-hidden-state-layer-ids`, 505-513 / 920-950; `hidden_states_before_norm` is None)
  -> the worker's prefill branch (`dflash_worker_v2.py:2406-2416`) -> `_append_target_hidden_to_draft_kv_by_loc`,
  whose ONLY use of them is `project_target_hidden` (1929); lilicorr's anchor and the fused / sequential KV
  writers read the projected `ctx_hidden` (1930-2002); the worker then sets `hidden_states = None` (2416). The
  verify path (2976) gets non-SP decode taps and keeps the split fc. One review edge: a request asking
  `return_hidden_states` would get projected rows instead of taps in SP passes.
(b) Shards: yes. `sp_entry_scatter` (`layernorm_sp.py:154-171`) zero-pads to a multiple of tp at the END and
  `tensor_split`s contiguous blocks; captures are `stream.to(bf16)` of that shard (`muse_spark.py:1645-1647`)
  in rank-local-experts mode too (the stream stays sharded); the pipelined path gathers taps and hidden with the
  same `rows` slice and `sp_gather_into` (1693-1702), the unpipelined path with `sp_exit_gather(..., num_tokens)`
  (1799-1802, 351-363). Projecting before either keeps the order; zero padding rows project to finite rows that
  `[:num_tokens]` and the worker's trim (1857-1872) drop. Row-local all the way.
(c) Draft layout on the judge: no attention DP / CP, so `resolve_draft_parallel_layout` returns `tp_group=None`
  (`draft_parallel.py:53-63`): the draft runs in the target's TP8 group with every rank on ALL rows (8 q / 1 KV
  head per rank), and `kv_proj_only` needs every row's projected context: the [rows, 8,192] gather stays.
(d) Bytes, at the judge's measured link: the pulled exchange read 7 x 134,217,728 B in 2.700 / 2.702 ms (least of 8
  ranks; startup logs 20b00bdf, e9e77289) = ~348 GB/s in per rank; NCCL all-gather 7 x 33.5 MB in 0.758-0.769 ms =
  ~306 GB/s. Taps per 32,768-row pass per rank: 7/8 x 32,768 x 81,920 B = 2.35 GB -> 6.7-7.7 ms (not ~17 ms: that
  needs ~130 GB/s, which no judge line shows). Only the LAST part's share is exposed (the others travel under later
  parts): ~3.4-3.9 ms with two parts, ~2.3-2.6 with A3, ~3.4 for D's 49K passes. Plus the split-fc GEMM (2.75 TFLOP
  per 32K pass, ~4.6 ms, today serial after the pass) moves into the parts' idle time (power-cap discount 1/3).
  Total -4..-6 ms of ~800 ms: wave -0.5..-0.75% = **+0.3..0.45% score**. By the entry's own kill rule (< 6 ms
  per pass) the speed claim is mostly dead before tonight's line; the memory claim stands.
  Memory: taps block 2.68 GB (2.5 GiB) -> projected 0.54 GB: -2.15 GB at 32K (x1.074 calibration), -3.2 GB at
  49K; the drafter's multimem buffer (`dflash.py:793-795`, `recommended_max_tokens(include_prefill=True)` = 537 MB,
  805 MB with D's flags, outside torch) can shrink to non-SP prefill sizes (<= 4,095 rows: 67 MB): -0.47 / -0.74;
  the whole fc on every rank: +0.59 GB (671 MB vs the 84 MB slice; decode keeps a slice VIEW of it). Net about
  **-2.0 GB (32K passes), -3.35 GB (D)**: with D, 6b pays for D's whole +3.3 GB.
(e) Lossless: stock's path is real and batch-shape dependent. Stock builds `nn.Linear` (the split fc is our env
  `SGLANG_OPT_DFLASH_SPLIT_FC`, default on; DFlash2 does not override `project_target_hidden`, 1303-1360), i.e. a
  cuBLAS BF16 GEMM with fp32 compute under torch's default `allow_bf16_reduced_precision_reduction=True` (no SGLang
  file sets it); cuBLASLt picks the algorithm per (M, N, K), so a token's projection depends on its chunk (stock:
  16,384, remainders, 753-row later turns). Nothing batch-statistical: `hidden_norm` is RMSNorm per row (800). Only
  risk above rounding: with M = 1,366-2,048 and K = 40,960 cuBLAS may pick split-K with BF16 partial sums under that
  default; switch the reduction off around the projection as PL9q9 does for its BF16 experts (fp32 by construction).
(f) Smallest form (~1.6-2 KB; PL9q9 has 368 B: cut kernel comments): `dflash.py` - the fc as a full replicated
  weight, decode through a column-slice view + the gatherer (unchanged numerics), `project_rows(x)` = hidden_norm
  (F.linear(x, W)), gatherer sized `include_prefill=False, floor=4096`; `muse_spark.py` - a setter for a projector,
  called on the shard in `run_part` (1701-1702) and before `sp_exit_gather` (1798-1802); `dflash_worker_v2.py` -
  set the projector at init, and at 1929 skip `project_target_hidden` when the width is hidden_size (8,192), not
  5 x 8,192. Kill tests: memory - `rig/analysis/alloc_replay.py` on a PL9q9 three-part / D recording with the 80 KB
  per-row class replaced by 16 KB (CPU); correctness - a pair with the numeric draft-pool comparison
  (`tests/cmp_kv_numeric.py`): target KV identical, draft pool <= 1 bf16 step, answers equal.

### 2. Nov 20 stack: D + R = 2 + 6b, then rows 3-4 if 6b lands; unread work first if the user says yes
| piece | GB (reading) | score | per GB / risk |
|---|---|---|---|
| D instead of A3 | +3.3 (replay 22:03) | +1.0..2.0% (note D below) | 0.3-0.6%/GB; flags only, judge-new |
| 6b | -2.0 / -3.35 with D | +0.3..0.45% | frees memory; 2 KB of new code in the worker |
| rows 3-4 | +3.4 | +0.58% (H200-scaled deltas) | 0.17%/GB; low (pl65) |
| unread work | <= 0 | +2.8..3.2% | needs the user (RULES "skipped work"); 14 KB over the cap |
| halves | 0 | +2.0% only at H_formula <= 1.0; Nov 17's lines give 1.6-2.4 | ~0 expected |
- Note D: the sim has D 6.19 = A3 6.18 without part costs, but A3 runs x1.5 parts per row with a true host cost of
  ~4.6 ms against ~5.1 ms of GPU per part-layer (pl54 x1.53 with lending), D ~6.4 ms; and 48 vs 72 pass ends a wave.
- Memory path: -5.4 (q9, A3, R = 2) -> D +3.3 -> 6b -3.35 -> rows 3-4 +3.4 = about **-2.1 GB** (limit +2): D + R4 +
  6b = +1.9..3.0% over Nov 19. Without 6b: D + R = 2 (-2.1) or A3 + R = 4 (-2.0), not both.
- Order on Nov 19 (rig free): (1) ask the user about unread work at once (largest piece; its 14 KB diet and audit
  are the longest job). (2) 6b: build, replay with the taps class replaced (CPU, first: it decides whether D + R4
  fits), pair on the BF16 rig model with three parts + lending + pull. (3) D + R4 + 6b soak and judge shape at the
  rig's scale, cold cache, one-part remainder (as pl66). (4) Re-anchor the calibration on Nov 19's readings;
  candidate only if its predicted reading <= -1.5 GB. (5) Fresh audit of the delta + flags.

### 3. What a new tree or load choice breaks in the reading of the judge runs
- Check loads: tonight's checks run at 4, 16 and 32 users; Nov 19 moved to 1, 4 and 32 for the cold 1-user rung
  (log 22:14).
- PL9q9's load line prints only "N B from each peer in X ms (least of N ranks)" (`layernorm_sp.py:261-264`). The
  host regexes of `read_nov18.py` then match nothing: harmless for tonight (PL9q1 prints
  the old form; `three = bool(hosts) and ...` is False when absent), but any Nov 20 rule needing H (halves) must
  read the Nov 18 lines, not Nov 19's.
- A 1-user check runs three repetitions, like the scored 1-user rung (check JSON `vs_stock.note`).
  The 16-user check tonight is ONE repetition (same note) against PL5's three in `read_nov18.py` REFS.
- Board: it keeps the best run and the current best (2.607, Nov 17) read +13.5 GB, flagged.

### Checked and dropped this round
- "The taps gather is the pass's largest exchange": per part and layer the attention input, o_proj partial, expert
  input and expert partial move ~0.7 GB in per rank (~43 GB per 16K part over 62 layers); the taps are ~1.2 GB per
  part once. Largest single call, ~3% of the exchange volume.
- Projecting each tap as it is captured (fc is linear: sum of five K = 8,192 GEMMs): frees the five shards early
  but changes the summation order for nothing measurable; the one GEMM per part is simpler.
- Keeping the split fc and exchanging taps all-to-all: each rank still needs every row for its columns: no saving.

## Round 5 - Nov 18 03:46 UTC

Read: log Nov 18 00:07-03:37; judge JSONs + startup logs 61fae6f0 / cc7eaf9b / 0bfb9276 / 04114142 against c9a1ca70 /
aa2ca788 / 20b00bdf / e9e77289 (and 724b81b5, b85da425, e4fc66f2, b1e617ef, 2a1c4831 for the unpipelined trees);
snap-PL5 vs snap-PL9q1 `layers/layernorm_sp.py`, `layernorm_sp_pipeline.py`; ran `analysis/score_predict.py` (CPU).
Wave unit below: first-turn TTFT p90 / prompt position (28.9 at 32 users, 12.9 at 16) / 280.6 layer-chunks per
prompt = ms per layer per 16,384 rows.

### 1. The "unexplained 2-3%" is mostly node + trims + acceptance noise; the 9-series exchanges are ~0 +- 1%
- Node: stock's own frontier points tonight are 0.3-1.0% below Nov 17's (c4 9,887 vs 9,915; c16 12,298 vs 12,408;
  c32 12,638 vs 12,758; judge `frontier.points`). On the ratio basis (node removed) PL9q1 vs PL5 is -2.2 / -3.2 /
  -1.6 / -1.5% at 1 / 4 / 16 / 32 users, not -2..-3% raw at every load.
- Trims: ~2 per large pass, each = device sync (no loss) + an empty pipeline to refill + re-mapping 2-8 GiB (cudaMalloc
  2.3 ms/GiB on the host, GPU idle: log 02:33): ~10-15 ms of idle a trim = 2-2.7% of a ~1.1 s pass. Wave share 60% at
  32 users -> -1.2..-1.6% of throughput; 33% at 4 users -> -0.7..-0.9%. That covers the 32-user ratio gap (-1.5%,
  scored) and most of the check-vs-check gap (-2.7%: x2.517 vs x2.588 on two nodes, stock equal 12,748 / 12,758).
- Acceptance: 4-user rung 4.1 (PL5) vs 4.0 (q1 check) / 3.9 (q1 scored); 1 user 4.1 vs 4.0 (`rungs[].acceptance`).
  Greedy outputs differ from stock in 3-5% of positions (agreement 0.95-0.97), so continuations and the drafter's
  acceptance vary run to run: -2.5..-5% tokens per step x decode share 52% = -1.3..-2.6% at 4 users. That is the
  4-user residual (decode p50 196.5 vs 199.5, -1.5%); noise, not the tree.
- Flag change part-tokens=16384 vs min-tokens=32768 (`snap-PL9q1/.../layernorm_sp.py:240-254, 392-404`): 32,768-row
  passes are two 16,384-row parts in both; the lone prompt's 8,624-row remainder is one part in both; only passes of
  20,480-32,767 rows differ (PL9q1: 16,384 + remainder >= 4,096 pipelined; PL5: one unpipelined pass): rare
  (later-turn batches above 20K rows only when > 27 users' turns align at 32 users). Not the cause. `keep_part_order`
  never triggers with equal parts (log Nov 16 19:56); staggered admission is off for two parts (`pipeline.py:46-50`).
- Host tier off: should have HELPED (rig -2.6% TTFT, Nov 15) unless its D2H copies were already hidden on the judge;
  no sign either way. Startup is 50 s faster without it (scheduler_e2e 200 vs 255 s: the 115 GB of pinned host pools).
- Startup oddity, not a cause: graphs "deduped to 287 execs" on some runs (0bfb9276, c9a1ca70, fe6bf0cd; prefill graph
  memory 2.52 vs 3.22 GB, verify 0.20 vs 0.33) and 2,646 on others; decode p50 is equal across both kinds.
- Ranking: trims (32 users) > acceptance noise (4 / 1 users) > node > 9-series (unresolved, <= ~1%). Separating
  check: PL9q9 with TWO parts at 32 users (tonight's flags, R = 0), read as `vs_stock.at_stock_point` against
  tonight's x2.517 and PL5's x2.588: >= x2.57 = trims were the loss; <= x2.53 = the 9-series costs. Nov 19's
  32-user check cannot separate them: it adds A3 and two rows (model below: A3 alone is -3.6..+2.4% there).

### 2. Wave model: an exposed per-exchange latency fits; then D wins under every hypothesis, A3 does not
- Judge waves (ms per layer per 16K rows): M 10.36 (32u, no lending, unpipelined); R 10.56; S2 9.64 (lending);
  U 9.25 (+ replicated o_proj); V9 9.36 at 16 users (~9.0 at 32: M and PL5 run 3-5% slower at 16); PL5 8.48 (two
  parts); PL9q1 8.98 / 8.90 (check / scored). Simulator (H100 shapes, link-rate exchanges, no fixed latency):
  two parts 6.86, A3 6.18 (+0.2 part costs = 6.38), D 6.19. Two parts recover 0.5-1.2 ms of the unpipelined
  trees, not the 2.8 the simulator promised.
- Model P (all slack scales with the simulator, judge = 1.24 x sim; power stretch +3.5% at the higher duty): A3
  8.20 (-3.3%), D 7.94 (-6.4%) against two parts.
- Model X (compute = sim x 1.12 for long-context attention and the cap, plus an EXPOSED latency g per exchange,
  5.4 exchanges per part-layer): two parts fit g = 0.15 ms, which is the judge's own one-byte exchange (0.149 ms,
  20b00bdf startup log). Then A3 = 7.40 + 8.1 x 0.15 = 8.62 (+1.6%), D = 7.18 + 5.4 x 0.15 = 7.99 (-5.8%). With
  g = 0.29 (e9e77289's line): A3 +6%, D -5.4%. D has the same exchanges per row as two parts and more cover, so it
  gains in both models; A3 adds 1.5x the exchanges per row and gains only if parts hide latency.
- Throughput: 32 users (wave ~60%): A3 +2.0% (P) / -1.0..-3.6% (X); D +3.5..3.8%. 4 users (wave ~33%; D also
  pipelines the lone prompt's remainder: 49,152 + 25,008): A3 +1.1 / -0.5..-2%; D +2..2.5%.
- Reading Nov 19's 32-user check (q9 + A3 + R = 2): without A3, ~32,850 (32,081 x 1.024: q9's trims and BF16 path
  1.8-2.2%, two rows 0.4%). P predicts ~33,550; X ~32,590 (g = 0.15) or ~31,670 (g = 0.29). Rule: >=
  33,300 -> parts hide latency (Nov 20: D, or A3); <= 32,600 -> exposed latency (Nov 20: D or two parts, never A3).
- Kill test (CPU, minutes): `rig/analysis/async_sp_sim.py` with a fixed 0.15 / 0.29 ms added per exchange on the
  critical path, at two parts / A3 / D: if it does not reproduce PL5's 8.48 within 5% at two parts, model X is wrong.
- A3's expected value is ~-0.5% under 40 / 60% odds for P / X; two parts + R = 2 is ~+2.4%; D needs a judge check
  first.

### 3. The "4" ratio reads mostly our 16-user point; lifting the lowest ratio is not special
- Elasticities on tonight's base (2.552, `score_predict.py --base logs/judge-04114142.json --scale U=1.10`): 1 / 4 /
  16 / 32 users +1.1 / +4.2 / +2.3 / +4.9% (your 1.0 / 4.5 / 2.3 / 4.9: the 4-user one is 4.2 now). Split at 4
  users: per-user speed alone (+10%: 109.8 -> 120.8) +1.5%, throughput alone +2.6%; at 16 users +0.55% / +1.55%.
- The "4" ratio interpolates our 4- and 16-user points at stock's 56.0 tok/s/user with f = ln(109.8/56.0) /
  ln(109.8/38.7) = 0.645: +10% at our 16-user point lifts it +6.4%, +10% at our 4-user point +3.4%. But the score is
  a geometric mean: d ln score = mean of d ln ratio, so which ratio is lowest does not matter; per-load elasticity
  does, and 32 users (4.9) and 4 users (4.2) stay the levers.
- Cheapest lifts, in that light: (1) q9's trims and BF16 path; (2) two replica rows (decode 52% at 4 users,
  30% at 16); (3) layout D, which also pipelines the 16 lone prompts' remainders per 16-user repetition. Nothing
  flag-only beyond these. Note: Nov 19 checks 1 / 4 / 32 users, while the 16-user point drives 65% of the "4" ratio;
  a 16-user regression would show only in the scored run.
- Tonight's 4-user per-user speed fell more than its throughput against PL5 (-4.5% vs -2.8%): every user's first turn
  waits for the wave (TTFT p90 9.38 vs 8.90 s, +5.4%) and acceptance was lower: both say "wave + noise", not decode.

### Checked and dropped this round
- part-tokens vs min-tokens changing which passes pipeline: only 20,480-32,767-row passes differ; rare.
- Graph dedup (287 vs 2,646 execs) as a speed factor: decode p50 85.4 (dedup) vs 86.1 (no dedup) at 32 users, and the
  slow scored run had no dedup.
- 16-user TTFT as a wave measure: same tree reads 32.31 (check) and 33.75 s (scored), +4.5%: too noisy; use 32 users.
- Host-bound two-part passes: host per part-layer ~3-4.6 ms (pl54) against ~7 ms of GPU per 16K part-layer.

## Round 6 (Nov 18, ~07:00 UTC)

### (a) Verdict: the TTFTs cannot see a fixed cost per pass; the unpipelined trees put it at ~45 ms (-10..130)
- Chained loads cancel F exactly. Count passes up to the p90 request, in u = one 16K pass of rows:
  - 32 users: 131.6u + 65.8F (32K passes) against 131.5(u + F) (16K passes).
  - 4 users, pooled position 3.7: 16.8u + 9.1F against 16.8u + 17.5F.
  - F:u is 1:2 in every 32K count and 1:1 in every 16K count, so T4/T32 and T16/T32 do not depend on F.
  - Observed T16/T32: 0.466 / 0.468 (PL5 / PL9q1) against 0.452-0.461 (stock, d4af, B, E, M). That ratio, 1.013, is
    the pass quantization alone (1.016).
- No judge run changes the pass size at equal per-row cost. Every 32K run is pipelined and every 16K run is not, so
  F and the pipelining gain arrive as one number.
- The 1-user remainder is a lever only if prompts are exactly 74,160 tokens.
  - With exact lengths, a lone prompt is 3 passes against 2.263 chained (32K), and 5 against 4.526 (16K).
  - Fit over the five SP-era trees, T1 = T0 + k(C - Pc F) + Pl F with C = T32/29.06: best F = -40 ms. At F = 120 the
    residuals are -76 / -48 ms (32K) and +57 / +105 ms (16K), which excludes it at ~2.5 sigma.
  - But every judge JSON says `lengths: varied`, and T1/C = 1.41-1.48 in all seven trees, stock included. So the p90
    lone prompt is ~1.3x the mean (~95K tokens): 6 passes against 3, the same 2:1 ratio as chained. The lever falls
    to 0.17F. **The TTFT data cannot separate F.**
- The only judge data that bounds a generic F (one that also hits unpipelined passes, as SP0 was fitted) is the
  unpipelined lending trees: wave = compute + exposed exchanges + F/62.

  | tree (wave) | compute 5.97 / 6.6 / 7.2, exposure 2.0 | same, exposure 1.6 |
  |---|---|---|
  | S2 (9.64) | F = 104 / 64 / 27 ms | 128 / 89 / 52 |
  | U (9.25) | 79 / 40 / 3 | 104 / 65 / 28 |
  | V9 (~9.0 at 32-user scale) | 64 / 25 / -12 | 89 / 50 / 12 |

  - Central (compute 6.6, the 06:49 entry's 2.0 ms exposure): **F ~45 ms, range -10..130.**
  - F >= 100 needs the judge's compute at <= 6.0 ms per layer per 16K rows. That is the H100 twin's 5.97 with no
    power-cap or long-context penalty, yet reading 2 itself prices the pipelined layers at 7.0.
  - The S2/U trees also ran older, slower expert kernels, which pushes F lower still.
  - A cost that only pipelined passes pay is constrained by nothing on the judge.
- SP0 = 120 is not a measurement.
  - It was one of three grid points (70 / 120 / 200) in `b36/calibrate_joint.py`, with SP1 = (C16 - SP0)/16384. The
    first wave is therefore identical for every SP0.
  - It was chosen only through ~41 later-turn SP batches, via wall and TTFT, with a free FIX of 6.3 s. Losses were
    0.0067 (120) against 0.0070 (200); 70 appears in other members.
  - It was fitted on patch M (NCCL, unpipelined). Its 23:15 mechanism (5 collectives x 0.39 ms x 62 = 121 ms) died
    with the Nov 17 load lines: 0.061-0.145 ms, about 30 ms a pass.
- Even at 120 ms, reading 2 explains only part of the gap to the simulator's 6.9:
  - PL5: (8.48 - 6.9) x 124 = 196 ms a pass, of which 120 is 61%.
  - PL9q1: 258 ms a pass, of which 120 is 47%.
  - "Needs no layer loss" requires F ~200-260 ms.

### (b) If F is real: remedies ranked through ln S = .075 ln T1 + .264 ln T4 + .161 ln T16 + .5 ln T32
Walls per repetition are from Nov 18's rungs: 22.5 / 53.1 / 151.7 / 129.1 s at 1 / 4 / 16 / 32 users. "Passes cut"
counts the simultaneous wave plus each lone second-conversation first turn (3 passes at 32K). Score is shown
undiscounted, then x2/3 for the power cap.

| remedy | passes cut 1/4/16/32 | score F=100/120/170 (x2/3) | F=45 | memory |
|---|---|---|---|---|
| D 49,152 (3 x 16K) | 2/7/28/24 | 1.7/2.0/2.8 (1.1/1.3/1.9)% | +0.5% | +1.6-1.7 GB vs the current candidate (one row fewer) |
| 65,536 (4 x 16K) | 2/9/34/36 | 2.3/2.8/3.9 (1.5/1.8/2.6)% | +0.7% | taps +4.5 GB, no rows |
| remove the gap (first turns) | 6/22/85/73 | 5.2/6.2/8.9 (3.4/4.2/6.0)% | +1.6% | 0 |
(wall cut at F=120 per load: D 1.1/1.6/2.2/2.2%, 65K 1.1/2.0/2.7/3.4%, gap 3.2/5.0/6.7/6.8%)
- 65K over D: +0.2..0.7% only if F >= 100, for ~+1.9 GB more and no replica rows. Not worth building.
- "Host work between passes" as H-pass names it does not exist in this tree:
  - The default policy is FCFS (`fields/schedule.py`).
  - `calc_priority` matches each waiting request only if `supports_fast_match_prefix()`, which is False in every
    cache class.
  - `_touch_waiting_prefixes` runs on every 32nd call.
  - The adder loop (`scheduler.py:4204`) breaks after the 1-2 requests a pass takes.
- What can sit at a pass boundary: the host is pinned to the GPU by read-backs. Lending reads back on every layer,
  and layer 61's `_sorted_bf16_experts` calls `read_counts` (`.cpu()`, `muse_spark.py:1173`). So host work from
  layer 61's read-back to layer 0's first kernel is exposed:
  - layer 61's per-expert launch loop and the final norm and logits;
  - DFlash's target-hidden append;
  - `process_batch_result_prefill`, with a radix insert of up to 74K tokens;
  - `prepare_for_extend` for 32K rows, the attention metadata, and the entry scatter.
- S2/U were pinned at layer 60 and had all of layer 61 queued (~9 ms). PL9q9 queues only layer 61's experts, so it
  exposes ~5 ms more per pass: 73 x 5 ms = 0.4 s of 129 s (0.3%).

### (c) Contradictions in our own data
1. The 06:49 entry's "33.75 s over 32.8 passes" puts the 16-user p90 at position 14.5.
   - The pooled p90 of 3 reps x 32 first turns (16 together, 16 lone) sits at position 13.0 (12.9 with one rep).
   - That is 29.4 passes, or 1.15 s a pass: 290 ms outside the layers against 241 ms at 32 users.
   - A fixed cost per pass would be the same at both loads.
2. The two readings disagree on the unpipelined trees, and the data side with reading 1.
   - Reading 2 at F = 120 plus the shared 2.0 ms exposure puts S2/U/V9 at 7.0-7.2 + 2.0 + 1.94 = 10.9-11.1 ms.
   - Observed: 9.0-9.6.
   - Equivalently, S2 to PL5 (-1.16 ms) leaves the pipeline hiding only 0.19 ms of ~2.0 (10%). The twin replay had
     the pipelined 32K pass at x1.27 over synchronous 16K passes.
3. The 4-user split is unexplained.
   - T4/T32 is 0.129 / 0.130 in both 32K trees and 0.113-0.119 in all five 16K trees, stock included.
   - T1/T32 (0.048-0.051) and T16/T32 agree across the two groups.
   - F cancels at 4 users. A cost that grows with the queue (the H-pass mechanism) would split T16/T32 by ~4% and T1
     by 6-9%; neither is seen.
   - The pooled position (3.7) fits the 32K pair and the per-rep position (3.3) fits the 16K group. Something
     specific to 4 users differs, for example the queueing of the 4 lone second-conversation first turns. It moves
     TTFT, and at most ~1% of the 4-user wall.
4. A note on reading 1: only the 06:49 hand trace of the host's lead argues against it, and the log already records
   that.

### Top 3
1. **Nov 20 stays D + one row; do not build 65K.**
   - Robust under both readings. Reading 2's own share is +0.5% at F = 45 and +1.1..1.9% at F = 100-170
     (discounted).
   - Kill: none needed. Nov 19's readings decide between it and three parts, as the log says.
2. **Make pl76 measure GPU idle, not scheduler time.**
   - Measure on every rank, on the main stream: last kernel of pass i to first kernel of pass i+1 (nsys or CUDA
     events). Host work that queued GPU work covers costs nothing.
   - Arms: queue 0 against 15; lending on against off; 16K against 32K. Kill: < 15 ms per boundary at queue 15.
   - My prior that F >= 100 ms: ~15-20%. If F >= 50 ms, find it with py-spy between layer 61's read-back and layer
     0's first launch.
   - Expected value ~0.2 x 4% = ~0.8%. Any fix is Nov 20 only: PL9q9 has 368 B of room.
3. **Free reading aids for Nov 19's checks** (fits over the seven trees):
   - T1 = 0.196 + 1.401 x T32/29.06 (SP-era residuals within +-35 ms; PL9q1 predicts 3.676 against 3.68 observed).
     So PL9q9 at T32 ~70 s should read T1 ~3.57 s.
   - T4 = 0.1295 x T32 (about 9.1 s); a T4 off the line means the 4-user anomaly in (c)3 moved.
   - T1 more than 0.15 s above the line means the lone-only path costs something chained passes do not. That path is
     the unpipelined one-part 8,624-row remainder with lending and by-expert BF16, the one piece only the 1-user rung
     runs.

### Checked and dropped this round
- The 1-user TTFT as an F measure: dead because of the varied lengths.
- Fitting F from the 4 / 16 / 32-user ratios (it cancels by construction); a cost that grows with the queue (T1/T32
  and T16/T32 parity and the FCFS code rule it out); 65K passes (see (b)).
- A judge diagnostics line for pass gaps: the startup log is cut at "first request". Only the warmup passes (151
  tokens) are visible, and a synthetic large warmup costs startup time and bytes we do not have.

## Round 7 (Nov 18, ~08:15 UTC)

### 1. Nov 20 decision table (all on patch-PL9q9; values are expected score against tonight's scored run, S19)
Definitions:
- **W**: the mean of tonight's 32-user check and the scored 32-user rung (a check reads 0.3-0.7% below a scored rung).
- **M**: tonight's scored full-run memory reading. Never use a 32-user check for it. On Nov 18 the 4-user check
  (-6.6) was within 0.2 GB of the full run (-6.8), while the 32-user check read 2.8 GB lower (-9.6).

Row and gain value:
- Rows at constant pool add +1.70 GB of reading each.
- D vs two parts at "gains" (T32 +3.1%, T16 +2.5, T4 +1.7, T1 +1.2) = +2.5% score.

| tonight's W | D + 1 row | D + 2 rows | D, two 24,576-row parts | twoR2 (two 16K parts + 2 rows) |
|---|---|---|---|---|
| gains, >= 33,600 (~40%) | +0.6 (0.4..0.8) | +1.1 (0.7..1.4) | -1.5 (-2.5..0) | -1.3 |
| middle (~30%) | +0.6 | +1.1 | -0.5 (-1.5..+1) | -0.1 |
| level, <= 32,950 (~30%) | +0.6 | +1.1 | +0.8 (0..+3, ~35%) | +1.1 (+1.5 with 3 rows) |
| reading implied | M + 1.7 | M + 3.4 | M + 0..0.5 | M + 0.3 (-0.4..+0.9)* |
| allowed if (pred <= -1.5) | M <= -3.2 | M <= -4.9 | M <= -2.0 | M <= -1.8 |
| check that decides it | 4 users | 4 users | 32 users | 32 + 4 users |

*twoR2 against D: fraction 0.744 against 0.725 (+2.6 GB), pass peak -1.4..-2.7 GB (replay: two parts +9.2..9.6 GiB,
D +11.0..12.3), multimem -0.27. The pool stays ~3.0M because rows (-3.4 GB) are offset by the fraction raise and by
outboxes (+0.67 GB).
- Why 4 users decides rows: it is where rows matter most (T4 weight 0.264, +1.9% per row), and its check tracks the
  full run's memory. 32 users decides layouts: the wave carries 60% of it.
- The board keeps the best run, and the run-to-run noise is sigma ~0.8% (repeats: 32 users 0.3-0.7%, nodes 0.3-1.0%).
- If D fails tonight, choose by the cause:
  - memory over the cap: twoR2 (two-part pass memory sits 1.5-2.7 GB under D's; predicted -4.3);
  - a crash in the three-part baton or in 49K buffers: twoR2;
  - a crash in q9's BF16 by-expert path or the bound: Nov 18's configuration;
  - lower throughput: twoR2. If the loss was D's, q9 alone gives +1.6% and rows +1.1%: about +2.7% over Nov 18.

**Commit to these thresholds before the results:**
1. W >= 33,600 means gains; W <= 32,950 means level; anything in between counts as gains for this choice.
2. Rows by M: 2 if M <= -4.9; 1 if M <= -3.2; else none. At "level": twoR2, or twoR3 at 0.756 if M <= -3.5.
   - The third row is worth +0.4..0.5% more: the simulated largest expert count per rank goes 6.57 -> 6.28 at 1
     request and 12.95 -> 12.41 at 4.

### 2. What a replica row is worth (our numbers; no judge run has had rows)
- **Bench** (H100, real op, recorded routing, slowest of 8 ranks, table from 8,192 prompt rows; log Nov 16):
  - R = 2: -6.6 us (x0.913) at 1 request, -16.7 us (x0.882) at 4.
  - The CPU simulation's largest experts per rank, R = 0 / 1 / 2: 7.51 / 6.92 / 6.57 at 1 request; 14.32 / 13.55 /
    12.95 at 4. So R1 = 63% (1 request) and 56% (4 requests) of R2's gain.
- **Scaling to the judge:**
  - The judge's decode layer at 1 request has the slowest rank's experts at 57 us (Nov 16 anatomy) against 76 us
    on the bench: scale 0.75.
  - R1: -3.1 / -7.0 us per layer at 1 / 4 requests; R2: -5.0 / -12.5. Times 60 layers (rows skip the BF16 layers 0
    and 61), per step: R1 -0.19 / -0.42 ms, R2 -0.30 / -0.75 ms.
- **Steps and decode shares:**
  - 1 user: step 10.5 ms (Nov 18: p50 decode 381.9 tok/s at acceptance 4.0); decode is 60% of the wall.
  - 4 users: pure step 12-15 ms (the calibrated 12.7 + 0.77 x 3.4, scaled by the measured 10.5 / 13.5 at 1 user);
    decode is 52% of the wall.
- **Per load:**

  | load | R1 | R2 |
  |---|---|---|
  | T1 | +1.1% = +127 tok/s/GPU on 11,569 | +1.75% = +202 |
  | T4 | +1.5..1.85% = +290..365 on 19,643 | +2.7..3.4% = +530..660 |
  | T16 / T32 | +0.5 / +0.33% | +0.9 / +0.6% |

- **Score:** R1 +0.78%, R2 +1.38% (log queue: +0.65 / +1.2).
- **How sure:**
  - Fairly sure about the sign (~85%) and the memory cost (+1.70 GB each, exact by construction).
  - The size is uncertain: realization 50-100%, so R1 +0.4..0.8% and R2 +0.7..1.4%. Reasons:
    - The judge's decode critical path may be set by collective arrival skew rather than by the slowest rank's
      experts.
    - The table comes from one conversation's first lending pass.
    - The empty-table overhead (+0.2..1.0 us per layer) is paid anyway.
    - The 4-user step is not measured.

### 3. Risks that the audit and the 07:58 entry do not name
- **Multimem: covered by the 1-user check, with one edge.**
  - The buffer is built once at full size (768 MiB) at the first eager drafter call, so every check builds exactly
    what the scored run builds.
  - Its failure mode is the stock asymmetric fallback (log Nov 16 15:25): a rank whose `cuMemCreate` fails drops to
    NCCL alone, the others wait in the rendezvous, and the ladder hangs. That needs < 0.75 GiB free on one rank at
    the first 49K pass; the judge had ~20+ GB free after KV sizing.
  - New: if NVLS rounds the multicast size to its granularity, the buffer may be 1 GiB, which is +0.25 GB beyond the
    prediction. Harmless at -3.3..-5.6.
- **The 16-user rung is the least covered for memory.**
  - It has the most distinct remainder sizes: 48 lone prompts of varied length in the scored ladder.
  - In D, prompts of ~90-94K tokens (near the p90 of ~95K) leave 40,960-45,055-row passes. Their third part of
    4,096-8,191 rows takes the stock Triton BF16 path at 320 KiB/row (<= 2.5 GiB), at the pass end beside the 3.1-3.5
    GiB taps.
  - The 1-user check sees only its 6 prompts' remainders. Nov 18's 16-user check read 2 GB under the 4-user one, so
    the risk is low. It is still the one place where the peak can come from a pass no check runs.
- **Confound for Nov 20.** Tonight is PL9q9's first judge run as well as D's. A level W cannot separate "q9 +1.6, D 0"
  from "q9 0, D +1.6". The "level -> twoR2" rule holds either way: twoR2 carries q9 too, and it beats D + rows if D
  itself lost.
- **Cold start:** every check starts a fresh server; the 1-user check's ladder start equals the scored run's.
- **The scored-only 32-user rung starts with a cache full of finished conversations** (eviction while admitting 32 x
  74K). It was harmless on Nov 18 (scored 32,315 against the check's 32,081) at the same pool.

### 4. A flag-only idea worth > +1%: none found that is not in the queue or closed
- twoR3 (two parts + 3 rows at 0.756) is the only variant not in your list. It is worth +0.4..0.5% over twoR2, only
  at "level" and only if M <= -3.5. It is in the table.
- Checked and dropped:
  - Decode graph padding: the spec list captures 1-8 and even sizes to 32, so the cost is one request at odd batches
    9-31, under 0.3%.
  - `swa-full-tokens-ratio=0.10` to pay a row from SWA slack (frees 1.78 GB at 3.02M tokens): D raises the
    in-flight SWA demand (49K passes, and varied prompts up to ~130K held whole while mid-prefill). The margin
    falls to ~1.3x and the failure is truncated replies, for one row's +0.6%. No.
  - Larger draft blocks: Nov 12's 16-token check lost 4.6% at 16 users.
  - Rows paid from the KV pool: closed Nov 18.

## Round 8 (Nov 18, ~11:50 UTC) - red team of "nothing above +1% is left"

### 1. Pieces above 5% of some load whose floor is assumed, not measured
Shares are from log :4644 (wave / later-turn / decode): 1 user 25/8/60, 4 users 33/14/52, 16 users 50/19/30, 32 users
60/12/27.

| component | largest unproven piece | evidence | measured? |
|---|---|---|---|
| first wave | 1.3-2.0 ms per layer-chunk, judge 8.48-8.98 vs sim 6.7-7.2 (15-22% of wave) | :6066-6070 | no |
| wave energy floor | 43 s vs ~60 s; every FLOP priced at cuBLAS's 1.02 J/TFLOP | b91 (BF16 only) | not for FP4 |
| decode, 1-4 req | **4 collectives: 56 of 169 us/layer (~3.5 ms/step)**, 14 us each assumed | :4655-4658 | **never** |
| decode, fixed | expert op 8 us per call = 0.5 ms a step (4.7% at 1 user) | pipelining note | H100 only |
| decode, 16-32 req | streaming "~17 ms at ~3.3 TB/s"; 93% of H200 peak = ~12.5 ms | :4949-4951 | assumed |
| decode, outside | ~95 drafter kernels, ~245 us a step | ANATOMY.md, :662 | rig TP1 only |
| later-turn prefill | **~50 ms of each later turn** ("45-60 accounted, 100-120 implied") | b39 request_path | no |

- **Decode collectives:** CE5's load line "TP all-reduce of 131072 B ... us each" (:3184) appears in no judge startup
  log, so the :3336 decision rule (<= 8 us: leave; >= 12 us: fuse) was never applied. Literature: 3.8-8.9 us in graph
  replay (:3327). If they run at 8 us, ~1.5 ms a step is unaccounted elsewhere.
- **Proven floors are only two:** the decode expert stream (H100) and FA3 prefill attention (600-622 TFLOPS, :1408).
  Neither big unknown can be measured on the judge. The b99 census is the only local handle on the
  later-turn ~50 ms; collectives need 8 GPUs.

### 2. The "45 ms host" and the "~6 s unexplained"
- **45 ms is not a measurement.**
  - It is `b36`'s fitted TOK = 0.05 s plus the :1389 estimates. Only `/generate` with ids was measured: 19 ms on the
    rig (b39; :1369-1383).
  - **The route is unknown** (intel.md:5726). :2385's "the judge sends /v1/chat/completions" rests on the server's
    OWN 151-token warmup (`judge-04114142.startup.log:268-269`, before "fired up"; the log is cut at the first harness
    request). Patch-G's null result fits ids and chat equally.
  - Chat re-renders and re-encodes ~80K tokens every turn. The template cache is multimodal-only
    (`serving_chat.py:2203`). The in-tree analogue recommends the chat backend for agentic traces.
- **Test (CPU, ~10 min):** time `_render_and_encode_chat_template` (`serving_chat.py:2181-2345`) per turn of a
  recorded 13-turn conversation (Muse tokenizer and template). Kill if under 15 ms at 80K. Then RIG_SCHED_TIME on the
  rig with in-tree `--backend sglang` against `sglang-oai-chat`, 1 user.
- **The ~6 s (FIX) has no measurement either:** the docstring's candidates (sends, end tail, token count) were never
  tested.
  - The simulator used exact 74,160-token prompts and a 20-token output spread; the judge says `lengths: varied`.
  - Rerun `b86/sched_sim_pl.py` at 32 users with p90/mean ~1.3 first turns. If FIX disappears it is the end tail:
    low-batch decode, which rows help.

### 3. Memory as currency
A row is 1.70 GB, worth +0.6% by the bench (x0.5-1 on the judge). Load-time buffers shrink the KV pool 1:1, so a GB
taken off them is a row at constant reading and pool.

- **Pass bound** 224 KiB x 49,152 = 10.5 GiB (`layernorm_sp.py:422, 439-440`): the big lever once 6b is in (see 4).
- **Prefill graphs** 3.22 GiB at max-bs-prefill 2048 (2.52 in two checks).
  - Fit a + b x bs from stock (15.79 at 16,384) and ours: a = 1.42, b = 0.88 GiB per 1K rows.
  - Cap 1024 gives 2.32 (-0.9); cap 768 gives 2.09 (-1.1). That is 0.5-0.65 row, about +0.2..0.4%.
  - Single-request later turns (~760 rows) stay graphed; 2-request batches go eager.
- **Pull outboxes** 3 x 2 slots x 20,480 rows x 16 KB = 2.01 GB (`layernorm_sp.py:242-246`, `_SLOTS = 2` at
  `layernorm_sp_pipeline.py:152`). Two slots are needed; the tail headroom is 0.4 GB (0.24 row). No.
- **Multimem** 768 MiB, outside torch: 6b returns -0.74.
- **"Weight" over stock**: +3.15 GiB (judge `memory_usage.weight`). Inventory owed by step: M +0.42, S2 +0.85, V9
  +1.3, pipeline +0.5.
- **SWA slack** ~2.6 GB: ratio 0.10 frees 1.8, but D raises SWA demand (Round 7). No.
- **KV slack**: closed (eviction cliff).

### 4. PL9q11's arithmetic against pl70: the plan double-counts unless the bound moves with it
- **Plan:** live peak 9.1-9.75 -> ~6.1 GiB, ~3 GB of reading - 0.6 whole fc = two rows.
- **pl70** (wt-pl9v = q9 + 6b, D, judge rows; :5797-5810):
  - Live peak 186-192 -> 130-136 KB a row; fresh 32 users -2.97 GiB.
  - **Full ladder only -1.46 GiB** (+12.31 -> +10.85). Under the 224-KiB bound the cache keeps blocks across mixed
    pass sizes (22:52 entry), and the reading tracks the ladder (Nov 18: 4-user check within 0.2 GB of the full run).
  - Net at constant pool: -1.57 - 0.74 (multimem) + 0.6 (fc, fraction raised) = **-1.7 GB = one row, not two.**
- **BF16 threshold 4,096:** the worst tail pass falls 9.75 -> ~8.3 GiB live (pl86 arithmetic, :6227). That is under
  the 10.5 bound, so ~0 on the reading unless the bound drops.
- **Fix:** q9 ran at x1.17-1.2 over its live need; the same ratio on 130-136 gives ~160 KiB a row (7.5 GiB, -3.0 GiB).
  - Kill (CPU): replay wt-pl9w's recording at 192 / 160 / 144 KiB with `alloc_replay.py`.
  - Reject if trims return by the hundred (pl74) or the ladder peak is not >= 1.5 GiB under +10.85.
- **Rows by M + 1.70R <= -1.5:**

  | M | q9 | q11, bound 224 | q11, bound ~160 | + graph cap 1024 |
  |---|---|---|---|---|
  | -3.3 | 1 | 2 | 3 | 3 |
  | -4.45 | 1 | 2 | 3 | 4 |
  | -5.6 | 2 | 3 | 4 | 4 |

  - q11's delta is predicted, not measured: take one row fewer under the audit's <= 0 rule.
  - R1 -> R4 is +0.7 -> +2.0% by the bench, so the stack is worth +0.6..1.3%, **only with the bound change.**

### 5. Ideas not in the closed lists, ranked
1. **Ship the bound with 6b.**
   - Change: PL9q11's constant 224 -> the replay's pick (~160 KiB). 0 bytes, one constant.
   - Hypothesis: the ladder peak follows the live need only when the allowance follows it too.
   - Gain: at M ~ -4.45, rows 2 -> 3 (+0.4..0.6%), or -> 4 with the graph cap (+0.9..1.2%).
   - Kill: the replay above. Risk: trims if set too low.
2. **Chat-route encode cache.**
   - Hypothesis: if the harness posts `/v1/chat/completions`, each turn's re-encode (X ms) sits on the closed loop at
     1-4 users. X = 30 / 60 ms gives 1 user +3.2 / +6.4%, 4 users +1.4 / +2.7%, so score +0.6 / +1.2%.
   - Exact by construction: segments are encoded independently (`parallel_prompt_encode.py:430-447`). ~0.5-1 KB.
   - EV ~0.5 x that = +0.2..0.6%. Kill: the CPU timing in 2.
   - Unranked higher because our logs cannot tell the route.
3. **Prefill graph cap 1024** (flag): ~0.9 GiB = 0.5 row, +0.2..0.4% net. Only with 1. Kill: the rig's
   `memory_usage.graph.prefill` at both caps, plus the simulator's count of 769-2,048-row passes.
- Not ranked: decode collectives (queue #6, no 8-GPU number possible); the 8-us fixed expert call (kernel work).
- **Verdict:** no flag-only item clears +1% alone, so your conclusion holds with one amendment. The memory stack
  feeding rows (bound + 6b + graph cap) is the only remaining route past +1% beyond D, and PL9q11 as planned realizes
  about half of it.

## Round 9 (Nov 18, 13:33 UTC)

### 0. The allocator question, answered with a CPU model of torch's caching allocator
- Model: best fit, split, coalesce, segments rounded to 2 MiB, no release unless trimmed, run on the rig recordings
  with sizes x2 (`/tmp/b9/simalloc.py`, `fixes.py`, `soft.py`, `sortwin.py`; CPU only; copy them before a reboot).
  - Calibration: mq11D's first full pass from an empty cache reads 8.87 GiB reserved for 6.36 live. The GPU replay
    measured ~8.8 for 6.4 (log 13:13).
- The +2 GiB has one cause. The Marlin call in stock `muse_spark_fp4_moe.py` (base line ~440; wt-pl9w 485-490)
  allocates `cache2` (M x topk x 4096, 1 GiB at 16,384 rows) BEFORE `cache13` (M x topk x 8192, 2 GiB).
  - Between layer-parts, a 256 MiB or 128 MiB block lands in the free 1 GiB hole.
  - The next layer-part's 1 GiB request then takes the 2 GiB hole (best fit), and its 2 GiB request maps a new
    2 GiB segment. In mq11D this happens at event 1228, the third layer-part.
- **Largest first** (allocate `cache13`, then `cache2`) takes **-1.00 GiB in 8 of 8 no-trim cases**: mq11D and mq9D,
  ranks 1 and 2, fresh pass and the 13-pass recorded sequence (fresh mq11D 8.87 -> 7.87; sequence 13.52 -> 12.52;
  mq9D 12.62 -> 11.62).
  - Sorting every run of consecutive allocations largest-first gives exactly the same numbers. No other ordering
    in the pass is worth anything.
- Nothing of <= 10 lines reaches 1.5 GiB in the model:

  | change (mq11D, fresh pass) | reserved |
  |---|---|
  | none | 8.87 |
  | private pool, blocks >= 1 GiB | 10.04 (the 5.23 GiB of other live data loses the 2 GiB hole) |
  | private pool, >= 768 MiB | 9.29 |
  | private pool, the 1 GiB class only | 8.87 |
  | one merged 3 GiB block | 9.87 fresh, 9.89 on the sequence (chaotic) |
  | 768 MiB rounded up to 1 GiB | 9.12 |
  | one-off sizes rounded to 128 MiB | 8.95 |

- Under the soft bound the model is less clean:
  - mq11D, the Nov 20 line: -1.0 / -1.24 / -0.89 GiB at 10.5 / 9.0 / 8.25 GiB budgets, with trims 1 / 6 / 7
    against 1 / 6 / 16.
  - mq9D at 9.0: **+1.8** (a trim in mid-pass reshuffles the segments).
  - So only the GPU replay can prove it.

### Top 3

**1. Swap the two allocations of the Marlin MoE call (largest first), then retune the pass bound**
- (a) Hypothesis: allocating `cache13` before `cache2` lowers PL9q11c's ladder peak at its 192 KiB bound (+10.3..+10.7
  GiB, `research/b98/replays-D.txt`) by >= 0.8 GiB with no more trims. With the swap, a fresh pass (7.9) fits under
  a 176 KiB bound (8.25 GiB).
- (b) Gain:
  - -1.0 GiB is -1.07 GB of reading. Rows are quantized at 1.70 GB (Rule 3, log 12:32), so P(+1 row) = 1.07 / 1.70
    = 0.63.
  - A marginal row (R2 -> R3) is worth +0.4..0.5% by the bench (Round 7 section 2), x 0.5-1 realization, so ~+0.3%.
  - EV = 0.63 x 0.3 x 0.6 (replay confirms) = **+0.11%**, or ~+0.2% if the bound can also come down a step.
  - It does nothing when M already allows R3, the cap of Rule 3.
- (c) Kill:
  - Add `--largest-first` to `research/b105/alloc_replay_ac.py` `Replayer.run`, about 8 lines: buffer the allocs
    until the next free and issue those >= 16 MiB in descending size (my `sortwin` transform).
  - Rerun the 24 lines of replays-D (mq11D / mq9D x soft 10.5 / 9.0 / 8.25 x 32 users once and the ladder x3, seeds
    1-3, ranks 1-2).
  - Kill if mq11D at soft:9.0 is not >= 0.8 GiB lower in >= 5 of 6 ladder lines, or trims rise.
  - Then a rig pair (q11c against q11c + swap). It should be bit-identical: only addresses change, Marlin runs
    with `use_atomic_add=False`. Compare against q11c's own run-to-run noise (the stock Marlin nondeterminism note).
- (d) Bytes: a new hunk in a stock region of `muse_spark_fp4_moe.py`, ~0.9 KB (5 lines removed, 1 line
  `cache2 = hidden_states.new_empty((num_tokens * topk, size_n))` added after `cache13`, 11 lines of context). No
  existing hunk lies within 6 lines (the nearest are stock 233-275 and 517+). The patch has ~160 B of room, so
  ~0.75 KB must be condensed by the identity-checked prose tools.
- (e) Not closed. The 13:18 entry ("no cheap fix") weighed size classes, max_split_size and trims, not the order
  of the two blocks.

**2. A 4-user check of PL9q9 + D + 2 replica rows at 0.7498 (flags only)**
- (a) Hypothesis: the rows' bench gain shows up on the judge. Decode p50 at 4 users rises by >= +2.8% (half of
  the predicted +5.6%: -0.75 ms of a ~13.5 ms step, Round 7 section 2) against tonight's scored 4-user rung, and
  the rung by >= +1.4%.
- Readout (pre-commit it):
  - Realization rho = ln(p50_dec(check) / p50_dec(scored 4u)) / 0.056. Decode p50 noise is ~0.7%: PL9q1's check
    and scored run read 197.9 / 196.5.
  - The rung effect is ln(C4 / S4) + 0.019 (PL9q1's 4-user check read 1.9% under its scored rung, 19,280 against
    19,643).
  - Memory: this check's reading - 3.40 GB is tonight's 4-user M. Rows are exact by construction, so the check
    still predicts tonight's full run, the job the 4-user check does now (log 12:32, Rule 2).
  - Fast-path baseline: later-turn TTFT p90 at 4 users (0.181 s scored on Nov 18). This lets Nov 20's check see
    whether the `/generate` fast path takes ~10 ms off it.
- Nov 20 rule: rho >= 0.5 -> R by Rule 3 (R3 allowed only if that tree ran R3 on the rig); 0.2-0.5 -> R1;
  < 0.2 or the check failed -> R0.
- (b) Value is information: it gives the only judge reading of rows at the load where they matter most (T4 weight
  0.45; R2 +2.7..3.4% of the 4-user rung).
- Cost: Rule 1's 4-user term falls back to the scored rung alone. sigma of Delta goes from ~0.43 to ~0.48 points (w =
  0.10 / 0.45 / 0.23 / 0.49, 0.8% per reading). Against D's expected Delta of ~+3% that does not flip the decision.
- (c) Kill, before the check:
  - pl80 (D + 2 rows on PL9q9) already ran clean on the rig.
  - Needed: a fresh audit of the flag diff (one `--set` pair).
- (d) 0 bytes.
- (e) Not closed. The 12:24 idea put rows into the scored run tonight. This keeps them out of the scored run.

### Checked and dropped this round
- **Acceptance-corrected Delta** (correct each rung by s_dec x ln(acc / acc_ref), since D and q9 do not change
  acceptance).
  - It fails on our own pairs. Raw PL9q1 scored / check log ratios are +1.87 / +1.98 / +0.73% at 4 / 16 / 32
    users. Corrected (acceptance 3.9 / 4.0 / 4.1 against 4.0 / 3.9 / 4.0) they are +3.19 / +1.22 / +0.06%: the
    spread grows from 0.69 to 1.58 points.
  - Acceptance printed to 0.1 is too coarse to use.
- **Trims only at pass-size transitions** (to read the fresh-pass 8.8, or 7.9 with idea 1).
  - Cost: ~16-32 lone first turns per 32-user rep, and every first turn at 1 and 4 users, at 10-25 ms each.
  - That is about -0.3..-0.6% of score against one row's +0.4..0.6%. Net ~0.

### What I would NOT do
1. **Do not ship `SGLANG_SPEC_TP_SYNC` "rng" (piece C) on Nov 20.**
   - Its +0.14% (40-80 us a step) is below anything a judge run can resolve.
   - Its failure: one rank accepts a different number of draft tokens. That needs any bitwise difference in the
     final hidden state across ranks: rank-local paths stock never had (lending, replica moves, by-expert BF16)
     feeding an all-reduce whose result is assumed, not proven, to be bitwise identical on 8 real GPUs.
   - Then KV positions and the next collective's sizes diverge, and the run hangs or runs on with garbage.
   - Only a long run on 8 real GPUs can show it. The planned consensus test (>= 20,000 calls) runs every rank on
     one H100, and Nov 16's U hung only in its full run, after passing a check.
2. **Do not stack rows' first judge exposure with PL9q12's new code in one candidate.**
   - Rows + lending + three parts on 8 real GPUs have never run together (the 8-rank rig runs had no lending).
   - If one Nov 20 check fails, nobody can tell which piece failed, and the day's rows go with F1 / fast path / 6b.
   - Idea 2 removes this for 0 bytes.

## Round 10 (Nov 18, 18:16 UTC)

### Q1. Which branch ends last on a judge rank (one verify layer, H200, TP8)
Sources:
- `research/b88/REPORT.md`: H100, the judge rank's router shape (256 x 8192 fp32), L2 evicted, decode-like duty.
  Stock router 8.93 us at m = 8 (TF32 cuBLAS + reduce), 14.14 us at m = 32 (split-bf16, five kernels).
- Kernel track, `okc-history/repo/muse_bf16_proj/README.md` section 4 (judge H200, SGLang column):
  - router m = 8 / 16 / 32: 26.21 / 14.88 / 15.30;
  - unpooler slice at m = 8 (8.4 MB, the same bytes as our pooler slice) 7.10;
  - full pooler at m = 128 / 256: 25.95 / 30.43.
- The m = 8 reading of 26.21 is stock's `F.linear` on fp32 (m = 16 / 32 match split2, m = 1 the FP32 GEMV). At 3x
  the H100 TF32 time, the kernel harness most likely ran full FP32. The server forces TF32 for Muse
  (`overrides.py:315-317`), so the judge is in the ~9 us class. I keep a 10% tail for "cuBLAS is slow at m = 8 on
  the H200 anyway".
- Collective cost from the judge's 147 us layer at 1 user:
  - 147 = 63 (QKV 14.6, attention ~8.5 average, o 6.6, boundaries 8, unpooler slice 7.1, gaps ~6) + experts on
    the slowest rank (55-70) + pooler slice and norm (13.5) + 4X.
  - So X = 2..7 us per collective, rank skew included. Literature: 3.8-8.9.

| branch | 1 request (8 rows) | 4 requests (32 rows) |
|---|---|---|
| R: router GEMM (+ reduce) | TF32 7-9.5 | split2 14-15.5 |
| R: routing kernel (256 experts) + gaps | 4-6 | 4.5-6.5 |
| R: contention with the slice GEMM | 0-3 (the slice is 8x smaller than at TP1, so little starvation) | 0-3 |
| **R** | **12-18 (15)** | **18-24 (20.5)** |
| P: slice GEMM [m x 8192] x [512 x 8192] | 5-8 | 6-9 |
| P: multimem all-gather, skew included | 2-7 | 4-9 |
| P: torch pre-expert norm + gaps | 7.0 | 7.8 |
| **P** | **14-22 (18)** | **18-26 (22)** |

- **P(pooler branch critical):** 0.75 at 1 request (0.85 under TF32 x 0.9), 0.6 at 4 requests, ~0.75 at 16-32 requests.
  From 32 to 256 rows split2 only grows 15 -> 17.6 us, while slice + gather + norm grow faster.
- **F1's gain** is E[min(saving, max(0, P - R))]:
  - ~2.5 us per layer at 1 request (2.0-3.3; 0 in the FP32 tail);
  - ~1.8 at 4 requests (of 4.8);
  - ~2.3 at 16-32 requests (of 3.1-3.5);
  - plus ~22 us a step outside the layers at every load.
- **Score:** sum over loads of (62 g + 22) / step x decode share x weight:
  - 1 user: 1.7% x 0.60 x 0.10 = 0.10;
  - 4 users: 1.0% x 0.52 x 0.45 = 0.23;
  - 16 users ~0.06; 32 users ~0.07.
  - Total **+0.45% (range +0.15..+0.9)**. Cross-check: ~165 us of a 10.5 ms fixed step x 0.34 = +0.53%. Your EV of
    +0.5% stands. With the router branch critical everywhere it still keeps ~+0.15% (the final norms, plus 16-32
    users).
- **If the router chain is critical, nothing of <= 150 B or flag-only has positive EV:**
  - Issue order is already router-first (`muse_spark.py:969-983`). The pre-expert norm already runs before the
    join (`:1015-1025`).
  - `--enable-tf32-matmul false` sends m <= 8 to full FP32 (~26 us) and moves near-tie routing: worse.
  - High-priority side stream (`torch.cuda.Stream(priority=-1)` at `:798` / `:1453`, ~12 B):
    - graph nodes keep stream priority only under `cudaGraphInstantiateFlagUseNodePriority` (not verified for
      torch 2.14);
    - it slows the pooler branch, which is critical ~75% of the time.
    - EV <= 0.
  - `want_packed=False` at `:982`: one 64-int store, < 0.3 us.
  - split2's `acc +=` folded into an addmm epilogue: ~2 us at >= 9 rows, but not bit-identical (split-K reduce
    with beta = 1). Only pays if the router is critical: +0.03% EV.
  - The one real lever is wt-proj's kernel (-2.7 us at m = 8, -6.4 at m = 32 on H100, 14 KB): out.

### Q2. Reading the Nov 20 checks against tonight's (same load, same layout)
Noise, from Nov 18 (same tree, check against scored run):

| field | 4 users | 16 users | 32 users |
|---|---|---|---|
| tput | +1.9% (systematic; cancels check against check) | | +0.7% |
| dec50 (`tok_s_per_user_p50`) | -0.7% (197.9 / 196.5) | +4.1% (reps 1) | +3.9% (reps 1) |
| TTFT first p90 | -0.2% (9.394 / 9.376) | | -0.9% |
| TTFT later p90 | -12 ms (0.193 / 0.181) | | |

- Memory: the 4-user check read -6.6, the full run -6.8.
- 1 user has scored rungs only, with spread 0.104 (PL9q1) and 0.061 (PL5). It is the first rung after startup, so
  rep 1 carries the cold start.

**(a) Rows + F1.** s(L) = ln(dec50_20(L) / dec50_19(L)).
- Expected at 4 users: **+6.5% (+4..+9)**.
  - R3 takes -0.9 ms of 13.5, i.e. +6.7% x rho (0.5-1).
  - F1 +1.0 (0.3-2.3); rng +0.4.
- Expected at 1 user: **+4% (+1..+7)**.
  - Rows take -0.25..-0.43 ms of 10.5, x rho.
  - F1 +1.7 (0-3.3); rng +0.5.
- 32 users: +1..+2%, below its 2.4-4% noise, so unusable.
- No acceptance correction unless |delta acc| >= 0.2: no piece changes target numerics, and the 0.1-step print
  widened the spread in Round 9.
- **HURTING: s(4u) < +1%** (sigma of the difference ~1%).
- Splitting it:
  - s(4u) >= +3% with s(1u) < +1%: F1 is off the critical path. Harmless.
  - s(1u) >= +2% with s(4u) < +1%: rows do not realize at 32 rows.

**(b) Fast path.** d = ttftL_20(1u) - ttftL_19(1u).
- Expected **-11..-18 ms**:
  - fast path -8..-10 (13-15 -> ~4.5 ms host);
  - rows -3..-8, because the help text puts them in every forward of <= 1,024 tokens, including a lone later turn;
  - F1 -0.3.
  - So 0.155 -> ~0.14 s.
- Noise is ~5-8 ms per reading: one draw cannot confirm the fast path.
- **HURTING: d > +15 ms.** The fast path can only remove host work, so a rise points at rows' moves in later-turn
  passes or a first-use compile. Read the 1-user spread with it.

**(c) 6b.** r(L) = ttftF_20(L) / ttftF_19(L).
- This is the cleanest piece-specific reading. First-turn SP parts are 2,048 rows a rank: rows (<= 1,024 tokens)
  and F1 (<= 1,536 rows) do not act there. So r isolates 6b + the 160 KiB bound + by-expert BF16 from 4,096.
- Expected:
  - 6b drops the end-of-pass taps gather: 7/8 x 80 KB x 49,152 rows = 3.4 GB a rank, 8-12 ms if exposed.
  - **1 user 0.992-0.997; 4 users 0.990-0.995.**
- Noise: 4 users 0.2%; 1 user unknown (a p90 of 12 deterministic first turns: guess 0.5%).
- **HURTING: r(1u) > 1.01**, and better **r(4u) > 1.005**: 6b, or trims under the lower bound, cost time.

**(d) Memory per row**, from three fields of the check JSON:
- **Static:** (weight_20 - weight_19 - 0.55) / R, with `memory_usage.weight` = 73.004 on Nov 18 and 0.55 = 6b's
  whole drafter fc.
  - Expected **1.58** a row. If the rows load after the weight line, the same amount shows as a lower
    `startup_available`.
  - HURTING: > 1.75.
- **Pool:** token_capacity_20 / token_capacity_19.
  - Expected 1.00 +- 0.01: the fraction step +0.0116 R + 0.004 pays the rows and the fc.
  - HURTING: < 0.97 (< 2.93M tokens, half the margin over the 2.75M +- 0.09M need).
- **Peak:** M20(L) - M19(L) = 1.60 R - 0.08 + dpass, with dpass -3.00..-3.26 in D.
  - R3: **+1.46..+1.72** (+-0.3).
  - HURTING: > +2.45 at 1 or 4 users. The pass saving did not appear, and the full run sits ~0.5 under the cap.

Expected rung gain = decode share x s + later-turn share x (fast path + rows) + wave share x 6b:
- 1 user: 0.60 x 4 + 0.08 x 9 + 0.25 x 0.5 = 3.2%;
- 4 users: 0.52 x 6.5 + 0.14 x 7 + 0.33 x 0.5 = 4.6%;
- 32 users: 0.27 x 1.2 + 0.12 x 1 + 0.60 x 0.6 = 0.8%.

| load | expected gain | sigma of one check |
|---|---|---|
| 1 | +3.2% (1..6) | 1.5-3% |
| 4 | +4.6% (2.5..6.5) | ~1% |
| 32 | +0.8% (-0.5..2) | ~0.6% |

### Q3. Ideas (flags or <= 150 B)

**Memory question: no flag beats a 4th row (+0.3%).**
- **65,536-row passes as four 16,384-row parts on the q12 line.**
  - Both closure reasons (taps over 2^31 elements; 80 KB a row of gathered taps) are what 6b removes. pl97r: the
    taps block is gone, live peak 103-113 KB a row, so 7.4 GB at 65,536 rows, below tonight's D pass.
  - But a 160 KiB x 65,536 bound = 10 GiB, +2.5 GiB over D on q12 = 1.6 rows (R3 -> R1: -0.5..-0.7%).
  - The gain exists only if D's judge gain is a per-pass exposure: a fourth part takes about half of D's gain
    again, +0.4..0.8% x P 0.35 = +0.2%. The simulator has four parts level with D (6.17-6.46 against 6.18).
  - Net <= 0. No.
- **Prefill graph cap 4,096:** +1.8 GiB (Round 8's a + b x bs fit). It would graph the 2,049-4,095-row passes
  (later-turn batches of 3-5 requests, eager today): ~3% of their GPU time x ~30% of later-turn time x 0.17 =
  +0.15%. Below a row.
- **Host KV tier:** dropped on Nov 17 for speed (write-through copies), not for memory. No.

**Trap to record (not an idea for Nov 20): `--warmups prefill_shapes`.**
- It is stock and not on the fixed list. It would move the ~16 first-use Triton compiles out of the 1-user rung
  (the 0.06-0.10 spread suggests rep 1 pays several %; <= +0.1..0.3% of score).
- But its random-id prompts of 4,096-32,768 tokens become the layer's first lending forward, which fills the
  replica table (flag help text; log 07:58 "the replica table is filled from part 0's last 8,192 rows of the FIRST
  lending pass"). The rows would hold experts chosen by random tokens.
- Never combine a warm-up of lending size with R > 0. With R = 0 it is a new startup path: no.

### The most likely way Nov 20 lands below tonight
- **~5% each:**
  - An invalid or hung scored run. Rows + lending + three-part pull + F1 + rng meet on 8 real GPUs for the first
    time in Nov 20's checks, and 16 users is the one rung no check covers.
  - All pieces realize near zero (P ~0.2) and the scored draw falls under tonight's (~0.25).
- **Prevention:**
  - The first has no cheap test left. Read the 32-user check's dec50 and memory for anything outside the ranges
    above.
  - The second is plain judge noise.

## Discussion with GPT-6.2 Astra, phases 1-2 (main thread, Nov 18 20:10 UTC)

Method: Astra got a measurements-only sheet (`research/astra/FACTS.md`) and answered four questions before reading any
of our idea lists; I wrote my own answers to the same questions before reading its (`T1-astra.md`, `T1-claude.md`);
then we exchanged (`T2-prompt.md`, `T2-astra.md`).

**Where we agree**
- The wave is energy-bound; its floor is 43-49 s at 32 users against 69-72 s. No single piece is worth 20%: the gap is
  long-context attention at FA3's rate (~1.25 ms per layer-chunk, floor), exposed exchanges (~0.75 ms with two
  parts, ~0.2 with three), host gaps and trims (~0.5), memory-bound stages (~0.9), tensor inefficiency of narrow
  GEMMs and of the expert kernel (~1.0), and rank imbalance on top (slowest / mean 1.23 in time; routes are at 1.04 after lending).
- Decode is latency-bound: at 20 requests the expert stage (~12.5 of ~28 ms) is at the streaming floor (93% of
  nominal bandwidth); the remaining gap is the per-layer latency chain (four collectives, router, norms, glue), i.e.
  a fused decode layer (megakernel direction), which does not fit 400 KB.
- Flags only or <= 150 bytes: nothing to add to the frozen candidate. Reached three ways: Astra's
  own search ("nothing"), my search, and the byte / gain inventory `research/b107/INVENTORY.md`.

**The idea we both ranked first, and why it is now closed**
- A second verify branch per request (Astra: an alternative from the DFlash2 lattice at the least certain edge; me: a
  request-local lookup chain). Smallest design, checked by Astra against the code: a branch is an extra batch entry
  that shares the parent's committed KV indices and owns 8 fresh slots; the winner's suffix is copied back; no
  kernel change; 25-40 KB of diff; k = 0 at a full graph bucket.
- Hypothesis: +15.3% pooled tokens per verify (replay oracle of drafter or lookup, 66 real turns) for a sibling on
  the ~65% of request-steps with a lookup match.
- Cost, from data we already have: a sibling lane touches +2.7 distinct experts per rank and layer at 1 request
  (~+1.1 ms per step, +10%), +1.5 at 4 (~+0.6 ms), +0.3 at 20 (~+0.3 ms with attention, dense and drafter rows).
- Arithmetic: 1 user ~+8% decode, 4 users ~+2-5%, 16-32 users ~0-1%  ->  0.10 x 0.60 x 8% + 0.45 x 0.52 x 3.5% + ~0.2%
  = **~+1.5% score on replay traffic**; the judge's conversations accept 3.9-4.1 tokens per step against the replay's
  5.9, and the one judge datum for lookup (Nov 12, block of 16, 16 users) raised acceptance 15% for +100% rows.
- Verdict: not worth building at any byte budget unless the lane cost falls (it is set by distinct experts per
  rank, which only a different expert layout could change). Kill test not needed: both sides are measured.

**Astra's other ideas, with our data**
- Expand hot experts to BF16 once per tile group in prefill: ceiling 19.7% of the expert stage on the mean rank
  (2.94 against 2.36 ms per 16K chunk) minus 3.5x more weight bytes streamed; Astra agrees; reopen only if the
  capped, slowest-rank time falls after charging the expansion traffic.
- Two TP4 attention groups with shared EP8 experts for independent prefill requests (halves the attention exchange
  bytes; +3.4 GB per rank of attention weights): +2.7% at 45% by its arithmetic; a different parallel decomposition,
  class B, not costed further. The memory is there (reading -6.8 GB) only if replica rows are given up.
- `--layernorm-sp-min-tokens` 1024 (flags only): withdrawn by Astra: later-turn batches are 754 / 783 / 911 rows at
  1 / 4 / 16 users and >= 4,096 at 32 (scheduler model), so the 1,024-4,095 band carries almost no traffic.
- Small routing gathers through NCCL: Astra argues the baton order of parts is deterministic given identical
  hand-overs, so call order could match across ranks; unproven, small (<= 0.35% weighted), not taken.

**What Astra changed in my notes**
- The Nov 12 longer-block check ran at 16 users, not 32.
- "A scale never coarser than stock's" (verify attention) is false element-wise; same format and error bound only.
- The rule reading of "lossless" for the rounding-partition class (lending, replicas, per-group E4M3 scale) stays
  open in its view; my cover is empirical: 27 judge runs read the same agreement whatever the patch.

**Bold ideas left standing (class B, for whoever continues)**
1. Fused decode layer per rank with polled cross-rank slots instead of four collectives: ceiling ~-30% of a step
   (~+10-16% score); needs ~100+ KB.
2. Work nothing reads (last layer's attention output / FFN for unread rows, draft context outside the window):
   +2.1-2.7%, built in two trees, waits on the user's reading of "skipped work".
3. ~~Wave balance to the mean by splitting a hot expert's rows between owner and borrower~~: WITHDRAWN the same
   hour: the tree's own plan already balances ROUTES to 1.039 of the mean (5.6 loans per layer; looser caps
   give 1.036; log Nov 15, `lending_route_balance.py`). What is left of the 1.23 in time is the cost of a loan
   (pull + the borrower's extra call) and the two BF16 layers, not the split.
4. Two TP4 attention groups (Astra), above.

## Round 11 (idea helper, 2026-11-18 20:11 UTC)

Read: log 6380-6997 and the closed lists (log 20-37), rounds 8-10, judge JSONs 04114142 / 601752ab / 35e46f88,
`research/b77/static_split.md`, `research/b99/decode-census.md`, `intel-nov18b.md`, the memory notes, `wt-codex-q12`.
Not read: `research/astra/` and the Astra section above. **Two ideas survive my own kill arguments, both Class B. The
Class A item is weak and will probably die on tonight's startup log;** it is listed only because a class needs one.

### 1. (Class B, largest defensible ceiling) Own-row attention projections in SP passes, with full weights PULLED a layer ahead
- **Hypothesis:** two activation exchanges sit on the critical path of a pipelined SP part-layer: the qkv all-gather
  (224 MiB in, log Nov 15 17:30) and the o_proj partial pull (224 MiB, log 12:08).
  - Change: each rank projects its OWN rows for all heads with the full qkv weight, then all-to-alls Q/K/V/gate to the
    head owners (63 MiB). After attention, the head outputs go back to the row owners (28 MiB, patch-U's form), and
    o_proj runs on own rows with the full weight.
  - The 7/8 of both weights a rank lacks are static. They are pulled from IPC-mapped peer shards (lending's mapping)
    on the copy engine a layer ahead: no fence, no collective, no peer action.
  - Prediction: wave -2..-4%.
- **Bytes per 16,384-row part-layer on the critical path:** 224 + 224 + 256 (experts) = 704 MiB now; 63 + 28 + 256 =
  347 MiB after. That is -1.03 ms at 348 GB/s (log 06:49).
  - Weight pull per layer: 7/8 x (302 + 134) MB = 382 MB, i.e. 1.1 ms of link per 49,152-row pass, against ~18.6 ms
    of compute (3 x 6.2, simulator 07:30): 6% duty, off the path.
- **Gain:**
  - Anchor (judge-measured): the replicated o_proj (224 -> 28 MiB) gave +2.2% at 32 users (e4fc66f2: 30,448 against
    S2 29,785, log Nov 16 03:08).
  - qkv scaled by bytes: +1.8% (161 / 196 x 2.2). The log's 0.25-0.45 ms per layer agrees.
  - D already hides part of that. Keeping 0.3-0.7 of it: 32 users +1.2..2.8%, 4 / 16 users by wave share (33 / 50 of
    60) +0.7..1.5 / +1.0..2.3%, 1 user +0.5..1.2%.
  - Score: +1.1..2.7%, x2/3 for the power cap (b91) = +0.7..1.8%, minus the buffers (0.9-1.3 GB = 0.6-0.8 replica
    row, -0.2..-0.3%).
  - **Net +0.5..1.5%, P ~0.5, EV ~+0.5%. Ceiling ~+2.5% if D leaves most of the exposure.**
- **Lossless / rules:**
  - Same weights, same FLOPs. o_proj sums all 8,192 inputs in one fp32 accumulation, not bf16 partials plus a
    reduce: patch-U's class, which passed the judge's gates (KL 0.049, agreement 0.95 / 0.98).
  - The form is chosen by a byte rule (rows x bytes saved per row > weight bytes, about >= 8K rows), not by load.
  - State: only the IPC maps. Fewer collectives than now.
- **Closest closed items:**
  - Replicated o_proj (dropped for 8.3 GB and as a hang suspect): the same cut for ~10% of that memory.
  - qkv head all-to-all (Nov 15 17:30, "closed by arithmetic"): the arithmetic was the +16.4 GB of replicated weights
    only, and a per-layer pull removes it.
  - DWDP / rank-local prefill (closed for bytes and +24 GB): that one also moves expert weights.
- **Kills:**
  - (0) Free, tonight: per-layer-chunk ~ 8.48 x ttft_first_p90(32u) / 72.19. At <= ~7.0 ms D already hid the exposure:
    kill.
  - (1) One H100 at the cap: own-row GEMM shapes (QKV 2,048 x 18,432 x 8,192; o 2,048 x 8,192 x 8,192) against
    today's (16,384 x 2,304; 16,384 x 8,192 x K 1,024), beside a ~20 GB/s pinned-to-device copy. Kill if >= 5% slower.
  - The link side needs 8 GPUs.

### 2. (Class B) Replica rows inside the prefill route-row launch, lending kept for the residual (hybrid)
- **Hypothesis:** Nov 20's R = 3-4 rows act only in calls of <= 1,024 tokens; the route-row build ignores
  `replica_table` (`kernels/ops/moe/muse_spark_nvfp4_experts.py:288-337`).
  - Split the replicated experts' row%8 units inside the host's own launch first, then lend only the residual.
  - Most borrowers then skip the second launch (0.29 ms fixed, log Nov 16 03:50).
  - Prediction: slowest expert stage x0.796 (lending, V3 bench) -> ~0.74-0.76.
- **Numbers** (b77, 24 held-out conversations, 16,384-row passes, T model): bound 0.704; lending in one launch 0.731;
  static rows alone R = 3 0.776, R = 4 0.760 (p90 0.875-0.89).
- **Gain:**
  - -4.5..-7% of the slowest expert stage, which is ~42% of a judge layer-chunk (twin 4.53 x 0.8 ~ 3.6 of ~8.5).
  - Wave -1.9..-2.9%, x0.60 x2/3 = **+0.8..1.2%**. No memory where rows are paid for already. P ~0.5, EV ~+0.5%.
- **Lossless / rules:** copies of the same weights, each route once, fp32 subtotals on another rank (lending's audited
  class). The table is filled once, the state Nov 20 already carries.
- **Closest closed:** "static rows for prefill x0.775 at R = 4 against lending x0.80, heavier tails" (log ~2897). That
  REPLACED lending and bought 6.3 GB for prefill. Here lending takes the tails, and the rows are already bought for
  decode.
- **Kill (CPU, minutes):** add a "hybrid" plan to `research/b77/static_split.py`: decode table R = 3 / 4,
  `plan_splits`, then `plan_loans` on the residual, plus a launch cost for every remaining borrower.
  - Kill if the mean T is not >= 0.03 below lending-with-second-launch in the same model, or its p90 is worse.
  - Then the kernel scope: 32 + R schedule experts in the route-row build.

### 3. (Class A, weak) Halves (`patch-PL9q10.diff` c2714a38, +306 B) swapped into PL9q12, only if tonight's host line allows
- **Piece:** built; lined-up pair bit-identical (pl37 / pl58); simulator 32 users x1.027..1.052 if the host
  part-layer is short (log Nov 17 14:20).
  - Swap: rebase the 306 B and take ~130 B of prose through the identity-checked condensers. No code piece leaves.
- **Gain:** +1.4..2.8% only if the load-line formula reads <= 1.0 ms (rule at log 5613). Nov 17's judge lines read
  1.6-2.4 ms on the same host path: P ~0.03-0.05, **EV ~+0.1%**.
- **Kill (free):** tonight's host line > 1.0 ms (expected). Rules: as audited for PL9q10. Everything else <= 150 B or
  flags-only I checked is closed or under +0.1% (below).

### Checked and dropped
- **Two-branch verify (the 19:52 open question):** a drafter block plus a lookup branch, tree mask, keep the longer.
  - Gain: the local oracle is +14% tokens per step (5.91 -> 6.73). The judge's lookup extension realized x0.22 of
    the local one (+0.6 tokens, 3.9 -> 4.5, 35e46f88 -> 601752ab, against +2.67 locally), giving **+4.6%**.
  - Cost: ~4 extra rows per matched request. Distinct experts grow (88 -> 102 us per layer for 10 -> 14 tokens at 1
    request): +2..4% step.
  - Net <= +0.5% of score for 10+ KB. Park.
- **Longer verify blocks only at >= 22 requests**, where every local expert is already streamed (row-independent).
  This refutes the expert half of the Nov 12 closure (that tree ran Marlin).
  - But attention turns exp-bound at 16 rows per request (GQA 8:1, ~80K context): 10.5 G exps per step at 32
    requests, ~2.9 against 1.45 ms. Add ~1 ms of dense GEMMs.
  - That is +10% step for +15% tokens, only at the top batches: ~+0.4% for 6-10 KB. Drop.
- **`SGLANG_ENABLE_METADATA_GLUE_GRAPH` = True:** <= 20 us per step (+0.07%). The line sits 3 lines above the environ
  hunk: ~480 B. Drop.
- **Gate retune under D:** flat from gate 8 to 16 with pulled exchanges (log 4060). Drop.
- **Census G (one selector all-gather):** +0.05%, ~0.5 KB. Drop.
- **#50802:** closed Nov 17. Its file is not in the patch either (~280 B of header alone).

### Assumptions worth re-testing
1. **The H200 wave is energy-bound like the H100's** (power-cap note: "not measured there"; b91 is H100 BF16).
   - It sets D's discounted EV (-5..-6% against -7.4..-9%, log 07:30), the x2/3 in ideas 1-2 and the 43 s floor.
   - Settle (free, tonight): if D realizes the undiscounted prediction, the discount is wrong.
2. **The elasticities and shares are PL5-era** (log Nov 17 11:45).
   - The 32-user TTFT first went 85.6 -> 72.2 s since, so the wave's 0.60 has moved, and every ranking uses old
     numbers.
   - Settle (CPU): `analysis/score_predict.py --base rig/logs/judge-04114142.json` per load, then refit the shares.
3. **The decode collective cost per site was never measured on 8 GPUs:** 14 us in the elasticity note, 2-7 us in
   round 10's one-layer fit.
   - F1's share, the split of the 0.34 fixed-cost elasticity and the rows' realization rest on it.
   - Settle: Nov 20's 1-user dec50 against tonight's (round 10 expects +4%). Under +1% at 1 user with >= +3% at 4 users
     points to collectives on the path.

## Round 12 (idea helper, 2026-11-19 03:40 UTC)

Read: all 33 judge JSONs (Nov 12-19), log 6900-7377 plus greps (PL10a, later-turn pipelining, HiCache), rounds 10-11 and
the Astra section, the memory notes, `wt-codex-q12` (`layers/layernorm_sp.py:174-240`, `managers/min_free_slots_delayer.py`,
`fields/parallel.py:252-290`). My score model (log-log interpolation, geometric mean) gives 2.7538 for 8fe555e7 (judge 2.7543).

### 1. Tonight's data (scored 8fe555e7; checks 1cf8775d / 9e91a6eb / 5b44a5a7)
**(a) Score model on tonight's numbers.** `frontier.score` = geometric mean of `frontier.points[].ratio`. Each point is our
rungs interpolated log-log in (`tok_s_per_user_e2e`, `tok_s_per_gpu`) at stock's `tok_s_per_user`, clamped at our slowest
rung: point 1 = 17,960.5 from rungs 1 and 4 at 139.7; points 16 and 32 both = our 32-user 34,866.2 (stock 17.4 / 9.0 < our
25.1). Finite-difference elasticities, T = `tok_s_per_gpu`, u = `tok_s_per_user_e2e`:
| rung | e(T) | e(u) | both |
|---|---|---|---|
| 1 | 0.058 | 0.036 | 0.093 |
| 4 | 0.266 | 0.148 | 0.415 |
| 16 | 0.176 | 0.063 | 0.241 |
| 32 | 0.500 | 0 | 0.500 |
- Round 11's assumption 2 is settled: nothing has moved (PL5 era 0.10 / 0.45 / 0.23 / 0.49).
- The 2.63 at 4 users is structural. That point reads 70.5% of our 16-user rung (w = ln(115.3/55.9) / ln(115.3/41.3)).

**(b) Scored rungs against Nov 18 (04114142) and Nov 17 (e9e77289).** Step = acceptance / `tok_s_per_user_p50`, in ms.
| users | tok/s/GPU vs N18 / N17 | u_e2e vs N18 | `ttft_first_p90_s` vs N18 / N17 | step N19 / N18 / N17 | `ttft_later_p90_s` N19 / N18 |
|---|---|---|---|---|---|
| 1 | +3.9 / +4.6% | +5.4% | -11.0 / -6.1% | 10.92 / 10.47 / 11.01 | 0.149 / 0.155 |
| 4 | +3.0 / **+0.2%** | +5.0% | -2.6 / **+2.6%** | 20.29 / 19.85 / 20.55 | 0.181 / 0.181 |
| 16 | +5.6 / +3.5% | +6.7% | -7.3 / -2.6% | 48.8 / 48.9 / 49.1 | 0.243 / 0.246 |
| 32 | +7.9 / +5.3% | +7.7% | -10.3 / -6.1% | 45.7 / 46.2 / 45.4 | 1.358 / 1.409 |

**(c) Anomaly 1: the 4-user first turn did not follow the wave.**
- `ttft_first_p90_s`, 4 users over 32 users, scored runs:
  - unpipelined: 0.117 / 0.119 / 0.118 (Nov 13 / 14 / 15);
  - two parts: 0.129 / 0.130 (Nov 17 / 18);
  - tonight: 0.141 (checks 9.149 / 64.545 = 0.142).
- Over the same six nights 1 / 32 users stays at 0.0496-0.0510 and 16 / 32 moves only from 0.460 to 0.483.
- 4 users is the only load where tonight's wave p90 is worse than PL5's (8.903).
- Not the gate: `should_delay` needs fewer than 12 of 32 allocatable slots, so it never acts below 21 running requests.
- The 4-user throughput did follow the time-share model (+3.0% against +3.3%, log 03:26). So the p90 is probably set by
  something other than the mean wave. The 4-user ladder runs 3 reps x 2 conversations per slot (intel E68-0); second
  conversations' first turns arrive while others decode.
- Value:
  - 0 if that is the cause.
  - If the 4-user wave really shrank only 2.6%, matching 32 users' -10% would give +2.4% at 4 users, i.e. +1.0% score.
- Free test: the calibrated scheduler model (`research/b97/sched_sim_policy.py`, layout D costs) at 4 users x 2 x 3.
  - A predicted p90 of ~9.1 s closes it.
  - ~8.3 s means ~0.8 s per 4-user wave is lost on the judge and missing from the model.

**(d) Anomaly 2: decode at 1-4 users reads 0 to -3%, not +2%.**
- Step against Nov 18 at EQUAL printed acceptance:
  - 4 users +2.2% in both pairs (check 20.66 against 20.21, scored 20.29 against 19.85);
  - 1 user +3.3% (check) and +4.3% (scored);
  - 16 and 32 users level.
- Against Nov 17, which also had no decode pieces: -0.8% / -1.3%.
- Round 10 Q2(a) implies about +1.5..2.5% at 4 users for one row + F1 + rng. Its own flag was "HURTING: s(4u) < +1%".
- Two readings: Nov 18 was a fast draw (its 10.47 ms is the lowest 1-user step of six nights), or the pieces cost ~2% at
  small batch. The judge gives no support for the rows' decode value.
- `tok_s_per_user_e2e_p50` cannot help here: 329.9 (check) against 307.9 (scored), same configuration, 1 user.

**(e) Memory depends on the cluster, and the M_B anchor misses it.**
- Every nyc3b build has `memory_usage.graph.prefill` 3.22 GB and decode graphs 0.476 GB. Every sfo3 build has 2.52 / 0.347.
- `startup_available` is 0.83 GB lower on nyc3b (29.60 against 30.43 tonight; 32.45 against 33.29 on Nov 18).
- The stock column of `derived` is identical on both clusters, so nyc3b reads ~0.8 GB higher at equal load.
- A full run reads like the 4-user reading of its own cluster (Nov 18 nyc3b: 4u -6.6, full -6.8; tonight sfo3: 4u -8.0,
  full -7.9).
- So M_B = -7.7 (a nyc3b 32-user check) is not the worst case. A nyc3b 4-user check or full run is ~-7.2, and four rows
  read ~-2.4, not -2.9.
- That is 4.4 under the +2 limit: valid.

Four rows (flags only), if the extra rows give nothing, predict checks of ~20,100 at 4 users (mean(20,290; 20,239 x
0.992 check offset) x 0.996 for the extra table fill of 0.68 s, Astra T6), ~34,660 at 32 users (tonight's check had
acceptance 4.3, about +1.3% of luck) and ~12,050 x 0.99 at 1 user; the sigma of a scored run is ~1.2%.

### 3. Class B: what D's realization says
- **D taken apart.** 32-user wave per 16,384-row layer-chunk (`ttft_first_p90_s` over 0.9 x 32 x 74,160 tokens,
  x 16,384 / 62): Nov 18 8.93 ms, tonight 8.02 ms.
  - Less ~3% for the patches' prefill pieces (log 7184), D took ~0.64 ms.
  - With F = 45 ms per pass (round 6), pass count explains 0.12 ms (F/124 -> F/186).
  - So going from 2 to 3 parts removed ~0.52 ms of exposure: Astra's 0.75 -> 0.2 holds.
  - D realized the UNDISCOUNTED forecast (Nov 18 07:30: -7.4..-9%; discounted -5..-6%). Round 11's assumption 1 is
    settled: do not apply the 2/3 power-cap discount to judge wave gains.
- **Four parts / larger passes:** all that is left is e(3) ~0.2 ms plus 0.06 ms of pass count, <= 3.2% of the wave
  (<= +1.0% score), and the simulator says level. That is class-A size and costs memory: no.
- **Later-turn pipelining stays closed.** Closing argument, log 4170-4176: "a host that needs 1.3-2.0 ms per layer and part
  at ~3,000 rows ... for ~1.4 ms of GPU work: host-bound, at most ~+1% at 32 users, possibly negative". Its first premise
  (PL10a pulls whole passes) has since gone (log 4255-4261), but the host argument alone kills it, and tonight says nothing
  about host time.
- **What tonight does make more attractive: the judge / simulator ratio held at 1.29 (8.93 / 6.9, two parts) and 1.30
  (8.02 / 6.18, D).**
  - The unmodelled part grows with the modelled GPU work. Anything tied to duty, exposure or a fixed cost per pass would
    have moved when D raised overlap and cut passes.
  - That leaves two suspects: rank imbalance (if the simulator uses mean-rank stage costs; Astra's slowest / mean 1.23
    with routes at 1.04), or plain calibration.
  - If it is imbalance, ~19% of the wave (1 - 1/1.23) is the largest lever left. The cheapest lossless attack is round
    11 #2: replica rows inside the prefill route-row launch, lending for the residual.
  - New since round 11: the rows are already paid for, and 1(d) shows no decode return on them; wave gains realize
    undiscounted.
  - EV: +0.5% -> ~+0.8..1.2% (-4.5..-7% of the slowest expert stage x ~42% of a layer-chunk x 0.60, no 2/3), P ~0.5.
- **Kill (free):**
  - Does the simulator use mean-rank or slowest-rank stages? Log 4262 matched the unpipelined judge with the twin's
    SLOWEST-rank sums.
  - If the pipelined simulator also uses slowest-rank stages, the 1.3 is not imbalance: the ceiling halves, and the
    ratio's cause is open.
  - Then run round 11's b77 hybrid-plan kill.

### Risks for Nov 20
1. **Memory anchor.** A nyc3b 4-user check reads ~0.8 GB above tonight's sfo3 one (1(e)): four rows ~-2.4.
2. **The D + 4-row soaks have no result line in the log.** They were queued as "two 20-round soaks with FOUR rows ...
   until about 01:15" (log 7276). Four rows with three parts on eight ranks has never run. Confirm clean.
3. **16 users is unchecked.** Nov 16's hang fell in the 4 / 16-user band (intel E68-0). Four rows add decode moves at every load.

## Claude + Astra, Nov 19 09:25 UTC: acceptance line after the first measurements (U5)

Both views were written independently (Astra: `wt-astra-dp/ASTRA_NOTES/IDEAS-U5.md`; mine: the log entry "acceptance
line: DP walk dead" and below) and agree on the split.

| piece | status | evidence | expected |
|---|---|---|---|
| DP walk over the drafter lattice (Astra, U2) | **closed** | +0.16% accepted drafts on 65,559 blocks (gate was +3%) | 0 |
| Lookup boost on lattice edges (mine, built by Astra in U3/U4) | superseded | best case +4.1% per block at beta 6; +1.3% at the built beta 1 | |
| **Lookup substitution, fixed 8-row block** | building (U5) | prompt text: +9.5% per block, +4.9% sequential (+10.4% agentic subset) at match >= 16; own replies: chain right for 5.6 of 7 where the match is >= 16 (46% of positions) | -4..-10% verify steps: +2..+5% score; decided by replay job F, then by the judge's checks |
| **Variable-length verify on long matches** (later) | idea, sized | own replies: lead with a horizon of 32 = 13.9 on a match >= 16; a 32-row copy step yields ~15 tokens at ~+45% step cost at 1 request | about twice the fixed-width gain (-20% decode time: ~+10% score); touches every place that assumes 8 rows per request |

My additions to Astra's note:
- **Why substitution beats the boost:** only matches at the cap (>= 16) beat the walk on prompt text, and there the
  chain is right for all 7 tokens 75% of the time; a logit bonus can only move the walk where the chain token is
  inside the top-16 (94% at slot 0, 72% at slot 6) and competitive. Substitution needs neither.
- **Own replies are easier for the chain than prompt text:** chains with matches of 5-15 are right for ~5 of 7 on the
  model's replies but lose to the walk on prompt text (the model decides to copy; prompt text merely repeats). So the
  threshold must come from replies (job F), not from the prompt screen.
- **Clean judge A/B:** the candidate uses the Nov 19 scored flags unchanged (layout D + one row at 0.7406), so each
  of tonight's three checks reads the patch difference against last night's check at the same load.
- **Refinements sized but not built today:** (a) consensus copy: when the two latest occurrences of the suffix
  continue differently, stop the chain at their first disagreement and let the walk fill the rest (it is the
  variable part of a tool call); bounded by hindsight max - substitution = ~+3% per block on prompt text; (b)
  re-lookup inside the block after each walk token; (c) skipping the drafter forward on a step where every request
  is substituted (-11% of a step at 1 user only, and it is the "skipped work" rule question): no.
- **Risks named by Astra that the ladder must cover:** stale history after slot reuse / retraction / a later-turn
  prefix hit, padded graph lanes, one sampling row in the batch (veto for the whole batch), identical proposals on
  all TP ranks; none of them can change an output (verification is unchanged), only waste or win steps.

## Round 13 (idea helper, Nov 19 09:45 UTC)

Inline CPU probes (no files written) on two replays: **S** = prompt-text lattices (b115 main, 41 records), **F** = job
F's 3 fresh turns (`/tmp/b115F`) plus all 8 fresh1 turns for chain-only numbers. Classes (cap-16 key, latest wins, as
in U5): **agree7** = the two latest occurrences continue identically for 7 tokens; **unique** = one occurrence;
**disagree** = they split at slot g.

**The replays disagree in sign outside long matches.**
- Walk at copy anchors: S 4.2-4.7 drafts (`by_match_len.greedy`), F 1.6-2.4 (o.txt §1).
- P0 tokens per step: S 2.87 all / 3.84 agentic (`P0.seq_tps`), F 3.00, judge 3.9-4.1 (`judge-8fe555e7`
  `rungs[].acceptance`).
- Chain lead, F / S:
  - m>=16: agree7 6.19 / 6.74, unique 5.80 / 5.80, disagree 4.55 / 3.39 (S walk 4.85 / 4.68 / 4.20).
  - m 3-15 agree7: 5.0-6.0 / 5.2-5.9 (S walk 5.0-5.5).
  - m 3-15 unique: the chain wins in F (+0.9..+3.9) and loses in S (-0.01..-1.08).
- Score per +1% decode tokens per step = 0.479% (0.093x0.60 + 0.415x0.52 + 0.241x0.30 + 0.500x0.27).

### 1. Occurrence-class gate with split splice
- **Hypothesis:**
  - Take the chain on agree7 (any m>=3) and on unique at m=16.
  - On disagree, take chain[:g] and keep the walk's own tokens after it. Re-walking the lattice after the splice
    gives identical results in both replays.
  - Elsewhere, the walk.
  - This extends refinement (a) above to agree7 at short matches.
  - Disagree m>=16, S: splice 4.58, walk 4.20, chain 3.39. F m>=3: 2.95, 2.02, 2.82.

| sequential | S all | S agentic | F steps (P0 220) |
|---|---|---|---|
| P2 m>=3 | 2.934 | 4.090 | 159 |
| P2 m>=16 | 3.006 | 4.242 | 191 |
| **1** | 3.038 | 4.327 | 171 |
| **1 + 2** | **3.046** | **4.336** | **159** |
| 1, unique short -> chain | 2.999 | 4.251 | 157 |

- **Gain:**
  - vs P2(16): +2.0% tokens per step in S agentic, +11.7% in F, i.e. +1.0% / +5.6% score.
  - vs P2(3): +2.8% / -3.4% score.
  - With P(judge F-like) ~0.3 (guess): EV +2.4% / +0.9%.
- **Kill:**
  - Rerun on each fresh turn job F adds; kill if the gate loses to the shipped N_MIN in both agentic sets.
  - Kill if the second search pass (m == m_A, pos < pos_A, integer atomic max) costs > 1% of a 10.5 ms step.
- **Rules:** proposals only; deterministic across TP ranks; 8 B per request; ~1.5 KB.

### 2. (on 1) Per-request counterfactual switch for unique short chains
- **Hypothesis:**
  - Only unique & m<16 flips sign between the replays.
  - Both proposals exist before every verify. Keep one pending record per request: the anchor, the unproposed 7
    tokens and the accepted k.
  - Once 7 tokens are committed (1-2 steps later), score the record against the history ring and add chain lead
    minus walk lead to a per-request sum.
  - Substitute in this class iff the sum is > 0. The feedback is full-information, so there is no exploration cost.
- **Gain over 1:**
  - S +0.2%; F 171 -> 159 steps (+7.5%, +3.6% score).
  - Within 0.9 point of the best fixed policy in each replay. EV ~+1.1% (guess).
- **Kill:**
  - (a) If the acceptance the recording server printed for fresh1 is ~4 rather than job F's 3.0, F is a replay
    artifact: build only 1.
  - (b) My sim resolves every visited anchor. Kill if F gains < 4% with one pending slot.
- **Rules:**
  - Per-request state, reset at seeding: no state across requests.
  - Integer sums, no host sync. ~2.5 KB.

### 3. (later, largest ceiling) Wide verify only on agree7 copies
- **Hypothesis:** agree7 & m>=16 is the high-precision class.
  - P(lead>=7): F 86% / S 94%, against 43% / 17% when the occurrences disagree.
  - E[min(lead,15)]: 12.1 / 13.4. E[min(lead,31)]: 18.1 / 23.2.
  - Verifying 16 / 32 rows there only, on 1 + 2's earlier variant: S agentic 4.312 -> 4.594 / 4.761 with 7% / 5% of
    steps wide; F 162 -> 156 / 154 steps.
  - Ungated m>=16 makes 11% / 8% of steps wide (o.txt §3).
- **Gain:**
  - Costs: 8 rows add +15 / +10 / +1% per request at 1 / 4 / 20 requests (U5-prompt B.1); 32 rows taken as 3x
    (guess).
  - Step cost at 1 user / 4 users / 20 requests: +2.3 / +5.1 / +3%.
  - Net decode: +8 / +5 / +7%.
  - Score: 0.093x0.6x8 + 0.415x0.52x5 + 0.241x0.3x7 + 0.5x0.27x7 = **+3.0%** (S agentic; S all ~+1.5%).
  - Funding the rows from slots 5-6 of walk-only requests in the same batch keeps graph shapes fixed. Those rows
    return about 0.17 tokens each (all 7 drafts accepted on ~17% of judge steps). The cost at 16-32 users is then
    ~0 (guess).
- **Kill:** at the measured row costs, a net 4-user decode gain < +2%.
- **Rules:** lossless. Touches every 8-rows-per-request assumption.

### Dropped by these probes
- Longest-match source: lead 5.63 against latest-at-cap-16's 5.75.
- Second occurrence at a split: right 3-9%, the latest 47-61%.
- Re-lookup after the first walk token: only 3.8% of positions turn strong, and there the anchor chain already
  leads 5.25.
- The F numbers come from 3-8 turns (CIs +-10 points).

## Claude + Astra, Nov 19 10:27 UTC: what the measurements did to the acceptance ideas

| idea | verdict | number |
|---|---|---|
| DP walk (Astra) | dead | +0.16% accepted drafts (65,559 blocks) |
| plain lookup substitution at a long match (mine; built by Astra) | dead on the model's own replies | walk 5.79 v chain 5.82 of 7 at match-16 anchors; -1.65% steps [-6.4, +2.3] |
| **substitution gated on the walk's own confidence** (grid by helper b115; kernel by Astra) | **tonight's candidate, PL9q16** | +4.40% tokens per step on prompt text (+9.10% agentic), +3.41% on fresh replies, 0 of 9 turns worse; live kernel == rule on 22,292 / 22,292 steps |
| richer choosers (likelihood ratio, lattice-plausible chain, logistic, per-request adaptive) | closed | each gains only by substituting 4-13x more often: 9-17 of 41 records and 2-6 of 9 turns worse; adaptive at N=12: +0.8 / +0.5 points in-sample |
| hindsight max(walk, chain) | bound | +11.2% prompt text / +13.4% fresh replies: half of it needs a signal we do not have |
| **wide verify on long matches** (Astra and I, independently) | sized, not buildable in a day | -15.9% steps with 16 rows, -22.5% with 32 rows on fresh replies (24.5% / 18.1% of steps wide); on the judge's Nov 12 datum ~+3% score with a uniform 16-row block and anchor-clone filler rows, ~+5..7% with per-request lanes |
| idea helper round 13: consensus of the two latest occurrences; per-request switch | not built | its replay numbers used 3 turns and disagree with job F; the adaptive family (e) of job H is the tested form of its second idea |

What the reviews added (all fixed in PL9q16, none reachable on plain greedy traffic): ids outside the vocabulary in
the ring; logit processors / penalties / logit bias and stop strings make the emitted text depend on how a block is
accepted (true of stock's own drafter), so substitution is vetoed unless the verify is a plain greedy argmax. Astra
found all three; the fresh Opus audit passed those sections twice. Two reviewers of different lineage were worth it.

Why the judge's replies accept only 4.0 tokens per step against 5.4 on our recorded replies is still open (b117:
the opening ~50 tokens of a reply accept 4.25 drafts, later text 5.5-6.0; natural v forced text explains at most 7%
of the gap). The candidate's checks will show it: if acceptance rises by >= 0.1 the judge's traffic has
low-confidence steps with long matches.

## Round 14 (risk helper, Nov 19 12:38 UTC): what can still lose the Nov 20 scored run

Frame: the board keeps the best run (2.7543). Upside (log 7797-7799): A ~+1.8%, A' ~+1.1%; v2 (four rows at 0.7754,
log 7708) ~+0.3-0.5% (guess). All P are guesses; P x loss in % of score. A 4-user check read -1.8% against its scored
rung on Nov 18 (judge-61fae6f0 v 04114142) and +0.25% on Nov 19.

1. **Running A' instead of A (d). ~0.5 if A' runs.** q22 vetoes every Muse chat request (`require_reasoning`,
   AUDIT-opus-1.md:233-235): on chat A' = PL9q12s + inert code. P(chat) 0.25 (R8.raw) to 0.40 (log 7795) x P(fires)
   ~0.55 x ~3% = ~0.5. Mirror risk under A (review flag over the stream split, R7.raw): ~1-2% x >= 3% = ~0.05.
2. **Correctness reading (c). P ~2% gate + ~2% later flag: ~0.09.** Wide margins (Nov 19 checks): later agreement
   0.97 v 0.92, first 0.95-0.96 v 0.85, `lead_agreement` 1.0 v 0.8, `decode_kl_mean` 0.012-0.019 v 0.035; the lookup
   only changes a verify block's other rows, so it flips near-ties as batch mix does. Open: real weights, ON diverges
   from the records at token 53 (t00209/012) and 167 (t00204/004) (status 495-496), OFF arms queued (498); t00222/009
   ON = OFF (501). Cheapest: read b117-urgent first: a divergence at a margin > ~0.5 nat (not a near-tie) = bug.
3. **The full run fails where no check looks (b). P ~4%, loss ~1.8: ~0.07.** Substitution never ran multi-rank with
   real acceptance (flat rig logits: status 463, 474; simulated acceptance only, 245 steps, 489); 16 users and 3 reps
   unchecked; Nov 16 hung after a clean 32-user check. Against: no collectives, all ranks' proposals identical (487,
   494), ring 17 MB (max_running_requests 32, judge-8fe555e7.startup.log). Cheapest: L2s soak with simulated
   acceptance at a 16-request mix, >= 20 rounds.

**(d) Recommendation.**
- Choose **A (PL9q21)**. For A: A' is weakly dominated (same on /generate and /v1/completions, zero on chat, ~0.5%
  expected), and A's extra exposure is a block-boundary effect that stock's batch-dependent boundaries and our valid
  PL9q12 already produce. For A': a flag's cost is not bounded the way a lost run's is.
- Both miss: the gap exists only if the lookup fires at all. Both die alike if the judge forces 220 tokens with
  `min_tokens` (a penalizer: vetoed by the audit's table, AUDIT-opus-1.md:221) or sends stop strings. And on chat,
  A's gain and A's split exposure sit on the same tokens (tool-call scaffolding, log 7626-7628).
- So A.

**Watch list (each check JSON).**
- `rungs[0].acceptance` v 4.1 / 4.0 / 4.3: >= +0.1 at two loads = firing; flat = a Nov 19 reroll; <= -0.2 = misfiring.
- `rungs[0].tok_s_per_gpu` predicted 12,450-12,900 / 20,600-21,200 / 35,200-35,800.
- `later_turns.first_agreement` / `later_agreement` v 0.95-0.96 / 0.97; `lead_agreement` 1.0.
- `correctness.decode_kl_mean` v 0.012-0.019: +0.01 = lookup-related; `prefill_kl_mean` moves only with the node.
- `gpu_memory.over_stock_gb` -8.9 / -8.0 / -7.7 +- 0.3; `short_outputs` 0.
- `startup_s` 261-271 (> 330 = cold-compile cost); `ttft_later_p90_s` 0.148 / 0.184 / 1.255 (+5% = ring seeding cost).

## Risk helper round 15 (Nov 19, 13:32 UTC): patch and flag checks of the candidate (read-only)

Re-verified myself (not taken from earlier audits): PL9q23 applies to 297e54fd (also with --whitespace=error-all),
scratch tree == research/b119/tree-cand23 file by file; 38 files all under python/sglang/, none in model_loader, no
binary/rename/mode lines, longest added line 120, no non-ASCII, 3-line context; all 31 .py parse; v PL9q12: .cuh
token-identical after comment stripping, .py AST-identical except dflash.py, environ.py, dflash_disaggregation.py,
dflash_worker_v2.py; the candidate's flags byte-identical to Nov 19's scored flags.

The four-row prediction at 4 users is 19,985-20,800 tok/s per GPU (log 7491).

## Claude + Astra, Nov 19 14:25 UTC: check noise, and what the real-weights "anomaly" taught us
1. **Closed (R11, R12 + `research/b118/aab/`):** the two lookup-ON replies that left the lookup-OFF reply at
   non-tie positions were the paged rig's prefill noise, not the lookup. Method worth keeping: an ON-v-OFF
   comparison is only a losslessness test when both arms share the SAME prompt KV (radix cache on, lookup vetoed per
   request by a never-matching stop string) and each arm is repeated (A == A, B == B). Result: same-arm repeats are
   bit-identical; walk-v-lookup parts where walk-v-walk parts (a 0.1-nat tie; the role token after an end of turn,
   whose log-odds move 1.7 nats between two walk-only runs).
2. **Check noise (R13):** sd of check-to-check ln ratio ~3.1% / 1.9% / 0.74% at 1 / 4 / 32 users (the 32-user
   reading weighs half: last night it supplied both upper frontier points). The configuration without a replica row
   beats 2.7543 only about one time in five (mean ~2.736, so sigma ~0.022).
3. **Open dissent, on record:** Astra would run A-prime (lookup vetoed for chat requests) because the Muse stream
   parser's content / reasoning split can depend on chunk boundaries in constructed cases; I run A because the split
   is identical on all real replies tested (job P) and the judge's gates read tokens.
4. Correction of my own wording (Astra): "position 102 amplifies upstream rounding 20-30 fold" compared two
   different quantities; the measured facts are a 1.66-nat move of the role token's log-odds against at most 0.05
   nats of top-1 logprob change at the 101 positions before it.

## Idea helper round 16 (Nov 19, 15:20 UTC)

Read only: log 7630-8029 + greps, ideas.md rounds 8-15, b113 REPORT, b122 GATES, all judge JSONs;
`score_predict.py --base judge-8fe555e7 --scale` run on the CPU (no files).
Nov 19 base: +10% at one load point = +0.8 / +4.3 / +2.5 / +4.9% score (1 / 4 / 16 / 32 users). The 1-user rung reads
our curve 0.769 of the way (log-log) from our 1- to our 4-user point, the 4-user rung 0.705 of the way from our 4- to
our 16-user point, the 16 / 32 rungs our 32-user throughput (flat). So the 4-user rung is 70% our 16-user point.

### Part A: no-code levers. None survives the arithmetic
- **A1. Two replica rows instead of none in the no-row configuration.**
  - Basis: b113 R2 v R1 at 4 users, -812 v -611 us a step (H200-scaled bench); the judge never resolved even one row
    (REPORT "Measured vs inferred").
  - Against: a 16-entry table at TP8 has never run on the judge. **No.**
- **A2. Checks at 4 / 16 / 32 instead of 1 / 4 / 32** (the Nov 16 hang began in the 4- or 16-user slot, log
  2420-2427; the 16-user point is 70% of the 4-user rung).
  - A 16-user check has no Nov 19 anchor (only the scored rung, 29,034), and 16-user check v scored read -2.0% on
    Nov 18 (cc7eaf9b v 04114142).
  - P(16-user-only failure after 1 / 4 / 32 pass) ~1%. The lookup has no collectives; L2r rung 16 and the L2x
    16-conversation soak are clean (log 15:01 entry). **No.**
- **A3. Correctness readings.** 24 checks (judge JSONs): decode KL mean 0.0129, sd 0.0026, max 0.019; matching prefix
  0.153 +- 0.026, min 0.11; first agreement 0.94-0.96; later 0.97-0.98; lead always 1.
- Also re-checked: the 32-user check v scored read -0.7..+0.25% over 5 nights.

### Part B: retrospective. Largest unexploited multipliers, ranked by score at their floor
How the numbers below are made:
- Wall shares per load (wave / later-turn / decode): 1 user 25/8/60, 4 users 33/14/52, 16 users 50/19/30, 32 users
  60/12/27 (memory note okc-serving-score-elasticities).
- Throughput per load = 1 / (1 - share x cut).
- Score from score_predict.py on the Nov 19 base (2.7543).

**B1. First-wave prefill to its floor: +7.3% for the slack only, +24% at the energy floor.**
- Mechanism: the wave is 50-60% of the wall at 16-32 users and 33% at 4 users. Through the 16-user point it also
  carries most of the 4-user rung.
- Measured headroom:
  - Judge wave 8.98 ms per layer per 16K rows against ~6.9 GPU-bound in the simulator: "25-30% of each pass is not
    compute" (log 5884-5885).
  - Layout D has since taken ~10% of the wave: 32-user first-turn TTFT p90 72.19 -> 64.77 s (judge-04114142 v
    8fe555e7). That leaves ~12-14% of slack.
  - Energy floor ~43 s against ~60 s modelled (log 4774-4776). Caveats: BF16 only (ideas.md:719), FLOP count +-20%.
- Score: wave -12% -> 2.954 (+7.3%); wave 64.8 -> 43 s (-33%) -> 3.412 (+24%).
- Cost, and why not built:
  - No single piece reaches the floor. Where the slack goes (host or links) was never split without 8 GPUs (log
    5885-5887).
  - The power cap discounts idle-filling by a third (memory okc-serving-power-cap).
  - The only work-removing piece is unread work: -3.6% of the wave = +2.1%, ~190 lines, built in wt-pl9r (log
    5162-5175); +1.1% after its draft-context half was dropped (log 7559). It waits on the user's rules answer (log 22).
  - Dequantizing hot experts to BF16 is bounded at -10% of the expert stage and needs 6.2 GB per slot-rank (log
    4777-4779).

**B2. Decode fixed step cost through a persistent decode layer: +13% at its floor (collectives alone +6.8%).**
- Mechanism: 12.7 ms of every step is latency-bound (62 x ~176 us). The fixed share of a step is 94 / 83 / 55 / 42%
  at batch 1 / 3.4 / 13.3 / 22.5 (line 12.7 + 0.77 B, log 4081).
- Per layer: four small collectives 56 us, glue 14, router 10 (log 4657).
- This is the multiplier for the 1- and 4-user rungs: throughput x1.27 at 1 user, x1.19 at 4.
- Measured headroom:
  - Floor ~176 -> ~110 us per layer (log 4947).
  - sgl-muse-mega: 12.9 -> 5.9 ms per step on GB300 (log 3066).
  - SiFAR: 2.44 v 5.11 us at 8 KB inside a persistent kernel (log 3327).
- Score: fixed cost -37.5% -> 3.116 (+13.1%); collectives only, 56 -> 20 us -> 2.941 (+6.8%).
- Cost and why not built:
  - 200-320 KB of kernel per layer variant, against ~0 KB free under the 400,000 B cap (log 3066, 4945-4949).
  - In the kernel track's public solutions, whole-layer megakernels lost (log 3295).
  - In-kernel collectives would add a new hang surface (Nov 16).
  - Collective latency was never measured on 8 GPUs (ideas.md:720), so the "+1-2%" fusion item was never started
    (log 24). "Fewer collectives" was closed on the full-vector argument (log 4667).

**B3. Variable-width verify on long request-local matches: +11.7% at its floor (wide rows free), +3.0% at
measured row costs.**
- Measured headroom:
  - Offline on fresh replies: -15.9% steps with 16 rows (24.5% of steps wide), -22.5% with 32 rows (18.1% wide)
    (log 7670).
  - The judge's own datum: block 16 + continuation, 3.9 -> 4.5 tokens per step (log 7026, 7686).
- Score:
  - Decode -22.5% -> 3.076 (+11.7%).
  - With 8-row costs of +15 / +10 / +1% per request at 1 / 4 / 20 requests (ideas.md:1544), net decode is
    +8 / +5 / +7 / +7%: 2.837 (+3.0%, = ideas.md:1548).
  - Per-request width on fresh-reply traffic: +5-7% (log 7687).
- Cost: lanes through the worker's decode step, the KV index translator, the scheduler's reservation and result
  stride, the draft-KV append and every attention kernel's key range (log 7683-7686). Roughly 25-40 KB (the size
  Astra gave a sibling lane, log 7046) and ~2 days plus the 4-rank ladder.
- Why not built: found only at Nov 19 09:45 by job F (log 7660-7687); not buildable in a day.
- Caveat on transfer: the judge reads acceptance 4.0-4.1 against 5.44 tokens per step on our fresh replies (log 7665).
  The gap is still open (ideas.md:1579). Deep report 5 (line 49) notes that "4" may mean accepted drafts, i.e.
  ~5 tokens per step. Settle the definition before sizing any acceptance idea.

**Below the cut (floors measured):**
- Sibling verify lane: +1..1.5% (+1.1 ms a step at 1 request; log 7042-7047).
- Longer or shorter blocks at 1-4 users: about level (log 28-29). Judge N=16: x0.991 at 16 users (log 7026).
- Router kernel: +0.5..1% (log 4840-4841).
- ~50 ms per later turn that nothing accounts for (ideas.md:724): ~+3% if it is server-side. Never measured.

**What a big jump needed:**
- B1 and B2 both stall on an unmeasured 8-GPU quantity (the slack per part-layer; the latency per collective) and on
  the byte cap.
- B2 and B3 lift exactly the rungs we under-weighted until Nov 17 (1 and 4 users).
- A day-1 choice to spend the bytes on the decode layer instead of the prefill machinery would have been the bold
  branch. Its +13% is an estimate (log 4947), not a measurement.

## Idea helper round 17 (Nov 19, 17:40 UTC)

Read only: AGENTS.md, RULES.md, log 7514-8145, ideas.md rounds 13-16, `research/b125/grid3.txt` / `grid4.txt`,
`research/b107/INVENTORY.md` (K4), AUDIT-opus-1.md Addendum 5, the argument lists of `rig/agentic_load.py`,
`research/b119/rung_cand.sh`, `shape.sh`, all judge JSONs; `score_predict.py --base judge-8fe555e7 --scale` (CPU).
Projection used below: tok/s at a load x 1 / (1 - decode share x cut), cut = 1 - 1/(1 + g), g = gain in decode
tokens per step; both coordinates scaled; shares 60 / 52 / 30 / 27% at 1 / 4 / 16 / 32 users.

| g (tokens per step) | tok/s x at 1 / 4 / 16 / 32 users | score_predict |
|---|---|---|
| +12.5% (union rule on agentic prompt text) | 1.071 / 1.061 / 1.035 / 1.031 | 2.906 (+5.5%) |
| +5.5% (union rule on fresh replies) | 1.032 / 1.028 / 1.016 / 1.014 | 2.824 (+2.5%) |
| 0 (lookup idle: a reroll of the Nov 19 pair) | 1 | 2.754 |
| -3% (lookup harmful) | 0.982 / 0.984 / 0.991 / 0.992 | 2.714 (-1.5%) |

Rule of thumb from the four rows: score ~ 2.754 x (1 + 0.45 g).

### Part A: nothing above +0.2% expected survives; one free CPU probe is worth running
**A1 (run it; CPU only, ~30 min): does the fork rule's edge survive the judge's 4x longer history?**
- Hypothesis: the union's extra over the armed gate comes from the fork rule (m + a >= 5, p_fork < 0.95), which
  admits short matches. Our replays search short histories: fresh1 prompts are 18,025-19,124 tokens, and prompt-text
  anchors see on average half a prompt. The judge's ring holds 74,160 + up to 12 x 973 = 74-86K tokens. Under the
  latest-occurrence rule a longer history adds only FAR occurrences, i.e. matches with no nearer copy. If far copies
  continue worse than near ones at equal m, the rule's precision falls as history grows. Prediction if true:
  union - armed (agentic, pooled tokens per step) falls by >= 1 point per doubling of the window.
- Test: in a copy of `chooser_grid.chains` set `ok = (p >= 0) & (anchors - p <= W)` and rerun grid3's union and armed
  rows at W = 2K / 4K / 8K / 16K / unlimited (~30 s each). Also stratify chain lead at fixed m bins by copy distance
  q = a - i (< 1K, 1-8K, > 8K).
- Kill: union - armed is flat or rising with W, and chain lead at equal m does not fall with q. Then PL9q26 stays.
- Act (zero bytes): if it falls >= 1 point per doubling, the two more doublings to 74K remove >= 2 of the union's
  +3.4 agentic points. Take PL9q23 (fully laddered) instead of PL9q26. A raised FORK_MIN
  would need the unit tests and live replay again, so prefer q23.
- EV: P(true) ~15-20% (guess) x 1-2 points saved x 0.45 = **~+0.1%**. Its only cost is CPU time.

**Rejected, with the number that rejects each:**
- **R1. Constants tilted to the agentic column now that fact 1 puts the judge near it.**
  - The best plateau rows in grid3 / grid4 on the agentic column:
    - M>=16 tau_hi 0.999: +0.26 points agentic, -1.21 fresh.
    - fork N4 tau0.95: +0.13 agentic [steps -0.11, CI -0.44..+0.16], 0 fresh.
  - Even with P(agentic-like) = 0.6: EV = 0.45 x (0.6 x 0.26 - 0.4 x 1.21) = **-0.15%**, or +0.06% for N4.
  - Either one needs the ladder rerun (2-3 h) for 0.06%.
- **R2. Two replica rows in the candidate (zero bytes: flag + mem-fraction).**
  - Gain: the bench gave four rows v one +1.5-2% decode p50 (log 7493), so two v one ~+0.6% decode, ~+0.3% score.
    No row has ever been resolved on the judge.
  - Memory: 1.582 GiB per row. One row reads -7.7 GB here and about -4 on the other cluster (log 7709), so two rows
    read about -2.3 there.
- **R3. `--speculative-num-draft-tokens` 10 or 16 (not a fixed flag).**
  - For: the chain often runs past 7 tokens (P(lead >= 16) ~50% at m >= 16, log 7625).
  - Against:
    - The judge's datum: N=16 + lookup on stock kernels gave 3.9 -> 4.5 acceptance at **x0.991** throughput at
      16 users (log 7026).
    - "Longer blocks are a wash at every load with today's kernels" (log 7525).
    - Our verify kernels (attn8, rows8 / rows32 builds, replica moves, graph buckets of <= 256 rows) never ran with
      more than 8 rows per request, and their speed can't be tested on one H100.
  - EV <= 0 with a crash tail.

### Part B: reading tonight's checks (`acceptance` = tokens per verify step, 0.1 resolution)
Base = Nov 19 checks (same flags as the candidate). Same-config noise, check v scored on Nov 19:
- decode p50 1.0 / 0.7 / 2.0% (379.0 v 375.3, 193.6 v 192.2, 91.6 v 89.8);
- acceptance +-0.1..0.2 (4.0 v 3.9 at 4 users, 4.3 v 4.1 at 32);
- tok/s/GPU sd 3.1 / 1.9 / 0.74% (log 7999).

| load | Nov 19: acc / p50 / tok/s/GPU | (i) like agentic prompt text, g +12.5% | (ii) like fresh replies, g +5.5% | idle (veto) |
|---|---|---|---|---|
| 1 | 4.1 / 379.0 / 12,279 | 4.6 / 426 / 13,160 | 4.3 / 400 / 12,680 | 4.0-4.2 / 371-387 / 11.9-12.7K |
| 4 | 4.0 / 193.6 / 20,290 | 4.5 / 218 / 21,530 | 4.2 / 204 / 20,850 | 3.9-4.1 / 190-197 / 19.7-20.9K |
| 32 | 4.3 / 91.6 / 34,954 | 4.7-4.8 / 103 / 36,030 | 4.4-4.5 / 96.6 / 35,450 | 4.1-4.4 / 88-94 / 34.4-35.5K |

The lookup adds 2-4 us to a 10.8 ms one-user step (0.03%), so at 1 user the p50 ratio r = p50 / 379.0 is g itself.
**The observation that separates (i) from (ii) after the first check: the 1-user `tok_s_per_user_p50`.**
- >= 413 (r >= 1.09): (i). 390-412: (ii). 380-389: firing only weakly. < 380: not firing (or harmful).
- The cut points are >= 3 sd from each centre. `acceptance` 4.5+ / 4.3-4.4 / <= 4.2 confirms the reading.
- The 1-user tok/s/GPU cannot separate them: 3.8% apart against a 3.1% sd.
- At 4 users, use the same r cut points on 193.6.
- At 32 users the p50 sd is 2% (the (i) / (ii) split is 1.9 sd), so read acceptance first: >= 4.7 / 4.4-4.6 / <= 4.3.
- Projected score from the first check: 2.754 x (1 + 0.45 (r - 1)). With all three, use `score_predict.py --check`.
- Caveats:
  - If the gain sits in a few copy-heavy turns, p50 moves less than the mean (as on fresh replies, log 7969), which
    pushes a true (i) toward the (ii) band.
  - "Idle" with acceptance flat most likely means a batch veto on the judge's requests (stop strings, a session, a
    penalizer). Nothing to act on.

### Part C: the assumption I would re-test
**That the lookup stays alive for a chat request that carries a `tools` list.**
- Every live soak of the candidate ran `rig/agentic_load.py` with its default `--tools 0`: L2r / L2x / L2x32 via
  `rung_cand.sh:54,69`, the shape runs via `shape.sh:35`, and the cand4 live replay used `input_ids`.
- "Alive with tools" therefore rests on one code reading: AUDIT-opus-1.md Addendum 5 ("no grammar, no structural tag,
  `tool_call_stop` is kimi_k3-only").
- An agentic harness very likely sends tool definitions. The veto is batch-wide: if a tools-only path set a stop
  string, a grammar or a mask, the candidate becomes PL9q12 + row + inert code, worth 2.5-5.5% less than planned.
- Test (~20 min of GPU after the ladder): start tree-cand26 in the L1s set-up (rig model, simulated acceptance).
  - Run `agentic_load.py --tools 8 --conversations 4 --turns 3 --max-tokens 220` (messages, stream, include_usage,
    ignore_eos), its `--tools 0` twin, and one request with an explicit `"tool_choice": "auto"`.
  - Compare substituted rows per verify row.
- Green: the tools runs substitute at the twin's rate (L2x32: 24,896 / 32,355).
- Red: 0 substitutions. Log which veto predicate fired, then fix it in the 189 B left (only if the predicate is benign
  and the fix passes the unit tests and live replay), or record it.

## Claude + Astra, Nov 19 17:45 UTC (R16 / R17): the judge's acceptance regime and the fork gate

Question to Astra first (R16): the boldest thing still worth doing, and why the judge's traffic makes
4.0 tokens per verify step when our fresh replies make 5.44. Its answers, mine, and what we settled:

| item | whose | number | verdict |
|---|---|---|---|
| The judge's regime is ASSISTANT text, not pooled agentic text | Astra | 76 assistant spans of the recorded prompts (5,903 tokens): walk 4.38 tokens per step; our nine replies clipped at their first end of message: 4.45; the judge reads 4.0-4.1. Tool text (which the judge's model never writes) carries most of the pooled +12.5% | adopted: read tonight's expectation from assistant spans |
| Fork gate on assistant text | Astra, at my request (R17) | walk 1,347 steps, armed gate 1,309, union 1,270: union v armed +3.07% tokens per step [+1.49, +4.98] (30 spans better, 11 worse, 35 equal); clipped replies 105 / 101 / 99. Grid on those sets: (5, 0.95) is the best cell or within 2 steps of it; the gain sits in the first 50 tokens of a reply (765 -> 731 -> 696) | swap to PL9q26 if the ladder and the audit are green |
| Fork constants beyond the grid's corner | mine | `research/b125/grid3.txt`, `grid4.txt`: plateau at N 4-5, tau 0.95-0.98; no cutoff loses 3-6 points; a cutoff by match length adds nothing | constants stay |
| Longer histories (the judge's 74-86K against our 18K) | idea helper round 17, run by me | `research/b125/grid6.txt`: union - armed on agentic text +0.81 / +1.39 / +2.33 / +3.07 / +3.45 / +3.43 points at windows of 1K / 2K / 4K / 8K / 16K / all; fresh replies -0.55 .. +2.10 | the edge grows with history: no concern |
| Consensus of the two latest occurrences of the matched suffix | mine (`grid5.txt`), and Astra's "where it hurts" found the same class | substitutions made although the two occurrences split exactly at the fork: 0 wins, 10 losses, 7 ties on assistant spans (pooled agentic: better 110, worse 494); vetoing them saves 8 more verifies of 1,270; full class-dependent cutoffs: +13.5% v +12.5% pooled, +7.4% v +5.5% fresh | real (+0.3..0.9% score), needs a second search pass (~1.5 KB, 189 bytes free) and a ladder: first item of a later version |
| Re-run the lookup inside the block; reuse the last verify's discarded target predictions | Astra | 0.00% / +0.58%; hindsight bound 14 tokens per 1,300 | dead |
| Two replica rows | Astra (+0.2% expected) | mine: 0.3 x 0.5% - 0.15 x 0.3% - 1% x 3% = +0.07% | not taken; Astra agrees ("keep one") |
| Predictions for tonight's checks, one row, union rule | Astra | acceptance 4.3 / 4.2 / 4.5, tok/s/GPU 12,630 / 20,790 / 35,390 at 1 / 4 / 32 users (a +6% gain discounted to +4.8%) | registered; mine: acceptance 4.3-4.4 / 4.2-4.3 / 4.5-4.6, score 2.80-2.86 if the lookup is alive on the judge's route |
| What a reading at or below last night's acceptance would mean | both | most likely a batch-wide veto on the judge's requests (stop strings, a session, a penalty, a grammar), which no check can tell from noise at one load | nothing to act on tonight |

What this hour taught: the walk-or-chain CHOICE is close to exhausted (three independent searches: cutoff shape,
occurrence consensus, in-block re-lookup). The next multiplier in this family is WIDTH on long consensus copies
(variable-width verify, idea round 13 item 3 and round 16 B3), which is days of work, not hours.

## Claude + Astra, Nov 19 18:50 UTC (threads X1, X1b, X2, R18, R19): the frontier after the lookup

Asked for its ideas first on three open problems; mine followed; each idea was sized by a replay the same hour.

| idea | whose | what the replay says | verdict |
|---|---|---|---|
| **Pool the verify rows across the requests of a step at a constant total** (B anchors + 7B rows handed to the prefixes most likely to survive; a consensus copy may take up to 31, an unsure walk gives up its tail) | Astra (X1) | assistant spans: 4.65 -> 4.99 / 5.11 / 5.13 tokens per request-step at 4 / 16 / 32 requests; +3.5% score at equal step time (+2.2% on clipped replies); hindsight ceiling +10.7% / +7.6%; needs ~1.28 eight-query attention tiles per request; break-even whole-step penalty 1.9% (fresh) to 5.2% (spans) | the best form of "width": no lane cost, the expert bank sees the same rows. First item of a next version. Open number: the attention-tile penalty at 74K context (helper gpu-frontier measures it tonight) |
| Batch later turns at 16 users with a slot gate above 16 | mine | calibrated scheduler model: gate 20 x1.009 at a later-turn TTFT p90 of 0.62 s (limit 0.69 s), gate 22 x1.012 at 1.00 s, gates 24-32 lose 0.5-5% at 16 users and 1.5-3.4% at 32, lockstep loses 18% at 4 users (the next turn arrives a client round trip after the reply ends: strict gates strand stragglers for a whole decode phase) | dead (`research/b125/gate_d2.py`) |
| "The prefill rides the decode step": one forward for a later turn's rows and the verify rows of everyone decoding | mine (X1b) | Astra's scheduler replay: +0.9% score if a mixed pass saves the 12.7 ms shared fixed cost, +1.4% if the decode step rides free (my "26% of the decode phase is waiting" double counted: an 88 ms pass still takes 88 ms). Smallest exact design: two logical batches, draft only the decoders, one causal EXTEND with query lengths [P, 8, ..., 8]. The cheaper cousin (the small pass as 95 pseudo-blocks through the verify kernels) has a KV race | second, about +1% |
| Vote among ALL occurrences of the longest suffix (plurality chain; cutoff by the share that agrees) | Astra (X2) | first 50 tokens of assistant spans +2.2% tokens per step [+0.7, +4.1]; about +0.6% score; tonight's two-occurrence consensus is its first step | third; helper vote-rule sizes K = 3..5 passes |
| Sequence-parallel passes below 4,096 rows | both | fitted SP path at 753 rows 149 ms against 79 ms replicated | dead with today's SP fixed cost |
| A 129-byte bigram prefilter in the search (identical proposals, 55-69% fewer tiles enter the 16-token compare) | Astra | saves a few tens of microseconds per step at 32 requests | no (bytes; under 0.05%) |

Diagnosis that came with it (X2, confirmed by two helpers with different code): **the lookup's gain on assistant text
is at the START of messages.** Tool-call openings repeat (42 of 42 share their first seven tokens with an earlier
assistant message of the same request); reasoning openings do not (1 of 34). On recorded assistant spans the union
rule reads +6.1% tokens per step only if the role tokens are counted as generated; with the role prefilled, as in
serving, +1.75% (consensus +2.9%); on the model's own replies (which under `ignore_eos` contain two or three message
starts) +5..6% (consensus +7..9%, nine replies). So tonight's honest expectation is +2% to +6% tokens per step,
i.e. about +1% to +3% of score, and the consensus piece is worth relatively more than I had thought.

Hang risk (R18 + a helper, independently): the rig's 18:05 stall is stock admission (a request locks its whole
matched prefix node in the SWA pool and then waits for space that only its own lock holds); the judge's pools leave
>= 320,000 tokens of margin at every load: not reachable.

## Idea helper round 18 (Nov 19, 21:15 UTC): PL9q31 against PL9q30

Read only: log 8265-8514, b127 STATUS / PREDICTIONS / AUDIT-PL9q30-q31 / VERDICT-q31 (20:56), real_lat.out, live-cand31.txt,
b122/GATES.md, chain-pl.status, b125-30/31-L2r.out, rig/kv/b125-scores-s-scores, all judge JSONs (CPU stats
inline). Prediction for q30: S ~ N(2.801, 0.056) (PREDICTIONS mean and 80% band). score ~ 2.754 x (1 + 0.45 g).

### A. PL9q31 over PL9q30: lean q31 if fully green, P(q31 scores higher) = 0.58
- AGAINST (strongest): the gain on the kernel itself is half the cited one, and no multi-rank run has taken a consensus decision.
  - Live replay (the kernel, paired, 50 stretches, the largest set): 21,984 -> 21,888 steps = +0.44% g = +0.2% score.
    The audit's "+0.4..0.5%" and PREDICTIONS' 2.806 v 2.791 rest on S2 (76 spans, 1,256 -> 1,242) and 9 replies.
  - Every 4-rank run of q31 made q30's decisions exactly: L1cmpsim byte-identical, L2r 4,436 of 4,613 rows substituted in BOTH
    (b125-31-L2r.out v b125-30-L2r.out): fixed-token sim replies always "agree". The 0.5 / 0.999 cutoffs ran single-rank only.
  - Tonight 2 of 3 consensus builds gave wrong rows (q27 1-13%, q29 12 / 36,000); both are explained by the one race, now closed.
- FOR (strongest): better on every set, nearly free. Live -0.44%, S2 -1.1%, 9 fresh turns 6 better / 3 equal / 0 worse, held-out
  re-fit +0.79% spans / +1.77% fresh. Cost +26 us at 32 requests on real text = 0.06% of the judge's 32-user step (4.1 / 89.8
  tok/s = 45.7 ms; the log's "~35 ms" is low) x 27% decode share = 0.015% of 32-user throughput. Race closed as in q30.
- Break-even: q31 wins unless its own fatal-defect probability is above 9% .. 19%. Mine after the barrier, stress
  0 / 180,000 and forced skew 0 / 1,800: 1-3%.
- Call: q31 only with L2x32 + the real-weights turn green AND one 4-rank run with REAL acceptance (item B's test,
  ~7 min). P(q31 > q30) = Phi(0.2..0.5% / (0.78% x sqrt 2)) = 0.57-0.67, minus ~2% defect: 0.58. EV +0.004..+0.011.
- Kill: that 4-rank real-acceptance run shows any rank difference, or its rows substituted equal union's (still blind).

### B. PL9q26 has a demonstrated race; R1's live-rows digest never varied
- Log 20:46: unmodified tree-cand26, graph-only replays, server config, 6 wrong of 100,000 calls at 32 requests periodic
  (0 of 100,000 sparse); helper: 0.1-1 divergent rank-steps per scored
  run. Arithmetic: ~2,500 decode steps at 16-32 users x 8 ranks = 20,000 rank-calls x (<3e-5 .. 6e-5) = 0.6-1.2 events, P(>= 1)
  45-70%; one event = one rank verifies other tokens = desync -> hang. PL9q23 has the same two lines.
- R1 ("scores bit-identical on every rank", log 8215): in `rig/kv/b125-scores-s-scores/rank0.txt` the live-rows digest has ONE
  value at bs 1 (205 steps) and ONE at bs 4 (40 steps) ("distinct digests: 2"); the all-buffers digest has 245 distinct values
  and matches across ranks, so R1 rests on that field (sim acceptance, rig collectives), not on the live rows. Test: the queued
  `rig/gpu_slot.sh b125-scores-c bash research/b125/pair_scores.sh c /work/serving/research/b125/q31/tree-cand31`: read BOTH
  digest fields; live rows 2 again = the hook hashes a non-replayed buffer; DIFFER in either = drop the lookup.
- Tonight: yes (the GPU run after chain31, ~21:50).

### C. A check's matching prefix is 3x noisier than the scored run's
- 24 checks (24-32 reference turns) sd 0.0265, min 0.11; 7 scored runs (176 references) sd 0.0082, 0.14-0.16.
- Monte Carlo (check sd x sqrt(28 / refs), registered shrink x1.00 / 0.85 / 0.71 at 0.5 / 0.35 / 0.15): P(scored
  < 0.05) by pooled check mean: 0.09 -> 1.2%, 0.08 -> 4.5%, 0.075 -> 7.9%, 0.07 -> 13%.
- Past nights: every check read prefix >= 0.11, KL <= 0.019, later >= 0.97; the lookup shrinks the prefix (rig x0.82 on
  7 turns, 627 -> 513).

## Claude + Astra (R22) + helpers, Nov 19 22:15 UTC: PL9q31 over PL9q30, decided

Question: does the consensus build (PL9q31) replace the fork gate + barrier (PL9q30) for the Nov 20 run? Astra gave
its call before hearing mine (R22, `research/astra/R22.raw`); the idea helper gave its own (round 18 above).

| who | call | expected gain | own-failure risk |
|---|---|---|---|
| Astra R22 | PL9q31 if ladder + audit pass | +0.26% score (0.44-0.87% fewer steps, -0.06% search, x 0.46) | 1% |
| idea helper 18 | lean PL9q31, P(better) 0.58 | +0.2% on the kernel's own replay | 1-3% |
| fresh Opus audit | SUBMITTABLE WITH RISKS, no defect | - | rank identity of scores unmeasured on 8 ranks |
| Claude | PL9q31 | +0.2..0.26% | ~1% |

What decided it (all measured tonight, all in `rig/RESEARCH_LOG.md`):
- Hypothesis "the second search is cheap on real text": confirmed, +26 us at 32 requests on rings of real token ids at
  the judge's lengths (the synthetic periodic extreme, 236-307 us, is not what text looks like: 16% of tiles hit).
- Hypothesis "both barrier builds are deterministic on real text in the server's graph-only mode": 0 wrong of 320,000
  replays each; the unfixed consensus control 1,226 wrong (0.69% at 32 requests), so the test can see the race.
- Hypothesis "the scores the gates read are bit-identical on every rank when the lattices vary": confirmed on 4 ranks
  with real acceptance, 1,366 of 1,366 steps, after the first tool turned out to hash the wrong buffer (the idea
  helper's catch) and a second one to be confounded by overlapping graph memory (mine).
- Three things the helpers caught that I had wrong or stale: PL9q26 has the race, a check's matching prefix is 3x
  noisier than the scored run's, and the rank-identity evidence rested on a digest that never varied.

Not built, for a next version (sized by helpers and Astra on Nov 19, in the section "the frontier after the lookup"):
continuation lanes gated on consensus (+3.1% score), row pooling at constant total rows (+2.2%), prefill riding the
decode step (+1.0%). The lookup family's walk-or-chain choice is close to exhausted; the next step is width.

## Claude + Astra (R23-R25) + helpers, Nov 20 03:47 UTC: the last night's search and the final result

Final scored run: **2.8166, valid** (was 2.7543): `patch-PL9q31.diff` + the Nov 19 flags; 2.9228 / 2.7626 / 2.8311 /
2.7532 at 1 / 4 / 16 / 32 users. The lookup added 0.2-0.3 tokens per verify step on the judge at every load.

What the two of us tested between 22:45 and 02:00 UTC for the user's target of 3.0 (+7% over the forecast), each
with its number:

| lever | what was measured | verdict |
|---|---|---|
| later-turn prefill pass | ~84 ms per 753-row pass = experts' bytes 11.5 + GEMMs 19 + attention 13 + norms 4.7 + collectives 5.6 + host 4-7 + ~20 unexplained | no dominant term |
| admission gate at 32 users | calibrated model: 14 x1.004, 16 x1.002, 20 x0.995, 32 x0.966 | at its optimum |
| first-turn prefix reuse (Astra) | model +3.0..3.75% IF 5-6K more tokens per first turn were cacheable; judge cache_hit 0.92 where that would print 0.93 | nothing to recover |
| block length 16 (flag) | real weights, lookup on: steps x0.742 (24 v 32, 29 v 34, 19 v 31); step cost on a judge rank x1.31 (fused verify attention is 8-row only; +2-3 experts per rank and layer) | break-even at best |
| wider prefill chunks (Astra) | wave model +0.35..1.34%, +5.2 GB memory | not taken (unchecked, memory class of Nov 17) |
| four replica rows, expert dispatch crossover (Astra) | +0.2%, +0.1% expected | too small |

For a next version, in order of measured size: (1) long blocks only where the lookup's chain is long: the real-weights
turns run in 19-29 steps at 16 tokens against 31-34 at 8 (and 41-42 for the stock walk), so continuation lanes or a
16-row fused verify attention turn the lookup from +5% into -25..-39% steps on copy-heavy replies; (2) row pooling
(+2.2%); (3) prefill riding the decode step (+1.0%).
