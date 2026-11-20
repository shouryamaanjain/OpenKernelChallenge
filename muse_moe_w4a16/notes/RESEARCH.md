# muse_moe_w4a16 research log

## Problem facts
- Per local expert: W13 [8192, 4096] + W2 [4096, 4096] NVFP4 = 28.3 MB (codes 25.2 MB + E4M3 scales 3.1 MB). Every shape
  is memory-bound: time ~ (distinct local experts) x 28.3 MB / BW.
- Routing stats (cases.json seeds + a few others): decode1 2-3 experts (1 token each); decode16 ~10 experts, 20-32
  pairs, max 16/expert; decode32 15-21 experts, 43-55 pairs; verify1 (bs8) 7-10 experts, 11-13 pairs; verify16 (bs128)
  19-25 experts, 170-200 pairs, max 28-49; verify32 (bs256) 25 experts, 316-358 pairs, max 36-149 per expert. The judge
  varies routing per repetition.
- Real byte floors (all touched experts at 4.8 TB/s, H200): d1 ~17.7 us, d16 ~59, d32 ~106, v1 ~53, v16 ~118, v32 ~147.
  TASK.md floors use 0.75 x distinct experts, so they are optimistic.
- Judge H200 SGLang times (from check b5db3829): 80.1, 188.8, 206.1, 152.8, 456.3, 638.5 us. => bandwidth-bound max
  speedup ~3.3x geomean on H200.
- Local H100 SGLang times: 89.7, 183.8, 261.1, 160.3, 400.8, 581.0 us.

## Earlier attempts (Part 1, other machine / earlier today)
- A check run (b5db3829, code not available locally) got 1.893x on H200: 34.0, 102.0, 131.9, 81.0, 232.1, 349.6 us. Its
  log has H200 streaming microbenchmarks: 704 MB at 4.5 TB/s (cp.async or TMA), 72 MB at only ~3.4 TB/s (22 us incl.
  launch).
- sub_v3.py (persistent, LUT decode, cp.async per-warp rings, grid barriers): 1.08x locally.
- sub_v4.py: race for experts with >16 tokens.

## Design notes (v5)
- E2M1 -> BF16 by bit placement: magnitude bits (e1 e0 m) at bf16 bits 8,7,6 and sign at 15 gives value * 2^-126 (the
  0.5 code becomes a bf16 subnormal, which mul.bf16x2 handles); the 2^126 bias is folded into the bf16 block scale:
  scale byte re-encoded as E5M3 of sf*2^7, bf16 = (b<<4) + (224<<7) = sf * 2^119, so code*scale = true * 2^-7 (exact,
  normal), and the epilogue multiplies by gs * 128.
- Word layout per lane per k-step: groups a0 at bits P={6,7,8,15,22,23,24,31} (AND only), a1 at P-3 (<<3), a2 at P-6
  (<<6), a3 in the leftover bits {10,11,13,14,+16} (3 shifts). No layout lets all four groups use one shift+AND
  (translates of {0,1,2,9} cannot tile Z16).
- Shared-memory LUT decode (v3) costs 4 LDS per A-tile: on H200 that plus weight staging nearly saturates the 128 B/clk
  smem pipe. ALU decode is ~11 ops + 4 HMUL2 per 16x16 A-tile.

## Findings, Oct 25 (Part 2)
- Pure TMA bulk-copy streaming on H100 (bench/tma_stream.py): 3.15-3.19 TB/s (94-95%) for 36 KB stages x 4 slots, even
  for 640 KB per SM (decode-1 size: 27 us in-kernel for 85 MB). First 36 KB lands ~2.9 us after issue; with all slots
  issued at once, slots complete ~2 us apart at first (bandwidth shared).
- Shared-memory float atomics (red.shared.add.f32) compile to CAS loops on sm_90: don't use them for split-K.
- mbarrier.arrive (default .release) waits for the arriving thread's outstanding global ops: global atomics/stores just
  before an arrive stall it ~1 us. Keep producer threads free of global traffic (no queue atomics).
- GPU-scope fences under streaming load cost ~3.5 us. Fence-free handoff: sentinel 0xFFFF rows + relaxed counters as
  hints + polling with backoff (see NOTES.md).
- Polling must be cheap: full-row sentinel polls by many warps flooded L2 (verify16 took 1.7 ms once).
- The "last arriver does the epilogue" rule creates positive feedback (one warp becomes permanently slowest). Rotating
  reducer (unit % 8) with mbarrier handoffs is stable.
- Epilogue constants (postw, scales) must be in smem: cold global loads in the reducer path cost ~3 us per unit.
- GOTCHA: a macro named SCHED_RR collides with <sched.h> (pulled in by torch headers). Prefix macros with MOE_.
- Schedules: dynamic atomic queue (producer stalls on atomics) < static round robin (B reloads at every expert switch) <
  static contiguous ranges, chunk-major unit order (B reloads ~1-2 per CTA per GEMM).
- v11 (local H100, bw.py medians): d1 44.6, d16 122, d32 218, v1 104, v16 378, v32 549 us (~1.33x vs SGLang). Verify
  shapes are slow because experts are split into 8-token chunks (weights re-read and re-decoded per chunk).
- Reducer warp (v14): moving the split-K reduction + epilogue off the consumer warps (dedicated warp, 4 partial buffers)
  removed periodic ~6 us stalls (the rotating reducer's partial waits chained). H200 check: 1.581x (d1 34.6, d16 114.3,
  d32 162.1, v1 82.8, v16 309.1, v32 498.1 us). H100 steady state now = DRAM rate.
- Research: triton_kernels' Hopper MXFP4 value layout uses the same bit layout as ours (shifts 0/3/6 + scattered 4th
  field) and multiplies by the 2^126 bias and the scale separately; we fold both into one HMUL2. MonoMoE (arXiv
  2609.04244, FP8 MoE decode mega-kernel on H200): persistent weight-major CTAs, 8 compute + 4 prefetch/epilogue warps,
  readiness flags instead of grid barriers, epilogues on prefetch warps; reaches only 21-58% of H200 DRAM bandwidth at
  bs 1-8.
- Regime B v1 (row-split, 1 m-tile/warp, B via LDG from L1): 8x redundant B traffic, 2x slower stages. v13 (256-K
  granules, 2 m-tiles/warp): stage compute 2408 vs 1731 cycles (regime A) in a microbenchmark; still needs a cost model
  that weights regime-B stages ~1.4-1.8x, and B loads have L2 latency at stage starts.

## Part 3 (Oct 25): wgmma path for experts with > 8 tokens (v15/v16)
- Verify shapes were slow because every 8-token chunk re-decoded (and re-read) the expert's weights. Fix: decode once
  and multiply all of an expert's tokens with wgmma.m64nNk16 RS (A = decoded weights in registers, exactly the mma.sync
  A fragment; B = token tile in shared memory, K-major, no swizzle: LBO 128 B between K halves, SBO 256 B between
  8-token groups). bench/wstage.py checks the mapping (rel err 7e-8) and times it.
- W-stage microbenchmark (H100, 8 warps, per 36 KB-equivalent; regime A = 1766 cycles): N=16 1906, N=32 2074, N=48 2384,
  N=64 2688 with 4 k-steps per wgmma commit group; 16 warps x 1 m-tile is about the same.
- Toolchain: CUDA 13 `-arch=sm_90a` also emits compute_90 PTX, where wgmma does not assemble; use
  `-gencode=arch=compute_90a,code=sm_90a`.
- Registers: the register file is split per SM sub-partition (4 x 16384), warps go round-robin, so any CTA with 9-12
  warps gets at most 168 registers per thread (8 warps: 255). The W path must be inlined (a wgmma pipeline crossing a
  non-inlined call is serialized by ptxas), so all of it shares the kernel's 168.
- ptxas serializes wgmma (C7512/C7520 warnings) on register pressure, or when there is a divergent branch (e.g. `if
  (lane == 0) mbarrier.arrive`) inside the wgmma pipeline: use a predicated PTX arrive instead. Accumulator arrays
  declared in the caller and passed by pointer end up on the stack. Fitting config: 1 m-tile per warp (128-row W units),
  N variants {32, 64} only, 4 k-steps per group.
- mbarrier parity waits cannot tell "one phase behind" from "one phase ahead": every agent that waits on a slot barrier
  must take part in every phase (a loader warp that skipped A stages deadlocked rarely).
- TMA complete_tx bytes landing before the phase's expect_tx were lost (hang): each TMA issuer arrives with its own
  expect_tx before issuing (full barrier count 2: producer + loader).
- 4-byte cp.async gathers of the token tile were slow; v16 packs the W13 token tiles once at kernel start (all CTAs,
  then a fenced counter) and the W13 epilogue writes inter straight into packed W2 tiles; the loader warp issues one TMA
  per stage.
- v15 (cp.async B) on H100: v16 264.5 us (v14 360), v32 376 (v14 531); decode shapes regressed (d1 55.6 vs 45.9).
- Startup (cold L2 every replay, so kernel code also comes from DRAM): routing took 11-22 us on bs 128/256 in v16
  because (a) per-thread smem atomics on hot expert counters serialize, (b) ids were read in dependent 32-wide loops
  (one DRAM round trip per iteration), and (c) the cost-balanced A ranges did ~175 serial binary searches per lane.
  Fixes: stage all ids in smem with one parallel load, warp-aggregated counting, a difference array for per-CTA W cost,
  and computing the A ranges on the reducer warp while the producer starts. Routing now 2.3-4.6 us.
- A fence.proxy.async per producer TMA (needed only while cp.async wrote the ring) delayed the first data.
- TMA/mbarrier: the loader's TMA bytes must not land before an expect_tx of that phase (2-arrival barriers).
- Tail: every shape ends with one CTA running the per-token combine 6-11 us after the other CTAs finish their last unit
  (H100 traces); on d1 that is ~25% of the time. Next target.
- W unit (8 m-tiles x full K, N <= 32) takes ~15-16 us on H100 (cost model said ~13); d16's single W expert makes the
  W13 CTAs finish GEMM1 ~10-20 us after the others.
- Round-robin A units (each CTA takes a share of every expert in turn) removes most of the GEMM1->GEMM2 wait for d1/v1
  (H100: d1 50.2->49.6, v1 105.9->103.3) but costs on d16/d32 (+4, +7 us: more B reloads).
- Marlin's FP4->BF16 (vLLM) is ~22 ops per 8 weights (mask/shift per pair + bias and scale HMUL2s); ours is 11 ALU + 4
  HMUL2.
- H200 checks today: v16c 1.749x, v18b 1.854x (d1 43.1, d16 106.1, d32 137.0, v1 82.2, v16 220.0, v32 301.0 us). The
  judge draws fresh routing seeds per run. H200 SM clock under our load ~1.78 GHz.
- Consumer per-unit overhead: with weights served from L2 (no DRAM limit) an A unit took 1.38 us in v17 vs 1.0 us for
  the bare decode loop; ncu showed ~35% of samples in per-unit bookkeeping (separate descriptor barrier, next-
  descriptor peek, warpsyncs). v18: consumers wait only on the data barrier (descriptor written before the producer's
  release arrive), the loader warp prefetches B rows, predicated arrives -> 1.15 us; H200 1.2 us.
- 16 consumer warps (256 K each): pure decode 9% faster in a microbenchmark, but in the kernel the 96-register budget
  (any CTA > 16 warps) spills hot state and the reducer cannot keep up with 16 partials: 2x slower. setmaxnreg can only
  redistribute the CTA's launch allocation (640 x 96 regs); asking for more hangs.
- Cold code: the judge flushes L2 before each replay, so instructions come from DRAM. Branchy code first run late (the
  combine) is slow: a warm-up pass of the combine at kernel start took ~12 us of startup while cutting the tail by ~5 us
  (net loss). Code that runs at the start or end must be small and branch-light.

## Part 4 (Oct 25, afternoon): races, H200 lab runs, decode limits, cheaper handoffs
- v18j (compact combine staged in the weight ring) failed an H200 check with NaN on d16 rep 40: a consumer warp that
  finished its last unit early staged z into ring slots 0-1 while other warps of the CTA still decoded from them. z's
  high bytes (>= 0x80 for negative values) land on scale bytes, and scale2's exponent bias fold turns them into Inf/NaN.
  Reproduced locally only with a forced lag (tools/lag_v18j.py, tools/freshstress.py); fix = one bar.sync among consumer
  warps at combine entry (v18k). v18k: check 1.951, scored run 1.9609.
- tools/freshstress.py: judge-like stress (fresh routing copied into the captured graph's inputs before every replay).
- "Lab" checks: prepare() builds compile-time variants in parallel threads (and microbenchmarks) and times them
  graph-to-graph with a cold L2, interleaved; prints into the check log (sub_lab1..4.py). One check = one H200 run.
- H200 TMA streaming (all 132 SMs): 36 KB x 4 slots 4.30-4.56 TB/s, x5 4.54-4.67, 73 KB x 3 4.85; 18 KB x 4 4.40-4.51.
  W-stage shapes: 8 strided bulk copies of 1152 B (N=64 stages) 3.32 TB/s (a 3-D tensor-map copy: 4.06), of 2304 B 4.41.
  cp.async.bulk.prefetch.L2 ahead of the TMA loads made every configuration slower (H100 and in-kernel).
- 5 ring slots (postw moved to global): slower on H200 in every shape (lab) and on the judge (1.920).
- Decode is bound by the INT pipe: on Hopper LOP3, SHF, PRMT and IMAD each take 2 cycles per warp instruction per SMSP
  and do not overlap each other; HMUL2/FFMA are full rate on another pipe. Our dequant = 6 LOP3 + 3 IMAD.SHL + 2 SHF +
  ~1 scale op (+4 HMUL2) per 8 codes = ~27 SMSP cycles; decode-only 1730 cycles per 36 KB vs H200 memory time ~1920
  cycles (1.78 GHz). Exhaustive layout search: 11 shift/mask ops is optimal for E2M1 -> BF16 placement (translates of
  {6,7,8,15} cannot tile Z16); multiply-spread tricks fail (left shifts only).
- wgmma RS + decode: N32 2366, N16 2090, N64 2838 cycles per 36 KB-eq (decode 1730, wgmma alone 918/1034/2049): only
  ~40-50% overlap. A 3-deep wait<2> pipeline gains 2%; ptxas silently serializes (DEPBAR 0 after every HGMMA) wait<2>
  with array-indexed A buffers -- check SASS. mma.sync W path (4 m-tiles/warp, ldmatrix B): N16 1970, N32 2628, N64 4124
  (legacy HMMA is half rate on Hopper).
- v20 (16-m-tile W units, 2 m-tiles/warp, 36 KB W stages, separate 2x16 KB token-tile ring): microbench -14%, in-kernel
  per-stage compute -22% (H100), but on H200 only v32 improved (-2.8%); d16/v16 worse. Causes: cold code (8.5 KB stage
  body per N variant; first stage of the first W unit ~13 us on H100), coarser units.
- Cold code: first A unit per CTA ~2.6 us slower than later ones after the L2 flush (mostly the first B load, ~1.1 us is
  code); a warm-up pass of the A loop before the first data cost as much as it saved.
- L2 evict_first policy on the weight TMAs (createpolicy + .L2::cache_hint): small gain (d32 -1.6% on H200 lab).
- A-unit breakdown (clock64, H100): decode+mma ~1680 cycles, post ~220, each mbarrier.arrive ~95 cycles on the arriving
  warp, pempty try_wait ~100. v22: consumers post with a named-barrier bar.arrive (reducer bar.sync per buffer, a shared
  progress counter instead of pempty), the reducer releases A units' ring slots (arrive count 8). H100: d32 214.9 ->
  205.8, v1 102.0 -> 98.4, all shapes better.
- H200 lab results (Oct 25 evening; base = judged kernel, variants timed graph-to-graph, cold L2, interleaved; lab noise
  about +-1.5%): v22 (reducer releases A slots) and v22b/v27 (named-barrier posts, with or without sleep in the progress
  spin) are all slower on H200 than v18k's mbarrier protocol although faster on H100. Cost-model rescaling, early W slot
  release, A-unit pairing (v28, interleaved two units per warp), fast retries without L1 prefetch of W2 rows, pair-drain
  of W stages: none beats the base on H200. H100 is a poor proxy: it is memory-bound where H200 is compute-bound, and
  vice versa for the handoff costs.
- v25b = the win: 16-m-tile W units with two m-tiles per warp (two m64 wgmma per k-step per warpgroup), one granule (128
  K) of all 16 m-tiles per stage = 18 KB of weights + the token tile in one ring slot, fetched with ONE 3-D tensor-map
  TMA (box 144 x 1 x 16 of the [m-tile row][granule][1152 B] view), per-stage drain (an early-release variant kept a
  wgmma group in flight across the stage loop back-edge and ptxas spilled ~2 KB, 1.7x slower). ptxas does honour
  setmaxnreg (consumer code uses up to R221). H200: judged 2.006 (check) / 1.994 (scored run), v32 249.5 us (2.48x), v16
  205.7 (2.30x); lab: v32 -9.7%, v16 -6% vs v24; d16 unchanged on H200 (worse on H100).
- W cost model for 16-m-tile units: {156, 172, 195, 218} (x8 per A unit) slightly better than {136, 150, 170, 190}.
- H200 in-kernel breakdown (lab12, v29 = v25b + wc115; cycles at ~1.78 GHz): A unit = wait ~180 + load_b 120-500
  (amortized; d1's phase-1 dependency wait shows here: 507/unit) + decode+mma ~1650 + post ~125 -> ~2095 = 1.18 us.
  Per-warp decode time: warps on SM sub-partitions 0/1 (sharing with producer / reducer) ~1700 vs ~1610 on 2/3 (5%): the
  CTA paces at the slowest warp. W unit (16 m-tiles, 32 stages) ~48-50K cycles = ~1500/stage vs ~950/stage in the 8w x
  2mt microbenchmark: ~450 cycles of boundary overhead per stage (drain, release arrive, full wait, loads). H200 vs
  H100: post is cheap on H200 (~125) but 360-800 on H100 (pempty coupling while memory-bound).
- Ideas: mbarrier.try_wait with a suspend-time hint for support warps (stop re-polling from stealing issue slots on
  sub-partitions 0/1); offsetting warpgroup 1 by half a unit / half a stage so the two warps of each sub-partition do
  not hit their boundaries at the same time.

## Part 5 (Oct 25, evening): decode op count, cold code, B-reload latency
- Pipe model correction: LOP3/SHF/PRMT run on the ALU pipe (2 cycles/warp-instr/SMSP); IMAD (incl. IMAD.SHL/MOV) runs on
  the FMA pipe and overlaps with ALU. The old decode = 6 LOP3 + 2 SHF + 3 IMAD.SHL (8 ALU).
- New decode layouts (tools in scratch: layout_search*.py, verified bit-exact): (a) v30: a1/a2 via funnel rotates by
  10/13, a3 = ((q & 0x001B001B) * 0x1084) & P (7 ALU + 1 IMAD); (b) 5 ALU: a1/a2 = (q << 3/6) & P (IMAD.SHL), a3 = (lo |
  hi) & P of the 64-bit product (q & 0x6C006C00) * 0x42100 (IMAD.WIDE) -- slower in the A path (IMAD.WIDE is expensive).
  dq.py (H100, per 36 KB-eq): old A path 1938, v30 1763 (-9%), 5-ALU 2027; decode-only 1730/1633/1629.
- v30 (= v29 + 8-op decode): scored 2.068 (d1 2.17, d16 1.85, d32 1.60, v1 1.97, v16 2.40, v32 2.58). New best.
- Scored runs on different judge nodes vary +-2-3% per shape; single runs cannot resolve small changes (use labs).
- v32 (register prefetch of the next unit's B inside the unrolled MMA loop, runtime-conditional): 1.76 on H200. The
  conditional writes to bq made ptxas emit ~250 extra IMAD.MOV/SEL per unit (FMA pipe), invisible on memory-bound H100.
  v34 (templated PF/no-PF copies of the loop): 2.03 (no gain; the second loop copy is more cold code).
- v37 (round-robin A order for no-W phases + dry first pass + MOE_CW): 1.969: d1 +3%, but d16 -8%, d32 -7%, v1 -11%.
  Every extra expert switch (B reload) costs ~1-2 us on H200 under full DRAM load (L2 latency), so RR is bad.
- H100 traces (tools/tl.py, d1): routed 2.2 us, first TMA 4.6, first data 7.2, first unit done 11.1 (its MMA took 3.75
  us vs 0.9 warm: cold instruction fetch, the judge's L2 flush also evicts code), W13->W2 gap 4-7 us (first W2 unit's B
  load ~2.5 us although the expert's W13 completed 6 us earlier), tail ~6 us (combine runs cold). A dry pass of the A
  loop at startup made it worse locally (its code fetch competes with the producer's: first TMA 4.6 -> 5.3 us). Code
  fetch from DRAM is slow (~4 KB/us per SM) and the kernel is ~180 KB of SASS.
- W stage in-kernel (H100, weights L2-resident via DBG_L2SRC, tools/v30_wd*.py): per stage wait 85, comp ~980, drain
  ~100, arrive 17; stage loop ~1270-1380/stage; epilogue 1.5-2.1K cycles per W unit. Replica (bench/wloop.py) of the
  same loop: 1040 (N16) / 1134 (N32) per stage. Warps on SMSP 2/3 (loader, helper) ~5% slower in W units.
- Expert classes (tools/route_classes.py, 40 seeds): v16: A8 72%, 9-16 tokens 17%, W32+ 10%; v32: A8 52%, 9-16 23%, W32+
  25%; d16/d32 ~95% A8; d1/v1 all A8. A 16-token mma.sync path (decode once, 2 HMMA per word) measured 2142 per 36 KB-eq
  vs wgmma N16 2058 in dq.py: not worth it.
- Startup (H100 traces, tools/tl.py + v30_st/v40_st builds): d1: routed 2.2, pairs 2.9, loop start 3.9, first data 7.3,
  first unit posted 11.0 us. The first unit was slow because its token rows (x) came from DRAM under the initial 19 MB
  weight-TMA burst, not cold code: with x prefetched into L2 at kernel start (v40+) it posts at 6.7 us. W shapes (v32):
  routed 4.1, pairs 6.4 (build_pairs 2.3 us at bs 256), packing done 13.6 (median, 7-18), loop start 15.5 us: warp 0's
  red.release.gpu after packing stalls until all packed tiles are visible and every consumer waits for it at the next
  bar.sync. v43 moves the release to the helper warp (consumers bar.arrive 3, helper bar.sync 3).
- v41/v42: constants by cp.async at kernel start, x prefetched to L2, first A TMA issued by thread 0 right after
  build_order (the producer's code is cold), combine polls z rows directly (no ready2 hint) + MOE_CW. v42 scored 2.0714
  (d1 2.238, others ~v30): new best.
- Lab timelines (H100, synthetic routings): W13->W2 transition gap 3.5-7 us on every A shape (all experts' W13 units
  complete at the end of phase 0 with contiguous ranges); tail (last consumer done -> combine done) 4-7 us; CTAs with W
  units on d16/d32 finish 7-18 us after the others. v43 orders no-W phases as two expert groups (each split over all
  CTAs, first group first) so phase 1 starts on experts finished mid phase 0.
- Judge routing statistics (tools/route_wfrac.py): reps with an expert of >= 9 tokens: d16 34.5%, d32 75%, v16/v32 100%.
  The median rep of d32 therefore has W units: W-path overheads (packing, imbalance, cold W code) set d32's score.
- Lab tooling: tools/mklab.py base.py out.py 'tag=-DFLAG' 'tag=SRC:other.py,-DFLAG' ...: variants stored as text patches
  against the base CUDA source (small files), '-DMOE_TRACE' variants print per-shape timelines.
- A microbenchmark mode of mine deadlocked and held /work/.gpu.lock for 8 minutes: GPU benchmarks now get a clock64
  watchdog that traps.
- Scored runs Oct 25 evening (H200, single runs, +-2-3% noise): v42 2.0714, v43 2.0793 (two-group order: d16 +1.6%, v1
  +2.3%), v45 2.0988 (v43 with the prefetch/copies moved off the routing path: warps 1-11 issue them while warp 0 builds
  the schedule). v45 = submission.py.
- A16 (experts with 9-16 tokens on the A path, two MMAs per decoded k-step, B for 16 tokens in registers) needs ~64 more
  registers than the consumer budget: ptxas spilled ~900 instructions kernel-wide. Not viable as is.
- The kernel's W stage loop SASS (~325 instructions per stage) matches the fast replica's; the in-kernel slowdown is a
  runtime effect. Suspend-hint waits for the support warps (MOE_SUSP) do not change it (comp 958 -> 965 cycles).
- W epilogue (tools/add_wd.py instrumentation, H100): the FIRST W unit's epilogue took ~12K cycles (~7 us) with the
  per-element `if (col < ncols)` stores (cold, branchy code: one i-cache miss per branch), later units ~0.6-1K. v49
  makes it branch-free (W13: padding columns are written too -- W2 never reads them; W2: padding columns go to a scratch
  zbuf row) -> first-unit epilogue ~1.4K cycles. Matters for every SM's first W unit (d16/d32 W reps: these SMs finish
  last).
- Tail (H100, d1): last consumer done 39.7 -> combine loop start 42.0 (the MOE_CW dry pass on the critical path) -> z
  rows summed 43.5 (one L2 round trip per route: sequential polls) -> combine done 45.5 -> CTA end 45.7 us. v50: all of
  a token's z rows loaded at once, one retry loop; v51: + no dry pass; v52 = v45 + v49 + v51.
- Per-warp mma.sync W16 (v48, -DMOE_WMMA16: ldmatrix B from the same token tile, 4 HMMA per k-step, no warpgroup
  fences/drains, slot released after the stage's last HMMA issue) passes; local H100 timing d16 -3%, d32 -1%.
- Tail, refined (H100, tools/v53_red2.py: reducer-done + fenced traces, combine poll counts): reducers finish <= 0.5 us
  after their consumers and their z stores are visible <= 0.4 us later, the combine's z poll succeeds on the 1st-2nd try
  -- yet its pass takes 4-6 us: the combine runs cold (code fetched from DRAM at the very end). v53 = v45 + v49 +
  combine with all z rows in one round trip, no dry pass + branch-free reducer epilogue; v55 clears z/inter right after
  the poll and keeps z in registers (straight-line second half); v56 claims combine tokens dynamically (atomic counter
  C_COMB): the SMs that finish first take them and run a dry pass over the claimed token (warming the code while the
  last units finish elsewhere); SMs that find no token left exit at once.
- W-early ordering (v54, MOE_WEARLY): phase 0 = a few A units (packing time), then the CTA's W units, then A; phase 1 W
  units first: W-carrying SMs on d16/d32 otherwise finish ~9 us late (their W2 W unit waits for every W13 W unit, which
  A-first ordering puts at the end of phase 0).
- BUG found in v55/v56 (fixed): clearing a lane's slice of an INTER row as soon as that lane's z slice was complete. A z
  slice has one writer (one W2 m-tile unit), but every W2 unit of the expert reads the WHOLE inter row; still pending
  units then retried on the cleared slice forever (GPU hang, intermittent: tools/hangtest.py repeats one case with a 20
  s per-call watchdog; a watchdog build printed "LOADB HANG cta 60 ... e 30 mt 0"). z slices may be cleared right after
  their poll; inter rows only after the combine's barrier (all z slices complete). Lesson: run local GPU tests with
  `timeout` INSIDE the container (killing `docker exec` leaves the process and the hung kernel running).
- Combine timeline (d1, H100, tools/v53_comb.py with per-step traces): z completion detected 1.2 us after the last
  reducer; then 3.7 us of pure ALU/shuffle/smem code (the 8-way unrolled per-route block, no global stores) and 2.2 us
  for the second half (1.1 us of it the sentinel-clearing stores). Cold code: only one SM runs the d1 combine, so its
  instruction misses go to DRAM. v57: compact combine (rolled loops over the set bits of the route mask, every route's z
  slice gathered with cp.async in one round trip, retry only for stale slices): tail (last reducer -> kernel end) 7.2 ->
  3.8 us on d1. v58 = v54 (W-early) + v57's combine. (v56's dynamic token claiming + dry pass: worse.)

## Part 6 (Oct 25, night): A-path limits, W-shape startup, phase handoff
- A-loop microbenchmark (bench/aloop.py, H100, kernel-identical inner loop, 8 consumer warps): 1478 cycles per 36 KB
  unit; HMMA-bound, not ALU-bound: mma.sync m16n8k16 throughput ~11.8 cycles/SMSP (4 acc chains), latency ~32; removing
  half the HMMAs -> 941; removing the scale HMUL2s -> 1253; 4 acc chains slower (1574). wgmma m64n8k16 RS is far worse
  for N=8 (1334 cycles for the MMAs alone). 4 tightly polling support warps cost 7%.
- Function pointers are code-segment offsets (0x130): instructions cannot be prefetched as data.
- Codes in the judge's weights are uniform random (nvfp4.random_weights): incompressible; scales log2 ~ N(7, 0.4) would
  compress to ~4-5 bits but saves <= 5% of bytes for more decode work. Not pursued.
- Startup of shapes with W experts (H100 traces, tools/addtrace.py slots 60-69): cta_range (468 SASS instructions, cold)
  on the reducer took 3.4 us (d16-W) / 5.5 us (v32) before the first weight TMA; v32 consumers also packed token tiles
  until ~10 us. Cold code costs ~1 us per ~4 KB fetched. v60: compact cta_range (254 instr.) on warp 0 before the first
  TMA; v61: packing by the helper warp (A-first order gives it tens of us; BUG fixed: it must wait for build_pairs,
  named barrier 3); v62: + first TMA issued inside build_order for A-only phase 0 + routing ids loaded before the
  barrier set-up. H100 A/B: v62 -1.5% overall (v32 -3%, d16-W -7%).
- v63: 5 ring slots (MAXM 512 with chunked launches above 512 tokens, post_norm_w as bf16 in shared memory): neutral on
  H100 (DRAM-bound), d1 +3% (bigger start burst); for H200 (more bandwidth with more bytes in flight).
- d1 phase handoff (H100): every CTA finishes W13 by ~24.5 us but the first W2 unit completes at ~31 us; group-1
  experts' W13 counters complete only ~4 us before the end of phase 0 (startup burst + CTA skew), leaving almost no
  slack; reducer step probe (tools/rprobe.py) shows the reducer itself needs only 600-1000 cycles per unit after its
  first (cold, ~5 us) one. TMA bulk stores for the epilogue (v65) are worse on W shapes (+8% v32: they queue behind the
  producer's loads in the SM's TMA unit). Direct counter polling in load_b (v66) is neutral.
- W-stage replica with warpgroup ping-pong (bench/wloop_pp.py, named barriers 4/5 force one warpgroup to decode while
  the other's wgmmas run): slower in every case (static N16 951 vs 849, N32 1061 vs 977, N64 1386 vs 1287 cycles per 18
  KB stage). The W stage is decode-bound for N <= 32 (same per-byte decode as the A path) plus ~300 cycles of TMA
  pipeline overhead per 18 KB stage (full wait, drain, empty arrive: replica 1204 vs 886 static for N16); bigger W
  stages (2 granules) would halve the transitions per byte. (A first version of the ping-pong had unbalanced barrier
  counts and would have deadlocked: warpgroup 0 skips its first turn wait and waits once more at the end.)
- RACE FOUND AND FIXED (all versions up to v70): post() published a consumer warp's partial sums with a relaxed mbarrier
  arrive by lane 0 only, no __syncwarp, so the reducer could read other lanes' stale partials (the previous unit in that
  buffer) -> wrong rows of a unit (row = lane >> 2). Showed up as run-to-run nondeterminism once v61's timing made the
  reducer wait on the barrier more often (tools/determ*.py: same input, compare outputs; localized to the inter rows of
  one expert's last W13 units). Fix: __syncwarp() then a release arrive (tools/fixpost.py). v57/v60/v62/v63/v70 with the
  fix: 0/150 runs differ. Lesson: any per-lane shared-memory data published by one lane's mbarrier arrive needs a warp
  barrier and release semantics.
- B staging (v70): loader TMA-copies the token rows (<= 2 tokens) of an upcoming expert switch into a 16 KB smem buffer.
  Two bugs on the way: the loader read the consumers' pair lists before build_pairs finished (fixed with a pairs_ready
  flag), and the per-lane staging decision must be warp-uniform. Staged W2 rows are validated (sentinels).

## Part 6 H200 labs (Oct 26 00:00 UTC)
- lab17 (base v45): v57 (compact combine) d1 -3.6%; v58 (+ W-early) d1 -4.4%, v16 -1.8%; wmma16 v32 -2.3%, d16 -1.6%, d1
  +2.7%; others within +-1%. H200 W stage (v45, wd): wait 78-87, comp 971-1022, drain 105-128, arrive 16 cycles; loop/32
  1366-1424 per 18 KB stage (memory time ~970); replica on H200: wgmma full 1083 (N16) / 1120 (N32).
- H200 d1 timeline (v57): data0 5.0, phase 0 at 1.28 us/unit (memory-bound would be ~1.08), W2 units ~1.6-1.9 us each
  incl. a ~2.5 us handoff per CTA (1.3 us waiting for the group-1 W13 counters + 1.2 us loading inter rows), tail ~3.4
  us (combine second half ~1.8-2.6 us).
- lab18 (base v57+fix): v62 d16 -2.0%, d32 -1.1%, v32 -0.8%; v62+DQ_PER_CTA=4 geo -0.8% (d16 -3.4%); v63 (5 slots) d1
  +5.5% (start burst) -> rejected; v58 within noise.
- lab19 (base v62+fix): v68 (reducer dry passes) geo -0.4%; v69 (B reuse) -0.1%; v66 0.0%; v70 (B staging) +0.7%; v63
  +0.8%. Judged bases of labs 17/18/19: 2.100 / ~2.109 / ~2.107 (all within noise).
- v71 = v68 + DQ_PER_CTA=4. v73: two-granule W stages (WKG=2: a stage takes two adjacent ring slots, weights then token
  tile; pads to an even slot): correct, deterministic; H100 +1.3% on W shapes (to test).

## Part 7 (Oct 26): first-principles review, fused small-batch kernel (rejected), latency findings
- Judge routing stats (200 seeds, tools/rs2.py, rs3.py): experts d1 2.6, d16 11.5, d32 15.9, v1 8.6, v16 23.0, v32 24.6;
  v32 hot expert median 96 tokens (p90 256): extra W passes (WMAXN 64) mean 1.47 per rep (~6% more bytes); v16 0.36.
  Memory floors at 4.45 TB/s: d1 16.4, d16 73, d32 101, v1 54.5, v16 146, v32 157 us. Ideal (floor + ~5 us fixed) gives
  ~2.74 geomean: we are at ~78% (worst: v32 67%, d1 73%, v16 76%).
- W-stage replica (bench/wloop.py, H100): static 886 cycles/18 KB stage, with the TMA pipeline 1205 (wait +105, compute
  +195 from TMA smem writes, drain/arrive +25); more slots / fewer SMs / producer backoff change nothing. Per-SM ingest
  is NOT the limit (bench/ingest.py: TMA from L2 107 B/cycle on 1 SM, 40-60 B/cycle/SM with all SMs).
- W path smem traffic: wgmma reads the token tile once per m64 instruction -> N/16 B per weight, plus 1.125 B/weight for
  the codes (TMA write + LDS): N=32 needs ~81% of the 128 B/cycle smem bandwidth at memory rate, N>=48 exceeds it. The W
  path for N>=32 is smem/issue bound by construction (wgmma RS); N<=16 can use mma.sync (WMMA16).
- Descriptor arithmetic: 64-bit add + 4 R2UR per wgmma pair; a 32-bit add on the low word (start address field) cuts the
  replica's W stage 2-4% (N32 static 1016 -> 975). In v79.
- SM bandwidth asymmetry (bench/smbw.py, all SMs streaming): two fixed classes, split-half correlation 0.998. H100: 24
  SMs (smid 6,7,32-37,40-43,54,55,78-81,84-87,126,127) +25%; H200 (judge, lab23): 24 SMs (smid 32-43, 78-87, 126,127)
  ~34 vs 27.8 GB/s. v71's dynamic pool absorbs it; a static split weighted by the measured table over-corrected in the
  fused kernel (fast SMs only ~10% faster in-kernel).
- Fused small-batch kernel (fused1.py: per-CTA W13 features -> K-slice of W2 for all rows, y via TMA bulk reductions,
  last-contributor combine): correct, but slower on H100 and H200 (H200 d1x3 54 vs 38 us): static split imbalance (no
  pool), W2 slot MMA loop ~2x its issue bound, bulk-reduce flush ~1100 cycles/slot (TMA queue behind weight loads), cold
  combine ~5 us. Abandoned.
- MOE_DF2 (dataflow interleave of ready W2 units into phase 0 with the two-group order): H200 d1 +10%, v1 +4% (worse).
- L2 latency under the full TMA stream (tools/tlhand.py, H100): 2-5 us per round trip even for L2-resident lines: the
  helper sees a W13 counter complete ~2 us late; 8 KB row loads take 2.5-4.6 us. Every expert switch's B load pays this
  unless issued >= ~5 us ahead; readiness-triggered L1 prefetch (v79) is too late (d1 first W2 rows still 2.3 us). d1 is
  consumer-bound (A unit 2225 cycles incl. load_b 459 vs ~1940 memory).
- v80/v81: 32-bit descriptor add (W shapes -1.3 to -2.6% on H200) + DQ_GRAB 1 for bs 1 (d1 -2%): v81 scored 2.1382
  (best).
- v82 (smem 206 -> 186 KB via bf16 post_norm_w + MAXM 512 with chunked launches; carveout 84% -> 196 KB config, L1 ~55
  KB; note 86% rounds UP to the 228 KB config): load_b unchanged, geo +0.6% (worse). L1 size is not the B-load limit.
- B loads at expert switches wait behind the SM's in-flight TMA data (FIFO response path: ~3-4 units x 36 KB ahead ->
  ~3-4 us); a prefetch must be issued >= 4-5 us before use. d1's W2 rows become ready only ~4 us before use.
- MOE_DF (RR + dataflow for <= 4 experts; needed an early-TMA fix for RR): H200 d1 +6..+12% (worse).
- A16 (9-16 tokens on the A path, two MMAs per decoded word, 128 B registers): blocked by registers. Any variant pushes
  the 224-register consumer region into spills; spills on the per-unit path are catastrophic under the weight stream
  (spilled lines leave the 28 KB L1; each reload is an L2 round trip): +5% (d1) to +23% (d32) on H200 (lab29).
- run_w<NV> as __noinline__ (wgmma pipeline wholly inside): builds without spills (160 B call stack frame).
- H100 DRAM bandwidth does not depend on the access pattern (contiguous per SM vs interleaved, 36/72/18 KB chunks):
  2.80-2.85 TB/s (bench/dram_pattern.py).

## Part 8 (Oct 26): diagnostics on H200, pipeline costs, B-load latency
- lab30: v85 (run_w __noinline__) +8% geo, v85w +3.8%: the W path must stay inline (rejected).
- lab31 (H200, v81 diagnostics): A unit ~1840-1890 cycles on most shapes (memory-bound, ~4.6 TB/s at 1.78 GHz; SM clock
  measured 1.76-1.80 GHz on the judge H200 via clock64/globaltimer); W stage ~1345-1418 cycles per 18 KB (memory ~940):
  W units move bytes at ~64% of the A rate. data0 5.0 us (A shapes) / 6.9 (d16, d32) / 9.0-9.4 (v16, v32); combine tail
  2.8-4.8 us after the last CTA's units; done spread median->max 0.9-1.8 us (A shapes), 6.7 us (v16).
- W-stage replica (bench/wloop*.py, H100): RS wgmma alone (trivial A) costs N16 634 / N32 725 / N64 1042 cycles per 18
  KB stage: a ~20-cycle floor per m64nNk16 per SMSP (A delivery from registers), ~2.5x the tensor math for N <= 32.
  Static decode+wgmma 900 (N16) / 997 (N32); with the TMA/barrier pipeline 1180 / 1327. The pipeline overhead is
  synchronisation, not data: 4 KB TMA stages or barrier-only arrivals (no TMA) cost the same ~1200. Pipelined release
  (no per-stage drain), warpgroup-synchronised polling (one poller + bar.sync, or all poll + bar.sync): no gain. Pair
  stages (one drain per 2 slots) -4..-5% in the replica, 6 x 30 KB slots + pairs -10%; but in-kernel MOE_PD / MOE_ROT
  and a flat W cost model (WC 205-220) all lost or tied on H200 (lab32).
- Per-warp mma.sync vs wgmma (replica): N16 mma.sync 1036 vs wgmma 1179 with the pipeline (same static compute ~895);
  N32 wgmma better (1327 vs 1439).
- Instruction costs (bench/pipes3/4.py, H100, per SMSP): LOP3 2 cycles, HMUL2 1, IMAD 2, IMAD.HI / IMAD.WIDE 4 (so the
  5-ALU decode with a 64-bit product is slower); v30 decode ~20.5 cycles per word, + 1 HMMA ~21.7 (HMMA overlaps), each
  extra HMMA per word +~6. mbarrier try_wait (complete) ~34 cycles, arrive ~55, bar.sync 128 ~33.
- prefetch.global.L1 does NOT allocate in L1 on sm_90 (bench/l1pf.py: 16 x LDG.128 per lane take ~990 cycles after
  prefetch.L1, same as after prefetch.L2, vs ~344 after a real ld.ca). The loader's prefetch_l1 of B rows has only ever
  been an L2 prefetch. A real ld.global.ca by another warp does make L1 hits (bench/l1pf2.py: ~354-426 cycles, also
  under a concurrent TMA stream; ~2970 cycles without the touch under the stream).
- B reloads at expert switches (sub_v86lb.py + tools/lbdbg.py, H100): x rows ~700-900 cycles (L2-resident since the
  kernel-start prefetch), inter rows (phase 1) ~3100-4100 cycles with no retries, 2-4 per warp: 4-8 us per warp. Loader
  touch loads at descriptor time (v87) or a run ahead (v88, next static run from a0..a3) did not lower them.
- v86 = v81 with two control-counter sets alternating by call (generation counter = per-CTA relaxed red.add at exit, the
  other set cleared at kernel start; no __threadfence / last-CTA clean-up at exit): correct, deterministic, 150
  fresh-routing graph replays per scored case; H100 -0.5..-3% vs v81.
- GOTCHA (lab33 timed out, a check lost): a variant that changes a buffer's layout or size (v86's ctrl) must not run
  against a base whose prepare() allocated the old size: make such a version the lab base.
- lab34 (H200, base v86): v81 +0.5% (d1 +2.1%) -> v86's exit protocol is a small win; v88 (loader touches a run ahead)
  +0.3%; DBG_ONEB (no B reload at expert switches, wrong results: an upper bound) -1.2% geo (d16n -3.3%, v1 -2.6%):
  switch stalls are mostly hidden behind the memory-bound ring on H200. Closed.
- lab35: W-early order (lead 4 / 12 A units) +0.7% / +0.3%; a reserved early first unit for W phases (its TMA from
  build_order) +1.0%: on W shapes the consumers start late (build_pairs after the schedule), not the weights. Rejected.
- v86 scored 2.1535 (d1 2.481, d16 1.937, d32 1.623, v1 2.029, v16 2.412, v32 2.613): new best (submission.py).
- pipes5/6 (H100): decode + k HMMA per word = 20.8 / 25.0 / 26.4 / 32.0 / 36.8 SMSP cycles for k = 0..4 (a second HMMA
  per decoded word is nearly free: 16-token per-warp passes are cheap); SHF.L.W, SHL, LOP3, PRMT, IMAD all 2 cycles,
  IADD 1. The decode's 13 instructions per word run at ~62% of issue with 2 or 4 warps per SMSP.
- A16 in the 8-warp layout (v91 separate run loop / v91n out-of-line run / v92 one loop with both B sets): spills every
  time (136-616 B stack), mostly in the W path (stage loop, epilogue) and post: the consumer region is at its register
  limit. A noinline run is compiled under the kernel's 168-register launch bound. A16 needs a 16-warp layout.
- lab36: incremental combine (routes folded in schedule-rank order, one bar.sync per route) +0.7% geo: rejected. Bug
  seen on the way (v93a): an output store only inside the route loop leaves tokens without local routes as torch.empty
  garbage; the zeros come from the store after the loop.
- Startup traces (H200, v93b): early TMA (build_order) at ~1.8 us, consumers after build_pairs 4.0-5.3 us, consumer loop
  4.3-5.6 us, data0 ~5 us: the consumer path (build_pairs, cold) was the bottleneck.
- v94 = v86 + pair lists built by consumer warps 1-7 during build_order (build_pairs7; own prefix of S.cnt; named
  barrier 5) + ctopw by cp.async: lab37 (H200 lab run) -1.2% geo vs v86, every shape better (d1 -2.6%). Output bitwise
  identical to v86. submission.py = v94.
- Further startup chain (H100 traces): the loader warp processes its first descriptor at ~5 us and the producer warp's
  first TMA lands ~3 us after the routing barrier (cold code): every CTA's second unit waited for its weights. v98:
  producer makes both full-barrier arrivals of A stages (loader skips A stages); v99: thread 0 also issues slots 1-3
  right after build_order; v100: real ld.global.cg per 32-B sector of x instead of prefetch.L2 (a parallel experiment
  measured that L2 prefetch instructions leave almost nothing in L2); v101: constants cp.async at kernel start.

## Part 9 (Oct 26 afternoon): tail = sentinel-clearing stores; deferred restore (v107)
- lab40 (H200, base v105): v103 (no pool when W units cover the grid), v104 (staged coalesced W13 epilogue), v105 (x-row
  B kept across expert switches when the token columns are equal: every switch at bs 1) all within noise of v94 (scored
  v105 base 2.160).
- W-stage replica with 16 consumer warps (bench/wloop4wg.py: 4 warpgroups x one m64 block vs 2 x two): N16 pipeline 1116
  vs 1175 cycles/stage, N32 1235 vs 1322, N64 1512 vs 1493 -> only ~5% at N16/N32; not the lever. GOTCHA: wgmma
  accumulators as acc[j][...] made ptxas insert WARPGROUP.DEPBAR after every HGMMA (2.5x slower) -- name them.
- Fine startup/tail traces (sub_v105ft.py, tools/ftrace.py, H100): the combine's post-poll block took 2.3-3.3 us; a dry
  warm-up pass (v106) did NOT help (second pass barely faster: not cold code). Cause: the sentinel-clearing stores (4 x
  16 B per lane per route, 32 B stride = half sectors): without them the block takes ~0.5-1.3 us; coalesced clears still
  ~1.2 us extra.
- v107: inter / zbuf double-buffered by call parity (same parity as the control-counter set, gen / G & 1); each call
  records its routing (prevr[copy][pair] = local expert, +64 for W experts whose inter rows are never written) and
  ctrl[16 + copy] = M * 8; the NEXT call's helper warps restore 0xFFFF in those rows of the other copy, mid-call
  (CLR_DELAY_NS 8000 after the helper starts), one pair per poll period, 512 B coalesced stores. The combine stores
  nothing but the output. tools/altstress.py (alternating batch sizes, eager + graph replays) and freshstress pass.
  lab41 (H200) v107 vs v107 + old end-of-combine clears: d1x2 -2.3%, d1 -4.2%, d1x4 -5.4%, d16 -2.2%, d16n -1.0%, d32
  -1.0%, v1 -2.2%, v16 -0.6%, v32 -0.6%. Judge scored the v107 base 2.1805. submission.py = v107. NOTE for labs:
  variants must share v107's buffer protocol (prevr arg; tools/lab_template.py passes it when present).
- Kernel SASS is 186 KB; by source: W epilogues ~45 KB, scheduling (build_order, cta_range_body, build_pairs7, get_item)
  ~45 KB, W/A stage loops ~33 KB. Startup chain (H100 fine trace, d1): ids 1.0 us, counts 1.5, early TMA 2.3,
  build_order end 3.1, __syncthreads 3.6, consumer loop 4.1, slot-0 data 4.6, B loaded 5.4, first MMA done 6.7-7.4 (cold
  stage_mma ~1.3 us).
- Startup, deep per-item traces (sub_v110 -DMOE_DT, tools/deepstart.py; slots 60+n TMA issue, 68+n loader, 76+n data
  ready, 84+n post, 92+n reducer receive, 100+n epilogue done), H100 d1: slot 0 TMA 2.3 us but its full barrier
  completes only at the loader's first arrival 4.9 us; the producer's own first TMA (slot 1) at 7.2 us, slots 2-4 at
  ~0.5 us intervals (cold code); units 2-4 wait for weights.
- v108 (schedule built on the producer warp, consumers enter their loop right after build_pairs): WORSE (first TMA 4.1
  vs 2.3 us, data0 10 vs 5.9): the consumers' cold loop code fetch competes with the critical path's.
- EARLY4 (warp 0 requests all 4 slots inside build_order, both arrivals): TMAs at 2.3 us, but every warp's post-barrier
  code (loader, consumers) then starts ~3.5 us later: cold instruction fetches queue behind the SM's 144 KB of in-flight
  TMA data on the L2->SM response path (same mechanism as the B-load stalls at expert switches). Net ~+0.5-0.8 us by
  item 7 on H100. CBARW (constants completed on an mbarrier, waited only by their users) did not change it. stage_mma
  cannot be rolled (B fragments in a register array indexed by granule).
- lab42 (H200): CBARW / PROD2ARR / EARLY4 variants all neutral to slightly worse (d1 36.5 base vs 37.3-38.0). With
  EARLY4 slot 0's data is in at 3.8 us but the first unit still ends at 7.3 us (B rows + cold code behind 144 KB of
  in-flight TMA per SM). Startup stays as in v107.
- The helper warp held every CTA until the global W2 completion (S.ready2 written, never read): now polls only the W13
  counts; CTAs exit when their own work is done (helps a following kernel in the layer; standalone neutral).
- Item-kind timelines (-DMOE_IT, tools/itemtl.py, lab printer 'it' variants), H100: d16's CTAs holding the W expert do
  17 A units + W13 unit (~40 us) + W2 unit (~36 us) and finish ~16 us after the others; v16's latest CTAs do 56 A + W13
  (35-44 us) + 11 A + W2 (40-42 us) + 6 pool units. On H100 W units cost ~2x what the cost model (WC16 156 vs CA 8 =
  19.5 A units) assumes. lab43 measures this on H200.
- lab43 (H200) item-kind timelines: A units 1.06-1.12 us median; W units 24-27 us median (p90 26-37) for every N -> a W
  unit ~= 23 A units at N16 (model WC16 156 / CA 8 = 19.5). CTAs holding W units finish late: d16 (no pool in W phases)
  W CTAs 85.3 us (ax20, W13 25.2, A1, W2 24.7) vs others 77.5 (ax40 + Ax19); d32 123 vs 115.6; v16 164.5 vs 157; v32 222
  vs 215. Pool: no pool in W phases (NOPOOLW) d16 +3.6% (89.3 vs 86.2), v16 -3.2% (165.7 vs 171.2), others neutral.
  Plan: retune WC (N16 ~186, N32 ~204, N48 ~220, N64 ~236) and test W-first ordering per phase.
- A16 (v112: 9-16-token experts on the A path, B fragments of both 8-column halves in registers, two 8-column posts per
  unit, nche = 2): spills 432 B even with 232 consumer registers (ptxas uses up to R229), although the loop alone would
  fit; the spills land everywhere (W path, post): the kernel's live state around the 128 B registers. A smem home for
  the second half's B tile needs 64 KB (only with NSLOT 3 + bf16 post-norm weights or MAXM 512). Shelved.
  (bench/a16loop.py's register numbers are meaningless: its B values are constants the compiler rematerializes.)
- Exactness note: bf16(fp32(1 + w) - 1) + 1 in fp32 reproduces fp32(1 + w) for every bf16 w (Sterbenz + the
  representable cases), so a bf16 copy of the post-norm weight in smem would be exact.
- Peer (layer) data, H100: NSLOT 3 helps d1 (-2.4 us) / v1 (-0.8) but hurts v16 (+2.3) / v32 (+6.5). DEPTH3A (sub_v111:
  4 slots allocated; for stages of phases without W units the producer also waits for stage n-3's release) keeps the W
  phases at full depth. HTOUCH: the helper cp.async.ca-loads the inter rows of each CTA's first phase-1 expert into L1
  when that expert's W13 count completes (handoff). Both in lab44 with the WC retune.
- H200 itl: a CTA's first W unit of a kind is ~2-4 us slower than later ones (cold stage loop / epilogue code fetched
  behind the in-flight weights).
- v113 = v111 + 512 tokens per launch (larger batches: consecutive launches in moe_forward; frees 12 KB smem) + A16S
  (flag; needs NSLOT_N=3): experts with 9-16 tokens on the A path; columns 0-7 in B registers, columns 8-15 in a
  per-warp 8 KB shared-memory tile read by ldmatrix.x4 (16-B chunks XOR-swizzled by token), two 8-column posts per unit
  (nche = 2). The tile must follow the A path's permuted k order (repacked weights): chunk 8 j + 2 s + h of a token row
  holds, in word t, the pair at K = 64 j + 16 t + 4 s + 2 h. Fill = 16-B cp.async in natural order (one round trip) +
  in-place register permutation (4-byte cp.async per word: 8x sector amplification behind the weight stream, ~5600
  cycles per fill). Bugs on the way: a stale run-loop exit (d.ncols > 8) re-entered the run every A16 unit (one tile
  fill per unit); the x-row reuse check must not apply to A16 units. Per A16 unit (H100): MMA ~1600 + posts ~400 cycles.
  Local A/B (H100, before the reuse fix): d16 +3%, d32 +7%, v16 +7%, v32 +11% vs v113 base -- H100's W units are
  bandwidth-bound, so this needs H200 numbers.
- WWARM (sub_v111 flag): one dry W item per kind (row-0 unit's variant, ncols 0: one stage, no barriers, scratch stores)
  injected as the consumer loop's first items, through the real call sites. H100: v16 data0 21.5 us (was 9.2), v16
  +3.5%, v32 +7%: the warm-up's own cold code fetch queues behind the startup's in-flight weights. Rejected.
- A16S local A/B (H100) with the reuse fix: d16 +3%, d32 +8%, v16 +8%, v32 +12% vs base; with DQ_PER_CTA 12: d16 -4.6%,
  d32/v16 neutral, v32 +8% (W phases without pool): A16 units cost ~1.3x an A8 unit but the static split counts them
  equal. lab45 (H200) measures it.
- Per-item breakdown tools for later: MOE_IT2 (data wait / B load / post wait per A item), MOE_RT (reducer period),
  MOE_WS (per-warp totals), MOE_WT (first W unit per stage, clock64), A16T; tools/it2local.py runs any lab printer
  locally. Reducer is idle ~55% (period 1.6 us = 0.9 wait + 0.2 sum + 0.3 epilogue); all 8 consumer warps show the same
  totals (no warp skew).

## Part 10 (Oct 26 evening): in-flight depth, startup ramp, code placement, WMMA16
- Judge v107: d1 30.72, d16 95.99, d32 125.11, v1 72.71, v16 192.67, v32 234.27 us. W-path byte share (tools/wfrac.py,
  judge-like routings): d1 0%, d16 2.8%, d32 6.0%, v1 0%, v16 27.4%, v32 50.8% -- d16/d32/v1 are A-path shapes 14-23 us
  above their byte floor.
- Launch: graph replay of our kernel costs the same ~2.6-3.3 us over its CUPTI span as a trivial kernel (any grid /
  smem). The 12 us "gap" in startcmp/gapprobe was the probe's own host sync after the flush (event a recorded on an idle
  GPU). tools/ab.py and the lab template (no sync) are fine.
- Per-SM response FIFO measured (bench/depth_lat2.py; H100 + lab46 'depth' on H200): any load an SM makes (L2 hit or
  DRAM miss alike) waits behind the SM's in-flight TMA bytes, ~29 ns/KB on H100: 144 KB 4.2 us at 3.017 TB/s, 108 KB 2.8
  us, 72 KB 1.6 us at 3.005-3.053 TB/s, 36 KB 0.65 us at 2.88 TB/s. L2 bulk prefetch ahead of TMA only loses BW.
- DEPTHF=K (sub_v114): producer waits for stage n-K's full barrier before issuing stage n (ring keeps 4 slots). H100:
  K=2 total -0.4..-0.8% (d1 -3..-5%), K=1 neutral (d1 better, d16/d32 worse), K=2 on A stages of W phases same total.
  Peer moe8 (static split): cap 1 d32 -11% (slowest CTAs: DRAM fairness). lab46 measures on H200.
- Aggregate completion throughput (tools/aggbw.py; lab printer 'aggbw' for MOE_IT builds), H100: nothing completes
  before ~4 us, 4-8 us at 37% of peak, 8-12 us 75%, steady ~3.2 TB/s after 12-16 us: the startup ramp costs ~7.5 us of
  bandwidth on every shape; handoff dips mid-kernel; W shapes bursty (W items count 16 units at completion).
- EARLY2 (sub_v115): thread 0 issues slots 0 and 1 in build_order (A-only phase 0): second item no longer waits for the
  producer's cold code (U1 9.5 vs 11.3 us on H100 d1); with DEPTHF=2 (ed2) d1 -2.8%, v1 -1.5% (H100).
- ALLT (sub_v115, M <= 8): phase-0 A units take tokens 0..M-1 as their 8 columns (epilogue maps column -> pair via
  S.tp[e][t]; B never reloads in phase 0), plus XS: x rows of M <= 2 staged in smem by cp.async at kernel start. H100:
  no gain. BUG found on the way: the reducer's dry passes (ncols 0) wrote zeros into real inter rows through the token
  table (5% fresh-stress failures): ALLT must exclude ncols 0.
- CODE PLACEMENT MATTERS: a duplicated consumer (consumer_allt) placed by ptxas ~143 KB into the 186 KB kernel made the
  first unit take 8 us instead of 1.5 (cold instruction fetches queued behind the weight stream, several round trips).
  The base consumer's A code sits ~12 KB after the setmaxnreg point. Do not duplicate hot code paths.
- Early x loads with plain __ldg are fine (SASS shows them at kernel start); the slow first unit was code placement.
- WMMA16 (sub_v115): 16-token W units use mma.sync (two n8 tiles) with B by ldmatrix.x4 from the stage's token tile
  (K-major core matrices: per k-step 8-token groups 256 B apart, K halves 128 B apart) instead of RS wgmma (~20 issue
  cycles per instruction that do not overlap the decode). Accumulator layouts match (wgmma m64nN per-warp fragment =
  mma.sync C per n8 tile): epilogues unchanged. Correct (checks, fresh stress v16/v32).
- L1 touches (sub_v115): bench/l1pf3.py shows cp.async.ca 16 B by another warp fills L1 (later load ~430 cycles under
  the weight stream vs ~2900); cp.async.cg does not. The old HTOUCH used the .cg helper (a no-op for L1; lab44 'ht'
  measures nothing). Fixed HTOUCH (helper, handoff rows) and new LTOUCH (loader: every unit whose B differs from the
  previous, up to 3 token rows, one .ca chunk per 32-B sector, W2 rows only when the expert's W13 is complete; stale
  lines are caught by load_b's sentinel retry). HANG on the way: the touches' scratch destination was S.cdiff, which the
  reducer uses for phase 1's cta_range on W shapes -> corrupted ranges -> deadlock; now S.tscr. H100: touches add ~0.2%
  over ed2 (lhd2 -1.5% total vs ed2 -1.3%).
- Under DEPTHF the producer publishes a stage's descriptor before the in-flight wait (more lead for the loader).
- PIPECLAIM (producer requests the next pool claim before emitting the current one): H100 neutral.
- Device function pointers are code-segment offsets (0x1e0), not global addresses: a kernel cannot prefetch its own code
  into L2.
- Scale compression re-checked on the judge weights: codes 92-126 (34 values), per-expert range up to 34, granule range
  <= 29, 8-block groups fit 16 codes only 98.5%: 6-bit codes (2.8% fewer bytes) for ~+4% decode work. Dropped.
- H200 labs: lab44 (v111: WC retune, (broken) HTOUCH, NSLOT 3, DEPTH3A, NPART 8), lab45 (v113: A16S variants), lab46
  (v114: DEPTHF 1/2, H200 depth curve, aggbw base vs df2), lab47 (v115: EARLY2+DEPTHF, PIPECLAIM, LTOUCH/HTOUCH), lab48
  (v115: WMMA16 with WC variants).
- PACK7 (sub_v115): W13 token packing on consumer warps 1-7 right after build_pairs7 (named barrier 4 with warp 0 after
  build_order; one C_XPREP release per warp, target 7G). Correct. H100: packing done at ~4-5 us (was ~8), but on v32
  (17.7K items) it puts ~3-5 us on the CTA-barrier critical path (routed 7.2 -> 11-12 us); on A-first schedules the old
  helper packing was hidden anyway. Useful for W-first CTAs (the peer's W-only hybrid), not for ours.
- FIRSTA (sub_v115): phase 0 with W units: CTA b's item 0 is A unit b, TMA right after build_order (was after
  cta_range_body, ~5.4 us on H100); cta_range balances units [min(G,nA), nA) with one unit of cost charged to those
  CTAs. Correct. H100: first unit a bit earlier, second later; end-to-end within noise except d16 -5% on one routing.
- Finer pool (H100): DQ_GRAB=1 + DQ_PER_CTA=6 with LTOUCH/PIPECLAIM/EARLY2/DEPTHF=2: -0.9% total vs base (-0.4% w/o).
- Oct 27 00:00 UTC queue: labs 44-49 (checks) + scored run of sub_v116c.py = v115 with BASE_FLAGS EARLY2, DEPTHF=2,
  LTOUCH, HTOUCH, PIPECLAIM, DQ_GRAB=1, DQ_PER_CTA=6, WMMA16 (clean file; verified: 27/27 checks incl. judge test
  shapes, skewed, 40 fresh reps on all six scored shapes, edge cases as base). H100 local: combo -0.5% geo.

## Part 11 (Oct 27, 00:00-02:30 UTC): first-principles budget, moe8, W-stage replica
- The judge then ran this account's jobs one at a time (~8-25 min each): results land hours later. Job ids: lab44
  40e25e8b, lab45 ecbe7e11, lab46 e098c2ea, lab47 3b51f0e6, lab48 245b08f1, lab49 d40a0b35, v116c (scored) 193c4119,
  lab50 e758fe20.
- The host was powered off externally at 00:43 and 00:48 UTC (ACPI power key), back at 01:29: /tmp wiped, okc container
  restarted. tools/pollruns.py (repo) now polls jobs and writes profiles/<tag>_status.json.
- lab44 (H200, base v111): wcA +0.10%, ht (broken .cg HTOUCH = no-op) -0.44% (noise floor ~0.5%), s3 (3 slots) -0.34%,
  d3a (depth cap 3 on A-only phases) -0.76% (d1 -2.2, d1x4 -2.5, v1 -1.3, v32 -1.0), p8 +0.11%, wcAp8 +0.12%.
- First-principles budget (H200 floors at 4.45-4.6 TB/s): near-perfect kernel (floor + ~6 us, W path at ~1.06x) ~2.8x;
  we are at 78%. Per A shape we carry 14-21 us of non-streaming time (lab43 itl: d16n d0 6.0 us, ~6 expert-switch items
  at +1.1 us, handoff +1.3, second item +0.9, tail ~1.5); W units run at ~1.5x memory (v32: 129 of ~217 us per CTA in W
  units). Steady A items 1.10-1.12 us = ~4.35 TB/s, which is the 4 x 36 KB ring's own streaming limit on the H200 (73 KB
  x 3 in flight reached 4.85 TB/s), and A compute (~1650 cycles decode+mma + ~200 overhead) is right at that memory
  time: deeper rings alone cannot help.
- Overlap microbenchmark (bench/overlap.py, H100): with 2 warps per SMSP, decode-like code is ALU/issue-bound (20 cycles
  per word with 9 ALU ops); adding one HMMA per word costs only +1.7 cycles (good overlap); HMMA m16n8k16 alone ~6
  cycles per SMSP with 2 warps; a HMUL2 warp slows an ALU warp by ~23% (single-issue bound). A loop = issue/ALU bound.
- moe8 (decode-layer work, dev/moe8_src.py; fused (expert, 64-feature quad) units on 2-CTA clusters, W2 partials by
  red.global, separate sliced combine kernel): their H200 layer A/B shows -4.2..-4.7 us per layer at T = 1 and T = 8 vs
  their embedded copy of our v107-era kernel (PDL overlaps its prologue with the previous kernel there). Standalone on
  the H100 (tools/m8cmp.py, judge-like routings): moe8 is 15-20% SLOWER than v116c at d1 / v1, 25-34% at d16 / d32; 16
  warps x 3 slots + dyn 25 nearly ties at d1 (34.8 vs 33.8). lab50 (sub_lab50.py, tools/mklab_m8.py) measures moe8 8/16
  warps x dyn 0/25 standalone vs v116c on the H200.
- W-stage replica (bench/wloop5.py, H100, data from L2): consumers' barrier waits cost ~120 cycles per stage even when
  the data landed ~4000 cycles earlier (trace -DTRW: TMA issued 3 stages ahead); with the kernel's tight try_wait loop
  (-DFASTWAIT) mode 0 = 1168 / 1268 / 1529 (N16/32/64) vs static no-drain 842 / 959 / 1323. Pipelined release (slot
  freed after the next stage's first commit group) 1058 / 1169 (-9%), but N64 1982: ptxas C7513 serializes it. A full
  software pipeline (mode 30: next stage's wait + code loads mid-stage) gains nothing over mode 0 (1169 / 1273 / 1565).
- lab45 (H200, base v113): A16S variants all worse: a16s +8.2% geo (v32 +26%), a16dq +5.8%, a16c +4.2%, a16cdq +3.6%; s3
  +0.03%. A16 (9-16 tokens on the A path) is dead.
- lab46 (H200, base v114): DEPTHF hurts A shapes on the H200: df2 +0.36% geo (d1x2 +3.8, v1 +1.8, v16 -0.7, v32 -1.6),
  df1 +0.55%, df2a +0.29%. The H200 wants bytes in flight (unlike the H100). The 'depth' probe output was cut: the judge
  returns only the last 16,000 characters of a run's output -> labs must reprint key lines at the end. H200 aggbw
  (itbase): d1 0/0/1.9/2.5/3.8/4.2/4.3 TB/s per 2 us, handoff dip 1.7 at 18-20 us; d16n steady 4.2-4.45 with dips
  2.8-3.4; v32 W13-W phase flat at 2.80 TB/s and W2-W phase 3.13-3.37 (W units at 22.6 GB/s/SM = 1417 cycles per 18 KB
  stage vs 940 memory). d1 first items 1.5 / 2.1 us (cold code, second slot), phase-1 first item 2.8 us.
- WPR (sub_v117: pipelined slot release in the kernel's wgmma loop): a runtime-conditional drain made ptxas serialize
  every wgmma (C7518, +4.6% local); restructured branch-free it spills 128-312 B (one group in flight across the stage
  back-edge needs ~32 more registers). Dropped.
- HMMA/decode overlap (bench/hmma_ops.py, H100, 2 warps/SMSP): mma.sync m16n8k16 costs 6 cycles/SMSP regardless of
  operand freshness; decode alone 19.5 cycles/word (with 2 extra ALU ops), + 1 HMMA 20.9, + 2 HMMA 27.3, + 4 HMMA 41.4:
  dense HMMAs serialize with the decode. mma.sync is only worth it up to 16 tokens per decode (WMMA16); RS wgmma (~31
  cycles/word static at N32) for more. The kernel's A loop is 13.8 SASS instructions per word (4.7 LOP3, 3.8 HMUL2, 1.9
  SHF, 1.6 IMAD, 1 HMMA, 0.44 PRMT, 0.28 LDS); A units are memory-bound on the H200 anyway (~180 cycles of data wait per
  unit in lab12).
- TileLang / Triton (triton_kernels hopper value layout) FP4->BF16 'twiddling' decode = ~14 integer ops + PRMT + 4 HMUL2
  per word; ours is 8 integer ops (+4 HMUL2 with the scale folded): no public decode is cheaper.
- lab47 (H200, base v115): ed2 (EARLY2+DEPTHF2) -0.18%, ed1 +1.06%, pced2 -0.22%, ltd2 (LTOUCH) -0.60%, htd2 (HTOUCH)
  -0.02%, lhd2 (both touches) -1.01% (d1x2 -4.1, d1x4 -2.1, d16n -1.0, v1 -0.9, v32 -1.2).
- lab48 (H200, base v115): w16 (WMMA16) +0.59% (v32 -2.2 but d1 +3.6: code placement), w16c -0.10%, w16ed2 -0.44% (v32
  -1.9), wcA +0.19%. WMMA16 N16 W units: d16 w 23.0 / W 20.1 us (lab43 base 25.2 / 26.3).
- lab49 (H200, base v115): fa (FIRSTA) +0.43%, fp7 +0.83%, g1d6 -0.25%, g1d6pc (PIPECLAIM) +1.03% (d1 +6.0), combo (=
  v116c flags) -0.99%. itcombo: v16 d0 7.3 us (was 8.7-9.4), W-CTAs still done 8 us after the others (162.4 vs 154.6);
  v32 done 208.2 (was 216-221).
- Conclusion of labs 44-49: flags are worth ~1-1.5% in total (touches + EARLY2 + WMMA16, no PIPECLAIM; DEPTHF helps W
  shapes, hurts A shapes). The remaining losses are structural (startup, handoff, W-unit size / N-dependent imbalance,
  per-stage W overhead).
- ncu (local H100, docker exec --privileged: counters are admin-only after the reboot, RmProfilingAdminOnly=1): stall
  breakdown v32 = long_scoreboard 1.55 / wait 0.89 / math 0.52 / barrier 0.40 / no_instruction 0.23 warps per issue; d1
  no_instruction 0.69 (~10%: load_b and producer ~45% no_inst = cold code). Line attribution of inlined code is
  unreliable (dequant SHF/HGMMA attributed to cta_range_body); tools/ncufunc.py aggregates per function.
- moe8 standalone (H100, tools/m8cmp.py): moe8 kernel alone ~= our full kernel at d1 (33.2 vs 33.5 us, 2 experts), +10%
  at v1; its separate combine kernel adds ~6.5 us end-to-end in a standalone graph.
- v116c scored (H200, job 193c4119): 2.1820 (CI 2.149-2.215): d1 29.92 (2.669), d16 97.83 (1.920), d32 128.63 (1.607),
  v1 74.34 (2.025), v16 192.53 (2.408), v32 231.97 (2.688) -- same as v107 within noise. tools/runsum.py prints any
  run's per-shape table. Weakest shapes: d16 / d32 (23-30 us above the byte floor).
- Builds: v118 (v115 + EARLY2, DEPTHF=2, LTOUCH, HTOUCH, DQ_GRAB=1, DQ_PER_CTA=6, WMMA16; no PIPECLAIM), v118m8 (v118 +
  the decode-layer work's moe8 + moe8c for M <= 8; second W2 copy re-cut per 64-feature quad; all checks + fresh stress
  pass locally, moe8 errors 2.5e-3 vs ours 3.2e-3).
- WPROBE (sub_v119): the W loop probes the next stage's full barrier half way through each stage (non-blocking
  test_wait) and skips the blocking wait when it succeeded. Replica (bench/wloop5.py mode 31, FASTWAIT): N16 1168 ->
  1105, N32 1268 -> 1222 cycles/stage (-4..-5%); trace (-DTRW) shows a completed try_wait still costs ~45-100 cycles per
  warp. The rest of the pipeline cost (vs barrier-free 939 / 1019) is spread over LDS-after-wait, drain, arrive.
  In-kernel: no spills, checks + fresh stress pass, H100 neutral (memory-bound). In lab51 with WFIRST.
- 5 ring slots do not fit: SMEM 198,912 B = ring 147,456 + partials 16,384 + Sched 34,752 (+ misc); a fifth 36 KB slot
  needs ~3.4 KB more than the 232,448 B limit (bf16 post-norm weights in Sched would free 8 KB).
- F1 (tools/f1_src.py, fork of moe8): in-kernel combine (F1_COMBINE: every thread fences, done counter, CTAs t < T
  combine token t) is correct but 1-4 us SLOWER than moe8 + its sliced combine kernel on the H100; W2 partials kept in
  registers across same-expert units (F1_ZACC) are correct (fresh-input replays) but spill at 16 warps (96 registers: 72
  B / 136 B) and are slower. 16-warp moe8 + dyn 25 + moe8c ~= our kernel at d1 on the H100 (32.5-34 vs 31.3-32 us),
  7-15% slower at v1.
- lab47 itlhd2 (H200): d1 d0 5.4-5.5 us (4.8 without DEPTHF), items 2.0 / 1.1-1.4 / 2.3-2.8 / then ~1.1 (DEPTHF=2 delays
  the third slot at startup); d16n d0 6.0-6.2, switch items +0.4-0.9 us, handoff item 2.08, end 87.5-91.1.
- Per-N W-unit timing (sub_v119 -DMOE_ITN: kind in bits 0-2, nv code in bits 3-4 of the item stamp; lab template prints
  wN16..WN64 per kind; tools/it2local.py supports it). Local H100: v16 wN16 27.2 / wN32 32.5 / wN48 27.7 / wN64 34.6 us
  medians, WN16 26.3 / WN32 34.1 / WN48 36.7 / WN64 42.3; v32 wN16 25.1 / wN32 26.5 / wN48 28.0, WN16 22.5 / WN32 29.5.
  The "slow first W unit" per CTA is mostly the heaviest-N unit (experts heaviest first), not cold code; CTAs holding
  the hot expert's wN64 + WN64 (77-86 us of W work) end last. H200 (lab49 itcombo v16): hot-expert w ~30.4-33.3 us, W
  ~34.2 us vs the cost model's WC64 = 27.25 A units ~ 30.5 us -> W2 W units underestimated ~12%.
- WMIRROR (sub_v120): phase 1's W units snake in the opposite direction (SNAKE_FLIP(r, ph) at the three mapping sites:
  cta_range cost differences, build_order's W rows, get_item), so the CTAs holding the hot expert's W13 W units (0..31)
  do not also get its W2 W units (they go to 131..116). Correct (checks, fresh stress); H100 neutral.
- Steady A items on the H200 run at the 4 x 36 KB ring's streaming rate (~4.3-4.45 TB/s, aggbw), i.e. ~1.10-1.15 us per
  unit vs ~1.0 at 4.85 TB/s. A fifth slot would fit with bf16 post-norm weights (-8 KB) and MAXM 256 (-6 KB); decide on
  lab52's extended H200 depth curve (144 / 180 / 216 KB in flight).
- Reminder (Part 9, bench/wloop4wg.py): 16 consumer warps for the W path gained only ~5% at N16/N32 in the replica with
  the TMA/barrier pipeline (1116 vs 1175, 1235 vs 1322 cycles/stage); the decode-layer work's 12% (27.5 vs ~31
  cycles/word) is a static (no pipeline) number. A 16-warp refactor is not the W-path lever.
- lab53 (9ef96c27): v118 + itn (per-N W timelines, WPROBE source) + fused-kernel appendix (moe8 16w dyn25 + moe8c vs F1
  with in-kernel combine). lab54 (a00bf48e, base v120): pw4 (bf16 post-norm, 4 slots), s5 (5 slots, MAXM 256), s5nodf,
  wm (WMIRROR), s5wm.
- lab50 (H200, standalone, base v116c flags): moe8 (decode-layer work's fused kernel) + moe8c vs ours: d1x2 27.7 vs 29.5
  (16w dyn25, best), d1 35.0 vs 35.6, d1x4 42.7 vs 43.1, v1 77.0 vs 76.7, d16 96.9 vs 85.8, d16n 100.4 vs 96.9, d32
  144.8 vs 124.3, d32n 164.4 vs 158.1; 8-warp moe8 is 10-30% slower. The fused design is NOT a standalone breakthrough
  (its layer-level gain comes from PDL overlap with the previous kernel). Fused direction shelved; v118m8 (judge check)
  pending as confirmation.
- H200 d1 timeline (itcombo, v116c flags, 3-expert diag): routed 3.3 us, data0 5.6, U0 7.6, consumers done med/max 27.6
  / 28.7, reducer done 29.5, combine end 30.7 / CTA end 30.8; main phase ~3.9 TB/s. A-stage full barriers still take the
  (cold) loader warp's arrival; lab42 showed slot-0 data at 3.8 us with EARLY4 but the first unit still ended at 7.3 us
  (consumer cold code + B rows behind the in-flight weights): startup is code-fetch bound.

## Part 12 (Oct 27, 04:00- UTC): H200 results, startup / i-fetch
- v118 scored (job 8ef1bf8e): 2.2075 (CI 2.174-2.241): d1 27.85 (2.779), d16 101.64 (1.926), d32 126.35 (1.626), v1
  69.41 (2.053), v16 190.71 (2.412), v32 230.76 (2.686). New best (+1.2% vs v116c).
- v118m8 check (30060d84, moe8 + moe8c for M <= 8): 2.155: d1 31.99, v1 72.70 (worse than v118): fused moe8 closed.
- lab51 (v118 base): wp (WPROBE) +1.49% geo, wf (WFIRST) +1.05%, wpwf +1.07%: all worse.
- lab52: nodf (-UDEPTHF) +0.59%, dfw (DEPTHF on W phases only + WPROBE) +1.41%, wpnodf +1.20%: worse.
- lab54 (v120 base): pw4 (bf16 post-norm) +0.15%, s5 (5 slots) +1.52%, s5nodf +1.54%, wm (WMIRROR) +0.03%, s5wm +1.16%.
- lab53 itn (H200, v118 + per-N W items): v32 per-CTA item time 198.9 us = A 77.4 + W 121.5; W units per 36 KB-eq vs A
  1.12 us: wN16 1.17x, wN32 1.44x, wN48 1.64x, wN64 2.1x (W2 alike). v16: A 92.9 + W 59.8 us per CTA. Startup: routed (=
  first TMA issued in build_order) 3.3-3.6 us (A shapes), 4.4-4.8 (d32, v16), 6.4 (v32); data0 5.7-9.1; U0 8.0-10.8.
  aggbw ramp loses ~6.5 us of full-rate time on d1, ~8.6 on d16, ~6.8 on v1, ~11.6 on v32 (= 23% of d1, 8.5% of d16, 10%
  of v1, 5% of v32): the startup is the largest single loss on every shape.
- Nothing faster per byte than ours.
- i-fetch microbenchmarks (bench/ifetch.py, bench/icap.py, H100, all SMs): cold straight-line code costs only ~0.26 us
  over warm when no TMA is in flight; with 72 / 144 KB of TMA per SM in flight the same 32 KB of cold code takes +2.5 /
  +4.9 us (fetches queue behind the weight bytes). Code stays warm up to ~64-96 KB per SM.
- Fine startup traces (tools/mkft.py -> FT slots 90-101; tools/ftrace2.py locally; lab template 'ft' line), H200 lab56
  ftb (v122 = v118 flags): v1 ids in 0.96, count 1.25, TMA0 (build_order) 1.98, sync 3.36, cloop 3.74, loader's first
  descriptor 3.94, producer entry 4.67, B0 6.02, U0 7.52, then ~1.1 us per unit. The loader is not gating on the H200
  (it is on the H100: 6.9 us). B0 - data landing (~4.2) ~1.8 us and U0 - B0 1.5 us are cold consumer code (loop entry +
  load_b, A loop + post) fetched behind the in-flight weight bytes.
- lab56 (H200, base v122): earr (EARLYARR: thread 0 makes both full-barrier arrivals of its early slots) +0.51%, earr1
  (+ only slot 0 early) +0.57%, eacd (+ CDRY: first A unit run once on the not-yet-landed slot to warm the A loop,
  through the same call site) +1.48%, eacd1 +1.20%: all worse. Warming after the burst only queues the warm-up behind
  the weights too (fteacd v1: B0 4.38 but U0 7.84).
- lab55 (H200, base v120): pl2 (WPASSL2) +0.34%, pl2wm +0.14%. Handoff (itn d16): w2desc 54.2 -> load_b 55.6 -> W13
  count seen 56.8 -> rows 57.9 (med): the count poll is one extra round trip (~1.2 us) and it is already complete when
  polled -> NOCNT (sub_v122: W2 rows loaded directly, sentinels decide). IDS8: all routing ids of bs <= 384 in one round
  trip. Both pass check.py (bs 1..257) and freshstress 6 x 120. lab57 (4f022b93) measures them.
- lab57 (H200, base v122): nocnt -0.29% (d1 -1.1, d1x4 -1.4), ids8 +0.48%, ncid -0.06%: noise-level.
- EDISP (sub_v123 flag: register split right after the routing count, consumer warps 1-7 run one dry A unit through the
  loop's own call site before the first weights, then constants + build_pairs7 inside consumer(); warp 0 builds the
  schedule; support warps wait on S.pdone). Hoisted once-only index math spilled 112 B until the prologue read %tid.x
  through volatile asm. Correct (check.py), but on the H100 (lab58 run locally with tools/runlab_local.py) every shape
  is 0.5-2% worse: build_pairs7 now runs cold behind the first weights (pairs 3.1 -> 7.9 us). Dropped.
- lab58 (H200) crashed with an illegal address in prepare(); the same lab runs clean locally. Suspect DBG_L2SRC on the
  H200 (do not use it there). Local itl2: A units with L2-resident weights take 1.02 us (med) on the H100 => the A
  loop's compute ceiling ~4.8-5 TB/s-equivalent: the H200's A units (1.09-1.12 us) are ~8% memory-bound.
- lab59 (146a3ba3): nocnt, stag (MOE_STAG), ltnc (LTOUCHNC: loader warms W2 rows without the ready flag + NOCNT), all3,
  itall trace.
- lab59 (H200, base v123): nocnt +0.09%, stag (MOE_STAG) +0.13%, ltnc (LTOUCHNC + NOCNT) +0.70%, all3 -0.18%: noise.
  Handoff item still 2.1-2.9 us with NOCNT + LTOUCHNC (itall phases).
- Local H100 runs of lab60 (tools/runlab_local.py): ALLT +1.5..4% worse on d1/v1. IT2 (H100): slow items (>1.5 us) are
  31-45% of A items; W shapes show 12-17 us/CTA of post wait in slow items (H100 memory-bound coupling, cf. Part 8); RT:
  reducer period 1.42-1.56 us = pfull wait 0.82-0.97 + sum 0.15 + epilogue 0.26-0.31 (reducer ~70% idle).
- Peer (decode layer, H200 in-layer): a code-warm probe (no flush: code stays in L2) moved moe_kernel by only -0.1..+0.8
  us: DRAM latency of cold code is not a lever (the FIFO queueing of i-fetch behind weight bytes is a separate effect:
  L2-resident code still queues behind them on the SM's response path).
- lab60 (H200, base v123): allt +1.88%, alltnc +1.39% (ALLT dead on H200 too). IT2 (H200) per A item, extra time in slow
  (>1.5 us) items per CTA: B loads (expert switches) d1 2.0, d16n 5.0, d32 4.0, d32n 1.6, v1 4.3, v16 3.6, v32 1.8 us;
  post wait (reducer) 0.2-0.6 on A shapes, 1.7-3.0 on W shapes; data wait 0.3-1.6. Reducer (RT): period 1.11-1.24 us =
  pfull wait 0.39-0.52 + sum 0.16-0.18 + epilogue 0.31-0.38 (busy ~45%).
- BSTAGE (sub_v124 flag): the loader bulk-copies a new run's token rows (<= 4 rows, 32 KB buffer, smem 231.7 KB) when it
  sees the key change; consumers take B from smem (W2 rows sentinel-checked, global fallback); never blocks. Correct
  (check.py 20/20, freshstress 6 x 100, tools/determ7.py bitwise 0/720). H100 local: +1-4% worse, B time up (the
  loader's lead is only ~2 units with DEPTHF=2, the copy itself lands late behind the FIFO). lab61 (0741e9ea) on H200.
- lab61 (H200): BSTAGE bs +1.72%, bsnc +0.68% (worse); IT2 B time per CTA went UP (d16n 5.0 -> 7.3, v1 4.3 -> 6.4): the
  loader's copies are issued only ~2 units ahead (DEPTHF=2) and sit behind that unit's own weights. Dead.
- Structure found in build_order: A-only phases use a two-group split (every CTA takes a share of the first half of the
  experts, then of the second half) -> every CTA switches experts mid-phase at the same moment (likely the periodic
  aggbw dips), plus the global pool switch. NOGRP2 (single split) and LPOOL (sub_v125: per-expert [static | local pool |
  global slice]; local pools first, global slice pool last) written. LPOOL first version left the last expert to one CTA
  (+33% d16n locally: CTA 131 did 100 items); fixed with per-expert global slices (tools/ctadiag.py), but W phases still
  overload CTAs whose long A ranges touch few experts (d32: 4 CTAs at 165 us), and balanced A-only d16n was ~6% worse
  locally. Parked.
- W cost model vs H200 itn medians (A-unit equivalents): N16 19.5 model / ~19.5-20 measured, N32 21.5 / ~23.5, N48 24.4
  / ~27, N64 27.25 / ~32 -> W-CTAs overloaded in phases without a pool (v16 done med 159.6 / max 165.7). lab62
  (a07d366e): wcB {158,188,216,256}, wcC {160,196,226,272}, wcD {152,182,208,244}, itwcB trace.
- lab62 (H200, base v125): wcB -0.64%, wcC -0.34%, wcD -0.70% geo; v16 -2.0..-2.4% in all three (done med->max spread
  v16 6 -> 2.8 us, v32 4.6 -> 2.4). v126 = v125 with WC {152, 182, 208, 244} default. lab63 (b33555f0, an H200 lab run:
  checks exhausted) measures NOGRP2 / NOCNT on v126.
- lab63 (H200 run of v126, b33555f0): 2.1992 (CI 2.166-2.232): d1 28.18 (2.720), d16 96.66 (1.920), d32 129.27 (1.607),
  v1 68.58 (2.061), v16 187.63 (2.446: +1.4% from the W cost retune), v32 232.04 (2.673). Variants: ng -0.08%, nocnt
  +0.13%, ngnc -0.41% (noise). With NOGRP2 the mid-phase aggbw dips shrink but the last ~10 us of d16n still run at ~3.3
  TB/s (phase-1 pool switches + reducer lag + combine).
- EDISP4 (support warps build the pair lists + copy constants; one consumer warp dry-runs the A loop before the burst):
  correct (check 20/20, freshstress, determ7), but on the H100 the support warps' pair lists take until 7-11 us: ptxas
  places the support-role code ~127 KB into the binary (after all consumer code) whatever the source order or
  __builtin_expect, so every step of it is a cold DRAM fetch; with 7 dry warps the dense dry pass also starved warp 0 /
  support warps of issue slots. Startup restructuring stopped here (no H200 gain in 4 attempts today).
- LiquidGEMM (arXiv 2509.01229, W4A8 Hopper): two compute warpgroups each dequantize + MMA their OWN tasks (no shared
  stage barrier), so one WG's waits/drain overlap the other's compute; forced ping-pong/extra dequant WGs were worse.
  Our W path splits every 18 KB stage between both WGs (same full/empty barriers) -> synchronized drains/waits
  (in-kernel W stage ~1.44x A rate vs ~1.0x static replica at N32). Next: W-ImFP = each WG its own half-height W unit
  (128 rows, own stage stream / barriers), desynchronized.

## Part 13 (Oct 27, 10:30- UTC): lossless scale compression (rejected), L2-prefetch start, WGATE, PBST
- lab64 (H200 lab run, base v126): dq4 +0.29%, dq9 +0.38%, grab2 +0.61%, np6 +0.10%, dq2g2 +0.54% (all worse: the pool
  defaults stay). Its base scored 2.2394 (d1 2.738, d16 1.966, d32 1.642, v1 2.123, v16 2.476, v32 2.716): new best.
- Lossless compression is allowed (TASK.md), but the judge's codes are uniform random (8.000 bits/byte: incompressible).
  Scale bytes: 31 distinct values (96..126; clamp [8, 448] bounds them to 80..126), entropy 3.71 bits (bench/sfent.py).
  5-bit scales would cut bytes 4.2% (6-bit, always lossless: 2.8%), but unpacking costs ~2-3 INT ops per scale (+8-11%
  A-loop ALU) and the H200 A loop is compute/memory balanced (A units 1.10-1.12 us; L2-resident 1.02 us at the H100's
  clock; the H200 runs our kernel at ~1.77 GHz per the trace 'GHz' column): no net gain. Rejected.
- bench/l2pf_start.py (H100, all SMs, cold L2): cp.async.bulk.prefetch.L2 of 4 x 36 KB per SM at t0, TMAs later: the
  first stage lands LATER (8.5 vs 5.4 us), the last at the same time; 8 dependent cold loads issued during the burst
  take 11.2-11.4 us either way (3.7 us with no burst). DRAM queues, not only the SM's response FIFO, delay any cold load
  behind a start-up burst. L2-prefetch start rejected.
- H200 fine traces (lab56 ftb) per shape: v32 pairs (build_pairs7, 7 warps, 2048 routes) end at 5.31 us, counting 0.9 us
  -> sync 5.9 (A shapes ~3.4); W shapes then wait for all CTAs' token-tile packing. Worth ~0.6% geo at most (long
  shapes).
- WGATE (sub_v127 flag, implies CDRY): thread 0 publishes the first slots' descriptors but defers their TMAs; consumers
  run the first A unit dry (zero B, unlanded slot) through the loop's own code, then issue the unit's token rows, and
  the last warp (shared atomic, no bar.sync: a barrier would wait for the loads) requests the deferred slots and opens
  the producer's gate. WGATE1: slot 0 still goes out at the routing, slots 1+ gated.
- PBST (sub_v127 flag): the PRODUCER stages a new A run's token rows (<= 4) into the BSTAGE buffer before that unit's
  weight TMA (BSTAGE's loader copies were issued after the unit's own weights); W2 rows only when ready1[e]; consumers
  use BSTAGE's staged path (sentinel-checked, global fallback).
- lab65 (H200 lab run, base v127 = v126): wg (WGATE) +16.0% geo (d1 +22.7: U0 12.5 vs 7.55 us), wg1 +14.8%, pb (PBST)
  +3.9% (d1 +10.5, d16 +4.2; IT2 B per CTA d16n 7.4 us vs 5.0 base, phase 1 starts ~4-5 us later), wgpb +22.1%. Both
  dead. Lessons: (1) the dry unit is a full unit of decode (~1 us) plus cold-code fetches that are LATENCY-bound
  (sequential i-cache misses, ~0.5-1 us per new code region even with no burst in flight; ftwg d1: cloop 3.81 -> first
  key-change block 5.02), so gating the weights behind it serializes ~3-5 us; bench/ifetch's 0.26 us per 32 KB was
  straight-line code. (2) Staging B rows in shared memory loses on the H200 whoever issues the copy (BSTAGE loader
  +1.7%, PBST producer +3.9%); the 32 KB buffer also moves the carveout to 228 KB (L1 60 -> 28 KB).
- bench/startburst.py (H100, flush by mul_ = dirty L2, so absolute times are pessimistic): one 36 KB TMA per SM at t0
  lands at 2.98 us (p90 3.23); every SM in its own 2 MB pages 3.14 (TLB cost ~0.16 us: small); a second stage issued
  together delays the first by ~0.35 us (p90 +0.8). So slot 0 is not what holds the A shapes' first unit to ~6 us: the
  consumer's loop-entry / wait / load_b code runs cold behind the burst (cloop 3.78 -> load_b issued 6.08).
- lab66 (H200 lab run, base v127): pad32 (+32 KB unused smem: carveout 196 -> 228 KB, L1 60 -> 28 KB), alltx (ALLT
  without its 16 KB x staging), d1b (bs 1: x[0] into L1 by cp.async.ca at kernel start), dqs4 / dqs2 (dynamic pool in 4
  / 2 segments, CTAs claim from their own segment first), tlbw (one load per 2 MB weight page at start).
- lab66 results: pad32 +0.62% (carveout 196 -> 228 KB / L1 60 -> 28 KB costs only ~0.6%: PBST/ALLT losses were not
  mainly the carveout), alltx +1.72% (ALLT's code costs ~1.5% even on M > 8 shapes where it is inactive: code layout),
  d1b +0.42% (d1 +0.6: B0 is not d1's bottleneck), tlbw +0.29% (TLB not a factor), dqs4 +1.62% (d1 +5.1: extra
  end-of-pool probe round trips), dqs2 +0.84%. Nothing gains; small no-op-ish code changes cost 0.3-0.6% (layout).
- Code map (tools/codemap.py on nvdisasm -g): 192 KB kernel; prologue/routing 0-15 KB, build_order 15-34, consumer +
  load_b 34-45, A loop 45-54, W path (3 wgmma variants + WMMA16 + epilogues) 54-130 KB, combine 130-136, support roles
  (helper, loader, reducer, producer) 135-178. ncu (earlier): v32 no_instruction stalls ~6%: steady state is fine.
- IT2 trace now carries per-item flags (phase, key change); the lab analyzer prints "B by class"
  (tools/lab_template.py). Local H100 (lab67t): phase-0 switches cost ~0.30 us of B each (x rows, LTOUCH-warmed),
  PHASE-1 switches ~1.0-1.1 us each (d16n 3.9 / CTA = 4.0-4.2 us, v1 3.3-3.5, d32 2.5-2.7, v16 2.2-2.8) plus the first
  phase-1 item 1.2-3.2 us. DBG_B counters (tools/dbgb.py): ~85% of W2 runs ARE warmed by LTOUCH (bs 16: 2.86 of 3.35 per
  CTA), count polls ~0.05, row retries 0. W2NC (first try via __ldg like phase 0) changes nothing (~1.05 us). Likely
  cause: most phase-1 switches come from the dynamic pool, whose units are claimed just in time (atomic reply ~1.5 us
  behind the in-flight weights) so the loader's touch (another ~1.6 us) lands after the consumer needs the rows.
  Candidates in lab67: PC1 (pipelined claims in phase 1 when its pool has >= 4 units / CTA; PIPECLAIM in both phases had
  cost d1 +6% via end imbalance of a tiny pool), DQ1_PER_CTA 3 / 9 (phase-1 pool size), nolt.
- lab67 (H200, H200 lab run): pc1 +0.24%, dq13 -0.15%, nolt +0.09%, dq19 +0.04% (noise). H200 "B by class" (i2): phase-0
  switch B 0.28-0.30 us each, PHASE-1 switch B 0.93-0.97 us each (d16n 4.0 / CTA = 3.67 us, v1 3.04, d32 2.74, v16
  2.47), first phase-1 item B 1.13-1.57 us. LTOUCH off changes nothing (H200 and H100).
- L1 bisection (local H100): DBG_B3 (phase-1 rows loaded twice back to back): the SECOND load is as slow (0.99 us) ->
  inter rows are never retained in L1 in the kernel; DBG_B3X (phase-0 x rows twice): second load 0.29 us = L1 hit. Not
  the helper's clearing stores (DBG_NOCLR, CLRNA unchanged), not the carveout, not TLB. bench/l2rw.py: in a plain
  kernel, rows written in-kernel by other SMs in 16-B pieces DO hit L1 on a reload (0.16 us; L2 0.51, DRAM 0.93), also
  with 194-226 KB of dynamic smem; bench/l1fifo.py: L1 hits stay 0.26-0.29 us with 72-144 KB of TMA in flight.
  Hypothesis under test: this SM's own reducer stores 2-byte pieces into the same inter rows in phase 0 (partially valid
  L1 lines); INA = those stores with st.global.L1::no_allocate (ZNA: the z stores too).
- lab68 (H200): ina +0.38%, inazna +0.66%, inalt5 +0.92%, inanc +0.63%; i2ina phase-1 switch B unchanged (0.91-0.95).
- More L1 bisection (local): DBG_B3 with __ldg for both loads: second load still ~1 us; DBG_B3P1X (x rows reloaded at a
  phase-1 switch): 272-375 ns (L1 hit) -> L1 works in phase 1, only the inter rows never stay in it. bench/l2rw.py with
  a 64 MB torch.full buffer, rows written in-kernel by other SMs, by the reader SM itself, or as 2-byte stores: all
  reload from L1 in 0.13-0.19 us. Not reproduced outside the kernel; mechanism unknown. DBG_B5: per W2 run, warp 0
  spends 60-180 ns in the ready1 block and 1.1-1.5 us in the loads + sentinel check (H100).
- PBST (local, class-wise): staging x rows makes phase-0 switches SLOWER (B 0.29 -> 0.65-0.72 us); PBST_W2 (W2 runs
  only) leaves phase-1 switch B at 1.1 us and worsens the first phase-1 item (staged copies issued too late: most
  phase-1 switches are pool units claimed just in time).
- PC1 + PBST_W2 (pipelined phase-1 claims + producer-staged W2 rows; local): phase-1 switch B still 1.08-1.29 us. So
  inter rows are slow to arrive by ANY path (L1 touch, reload, TMA staging issued ~2 units ahead), while x rows are L1
  hits. Mechanism still unknown (benchmarks of every write pattern reload from L1 fine). Parked: next would be measuring
  the TMA staging copy's own latency for inter vs x rows, and an L2::evict_last policy on the inter stores.
- lab69 (H200): htl (HTLATE: helper touches the first phase-1 rows at the end of phase 0) +0.75%; d3 (DEPTHF=3) +0.30%;
  dq10 (DQ1_PER_CTA=0: no phase-1 pool) -0.43% geo (d16n -1.6, v1 -1.6, d32 -0.9, d32n -0.6, d1 -0.6, but d16 +2.2):
  phase-1 switches 3.8 -> 1.0 per CTA (i2dq10 d16n B 3.67 -> 1.02 us/CTA), imbalance up. First gain of the day. Next:
  DQ1A (no / small phase-1 pool only in A-only phase 1), DQ1_PER_CTA=1.
- MOE_WT W-stage trace fixed (slot collisions with item/stage traces; NV in slot 92; lab "W stages" line). Local H100:
  first W unit stages wait ~140-150 cycles (p50), compute N32 ~1000, N48 ~1120, N64 ~1290 cycles = the replica's.
- lab70 (H200): dq10a -0.53%, dq11 (1-unit phase-1 pool) -0.68% (d16n -2.5, v1 -2.0, d32 -1.3, d32n -1.5, but v16 +0.6),
  dq11a (1-unit pool in A-only phase 1, default pool when phase 1 has W units) -0.68% (d16n -2.2, v1 -2.2, d32n -1.3, W
  shapes neutral). H200 MOE_WT: first W unit's stages wait p50 ~140 cycles (barrier cost only), compute p50 N32
  972-1023, N48 1107-1110, N64 1288 cycles = the replica's static loop: the W path is compute-bound in-kernel.
- STG2 (sub_v127): the helper bulk-copies two phase-1 runs' W2 rows into the BSTAGE buffer as soon as their W13 counts
  complete (the CTA's first phase-1 run and its group-2 run, known from the static ranges; key-tagged, never blocks; the
  consumers publish their current W2 run key so the helper can tell when a staging would be too late).
- STG2 local (H100), also with the copy delayed 3 / 8 us after the count completed: first phase-1 item B 1.3-2.4 us
  (base 1.2-1.8), group-switch B unchanged, and phase-0 switch B 0.29 -> 0.38 us (32 KB buffer: L1 60 -> 28 KB).
  Shelved.
- sub_v128.py = v127 with DQ1_PER_CTA=1 + DQ1A in BASE_FLAGS (lab70's dq11a, -0.68%).
- CORRECTION of the L1 bisection: the kind-1 (x rows) load_b returns without waiting (the loads complete inside
  stage_mma), so its IT2 "B" (0.29 us) is only the issue time; DBG_B3X / B3P1X / IX "reloads" measured issue, not hits.
  The valid tests (kind-2 path, data consumed by the sentinel check): reload of inter rows 0.97 us AND of x rows through
  the same path 0.95 us (DBG_XI) -> in the kernel NO global reload hits L1, whatever the data, although standalone
  benchmarks (l1fifo, l2rw: TMA stream, 194-226 KB smem, in-kernel-written rows) reload from L1 in 0.16-0.29 us. Item
  times are what count: phase-0 switch item +0.5 us (H100) / +0.35 (H200) over a same-expert item, phase-1 switch item
  +1.0 / +0.9.
- W2SPEC (phase-1 rows not waited for in load_b; sentinel check after the unit's MMAs, reload + redo if stale; one
  stage_mma call site): correct (check 18/18, skewed, fresh stress), B 1.04 -> 0.41 us but the phase-1 switch ITEM time
  is unchanged (2.29 -> 2.37 us): the latency moves into the first MMA. +1,460 SASS instructions. Not adopted.
- Suspect for the missing L1 hits: the helper's ld.relaxed.gpu count polls every ~200 ns (gpu-scope strong loads may
  invalidate the SM's L1). DBG_HSLEEP=4000 test (lab75t).
- STG2 trace (tools/stg2trace.py, local): at bs 8 / 16 the helper stages run A ~20 us before the consumers reach it and
  the staged path is used on all 132 CTAs with no stale rows; at bs 1 the group-1 W13 completes only ~2 us before the
  handoff (11-69 of 132 CTAs stage at all). Yet the first phase-1 item's B stays 1.3-2 us. Unexplained.
- WARM2 (a dummy column-less W2 run through the consumer's key-change block while waiting for slot 0: warms load_b's W2
  code): correct (check 18/18, stress), first phase-1 item B unchanged (1.1-1.9 us). Not cold code.
- Phase-1 B cost: every mechanism tried (L1 warm, smem staging by loader / producer / helper, speculation, store hints,
  code warming) leaves ~1 us per W2 run start. Only fewer W2 runs helped (dq11a). Parked.
- P1C (phase 1 split contiguously, no group switch; the A-only phase-0 split keeps its two groups): correct (check
  18/18, skewed, stress). WGS (k-steps per wgmma commit group) local MOE_WT: GS=4 everywhere N48 1180-1206 vs 1111-1121,
  N64 1340 vs 1300; GS=1 no better: the default (2 for N >= 48, 4 below) stays. LT_SKIPN (no LTOUCH for the first n
  descriptors; lab67's nolt was -0.8..-1.6% on the d1 shapes, +1.1% on d16).
- H200 labs: lab71 (v128: dq12, p04, p08, i2, dq10), lab72 (d3, nodf, i2d3, i2nodf, w2s), lab73 (p1c, p1cdq0, ng, i2p1c,
  i2), lab75 (lts4, lts8, nolt, noht, ltsnh).

## Part 14 (Oct 27, 17:00- UTC): where the remaining time is, cold W code, WBLK, W2ST
- Gap accounting (300-seed route stats, var/routestats.py): mean distinct local experts d1 2.6, d16 11.7, d32 15.7, v1
  8.4, v16 22.6, v32 24.6 (W experts 0 / 0.3 / 0.9 / 0 / 6.1 / 12.0, W passes v32 13.4 -> ~40 MB of re-read weights). At
  4.5 TB/s + ~4 us fixed: ideal d1 20.4, d16 77.6, d32 102.7, v1 56.8, v16 146, v32 167.5 us -> geomean ~2.9x; we are at
  2.24 (v126). Biggest log gaps: d1 (startup / tail), v32 + v16 (W units), d16 / d32.
- A path steady state is NOT the lever: the kernel's own stage_mma in isolation (bench/aloop.py) = 21.7 cycles per
  warp-word = 785 ns per 36 KB unit at 1.77 GHz (4 warps / SMSP: 750 ns); H200 same-expert items 1.12-1.17 us are within
  4-8% of the DRAM streaming rate (36 KB / (4.5 TB/s / 132) = 1.08 us). Decode alternatives (64-bit products) slower
  (25.5 cycles; already known from Part 8: IMAD.WIDE / IMAD.HI 4 cycles). bench/pipes.py: ALU-pipe ops (LOP3, SHF, PRMT)
  ~2.3-2.6 cycles per warp-instruction per SMSP, IMAD.SHL / HMUL2 ~1.4-2.
- MOE_WS fixed: post()'s per-call global read-modify-write (g_wsp) queued behind the weights and inflated "post" to ~0.6
  us; register / smem accounting only now (sub_v129). H100 per A item: dw 0.15-0.45, B 0.04-0.18 (mean), mma 0.75-0.83,
  post 0.10 (d1, v1) - 0.38 us (W-containing shapes).
- MOE_WU (sub_v129, tools/wutrace.py, lab 'wu' analyzer): per W unit of warp 0: stage-0 wait | 32-stage loop | epilogue
  | post. H100: the loop is ~85-95%; but the FIRST execution of each run_w<NV> per CTA pays cold code: stage 0 compute
  7.9-10.2K cycles (vs ~1.1K), W13 / W2 epilogues 4-10 us where a CTA runs that variant once (0.5-1 us when warm). W2ST
  (W2 epilogue staged through the partial buffers, 16-B stores) does not help: the cost is cold code, not the scattered
  stores.
- WBLK (sub_v129 flag): W units in proportional contiguous blocks per CTA instead of the snake: a CTA's units are one or
  two experts' (one token variant) and its phase-1 block is the same expert pass as its phase-0 block (32 vs 16 units
  per pass). H100 wu: W units 3-22% faster (epilogues warm: v16 W13 N64 epi 7.1 -> 1.3 us), but every shape is 1-4%
  slower overall, incl. d1 / v1 which run no W code (layout) and v32 (+3%: per-CTA W cost-model errors no longer average
  out; WPOOL keeps the dynamic pool in W phases: v32 +1.5%). Lower WC does not fix it. H200: lab78.
- Code layout sensitivity: any code change moves unrelated shapes by +-1-4% on the H100 (+-0.3-0.6% on the H200): A/B of
  structural changes are confounded by layout. The first A unit touches ~70 KB of cold code (prologue 15 KB, build_order
  19, consumer + load_b 11, A loop 9, support roles), ~40 KB of it behind the in-flight weights.
- EDISP / EDISP4 (early role split, consumers dry-run the A path before the weights) pass check 18/18 + skewed + stress
  in v128; never measured on the H200 (lab58 crashed on DBG_L2SRC): lab77.
- H200 labs: lab77 (edisp, edisp4, wu, ws, fted), lab78 (v129: wblk, wbwc1, wbpl, wuwb, wu).
- Code map of the default v129 build (12,016 SASS instructions = 192 KB): W epilogues ~45 KB (epilogue_w 23.9 KB,
  epilogue_w13s 13.1 KB, + inlined bf16 conversions), dequant 12.6, run_w 8.7, cta_range_body 8.7, build_pairs7 8.5,
  build_order 8.4. WCE (sub_v129 flag: compact W epilogues, a rolled loop over two accumulator quads + a static register
  shift by 8) -> 10,536 instructions, W epilogues ~9 -> ~5 KB per variant, no spills; H100 wu: cold epilogues 2-4 us
  shorter (bs 128 W13 N64 7.0 -> 3.3, W2 N32 4.3 -> 1.0), warm ones +0.2; kernel times flat on the H100.
- H200 v32 end imbalance (lab70 i2): done 219.5 / 222.6 / 230.0 us (median -> max 7.4 us), the late CTAs 116-131 hold 4
  + 2 W units. WPOOL=n (sub_v129): a dynamic pool of n A units per CTA also in phases whose W units cover the grid (they
  had none). Local H100 neutral (lab80).
- Old H200 fine traces (labs 56-59): on W shapes U1 comes 3.6-3.75 us after U0 (A shapes 1.2): EARLY2 issues slot 1
  early only in phases without W units. EARLY2W (sub_v129): also in W phases when item 1 is an A unit. H100: U1 - U0 3.1
  -> 1.3 us but U0 and the producer's entry 1.5-2.3 us later (36 KB more in flight ahead of the cold code); equal by U3.
  FIRSTA (each CTA's first phase-0 item = A unit b, issued before cta_range) still correct on v129.
- RED_SMSP0 (reducer warp on SMSP 0, producer on SMSP 1), L2-resident weights (consumer-bound regime): warps 0 / 4 stay
  fastest (712-723 ns stage_mma) and SMSP 1's warps slowest (743-760): the ~5-8% per-SMSP spread is not the reducer. A
  item in that regime: dw 0.06 + B 0.07 + stage_mma 0.73-0.79 + post 0.1 us.
- H200 labs: lab77 (edisp, edisp4, wu, ws, fted), lab80 (wp2, wp4, wp6, wp4ce, i2wp4), lab79 (wce, wcebk, wcebp, wuce,
  wsce), lab78 (wblk, wbwc1, wbpl, wuwb, wu), lab81 (fa, fawce, fawp4, fcw, i2fa). Prepared, not run: lab82 (e2w, e2wfa,
  e2wce, ftb, fte2w).
- Cross-build bitwise check (tools/xbitwise.py, 28 inputs incl. bs 4/33/257/skewed, 2 reps): WCE, WPOOL=4, EARLY2W,
  FIRSTA, WBLK and all four combined give outputs identical to the v129 base (scheduling / code shape only).
- post() split (sub_v129 MOE_WS with a shared per-warp accumulator S.wsp), L2-resident weights (consumer-bound, H100):
  post 124-156 ns of which the empty-buffer wait is only 42-54 ns; dw 43-62 ns. The trace's own globaltimer reads
  inflate both; real per-item barrier overhead ~100-150 ns of ~1 us. Batching two A units per post (one release arrive
  per 2 units; NPART=2 x 32 B keeps the 16 KB) would save ~3% of A item time: not started (decide on lab77 ws).

## Part 15 (Oct 28, 00:00- UTC): H200 results, W path private slots (PSLOT)
- lab77 (H200, v128 base): edisp +2.50% geo, edisp4 +3.76% (d1 +10%): both dead. H200 'wu' (W-unit breakdown): v32 W13
  N16/N32/N48 loops 652/839/958 ns per 18 KB stage (memory ~553), totals 21.6/27.5/31.4 us = 19.4/24.8/28.3 A-unit
  equivalents (cost model WC16/32/48 = 19/22.75/26: N32+ underestimated ~10%; v32's late CTAs hold 4 W units). d16/d32 W
  units (one per CTA, cold) cost 22.5/27.3 A. 'ws' per A item (ns, dw/B/mma/post): ~70-100 / 35-150 / 720-860 / 93-178 =
  1.0-1.1 us, at the DRAM rate (items 1.11 us = 4.38 TB/s).
- lab80 (WPOOL): +0.39..+0.67% (v32 +1.2..+1.6) dead; wp4ce -0.09. lab79: WCE -0.03% (neutral), WCE+WBLK +2.5%. lab78:
  WBLK +3.1%, +WC144.. +3.4%: dead on the H200 too.
- Per-shape budget (H200, lab ev lines): fixed overhead ~11.5 us on d1 (startup to U0 7.55 vs ~4 ideal, handoff ~1.7,
  tail 3.2 = done med->max 1.1 + reducer 0.8 + combine 1.2), ~15 us on d16n (startup 7.6, mid 2.9, tail 4.4).
- Launch overhead (bench/launch_ovh.py, H100): graph replay = in-kernel span + 3.1 us for every configuration (1 CTA x
  32 threads ... 132 x 384 x 227 KB smem): no hidden launch cost in our configuration.
- bench/bwss.py (steady-state DRAM read BW, common window of all SMs, cold L2), H100: 36 KB x 2..6 in flight 3.09-3.18
  TB/s, interleaved chunks across SMs 3.17-3.22, 72 KB x 2 3.12, 18 KB x 8 3.05; ramp-inclusive within 2%. The old depth
  probe was not hiding bandwidth. In lab85 for the H200.
- W-loop replica, warpgroup-PRIVATE slots (bench/wloop6.py modes 40-44, H100, L2-resident data, cycles per 18 KB): each
  ring slot holds ONE warpgroup's 8 m-tiles (KC granules) + the granules' token tiles; each WG waits on / releases only
  its own slots. KC=2 (36 KB slots): N16 1168 -> 1042 (-11%), N32 1268 -> 1118 (-12%); KC=1: N48 1463 -> 1325 (-9%), N64
  1476 -> 1449 (-2%); 8 x 18 KB KC=1 N32 1185. Stagger of WG1 (300-1200 cycles): no change. Sync-only (no data movement
  after the fill) 1013 / 1095 vs static-with-drain 962 / 1001. Deferred release (no drain, release after the next slot's
  first group) 1373 / 1550: ptxas serializes again. Static no-drain ceiling 842 / 959.
- PSLOT (sub_v130 flag): W units with N <= 32 use warpgroup-private slots (tensor maps tm1p/tm2p with 8 m-tile x 2
  granule boxes, slot 2i + wg = warpgroup wg's granules 2i, 2i+1 + both token tiles, empty arrive with count 2 per
  warp); same 32 slots per unit, same epilogue. Bitwise identical to the base (tools/xbitwise.py, 56 outputs). Local
  H100 (W units ~memory-bound there): N32 loops -7% (W13 26.7 -> 24.9, W2 25.5 -> 23.7 us at bs 256), N16 ~0; the W13
  epilogue +0.6 us (the early warpgroup waits for the other's last slot at bar.sync 1). lab85 measures on the H200.
- H200 results (Oct 28): lab81 FIRSTA +0.88..+1.22% (dead); lab76 noe2 (no EARLY2) +1.46% (U0 0.4 us earlier but every
  later unit later: B0 5.3-5.7 us with 36 KB in flight vs 6.1 with 72 KB); lab71 pool sizes dq12/p04/p08/dq10 within
  +-0.5%; lab73 p1c/p1cdq0/ng +1.1..+1.9%; lab72 d3/nodf/w2s +0.3..+0.6%; lab75 LT_SKIPN/nolt/noht +0.1..+0.4%; lab82
  e2w -0.20%, e2wce (EARLY2W + WCE) -0.61% (every shape <= 0: candidate); lab83 WCOLD 24/48 +0.6%, WFIRSTS +0.98%; lab84
  WC recalibrations -0.08..+0.65% (neutral). v128 scored 2.2189 (CI 2.186-2.252).
- lab85 bwss (H200): steady-state DRAM read 4.62-4.72 TB/s (36 KB x 2: 4.665, interleaved chunks x 2: 4.722, 72 KB x 2
  4.643; evict_normal hint 4.18). The old depth probe's ~4.4 included the start-up ramp. => one 36 KB A unit per SM
  every ~1.04 us, while the IT2 'B by class' (lab71) shows phase-0 same-expert A items at 1.18-1.20 us (A shapes) and
  1.25-1.29 (v16 / v32), phase-1 items 1.03-1.14, data wait only 0.05-0.11: A items are CONSUMER-bound by 13-24% in
  phase 0. d1 is the extreme (phase 0 1.24 vs phase 1 1.03). The A path's per-item overhead (~0.35-0.5 us beyond
  stage_mma's ~0.79 us) is the largest open lever (up to ~+6% geomean if phase-0 items reached the DRAM rate).
- PSLOT on the H200 (lab85 pslot +0.56% geo; lab86 = scored run of v131 = PSLOT + PSLOTE: 2.2017, in-lab nops -0.89%,
  peo (PSLOTE only) -0.51%): W-unit loops 6-13% faster (pswu vs wu: v32 W13 N32 26.1 -> 22.7 us, W2 N32 25.0 -> 22.4,
  v16 W13 N16 21.1 -> 19.1) but kernel times flat or worse: d1 (no W units) +1.4..+3.6% = layout; v32's end is still set
  by the W-holding CTAs (done med 208.1, max 214.8; their phase-1 W2 unit waits for the hot expert's W13 N48/N64 units,
  which PSLOT does not cover). PSLOT stays an off-by-default flag in sub_v132 (= v128 flags + MOE_WSC instrumentation:
  per phase, same-run A items' stage_mma and whole-item cycles and ns).
- CORRECTION (lab87, MOE_WSC: per phase, same-run A items, cycles and ns): SM clock ~1.78 GHz in both phases; stage_mma
  750-790 ns (1,340-1,414 cycles) in both phases; whole instrumented items 1.38-1.53 us (phase 0) / 1.10-1.24 (phase 1).
  Kernel totals put UNINSTRUMENTED same-expert items at ~1.03-1.07 us, i.e. at the DRAM rate (1.04 us at 4.67 TB/s): the
  traced builds' globaltimer reads (3-4 per item) make the consumer the bottleneck only in the traces. MOE_STAG +0.24%,
  STAG 700 ns +0.41%, e2wce +0.16% (lab87). The A path has no large consumer-side lever.
- EDISP1 (sub_v132: EDISP with only warp 7 running the dry unit, warps 1-6 straight to constants + build_pairs7):
  bitwise identical (xbitwise), but the H100 fine trace is worse: build_pairs7's named barrier 5 (7 warps) makes warps
  1-6 wait for warp 7's dry unit -> pairs 8.2 us (base 2.8), data0 9.5 (7.7), U0 10.8 (9.5). lab88 (edisp1, e1e2w, ftb,
  fted1 on the H200) died with an illegal address before printing (the 16 KB log tail is all CUDAEvent warnings; every
  variant runs clean locally). Dead; not pursued.
- Peer (decode layer) plans a layer-only T >= 16 path: packed token tiles from its moeprep kernel, single wgmma pass up
  to N 128, per-expert W13 counters gating W2, cost-weighted static schedule; its layer routing is more skewed (v32 hot
  expert ~106 tokens). Sent them PSLOT / RS-floor / token-tile-traffic numbers.
- lab89 (H200, v132): ps (PSLOT + PSLOTE) +0.84%, pswa / pswb (PSLOT + W cost retunes 140/166/224/260, 144/172/216/252)
  +0.81 / +0.89% (v16 +1.5% in all three), wch (WC48/64 up) +0.21%, e2w +0.12%: PSLOT dead in every form.
- lab90 (H200, v132; DBG_A5T = A units load fewer bytes (wrong results, timing only), DBG_A5A = 5 extra dependent ALU
  ops per granule in stage_mma (bitwise identical)): a5t (-1536 B = -4.2% of A bytes) -1.34% geo (d16 -1.8, d32n -1.9,
  v1 -1.5), a10t (-3072 B) -2.42%; a5a +1.91% (every shape +1.3..+2.6); a5 (both) +0.87%, a10 (both) +0.06%. => A items
  sit at the compute / DRAM crossover: -1% of A bytes buys ~-0.35%, +1% of stage_mma instructions costs ~+0.4%. 5-bit
  packed scales (-4.2% bytes, >= 5 unpack ops per granule) lose; scale compression stays dead. Any A-path change must
  cut bytes AND instructions together.
- EDISP1 v2 (build_pairsN<6> on warps 1-6 so warp 7's dry unit no longer blocks barrier 5): bitwise identical, but the
  H100 fine trace is still worse (d1/v1/d16n: bo< 1.54 -> 2.05-2.30, TMA0 2.30 -> 2.56-2.82, pairs 2.8 -> 8.2-8.5, data0
  7.9-8.2 -> 10.0-10.2, U0 9.5-9.7 -> 11.0-11.5). EDISP's own structure is the cost: warps 1-6 run consumer()'s cold
  entry before reaching their pair lists, and warp 0 pays the split region's cold fetch before build_order. The dry unit
  warms stage_mma only (load_b and post stay cold), and ~100 KB of start-up code (prologue, build_order, cta_range,
  pairs, consumer, four support roles) exceeds the ~64-96 KB that stays warm: ceiling ~0.5-1 us. Start-up line closed.
- External survey (Oct 28): production low-latency MoE decode paths (vLLM Flint: seven PDL-chained kernels per layer for
  <= 8 requests; FlashInfer W4A16 'split' FC1 -> FC2 under PDL; prime-flash-moe: split-K single launch or two PDL
  kernels) overlap each kernel's weight loads with the previous one's tail; our fused kernel already overlaps W2 weights
  with the W13 tail. No Hopper technique found that removes the start-up chain or the inter-row round trip.

## Part 16 (Oct 28, 05:00- UTC): instruction footprint is a first-order cost on the H200
- IPAD (padded inter rows, L1 set-conflict hypothesis): phase-1 switch B unchanged (1.07 us, H100 trace). Dead.
- Cold-code cost (tools/coldcode.py, lab 'cc' analyzer: call B on experts shifted by 16 right after the flush vs right
  after a call A that warms the code): H200 lab93 full build d1 3.4 us (35.1 -> 31.6), d1x4 3.5, v1 2.2, d16n 4.0, d32n
  4.0, Ld32 5.1 us. H100 split (tools/coldcode2.py, a 200 KB dummy kernel between A and B evicts the SM i-caches but not
  L2): d1 41.0 cold / 37.9 L2-warm / 36.8 warm -> ~75% of the cost is code missing in L2. Where it lands
  (tools/coldtl.py, traced): d1 data0 7.2 -> 4.9 (2.3 us at start-up), the rest during phase 0 / at the tail; v16 / d32:
  ~1.2 us at start-up, ~3.4 us later (first W-unit runs per CTA).
- Per-batch-size builds (sub_v134.py, bitwise identical to v128 on 80 outputs, tools/xbitfile.py): bs<=8 -DDBG_NOW (no
  run_w), bs<=16 -DWMAX_NV=16, bs<=32 -DWMAX_NV=32, else full. lab93 (scored): 2.2193, d1 27.17 (2.83x vs 2.71).
- Code map (tools/sassfunc.py, nvdisasm line info): the start-up scheduling code dwarfed the A loop: cta_range_body 12.7
  KB, build_pairs7 11.8, build_order 9.9, prologue 9.5 vs A loop ~7 KB. The compiler unrolled the runtime-bounded
  routing-count and pair-list loops (30 MATCH.ANY copies for 3 loops).
- sub_v134c.py: CMPCT (#pragma unroll 1 on those loops, all builds: 12,016 -> 11,320 instr) + the bs<=8 build with every
  W path compiled out (get_item's W branch, producer W stages, loader token tiles, reducer W units, build_order's W
  classification, helper packing, cta_range): 7,016 -> 4,512 instructions (70 KB). Bitwise identical (80 outputs), check
  18/18, skewed, freshstress 6x40, altstress 60. H100 vs v134: d1 -2.0 us, v1 -2.4 us. **Scored 2.2978 (new best; CI
  2.263-2.332): d1 25.93 us (3.086x, +13.7% vs v128), v1 62.04 (2.302x, +9.7%), d16 1.933, d32 1.643, v16 2.443, v32
  2.670.** v1 gained far more than the start-up cold cost: the executed footprint vs the SM instruction cache matters
  through the whole kernel (phase switches, epilogues), not only at start-up. Next: shrink the W builds the same way
  (cta_range single copy, compact W epilogues, fewer NV variants).
- lab94 (H200): the A-only build ('now', 4,512 instr) vs the full / WMAX builds on W-free routings: d16n 89.0 vs 95.4
  (-6.7%), d32n 147.4 vs 156.6 (-5.9%), v1 -6.8%, d1 -12.7%: just carrying the W code costs ~6% even when no W unit
  runs; WMAX_NV=16/32 builds recover nothing; WCE (compact W epilogues, ported from v132): v16 -1.2%, Ld32 -1.6%.
- MPASS (sub_v138.py flag, A-only builds): an expert with T > 8 tokens runs as ceil(T/8) passes of A units -- the
  schedule's A entries are (expert, first column) pairs (S.vord / S.vcol, AORD macro), nche[e] = ceil(T/8) completion
  targets. 4,544 instructions. Judge-like routing (400 seeds): bs 16: 72% of reps have no expert > 8 tokens; bs 32: 28%
  (32% need 1 extra pass, 42% 2+, 10% have a 32-token expert). BUG found: the early TMA in build_order runs before S.nwe
  is written: indexing S.order[S.nwe + k] there read stale smem (illegal instruction on the 2nd call).
- Scored: v139 (bs<=16 MPASS, bs<=32 WMAX32+WCE, full WCE) 2.3182 (d16 2.068 vs 1.93); v138 (MPASS for all bs<=32)
  2.3214 and 2.3473 (two samples; d32 1.657 / 1.663 vs 1.629 with WMAX32: the median rep has one extra pass); v140 (A16R
  = A16 units with both B halves in registers, passes of 16, 6,232 instr) 2.3078, d32 1.600: the bigger binary loses
  although it saves passes. Run-to-run noise of identical builds: +-1.5% per shape.
- lab95 (H200, A-only builds; controls a8 / a8b agree within 0.3%): NOCNT (no W13 count poll in load_b's W2 path:
  sentinels decide) -1..-1.6% on every A shape; EARLYARR -0.3..-1%; ALLT +2..+6% (dead); DEPTHF 3 / off mixed. ->
  sub_v141.py = v138 + NOCNT (all builds) + EARLYARR (A-only builds).
- Local re-measure (tools/coldcode.py, H100): the remaining cold-code cost of the compact builds is 0.6-0.8 us (d1, v1,
  d16n) vs 1.8-3.3 us for v128.
- v141 scored 2.3519 (best; d1 3.182, d16 2.096, d32 1.675, v1 2.277, v16 2.470, v32 2.693).
- lab96 (check, base v142 = v141 + v132's PSLOT code merged with git merge-file): on the full WCE build PSLOT, EARLY2W,
  PSLOT+EARLY2W, WC32/48/64 = 200/228/268 all within +-0.5% on v16 / v32 (Lv32 -1% for PSLOT+EARLY2W). v32 trace: done
  214.5/217.5/224.1 us, late CTAs hold 4 W13 + 2 W2 units.
- lab97 (check, traces of the compact A-only builds, H200): d1 routed 2.7, data0 4.1, U0 5.2 (v128: data0 6.1, U0 7.55),
  phase-0 items 1.02-1.07 us (DRAM rate), first phase-1 item 1.9-2.5 us (handoff ~1-1.5 us), done spread ~1-1.5 us, tail
  (done max -> combine end) ~1.6-2 us. Remaining A-shape excess ~5 us per shape: start-up ~1.5, handoff ~1.2, end spread
  ~1, tail ~1.6. d32 also pays its extra MPASS passes (~6 us at the median rep).

## Part 17 (Oct 28, 09:30- UTC): judge-like routings, co-residency and protocol replicas
- Judge-like routing stats (reference.generate_input, 300-600 seeds): median d1 2 experts (mean 2.58), v1 8, d16 12
  (8-col passes 12; 16-col passes 12), d32 16 experts / 17 passes (16-col passes 16), v16 23 experts (max ~48), v32 25
  experts with a hot expert of ~86-97 tokens (2 W passes) and ~6 experts of 9-16 tokens. The lab's old v32 diag (max 36)
  never exercised multi-pass W experts. Per-shape excess over pure DRAM time at 4.67 TB/s (judge, v141): d1 +8.6 us
  (+55%), d16 +19.2 (+27%), d32 +27.9 (+29%), v1 +11.9 (+23%), v16 +47.9 (+35%), v32 +82.4 (+55%).
- Lab template: judge-like shapes J8/J16/J32/J128/J256 (seeds 20053/20127/20276/20221/20059, reproduced exactly by a
  copy of generate_input's sampler, verified against the reference) join the A/B table (_LAB_TIME_SHAPES).
- H100 per-routing regression (tools/routereg.py, v141, replay times): bs 8 t = 8.6 + 9.16 us per expert-pass, bs 16 9.1
  + 9.03, bs 32 ~8.9 + 9.1 per expert, extra MPASS passes ~9 us each (a full DRAM pass) except where the passes' units
  happen to align across CTAs (L2 hits, 4-5 us). H100 per-pass cost = its DRAM rate; on the H200 the judge's A shapes
  fit ~6.6 us + ~6.8 us per pass (12% over 6.06).
- AWMIX (sub_v143 flag, full build): each CTA's W items evenly spaced among its A items (AWMIX0: phase 0 only); the
  early first TMA only when item 0 is an A unit. Bitwise identical to v141 (80 outputs), check 33/128/256/257 + skewed.
  Peer's WMIX (half the CTAs W-first in phase 0) lost +3.5-4% on v32: AWMIX goes to the H200 lab anyway.
- Co-residency probe (bench/awconc.py, H100, static smem): A loop on WG0 + W loop (RS wgmma N32/48/64, drain) on WG1 of
  the same SM: A at 56-59% and W at 73-84% of their alone rates -> combined only 1.05-1.09x of time-sharing the SM
  between 8-warp A and 8-warp W. Both loops are bound by the same issue/ALU resource; concurrent A and W consumer groups
  per SM (peer's proposal) dropped.
- Decode cost model: 20 cycles/word = a0 LOP3 (2) + a1 SHF+LOP3 (4) + a2 (4) + a3 LOP3+IMAD+LOP3 (6) + 4 HMUL2 (4); a
  rotation-only layout for all four groups is impossible (translates of {0,1,2,9} do not tile Z16), byte permutes cannot
  replace a3 (a0 owns bit 7 of every byte). Scale-on-accumulator (unscaled fragment + FFMA) is cost-neutral (HMUL2 is
  full rate) and the e=0 codes break any OR'd exponent offset.
- A-unit protocol replica (bench/aproto.py, H100, consumer-bound): stage_mma alone 1541 cyc/unit, + ring barriers 1567,
  + post/reducer 1641 (+6.5%), posting every 2 units 1705 (worse). The A path's per-item protocol is cheap.
- W-stage protocol replica (bench/wproto.py, H100, static): N32/48/64 static+drain 1009/1161/1285 cyc per 18 KB stage, +
  ring barriers 1090/1165/1338, pipelined release (no drain) 1150/1305/1434 (worse), no drain at all 957/1182/1402,
  per-WG slots 1103/1189/1335. In-kernel (H200 'wt', first W unit, stages 2-31) wait ~140-150 + compute ~1000-1120 cyc =
  the replica; the whole-loop average ('wu' 839/958 ns per stage) is ~25% slower: later W units / stages 0-1 / DRAM.
- W-stage DRAM pattern (bench/bwss.py BWSS_W=1, H100): 16 x 1152 B at 36 KB stride per 18 KB stage streams at 3.11-3.15
  TB/s (= contiguous 18 KB stages 3.06-3.19): the W access pattern is not the problem.
- A16 cost (bench/a16pred.py, H100, 8 warps, static smem): stage_mma (A8) 21.8 cycles/word; the same loop with a second
  mma.sync behind a run-time `if (two)` 27.2 with two = false (a predicated-off HMMA still costs ~5 issue cycles) and
  30.0 with two = true (+38% per word, not the +6% of the old pipes5/6 probe). A16 units are compute-bound (~1.2 us per
  36 KB): with A16R's code growth this explains its d32 loss. A16 in any form: dead.
- DBG_ONEB (lab34, old v86): removing every B reload at expert switches bounds the switch cost at -1.2% geo (d16n -3.3,
  v1 -2.6): the phase-1 switch "mystery" is worth at most ~1-3% per A shape.
- TRACE_SMEM (sub_v143 flag for MOE_TRACE builds): stamps go to a 1 KB static shared buffer, copied to g_trace at the
  kernel's end. The old global-store stamps delayed the startup by ~0.3-0.7 us (a later release arrive / expect_tx of
  the same thread waits for them), so every earlier fine startup trace was inflated. Accurate d1x2 startup (H100,
  bucket-8 build): ids issued 0.22-0.35 us, landed 0.67-0.93, counts 0.90-1.15, build_order 0.99-1.28 -> its 32-shuffle
  rank loop alone 0.45 us (cold), early TMA 1.70-1.98, data0 4.2 (2 x 36 KB x 132 burst), U0 5.7-6.1 us.
- BOWARM (warp 0 runs a non-inlined build_order once on dummy counts while the ids are in flight): the cold dry run
  takes ~3.4 us and holds the first barrier (TMA0 7.5 us vs 2.8): dead. (A first BOWARM test ran a stale mkft copy: mkft
  must match every source change; it now handles build_order's dry-flag signature and TRACE_SMEM.)
- W-shape startup (accurate TRACE_SMEM traces, H100, judge-like J128 / J256): ids land 0.8 / 1.4 us (IDS8: 1.0 for
  J256), routing count ends 1.3 / 2.7 (2048 ids: ~1.1 us of match_any rounds), build_order 1.5-2.8 / 2.8-4.1,
  cta_range_body (phase-0 cost-balanced ranges, cold) 2.8-4.7 / 4.1-6.2, thread 0's first TMA 4.9 / 6.4, pairs 3.7 /
  6.2, consumers start 5.2 / 6.7, producer 6.5 / 8.1, data0 8.5 / 10.0, U0 10.1 / 11.4 us (d1x2: data0 4.2). FIRSTA (A
  unit b's TMA before cta_range) makes cta_range 1-1.3 us slower (its cold code queues behind the in-flight 36 KB) and
  U1 4.7 us later: confirms lab81. TLBW changes nothing (data0 8.4 / 9.9). lab 'cc' (H100): cold-code cost of the full
  build on J8/J16/J32/J128 2.3-2.7 us, A-only builds 0.4-0.7 us.
- Routing count (bench/cntbench.py, H100, warm, bs 256 / 32): match_any rounds over shared memory 2291 / 662 cycles, one
  shared atomic per id straight from registers 1014 / 598, match_any from registers 1961 / 1237, match_any emulated by 6
  ballots 2948 / 714. -> CNTATOM (sub_v143 flag): per-id atomics in the ids -> S.eid loop, no count loop / second
  barrier. RANKB: build_order's rank by one ballot per significant key bit (rolled) instead of 32 shuffles. W0FIRST
  (warp 0's schedule code first in program order): no effect. EARLYARR on the full build: no effect (data0 unchanged).
  J256 accurate trace (H100): base first TMA 6.6 / pairs 6.5 / U0 11.7 us; CNTATOM 5.6 / 5.5 / 10.9; CNTATOM + IDS8 +
  RANKB 5.0 / 4.9 / 10.4 (U1 15.6 -> 13.1). Bitwise identical to v141 (80 outputs), check 22/22 + skewed. d1x2: TMA0
  1.82 -> 1.70 (RANKB + W0FIRST, within trace noise). In labs 100-102 as a8st / a32st / wst.
- W shapes' first slot still lands ~3.5 us after its TMA on the H100 (A shapes ~2.5 us): x prefetch + token packing
  traffic and the producer's slots 1-3 overlap it.

## Part 18 (Oct 29, 00:20- UTC): H200 lab sweep results, IPC profiling, NCW16
- Labs 98-104 (H200): every flag variant within noise or worse: AWMIX / AWMIX0 / AWMIXT (v32 +3-4%), NSLOT 3, WPASSL2,
  WC retunes, CNTATOM+RANKB(+IDS8) (J256 -0.4%, rest +-0.3%), HTOUCH / LTOUCH / HTLATE / LTOUCHNC / DEPTH3A sweeps.
  lab104 'cc': cold vs warm code 5.6 / 6.0 us on J128 / J256 (full build), 1.7-2.3 (a32 J16 / J32), 0.4 (a8 J8).
- lab105: W2READY is +5% WORSE on every A shape (a8 / a32), +-1% on the full build: dead.
- lab106: APROBE (next full-barrier + partial-buffer empty probes after stage_mma's last LDS, skip both waits): a8
  +0.5-1.8%, a32 / full +-0.3..+0.8%: dead. The A boundary is not barrier-latency-bound.
- lab107: CPOLL (combine re-polls all pending routes' z in one cp.async round trip): +0.3-1% everywhere: dead. In-lab
  control a8b vs a8: 0.2-0.8% apart. Small changes lose to code-layout noise on the H200.
- ncu works in a profiling twin container (okcprof: same image/mounts, --cap-add SYS_ADMIN; RmProfilingAdminOnly=1).
  bench/aipc.py (H100, kernel's stage_mma on shared-resident data, 8 consumer + 4 idle warps): 1518 cycles per 36 KB
  unit = 23.7 cycles per warp-word; IPC 0.66 per scheduler, ALU pipe 63%, fmaheavy 54%, tensor 25%; stalls per issue:
  wait 0.74, math-pipe throttle 0.43, not-selected 0.43, dispatch 0.24, short scoreboard 0.14. SASS per word: LOP3 5.06,
  HMUL2 4, IMAD 2.56 (0.75 IMAD.MOV from the bench's constant B), SHF 2.03, PRMT 0.5. Variants: 4 accumulators 1496, two
  same-B units interleaved per warp 1490, 16 consumer warps (2 granules each) 1393 (-8%); mma-only 921 (16 w: 853).
- J256 W-unit budget (lab99, H200): W units = 17.5k of 30.2k SM-us (58%) at 1.34x (W13 N16) / 1.66x (N32) / 1.91x (N48)
  of the 16.3 us DRAM fair share per 576 KB unit. Static replica ceiling (wloop6 mode 3) 959 cycles / 18 KB stage (N32)
  = issue-bound ~DRAM; kernel 1453: the gap is sync + drain + the hot expert's critical path (peer does single-pass
  N>64).
- d1x2 (H200) is consumer-bound at its end: DRAM done ~13.5 us, consumers work through the buffered W2 units until 17.9
  (ph0 1.05 us, handoff 1.95, ph1 1.23 per unit), then the combine to 20.7. The deep-research report (user, Oct 29) had
  nothing new for us beyond confirming the decode / layout / scheduling choices.
- NCW16 (sub_v145 flag, A-only builds): 16 consumer warps (KPW 256 = 2 granules per warp, bq[4][2], JPW 4), reducer sums
  16 partials, setmaxnreg 104 / 56 (launch 640 x 96), combine 8 features per lane. a8 3960 instr (vs 4480), no spills,
  check 14/14 (bs 1-32; not bitwise identical: 16-way K split). H100 A/B vs v141: neutral (DRAM-bound there). lab108.
- lab108: NCW16 (a8x / a32x) vs a8 / a32: 0..+1.3% (worse or equal); suite passes. Dead.
- lab109 (NVML 'clk' analyzer): the judge-like loop (flush between replays, no host sync) runs the SM clock at 1980 MHz
  on J32 (497 W, no throttle) and 1965 MHz on J256 (643 W, SW power cap); back to back without the flush 1875 / 1770 MHz
  (capped); ALU-only 1965 (capped, 614 W); DRAM stream 1980 (495 W). The traces' 1.75-1.80 GHz came from the timeline's
  per-replay host sync (bench/clkcal.py: clock64/globaltimer == NVML). => at the judge's clock the A loop (~1650 cycles
  per 36 KB unit in-kernel) is ~0.84 us vs 1.04 us of DRAM time: A shapes are DRAM/latency-bound, which is why NCW16 /
  APROBE / CPOLL gain nothing; v16 / v32 are compute- and power-limited. lab110 re-traces at that clock.
- CORRECTION (lab111): the in-kernel clock64/globaltimer of our trace builds in the judge-like loop (flush between
  replays, no host sync) is 1.78-1.80 GHz (J8 / J32 / J256) while NVML reports 1980 MHz and no throttle; an ALU-only
  kernel measures 1.961 GHz in-kernel vs NVML 1950. NVML misses what slows our kernel, so lab109's "judge runs us at
  1.97 GHz / A shapes are DRAM-bound" was wrong: the A path is consumer-bound at ~1.78 GHz (IT2 data wait 0.04 us per
  unit, lab110: J32 ph0 1.13 us, post wait 0.09). Open question: why our kernel runs ~10% below the ALU kernel's clock
  (power? HBM load?) and why NCW16's faster loop did not show (a lower clock under load would explain both).
- labs 112-115 (H200 clock probes, in-kernel clock64/globaltimer): pure DRAM stream 1.980 GHz (4.55 TB/s), ALU-only
  1.96, A loop (decode + HMMA) on shared-resident data 1.98, A-loop SMs beside plain-load DRAM SMs 1.98 / 1.98, TMA
  stream only 1.98, TMA + decode only 1.98, TMA + LDS only 1.98; TMA + HMMA only 1.813, TMA + A loop 1.81, cp.async + A
  loop 1.815, direct LDG + A loop 1.814; our trace builds 1.75-1.79 (NCW16 the same). => an SM running tensor ops while
  it streams memory runs ~9% slower, by any data path; NVML shows nothing. Not a lever (FFMA dot products ~2x
  instructions; load / compute SM splits starve compute); every tensor-core kernel pays it. bench/clksleep.py: clock64
  counts through nanosleep / try_wait suspend (H100).
- lab116/117 (W-stage traces of later W units, WT_SKIP flag in sub_v145: the (WT_SKIP+1)-th W unit per CTA is the traced
  one; lab tags must contain "wt"/"wu" for the analyzers): every W unit's stages 2-31 cost ~1120-1180 cycles (wait p50
  ~190 + compute p50 ~900-960) for N32 and ~1220-1260 for N48, first or later unit alike.
- lab118 (H200 lab run; MOE_WU now stamps clock64 at stage-0 data / loop end, slots 93+2k / 94+2k; analyzer line "W-loop
  clock"): W loops run at 1.70-1.79 GHz on the H200 (W13 1.70-1.74, W2 1.76-1.79). A local check of loop span vs summed
  stage stats was skewed by the traced unit's cold stage 0/1 (not a hidden gap). Trace builds spill 8 B (one LDL per
  stage): stage cycle counts from them are approximate.
- lab119 (H200 lab run): WPROBE2 (sub_v146: next stage's full barrier probed right after this stage's code / scale LDS,
  no wgmma in flight; bitwise identical, no extra DEPBAR in SASS) is WORSE: v16 +2.4%, v32 +2.2%, J128 +1.8%, J256
  +1.8%. Stage trace: wait 190 -> 156-165 cycles but compute N32 930 -> 1019, N48 1023 -> 1178: the probe's acquire
  ordering puts its latency in front of the stage's smem reads (wgmma B). Per-stage mbarrier cost is not removable by
  probing (WPROBE, WPROBE2, APROBE all lost). In-lab control wb vs w: within 0.3%.
- lab120 (H200 lab run): WPIPE (sub_v147: W stage loop where the next stage's full-barrier wait + code/scale LDS are
  issued under the current stage's last commit group and the slot is released after the next stage's first wait<1>, no
  per-stage drain; N32 only, GS 4): N32 W stages 831 -> 777 ns (W13) / 820 -> 753 (W2), but N16 units 665 -> 766 ns and
  v16 +2.4%, v32 +0.9%: ptxas spilled 12 B elsewhere (A loop / N16 loop LDL). WPIPE_GS=2 (N32) and WPIPE_ALL (N48/N64
  with GS 1) build without spills, bitwise identical: lab121.
- lab121 (H200 lab run): WPIPE_GS=2 (N32) +0.9% v16 / -0.2% v32; WPIPE_ALL (+ N48/N64 GS 1) +1.9% v16 / +0.6% v32 /
  -0.4% J128 / -0.2% J256: neutral. Trace: W13 N32 831 -> 785 ns/st, N48 1000 -> 939, W2 N32 820 -> 758, but N16 units
  665 -> 742 ns/st although their loop SASS is identical (same 401-instruction body, address moved 0x166a0 -> 0x17140):
  a layout / i-cache effect. Parked.
- lab122 (H200 lab run): HALFTMA (sub_v148: capped A stages issue 2 x 18 KB, the second after stage n-1 landed, ~18-54
  KB in flight per SM instead of 36-72): WORSE on every A shape: d1x2 +4.1%, v1 +6.1%, d16n +4.7%, J8 +3.6%, J16 +2.7%,
  J32 +2.7%. The H200 needs ~72 KB/SM in flight; the ~2 us GPU-wide queue latency for dependent loads (peer's
  measurement: latency ~= in-flight bytes / DRAM BW) is the price of full bandwidth.
- lab123 (H200 lab run): ROLLG (stage_mma's granule loop rolled, #pragma unroll 1/2): +35..+50% on every shape. Invalid
  test: the runtime granule index made ptxas move bq[8][2] to local memory (LDL in the A loop). Any rolled A/W loop must
  keep register arrays compile-time indexed (check the SASS for LDL before a lab).
- A per-shape profile that would score 2.69: A shapes streaming at ~1.03x DRAM with ~6 us fixed (d1 22.5, d16 79, d32
  104.5, v1 58 us) and W shapes at v16 ~170 / v32 ~185 us. Ours (judge v141): 25.1 / 90.1 / 123.5 / 62.5 / 191.7 /
  229.7. The gap is spread over every shape; W shapes (v16 / v32) hold the largest part.
- WKG2 (2-granule W stages over slot pairs) dropped before testing: with NSLOT 4 a unit has only 2 double stages, so ~36
  KB is in flight while 36 KB is computed (below the ~72 KB/SM the H200 needs); v73 (same idea) was +1.3% on the H100.
- In-kernel W stage vs tensor time (lab118 J256 medians): W13 N16 663, N32 825, N48 961 ns/stage = ~515 ns + the tensor
  time at peak (16 N cycles/stage/SMSP): in the kernel the tensor work does not overlap anything.
- lab125 (H200 lab run, H200): W-only routings (all 32 experts at 16 / 32 / 48 tokens; new lab shapes W16a / W32a /
  W48a, 906 MB = 194 us of DRAM at 4.67 TB/s): base 278 / 350 / 388 us = 1.43x / 1.80x / 2.00x DRAM. WPIPE_ALL -1.7 /
  -0.7 / +2.8%; WP16 (new: pipelined 16-token loop, next stage's wait + scale / code loads mid-stage) +4.2% on W16a, +2%
  J128: dead. MOE_WX (new trace flag: per W unit summed stage wait / compute cycles): N16 87 / 967, N32 91 / 1148, N48
  95 / 1286 cycles per stage, while the loop spans are 1340 / 1550 / 1690 cycles: ~300 cycles per stage sit outside both
  windows in trace builds. The W-loop clock on W-only shapes: N16 1.68 GHz, N32 / N48 1.75-1.77.
- ncu (local H100, W32a, production full build): the N32 W loop is 55% of all samples; per stage: the wgmma drain
  (DEPBAR 0) 12%, the loop top 8-14% (YIELD -> branch_resolving, BSSY / BSYNC around the try_wait retry branch, try_wait
  latency, per-thread signed slot arithmetic). WPIPE (pa) removes the drain but the time moves to the next stage's
  barrier spin (long_sb) and code loads (short_sb): same total. Removing the mbarrier spin (SASS experiment) removes the
  loop's YIELD / BSSY and moves the slot math to the uniform datapath.
- WNB (sub_v150 flag, full build): the loader also waits for each W stage to land and releases the 8 consumer warps
  through named barrier 8 + slot (bar.arrive / bar.sync, 288 threads); the consumers' W loop has no mbarrier spin.
  Loader = event loop (signal the oldest landed W stage, else take the next descriptor; W2 readiness polled, not waited
  for, so earlier signals keep flowing). WSLOTU: masks instead of signed div / mod for the W ring index. Correct (48/48
  normal + skewed, bitwise identical on 80 outputs). Local H100: v16 / v32 cases +0.6%, W-only +0.6..0.9% (H100 W units
  are near DRAM-bound): needs the H200 (lab126).
- lab127 (H200): WNB (shared 288-thread barrier) / WNB2 (per-warpgroup barriers): W32a -1.9%, but W16a +6%, W48a
  +0.3..+3.7%, v16 +2..3%, v32 +3.8..4.3%, J128 +3.6%: dead. WSLOTU alone neutral. Removing the per-stage spin is not a
  win in-kernel (lockstep at the stage start / layout).
- Scored shapes are fixed seeds (cases.json 401-406) and equal the lab diag routings: d1 = [1,1,1], d16 =
  [16,4,3,2,2,1x5], d32 = d32n (21 experts, max 8 tokens: no MPASS pass), v1 = [3,2,2,1x6], v16 = [49,38,31,25,16,12,
  7,5,3,3,2x4,1x5], v32 = [36,34,32,31,27,25,19,12,11,11,10,10,9,9,8,6,6,5,4,3,2,2,2,1,1]. No hot expert > 64 in the
  scored v16 / v32: multi-pass hot-expert work does not move the score. Scored v32 SM-time split (lab v32 213 us): A
  experts ~9.5k SM-us, N16 W (7 experts of 9-12 tokens) ~7.7k, N32 W (5) ~6.6k, N48 W (2) ~3.0k.
- lab128 (H200 clock probe, new 'XTMA' modes in the clk bench: 2-CTA clusters, each SM's TMA streams into the PEER's
  ring): XTMA + A loop 1.813 GHz, XTMA + HMMA 1.815: the tensor+memory clock cap also applies when the data is delivered
  by another SM's TMA (and the A loop gets slower: 1432 vs 948 ns per unit). Cluster role swaps are dead. Same probe:
  TMA stream + A loop (no kernel overheads) 948 ns per 36 KB unit at 1.80 GHz; the kernel's A items take ~1.12 us (dw
  0.04 + B 0.07 + post 0.09 + mma 0.97, lab110 IT2).
- NPART_N=8 (partial-sum buffers 4 -> 8, +16 KB smem): bitwise identical, check 108/108; local H100 neutral. lab129.
- lab129 (H200): NPART_N=8 / 6 vs 4 (a8n8, a32n8, a32n6, wn8 vs a32b / base): neutral to +0.5% (J16 / J32 / v32); IT2
  post wait 0.09 -> 0.08 us per item: the post's cost is inherent (STS + barrier ops), not reducer lag. Dead. NOTE: the
  lab's "base" row is always the FULL build (_module() with M = 0), not the per-bs production build: compare A shapes
  against an a8 / a32 control variant (a8 / a32 are 5-14% faster than base on A shapes = the known W-code footprint
  cost, not a hidden gain).
- Per-warp A-loop times (older H200 'wsce' traces): consumer warps 1 / 5 (SM sub-partition 1, shared with the reducer)
  spend 5-6% longer in stage_mma per A item on every shape (d32n 842 / 834 vs ~795-805 ns), and the CTA paces at them
  (they show the least data wait). Candidates: RED2 (A-only builds: 16 warps = 8 consumers + producer, reducer on
  sub-partition 1, loader, reducer 2 on sub-partition 3, helper on 0, 3 idle; registers 200 / 56; alternate posts per
  reducer, two stop markers), RED_SUSP (reducer sleeps on pfull with a suspend hint), MOE_SUSP. RED2 bitwise identical,
  check 96/96; local H100 neutral (DRAM-bound there). Labs 130 / 131.
- PSTA (st.async partial-sum posts with complete-tx on the buffer barrier, reducer arrive.expect_tx): correct (120/120,
  bitwise identical, freshstress 5 x 60) but 5% SLOWER locally (d16 +8%, d32 +7.5%): every lane's st.async is its own
  complete-tx on the mbarrier (256+ barrier updates per post). Also: st.async traps (illegal instruction) without a
  cluster launch; __cluster_dims__(1,1,1) alone is neutral. Dead.
- WACC1 (each accumulator's wgmmas back to back instead of acc0 / acc1 alternating): bitwise identical, local W-only
  +0.7..+1.3% (worse); in lab131 for the H200.
- bench/w16w.py (static W-stage compute replica, volatile loads + two alternating stage copies so ptxas cannot hoist the
  decode; the first version had the whole integer decode hoisted out of the loop): cycles per 18 KB stage, 8 warps x 2
  m-tiles vs 16 warps x 1 m-tile: N16 mma.sync 904 / 882, N16 wgmma 881 / 870, N32 957 / 982, N48 1199 / 1137, N64 1272
  / 1234 (-5..+3%): a 16-warp W path is not worth its restructure. In-kernel N16 stage ~1150 cycles (W16a) = 1.27x its
  static compute; the static compute alone is ~1.03x the DRAM share at the N16 loop's 1.68 GHz.
- NCW16 + RED2 (A-only builds, 768 threads, regs 88 / 56, no spills): check 96/96, freshstress 4 x 40; local neutral.
  lab132 with a8x / a32x (NCW16 alone) for reference.
- WU2 / WU2_16 (W stage loop unrolled by 2: all variants / the 16-token loop only): no spills (+1224 / +280 instr),
  bitwise identical; local W-only neutral (+-0.5%). lab133.
- Warm-L2 A-path proxy (tools/abwarm.py: one expert with all tokens, MPASS passes, no flush) is NOT compute-bound on the
  H100: A-unit TMAs use evict-first, so repeated passes still stream from DRAM. Do not use it to judge A-path compute.
- H200 labs: lab130 (RED2, RED_SUSP, MOE_WS traces), lab131 (WACC1, RED_SUSP / MOE_SUSP full + A-only, WC recalibration
  192/218/252 and 196/224/258, v16 / v32 'tlw' trace), lab132 (NCW16 +- RED2), lab133 (WU2, WU2_16, WSLOTU).
- H200 results (same-run controls): TMAP=3 dead (a8t3/a32t3 +3..+7%: d1 +5.6, d32n +5.3, v1 +6.9). RED2 dead
  (+0.5..+2%). NCW16 +- RED2 dead (+1..+2%). RED_SUSP neutral. WACC1 dead (v32 +1.5%, W48a +2.8%). WC recalibration
  (wwc/wwc2) neutral. Small wins, full build: WU2+WSLOTU (wu2s) v32 -1.35%, J256 -1.5%, W16a/W32a/W48a -2.1/-1.4/-3.2%,
  v16 -0.3%; WU2 alone v32 -1.0%; MOE_SUSP (wsu) v32 -0.65%, W32a -2.3%. a8su ~neutral (cross-lab). sub_v150c.py = v150
  + WU2 WSLOTU MOE_SUSP: no spills, +1248 SASS, flagcheck 72/72, bitwise = v150, freshstress v16/v32 40 reps clean.
  lab134 (930efe1689784f33) confirms c vs w/wb + pieces + a8su/a32su.
- Scored-shape gaps to the byte floors (v141): d1 1.37x, d16 1.54x, d32 1.05-1.16x, v1 1.19x, v16 1.57x, v32 1.58x.
- CORRECTION (Oct 30): the scored routings are NOT fixed seeds 401-406. TASK.md: every repetition gets fresh inputs, so
  each scored shape is a median over random routings. v141's scored times match the lab J shapes (d16 90.6 / J16 90.0,
  d32 122.9 / J32 123.3, v16 185.8 / J128 187.5, v32 232 / J256 228), not the seed shapes (d16 80.7, d32n 145, v16
  161.6, v32 214). Judge every variant on the J columns; the Oct 29 "seed shapes = scored" note was wrong.
- lab134 (H200, same run): c = WU2+WSLOTU+MOE_SUSP vs w: J256 228.7 -> 224.2 (-2.0%), J128 -1.2%, J32 -0.5%, v32 -1.9%,
  W16a/W32a/W48a -2.2/-4.0/-2.4%; v16/d-shapes flat. a8su/a32su vs a8/a32: d1 -1.0/-0.7, v1 -0.6/-0.9, J8 0/-1.2, d32n
  -0.4%. Scored run of sub_v150c.py (flags in all buckets) submitted.
- v150c scored 2.3617 (new best; v141 2.3519): v1 2.277 -> 2.332, v32 232.4 -> 225.3 us.

## Part 20 (Oct 30 22:40- UTC): local judge replica, J-shape budgets, new frontier search
- tools/judge_local.py: local judge replica (fresh routing every repetition into the captured graphs, SGLang baseline,
  cold L2, fixed cost subtracted, median paired ratios, geomean). v150c local H100: 1.996 (bs1 3.08, bs16 1.73, bs32
  1.31, bs8 1.90, bs128 2.06, bs256 2.33) vs H200 judge 2.362.
- lab135/137 (H200, J shapes, traced): first data d1 3.8, J8 4.0, J16 4.3-4.8, J32 4.6-4.7, J128 7.2-7.5, J256 8.6-8.8
  us (full build routing 4.6-6.1 us); done spread d1 22.8-25.1, J8 54.6-57.5, J128 171.5-179.0, J256 204.4-213.3.
  Per-CTA item budget J256: A units 84.5 us (phase-0 med 1.12 / p90 1.60, phase-1 1.06), W units 115 us (W13 N16 21.2 /
  N32 22.9 / N48 25.7, W2 N16 18.3 / N32 22.1 / N48 24.7 us per 576 KB unit vs a 16.3 us DRAM share: 1.30 / 1.40 / 1.57x
  and 1.13 / 1.35 / 1.52x) -> W excess ~32 us/CTA, A excess ~12, startup ~6, imbalance ~5, tail ~4-8. J128: A 98 us, W
  70.5 (excess ~17). Late CTAs carry more W13 units (W2 units are ~10-15% cheaper: no SwiGLU epilogue; the cost model
  charges both the same). J16/J32 (a32): A units 1.02-1.06 us.
- Dead (Oct 30): WMMA32 (mma.sync for 17-32 tokens; local J128/J256 +0.5/+0.7%); IMAD/IMAD.HI rotates in the decode
  (bench/aipc2.py: stage_mma 23.7 -> 31.4 cycles/word, decode-only 23.2 -> 26.4: IMAD.HI is not a cheap shift and the
  FMA-heavy pipe is busy); lab136 knobs on J shapes (DQ_PER_CTA 4/8, DEPTHF 1/3, a8 DEPTHF 3, a32 DQ 8) all within
  +-0.4%. A16S no longer compiles (bit-rot). decode-only 23.2 vs stage_mma 23.7 cycles/word: the A loop (~1520 + ~200
  cycles per 36 KB) is below its ~1850-cycle DRAM time: A units are ring/DRAM-bound.
- Public kernels (research agent, var/research_frontier.md; code in var/ext/, Apache-2.0):
  alygg77/okc-muse-spark-kernels (vjeux/okc-2026 base + KPERM3). Same-day H200 checks (Oct 30 23:20): ours
  v150c 2.3596 (d1 3.163, d16 2.092, d32 1.667, v1 2.331, v16 2.459, v32 2.729) vs alygg77 2.3553 (3.069, 2.030, 1.641,
  2.199, **2.589, 2.933**): their W path is +5.3% on v16 and +7.5% on v32; ours wins every bs <= 32 shape. On the local
  H100 theirs is SLOWER on every shape (+4..+8% time, incl. bs128/256): the H100 cannot rank W-path designs. Their W
  path: 16 warps (4 consumer warpgroups x 64 rows, per-WG barriers), 36 KB stages of 256 K, codes to registers then the
  weight slot is freed, x in its own 3-slot ring, GS=2 commit groups with wait<1>, stream-K with red.add fixups +
  designated finisher, N in steps of 8 (even 1-token experts go through RS wgmma N8), KPERM3 scale layout.
- tools/mkhybrid.py: one submission = ours for bs <= 32 + the external file for bs > 32 (its module-level names prefixed
  _X_, its TINY/TINY2/MID variants off, its MAIN compile overlapped with our prepare; cold prepare 76 s). sub_v151.py =
  v150c + alygg77 (notices retained): tools/hybcheck.py 96/96 (bs 1..512, normal + skewed). Scored a7145218ae674272.
  Expected ~2.41 (best-of-both same-day per-shape geomean 2.4086).
- AEARLY (sub_v150 flag): A units load the warp's whole slice (8 x uint4 codes + 4 scale words) into registers, then
  arrive on the slot's empty barrier (~4 slots of weights in flight instead of ~3). Bitwise identical (80 outputs),
  flagcheck 72/72, no spills, same SASS size; local H100 judge neutral (bs1 -0.6%, others +-0.3%); lab139 (H200).
- v151 (hybrid, scored a7145218ae674272): **2.4092** (d1 3.162, d16 2.091, d32 1.672, v1 2.290, v16 2.641, v32 2.925).
- lab139 (H200): AEARLY is WORSE everywhere: a8e/a32e +1.7..+3.2% on d1, d32n, v1, J8, J16, J32; ce +2..+4%. More weight
  bytes in flight make each unit's B (x / h rows) loads wait longer in the SM's response queue: the A path is balanced
  between ring depth and B-load latency, not ring-limited. Dead.
- lab138 (H200): downward W cost recalibration k1-k4 all within noise or slightly worse on J128/J256: dead (and the full
  build is replaced by the external kernel for bs > 32 in the hybrid).
- Next steps (Oct 31): (1) bs > 32 now runs the external WGS kernel: read its W path and prepare boundary-cost
  experiments (their docs: unit ends 1-7 us each, fences cost by count, ~17-35 us per CTA at v32); the H100 cannot rank
  W-path variants, so build an H200 lab harness for the _X_ section. (2) bs <= 32: remaining fixed overheads are bounded
  (DBG_ONEB: switches + handoff <= 1.2% geo; AEARLY lost; CNTATOM/RANKB/IDS8 +-0.4%); d1's ~9 us of fixed cost (startup
  3.9, handoff/switch 2.3, spread + tail 2.9 on the traced 3-expert routing) is the largest A-side target.
- tools/patch_xrel.py -> var/ext/ext_alygg77_x.py (external kernel + OKC_XREL, off by default; also #ifndef guards on
  its WGS knobs, which it defines unguarded: a -D override was silently ignored before, e.g. an OKC_WGSGS=1 "variant"
  was the base): phase-A unit releases go through a dedicated release warp (NTL + 32): a warpgroup enqueues the doneAs
  index in shared memory (st.release.cta after its bar.sync), the release warp publishes each batch with ONE
  fence.acq_rel.gpu + relaxed red.add's (cumulative release pattern), OKC_XRELNS = poll interval. First build hung:
  WARP_IDX is a full-mask __shfl_sync in this build and was called inside a 1-thread branch (fixed: threadIdx.x >> 7).
  sub_v152x (hybrid + XREL): hybcheck 96/96, freshstress bs256 / bs128 300 reps clean.
- tools/mkxlab.py: H200 lab for the external kernel's MAIN variants (graph replays, cold L2, 9 judge-like routings bs
  64..384), built on a hybrid file (our kernel serves the judge's small-bs tests; only MAIN variants compile).
  sub_xlab1.py: xrel, xrel256, xrel1k, fci2, dfin3.
- XREL results (local H100, tools/mkxlab.py, 9 routings bs 64-384): v1 (warpgroup enqueue inside the deferred flush, 4
  queues, lane-0 release warp) +2.2% and it spilled (322 LDL/STL: the kernel sits at its 96-register cap, 20-warp
  allocation granularity); v2 (per-warp enqueue after the epilogue, no warpgroup bar.sync, doneAs target 32,
  __noinline__ 32-lane release warp) +8.1..+8.4% for every poll interval (64 ns - 4 us) and batch size (16 - 64
  completions per fence). Dead: consistent with alygg77's "fence count is the cost" plus an unexplained structural loss.
- OKC_XL2 (tools/patch_xl2.py: EVICT_NORMAL / EVICT_LAST weight hints for experts split into several 64-token fat jobs):
  DRAM bytes J256 (hot 86) 741.7 -> 720.7 MB, hot-256 routing 712 -> 648 MB (ncu, okcprof container); timing (local
  lab): 3-4 chunk routings -1.3..-3.7%, but 2-chunk routings (the v32 median case) +1..+3%: total -0.03% / +0.18%. The
  second chunk's cost is mostly its re-decode, and retained weights compete with the EVICT_LAST epilogue outputs phase B
  reads. Not adopted.
- ncu needs the okcprof container (okc has no GPU counter permission). External kernel at J256 (25 experts, hot 86):
  741.5 MB DRAM read for 707.8 MB of touched expert weights.
- FASTD1 (sub_v150 flag, a8 build, bs 1 only): every routed expert has one token, so build_order's expert order is
  ascending local index; warp 0 builds the local-expert mask from the 8 ids (one __reduce_or) and requests the CTA's
  first two phase-0 A units (expect_tx + TMA + the loader's EARLYARR arrival) right after the barrier init, before the
  CTA count, the __syncthreads and build_order's cold rank code; build_order / warp0_schedule skip those requests
  (S.early / S.early2). Bitwise identical (80 outputs), flagcheck 36/36, freshstress bs1 300 reps. Local judge: bs1
  -2.75% / -3.05% time (two runs), bs8 neutral. A generalization to bs 2-8 (warp-private counts + 32-shuffle rank,
  second early id load) lost: bs1 only -1.2% (cold code on the bs-1 path), bs8 +0.5%; reverted. sub_v153.py =
  hybrid(v150 + WU2 WSLOTU MOE_SUSP FASTD1, alygg77 MAIN for bs > 32).
- MPL2 (sub_v150 flag, MPASS builds): A units of an expert with several column passes (S.nche > 1) stream with
  evict_normal instead of evict_first, so the other pass's copy of each unit (another CTA, about the same time) hits L2.
  Bitwise identical (80 outputs). Local judge: bs16 -0.94%, bs32 -2.29% time. sub_v154.py = hybrid(v150 + WU2 WSLOTU
  MOE_SUSP FASTD1 MPL2, alygg77 MAIN for bs > 32).
- IDXORD (sub_v150 flag, bs <= 8 build): build_order's key ignores the count (active experts in ascending index; every A
  unit costs the same at <= 8 columns), so FASTD1 extends to bs <= 8 from the routing mask alone (warp 0's second early
  load of ids 32..63, two __reduce_or). Local judge vs v150m: bs8 -0.72%, bs1 -1.9% (noise-level). sub_v155.py =
  hybrid(v150 + WU2 WSLOTU MOE_SUSP FASTD1 MPL2 IDXORD, alygg77 MAIN for bs > 32).
- ROTRED (sub_v150 flag, A-only builds): the reduction of A unit n (sum of the 8 consumer warps' partials + the
  epilogue) runs on consumer warp n % 8 right after its own post; the reducer warp returns at once and no stop post.
  Spreads the reduction's issue slots over the 4 SM sub-partitions (the reducer shared SMSP1 with consumer warps 1/5,
  which paced every A unit ~5%). Bitwise identical (80 outputs), flagcheck 60/60, freshstress bs16 / bs8 200 reps. Local
  judge neutral (bs1 -0.45, bs16 +0.37, bs32 +0.42, bs8 +0.27%: the H100's A path is DRAM-bound): lab140.
- lab140: a8 / a8n (FASTD1 IDXORD) / a8nR (ROTRED) / DQ 2, 12 / DQ1 0, and the same for a32 (a32n = MPL2). Validated
  locally (12 builds, 118 s).
- External kernel start-up (tools/patch_dbg2.py stamps, local H100, bs 256 s20059, min/median/max us): routed 3.1,
  gather stored 4.4/7.2/8.4, gather released 4.9/8.4/9.5, first weight TMA 6.4/8.7/9.7 (after WS_JOIN), first x TMA
  7.4/10.2/12.5 (xready: every CTA's gathered rows of the job), first consumer stage 8.4/12.5/13.6; B done 238/250/268,
  barrier 269, final 274/276/278 (H100: the H200-tuned cost tables leave a 30-us B-end spread here). OKC_GATHV
  (coalesced 16-B gather loads + permute through a 512-B per-warp scratch, patch_gath.py): correct, but the gather end
  did not move (9.0 -> 9.2 us median): not L2 over-fetch. OKC_XFAST (weight producer starts after the ranges on named
  barrier 8 + consumers build their first 3 x slices from x straight into the x ring, patch_xfast.py): +1.7% (local):
  the first weight TMA moved 8.7 -> 5.9 us, but every x load issued afterwards queues behind the in-flight weights
  (local build ~7 us, gather end 14.6 us median) and the first stage still waits for the gather (WS_JOIN). Their
  gather-before-weights order is right under the SM response FIFO. Dead.
- FASTD32 (sub_v150 flag, MPASS build, off): FASTD1 for bs 9-32 with IDXORD order (warp 0 loads ids 32..255 itself,
  counts them with match_any leaders into a private scratch, scans ceil(count / 8) passes, requests the first two
  units). Correct and bitwise identical, but local judge bs16 +1.23%, bs32 +0.72%: the extra loads / counting on warp 0
  cost more than the earlier first TMA saves (as the bs 2-8 count-based variant did). Kept off.
- Local judge, v155 vs v151 (all shapes, 80 reps): bs1 -3.58%, bs16 -0.78%, bs32 -2.36%, bs8 -0.89% (A side: FASTD1 +
  IDXORD + MPL2), bs128 +0.38%, bs256 +0.93% (identical external code: noise). Geomean 1.955 -> 1.980. H200 labs: lab140
  (A knobs + ROTRED), lab141 (A traces), sub_xlab3 (W knobs), sub_xlab4 (W timeline with stamps on the H200).
- PACKSC (sub_v150 flag, A loop): one PRMT + one IMAD (opaque x16 multiplier) build rows g / g+8's scales of a 4-k-step
  group in one bf16x2; the dequant multiplies broadcast a half (__hmul2 with __low2bfloat162 / __high2bfloat162 -> HMUL2
  .H0_H0 / .H1_H1): -16 SASS per A loop, bitwise identical. ACC4: one accumulator chain per k-step (4, not 2).
  bench/aipc2.py (H100, static smem): decode-only 23.2 -> 19.9 cycles/word; stage_mma 2 acc 23.72 -> 23.60; 4 acc 23.38
  -> 22.77; 16 warps 21.77 -> 21.19 (the A loop is HMMA-latency-bound at 2 chains / 2 warps per SMSP). Local judge
  (DRAM-bound H100): PACKSC bs1 -0.72 / bs16 -0.18 / bs32 -0.18 / bs8 +0.07%; PACKSC + ACC4 -1.25 / -0.34 / -0.14 /
  -0.03%. lab142 (H200) with and without ROTRED. (An earlier bench row "paired units" with DQV3 was invalid: that path
  called a dequant with no DQV3 branch.)
- OKC_FIN2 (tools/patch_fin2.py: the external kernel's final pass takes a CTA's two tokens together): correct, but
  slower locally (+0.62%; barrier -> final 6.6 -> 8.5 us at bs 256, and slower at bs 128 with one token per CTA): their
  final pass (~5-7 us after the grid barrier on the H100 for 1-2 tokens per CTA) is not bound by its load / sync latency
  chain; likely cold instruction fetch (their kernel is ~700 KB of SASS, the final pass runs once at the very end) and a
  bigger code path only adds misses. Dead.

## Part 21 (Oct 31, 03:00- UTC): release costs under the weight stream, W-path unit ends
- Realistic floors (mean distinct experts = SOL touched / 0.75, 28.31 MB each, 4.6 TB/s + ~3.6 us stream overhead) vs
  our judge times: d1 ~19.5 vs 24.3 us, d16 ~76 vs 89.5, d32 ~102 vs 122, v1 ~55 vs 62, v16 ~144 vs 178, v32 ~155 vs
  217. The largest absolute gaps are the bs > 32 shapes (external WGS kernel): v32 ~60 us, v16 ~34 us.
- tools/xwarm.py (hybrid v155, local): cold-L2 vs warm-L2 replays differ by <= 3 us on every shape (warm even slower at
  bs 1 / 256: the previous replay's dirty lines): L2-cold code / small data is not a big cost.
- External kernel SASS: 349 KB per instantiation; each wgs_seg<PB, NTT> variant ~12-20 KB (16 variants).
- tools/patch_useg.py (+ mkxlab useg analysis): per-segment stamps of the WGS consumers (local H100, bs 64-384): stages
  run at the DRAM rate (1.45 us / 36 KB at bs 256); the unit-end deferred flush (wgs_flush) costs kind 1 (whole phase-A
  unit: bar.sync + red.release.gpu of doneAs) 2.1-2.4 us median / 3.5 p90, kind 2 (split share count, red.release.gpu)
  3.9-4.9 us median / 8-12 p90 in phase A, 1.6-1.9 us in phase B; ~6-7 flushes per warpgroup per phase A -> wg0 per-CTA
  boundary time (wait1 + epi + gap + flush) median ~17-21 us, max ~40-57 us. Phase B's first segment of a new NTT waits
  for phase A's counts: p90 4-8 us, max 15-38 us.
- bench/relcost.py (local H100, a 4 x 36 KB TMA ring streaming on the SM, primitive after 4 scattered bf16 stores per
  lane): red.release.gpu / fence.acq_rel.gpu / fence.sc.gpu ~10.9 us median (13.5 p90, 18-20 max) vs 0.7 us with no
  stream; every CTA-scope primitive (bar.arrive, bar.sync, st.release.cta, fence.acq_rel.cta, mbarrier.arrive release /
  relaxed) 0.1-0.16 us; red.relaxed.gpu 0.16 us; fence.proxy.async.global 0.16 us; ld.acquire.gpu ~1.5 us (= a relaxed
  load's latency behind the FIFO). A GPU-scope fence waits for the SM's in-flight loads (including other warps' TMA) to
  drain: issued by a warp the stream does not wait for, it takes ~11 us (why XREL v2's release warp delayed doneAs and
  lost 8%); issued by the consumers themselves it stalls them until the throttled stream drains (~2-5 us). Our A path
  has no GPU-scope fence on its hot path (Part 1 design: relaxed counters + sentinels).
- OKC_XNOREL (tools/patch_xnorel.py, TIMING ONLY, racy: the unit-end doneAs / split counts as relaxed atomics, the
  finisher's fence dropped): kind-1 flush 2.3 -> 0.3 us, phase-B flush 1.7 -> 0.26 us, but the local H100 total only
  -0.2% (kind 1) / -0.7% (+ split atom.acq_rel relaxed): the H100's consumers are ~2.5x faster than its DRAM per stage
  and the 3-slot ring absorbs the stalls. The H200 (consumers ~1.8x DRAM for N <= 32, compute-bound at N >= 48) may not:
  sub_xlab8 (xnorel + useg + xnorelu).
- useg stage time by N (local H100, us per 36 KB stage): phase A N8 1.36-1.42, N16 1.47-1.53, N32 1.52-1.64, N40
  1.58-1.79, N64 1.74-1.94 (DRAM rate 1.45): wide-N jobs are compute-bound even on the H100 (m64n64k16 tensor time alone
  ~1.1 us per stage at the SM's 2048 FMA/clk, plus a dequant that does not fully overlap at GS=2).
- OKC_XSENT (tools/patch_xsent.py, correct): phase A's doneAs counts relaxed (no release.gpu at unit ends); xB holds a
  0xFFFF bf16 sentinel until written (prepare fill + reset after each launch's grid barrier); phase B's x producer (all
  32 lanes, event loop, up to 3 tiles in flight on private 'landed' barriers) scans each tile's real token rows with DPX
  __vimax3_u16x2 and reloads stale tiles before arriving on the consumers' full barrier. hybcheck 96/96. A __noinline__
  producer loop gave the kernel a 296-B STACK frame: +10.7% everywhere (CTAs started 1-2 us later, every path slower) --
  likely also XREL v2's +8% (its release warp was __noinline__). Inlined: +2.45% locally (phase-B stages 1.32 -> 1.50
  us: the producer's blocking doneAs poll, ~1.5 us behind the stream, held up the validation of landed tiles).
- XSENT without the producer's count poll (a tile is loaded as soon as its slot frees, reloaded while stale): still
  +2.29% locally; 2.5-5 reloads per CTA; phase-B stage time grows with N (N24 1.61 vs 1.37-1.45 us, N64 2.34 vs
  1.66-2.02): the x producer's sentinel scan (npad 16-B chunks per lane, 3 instr each) runs on its SM sub-partition next
  to one warp of every consumer warpgroup, so wide-N stages slow down. Kept for the H200 only as sub_xlab9.
- tools/patch_xns.py (OKC_WGSNS: weight-ring depth knob): 4 weight slots + 2 x slots exceed shared memory (launch:
  invalid argument; sizeof(Smem) > 19 KB). Dead.
- ncu (okcprof) of the external kernel, local H100: all-N64 routing (32 experts x 64 tokens) 444 us at 49% tensor
  utilization (217 us of pure m64n64k16 work), DRAM 70%, issue 40%; stalls long_sb 18.5% (consumers at the weight / x
  full barriers, producers at the empty barriers), dispatch 14.3%, wait 10.7%. Judge-like J256 (s20059): 285 us, DRAM
  78%, issue 46%; samples: N8 phase-A/B loops ~30% (waiting for data), N16-N24 loops ~20%, producers' slot waits ~9%,
  the post-grid-barrier CTA_SYNC 6.4% (the B-end spread with H200 cost tables on the H100). ld_acquire compiles to
  LDG.E.STRONG.GPU + CCTL.IVALL (an L1 invalidation per acquire poll); our a8 build has no CCTL.IVALL / MEMBAR / FENCE
  at all.
- STACK confounder (cuobjdump -res-usage of every external variant in the build cache): base / xnorel / xsent / xfast /
  gathv / xl2 / dfin / fci / gs / reord builds STACK 0; XREL (all variants) STACK 280 (its __noinline__ release warp);
  XSENT with a __noinline__ loop 296 (+10.7%); gathb16 232 (GATHB=16 spills); FIN2 8; debug/useg builds 16-24 (their
  +1.2-1.5% overhead). Any stack frame costs the whole kernel ~10%: XREL v2's +8% was the frame, not the fence. XREL
  with the release warp inlined (sub_xlab11, local): -0.17% (xrelb4 0.00%): neutral on the H100 like xnorel, and correct
  -> H200 candidate. Our own builds (a8 / a32 / NCW16): STACK 0.
- useg unit-end synchronization (local H100, wg0, 1-us bins): phase A top bins 20-29 CTAs ending a segment together
  (mean ~6 per active bin); phase B top 11-23. alygg77 (H200_MEASURED_FACTS) measured 40-90 CTAs synchronized on the
  H200, landed rate dropping to 1.6-3.4 TB/s; their per-unit end: release 0.9 us + epilogue 0.4-0.6 + gap 0.3; split
  share 2.2-2.6 (atomic 1.1-1.2); finisher 3.6-4.4; loss budget ramp 3-6, phase-A waves 3-6, shadows 4-12, end 7-11 us;
  a 4th weight slot changed nothing (+-1 us).
- XREL (inlined) hybrid sub_v156r.py: hybcheck 96/96, freshstress (fresh routing every replay) cases bs256 / bs128 /
  bs128-skewed 200 reps each clean.
- XREL2 (tools/patch_xrel2.py; needs XREL + DFIN 3): split-share counts also through the release warp (one entry per
  warp, finisher target 4 x stages). First version enqueued inside wgs_seg's split path: STACK 72 (900 STL/LDL over the
  kernel); moved into the deferred flush (kind 2): STACK 0. tools/xbuild.py compiles a hybrid's external variant (MAIN
  defines + sfx -DOKC_PRMTSC=1) without the GPU, for STACK checks.
- FINC (tools/patch_finc.py: final pass staged in shared memory by cp.async, next token prefetched, one L2 round trip
  per token): correct (err ~1e-6), STACK 0, but +0.97% locally; barrier -> final 6.7 -> 9.5 us at bs 256 (like FIN2's
  6.6 -> 8.5). The final pass's code is only ~2.7 KB (174 instructions, 0x4fb30-0x50610), so not cold code either;
  bigger final-pass variants simply run slower. Dead.
- Gather stamps (tools: DBG2(8) gather entry, DBG2(2) first batch landed; local H100, bs256 s20059, min/median/max us):
  g-entry 3.8/4.1/4.1 -> g-loaded 4.9/6.9/9.0 -> g-stored 7.2 -> g-released 9.0 (the xready red.release takes ~1.8 us
  even before the weight stream) -> w-tma0 9.2 -> x-tma0 10.5 -> cons-st0 12.3. The x-row loads alone take 0.8-4.9 us
  (median 2.8) for ~20 KB per CTA. Start-up = routing 3.3 + gather 2.8 + stores/release 2.1 + x TMA after every CTA's
  release 1.5 + landing 1.8 us.
- Local re-validation: sub_xlab13 (xnorel -0.43, xrel -0.02, xrelb32 -0.03, xrel2 +1.39, useg +1.14%), sub_xlab3 (xl21
  -0.02, xl22 +0.28, gs1 +0.09, fci1 +0.07, reord0 +0.11%): H100 noise; all STACK 0.
- Nearby shapes (tools/judge_local.py --extra-bs, local H100, v155): bs2 2.62, bs4 2.27, bs12 1.83, bs24 1.74 (ours);
  bs40 1.26, bs48 1.29, bs64 1.60, bs96 1.59, bs192 2.23, bs320 2.18 (external); bs512 1.29 (external: CHUNK_TOKENS 384,
  so bs 512 launches twice and streams the weights twice). Our full build (v150i) at bs40 / 48 / 320 / 512: -5.2 / -5.4
  / -2.7 / -38.5% time vs the external. tools/mkhybrid.py now takes HI: batches above HI tokens run our full build (one
  launch up to 1024 tokens); sub_v155h.py = v155 with HI 384 (scored shapes unchanged).

## Part 22 (Oct 31, 06:00- UTC): lossless scale compression (CSC)
- Byte floors at 4.67 TB/s from 300 judge-like routings per bs (scratch/routestat.py; mean distinct local experts x
  28.31 MB): bs1 2.58 experts 15.7 us, bs8 8.41 / 51.0, bs16 11.75 / 71.2, bs32 15.75 / 95.5, bs128 22.63 / 137.2, bs256
  24.57 / 149.0 (hot expert ~bs/2 tokens). v151 judge times vs these: d1 1.61x, v1 1.22x, d16 1.27x, d32 1.30x, v16
  1.31x, v32 1.42x. A uniform 14.5% gain over our times would need ~1.06x of the byte floor on v1 and ~1.10x on d16,
  below any start-up + tail budget: it requires reading fewer bytes (TASK.md allows lossless compression) and/or a much
  faster W path.
- Entropy (nvfp4.random_weights): codes uniform over 16 patterns (only +-0 redundant: 3.875 bits, unusable at line
  rate); block scales log2 ~ N(7, 0.4) clamped to [8, 448] -> ~3.7 bits of 8. 98.7% of blocks have 64 <= sf < 256 (two
  e4m3 exponents = 16 codes): a 4-bit nibble + an exception list (~53 per 4096-scale stage, max 84 over the 32 local
  experts' 24.6K stages) is lossless at 35,072 B per 36,864-B stage (-4.86% of every weight byte).
- CSC (tools/patch_csc.py, our A-only builds; tools/patch_xcsc.py, the external WGS copies): stage = codes (32 KB,
  unchanged) + nibbles (2 KB) + 256-B exception block (header of per-warp start offsets + 2-B entries). Consumers expand
  their lane's nibble words (5-6 ALU ops) and patch their warp's entries through a 256/512-B scratch; prepare() checks
  the fit (byte range, <= 120 / 112 entries per stage) and otherwise keeps the uncompressed path.
- CSC local results (H100): timing-only stage-shrink probe (A TMA bytes cut, same code; scratch/sub_cs*.py): -2.78%
  bytes -> bs1 -1.67 / bs16 -2.69 / bs32 -3.04 / bs8 -2.41% time; -5.56% -> -3.97 / -5.25 / -5.10 / -5.05%: A shapes
  scale ~1:1 with bytes. sub_v159c (v150par + CSC A path): bitwise identical to v150par on 90 cases (bs 1-40, normal +
  skewed, scratch/csc_check.py), reference checks pass. sub_v159ch (CSC A + CSC external): hybcheck 96/96.
- MS1 (tools/patch_ms1.py, external WGS): 8-token segments (NTT 1) run mma.sync m16n8k16 per warp (A fragments from dq4
  + scales are already in the mma layout; wgmma's per-warp D layout is mma's; B by ldmatrix.x2 from the x slot's core
  matrices) instead of RS wgmma m64n8k16: the RS-wgmma floor is ~20 cycles per m64nNk16 per SM sub-partition vs ~14.4
  for mma.sync m16n8k16, so an N8 stage drops from ~1280 to ~920 tensor cycles (DRAM ~1830 at 1.73 GHz): the consumer
  can run far enough ahead to absorb unit-end stalls (alygg77: the WGS stream is boundary-bound because its consumer is
  only 5-10% faster than DRAM). N8 segments carry ~60-70% of the v16 / v32 weight bytes (experts with <= 8 tokens).
  Build REG 96 / STACK 0 (with and without CSC).
- EARLYW (tools/patch_earlyw.py, external WGS, -DOKC_EARLYW=k): the weight producer issues its first k phase-A stages as
  soon as the x producer has the stage ranges (named barrier 10), before the gather's join (stamps: the first weight TMA
  goes out ~9 us into a bs-256 launch; the DRAM idles through the gather). Non-XFAST variant (XFAST = every stage early
  + local x; in xlab3). H200 labs: sub_xlab14 (base = XREL/CSC/MS1-capable chain, uncompressed: csc, ms1, ms1c, xrel,
  xrelc), sub_xlab15 (ew1, ew3, ms1ew1c, ms1xrc), sub_lab143 (A path: a8n/a32n x {base, CSC, PACKSC+ACC4+ROTRED, both}).
- Shared-GPU note: muse-bf16-proj's runs wrapped harness/run.py (which takes /work/.gpu.lock itself) in an outer flock
  and self-deadlocked twice for the full 25-min timeout (06:06-06:31, 06:31-06:56), idling the GPU; told them.
- CSC A path, local judge (H100, 60 reps, vs v150par): v159c (consumer-side expansion + per-warp patch through a 512-B
  scratch) bs1 +1.3 / bs16 -2.3 / bs32 -2.9 / bs8 -2.8%; same with a 36,864-B padded stride: no better (stride alignment
  is not it); timing-only no-patch build: -2.5 / -4.3 / -4.7 / -3.8%. The consumers' per-unit patch round trip (3
  syncwarps, 2 smem round trips, ~6.6 entries per warp-slice) costs 1.5-4% (most at bs1). -> CSCL (tools/patch_cscl.py):
  the loader warp (already one of the full barrier's two arrivals per A stage) waits for the stage, expands the nibbles
  in place into the slot's 4 KB scale area and patches the entries (stage-global 12-bit positions), then all 32 lanes
  arrive on a per-slot "expanded" barrier (3 * NSLOT + s) that the consumers wait on; the A loop reads its scale words
  from shared memory exactly as the uncompressed build did.
- CSC W path (xlab14 on the H100, 9 routings bs 64-384, sum of medians): csc -2.61%, ms1 +0.34%, ms1c -3.00%, xrel
  +0.19%, xrelc -3.26%. Hybrid v159ih (CSC A + W) vs v155h local: bs128 -2.13%, bs256 -1.91%; v160mh (MS1, no W-CSC)
  +0.78 / +0.45% (the H100 cannot rank MS1: its consumer already has ~45% slack against 3.35 TB/s). Correctness: v159ih
  / v160mh (MS1) / v160eh (EARLYW=1) hybcheck 96/96; freshstress bs256/bs128 100 reps clean (MS1, EARLYW), v159ih cases
  0-3 60 reps clean.
- CSCL v1 (loader expands; full barrier still count 2 = producer tx + loader arrival): bitwise = v150par (90 cases);
  local judge bs1 +0.96 / bs16 -3.39 / bs32 -3.51 / bs8 -3.08% (no-patch bound -3.40 / -4.24 / -4.48 / -4.17%). The
  loader's full-barrier arrival for stage n+1 now came after its expansion of stage n, so the producer's DEPTHF cap
  (waits on full) was coupled to the expansion; and bs <= 8's thread-0 early stages waited for the loader too. CSCL v2:
  under CSCL the full barrier has count 1 (the expect_tx arrival only: a pure "landed" barrier), every EARLYARR extra
  arrival and the loader's full arrivals are compiled out; the loader only waits on it.
- CSCX (tools/patch_xcscx.py, external WGS): the same idea as a dedicated last warp (NTL + 32; with XREL the release
  warp stays at NT + 64): waits BW_F, expands in place into the 4 KB [warpgroup][warp][lane][8 B] scale area, 32
  arrivals on BW_X (bars 12-14); consumers wait BW_X and read their uint2 of scales as before. Exception entries are
  stage-global (12-bit position | e4m3 exponent - 8). sub_v161ih = v150i + CSCL + alygg77 + CSCX.
- H200 labs: sub_lab144 (A: a8n/a32n x {base, CSC(L), PACKSC+ACC4+ROTRED, both}), sub_xlab16 (W, base uncompressed:
  cscx, ms1, ms1x, xrelx, ew1x, ms1xrx); var/ext/ext_alygg77_xrcmexk_lab.py adds OKC_WGSA1 / OKC_WGSB1 (NTT-1 stage
  costs) for a cost-table follow-up if MS1 wins.
- CSCX bug (found by hybcheck 42/96 and freshstress bs128/256 60/60 fails, rel err ~4e-2): the WGS CSC packer gave
  exception bytes a 0 nibble (the consumer-side format carried the whole byte in its entry), while CSCX's entries only
  carry the exponent and expect the mantissa in the nibble. Fixed (nibble = byte & 7 for exceptions); a Python model of
  the expander (scratch/cscx_model.py) now reproduces every scale byte of 200 stages exactly.
- CSCL loader expansion vectorized: loader lane L = consumer warp L / 4, lanes 8 (L % 4) .. + 7: one 64-B nibble load, 8
  x 16-B stores (12 memory ops instead of 41), exception RMWs batched (loads, then stores).
- CSCL vectorized (local judge, 60 reps, vs v150par): bs1 -1.37 / bs16 -4.34 / bs32 -4.39 / bs8 -3.26% (CSCL v2 before
  vectorizing: +0.77 / -3.70 / -4.31 / -3.16); timing-only loader-without-expansion bound -3.25 / -4.77 / -4.68 / -3.86;
  consumer-side no-patch bound -3.90 / -4.79 / -4.32 / -3.91. Bitwise = v150par (90 cases). CSCL2 (scales' own bulk copy
  first, expanded while the codes land; tools/patch_cscl2.py) targets the remaining bs1 gap. CSCX got the same treatment
  (BW_S barriers 15-17: scales copy first; the expander then waits BW_F for the codes).
- W path on the H100 (local judge bs128 / bs256 vs v155h): consumer-side CSC (v159ih) -2.43 / -2.30%; CSCX with the
  expander waiting for the codes before arriving (v161ih) -0.78 / -1.02%. xlab16 (H100, CSCX): cscx -0.98, ms1 +0.15,
  ms1x -1.13, xrelx -1.62, ew1x -1.00, ms1xrx -1.48% (vs xlab14 consumer-side: csc -2.61, ms1c -3.00, xrelc -3.26). ->
  split waits (tools/patch_cscl2.py / patch_xcscx.py): the loader / expander arrives right after expanding and the
  consumers wait for the codes (full / BW_F) and the expanded barrier separately, so nothing sits between the codes
  landing and the consumers. Files: sub_v165{c,i} (A), ext_alygg77_cx2 / full2* (W), sub_v165ih, sub_v166* (CSCX2
  combos), sub_v167* (consumer-side W-CSC combos, ext_alygg77_full0*), labs sub_xlab18 (CSCX2), sub_xlab17 (cost).
- hybcheck_l now has an in-lock watchdog (600 s) instead of an external timeout that also counted lock waits (v161ch's
  check was killed waiting for the lock, not hung).
- CSCL2 (two bulk copies per A stage, scales first; tools/patch_cscl2.py), local judge vs v150par: loader waiting for
  the codes before arriving (v163c) bs1 +1.35 / bs16 -3.89 / bs32 -3.94 / bs8 -1.97% -- worse than single-copy CSCL at
  bs <= 8 (v161c same run -1.66 / -3.39 / -3.63 / -3.35%); split waits (v165c, consumers wait codes + expanded) about
  equal to v161c (bs1 3.124 vs 3.173x). Two copies per stage do not pay; single-copy CSCL stays.
- The loader's and the CSCX expander's waits were tight try_wait loops (mbar_wait): a support warp polling beside the
  consumers of its SM sub-partition. Now suspend-hinted (mbar_wait_s / mbar_wait_sh, 1 ms hint): sub_v168{c,i}
  (single-copy CSCL), sub_v169{c,i} (CSCL2 split waits), ext_alygg77_cx3 / full3* (CSCX), hybrids sub_v168{ih,ia,ic},
  sub_v169ih; labs regenerated on these (sub_lab145, sub_xlab17/18/19/20).
- CSC fits (A and W layouts) for weight seeds 5252, 1, 777, 31337 (scratch/csc_seeds.py): held-out data of the same
  generator keeps the compressed path.
- Spin vs suspend for the CSCL loader (local judge vs v150par, same run): v161c (spin, single copy) bs1 -0.48 / bs16
  -3.75 / bs32 -4.41 / bs8 -2.79%; v168c (suspend-hinted, single copy) +1.64 / -3.70 / -4.14 / -2.56%; v169c (suspend,
  CSCL2 split waits) +0.88 / -4.04 / -4.22 / -2.54%; no-patch bound -2.40 / -4.35 / -5.13 / -3.75%. A suspended loader
  wakes too late after the stage lands (bs1 pays it at start-up and tail): keep the spin. bs1 varies +-1% run to run
  (v161c bs1 over four runs: -1.66, -1.37, -1.21, -0.48%). A path choice: sub_v161{c,i} (single copy, spin).
- W-path CSC flavours, local judge bs128 / bs256 (vs v155h, same run): consumer-side (v159ih) -2.09 / -2.04%; CSCX3
  (suspend-hinted expander, split waits, scales copy first; v168ih) -0.30 / +0.02%. hybcheck 96/96 + freshstress clean
  for v168ih. The expander's ~60-100 instructions per stage all land on one SM sub-partition, and every warpgroup has a
  warp there (wgmma is warpgroup-collective), so the whole consumer slows; the consumer-side patch spreads ~20
  instructions over all 16 warps. H200 decides (xlab14 vs xlab18s).
- Local W comparison #2 (judge_local bs128 / bs256 vs v155h): consumer-side CSC (v159ih) -2.40 / -1.92%, CSCX2 spin
  (v165ih) -0.47 / -0.33%, CSCX3 suspend (v168ih) -0.41 / -0.73%. Local labs (H100, sum of medians over 9 routings):
  xlab18 (CSCX3) cscx -3.24, ms1x -0.97, xrelx -1.34, ew1x -0.42, ms1xrx -1.25% (prepare 283 s locally under CPU
  contention -- keep labs at <= 5 variants); xlab19 xl21x -1.63, xl22x -1.27, ms1xl21x -2.09, xfastx +0.73%. H100 lab
  totals move +-2% between runs; only the H200 can rank these.
- First-wave candidates validated locally: sub_v161ia (CSCL A + plain W), v161ic (+ consumer-side CSC W), v161ix (+
  CSCX2), v161iy (+ CSCX3): hybcheck 96/96 each, freshstress bs256 / bs128 40 reps clean (ic / ix / iy). Lab smoke runs
  (H100) pass for sub_lab145, sub_xlab17/18/19/20 (lab145: CSCL J16 -2.5..-3.7%, J32 -4.0%, d32n -4.4%, J8 / d1
  -0.3..-0.5%; xlab17 cost-table moves all worse locally; xlab20 useg builds fine).
- CSCP (tools/patch_xcsc.py knob, consumer-side W CSC): within a segment, a warp expands / patches the NEXT stage's
  scales at the end of the current stage when it has already landed (lane 0's test_wait, then each lane's own acquire
  wait), so the patch round trip overlaps the stage's last wgmma group. sub_v161icp; lab sub_xlab14b (csc, cscp, ms1c,
  ms1cp, xrelcp).
- STACK check of the W-CSC builds (scratch/resuse.py: cuobjdump -res-usage + STL/LDL count of a hybrid's external MAIN
  build): consumer-side CSC had STACK 8 (4 local ops) -- the per-warp scratch pointer was computed outside the stage
  lambda and captured by reference; CSCP STACK 16 (38 local ops: its cross-stage state). Moving the pointer into the
  helper fixed CSC alone, but CSC + MS1 and CSC + EARLYW still spilled (STACK 8) at the 96-register cap; rewriting the
  helper with 32-bit shared addresses and inline ld/st.shared made every combo STACK 0 (CSC, +MS1, +EARLYW,
  +MS1+XREL+EARLYW). The earlier v159ih / v161ic consumer-side W-CSC timings (-2.0..-2.7% locally) carried the 8-byte
  frame. New: sub_v172ic (v161i + STACK-0 consumer-side W-CSC), sub_v172{m,x,e,mx,me,mxe} (+ knobs), sub_xlab21 (csc,
  ms1c, xrelc, ew1c). Our A builds (b8 / b32 with CSCL): STACK 0.
- sub_v172ic (STACK-0 consumer-side W-CSC) local judge bs128 / bs256 vs v155h: -3.40 / -3.58% (v161ic, the same with the
  8-byte frame: -1.86 / -2.01% in the same run). hybcheck 96/96, freshstress bs256 / bs128 clean. The frame cost ~1.5%
  of W time. New main candidate: v172ic = CSCL A path + consumer-side W-CSC.
- CSC5 (tools/patch_xcsc5.py, on top of consumer-side W-CSC): 5-bit scales -- the lane's nibble word plus one byte of
  5th bits (spread to bit 4 of each byte by one multiply: four disjoint shifted copies of the 4-bit field), e4m3 byte =
  0x60 | code (exponents 5..8). Exceptions only for sf < 32 (~3e-7 of blocks; 64-B block, 16 entries), so the common
  path has no scratch round trip and no syncwarp: 4 loads + ~10 ALU per lane-stage. Stage 35,392 B (-3.99% vs CSC's
  -4.86%). Python model exact (2 experts); copies at w[16], w[17]. STACK 0 alone, with MS1, with EARLYW; XREL + CSC5
  spills (STACK 8, 18 local ops). sub_v173ic5 (v161i + CSC5), lab sub_xlab23 (csc, csc5, ms1c5, ew1c5).
- Full local judge (H100, 60 reps, all six shapes): v172ic vs v155h geomean 1.9748 -> 2.0358 (+3.09%): bs1 +0.17, bs16
  -3.74, bs32 -4.09, bs8 -2.82, bs128 -3.48, bs256 -3.13% time. xlab21 (H100, STACK-0 consumer-side chain): csc -3.25,
  ms1c -3.00, xrelc -3.28, ew1c -3.27%; xlab22: xl21c -3.59, ms1xl21c -3.48, ms1xrc -3.33, ms1ec -3.12%. All
  sub_v172{m,x,mx,e,me,mxe} hybcheck 96/96; mx / mxe freshstress clean.
- CSC5 bug (hybcheck 95/96, bs384 rel err 0.36): its patch scratch assumed 7 x 256 B in each ring slot's free tail (true
  for 35,072-B stages), but a 35,392-B stage leaves 1,472 B: warps w16 % 7 >= 5 wrote past the tail. CSC5's rare
  exceptions are now patched in registers (every lane reads the entry; the owner lane inserts the byte): no scratch.
- Hybrid prepare fix (tools/mkhybrid.py glue): the background thread precompiled the external MAIN build with sfx =
  PRMTSC only, but CSC chains' own prepare then added -DOKC_CSC=1 (and CSC5) and compiled that build serially (a wasted
  ~60-90 s compile inside the 300-s prepare limit). The glue now precompiles the CSC (+CSC5) build when the chain has
  XCSC (lab chains set XCSC_SFX = False: their base build stays uncompressed; CSC5 production chains set XCSC5_SFX =
  True). Also accepts our own part's (1, 8, 32, 0) build list (sub_v174i: bs 1 keeps the uncompressed a8 build --
  CSC1_OFF -- in case the H200 shows no bs1 gain either).
- CSC5 vs CSC on the W path (local): judge bs128 / bs256 vs v155h: v172ic (4-bit + patch, STACK 0) -3.47 / -2.56%,
  v173ic5 (5-bit) -1.92 / -2.37%; xlab23: csc -3.40, csc5 -1.61, ms1c5 -1.60, ew1c5 -1.53%. With the stack frame gone,
  the 4-bit patch is cheaper than CSC5's extra 320 B per stage + multiply-spread decode. CSC5 dropped (hybcheck /
  freshstress of the fixed v173ic5 clean, for the record).
- bs1 without CSC (sub_v174ic: bs 1 keeps the uncompressed a8 build; hybcheck 96/96), local judge 80 reps vs v155h: bs1
  -0.09% (v172ic +0.65%), bs8 -3.19% (v172ic -2.99%). Option for the H200 if lab145's d1 shows no CSC gain. sub_v172cc =
  v161c (PACKSC ACC4 ROTRED A path) + consumer-side W-CSC, for lab145's verdict on PACKSC.
- sub_v172ic through harness/run.py --no-bench (the judge's five tests): all PASS (rel err 2.5-3.4e-3), prepare 120 s
  locally (compile cache partly warm).
- Latent bug: every patch tool inserted its knob defaults right after "#define OKC_DEBUG 0", which in the _xr-based
  chains sits inside "#ifndef OKC_DEBUG ... #endif": a -DOKC_DEBUG=1 build skipped all of them (useg stamps were
  silently compiled out in the first xlab20; a debug + CSC build would not compile). The 49 chain files now close the
  guard right after the define and open "#if 1" for the original #endif; production (non-debug) builds unchanged. All
  candidate hybrids / labs regenerated; sub_xlab20 useg variants now pass -DOKC_DEBUG=1.
- Revalidated after the guard fix: v172ic / v161ia hybcheck 96/96, v172ic freshstress clean, judge tests PASS. Local
  xlab21 (regen): csc -3.36, ms1c -3.31, xrelc -3.55, ew1c -3.38%; xlab22: xl21c -3.71, ms1xl21c -3.52, ms1xrc -3.01,
  ms1ec -3.39%. xlab20 useg now stamps (H100, -DOKC_DEBUG=1): phase A stage median 1.36-1.42 us (DRAM 1.45), epilogue
  0.3-0.5, deferred flush median 1.6-2.5 / p90 ~5 / max ~15 us (the GPU-scope fence under the stream is ~11 us on the
  H100, 0.9 on the H200), first-stage wait p90 2-4 us; phase B flush ~1.3-2 us, first-stage wait max 10-28 us
  (dependencies).

## Part 23 (Oct 31, 11:00- UTC): W-path structure; SMW
- Our per-shape efficiency vs (byte floor at 4.67 TB/s + 3 us): bs1 74%, bs16 80%, bs32 79%, bs8 84%, bs128 78%, bs256
  73%: the gap is on every shape, so no single-shape trick closes it. Max geomean at 100% byte floor ~3.28x (3.45x with
  CSC); we are at ~73%.
- First-principles A-loop budget (H200, 1.81 GHz under tensor + stream): 36 KB unit = 1841 cycles of DRAM at 4.67 TB/s
  (1752 with CSC); A loop ~1520 + ~200 overhead = ~1720 -> with CSC the A path is compute/memory balanced, so CSC's
  A-shape gain on the H200 may be well below the H100's 3-4% (lab145 decides). Decode floor stays ~7 ALU + 4 HMUL2 per
  word (FP8 / INT8 tensor paths all need the per-16 block scales split per k16: no instruction saving; FFMA post-scale
  needs a normal A encoding that E2M1's e=0 codes break). The A loop is issue/latency-bound at IPC 0.66; 16 warps -8% in
  isolation, neutral in-kernel (ring-limited at DEPTHF=2).
- H200 regression (lab-shape fits, Part 17): A shapes ~6.6 us fixed + 6.8 us per expert pass vs 6.06 us DRAM: the
  per-pass excess (~0.74 us) is more than median unit time (1.02-1.06 vs 1.017 us) + switches (+0.35 / +0.9 us) +
  handoff + end spread; the unit-time tail (p90 ~1.6 us) is the suspect -> lab141 (per-unit H200 traces) added to the
  16:00 wave, with xlab8 (XNOREL: the W path's fence-removal ceiling, racy timing only).
- External WGS kernel structure (local useg, bs128): per CTA ~189 us of stages + ~32 us of unit boundaries (flush 15.7,
  wait1 6.3, epi 5.0, gap 5.1) + ~10 us start-up (routed 2.6, gather stored 5.1, released 6.1, first weight TMA 6.7,
  first consumer stage 11.0) + barrier wait (B-done spread 205-227 us) + final ~4.6 us. Its stage ranges are fully
  static (equal cost per CTA, no run-time pool): the H200's two SM bandwidth classes (24 SMs ~22% faster under an all-SM
  stream, lab23) make every phase end on the slow class.
- OKC_SMW (tools/patch_smw.py -> var/ext/ext_alygg77_cw.py; hybrid sub_v172icw.py, lab sub_xlab24.py): prepare()
  measures every SM's TMA stream rate (separate probe module: 4 x 36 KB ring, 2 MB per SM, all SMs at once, rate from
  the first landed stage to the last, median of 5; SM ids must be exactly 0..G-1) and gives each extension three
  cumulative tables (alpha 0.3 / 0.6 / 1.0 of the measured excess, 2^17 total so the range start is a shift, not a
  divide); -DOKC_SMW=k: the CTA's range index is its %smid, ranges weighted by table k, the stream-K fixup slot and
  wgs_cta_of (binary search) follow the range index. Builds without the flag unchanged.
- H200 J16 timeline (lab137, a32 traced, read today): DRAM throughput per 4-us bucket 3.79 4.62 4.68 4.77 4.71 4.37 4.02
  4.48 4.48 4.57 4.48 3.24 4.16 2.83 4.72 4.64 3.70 4.45 4.71 3.43 -> ~7 us of idle DRAM in an ~85 us kernel, ~5 us of
  it mid-run around the W13 -> W2 transition (first phase-1 descriptor 54.9-57.9 us; handoff item 2.85 / 4.26 us vs 1.06
  for a normal item). With DEPTHF=2 every SM is latency-capped near its fair DRAM share, so when all SMs transition
  together the GPU-wide stream dips (other SMs cannot absorb the slack).
- OKC_SMW first local run: +25..37% on every routing = a 1000-B STACK (dynamic index into a by-value Params array); then
  304 B (a __noinline__ helper reading p.smwon) and 360 B (binary search inlined in the consumers' loop at the
  96-register cap): tables moved to __constant__ (cudaMemcpyToSymbol), smwon passed by value, the fixup owner of the
  range's first unit precomputed by the producer warp (S.wslot) -> STACK 0, local ops 0.
- Candidate (not built): slice-fused A path for bs <= 32: an SM claims (expert, 32..128-K inter slice) items from a
  dynamic queue, computes h[slice] from the W13 gate/up rows of the slice, then W2[:, slice] (repacked K-slice-major)
  times its own h[slice] -> partial y reduce-added to global (TMA bulk reduce, double-buffered smem), per-expert /
  per-token counters trigger the norm + combine. No global h handoff, no phase transition, dynamic balance; costs ~5-7%
  extra L2 reduce traffic. fused1.py (Part 7) lost 54 vs 38 us on d1x3 for static split, 2-k-step W2 slices and flushes
  queued behind weight TMAs -- all addressable. Decide after lab141 (current-build H200 traces).
- OKC_SMW local (H100, STACK 0, 9 routings bs 64-384): probe finds 24 fast SMs (ids 32-43, 78-87, 126, 127 -- the same
  ids lab23 found on the judge H200; rel. stream rate up to 1.30, 99 SMs < 0.95), but weighting the WGS ranges by it is
  monotonically WORSE: alpha 0.3 +1.76%, 0.6 +6.64%, 1.0 +12.13% (every routing). In-kernel each SM's demand is capped
  by its consumers / in-flight depth, so the link asymmetry of a pure stream never shows; the "fast" SMs become the
  stragglers. DEAD (also for the A path, which balances with its dynamic pools anyway).
- Per-us leverage on the geomean = 1 / (6 t): bs1 0.66 %/us, bs8 0.26, bs16 0.18, bs32 0.13, bs128 0.093, bs256 0.080. 3
  us on bs1 is worth 25 us on bs256.
- Slice-fused A path, sized properly: bs8 needs ~16-wide inter slices (108 KB items, ~16 per CTA) to keep the end
  balance of today's design; 16-K W2 slices are one HMMA k-step per row-tile, so the partial y must be accumulated in
  shared memory per (expert, token) (+2 LDS/STS per HMMA, ~13% on a third of the bytes), plus a per-CTA reduce-add at
  the end (~5.5 MB at bs8) and a reduce -> per-expert finisher -> combine tail (~3 us vs ~1.5 now). Net estimate ~+1.5%
  geomean for bs8-32 and worse for bs1. Not built.
- sub_lab146 (mklab on sub_v161i, current CSCL base): ti8 (a8n flags + CSC + MOE_TRACE + TRACE_SMEM + MOE_IT2, J8 + d1)
  and ti32 (a32n flags + CSC + same, J16 + J32): per-item data wait / B load / post wait on the H200, to break down the
  first phase-1 ("handoff") item (1.98 / 2.53 / 2.85 / 3.04 us on d1 / J8 / J16 / J32 vs ~1.07 for a normal item).
- IT2 "B by class" on the current CSCL base (sub_lab146 local H100): the first phase-1 item is slow because of B: d1
  2.78 us (B 1.04, dw 0.67), J8 2.92 (B 1.77), J16 3.99 (B 2.21, dw 0.78), J32 4.09 (B 2.39); later phase-1 switches
  ~2.4-3.2 us items with B 1.0-1.24; phase-0 switches B 0.26-0.34 (the x-row loads complete inside stage_mma). The h-row
  B is an L2 round trip behind the SM's ~72 KB in-flight weight bytes (~29 ns/KB), exposed by the sentinel check.
- BPF (tools/patch_bpf.py -> sub_v175i.py; lab147): each consumer warp cp.async-stages its own B slice of the NEXT
  unit's W2 run (<= 3 tokens, 3 KB private slot, warp-uniform descriptor peek via __all_sync(mbar_try)) one unit ahead,
  reads it back at the switch (sentinel-checked, global fallback). Local: WORSE everywhere (d1 36.7 -> 40.0, v1 87.9 ->
  92.6, J8 81.5 -> 83.9, J16 114.7 -> 117.0, J32 153.1 -> 155.0, d16 99.1 -> 102.0); phase-1 B barely moves (J16 first
  2.21 -> 1.35, switches ~1.0-1.2, d1 first 1.04 -> 1.47): one unit (~1.4 us) of lead is shorter than the queue latency,
  and the extra in-flight copies delay everything else. DEAD.
- BPF v2 (prefetch only when the helper's ready1[e] flag says the rows are complete): same result (d1 +8.4%, v1 +5.7%,
  J8 +3.6%, J16 +2.1%, J32 +1.3%, d16 +2.6%; STACK 0, no spills). Telling detail: phase-0 SAME-expert items, where BPF
  only probes the next slot's descriptor barrier (mbarrier.test_wait = acquire.cta, + __all_sync + a descriptor LDS) and
  issues nothing, got 0.19 us slower each (d1 1.32 -> 1.51): one synchronizing probe per unit in the consumer loop costs
  ~340 cycles per unit. Any per-unit synchronization added to this loop is expensive. Shelved.
- External WGS kernel, per-CTA phase ends (sub_xlab20 + new per-CTA analysis, local H100, 9 routings bs 64-384): phase A
  end spread ~30 us (e.g. min 125.9 / med 145.0 / max 160.5); corr(end, stage-time sum) 0.96-0.99, corr(end, boundary
  sum) -0.47..0.47: the late CTAs carry ~10% more STAGE time, and every one of them runs only N8 (1-8 token) stages ->
  the static cost table under-charges N8 relative to wider N on the H100 (measured stage time vs N8: N16 1.07, N24 1.10,
  N32 1.11, N40 1.29, N64 1.38; table WGSA 112,135,140,158,173,185,200,207 -> 1.21, 1.25, 1.41, 1.54, 1.85). The same
  CTAs end phase B last (phase B's static ranges cannot absorb phase A's lateness). The kernel ends ~10-15 us after the
  median CTA. The H200-tuned table may be right on the H200: the 16:00 xlab20 run carries the same analysis. sub_xlab25
  (on sub_v172f0 = v161i + ext_alygg77_full0, CSC sfx): N8 cost knobs a124 / a136 (OKC_WGSA1), b110 (OKC_WGSB1),
  a136b110, for wave 2 if the H200 shows the same N8-late pattern.
- sub_xlab25 local (H100): raising the N8 stage cost makes it WORSE (a124 +1.07%, a136 +2.51%, a136b110 +3.09%; b110
  -0.05%): the N8-heavy CTAs are not simply over-assigned. Their stages are slower per stage in-kernel (same count of
  stages, more stage time), so moving N8 stages to the wide-N CTAs only makes those late. Cost tables are not the lever
  on the H100; the per-CTA H200 analysis (xlab20, 16:00) decides whether a dynamic phase tail is worth building.
- Re-validated after the guard-fix regeneration (Oct 31 ~13:10): hybcheck 96/96 for sub_v172{m,x,mx,e,l,mxe},
  sub_v174ic, sub_v172cc (wave-2 candidates).
- H200 EMULATION ON THE H100 (tools/judge_local.py --grid N --no-base): launching the persistent kernels on N < 132 SMs
  gives each SM more DRAM bandwidth. External W path (sub_v151) vs our full build (sub_v150c), bs128 / bs256 time
  change: grid 132 +4.64 / +4.34% (the known H100 result), 96 -0.30 / -2.12%, 84 -3.66 / -6.19%, 76 -7.11 / -8.80%;
  judge H200 ~-5.0 / -7.0% -> the H200 behaves like ~80-82 H100 SMs (~20 B per SM-cycle). First local tool that ranks
  compute-sensitive variants like the H200 (fixed costs are relatively smaller: confirm start-up / tail on the H200).
- EMULATED H200 (grid 80) pre-screen, 40 reps, time change vs v155h (no CSC): v172ic (CSCL A + W-CSC) bs1 +6.61, bs16
  +5.04, bs32 +4.79, bs8 +7.73, bs128 +2.70, bs256 +4.47% (WORSE everywhere); v161ia (CSCL A only) +6.46 / +5.13 / +4.90
  / +8.24 on the A shapes (bs128/256 -0.4 / -0.1: same external); v172cc (PACKSC+ACC4+ROTRED + CSC) +15..+19% on the A
  shapes; v174ic (bs1 uncompressed) bs1 +0.23%. W knobs vs v172ic (bs128/256): MS1 -0.55 / -0.56%, XREL +0.61 / +0.53,
  EARLYW +0.39 / +0.27, XL2 +0.15 / +0.16, mx +0.05 / +0.11, mxe -0.01 / +0.06. With H200-like bytes per SM-cycle these
  loops are compute-bound: CSC's extra expansion work (loader warp: issue slots on the consumers' SM; W consumers:
  inline) costs more than its 4.9% of bytes saves. The native H100 (memory-bound) rewarded it.
- CSC vs emulation level (time change vs v155h; v161ia = CSCL A only, v172ic = + W-CSC on bs128/256): grid 96: v161ia
  bs1 +4.30 bs16 +0.30 bs32 -0.09 bs8 +2.35%; v172ic bs128 -2.76 bs256 -1.82%. grid 88: v161ia +6.10 / +2.41 / +1.94 /
  +5.37%; v172ic bs128 -0.79 bs256 +0.81%. grid 80: v161ia +6.46 / +5.13 / +4.90 / +8.24%; v172ic bs128 +2.70 bs256
  +4.47%. The CSC result flips with the per-SM bandwidth: a win at 132 SMs, a loss on bs1 / bs8 at every emulated level.
  The real H200's A units run at ~the DRAM rate (lab137: median 1.02-1.06 us), which matches ~88 SMs for the A path, and
  RED2 / NCW16 (compute rebalancing) lost on the real H200 (labs 130-132): the A path there is ring/transition-limited
  rather than purely compute-bound, so the emulator's A-path CSC verdict is provisional until lab145 (today 16:00).
  Precaution: today's scored run swapped to sub_v155h (FASTD1 IDXORD MPL2, no CSC, never scored; ~+1.3% locally vs
  v151); v172ic goes as a check (c172ic).
- A-path calibration set, NATIVE H100 (40 reps, time change vs v155h): AEARLY bs1 +0.80 bs16 +0.38 bs32 +0.02 bs8 +0.20;
  NCW16 -0.32 / +0.24 / -0.06 / -0.08; DEPTHF=3 +2.21 / +1.17 / +0.86 / +1.21%. (Known H200: AEARLY +1.7..+3.2, NCW16
  +1..+2, DEPTHF3 ~+0.3.) The grid-84 run of the same set produced no output (rerun with a full log: b43).
- EMULATED A-path compute screen (grid 88, 40 reps, time change vs v155h; bs1 / bs16 / bs32 / bs8): no LTOUCH/HTOUCH
  +1.24 / +0.89 / +0.43 / +1.29; ROTRED +11.97 / +11.89 / +12.39 / +12.64 (!); PACKSC -0.45 / +0.02 / -0.40 / -0.34;
  ACC4 +1.67 / +0.65 / +0.97 / +1.27; DQ_PER_CTA=3 -0.55 / +0.21 / -0.09 / -0.23. W (grid 84): sub_v176m (no CSC, MS1)
  vs v155h bs128 -1.43, bs256 -0.90%. ROTRED (neutral natively) is the decisive emulator test: lab145's a8nP / a32nP
  (PACKSC+ACC4+ROTRED) on the real H200 should be clearly worse if the emulator is right for the A path. sub_v176m
  hybcheck 96/96.
- Emulated A-path calibration (grid 84) HUNG after bs1 (judge_local at 100% CPU in synchronize for 30+ min; killed; the
  earlier silent grid-84 failure was the same hang hitting its timeout). One of AEARLY / NCW16 / DEPTHF=3 deadlocks with
  a 84-CTA grid (non-132 grids only matter for emulation; suspect NCW16's pool/range code). bs1 before the hang: v155h
  27.2, AEARLY 28.3 (+4%; H200 +1.7..+3.2 ✓), NCW16 26.8 (-1.5%; H200 +1..+2 ✗), DEPTHF3 27.1 (-0.4%; H200 +0.3 ~).
  A-path emulation is only partly faithful; lab145 (H200) is the arbiter.
- EMULATED xlab20 (grid 80, H200-like; useg build ~11% slower than base): per-CTA budget bs128 stages ~230 | wait1 5.5 |
  epi 4.9 | flush 10.7 | gap 6.4 us; flush median 0.77 us (native H100 1.5-2.1). bs256 phase A end spread min 193 / med
  208 / max 225 (late = N8-only CTAs with 13 segments, +10% stage time), phase B min 245 / med 288 / max 306-315 (late =
  wide-N N16-N64 CTAs, stage sum 89-106 vs 74 median, corr(end, stage sum) 0.98); bs128 phase B max - med ~8.6 us. Final
  pass ~6 us after the barrier. Emulated stage time by N relative to N8 (phase A / B): N16 1.075 / 1.08, N24 1.13 /
  1.15, N32 1.20 / 1.21, N40 1.26 / 1.28, N48 1.34 / 1.36, N56 1.39 / 1.42, N64 1.50 / 1.53 vs the tables (WGSA
  112,135,140,158,173,185,200,207 -> 1.21..1.85; WGSB 100,104,115,123,132,144,156,174 -> 1.04..1.74). Refit candidates:
  WGSA 112,120,127,134,141,150,156,168; WGSB 100,108,115,121,128,136,142,153 (scratch/xlab26e.py, mkxlab now accepts ';'
  between flags and every generated lab honours XLAB_GRID=N).
- xlab26e (emulated grid 80, sub_v172f0 base): WGS cost tables refit to the emulator's per-N stage times are WORSE: fitA
  (WGSA 112,120,..,168) +1.89%, fitB (WGSB 100,108,..,153) -0.12% (noise), fitAB +3.18%. The tables absorb more than
  stage time (boundary / fixup costs that grow with N). Dead. (nvcc splits -D values on commas: list knobs must go in as
  alternate sources, `_X_ALT_SRCS` + "@name".)
- mma.sync m16n8k16 bf16 keeps SUBNORMAL A inputs exact (scratch/subn/t.py: 0 error vs fp64, 5-7% if flushed), so the
  E2M1 bit-placement codes could feed the MMA unscaled with a post-MMA FFMA scale. Not a win on paper: fp32 scale prep
  (~1.75 instr / scale, 2 per MMA) + 2 FFMA (<= 4 tokens in even columns) ~= the 4 HMUL2 + 2 PACKSC prep it replaces.
- xlab27e (emulated grid 80): UPWARD tables (wide-N excess x1.3 / x1.6) are also worse: upB13 +0.81%, upB16 +1.51%,
  upAB13 +3.12%. With the downward refit (xlab26e) worse too, the shipped tables sit at a local optimum; the wide-N
  CTAs' late ends are run-time jitter, not a cost-model bias. Static re-weighting is dead; only a dynamic tail could
  recover the phase-B end spread.
- d1 routing mix (reference.generate_input, 2000 seeds): 2 local experts 54%, 3 38%, 4 7% (bs8: 7-10 experts 72%).
  tools/judge_local.py --by-experts (new): v155h H100 d1 = 22.4 us (2 experts) / 31.4 (3) / 40.4 (4): 4.4 us fixed + 9.0
  us per expert (= the H100's DRAM rate); SGLang 82.8 / 87.8 / 99.6. The judge's median paired ratio lands on mixed 2+3
  pairs (H100 3.18 ~ (82.8 + 87.8) / (22.4 + 31.4)). Same algebra on the H200 judge (3.162, SGLang ~78 / 83): ours(2) +
  ours(3) ~ 50.9 us -> ~8.5 us fixed + ~6.8 us per expert pass (12% over the 6.06 us DRAM pass). So on the H200 d1
  carries ~2x the H100's fixed cost, and every A shape pays the 12% per-pass excess: worth ~6% geomean in all (J8 / J16
  / J32 / d1 ~1.6 / 1.6 / 1.6 / 1.2%) if the per-pass cost reached the DRAM rate; d1's fixed cost ~2.5%.
- SF1 (var/sf1/: slice-fused bs-1 kernel, built and verified today, 40/40 correct + graph checks): every CTA owns
  32-wide inter chunks of the concatenated local experts (E x 128 chunks split over the grid), streams their W13 rows
  (A-path m-tile format), reduces to h in shared memory (reducer warp, parity-alternating named barriers), then streams
  W2's matching 32-K slice for all 4096 rows (new [chunk][m-tile][288 B] format, KPERM32: a lane's 2 words share one
  scale pair) and bulk-reduces (cp.reduce.async.bulk add.f32, per warp) partial y into an fp32 accumulator; the last CTA
  does norm + combine and clears it. No global W13 -> W2 handoff. H100 (raw graph us, 2 / 3 experts): A path 27.2 /
  36.2, SF1 32.6 / 42.7 (first version 39.0 / 49.6 had a latency-bound 8.7-us final pass; fixed to 2.6). Trace (2
  experts): routed 1.0, first data 3.6, W13 done med 15.6, W2 done med 23.3 / max 25.6 (static split: 2.3-us end
  spread), reductions complete + arrival +1.5, final +2.6. The handoff it removes (~1.7 us on the H200 d1) is paid back
  by the heavier tail (reductions + one-CTA norm, ~2.7 us vs ~1.3 for the A path's combine) and the static split's end
  spread. Projected H200 gain ~0.3 us on d1: not worth a check. Shelved (code kept).
- Hopper op throughput (scratch/subn/opthru.py, H100, 8 warps / SMSP, independent chains): LOP3 2.07, SHF.L.W 2.08, PRMT
  2.09, SHF.L.CLAMP 2.09 cycles per warp instruction per SMSP (ALU pipe, half rate); IMAD (mad.lo) 1.32 and HMUL2.BF16
  1.14 (FMA pipe). The decode's ALU side is 7 x 2 + PRMT = ~15 cycles per word-step vs ~5.5 on the FMA side. A loop
  (scratch/subn/aipc_w.py, smem-resident, volatile LDS): 27.0 / 22.2 / 19.7 / 21.4 cycles per word-step per SMSP at 4 /
  8 / 12 / 16 warps per SM. Exhaustive layout search: NO bit layout lets an IMAD left shift (FMA pipe) replace either
  funnel shift (shl+rot+spread and shl+spread+spread have no solution once each source bit must feed exactly one
  target); rot+rot+spread (today's) is the only family. Decode stays at 7 ALU ops per word.
- WAVE 1 (Oct 31 16:01 UTC, H200): scored v176mp 2.4161 (NEW BEST; d1 3.116, d16 2.109, d32 1.662, v1 2.351, v16 2.627,
  v32 2.949), v176m 2.4075 (3.185, 2.082, 1.676, 2.314, 2.599, 2.912), v155h 2.4018 (3.143, 2.064, 1.656, 2.296, 2.638,
  2.949): within each other's CI (+-1.5%). Checks: c172ic (CSC everywhere) 2.328, c161ia 2.350: CSC loses on the H200.
  lab145 (A-path labs, raw graph us): CSC a8nc vs a8n d1 32.5 vs 30.6 (+6%), J8 68.6 vs 63.9 (+7%), J16 92.8 vs 90.5,
  a32nc J32 125.4 vs 125.1; PACKSC+ACC4+ROTRED a8nP +12% d1 / +9% J8 / +7% J16. All as the grid-80 emulator predicted
  (CSC d1/J8 +4..+6%, J16/J32 0..+2%, a8nP ~+13%): the emulator now validated on the A path too.
- Real-H200 per-CTA analysis (xlab20, useg): phase-A late CTAs are N8-only ranges with +12% stage sums (131-134 vs ~118
  us median), still late at the phase-B end (max - median ~9 us); phase-B stage sums are balanced. Per-N H200 stage
  times (phase A / B, rel. N8): N16 1.067 / 1.10, N24 1.12 / 1.18, N32 1.21 / 1.24, N40 1.28 / 1.32, N64 1.49 / 1.61.
  Inferred: WGSA over-charges wide N. TESTED (xlab28, H200, base v176mp): fitted WGSA hA (112,119,124,133,139,
  148,156,161) +6.25%, midway hAm +2.90%, hA + WGSB tweak +6.27%: much WORSE, as the H100 (+1.9%) and the grid-80
  emulator (+1.9%) had said. The shipped tables are tuned; stage-sum imbalance per CTA is not a cost-model error signal.
  Do not refit WGS tables again. (Also: H200 W-path budget bs256 per CTA: first consumer stage ~10-11.5 us, boundaries
  ~23-26 us, phase-B end spread ~9 us, barrier -> final 5-8.7 us; bs64 final only 1.1 us.)
- xlab29 (H200, v176mp W path): final-pass variants FIN2 (two tokens per CTA together) +1.07%, FINC (rows staged in
  smem, next token prefetched) +1.32%: worse on the H200 too (as on the H100). xlab8 (XNOREL, racy, timing only): the
  per-CTA flush median halves without the GPU-scope releases, but the bs256 kernel end does not move (s31004 final 222.2
  vs 222.5 us with releases): release batching (XBREL) is dead. xlab22 crashed (illegal address in one of its XL2 / XREL
  + CSC variants; all CSC, dead anyway). Code-prefetch probe (scratch/subn/codepf.py): cold straight-line code after an
  L2 flush costs only ~0.1-0.35 us per ~25 KB, and prefetch.global.L2 on a __device__ function's address makes its first
  run 6-40x SLOWER: never prefetch code addresses.
- A-path d1 tail (lab141 ta8n, H200): last W2 unit done max 24.8 us, CTA 0's combine (the only CTA with work at bs 1)
  sees every z row at 25.4 (c127) and ends 26.7: ~1.9 us of tail = last unit's z write + CTA 0's polling + bar.sync.
- Where our excess over the byte floors is (v176mp times vs judge-like byte floors at 4.67 TB/s, us x per-us leverage):
  d1 25.7 vs 15.2 (+10.5 us = 6.9% geo), v32 209.6 vs ~155 (+55 = 4.4%), v16 176 vs ~139 (+37 = 3.4%), d32 123.9 vs ~100
  (+24 = 3.1%), d16 88.3 vs 72.7 (+15.6 = 2.8%), v1 60.2 vs 51.5 (+8.7 = 2.3%): ~23% geomean of headroom, spread over
  fixed costs. d1 (3-expert H200 trace): start 4.4 us to data0 (ideal ~2.5-2.9: the 9.5 MB EARLY2 burst), phase-1
  switches ~1.7, tail ~1.9, units at DRAM rate. W shapes: start ~10-11.5, unit boundaries ~23-26 per CTA, phase-A spread
  propagating to a ~9 us phase-B end spread, barrier + final ~7. Everything cheap has been tried; what is left needs
  structural changes worth ~0.5-1.5% each (d1 start burst / staggered first units, last-unit combine, phase-B work
  stealing, gather restructuring).
- xlab30 (H200: XFAST, GATHV, both) CRASHED on the H200 (illegal address; clean locally): XFAST / GATHV dead.
- lab147 (H200, A-path knob re-sweep on v176mp, raw graph us): d1x2 (2 experts) a8 24.7 | EARLY2 off 24.9 | DEPTHF3 24.5
  | DQ_PER_CTA4 24.6 | no touches 26.2 | a32 build 24.4; d1 (3 experts) 30.7 | 31.0 | 30.6 | 30.5 | 32.3 | 30.4; J8 63.0
  | 63.6 | 63.0 | 63.0 | 65.0 | 63.4; J16 89.0 | 89.3 | 88.8 | 88.8 | 89.8 | 89.0; J32 (a32) 120.7 | df3 121.8 | dq8
  121.7. All within ~1% except touches (needed, +6% without). d1 on the H200 = ~6.0 us per expert (DRAM rate) + ~8.6 us
  fixed (judge-equivalent), confirmed.
- STAG2 (tools/patch_stag2.py -> sub_v178s.py; lab148 H200): FASTD1's second early unit requested by the loader warp
  STAG2 ns after slot 0. Raw graph us a8 / s300 / s600 / s1000: d1x2 24.5 / 24.4 / 24.6 / 24.8, d1 31.0 / 30.6 / 30.6 /
  30.8, d1x4 38.2 / 37.8 / 38.0 / 37.9, J8 63.6 / 63.5 / 63.5 / 63.5. ~0.4 us at best: the 4.4-us first-data time is not
  mainly the burst order. Kept as an option (STAG2=300 for the bs <= 8 build).
- Unit cost vs tokens per expert (scratch/ncols_probe.py, bs 16, 16 local experts x k tokens, same bytes; raw us): grid
  80 (H200 emulation) k=1 162.1, 2 162.5, 4 164.8, 8 167.3 (8 x {1,8}: 87.7 / 90.9); native 153.2 / 153.4 / 154.8 /
  157.1. Columns per unit cost only +2.5-3.6% from 1 to 8 tokens: not the cause of J16/J32's slower H200 phase-0 units
  (1.11-1.12 vs d1 1.02 us).
- Tail probes (local H100): FINREP (external final pass run 2x / 3x, sub_xlab31) +2.15% / +4.30% total = ~5.5 us per
  extra WARM pass, the same as the cold one: the W path's final pass is not cold-code bound. COMB2 (our combine called
  twice, sub_lab150): +3.4 / +3.1 / +3.6 / +2.7 us (a8: d1x2 / d1 / J8 / J16), +1.2..+2.5 (a32): the warm combine is
  slow too. Neither tail is i-fetch; both are latency chains to dissect.
- Combine internals (local H100, d1x2, CTA 0, scratch/sub_v178tr*.py): c126 (start) -> c127 (z rows loaded + per-route
  ss) 1.0-1.3 us cold / 0.93-0.96 warm (the cp.async L2 round trip); bar.sync ~0; coef + weighted sum 0.8-1.4 us cold vs
  0.41-0.45 warm; store 0.05. So ~0.4-1.0 us of the A-path tail is cold i-fetch in the weighted-sum section (the warm
  combine still costs ~1.4 us: L2 latency + ~150 slow instructions). Candidate CWARM: run the weighted-sum loop once as
  a dry pass (same instructions, coef 0, no store) while the z cp.async is in flight.
- CWARM (tools/patch_cwarm.py -> sub_v179w.py, lab151 H200): dry weighted-sum pass during the combine's z loads. H100
  d1x2 -0.4 us; H200 neutral to worse (d1 30.4 -> 30.9, J16 90.6 -> 91.2, d1x2 24.7 -> 24.6, J32 +0.4). Dead.
- xlab32 (H200, W-path knobs on v178s3): DFIN0 +0.50%, DFIN3 +3.42%, FCI1 +0.43%, FCI5 +0.26%, REORD0 +0.33% (all worse;
  GATHB16 +7% locally from spills, not sent). The shipped external knobs are optimal on the H200. (The check's own judge
  run of the v178s3 hybrid scored 2.4405: d1 3.203, d16 2.141, d32 1.670, v1 2.366, v16 2.642, v32 2.951 -- run-to-run
  spread ~+-1%.)
- lab152 (H200): no phase-1 pool (DQ1_PER_CTA=0) on the a8 build: d1x2 25.0 -> 24.8, d1x4 37.9 -> 37.5, J8 63.1 -> 63.0;
  + DQ_PER_CTA=4: d1x2 24.6, d1 30.8 (=), d1x4 37.6, J8 63.0. On a32: J16 +0.6%, J32 +0.3% (keep the pool).
- lab153 (H200, a8 build, diag routings of E experts x 1 token, raw us): E=3 30.8, 8 63.4, 16 114.0, 24 163.7, 32 215.5
  -> 6.2-6.5 us per expert at every E (DRAM pass 6.06): no expert-count effect; the A path's steady state is a uniform
  ~4-7% over the DRAM rate (H100 local: flat 9.0-9.4 us per expert). Fixed part ~7 us (judge-equivalent).
- v178s4 (v178s3 + bs<=8 bucket: no phase-1 pool, DQ_PER_CTA 4), scored: 2.4108 (d1 3.165, d16 2.113, d32 1.663, v1
  2.300, v16 2.627, v32 2.923) vs v178s3 2.4233: within noise.
- A-loop microbenchmark with 4 accumulator chains (ACC4): 29.4 cycles / word-step at 8 warps vs 22.6 with 2: much worse.
  12 consumer warps would be the sweet spot (19.7) but cannot tile the 32-granule unit (and a rotating granule
  assignment needs B fragments for every K slice). A-loop throughput is capped at ~22 cycles / word-step.
- W-path final pass internals (local H100, DBG2 stamps, var/ext/ext_alygg77_full0_m_fdbg.py): barrier -> flags zeroed
  ~0.7-1.0 us, token 0 pass 1 (row loads + shuffles + CTA_SYNC) 2.0-2.3 us, 16-thread sum ~0.2, pass 2 + store ~1.5 us,
  token 1 similar. FIN1R (var/ext/ext_alygg77_full0_m_fin1r.py: active routes compacted by bitmask + __fns, all row
  slices loaded at once and reused for the weighted sum: one round trip per token) cuts barrier -> final(max) by only
  ~0.7 us on average (bs256 8.7 -> 7.1, 9.0 -> 8.7, 8.7 -> 7.9; bs64 5.1 -> 4.4), total -0.05% (noise): a one-token CTA
  still needs ~4.4 us after the barrier, so the loads' issue order is not the main cost. Parked.
- Final-pass cold penalty located (local H100, stamps inside a FINREP=2 loop, var/ext/ext_alygg77_full0_m_fdbgr.py):
  pass 1 of the first token 2.1-2.6 us cold vs 0.5-1.2 us on the second (warm) run; pass 2 ~0.7 us slower cold. A
  data-only touch of every active row first (FTOUCH) leaves pass 1 at ~1.8 us: it is instruction fetch (the final pass
  runs once per call, after the judge's L2 flush, so its lines come from DRAM), not TLB / data. Fix would be a dry run
  of the same code by CTAs waiting at the grid barrier (L2-warm lines for the late CTAs): ~1.5 us on W shapes, ~0.3%
  geo. (CWARM, the analogous in-place trick for our combine, was neutral on the H200.)
- FWARM (var/ext/ext_alygg77_full0_m_fwarm.py, -DOKC_FWARM=K): after arriving at the grid barrier, CTAs that are not
  among the last K arrivals run the zeroing + final pass once dry (same instructions, stores predicated off, one token)
  while they wait, so the once-per-call final-pass code is in L2 (and their i-caches) when the barrier releases. Local
  H100: -0.58% (K=4..64). H200 (xlab36, 9 routings): K=4 -0.77%, K=16 -0.82%, K=64 -1.04% (every routing; bs128/256
  ~-1%). xlab31 (H200 FINREP): each extra WARM final pass still costs ~5.3 us per routing.
- AWARM (tools/patch_awarm.py -> sub_v181a.py: token-less CTAs that finish early run a dry combine so CTA 0..M-1 fetch
  the combine code from L2): local +0.3 us d1x2, +0.6 J8 (a8 / a32 alike). The A path's CTAs all finish within ~2 us, so
  the dry runs coincide with the real combine and only add traffic. Dead (not sent).
- v180f (v178s3 + FWARM=64 in the external W path), scored: **2.4355 NEW BEST** (d1 3.245, d16 2.093, d32 1.671, v1
  2.307, v16 2.657, v32 3.001).
- RTPB (var/ext/ext_alygg77_full0_m_rtpb.py: the W path's phase flag as a run-time argument, phases A and B through one
  loop -> 8 instead of 16 inlined stage-loop copies): compiles at 96 regs / 0 stack / no C751x, SASS 0x56470 -> 0x44070
  (-21%), but local +0.25% and grid-80 emulation +0.94% (every routing ~+2.5 us). Code size alone is not the W path's
  lever there; dead.
- H200 W-path first-segment effects (xlab20 useg): each warpgroup's first phase-B segment has stage p90 1.4-1.7 us vs
  1.15-1.45 for repeats and first-stage wait p90 1-2.6 us vs 0.33; phase-A first-of-NTT segments 1.1-3x slower stages.
- v180g (FWARM K=100), scored: 2.4262 (d1 3.240, d16 2.068, d32 1.656, v1 2.314, v16 2.641, v32 3.007): W shapes as
  v180f (K=64); the A-shape differences are noise (identical A path).
- FWF1 (var/ext/ext_alygg77_full0_m_fwf1.py: FIN1R ported onto FWARM, both runtime-selectable): local, vs the v180f W
  path: FWARM64 + FIN1R -0.34% (the same source without FIN1R +0.14%): FIN1R adds ~0.5% once the code is warm. For the
  Nov 1 H200 wave (sub_xlab38.py; its K=100 variant failed to build on a '-U' flag, drop it).
- v180h (v180f + FIN1R on the FWARM W path), scored: 2.4160 (d1 3.152, d16 2.092, d32 1.670, v1 2.294, v16 2.644, v32
  2.976): W shapes -0.5 / -0.8% vs v180f (noise-level, no gain); d1 -2.9% with the identical A path = d1's run-to-run
  noise is ~+-1.5%. FIN1R dead
- bench/atma.py (H100, all SMs): static stage_mma 1535 cycles / 36 KB unit; with a concurrent TMA stream writing 8 TB/s
  into a scratch smem area on the same SM: 1610 (+5%); grid 80: 1644 (+7%). TMA smem-write interference is small: not
  the source of the in-kernel A-unit slowdown.
- bench/pfq.py (H100, all SMs, consumer with slack): L2-prefetch-driven streaming (cp.async.bulk.prefetch.L2 k units
  ahead + 1-unit TMA from L2) loses DRAM rate: pf2 2.89, pf3 2.82, pf4 2.64 TB/s vs plain TMA depth 2 3.07 (depth 1
  2.52). An L2-hit probe load right after a unit lands: depth 2 median 332 cycles / p90 1072, depth 3 563 / 2384, pf2
  326 / 381. Prefetch-driven streaming DEAD (costs 6-14% bandwidth).
- WBC (tools/patch_wbc.py -> var/ext/ext_alygg77_full0_m_fwbc.py, -DOKC_WBC=k [-DOKC_WBCNEG=1]): phase-B split points
  biased against phase-A lateness (N8 jobs sit at the end of the job list: CTA c's phase-A N8 fraction a_c = clamp(c + 1
  - u, 0, 1); weights w_c = 1 - b (a_c - mean a), split P(c) = totB W(c) / G, the first split unit's fixup owner
  precomputed with the same P). hybcheck 96/96. Local H100 (9 routings, sum of medians): b = +0.12 / +0.24 / +0.36:
  +0.60 / +1.11 / +1.91%; b = -0.12 / -0.24: +0.82 / +1.66%. The equal split is the local optimum on the H100.
- xlab42 (H200, H200 lab run; its own score 2.4198 = the v180f W path): WBC b = +0.12 / +0.24 / -0.12: +1.27 / +2.75 /
  +0.87% (worse on 8-9 of 9 routings). WBC DEAD: the phase-B end spread is not a predictable phase-A carry-over; the
  equal split is optimal on both GPUs.
- lab155 (local H100): a8 vs a32 builds on identical bs <= 8 routings (e8x1, e16x1, e16x2, e16x4, e8x8, J8, v1, d1):
  within 0.5% everywhere; ph0 unit 1.46-1.52 us at every tokens-per-expert count. Sent to the H200 to test whether the
  H200's slower J16/J32 phase-0 units (1.11-1.12 vs d1 1.02 us) come from the a32 build or from ncols.
- bench/launch_smem.py (H100): graph replay of an empty 132-CTA kernel after a 1 GB flush read: 3.39 us median at every
  dynamic smem size 0..227 KB. No carveout-reconfiguration launch cost.
- lab155 (H200, H200 lab run; own score 2.4202), raw graph us a8 / a32 (base = full build): e8x1 63.3 / 63.5 (69.1),
  e16x1 113.8 / 114.2, e16x2 114.4 / 114.9, e16x4 116.2 / 116.6, e8x8 67.2 / 67.5, J8 63.5 / 64.3, v1 68.2 / 68.6, d1
  30.2 / 30.4. The a32 (MPASS) build costs only +0.3..+1.3% on identical routings (most on J8: ph0 unit 1.13 vs 1.08 us
  -- a32 has no FASTD1 early TMA and uses the count order instead of IDXORD); tokens per expert cost more: e8x8 +6.2%
  over e8x1 (phase-1 handoff item 3.46 vs ~2.1 us: the W2 run's h rows are ncols x 8 KB per SM), e16x4 +2.1% over e16x1.
  ph0 units (a8): e16x1 1.05, e16x4 1.07, e8x8 1.02, J8 1.08 us (DRAM share 1.017): the A loop runs at the DRAM rate;
  J16 / J32's 1.11-1.12 come from the a32 schedule + multi-token runs, not the loop. Full build 7-15% slower than the
  compact ones (code footprint, confirmed again). Next: FASTD32 (FASTD1 + IDXORD for the a32 build: H100 lost +1.2 /
  +0.7%, never tried on the H200).
- bench/tlbcold.py (H100, judge-style READ flush of 1 GB, 132 SMs, d1-like first stages in ~10 shared 2 MB pages): one
  36 KB TMA per SM at t0 lands at 2.08 us (p90 2.43); a 4-B load to the stage's page first takes 0.51 us, and the TMA
  after it still 1.86 us from its issue; a cold load to another page 0.54 us, then the stage page 0.38 us. TLB walks
  cost ~0.15 us: the first stage's latency is the 4.75 MB burst (+ DRAM latency), not address translation.
- H200 start-up (lab155 traces, a8 build): eTMA 0.8-1.0 us (FASTD1: one ids round trip, near the floor), pair lists
  2.5-2.8, consumer loop entry 3.0-3.3, data0 (stamp AFTER the first unit's barrier + descriptor + B issue) 3.8-4.0, U0
  5.0-5.3; a32 build: eTMA 1.7-1.9 but data0 the same 3.9. Slot 0 should land by ~2.4 us: the A shapes' first unit waits
  ~1.5 us for the consumers' cold prologue (pair lists, constants, loop entry), not for data.
- lab157 (local H100, a8 build, IT2 classes on J8): base: ph1 FIRST item 3.03 us (B 1.70), ph1 SWITCH 2.91 (B 1.45,
  1.6/CTA), ph1 same 1.22, ph0 switch 2.35 (B 0.28): ~4 us of phase-1 B per CTA. STG2 re-test on the current build
  (helper-staged W2 rows, NBST_N=2 because the 32 KB buffer no longer fits): FIRST 2.27 (B 0.81), SWITCH 2.70 (B 1.23),
  but every ph1 same item 1.22 -> 1.31 and ph0 switch B 0.28 -> 0.37: totals d1 +1.9%, e16x1 +0.5%, J8 +1.7%, v1 +1.3%.
  Staging fixes the first item and loses it back on the steady items (helper polling / smaller L1). Still dead.
- H200 e16x1 trace (lab155): phase 0 streams at ~99% of the DRAM rate (65.3 us for 302 MB), phase 1 at ~89% (36.2 us for
  151 MB, 31 items/CTA incl. the 2.1-us handoff item): the A path's mid-run loss is phase 1's B loads.
- XPOLL16 (tools/patch_xpoll.py -> var/ext/ext_alygg77_full0_m_fxp.py, -DOKC_XPOLL16=1): phase B's x producer polls a
  job's 16 doneAs stage counts in one round trip (16 lanes, one acquire each, ballot) instead of one blocking acquire
  per stage. Local H100 +0.24%, grid-80 emulation +0.28% (every routing slightly worse): the per-stage poll is not a
  bottleneck of the W path. Dead. (Also tested: EARLYW 1 / 2 local +0.02 / +0.12%, WGSNX=2 +1.60%: xlab43 measures it on
  the H200, since EARLYW was never measured there.)
- Start-up stamps (scratch/patch_ststamp.py + scratch/ststamp_run.py, a8 build, local H100, d1x3, medians us from the
  first CTA's entry): eTMA 1.09 | warp 0 enters warp0_schedule 1.76 (3 __syncthreads + eid fill + counts after FASTD1) |
  build_order done 2.82 (1.06 us of serial warp-0 work) | schedule out 3.20 | warps 1-7 pair lists 2.30 -> 2.72 | routed
  (block sync) 3.23 | producer starts 3.49 | consumer loop 3.42 | unit 0 barrier passed 3.87 | data0 4.35 | U0 5.70.
  Slots 0/1 land by ~2.4-2.7. The consumers wait on warp 0's serial schedule, then two cold code steps (~0.45 us each)
  before the first unit. H200 cold-vs-warm code for a8 is only ~0.4 us (lab104 'cc'), so most of it is serial schedule
  work + syncs: a lean bs<=8 schedule on warp 0 (counts from FASTD1's ids, no block syncs before build_order) could save
  ~0.5 us; EDISP-style role moves already lost on the H200 (lab77).
- LEAN8 (tools/patch_lean8.py, -DLEAN8: bs <= 8 build, warp 0 fills S.eid / counts from its own ids and goes to its
  schedule past three block barriers; warps 1-11 meet on named barrier 6): local stamps unchanged (w0 schedule in 1.76
  us, build_order 1.0 us, routed 3.1, U0 5.5-5.95). The eTMA -> schedule gap is code fetched behind the first weight
  bytes, not the barriers. Dead. (Every start-up step after the first TMA pays ~0.3-0.5 us per cold code region.)
- No-FASTD1 control (same stamps, local d1x3): eTMA 1.82 (build_order's early path), warp 0 schedule 1.12 -> 2.75 (0.45
  us faster: its code is fetched before any weight bytes queue), routed 2.78, consumer loop 2.98, unit 0 barrier 4.19
  (waiting for data), data0 4.54, U0 6.08 vs 5.70 with FASTD1. The early TMA costs the schedule ~0.45 us of FIFO-queued
  code fetches but buys ~0.8 us of data: FASTD1 stays. Remaining start-up lever: a much smaller bs <= 8 build_order (480
  SASS instructions, 7.5 KB, ~1 us on warp 0's critical path): est. -0.5..-0.7 us U0.
- SASS map of the a8 build (tools/sassfunc.py): 4768 instructions = 74 KB; kernel body 11.0 KB, build_order 7.5, helper
  5.6, dequant_p 5.3, producer 4.8, load_b 4.4, has_sent 4.4, combine 4.3, build_pairs7 2.7, loader 2.5.
- PGATE (tools/patch_pgate.py, -DPGATE=k: the producer's first regular TMA waits until consumer warp 0 reaches its first
  descriptor (1) / first B issue (2) / first MMA loop end (3), so the first unit's cold code is fetched over an empty
  response queue; slots 0/1 already in flight via FASTD1/STAG2): lab158 local H100 d1x2 28.4 -> 29.6 / 29.4 / 30.2, d1
  37.2 -> 38.6 / 38.7 / 39.5, J8 82.3 -> 83.1..84.3; grid-80 emulation d1x2 32.4 -> 33.2 / 33.4 / 34.4, e16x1 165.5 ->
  167.1..171.1. Every gate point is worse on both: a DRAM gap at the start costs more than the consumers' cold code.
  Dead (consistent with WGATE / WGATE1). Start-up ordering is at its optimum.
- lab159 (local H100): PBST + PBST_W2 (producer stages a static W2 run's rows into a 2-row BSTAGE buffer before the
  run's first weight TMA; ready1 from the helper): ph1 FIRST 3.25 -> 2.51 us (B 1.89 -> 0.97), ph1 SWITCH B 1.51 ->
  1.27, but ph1 same items 1.19 -> 1.30 and ph0 switches 2.37 -> 2.52: totals d1x2 28.4 -> 30.2 (+6%), d1 37.4 -> 39.3,
  J8 82.1 -> 84.1, v1 91.2 -> 93.2, e16x1 155.6 -> 157.1. Same signature as STG2 (helper staging): the cost is in the
  BSTAGE path itself (buffer / per-item checks / L1 carveout), not the helper's polling. B staging dead in every form;
  the phase-1 B cost (~2-4 us/CTA) stays.
- BDB (tools/patch_bdb.py: producer writes the next W2 run's key into Desc.boff; consumer prefetches that run's rows
  into a second register set bq2 while the current unit computes; phase 0's tail hints the first phase-1 run): lab160
  local: ph1 FIRST 3.17 -> 1.84 us (B 1.65 -> 0.57), SWITCH 2.89 -> 1.99, but steady items slower (ph0 same 1.48 ->
  1.54, ph1 same 1.22 -> 1.36): d1x2 28.6 -> 31.5, d1 +5.6%, J8 +1.7%. First version inlined load_b twice (+1080 SASS
  instr); single call site: +336 instr, max reg 120 -> 183, no spills, still d1x2 +11%, J8 +2.7%: the 64 live extra
  registers slow stage_mma. Dead.
- BPIPE (tools/patch_bpipe.py: the next run's rows loaded INTO bq after each granule of the previous unit -- no extra
  registers; producer hints + S.p0last for the handoff; verify after the MMAs, redo on stale): hybcheck 96/96. lab161
  local: ph1 FIRST B 1.89 -> 0.03, SWITCH B 1.41 -> 0.48, but the items barely move (3.26 -> 3.18, 2.86 -> 2.70): the
  loads issued 3/4 of a unit ahead still sit behind the SM's ~72 KB of in-flight weights (2-3 us), so the wait moves
  into the first MMAs; +1176 SASS instr (5944): d1x2 +13%, d1 +7.7%, J8 +2.9%. Dead. => A B load needs >= 2-3 units of
  lead behind the weight FIFO; holding the data that long costs the steady loop (registers, smem/L1, code). The phase-1
  B cost (~1 us per W2 run start) is structural in this design.
- Hybrid threshold re-check (tools/judge_local.py --grid 80, 40 reps, fresh routings): bs16 ours 121.7 vs external 127.1
  us (+6.4%: keep ours); bs32 ours 177.5 vs external 172.0 / 171.0 (-0.5..-0.7%, inside noise; at most ~0.1% geo).
  _HYB_THRESH stays 32.
- External W-path start-up, current FWARM build (sub_xlab45/47 DBG + DBG2 stamps, local H100, bs256 s20059, min/med/max
  us): routed 3.3 | gather entry 3.8 | first batch loaded 4.6/5.1/5.9 | gather stores + CTA sync 4.6/7.2/8.7 | releases
  5.4/8.4/10.2 | first weight TMA 6.9/8.7/10.5 | first x TMA 7.7/10.5/13.1 (waits for xready: every CTA's gathered rows
  of the job -> the slowest gatherer) | first consumer stage 8.7/12.5/14.1. Phase A done 155/171/195, phase B done
  236/256/271 (H100: the H200-tuned tables leave a 35-us B-end spread here).
- XPF0 (tools/patch_xpf0.py: x into L2 by every CTA right at kernel start): +0.12% total; the gather is not faster (x in
  L2: 3.3 vs 3.6 us) and the routing starts ~0.5 us later (the prefetches queue ahead of the ids). The gather's ~2 us
  between its loads landing and the CTA sync is not DRAM; likely cold code + the 16-warp sync. Dead.
- W-path middle budget (bs256, per SMSP at 1.81 GHz): decode ~20 cycles x 9.3K warp-words = ~103 us; RS-wgmma floor 20
  cycles/warp-word on the ~56% of bytes with N > 8 = ~58 us; N8 mma.sync ~8 cycles on 44% = ~18 us. Serialized: ~179 us
  vs the measured middle ~182 us (DRAM 152): the W stages are decode + MMA bound, not boundary bound (as XNOREL showed).
  SS wgmma (decoded bf16 A in smem: 256 KB smem traffic per 36 KB stage > the 1880-cycle budget) and FP8 A tiles (needs
  FP8 activations) are out. => On W shapes only the start (~10 us) and end (~15 us) are addressable: worth ~3.6% geo if
  both reached ~3 us. Next: dynamic phase-B tail + token-ready final; start chain (gather ~3.4 us for ~3 rows/CTA,
  release ~1.2, slowest-gatherer dependency).
- GATH2 (debug: the W path's x gather run twice in a row, stamps on the second: warm code, x already in L2), local bs256
  s20059: second pass entry -> loaded 1.0 us, -> stores + CTA sync 1.6 us, -> GPU-scope releases 1.8 us (4.7 us median,
  same as the cold first pass). The gather chain is latency-bound (L2 round trips under 132 SMs' simultaneous traffic +
  store-visibility for the release), not cold code or DRAM. Cutting it needs a different dependency structure (CTA-local
  x slices before the weights, or no cross-CTA release), not prefetches.

## Part 24 (Nov 1, 00:00- UTC): D1K (dedicated bs-1 kernel)
- Judge-like routings (300 seeds): distinct local experts d1 2.58, d16 12.0, d32 16.0, v1 8.41, v16 22.6, v32 24.7.
  "Perfect" kernel (DRAM 4.67 TB/s + 3.5 us fixed) ~3.05 geomean; we are ~80%. Our per-shape log gap vs perfect: v32
  0.307, d32 0.244, v16 0.231, d1 0.216, v1 0.191, d16 0.163.
- lab156 (H200): FASTD32 (f32) worse than a32 everywhere (J16 +2.7%, J32 +1.2%, d16 +3.4%, d32 +2.1%): dead.
- xlab43 (H200): EARLYW 1 / 2 +0.38 / +0.40%, WGSNX=2 +5.1%: dead.
- D1K (dev/d1k.py, dev/d1k_test.py): a dedicated bs-1 kernel. Static per-CTA shares of every expert (W13 m-tiles b + G n
  of the expert-major list, then W2 m-tiles likewise), x[0] B fragments loaded at entry, phase-1 B (inter row, 8 KB per
  expert) prefetched by an aux warp into shared memory once the CTA's own share of that expert's W13 is done,
  last-arriver cross-warp reduction + epilogue, combine on CTA G-1. Correct first try (60/60 + graph checks). Local H100
  vs v180f on identical inputs: E=2 25.15 vs 22.27 us, E=3 33.57 vs 31.36, E=4 42.98 vs 39.79: D1K streams FASTER per
  expert (+8.42 vs +9.09 us per extra expert, = the H100's DRAM rate) but its fixed part is ~4 us larger. Trace (E=2):
  per-CTA phase-0 time 9.1-15.4 us for the same 7-8 units (SM bandwidth classes; corr(data0, end) ~0): the static
  split's phase-0 end spread is 6 us and e_last's inter completes with the slowest CTA; then every CTA waits for its B;
  combine ends 2.2 us after the last epilogue. Needs dynamic balancing (a claimed unit queue).
- D1K v2 (dev/d1k.py): dynamic unit queue (units b, b + G static, then claims q = 2G + atomicAdd; expert-major W13 then
  W2; end zone = last 2G units claimed just in time with 1 stage in flight), phase-1 B per (expert, K half) triggered by
  the CTA's started-unit position (or a blocked consumer), dedicated reducer warp (the last-arriver reduction made one
  consumer warp pace every unit: grid-80 emulation 0.83-0.87 of base -> 0.95-0.99 with the reducer), distributed combine
  (warp 0 of CTA c finalizes features 32c..32c+31 from z values + per-W2-m-tile sums of squares (ssp, written by the
  reducer; sentinel-polled), no single-CTA tail), aux-warp dry run of the combine routine (by-value args: a reference to
  Params costs a 160-B stack frame), post-norm w kept as bf16 in shared memory (exact), NSLOT 4, PERM 37 (m-tile order
  within each K half). Bugs found: aux-warp deadlock (poll trigger waited for a completed unit while the consumers were
  blocked on that B), an un-batched postw load loop in the aux warp (32 serial round trips) delayed B. Same-process A/B
  vs v180f (240 reps, judge-like routings): native H100 E=2 0.984, E=3 0.989, E=4 0.992; grid-80 emulation 1.022 / 0.984
  / 0.979 (MAXE=5 builds, smaller shared memory, read 1.054 / 1.007 / 0.999). D1K starts ~1.3 us earlier (data0 3.1 vs
  4.35) and its fixed part is ~3 us lower under emulation, but its per-unit cost is ~10% higher there (profile: wait
  ~270 + pre-MMA ~270 + MMA ~1390 + post ~140 cycles per unit; DEPTH 3, NCLAIM 2-3, 4 reducer warps: no change). Parked
  at parity; sub_lab162 (tools/mkd1lab.py: D1K + paired H200 A/B in prepare) for the 16:00 wave decides.
- D1K per-unit gap hunt (grid-80 emulation, synthetic bs-1 routings with E = 4 / 6 / 8 local experts, same-process vs
  v180f): D1K 0.955-0.966 at every E (per-expert slope 10.3 vs 9.7-9.75 us; native H100 parity 0.996-1.005, D1K's slope
  9.22 vs 9.40). NOT the cause: claim depth (NCLAIM 1-3), in-flight depth (DEPTH 3), ring depth (NSLOT 3/4), static vs
  dynamic schedule, unit order (PERM 37 / in order / contiguous per-CTA runs: contiguous is worse, 0.94), 4 reducer
  warps (one per SMSP), suspended consumer waits (D1_CSUSP), slower aux polling (400 ns), shared-memory footprint (8 / 4
  / ring-of-3 B buffers: within noise), the inner loop (SASS identical: 12.97 vs 12.94 instr / HMMA, same mix).
  Unexplained; the emulation is a proxy, the H200 lab decides. Final D1K: B buffers as a ring of 3 (flow control: a
  buffer is reused once every consumer warp's latest switch is past its expert or it copied it), correct for E = 1..8
  (checks incl. synthetic E = 5-8, watchdog builds), hybcheck 96/96 (sub_lab162.py, sub_v190.py).
- MPASS cost probe (scratch/mpass_probe.py, bs 32, 16 experts, one hot expert, same bytes; raw graph us): native 16x2
  152.9 | h8 154.7 | h12 158.2 | h16 158.6 | h24 163.0; grid-80 emulation 162.4 | 162.6 | 172.4 | 172.0 | 181.5: under
  H200-like (compute-bound) conditions each extra pass costs a full pass of compute (~9.7 us at grid 80).
- A16R re-built (tools/patch_a16r.py -> sub_v192.py; I missed that v140 already was A16R and lost on the H200 for code
  size): SASS of the a32 build 8.7K -> 12.3K lines (two inlined load_b copies + the 16-column loop); same-process
  grid-80 A/B vs v180f (scratch/ab_diag.py): 16x2 +4.2%, 8x1 (bs 16) +5.3% with NO A16 unit, h12 +9.1%, h20 +10% (the
  static split also puts all A16 units on a few CTAs). Dead again: any second A-loop copy costs every A shape ~4-5% on
  the H200 through the instruction footprint. Lesson re-learned: grep RESEARCH.md (A16R, v140) first.
- Emulated judge (grid 80, 60 reps) external vs ours: bs16 +6.36% (external slower), bs32 -0.63%. lab162 / lab163 (H200,
  16:00) measure bs32 / bs16 on the external kernel directly.
- External W-path start at small bs (scratch/sub_xlab47s.py, DBG2 stamps, local): bs 32 routed 1.8-2.0, gather released
  4.4-4.6, w-tma0 4.9, x-tma0 5.4, first consumer stage 10.0-10.5 us (!): the weight producer has the whole ring (5 x 36
  KB) in flight before the CTA's first x tile, which then lands behind ~180 KB (~5 us at H100 rates).
- XFIRST (tools/patch_xfirst.py -> sub_v193.py, -DOKC_XFIRST=k [+ OKC_XFIRSTNS cap]): the weight producer issues k
  stages, then waits (smem flag) for the x producer's first x tile. First consumer stage (local medians): bs 32 10.1 ->
  7.3 us, bs 64 9.7 -> 7.9, bs 128 10.8 -> 8.5, bs 256 12.2 -> 11.0; but the max start of a few CTAs gets later (their x
  waits for a slow gatherer, now holding their weights too) and totals move little: native -0.31% (bs 32 -0.2..-2 us),
  grid-80 emulation -0.20%; caps of 1 / 2 us no better. sub_xlab49 (H200) decides.
- 16:00 UTC wave (Nov 1) prepared: sub_lab162 (d1 -> D1K + paired D1K/base table; bs 17-32 -> external), sub_lab163 (bs
  >= 9 -> external: d16, d32 on the H200), sub_xlab49 (XFIRST 1 / 2 on bs 32-384). All hybcheck 96/96.
- H200 per-shape times of v180f (scored 7d50ee0b): d1 23.7, d16 89.7, d32 128.1, v1 66.0, v16 177.0, v32 208.1 us vs
  DRAM floors (mean experts x 6.06 us) 15.6 / 72.7 / 97 / 51 / 138 / 150: excess 8 / 17 / 31 / 15 / 39 / 58 us. Tokens
  per local expert (200 judge-like routings): bs128 N8 74% / N16 16% / N24 4% / rest 6% (one all-token expert in ~1% of
  routings); bs256 N8 52% / N16 24% / N24 10% / N32 4% / rest 10%.
- TRF (tools/patch_trf.py -> sub_v194.py, -DOKC_TRF=1): token-ready final for the W path: no grid barrier; phase-B
  warpgroup epilogues count doneB[job] (whole units deferred like phase A's doneAs release, split units by their
  finisher), CTAs done with phase B count out on ctr[6] (the last zeroes the A/B flags), then finish their tokens when
  the token's jobs reach 64 (warp-0 acquire polls), exit counter ctr[7] (last zeroes doneB, bumps gen). hybcheck 96/96.
  Local judge: bs128 +0.77%, bs256 +0.39%; grid-80 +0.40 / +1.04%; local xlab50l (grid 80, 9 seeds) +1.36%. Stamps (grid
  80, bs256 s20059): base B done 270.6/279.3/285.4, barrier 286.0, final 290.0/292.6/296.7; TRF B done 269.8/282.6/290.8
  (+3.3 median: the per-unit phase-B releases), final 287.0/296.7/304.1 -- the median CTA still finishes ~13 us after
  its own phase B: phase B's split units are finished at the END of the CTA holding stage 0 (designated finisher), so
  nearly every job completes only when some CTA's whole range does, and most tokens wait for late jobs anyway. Dead with
  stream-K phase B (would need progressive job completion + releases off the consumers' path).
- XS (tools/patch_xs.py -> sub_v195.py, -DOKC_XS=1): XFAST done "right": the consumers issue the loads of their first nb
  <= 3 stages' x tiles (local, straight into x ring slots, <= 32 KB) together with their gather share BEFORE the weight
  producer is released (named barrier 10), store both, arrive on the local tiles' full barriers, and hand the xready
  release to the x producer (barrier 11): stage 0 never waits for other CTAs' gathers. First version STACK 32 (lambdas +
  64-bit store pointers at the 96-register cap); reworked to STACK 0. hybcheck 96/96. Local judge bs128 +0.07%, bs256
  +0.92%; grid 80 +0.97 / +0.82%; xlab51l (grid 80) +0.90%. Stamps (grid 80, bs256 s20059): the start-up stores land at
  8.4/12.8/13.8 us (base gather stored 4.9/8.2/9.0): the extra local loads (+16 LDG.32 per thread) make the whole
  start-up batch take ~9 us instead of ~4.6; w-tma0 8.2 (base 9.5), cons-st0 13.1 (base 11.8). The start-up chain is
  load-issue / latency bound; more loads at once make it slower. Dead (as XFAST).
- EPIPRE (tools/patch_epipre.py): a whole unit's epilogue constants (gsA / gsB x (1 + normw)) loaded at its segment
  start instead of at its end (they would wait behind the in-flight weight bytes): xlab51l grid 80 +0.07% (noise). The
  epilogue's ~0.5 us is not those loads. Dead.
- EPISS (tools/patch_episs.py -> sub_v198.py): the WGS phase-B epilogue adds each route's sum of squares (3 shuffles +
  one red.add per warp-token, as the non-WGS builds), the final is ONE pass (active routes 4 at a time, ss + weight + y
  slice loaded together). hybcheck 96/96, STACK 0. Local judge bs128 +0.84, bs256 +1.57%; grid 80 +0.82 / +0.11%. Stamps
  (grid 80, 3.2 tokens/CTA): barrier -> final median 6.7 -> 5.6 us, max 10.8 -> 8.7 at bs256 s20059: one round trip per
  token still costs ~1.7 us right after the barrier; the end is not the final's pass structure (as FIN2 / FINC / FIN1R
  found). Dead locally.
- sub_xlab53.py (H200 lab for the 16:00 wave, replaces sub_xlab49): sub_v199z = v180f + XFIRST + XS + TRF + EPISS
  patches (all default off; kernel_fn identical to v180f), variants xf1, xs, trf, episs, xfess (XFIRST + EPISS), seeds
  bs32 x3, 64, 128 x3, 256 x3, 192, 384. Local native run: xf1 +0.21, xs +0.69, trf +0.46, episs +1.03, xfess +1.21%.
  Purpose: the H100 proxy prices GPU-scope releases ~10x the H200 (11 vs 0.9 us under the stream); TRF / XS move fences
  and loads around the start and end, so the H200 may rank them differently.
- PBP (tools/patch_pbp.py -> sub_v200.py, -DOKC_PBP=1, OKC_PBPF=51/256): dynamic phase-B tail for the W path. H200
  xlab20: phase B ends with a median -> max spread of 9-13 us at bs 192-384 (min -> max 14-25 us; phase-B end does not
  correlate with phase-B stage sums: it is phase-A lateness + dependency waits), and the grid barrier waits for the
  slowest CTA. Static stream-K covers phase B's cost up to the unit boundary at 80%; the remaining whole units are
  4-stage chunks claimed at run time: the weight producer claims (atomicAdd ctr[1]) when it needs the chunk's first
  weight slot and posts the id to a 16-entry smem queue (release.cta, -1 = empty); the x producer and the consumers
  follow the queue (the consumers inside wgs_phase<true>'s loop: chunks are encoded as stage ranges, slot -2, so no
  extra stage-loop copies); a pooled chunk goes through the whole-unit epilogue with red.add instead of stores into ybuf
  (no fixup slot / finisher); ybuf is zero at every launch start because the final pass clears each route row after
  reading it (each row is read by exactly one CTA). First version STACK 104 (separate pooled epilogue + a restructured
  loop); the minimal version is STACK 0. hybcheck 96/96. PBP local judge (60 reps, fresh routings): native H100 bs128
  -1.56%, bs256 -1.29% (first gain of the day; the H100's B-end spread is 30-35 us with the H200-tuned cost tables);
  grid-80 emulation +0.78 / +0.34% (spread ~17 us there). H200 lab sub_xlab54.py (pbp10 / pbp20 / pbp30, seeds bs64, 128
  x3, 256 x3, 192, 384, 33, 48) decides.
- PBA (tools/patch_pba.py, applied on a PBP-patched file -> sub_v201.py, -DOKC_PBA=1, OKC_PBAF=26/256): the same for
  phase A (H200: phase-A end spread 18-27 us min -> max, corr(end, stage sum) 0.96-0.98). Pooled phase-A chunks are
  stream-K shares with their own fixup slots (grid + 1 + pooled unit; WGS_SLOTS 160 -> 320 in CUDA and the Python
  scratch size), finished by the existing split path (red.add partials, deferred atom.acq_rel count, last arriver:
  SwiGLU + doneAs release). One queue (and one running index per reader) serves both pools. STACK 0.
- xlab55l (local, grid 80, stamps): PBP balances phase B as designed: bs256 s20059 B done min/med/max 271.1/280.3/ 287.0
  -> 281.6/284.2/286.0 (spread 16 -> 4.4 us), s31004 271.9/286.0/294.7 -> 285.7/287.7/289.8 (barrier -4.6 us). Costs:
  (1) pooled 4-stage chunks add ~2-4 us of work per CTA (B-done medians later); (2) clearing every read row in the final
  made barrier -> final(max) +2..+3 us (5 MB of zero stores at the very end). Totals: pbp +0.64% (grid 80); native judge
  v180f/PBP/PBP+PBA: -1.42 / -1.53% (PBP), +0.32 / +0.39% (PBP+PBA). PBA is dead: A done 178.2/189.2/199.7 ->
  197.4/200.4/205.1 (spread 21 -> 8 us but +11 us median): its pooled phase-A shares stall on the
  non-designated-finisher atom.acq_rel round trip of every flush (+3.4% grid 80).
- PBP v2 (patch_pbp.py now): the pooled ybuf slices are zeroed at launch START instead of in the final: the x producer's
  32 lanes zero this CTA's 1/G share right after the stage ranges, then count the CTA into ctr[2] (release); before its
  phase-B tiles the x producer acquires ctr[2] == grid and arrives on S.pzbar; the consumers wait on it (once; later
  waits return at once) before their pooled red.adds. OKC_PBPQ = chunks per pooled unit (4 / 2 / 1 = 4 / 8 / 16 stages).
  hybcheck 96/96 (v2 Q4, Q2). patch_pba.py targets the v1 text (PBA dead anyway). H200 lab sub_xlab54.py rebuilt on v2:
  pbp10, pbp20, pbp30 (Q4), pbp20q2, pbp10q2.
- PBP zeroing variants (local native judge, 60 reps, A/B time change bs128 / bs256 vs v180f in the same run; base itself
  moves +-1% between runs): v1 (final clears every row it read) -1.42 / -1.53 and -1.56 / -1.29; v2 (x producer zeroes
  at start-up, acquires ctr[2] at its phase-B start) -0.52 / -0.22 (grid 80: +1.32 / +0.69); v2b (acquire by an idle
  weight-producer lane) -0.80 / -0.58 (Q2 -0.29 / -0.50); v2c (zeroing too by weight-producer lanes 1..31 after the
  gather join) -0.07 / -0.60 (Q2 +0.05 / -0.68). OKC_PBPZF=1 now selects the v1 clearing in the same patch; v1 vs v2c
  head-to-head pending. The start-up chain is sensitive to any extra memory traffic (XS lesson).
- PBP head-to-head (local native, 100 reps, same run): v1 clearing (OKC_PBPZF=1) -1.29 / -1.65% vs v2c start-up zeroing
  -0.11 / -0.45%: v1 wins (3rd consistent v1 run). Useg (grid 80, sub_xlab57l): the extra phase-B cost under PBP
  includes the designated finisher's flush of the CTA's last static split unit, now inside its first pooled chunk
  mid-stream (phase-B flush p90 0.9 -> 3.5-4.5 us). Deferring it past the pooled chunks (OKC_PBPDF=1) LOSES natively
  (+0.02 / -0.41% vs -1.21 / -1.39% for the same build without): a delay mid-pool is absorbed (that CTA claims fewer
  chunks), a delay at the end is not. Default PBPDF 0. Candidate sub_v203.py = v180f + PBP v1 (20%, 4-stage chunks);
  H200 lab sub_xlab54.py: zf20, zf10, zf30, zf20q2, zf20df, pbp20 (v2c), dbg, zfdbg.
- PBP x FWARM (local native, 100 reps): FWARM 64 -1.54 / -1.44%, FWARM off -0.98 / -0.92%, FWARM 120 -1.55 / -1.65%: the
  dry final pass still pays with PBP. Grid-80 emulation of PBP v1: +0.98 / +0.31% (with deferral +1.72 / +1.00%) -- the
  emulator's phase-B spread (~16 us min-max) is H200-like, so the H200 lab decides.
- sub_xlab54 local run (native H100, 11 seeds incl. bs33/48/64/192/384): zf20 -1.67%, zf10 -1.30, zf30 -2.61, zf20q2
  -2.30, zf20df -0.95, pbp20 (v2c) -0.28%. Lab rebuilt for the H200 toward bigger pools / 8-stage chunks: zf20, zf30,
  zf20q2, zf30q2, zf40q2, zf30q1, dbg, zfdbg (zf30q2 stamps; dbg seeds restricted to bs128/256 for the 16 KB log).
- sub_xlab54 under grid-80 emulation: every PBP variant LOSES (zf20 +1.10, zf30 +1.21, zf20q2 +0.58, zf30q2 +0.97,
  zf40q2 +1.33, zf30q1 +2.75%). zf30q2 stamps (bs256): B done 269.3/279.6/285.4 -> 278.0/284.2/285.4 (s20059),
  274.7/284.7/291.1 -> 282.9/287.2/290.6, 270.8/283.6/291.1 -> 285.2/288.5/292.9: the pool lifts the median but not the
  max, which phase-A lateness + phase-B dependency waits set; the final is later. Natively the H100 gains (-1.5..-2%)
  come from its own phase-B stage-time mismatch with the H200-tuned cost tables. Expect PBP neutral or negative on the
  H200 (lab decides). Bulk-TMA clearing (OKC_PBPZB=1) vs thread clearing natively: -1.39 / -2.02 vs -1.50 / -1.90
  (neutral). Lab rebuilt: zf20, zf30, zf20q2, zf30q2, zf30q2zb, zf40q2, dbg, zfdbg.
- D1_EARLY (dev/d1k.py: each consumer warp copies its piece of the stage into registers right after the full wait and
  releases the slot before the B switch and the math; with D1_DEPTH 3 / 4 more stages in flight): grid-80 same-process
  A/B vs v180f, ratio base/d1k by experts: plain D1K E=2 1.005, E=3 0.962, E=4 0.962; EARLY+DEPTH3 0.962 / 0.938 /
  0.937; EARLY+DEPTH4 0.965 / 0.928 / 0.925. Worse: more weight bytes in flight do not help even with B prefetched (same
  verdict as AEARLY on the H200). Dead.
- EPISS2 (patch_episs.py, -DOKC_EPISS2=1 with EPISS): the EPISS final takes a CTA's two tokens together, their (token,
  route) pairs 4 at a time with all loads in one batch (one L2 round trip for both tokens in the common case). STACK 0;
  in sub_xlab53 as episs2 / xfess2. PBP and EPISS are INCOMPATIBLE: pooled chunks red.add partial y, so an epilogue-side
  sum of squares is wrong for pooled units (the final would have to form them itself).
- sub_xlab54 final local run (native H100, 11 seeds): zf20 -1.42, zf30 -2.21, zf20q2 -1.90, zf30q2 -2.10, zf30q2zb
  -2.26, zf40q2 -1.54% (useg / zfuseg stamp builds +0.96 / -1.01%). Output 15.9 KB -> per-seed in-loop prints removed
  (sums + totals reprinted at the end). Ready for 16:00 with sub_lab162, sub_lab163, sub_xlab53.
- KEY (grid 80, sub_xlab54 with 32-segment stamps; the 16-segment buffer had truncated late phase-B segments and
  produced a spurious negative A->B correlation): the W path's phase-B end is INHERITED from the phase-A end: corr(B
  end, A end) 0.89 (bs256 s31004) / 0.96 (bs128 s20221); per-CTA phase-B durations are nearly uniform (84-105 / 71-84
  us); the latest phase-B CTAs are the latest phase-A CTAs. Phase A ends with a 28 us min->max spread (bs256: min 187.4
  med 196.2 max 215.1; corr(A end, stage sum) 0.98). PBP balances phase B (spread 8 us) but adds ~10 us of phase-B work
  per CTA (B duration median 90.5 -> 100.7: pooled-chunk flush p90 4.6 us, gaps) and cannot move the end set by phase A.
  => The W-path lever is phase-A balance: a phase-A pool of WHOLE units (no fixups) would cut the phase-A max toward
  median + half a unit.
- PBAW (tools/patch_pbaw.py on a PBP-patched file -> sub_v207.py, -DOKC_PBAW=1, OKC_PBAWF /256): dynamic phase-A tail of
  WHOLE units through PBP's queue (static phase-A ranges stop at a unit boundary; pooled units are ordinary whole units:
  normal epilogue, deferred doneAs release; no fixups). hybcheck 96/96, STACK 0. Grid-80 lab (sub_xlab58l): pbaw10
  +1.26, pbaw20 +1.40, pbaw30 +1.98% (all lose). Stamps bs256 s31004: phase-A end min/med/max 185.7/196.4/ 216.4 ->
  193.1/202.1/209.2 (spread 30 -> 16 us, mean ~+3 us), but phase-B end max only 305.2 -> 304.1: once phase A is tighter,
  phase B's own +-10 us duration spread (82-101 us) sets the end, and 16-stage unit granularity (~17 us) is as coarse as
  the imbalance. Both phases would need fine-grained balance at low overhead. In sub_xlab54 too (pbaw10, pbaw20,
  pbawuseg) in case the H200 sides with the native H100 as for PBP.
- Robustness: v180f on weights with nvfp4 wide_scales (block scales log-uniform 2^-6..448), bs 1..256, normal and
  skewed: 36/36 pass (scratch/widecheck.py). Those scales stay in the PRMT-exact range (0x08..0x7E), so the external WGS
  build is still used. tools/wavesum.py prints the per-shape judge results and key lab lines for given status tags.
- WGSA1 alone (phase-A N8 stage cost; table N16/N8 1.21 vs measured ~1.08), grid-80 lab sub_xlab59l: a118 -0.10% (bs256
  -0.1..-1.3, bs128 +0.2..+0.6, bs64 +0.9), a124 +1.34%, a130 +2.96%. a124 stamps bs256 s31004: phase-A end
  194.8/201.6/211.5 (spread 26 -> 17 us) and phase-B end max -1.1 us, but bs <= 128 (more N8 jobs) over-correct: the
  shipped table is a cross-batch-size optimum; per-bs tables would be needed (tuning, not structure). Parked.
- Candidates ready (hybcheck 96/96 each): sub_v203 (PBP zf20), sub_v204t (PBP zf30q2), sub_v208 (PBP zf30q2 + D1K bs1),
  sub_v198b (EPISS2), sub_v190 (D1K bs1), sub_v207 (PBAW 20%).
- PBAW + PBP on one shared queue (tools/patch_pbq.py on a PBAW file -> sub_v209.py: PBAW 20% + PBP zf30q2), hybcheck
  96/96; native judge (80 reps): v209 -0.57 / -1.21% vs PBP alone (sub_v204t) -1.31 / -2.10%: PBAW hurts even with PBP.
  Dead. D1K lab regenerated with D1_DEPTH 3 / 4 variants (native: d1k 0.983, dep3 0.979, dep4 0.980 base/x).

## Part 25 (Nov 1, 09:00- UTC): WGSDX (W-path phase A without the start-up gather) -- dead
- Idea: the W path's first consumer stage is ~10-11.5 us after launch because phase A's x tiles come from xA, a packed
  KPERM3-permuted copy every CTA gathers at the start (cold x loads -> stores -> red.release.gpu xready -> acquire poll
  -> TMA behind the weight ring). tools/patch_wgsdx.py (sub_v210 = TMA, sub_v211 = cp.async; hybcheck 96/96, REG 96,
  STACK 0): phase-A W13 copy in NATURAL K order (w[14], scales [warp][load group][g][j][h], one LDS.64 per load group),
  x slot = the fat path's [kb][n8][8][128 B] 128-B-swizzled layout (wg_desc_sw128 + 32 B per k-step; MS1 ldmatrix rows
  at chunk (2j + half) ^ row), filled straight from x rows; no gather / xready; weight producer waits for the x
  producer's first stage (named barrier 12).
- x via 2-D tensor-map TMA (box 64 x 1, 4 per row per stage): bs128 +88%, bs256 +123% (local judge, native): the TMA
  unit's per-request cost (~33 small requests per stage at N8) starves the weight stream. Never issue many small TMAs.
- x via cp.async (one warp instruction per row, lane = 16-B chunk, swizzle by XOR): +17 / +24%; serial S.ent LDS per row
  was the x producer's bottleneck on wide jobs -> token rows cached per lane, shfl-broadcast, 8 rows unrolled: native
  +5.5 / +4.0%, GRID-80 EMULATION +30 / +36%. Neither the consumer proxy fence (WGSDXNF) nor barrier 12 (WGSDXF=0)
  matters. Inherent costs: natural K needs 16 scale-pair conversions (PRMT + IMAD) per stage per lane instead of
  KPERM3's 4 (+24 instr / warp / stage), and the x producer's per-row work lands on a consumer SMSP that paces all four
  warpgroups. KPERM3's hoisting is worth more than the gather costs; the W-path start stays as is.
- MS1X4 (tools/patch_ms1x4.py -> sub_v212.py): the W path's 8-token MS1 loop loads a commit group's two k16 steps' B
  fragments with one ldmatrix.x4 instead of two .x2 (-8 of 278 SASS instructions per warp per stage; the steady MS1
  stage body = 80 LOP3, 64 HMUL2, 32 SHF, 32 IMAD.SHL, 16 LDSM, 16 HMMA + ~38 per-stage). hybcheck 96/96. Local judge
  native bs128 +0.36%, bs256 +2.30% (layout noise); grid 80 -0.18 / -0.29%: neutral. Dead.
- sub_lab164.py (tools/mkd1lab.py --trace): D1K traced on the H200 (per-CTA stamps entry / tma0 / data0 / ph1 / done /
  red / comb + unit-start histogram, and -DD1_PROF per-unit cycles wait / B / mma / post for E = 2 and 3). Local H100
  dry run: E=2 data0 3.26, done 19.97 / 20.93 max, red 21.38, comb 23.10 us; per unit wait ~1100, B ~360 (phase-1 B
  waits for the aux warp's prefetch dominate), mma ~1340, post ~150 cycles.
- D1_P0Z (dev/d1k.py, default off): phase 0's last Z x G units claimed just in time (<= D1_ENDD stages in flight) so the
  last expert's inter completes earlier (local trace: last-expert W13 end spread 13.4-16.0 us, phase-1 B waits at
  16.5-17.8, a ~1 TB/s DRAM dip at the transition). Native d1k/base E=2/3/4: 0.978/0.981/0.966 (default) -> Z=1
  0.957/0.965/0.977, Z=2 0.947/0.957/0.975: WORSE (the shallow in-flight depth opens DRAM dips). Dead.
- MS1MAX (tools/patch_ms2.py -> sub_v213/214/215 = 2/3/4 n-tiles on the MS1 path: mma.sync + ldmatrix.x4 B per two
  n-tiles instead of RS-wgmma for jobs <= 16/24/32 tokens; motivated by the H200 xlab20 stage times N8 1.05 (MS1, =
  DRAM) vs RS-wgmma N16 1.12 / N24 1.18 / N32 1.27 us per 36 KB stage). hybcheck 96/96, REG 96, STACK 0. Native H100
  bs128/256: +0.02/+0.24, +0.30/+0.50, +0.82/+1.96%; GRID 80: +2.16/+2.74, +8.09/+12.70, +13.16/+18.16%. mma.sync's
  tensor rate (~half of wgmma's) makes 2+ HMMAs per decoded word slower than RS-wgmma whatever the decode overlap. Dead.
  (The RS-wgmma stage cost is decode + MMA partly serialized at the 96-register cap; no cheap fix.)
- WGSW2 (tools/patch_wgsw2.py -> sub_v216): two/three RS-wgmma commit groups in flight (wait_group 2/3, A fragments over
  4 sets ci % 4, x slot released one group later), motivated by the N16 stage SASS (ARRIVE, HGMMA, HGMMA+commit,
  DEPBAR.LE gsb0 1 per 2-step group: the warp waits for its previous group before issuing the next, so decode and tensor
  work serialize). Every variant (2-step groups wait 2 for NTT <= 2/3/4; 1-step groups wait 2/3 for NTT <= 4/8) makes
  ptxas emit C7511 "wgmma.mma_async instructions are serialized due to insufficient register resources" and a DEPBAR 0x0
  after EVERY HGMMA in the kernel (896 of them). Not timed. The W stage loop's decode/MMA overlap is capped by the
  96-register budget (18 warps/CTA: 5 on two SMSPs). Structural option for later: a 2-warpgroup WGS (8 consumer + 2
  producer warps -> 168 registers, 128-row units, 18 KB stages, same instructions per SMSP) with 3-4 groups in flight;
  worth up to ~10-15% on bs128/256 if N16-N32 stages reach the DRAM rate. Multi-day; decide after the H200 useg stamps
  (xlab54).
- A-loop warps-per-SMSP bench (scratch/aipc7.py = bench/aipc.py + mode 7, H100, smem-resident, cycles per 36 KB unit): 8
  warps (production) 1518 | 16 warps half-K (NCW16 shape) 1393 (-8.2%) | 8 warps paired units 1490 (-1.9%) | 16 warps x
  PAIRED 16-row m-tiles x 256 K (same 32 words per warp item as production) 1363 (-10.2%). The A loop is not ILP-bound
  (pairing alone ~2%); a 3rd/4th warp per SMSP hides ALU throttle / dispatch stalls. NCW16 alone lost in-kernel (H200
  lab108 0..+1.3%) because each warp item halved its words (per-item overhead per word doubled); NCW16 + paired units
  keeps today's per-item overhead per word. On the H200 (A items 1.12 us = mma 0.97 + 0.15-0.2 overhead vs 1.04 DRAM) a
  ~10% faster loop would make A items ~DRAM-bound: up to ~2% geomean (d1, v1, d16, d32). Candidate structural project (A
  path or D1K first): NCW16 + paired m-tile items (2 ring slots per item, reducer x2).
- NCW16 on the current base (sub_v180f_ncw16.py = v180f with NCW16_A = True; hybcheck 96/96): local judge grid 80 bs1
  -1.05, bs16 -1.26, bs32 -1.05, bs8 +0.06%; native bs1 -1.79, others ~0. Paired lab (sub_lab165, local native): a8 vs
  a8x and a32 vs a32x identical within 0.5%. sub_lab165 (H200): if 4 consumer warps per SMSP pay there, the NCW16 +
  paired-m-tile item design is the next A-path project.
- D1_NCW16 (dev/d1k.py flag: 16 consumer warps x 256 K, B groups JPW = 2 GPW, K half = warp / 8): correct (40/40 + graph
  checks). d1k/base native E=2/3/4 0.976/0.982/0.984 (default 0.978/0.985/0.995); grid 80 1.004/0.969/0.973 (default
  1.000/0.965/0.962): within noise. The bench's 8-10% loop gain from 4 warps per SMSP does not show in-kernel; per-unit
  waits / B / posts dominate. Not sent.
- D1K per-unit profile under grid-80 emulation (D1_PROF, E=2/3, cycles at 1.755 GHz): wait 200-270 | B 270-285 (mostly
  phase-1 switch waits for the aux warp's B buffer) | mma 1365-1430 | post 152-173; DRAM share per unit at grid 80 ~1594
  cycles -> compute-bound by ~17%, the MMA loop alone ~89% of the DRAM time. Tail: last reduction -> combine end ~1.2-2
  us natively (poll round trip + backoff; grid-80 numbers inflated: 48 CTAs run two combine rounds when G = 80). Open
  question for lab164 (H200): does the MMA loop take ~1400 cycles per unit there (as on the H100) or ~1740 (the base A
  path's IT2 'mma 0.97 us' at 1.79 GHz, lab110)? A 23% per-cycle penalty on the H200 would be the largest single A-path
  loss.
- sub_lab166.py: v180f + an untimed prepare-time A-loop microbenchmark on the judge GPU (bench/aipc kernels): 8 warps /
  16 warps half-K / 8 warps paired / 16 warps paired, and the same with a concurrent per-SM TMA DRAM stream (2 x 36 KB
  in flight on a support warp). Local H100: 1518 / 1393 / 1490 / 1363 cycles per 36 KB unit; with the stream 1520 / - /
  1445 / 1378 at 24.4 GB/s per SM (no interference on the H100). Question: is the H200's in-kernel A loop (~1740 cycles,
  lab110 IT2) slower per cycle in isolation, or only under its 35 GB/s/SM stream?
- tools/patch_xfirst.py now also applies on PBP-patched files (fallback anchors; v180f output byte-identical). Ready
  combos (hybcheck 96/96): sub_v217 = v180f + PBP zf30q2 + XFIRST 1; sub_v218 = sub_v217 + D1K (bs 1).
- sub_xlab56.py (mkxlab on sub_v207z: PBP zf30q2 x phase-A N8 cost WGSA1 118 / 124), totals vs base over 9 seeds: native
  H100 zf30q2 -1.17, a118 +0.74, a124 +0.69, zfa118 -1.89, zfa124 -2.95% (a124 balances phase A, PBP phase B: synergy
  natively); GRID 80 zf30q2 +1.36, a118 -0.52 (bs256 -0.3..-1.3, bs384 -1.3, bs128 -0.4..+0.8), a124 +0.65, zfa118
  +1.02, zfa124 +0.80%. Proxies disagree again; xlab56 matters only if xlab54 shows PBP winning on the H200.
- Local 6-shape judge of the staged candidates (60 reps; time change vs v180f, native | grid 80): v217 (PBP zf30q2 +
  XFIRST) bs128 -1.33 / bs256 -1.65 | +1.00 / +0.85; v218 (+ D1K) bs1 +2.65 | +2.39, W as v217; v180f_t16 (bs 17-32 on
  WGS) bs32 +5.79 | -0.68; v180f_ncw16 +0.3..+0.6 | bs16 -0.58, bs32 -0.75, bs8 +0.60 (noise ~1%). No candidate wins
  under both proxies: the H200 labs at 16:00 decide.
- DEPTHF per bucket (a8 build only, DEPTHF=3 or -UDEPTHF; lab46 on the old v114 base had d1 -3.8% / v1 -1.8% without the
  cap on the H200): local H100 lab d1 a8 36.9 | df3 37.5 | uncapped 39.1 us (worse, as known), and a lab variant
  DEADLOCKS on the lab's v1 routing (bs 8; judge-like bs 1-8 x 6 seeds pass): the ring protocol with EARLY2 / EARLYARR
  is not safe at other depths. Dropped (not sent); would need the protocol reviewed first.
- Web check (Nov 1): no public measurement of TMA-write vs ld.shared contention on Hopper (lab166 is new data). The
  ~1.81 GHz under tensor + memory load matches spec sheets' lower low-precision (tensor) clock for H100 SXM (1.83 vs
  1.98 GHz) and a 2026 H100/H200 power-capping study (arXiv 2604.11391: the H200's HBM3e takes more of the board power
  budget, SM clocks throttle harder). Designed behaviour; avoiding HMMA for N = 1 would need ~2x the ALU decode ops.

## Part 26 (Nov 1, 16:00- UTC): H200 wave results, D1K adopted, setmaxnreg for the W path
- H200 results: lab162: D1K median paired ratio base/d1k 1.0269 (E=2 1.041, E=3 1.014, E=4 1.030, E=5 1.031): ADOPTED
  for bs 1. THRESH 16 (bs 17-32 on the external kernel): d32 1.665 (lab162) / 1.686 (lab163) vs ours 1.650-1.668 in the
  same wave (+1.0% avg, noise level). THRESH 8: d16 1.947 vs 2.08-2.12 (-7%): dead. xlab53 (H200, sum of 12 seeds): xf1
  +0.10, xs +1.02, trf +0.95, episs +4.00, episs2 +3.94, xfess2 +4.04%: all dead. xlab54: PBP zf20 +2.00, zf30q2 +2.52,
  zf20q2 +2.26, zf30 +2.70, pbaw10 +2.11, pbaw20 +2.78% (useg stamps alone +2.35%): PBP / PBAW dead on the H200 (the
  grid-80 emulator called it). H200 per-N W stage times (bs256 s31004, segments >= 4 stages): phase A N8 1.03, N16 1.12,
  N24 1.19, N32 1.26, N40 1.34, N64 1.63 us; phase B 0.97 / 1.09 / 1.15 / 1.21 / 1.26 / 1.53. Per-CTA budget: stages
  175.5, wait1 5.2, epi 6.2, flush 9.1, gap 5.7 us. Phase-B first-NTT segments (cold code): stage median 1.26 vs 1.02
  repeat, wait1 p90 1.98 / max 13 us. lab165 (NCW16 paired lab, H200): a8 vs a8x / a32 vs a32x within +-0.7% on every
  shape: NCW16 dead in-kernel. lab166 (A-loop microbench on the H200): 8 warps 1520.6 cycles per 36 KB unit (= H100
  1518), 16 warps half-K 1394, 8 paired 1425, 16 paired 1354; with a 39 GB/s/SM TMA stream 1526 / 1417 / 1380; clock
  1.80 GHz (1.75-1.78 with the stream). The H200 runs the A loop at the H100's cycles per unit: no per-cycle penalty;
  in-kernel overheads (B, post, waits) and the 1.8 GHz tensor+memory clock are the whole story. lab164 (D1K traced,
  H200, E=2): entry 0.10, tma0 0.77, data0 2.72 (med), phase-1 units 11.26, done 15.49 med / 16.51 max, red 16.35 /
  17.18, comb 19.68 / 20.03 us; unit starts 4.1-4.9 TB/s; per unit (prof build) wait ~415, B ~315, mma ~1390, post ~155
  cycles (E=3: wait ~305). D1K units are DRAM-bound on the H200; the tail (last reduction -> combine end ~2.5-2.8 us) is
  L2 round trips (store visibility, poll RTT with 32-128 ns backoff, out store) and the start is the first TMA's ~2 us
  latency.
- Scored: sub_v220 (v180f + lab162's D1K, THRESH 32) 2.4200; sub_v221 (+ THRESH 16) 2.4405 (NEW BEST; d1 3.252, d16
  2.083, d32 1.686, v1 2.313, v16 2.668, v32 2.999). Both inside each other's CI.
- Routing statistics (reference.generate_input, 300 seeds each): bs256 max tokens per local expert p10 47 / med 89 / p90
  224; 71% of routings have an expert above 64 tokens (the external kernel's FT_T: each extra 64-token chunk is another
  job that re-decodes the expert, +1.29 jobs per routing); bs128 36%. DRAM re-reads are mostly caught by L2 (OKC_XL2,
  Oct 31), so the cost is the re-decode on the consumer.
- OKC_SMR (tools/patch_smr.py): the producer warps become a full warpgroup (warps 16-19, two without a role exit) that
  gives registers back (setmaxnreg.dec), the four consumer warpgroups take them (setmaxnreg.inc). FIRST TRY HUNG THE
  GPU: setmaxnreg.inc only takes registers released by setmaxnreg.dec in the same CTA (launch: 96 x 640): 512 x (C - 96)
  <= 128 x (96 - P) -> C = 112 with P <= 32 (C = 120 deadlocks in the inc). At 112 the consumer region uses up to R109
  (was R93), no spills, same DEPBAR pattern; WGSW2 (2 commit groups in flight) compiles without C7511 for NTT <= 3 at
  112 but spills 172/272 B (stack 40) in epilogue / flush code (not the stage loop); NTT <= 4 still C7511. sub_v222
  (v220 + SMR) and sub_v223 (+ WGSW2 NTT <= 3) hybcheck 96/96.
- xlab57 (H200, SMR lab on the v220 base, 13 seeds bs 32-384): smr +0.3% (mixed per seed, neutral), smr104 ~+0.5%,
  smrw2m2 / smrw2m3 / smrg1m2 (2 commit groups in flight at 112 registers) +2..+6% WORSE everywhere; smruseg vs useg
  -0.5..-1.2% (stamps only). Local grid-80: smr -0.45%, smr+w2m3 +1.7 / +2.4%. SMR and deeper wgmma pipelines are dead:
  registers are not what limits the W stage loop.
- bench/wgsrep.py (new): replica of the external WGS consumer stage loop (exact DQ7 decode, KPERM3 scales, RS-wgmma
  m64nNk16 per WG, 4 WGs + 2 idle warps, smem-resident data; PIPE=1 adds the kernel's TMA ring protocol with weight + x
  producer warps and full / empty mbarriers; DRAMW=1 streams the weights from a 2 GB buffer with evict_first). Cycles
  per 36 KB stage (H100, static): N8 1454 (mma.sync MS1 1444), N16 1625, N32 1860, N64 2377; wgmma alone (constant A)
  833 / 833 / 1025 / 2049 (N64 = the 2048-cycle tensor peak; below N32 a ~13-cycle per-instruction floor); decode alone
  (+2 HFMA2 per word to keep it live) 1224 at N16; decode + wgmma with INDEPENDENT operands 2035 ~ their sum: RS-wgmma
  issue and the decode do not overlap. Registers 96 vs 128: 1629 vs 1628; 2 groups in flight 1610; GS=4 1564 at 128 regs
  but 1739 at 96; GS=1 1673. mma.sync for N16 (2 HMMA + ldmatrix per k-step) 1823. Ring protocol (L2-resident data):
  +175 (N16 1804, N8 1650, N32 2035). DRAM-streamed at H200-like per-SM bandwidth (grid 86 on the H100): N8 1866 (=
  in-kernel H200 N8 ~1870), N16 1887, N32 2076, N64 2583; in-kernel H200 stage times exceed these by ~165 (N16), ~250
  (N32), ~370 (N64) cycles: the per-segment deferred flush (a GPU-scope release inside each segment's first stage) once
  stages are compute-bound. XNOREL (racy, H200 xlab8) bounds the release cost at -1.2..-2.0% of W time. Conclusion: the
  W stage loop is at the hardware limits of decode (~13 instr per word) + RS-wgmma issue; no 2-warpgroup / register /
  pipeline-depth restructure can fix N >= 24.
- lab167 (H200, D1K variants, paired vs the A path at bs 1): d1k 1.0006 (lab162 had 1.0269: run-to-run spread of these
  paired labs is ~2-3%), D1_PPOLL (pipelined combine polls, 64 / 160 ns) 0.984 / 0.980 (worse), D1_ENDX=3 0.999,
  D1_ENDD=2 1.000. Mean over every same-day H200 sample: D1K d1 3.241 (5 runs) vs A path 3.200 (7 runs): +1.3%.
- DF_MAXE 8 / 32 (A path round-robin unit order for more experts; grid-80 judge): bs16 -0.10 / -0.17%, bs8 -0.35 /
  -0.10%: neutral. Judge-like expert counts (300 seeds): bs8 med 8 (max/expert med 4, p90 8), bs16 med 12 (med 6, p90
  16), bs32 med 16: byte floors 48.5 / 72.7 / 97.0 us at 4.67 TB/s vs our 63.1 / 90.7 / 122.2. A D1K-style rewrite for
  bs <= 8 (all tokens as the 8 MMA columns, x in registers for all of phase 0) was planned and dropped: D1K itself is
  only ~1% faster than the A path at bs 1 on the H200, so the expected gain at bs 8 is ~1%.
- NOFENCE (tools/patch_nofence.py, the alygg77 notes' "NOFENCE" idea re-implemented on our file: drop the
  fence.acq_rel.gpu before a split unit's read-back; thread 0's GPU-scope acquire of the complete count + the warpgroup
  barrier already order the partials): hybcheck 96/96, freshstress bs32 / bs128 / bs256 300 reps each clean. H200 xlab59
  (12 seeds bs 32-384): -0.46% total, faster on 11 of 12 seeds (bs128 -0.5..-1.1%, bs256 -0.3..-0.7%). sub_v224 = v221 +
  NOFENCE: scored run submitted.
- CTAREL (tools/patch_ctarel.py): unit-end counts once per CTA (bar.sync 11 over the 512 consumer threads, thread 0
  publishes with weight 4). Bit 1 (split shares via one counter per slot) first DEADLOCKED (a warpgroup reset the shared
  counter while another still polled it; fixed with one poller per CTA) and spills 176 / 428 B (stack 32) in the stage
  loop. Bit 0 (whole phase-A units only) compiles clean, passes hybcheck 96/96 and memcheck locally, but the H200 xlab58
  (nofence / ctarel1 / both) CRASHED in prepare with an illegal memory access (not reproduced locally, also not with the
  judge's 17 MB prepare pad); xlab59 (nofence alone) ran clean. CTAREL dropped. Local: nofence -0.34 / -0.44%, ctarel1
  +0.05 / -0.18%.
- xlab60 (H200, CTAREL=1 alone): ran clean this time, total -0.00% (neutral): the per-warpgroup unit-end releases are
  not a cost; only the finisher's full fence (NOFENCE) was. CTAREL dead (and xlab58's crash unexplained).
- Replica ring-protocol decomposition (bench/wgsrep.py, N16, L2-resident TMA): static 1629, PIPE 1803 (+174); no x
  stream (XSTATIC) 1714: the x ring costs ~89 cycles / stage, the weight ring ~85. MERGEF (one full barrier per slot for
  weights + x, count 2): 1772 (-31), N32 2037 -> 2012, DRAM-streamed grid 86 1896 -> 1882.
- MERGEF (tools/patch_mergef.py -> sub_v226 = v224 + MERGEF): hybcheck 96/96, freshstress bs32 / 128 / 256 200 reps each
  clean. Local xlab61: mergef -0.19%, mergef + nofence -0.74%, nofence -0.57%. H200: xlab61.
- GS4MAX (tools/patch_gs4.py: 4-step commit groups for jobs of <= k n-tiles; clean at 96 regs for k <= 3): local xlab62
  mnf -0.70, mnfg1 -0.96, mnfg2 -0.99, mnfg3 -0.74%; but GRID-80 judge (60 reps, vs v221): v224 (NOFENCE) bs32 -0.43
  bs128 -0.77 bs256 -0.36%; v226 (NOFENCE + MERGEF) -0.99 / -1.58 / -1.21%; v227 (v226 + GS4MAX=2) +0.73 / -0.03 /
  +0.14%. GS4MAX dropped (the emulator ranks W-path consumer changes like the H200). Candidate: sub_v226.
- RBN (tools/patch_rbn.py: a split unit's finisher reads back 3 n-tiles per batch instead of 2; 4 spills at 96 regs):
  grid-80 vs v226: bs32 -0.27, bs128 -0.64, bs256 -0.33%. sub_v228 = v226 + RBN 3 (new candidate, checks running).
- tools/patch_xpollc.py (XPOLL cache: the x producer skips re-polling phase-B stages it saw complete) written but not
  timed: XPOLL16 (Oct 31) showed the per-stage poll is not a bottleneck. NOTE: writing it overwrote the old XPOLL16 tool
  (tools/patch_xpoll.py); the patched external file var/ext/ext_alygg77_full0_m_fxp.py still exists.
- BARREL (tools/patch_barrel.py: grid-barrier arrival as one atom.acq_rel.gpu instead of __threadfence + atomicAdd):
  grid-80 vs v228 +0.13 / +0.12 / +0.20% (bs32 / 128 / 256): dead.
- sub_v228 (v221 + NOFENCE + MERGEF + RBN 3): hybcheck 96/96, freshstress bs32 / 128 / 256 200 reps each clean. Grid-80
  vs v221: v226 -0.99 / -1.58 / -1.21%, v228 a further -0.27 / -0.64 / -0.33%. H200 lab xlab63: base / mnf / mnfr3.
- D1_NOWAITC (dev/d1k.py, TIMING ONLY, wrong results: the distributed combine reads its inputs once without waiting)
  bounds the d1 tail: local H100 lab168 d1k 0.984, nowaitc 1.041 vs the A path (E=2 23.97 -> 22.54 us): waiting for the
  global sums of squares costs ~1.4 us locally (H200 red -> comb gap ~2.5 us vs ~1.5 on the H100). sub_lab168.py (d1k /
  nowaitc) for the H200 to measure the reachable tail there.
- D1_IPOLL (dev/d1k.py: incremental combine polls; a lane re-reads only entries still holding the sentinel, all pending
  loads issued before the checks; a first version checked each conditional load before issuing the next = serialized
  round trips, 0.968): correct (80/80), local lab168 ipoll64 0.983 / ipoll256 0.977 vs d1k 0.984 vs nowaitc 1.044. Local
  H100 shows no polling-traffic effect; sub_lab168 (d1k / nowaitc / ipoll64 / ipoll256) waits for the H200.
- ANOWAIT (timing only, scratch/v228_anowait.py: the A path's token-major combine skips its z-row sentinel waits): local
  judge vs v228 bs16 -0.33%, bs8 -1.28%: the A-path combine wait is a small ceiling (not worth attacking); D1K's d1 tail
  bound (nowaitc, -4.4% locally) is the one worth measuring on the H200 (lab168).
- xlab63 (H200, 12 seeds bs 32-384, base = v221's external): mnf (MERGEF + NOFENCE) -0.60% total, faster on all 12 seeds
  (bs32 -0.3 / -1.0 / -0.4, bs128 -0.6 / -0.3 / -0.9, bs256 -0.4 / -0.1 / -0.8, bs384 -1.0%); mnfr3 (+ RBN 3) -0.23%
  (bs128 s31001 +1.4, bs32 +0.1..+0.3% vs base): RBN dropped (grid-80 emulation had it -0.3..-0.6%: the emulator
  misranked a latency-side change). Best = sub_v226 (v221 + NOFENCE + MERGEF).

## Part 27 (Nov 1 23:00 UTC -): where the remaining gap sits, first-principles budget
- Scored v228s (v226 + RBN 3) 2.4075 (d1 3.111 / d16 2.094 / d32 1.665 / v1 2.311 / v16 2.632 / v32 2.951): d1 runs
  identical code to v221 (3.252) -> whole-run noise is +-2-4% per shape; only paired labs rank changes.
- True floors (scratch/floor.py: mean distinct local experts x 28.31 MB at 4.67 TB/s, 200 synthetic routings; the
  judge's SOL uses 0.75 x distinct at 4.8 TB/s): d1 15.7 (2.59 experts), d16 73.4 (12.1), d32 96.0 (15.8), v1 50.2
  (8.3), v16 136.7 (22.6), v32 150.7 us (24.9). v221 vs floor: 1.53 / 1.24 / 1.27 / 1.26 / 1.26 / 1.35x. "Ideal" = floor
  + 2.5 us start + 1.5 us tail gives 2.97 geomean; v221 is at 82% of it (d1 82, d16 85, d32 82, v1 86, v16 82, v32 76%);
  90% on every shape = 2.68.
- W-path middle model (scratch/nmodel2.py / nmodel3.py, H200 in-kernel per-N stage times from xlab53, jobs capped at 64
  tokens): bs32 96.4 vs DRAM 98.6 us (DRAM-bound), bs128 ~141.5 vs 136.7, bs256 ~171.4 vs 150.6 (+21 us of hot-expert
  compute). Jobs up to 128 tokens (no re-decode of >64-token experts) would give bs256 ~165.7 / bs128 ~139.7 (model: v32
  +2.8%, v16 +1.1%), but an N96+ x slot needs 48 KB (3 x slots + 3 weight slots > 227 KB): not a patch. => d32 / v16
  excess (~24 / ~32 us) is start + boundaries + end, not stage compute; v32 adds ~21 us of compute.
- DSMEM bypass hypothesis (bench/dsmem_fifo.py, H100, clusters of 2, cold-DRAM TMA ring on the streaming CTA, probes
  every 2 us): can a quiet cluster peer deliver latency-critical data into a streaming SM faster than the SM's own load?
  NO. Median latency (ns) at 72 / 144 / 216 KB in flight per streamer (half the SMs streaming): own 16-B L2-hit ld 704 /
  1664 / 2816 (all SMs streaming: 1664 / 3392 / 5728); peer st.async push alone (request + 16 B st.async.shared::cluster
  + complete_tx) 1760 / 4704 / 7648; peer ld + st.async 2368 / 6304 / 9920; peer-issued bulk 8 KB global -> streamer
  smem 2496 / 6624 / 10912; own bulk 8 KB 1344 / 2400 / 3552. Data pushed into an SM's shared memory by a peer queues
  behind that SM's in-flight TMA bytes (worse than its own loads): the response FIFO is at the SM's input for every
  source. Helper-SM / cluster designs cannot hide B / x / h loads. Dead.
- lab168 (H200, D1K tail bound; paired base/variant over 240 reps): d1k 1.0137, nowaitc (TIMING ONLY: the combine reads
  its inputs once without waiting) 1.1001, ipoll64 1.0146, ipoll256 1.0064. Waiting for the global sums of squares costs
  1.7-2.1 us per call on the H200 (E=2 19.87 -> 18.06, E=3 26.29 -> 24.46, E=4 32.74 -> 30.66 us) = ~8.5% of d1, but
  incremental polling does not touch it: the cost is the chain last W2 unit -> reducer (lab164: done max -> red max
  0.6-0.8 us) -> z / ssp stores visible -> pollers, not polling traffic. IPOLL dead (v231 = v226 for d1).
- dev/d1k.py new knobs: D1_DEPTH0 (phase-0 W13 units stream DEPTH0 stages deep; phase 1 keeps D1_DEPTH: the phase-1 B
  rows then queue behind a shallower stream), D1_PMAX (the combine's longest poll backoff, default 128 ns). Both correct
  (dev/d1k_test.py 80/80 + graph checks), also NSLOT 5 + DEPTH0 4. sub_lab169.py (tools/mkd1lab.py on sub_v180f): d1k /
  redspin / pmax32 / d0d3 / dep3 / n5d4 / rpd (= redspin + pmax32 + d0d3); local H100 all within noise (0.976-0.987 vs
  d1k 0.981; the H100 is DRAM-bound and cannot rank stream depth). Check 944370ec3b1f49bd.
- Slim external build for bs <= 32 (tools/patch_ftt.py: OKC_FT_T overridable, wgs_phase instantiates only n-tile
  variants <= FT_T / 8 via if-constexpr fallthrough; OKC_WGSNS overridable, barrier indices generic; default builds
  unchanged): SASS per kernel 341 KB (FT_T 64) -> 190 KB (FT_T 32) -> 124 KB (FT_T 16), REG 96, STACK 0.
  scratch/v232_ft32.py (= v226, _X_MID_DEFINES = MAIN + FT_T 32 for M <= 32): scratch/hybcheck_mid.py 184/184 (bs 17-32
  normal + skewed, plus graph replays). Local judge bs32 v232_ft32 vs v226: native +1.06%, grid-80 +1.04% and (160 reps,
  other seeds) +1.16%: the smaller kernel is ~1% SLOWER locally, so the A path's code-size win does not carry over here
  (the hot n-tile bodies are already contiguous). FT_T 32 + WGSNS 4 does not fit in shared memory (invalid argument at
  launch: Smem + 4 x 36 KB + 4 x 16 KB > 227 KB); FT_T 16 needs a larger _X_WGS_XROWS. Parked; worth one H200 variant
  only inside a W lab that runs anyway.
- Scored v226s (v221 + NOFENCE + MERGEF) 2.4300 (CI 2.394-2.466; d1 3.223, d16 2.075, d32 1.669, v1 2.335, v16 2.657,
  v32 2.973). Typical level ~2.42-2.43 (v221's 2.4405 was a high draw).
- Local ceiling probes (sub_xlab64 run natively on the H100, raw graph us): x32 (no final pass) saves 2.6-2.9 us at
  bs32, 2.7-5.8 at bs128, 6.0-7.4 at bs256, 8.4 at bs384; x64 (no phases: routing + gather + barrier + final + launch)
  16-25 us; gather (x64 - x80) 0.2-0.9 us at bs32, 1.4-1.8 at bs128, 2.3-4.4 at bs256. x8 / x24 -1.3 / -1.5% total
  (noisy per seed).
- FINB16 (tools/patch_finb16.py, -DOKC_FINB16=1): phase-B epilogue stores y (already (1 + w) gs-scaled) in BF16, as
  SGLang hands y to its norm; the final pass reads each route's row once (16 B per thread) into registers (first four
  local routes by __fns on the slot mask; rarer ones re-read), squares and weights from registers, route weights loaded
  with the rows. STACK 0 (a first version with all 8 slots in registers spilled 16 B), DEPBAR pattern unchanged, kernel
  341 -> 353 KB; hybcheck 96/96 + mid 184/184; error 2.55e-3 -> 3.23e-3 (worst row 3.9e-3). Local judge vs v226: native
  bs32 +0.04, bs128 -0.44, bs256 -0.03%; grid 80 +1.35 / +0.74 / +0.08% (worse). Half the bytes and one fewer L2 round
  trip per token do not move the end: like FIN2 / FINC / EPISS, the final pass is not bound by its reads. Dead.
- sub_xlab65.py (mkxlab on scratch/v226_ftt.py = v226 + patch_ftt, bs32 seeds added): dbg (start-up + end stamps), useg
  (per-segment budget), ft32 (slim FT_T 32; only its bs32 rows mean anything). Local H100 run
  (profiles/xlab65_local.log): bs32 routed 2.0, gather released 4.6 med, w-tma0 5.1, x-tma0 ~6-9, first consumer stage
  ~10.5 us; phase A done spread 113-134 (21 us), phase B done med -> max +13 us, barrier -> final +0.3..3.6. bs256: A
  done 148-197 (48 us), B done med -> max +24 us. Phase-B segments wait up to 15-25 us for their expert's phase A (wait1
  max) = the end spread's cause; on the H100 the H200-tuned cost tables make it worse. Check c3e1f12dd1d54d69 gives the
  H200 numbers.
- External W path dependency structure (read Nov 2): phase-B stage st of job j waits (x producer, ld_acquire poll) for
  doneAs[j * 16 + st] == 8, i.e. the 2 phase-A units (x 4 warpgroup epilogues) that wrote inter columns 256 st..+255;
  the weight producer issues the same stage order blind, so a segment whose FIRST K-slice comes from a late phase-A CTA
  stalls the consumers (local wait1 max 10-25 us) even when its later K-slices are ready. Idea (not built): phase-B
  stages in readiness order inside a segment (the K sum is order-free) needs both producers to agree on the order
  (weight producer runs 3 stages ahead; its doneAs polls would sit behind its own TMA stream). Waiting for xlab65's H200
  wait1 / end-spread numbers before building it.
- Held-out robustness (scratch/heldout_check.py): v226 passes 32/32 (bs 1-256, normal + skewed) on weight seed 1 and on
  wide block scales (nvfp4.random_weights(wide_scales=True), seed 777) - the organizers rerun on held-out data.
- scratch/aggbw2.py (A path DRAM throughput per bin from item completions, traced build, grid emulation): bs8 / grid 80
  (2-us bins): nothing completes in the first 4 us, ~1.5 TB/s in 4-6 us, then 2.9-3.0 TB/s (the H100 limit) with 3-5
  single-bin dips to 1.6-2.3 (W13 -> W2 transition near 2/3 of the bytes, later phase-1 switches); bs16 / grid 80 (4-us
  bins): same shape, dips 2.2-2.4. Start-up (~4 us to the first unit) and switch dips are the A shapes' losses.
- OOOB (tools/patch_ooob.py, -DOKC_OOOB=1): phase-B stages in readiness order inside each segment (the weight producer
  orders a segment's stages ready-first from a relaxed doneAs snapshot of that segment taken when the PREVIOUS phase-B
  segment started, publishes each slot's stage via slotst / slotseq release.cta; the x producer follows, then acquires
  doneAs as before; consumers unchanged). REG 96, STACK 0, DEPBAR unchanged; hybcheck 96/96 + mid 184/184. Local judge
  vs v226: native +0.30 / -0.34 / +0.37% (bs32 / 128 / 256), grid 80 +0.23 / +1.05 / +0.26% (worse). Most CTAs have only
  1-2 phase-B segments per warpgroup and the FIRST one (the transition, where the stalls are) gets no snapshot; the end
  is set by late phase-A CTAs (see the PBAW note), not by segment-start order. Dead.

## Part 28 (Nov 2, 02:40- UTC): grid-80 W-path bounds, APAIR (dead)
- Grid-80 bound lab (scratch/xlab64g.py on scratch/v226_wceil.py, 12 seeds incl. bs32): x16 (no start-up gather, no
  xready wait) -0.38% total (bs32/128 ~0, bs256/384 -0.3..-4 us): the gather is off the critical path; x32 (no final
  pass) -2.30%: bs32 -2.5..-3.7, bs128 -3.9..-5.3, bs256 -8.7..-9.6, bs384 -10.9 us (80 CTAs: ~3 tokens per CTA at
  bs256; the H200's 132 CTAs see ~2): the final pass is the W path's largest removable fixed cost, worth up to ~1% geo.
- APAIR (tools/patch_apair.py, A path: two consecutive units of one run decoded together, stage_mma2 = two m-tile
  accumulator chains interleaved per k-step, same B fragments; bitwise = v226 on 72 A cases, STACK 0). Grid-80 judge
  bs16 / bs8 vs v226: v236 (acquire test_wait probe of the next slot) +3.50 / +3.36%; v236_apn (probe, never pairs)
  +11.9 / +11.8%; v236_apt (probe + vote only, no paired code) +9.6 / +7.8%; v237 (relaxed probe) +5.2 / +5.6%; v238
  (producer marks pair-first in Desc.boff, no probe) +5.7 / +5.7%. Rolled stage_mma2 spills (bq dynamic index). Every
  added per-unit instruction sequence or second loop body in the consumer costs 5-10%: the A consumer loop is at a
  code-size / layout optimum (cf. the A-only compact build). APAIR dead; do not add code to the A run loop.
- xlab64 (H200, W ceilings on v226's external kernel; raw graph us, sums over 12 seeds): x8 (no epilogue stores /
  partials / flushes / dependency waits) +4.13% (slower: the dependency waits order the phases), x24 +3.48%, x32 (no
  final pass) -2.57%: bs32 -3.7..-4.1 us, bs64 -2.8, bs128 -2.6..-4.9, bs192 -5.4, bs256 -5.1..-6.6, bs384 -6.5; x64 (no
  phases: routing + gather + barrier + final + launch) 15-26 us, x80 (no gather either) 14.4-22.2. The final pass after
  the grid barrier is the W path's biggest removable fixed cost on the H200 (2.6-3.1% of W time).
- PFIN (tools/patch_pfin.py, -DOKC_PFIN=1 in _X_MAIN_DEFINES): phase B publishes per-job completion (every phase-B
  unit-warpgroup epilogue: whole units through the deferred kind-1 flush like phase A's doneAs, split units by the
  finisher after its read-back epilogue: red.release.gpu doneB[job] += 1, 64 = complete); each CTA finalizes its tokens
  (blockIdx.x + i G) BEFORE the grid barrier as soon as its routes' jobs reached 64 (warp 0: lane-parallel job search,
  lane 0 acquire poll), then barrier + flag zeroing (doneB too); the post-barrier final is skipped. STACK 0 (an unroll-1
  route loop had spilled qv[]: STACK 32). hybcheck 96/96. Grid-80 judge vs v226 (bs32 / 128 / 256): v239 (PFIN 1 =
  per-unit releases + pre-barrier final, first build) +1.69 / +1.41 / +1.39%; v240_pf1 (per-unit doneB releases only,
  final after the barrier) +1.23 / +0.84 / +0.79% (the extra phase-B GPU-scope releases alone cost ~1%); v240_pf3
  (releases + pre-barrier final) +1.62 / +1.33 / +1.10%; v240_pf6 (per-CTA publish: smem counts in S.dync, one fence +
  relaxed adds after the CTA's phase B, then pre-barrier final; hybcheck 96/96) +1.50 / +1.17 / +1.04%. With per-CTA
  publishing a job completes only when its last contributing CTA ends phase B (stream-K spreads every job over many
  CTAs), so the finals still bunch at the end, and early finals' L2 reads compete with the late CTAs' streams. PFIN dead
  in every form.
- ncu (okcprof, v226 a8 build, bs8 J8 routing): native H100 the consumers' per-unit full-barrier wait (BRA after
  try_wait, executed once per warp-unit) holds 15.5% of all warp samples (DRAM-bound there); under GRID=80 emulation
  only 2.3%, and the A loop (HMMA span, 43% of samples) is issue / ALU bound: selected 32%, math-pipe throttle 23%,
  not-selected 21%, wait 12%, dispatch 12%, no_instruction 0%, long scoreboard 0%. No instruction-cache problem: the
  APAIR / probe losses are issue slots and scheduling, not i-cache misses. Whole kernel: no_inst 3%.
- Local D1K trace under grid 80 (dev/d1k_test.py --trace --grid 80): red done -> comb end 2.5-3.7 us, unchanged by PMAX
  32 / REDSPIN; at G = 80 the CTAs c < 48 run two combine rounds (cb = c, c + 80), so the emulated tail is inflated; the
  H200's (lab164: 2.5-2.85 us) is the reference.
- bench/launchcost.py (H100, judge-like: L2-flush read then graph replay): empty kernel 1x32 / 132x512 / 132x768 threads
  with 0-227 KB dynamic smem all 3.58-3.78 us: no carveout or size-dependent launch cost.
- Local D1K, grid 80 (dev/d1k_test.py, 120 reps, judge-like bs-1 routings): default 26.93 us median | REDSPIN 27.02 |
  PMAX 32 26.96 | DEPTH0 3 27.25 | DEPTH 3 26.66 (-1.0%) | NSLOT 5 + DEPTH0 4 27.26 | REDSPIN + PMAX 32 + DEPTH0 3
  26.74. Native trace E=2: units done 19.7/21.1/21.8, red done 21.2/22.0/22.7, comb end 24.0/24.6/24.9 us (last unit ->
  last reduction 0.9 us, last reduction -> first combine end 1.3 us); the H200 (lab164) tail is ~1 us longer.
- lab169 (H200, D1K knobs, paired base(A path)/variant over 240 reps): d1k 1.0037, redspin 1.0049, pmax32 1.0099, d0d3
  1.0048, dep3 1.0016, n5d4 1.0049, rpd 1.0094: all within the lab's noise (+-0.6% of d1k). No D1K knob wins. v231s (=
  v226 for every shape) scored 2.4102 (v1 66.0 us; same-code scored runs span 2.41-2.44).
- D1_LASTCOMB (dev/d1k.py experiment, reverted; copy in the scratchpad): the CTA whose reducer completes the call's W2
  count (one atomicAdd of its W2 m-tile count per CTA) combines all 4096 features (256 consumer threads, ssp + z
  sentinel-checked, block reduction), other CTAs skip the combine. Correct (80/80 + graph checks). Native tail red done
  max -> comb end 2.9-3.6 us (with GPU-scope fences 3.9; aux-warp code warming no help) vs 1.4-2.2 us for the
  distributed 128-CTA polling combine: the single combiner's chain is strictly sequential (atomic RTT, then load RTT),
  while 128 pollers already have loads in flight when the last value lands. Distributed polling stays.
- D1_PFZ (dev/d1k.py experiment, reverted): claims in [U - (ENDX + PFZ) G, U - ENDX G) bulk-prefetch the unit ENDX G
  ahead into L2 (evict_last), so the queue's just-in-time end units read L2. Native H100 (120 reps): default 23.94, PFZ
  2 25.10, PFZ 1 24.82 us (worse); units-done max unchanged: the end is not the last units' load latency.
- W-path start-up decomposition (grid 80, dbg + new stamps 9 = x producer's ranges done, 10 = weight producer joined;
  scratch/v226_wstamp.py): without the gather (x16) the first weight TMA still waits ~2.3-2.6 us after routing for
  wgs_ranges (cold __noinline__ code + cost-table constants), w-tma0 4.9-6.4 us; with the gather the join waits for the
  gather instead (g-released med 4.6-9.5). x16 moves cons-st0 1-2 us earlier but B done max / the end by only -0.8..+0.8
  us: the start is NOT on the W path's critical path (phase-A / B imbalance and the final are). RWARM
  (tools/patch_rwarm.py, dry wgs_ranges at kernel entry): ranges min 0.6-1.6 us earlier, w-tma0 unchanged
  (gather-gated), timing +0.07% (grid 80, 6 seeds): neutral. Dropped.
- FWARM probe (scratch/v226_fwstamp.py: per-CTA FWARM flag stamped; native H100 dbg build, final = barrier passed ->
  kernel end): bs128 (1 token / CTA) warmed med 2.30 max 3.58-3.84 vs cold (the last 64 arrivers) med 2.56-2.82 max
  3.84-4.10 us; bs256 (2 tokens) warmed med 4.35 max 5.89-6.66 vs cold med 4.35-5.12 max 7.17. Cold code adds 0.3-0.8
  us; the rest is ~2.2 us per token round (two dependent L2 round trips + three CTA barriers) even when warm. Warming
  the late arrivers' final by another warp would recover <= ~0.5 us; not pursued.

## Part 29 (Nov 2, 07:20- UTC): fixed costs, D1K bounds, H200 probe lab
- Per-shape view (v234s, H200): the per-expert streaming rate is ~93-96% of DRAM on every small-batch path (D1K slope
  6.33 us/expert, A path 6.48 at bs 1; W path bs32 ~6.0 on xlab64's seeds); the gap to the floors is FIXED cost: D1K
  ~7.4 us (lab169 E=2 20.06 us net vs 12.12 DRAM), W path bs32 ~24 us net (xlab64 raw 123.9-146.9 us for 15-19 experts;
  x64 = routing + gather + barrier + final + launch alone 15.1-15.6 us raw). The judge's x.add_ fixed-cost graph already
  contains one cold DRAM round trip (H100 probe: a 132-CTA kernel that reads the routing ids costs +0.00 us over it).
- D1K bounds (dev/d1k.py: new TIMING-ONLY -DD1_NOMMA skips the decode + MMA; -DD1_NOWAITC as before), judge-like timing,
  120 reps: native H100 E=2/3/4 default 22.46/31.52/40.54 | NOMMA 20.93/29.76/39.71 | NOWAITC 21.17/29.94/ 39.54 | both
  19.71/28.45/37.66 us (native fixed cost 4.4 us -> 1.75 us without MMA + combine wait); grid-80 emulation E=2/3
  26.19/36.66 -> NOMMA 22.69/32.19 (-12..-13%; landed rate 2.93 TB/s vs ~3.25 without MMA: the emulated D1K consumer
  limits the stream by ~10%).
- D1K end-game decomposition (new -DD1_WEND: per-consumer-warp last post + the reducer's last unit, gtime + clock64;
  native H100 E=2): units done med 20.03 / max 21.31 (end imbalance 1.3 us); per-CTA consumer-warp spread at the end
  0.42 us median (the last warp is a K-half-1 warp natively, warp 1 = the aux warp's SMSP under grid 80); the reducer
  sees bpfull 0.03 us after the slowest post, then needs 0.35-0.42 us = 700-760 cycles for one unit's reduction +
  epilogue (dependent chain: 8 LDS + FADD, unit_dec, slot / g2 LDS, F2F, z STG, pwok + postw LDS, 4 SHFL + FADD, ssp
  STG, ATOMS.MAX; no fences: ld.acquire.cta on smem is a plain LDS); red max -> comb min 1.2-1.3 us.
- Per-SMSP pace (D1_PROF, grid 80): consumer warps on SMSPs hosting a helper (producer / aux / reducer) run the MMA loop
  4-8% slower (1406-1428 vs 1311-1366 cycles per unit for warp 3); aux polling at 1024 ns instead of 64 ns does not
  change it. The slowest warp paces the ring.
- Idle-H100 probe (tools/mkprobe.py -> sub_lab170.py): empty kernels in every CTA shape (1 x 32 .. 132 x 544, 0-227 KB
  smem) within -0.35..-0.16 us of the fixed cost; plain store -> 131 ld.cg pollers see it in 0.22 / 0.32 / 0.45 us (min
  / med / max), atomic store the same, st.release.gpu 0.61-0.83 us (the release itself 0.42 us on an idle SM); counter
  barrier (relaxed atomicAdd + polls): last arrival -> first / last seen 0.48 / 0.67 us. D1K's end-game wait (1.3 us
  native, ~2 us H200) is mostly CTA imbalance + the reducer, not exchange latency. Sent to the H200 as check
  c5aadf7f9d0c4c21 (also d1k vs nomma / nmnw paired) to get the H200's launch / chain / consumer-bound numbers.
- Re-checked (not rebuilt): ALLT = all-token phase-0 B for bs <= 8 lost on the H200 twice (lab60 +1.9%, lab95 A-only
  builds +2..+6%), so a D1K-8 / A8X variant is not worth building; D1K-N for bs 9-32 would need multi-n-tile units for
  hot experts (bs32 max tokens / expert median 8-16) or extra passes over their weights: not a clean win.
- lab170 (H200 probe, check c5aadf7f9d0c4c21): fixed cost (x.add_ graph) 5.01 us; empty kernels in every CTA shape
  -0.14..+0.11 us over it (no launch cost from smem / threads); routing read +0.14-0.18 us; counter barrier last arrival
  -> first / last seen 0.51-0.58 / 0.83-0.96 us; plain or atomic store -> 131 pollers min 0.22 med 0.35-0.38 max
  0.42-0.51 us; st.release.gpu 0.45-0.70 (the release itself 0.29 us). D1K paired on the H200: E=2 d1k 19.44 | NOMMA
  17.04 (x1.138) | NOMMA+NOWAITC 16.08 (x1.213); E=3 25.98 | 23.36 (x1.111) | 22.05; E=4 32.50 | 29.62 | 27.98. On the
  H200 the decode + MMA costs 2.4-2.9 us of d1 (native H100 1.5): slope 6.53 vs 6.29 us/expert (the consumer limits the
  stream ~4%) and ~1.9 us of fixed cost (consumer starts ~1.2 us after the stream, never catches up, + the last unit's
  compute). Exchange latency is not the D1K tail's problem.
- D1_ENDB (dev/d1k.py, default off): in the end zone also wait until the consumers released stage n - ENDB (at most ENDB
  units outstanding): grid 80 ENDB=3 -0.6..-0.7%, ENDB=2 +0.4..+0.9%; native neutral. D1_SWPROF (profile of the phase-1
  B switches): 2-3 switches per CTA, 400-750 cycles each, no bflag wait in the median; the profiled per-unit pre-MMA
  time (~270-300 cycles) is mostly instrumentation (the non-profiled loop has ~30 instructions there).
- An idle (sleeping) extra warp on the helper-free SMSP does not slow its consumer warps (1366 cycles/unit either way):
  the 4-8% slowdown of the helper SMSPs' consumers comes from the helpers' instruction issue.
- D1K NCW16 (grid 80, 120 reps): E=2/3/4 -1.3 / -1.9 / -0.5% vs default (native -0..+0.5%). H200 lab172 (check
  961afe0e52ed4142): d1k vs ncw16 / endb3 / ncw16 + endb3 paired.
- xlab71 (H200, check ad2df279d1624673; W path bs32 x 5 seeds, dbg / useg / xnr): raw graph us base 146.3 / 123.4 /
  137.6 / 119.0 / 131.6 (19 / 15 / 18 / 15 / 17 experts); XNOREL (racy) -0.91% total (-0.0 / -1.5 / -0.7 / -1.7 / -2.2
  us). All-N8 seed s41004: routed 1.8, gather released 3.8, w-tma0 4.4, x-tma0 6.1, first consumer stage 8.2 us; A done
  72.2 / 75.6 / 79.0 (min / med / max: on the H200 the bs32 phase-A spread is only ~7 us, vs 22 us natively on the H100:
  no SM-class problem there, SMW not needed); B done 106-110, barrier 111-113, final med 112.6 / max 115.5. Per-CTA
  budget: stages 93.8 (N8 1.03-1.10 us per stage = ~DRAM) | wait1 5.2 | epi 2.0 | flush 6.0 | gap 4.3 us. bs32 on the
  H200 = DRAM floor 90.9 + start (stream from 4.4 us, gated by the cold ranges; earlier x16 kept w-tma0 at ~5 us, hence
  no gain) + boundaries + end (B spread 2.3 + barrier + final ~5 us). A start fix needs fast ranges AND the first x
  slices loaded ahead of the weights (XFAST loaded them behind the weights and lost): est. ~3 us (+0.4%).
- D1_PAIR (D1K + NCW16: claims of two consecutive units, pair-flagged descriptors, stage_mma2 = two units' four HMMA
  chains per pass, 95 regs, STACK 0; copy in the scratchpad, reverted): correct (60/60) but grid-80 E=2/3 29.57 / 41.38
  vs NCW16 26.05 / 36.22 us (+12%): phase 0 only ~2% faster, while two-unit claims delay the last expert's W13
  completion (last B +1 us) and double the end spread (3.2 vs 1.4 us). The bench's -10% (16 warps paired) was -8% from
  16 warps alone; pairing adds ~2%. Dead.
- lab172 (H200, check 961afe0e52ed4142, D1K paired over 240 reps): E=2 d1k 19.71 | ncw16 20.03 (x0.984) | endb3 19.78
  (x0.998) | ncw16+endb3 19.97 (x0.987); E=3 x1.005 / 0.996 / 1.002; E=4 x1.007 / 1.006 / 1.008. NCW16 is WORSE at E=2
  on the H200 (the emulator had it -1.3%): dead; ENDB neutral: dead. (The check's own scored shapes: 2.4443.)
- D1_LEAN (dev/d1k.py, default off): the producer packs the expert and a B-switch flag into the descriptor (bits 27-30),
  consumers skip unit_dec and the switch compare (ncu grid 80: the per-unit code outside the MMA loop held 29% of the
  consumer's per-unit samples, mostly branch resolution / short scoreboard). Grid 80 E=2/3/4 -1.8 / -1.7 / -1.9%,
  correct 40/40 + graph checks. Not yet on the H200 (the emulator misranked NCW16).
- W-path start-up bound (sub_xlab73.py = v234 + patch_wceil + patch_rwarm, mkxlab, bs32 x3 / bs128 x2 / bs256 x2; local
  native H100): x16 (no gather / xready) -0.35%, RWARM +0.23, EARLYW=3 +0.45, RWARM+EARLYW3 +0.34, all three -0.06%: the
  start is not on the W path's critical path (consistent with x16 earlier). Not sent to the H200; a start-up rewrite is
  not worth building.
- Peer (decode layer) note: 6-bit NVFP4 scale packing (byte - 192 for this generator's scales, GRAN 1152 -> 1120, -2.8%
  bytes, +~4 ALU per granule per lane) helped their H100 runs; for our H200-consumer-bound D1K / A path the 4-bit CSC
  precedent (+4..+6% on the H200) says no.
- D1_DQA (dev/d1k.py): the consumer's per-unit progress store (`*(volatile int*)&M.dq = q`, warp 0 lane 0) compiled to
  S2R SR_CgaCtaId + MOV + LEA (the shared-window base recomputed for a generic pointer) on EVERY unit, on warp 0 (the
  producer's SMSP: the pacing warp); one st.shared.u32 to a precomputed 32-bit address instead. Grid 80 E=2/3/4 -3.3 /
  -3.6 / -2.9% alone, -3.7 / -3.8 / -2.6% with LEAN. D1_CHOIST: the combine's poll loop re-read slots[k] via the same
  base computation per route per poll; rows hoisted before the loop: on top of LEAN + DQA grid 80 -1.7 / -1.9 / -1.6%,
  native -0.7 / -0.9%. Cumulative (grid 80) LEAN + DQA + CHOIST vs base: E=2 -4.5%, E=3 -4.8%, E=4 -3.6%. The A path's
  per-unit path and the W path's stage loops have no per-iteration SR_CgaCtaId (checked SASS). H200: lab174 (lean),
  lab175 (dqa, lean + dqa).
- lab174 (H200, check aec47afd73c04669, 300 reps paired): D1_LEAN E=2 x1.007, E=3 x1.008, E=4 x1.013, E=5 x1.006: a real
  gain on the H200 at ~half the emulated size. (The check's scored shapes with the base kernel: 2.4178.)
- lab175 (H200, check 01b54530bc0b4812, 300 reps paired vs d1k): D1_DQA E=2/3/4 x1.005 / 1.013 / 1.014; LEAN + DQA
  x1.007 / 1.012 / 1.013 (= LEAN alone in lab174: the two trims do not stack on the H200). Scored sub_v235 (v234 + LEAN
  + DQA + CHOIST): 2.4300 (d1 3.238 = 23.87 us, d16 2.078, d32 1.666, v1 2.327, v16 2.658, v32 2.969): the same level as
  v226s (2.4300).4405 draw. REDLEAN (grid 80) -0.4%: noise, dropped.
- Per-shape excess over the DRAM floor (lab175's base, judge-effective us, floor = mean distinct experts x 6.06 + 1.1):
  d1 +8.3, d16 +18.3, d32 +25.1, v1 +8.8, v16 +32.1, v32 +57.2; ratio to the per-shape maximum speedup (baseline /
  floor): d1 0.67, d16 0.80, d32 0.80, v1 0.86, v16 0.81, v32 0.72 (max geomean ~3.14).
- bench/tlbprobe.py (H100): a dependent load chain over 48 weight pages 14 MB apart costs 353 ns per load after a 64 MB,
  256 MB or 1 GB flush read alike (160 ns without a flush): the judge's cold-L2 read leaves the weights' address
  translations warm. TLB pre-touching (TLBW) is not a lever.
- D1K H200 end game (lab164, E=2): done med 15.49 / max 16.51, red max 17.18, comb 19.68 / 20.03 us, i.e. ~3.5 us from
  the last unit to the end, while the A path (lab137 J16) needs ~2.1 us (done max 84.5 -> end max 86.6; its per-token
  combine: one CTA per token reads the full z rows and squares them itself, no global ssp). D1_COMB1 (dev/d1k.py,
  default off): the last CTA's 8 consumer warps finalize all 4096 features (thread t: 16 features, every route's 32-B z
  slice in flight at once, sentinel-polled, sums of squares of z (1 + w) from the z values, reduced over the warps in
  shared memory, bar.sync 1, 256); reducers write z only (no per-m-tile ssp); the other CTAs skip the combine. Correct
  (60/60 + graph checks).
- COMB1 local (dev/d1k_test.py, 160 reps): native E=2/3/4 23.42/32.58/41.74 (and 23.10/32.24/41.55) vs base 22.34/
  31.50/40.67 us (+2..+5%, worse); grid 80 24.83/34.82/44.70 vs 25.34/35.42/45.50 (-1.7..-2.0%, but grid 80 inflates the
  base's combine with two rounds at G = 80). D1_COMB1P (a thread re-reads only its slices still holding a sentinel):
  native E=2/3/4 22.59/31.41/41.17 and 22.54/31.50/40.54 vs 22.27/31.33/40.30 and 22.34/31.38/40.18 (+0.3..+1.4%); lab
  dry run (paired, 300 reps) x0.995 / 0.999 / 1.008. Sent to the H200 as lab176.
- MPASS cost (scratch/mpass_stats.py, 300 judge-like routings): extra 8-column passes per routing bs8 0.00, bs16 0.35
  (34% of routings, +2.9% expert passes), bs32 1.35 (68%, +8.5%): why the A path only ties the external kernel at bs32.
- D1K stream rate on the H200 (lab164 unit starts per us, E=2): 4.20 4.09 4.57 4.13 3.65 4.13 4.83 4.61 4.76 4.42 4.79
  4.87 TB/s (mean 4.34) vs the A path's steady 4.62-4.77 (lab137 J16): D1K streams ~8% below the A path. Consumer data
  wait ~417 cycles per unit (prof build): the producer, not the consumer, sets the pace. Hypothesis: one claim ahead
  (D1_NCLAIM 1) whose atomic round trip queues behind the in-flight weight bytes caps the per-SM rate, so deeper
  streaming alone (lab169 dep3 / d0d3: neutral) could not help. The A path batches its claims (DQ_GRAB / DQ_PER_CTA 6).
  Testing NCLAIM 3 alone and with DEPTH0 3 / DEPTH 3 (scratch/nclaim_test.sh, then an H200 probe lab).
- lab176 (H200, check 0abf18aa5ecf44fd, 300 reps paired): D1_COMB1 + COMB1P E=2/3/4 x0.983 / 0.985 / 0.993: the
  single-CTA combine is slower on the H200 as well (like LASTCOMB). Dead; the distributed combine stays. (The check's
  own scored shapes with v235's kernel: 2.4530, d1 3.273 / d16 2.112 / d32 1.678 / v1 2.365 / v16 2.660 / v32 2.986: a
  high draw of the same code.)
- NCLAIM local (native H100, same process, 120 reps): base E=2/3/4 22.34 / 31.26 / 40.80 us; NCLAIM 3 24.22 / 32.61 /
  42.40 (+8 / +4 / +4%); DEPTH0 3 + NCLAIM 3 24.03 / 32.51 / 41.47; DEPTH 3 + NCLAIM 3 23.90 / 32.29 / 41.47: claims
  further ahead cost ~1.5-1.9 us of fixed time (reserved units delay the end zone). All correct (60/60 + graph checks).
  H200: lab177 (check 50d3a748e3994f8a). D1_STATIC (all units round-robin, no claims): native 22.82 / 32.29 / 41.63
  (+2..+3%), correct. D1_ONEGEN (dev/d1k.py: CTA 0 adds G to the generation once per call instead of 132 same-address
  exit atomics): built, timing pending. Local timings after ~11:55 UTC were disturbed by concurrent GPU work from
  another process (a base run read 53 us at E=2).
- lab177 (H200, check 50d3a748e3994f8a, 300 reps paired): NCLAIM 3 E=2/3/4 x0.965 / 0.987 / 0.994; DEPTH0 3 + NCLAIM 3
  x0.955 / 0.986 / 0.996; DEPTH 3 + NCLAIM 3 x0.952 / 0.984 / 0.990: a fixed ~0.6-0.9 us loss (reserved units delay the
  end zone) and no steady-state gain. The claim round trip is NOT what holds D1K's stream at ~4.3 TB/s. Dead. (Its
  scored shapes: 2.4298.)
- End-game probe (tools/mkprobe.py --egprof / --egvar: traced D1K with D1_TRACE + D1_WEND + D1_EGPROF = per-CTA combine
  first poll / poll-loop exit / poll count in trace slots 28-30). Local H100 (24 calls each): E=2 done med 20.22 max
  21.38, R (last reduction epilogue) 21.76, poll exit - R min 0.77 / med 1.02 / max 1.54, combine end - poll exit 1.02
  us (median and max), polls med 3; E=3: poll exit - R 0.26 / 0.77 / 1.28, end - exit 1.02 / 1.28. The ~1 us from
  "inputs seen" to "combine done" is far more than its ~150 instructions: cold code at the call's end.
- New D1K knobs (dev/d1k.py, default off, all correct 80/80 + graph checks): D1_CWARM2 (the combine's post-poll section
  runs twice through the same instructions: a warm pass on zeros before the polls, then the real pass), D1_CNTHINT (W2
  reducers red.add a per-expert count after their z / ssp stores; pollers wait for count 256 with one 4-B load per lane
  before the sentinel-checked z + ssp pass; counts reset per parity by CTA 0), D1_ONEGEN (above). Native timings within
  noise (CNTHINT 22.30 / 31.30 / 40.51, + ONEGEN 22.21 / 31.42 / 41.09 vs base ~22.2-22.3 / 31.2-31.4 / 40.0-40.8).
  lab178 (check 200df58cc91d4918): cwarm2 / cnthint / all3 paired on the H200 + end-game traces (base, cwarm2).
- lab178 (H200, check 200df58cc91d4918, 300 reps paired): D1_CWARM2 E=2/3/4 x1.007 / 0.991 / 0.988, D1_CNTHINT x1.006 /
  0.990 / 0.989, CWARM2 + CNTHINT + ONEGEN x0.997 / 0.979 / 0.974: all dead. End-game traces (H200, 24 calls per E,
  medians): E=2 consumers' last post med 15.62 / max 16.64, R (last reduction epilogue) 16.90, combine poll exit - R min
  0.51 / med 0.77 / max 1.28, combine end - poll exit 1.02 (med = max), combine end max 18.94, polls med 2 max 4; E=3: R
  23.04, exit - R 0.51 / 1.02 / 1.28, end - exit 1.02, end max 25.22. With CWARM2 the end - exit time is still 1.02 us:
  not cold code. SASS of d1k_combine: the post-poll section runs 8 SERIAL route chains (MAXE = 8, each 5 dependent
  SHFL.BFLY + FADD behind a BRA.DIV / BSSY-BSYNC for `if (k < E)`, plus an S2UR + LDS for tws[k]) even at E = 2: ~1500
  cycles on the call's critical tail. D1_CRED (dev/d1k.py): all routes' butterflies in lockstep (x outer, route inner:
  independent shuffles), 4 routes when E <= 4, 8 otherwise; tws hoisted; bitwise-identical results.
- D1_CRED local (native H100, interleaved, 160 reps): E=2/3/4 21.66 / 30.59 / 39.44 vs base 22.37 / 31.33 / 40.27 us
  (-3.2 / -2.4 / -2.1%; all-median 22.78 vs 23.60), correct 80/80 + graph checks. sub_v237 = v234 + D1K (PMAX 32, LEAN,
  DQA, CHOIST, CRED): hybcheck 96/96, freshstress d1 400 clean; scored as v237s (d128065810c94508).
- The same SASS shows the combine's POLL loop serialized per route too: route k's three LDG.STRONG.GPU are consumed
  (sentinel ISETPs) before route k+1's are issued (BSSY / BSYNC per `if (k < E)`, registers reused): one poll iteration
  = E L2 round trips. D1_CPOLL2 (E <= 4): all routes' loads first (rows of routes >= E repeat route 0's, no branches),
  then the checks: one round trip per poll. (PPOLL, which also pipelined two load sets, lost on the H200 in lab167.)
  Local test running.
- D1_CPOLL2 local (native, on top of CRED, interleaved): E=2/3/4 22.05 / 30.58 / 39.28 and 22.18 / 30.59 / 39.06 vs CRED
  21.60 / 30.62 / 39.86 and 21.54 / 30.59 / 39.31: worse at E=2 (+2..+3%, half of all calls), equal at E=3, better at
  E=4. Faster polling seems to cost more than it saves (cf. PPOLL). Parked; correct 80/80.
- Scored v237 (= v234 + D1K PMAX 32 + LEAN + DQA + CHOIST + CRED): 2.4291 (d1 3.316 = 23.29 us, the best d1 of any run;
  d16 2.080, d32 1.679, v1 2.280, v16 2.632, v32 2.955). v1 was a slow-machine draw: the SGLang baseline itself read
  150.4 us (141-142 in v235 / lab176), ours 66.0 (60-61) - same in lab177 (151.6 / 66.4).
- D1_CPOLL3 (CPOLL2 without duplicate loads: route k's loads predicated on k < E, consumed in a second loop): native vs
  CRED E=2/3/4 -0.6 / -1.4 / -1.6% and +0.3 / -0.5 / -1.6%: a small gain growing with E, correct 80/80. H200 next.
- NCW16 re-tested on top of LEAN + DQA + CHOIST + CRED: native E=2/3/4 +1.9 / +0.5 / +2.6%, grid 80 +2.4 / +1.8 / +2.8%:
  still dead.
- APRE (tools/patch_apre.py, -DAPRE in the bs <= 8 bucket only): the A path's consumer warps load the B fragments of
  their CTA's first A unit at kernel entry, straight from the routing ids (FASTD1's early unit a0 -> expert e0; its
  token columns = e0's tokens in id order, which build_order's pair lists reproduce: ascending id index) and x, then
  start the first run with key_prev = A, tok_prev = those tokens, so load_b is skipped for that unit (a mismatch would
  just reload). H200 lab137: J8 data0 ~4.0 us vs D1K's 2.72 (the first unit's B rows were loaded after the routing pass,
  behind the early weight stages). sub_v238 = v237 + APRE. Local test running.
- APRE local (judge_local bs8, 80 reps, fresh inputs): native +1.59%, grid 80 +1.94% (worse); hybcheck 96/96. The
  entry-time ids loads + ballots + x loads in all 8 consumer warps (cold code, bytes ahead of the early TMA) cost more
  than the earlier first unit saves - the start-up lesson again. Dead.
- Local A-path start-up trace (grid 80, scratch/lab_atr.py = mklab traced a8 / a32 builds, J8 / J16 only): J8 eTMA
  1.1-1.2, routing pairs built 2.7-3.0, consumer loop start 3.3-3.6, data0 4.2, U0 5.3 us; v1 alike (eTMA 1.0, pairs
  2.6-2.8, cloop 3.2-3.5, data0 4.1); J16 (a32) routed 2.9, data0 4.0, U0 5.4. The consumers enter their loop only after
  build_order (cold code, ~2.8 us), so a first-unit B prefetch (APRE) could not start the first unit much earlier; the A
  path's start is gated by its routing pass. First phase-1 (handoff) item 2.0-2.2 us median (normal items ~1.0).
- lab179 prepared (sub_v239 = v237 behaviour with the current dev/d1k.py; variants cpoll3 = CPOLL2 + CPOLL3, c3og = +
  ONEGEN; EG traces base / cpoll3). Local dry run (native, paired 300 reps): cpoll3 x0.995 / 1.002 / 0.997, c3og x1.002
  / 1.004 / 1.005; EG (CRED base) E=2 poll exit - R 0.26 / 0.77 / 1.02, combine end - exit 0.51 (1.02 before CRED);
  cpoll3 E=3 exit - R 0.26 / 0.51 / 0.77, polls med 3-4. (Note: run_prepare with LAB_GRID=80 hangs in the bs-32
  external-kernel check after a lab: kill it once the lab lines are printed.)
- Remaining-lever map after CRED (H200, judge-effective, for planning): d1 E=2 kernel ~18.2 us vs DRAM 12.1: start 2.7
  (~1.4 inherent), stream ~4.34 vs 4.7 TB/s (~1 us), end spread done med -> max ~1.0, last reduction 0.26, poll
  detection ~0.77 (CPOLL3 targets ~0.3 of it), combine ~0.3 after CRED. A path (v1 / d16): routing pass gates the
  consumers (~2.8 us), first phase-1 item ~2 us, phase-1 B switches ~1 us each, MPASS +0.35 passes / routing at bs16
  (~1.7 us), end spread ~1.2-2.8 us. W path: boundaries ~17-23 us / CTA (stream-K segments + split flushes), N > 8 stage
  compute (+10% of stage time at bs256), start ~8-11 us (not critical), final + barrier ~5-6 us.
- D1K candidates on CRED (native H100, 100 reps, sequential runs; base 21.60 / 30.59 / 39.26 us at E=2/3/4): ENDX=1
  22.40 / 31.04 / 39.98 (worse, dead), REDLEAN 21.73 / 30.64 / 39.42 (neutral), DEPTH=3 21.76 / 30.83 / 39.55 (neutral),
  CPOLL2 + CPOLL3 + REDLEAN + ONEGEN 21.34 / 30.08 / 38.85 (-1.2 / -1.7 / -1.0%, the best local bundle). All correct
  (80/80 + graph checks). lab179 rerun with cpoll3, all4 (that bundle), d0d3 + EG traces.
- Shared D1_CRED with the decode-layer work (they run their own moe8 at T = 1; they found no serial route chains in
  their combines). Will send them the final D1K flag set after lab179.
- FINLD (tools/patch_finld.py, -DOKC_FINLD=1 in _X_MAIN_DEFINES): the W path's final pass with the token's active routes
  compacted (<= 4, else the old loop), all row slices + route weights loaded at once (one L2 round trip instead of one
  per route per pass), rows kept in registers for the weighted sum (no second read), lockstep route butterflies, each
  thread summing the 16 warps' partials itself (one CTA barrier fewer). Same idea as FIN1R (Oct 31: ~-0.7 us of
  final-pass time, total within local noise), now with the serial-chain fixes. sub_v240f = v239 + FINLD on; local test
  running (hybcheck + judge_local bs32/128/256 native and grid 80).
- FINLD local (judge_local, 60 reps, fresh routings, vs v239): grid 80 bs32 -0.00 / bs128 -0.60 / bs256 -0.37%; native
  -0.10 / -0.27 / -0.08%; hybcheck 96/96. Small, consistent sign. sub_xlab74.py (mkxlab on scratch/v239_finld.py,
  variant finld) for the H200 tomorrow.
- FINRB (tools/patch_finrb.py, -DOKC_FINRB=1): the W path's split-unit finisher read back its fixup partials two n-tiles
  at a time, each pair's loads issued after the previous pair's zeroing / epilogue stores (the code comment: "ntt
  serialized L2 round trips under full HBM load"): up to 4 round trips at N64, on the CTA's critical path (phase B's
  finisher is the share at its CTA's end). FINRB: all ntt tiles' loads first (the finisher's own accumulator is dead
  there: registers free), then the stores; the loads (fixup buffer) and stores (zeroing of tiles already read, xB /
  ybuf) never overlap. sub_v240r (FINRB) / sub_v240x (FINLD + FINRB) local tests running (STACK check, hybcheck,
  judge_local).
- STACK check (cuobjdump -res-usage of the cached external builds): the first FINLD build had STACK 32 (qv[sl] with a
  runtime sl from __fns -> qv[] addressable); fixed with static unrolled selects (qa[i] / sa[i]) -> STACK 0. FINRB (all
  ntt fixup tiles in registers: 8 float4) spills at the W kernel's 96-register cap: STACK 112 alone, 136 with FINLD ->
  dropped (a register-light variant would need smem staging or 2-deep software pipelining). The earlier FINLD local
  timing (-0..-0.6%) was with the spilling build; re-timing the fixed one. xlab74 rebuilt with the fixed FINLD (STACK 0)
  and rerun after lab179.
- FINLD (fixed, STACK 0) local vs v239 (judge_local, 60 reps): grid 80 bs32 -0.21 / bs128 -0.99 / bs256 -0.28%; native
  -0.14 / -0.42 / +0.03%; hybcheck 96/96. Small consistent gain (largest at bs128: one token per CTA, so the per-token
  round trip saved is the whole final pass's latency).

## Part 30 (Nov 2, 14:00- UTC): ring depth at bs32, D1K byte-bound test
- Held-out check of sub_v239 (scratch/heldout_check.py): seed 1 32/32, wide777 32/32.
- W32 (tools/patch_w32.py -> sub_v241.py): a dedicated bs 17-32 build of the external kernel with 4 weight slots (+ 4 x
  slots, MERGEF) in the space freed by 32-row x slots (OKC_WGSXR = 32: x slot 16 KB) and MMAX 32 (~12 KB less static
  smem), own scratch (layout differs). OKC_FT_T = 32 instead of WGSXR spilled massively (STACK 12864: the WGS_NT-sized
  code paths). WGSXR build: STACK 0, hybcheck 96/96; judge_local bs32 (80 reps) vs v239: grid 80 +0.71%, native +1.70%
  (WORSE). A 4th weight stage in flight does not absorb the boundaries (H200 xlab71 per-segment data: phase-A wait1 is
  mostly the first segment's start-up, p90 2.3-3.7 us; flush median ~1.0 / p90 ~3.0 us; phase-B gap p90 ~2-2.6 us at the
  A->B transition, cold phase-B code). Dead. (Pitfall: judge_local.py and dev/d1k_test.py take /work/.gpu.lock
  themselves; a flock-wrapped script deadlocked for 20 min and blocked a peer.)
- D1_TMACUT (dev/d1k.py, TIMING ONLY, wrong results): each unit's TMA cut to 35072 B (the CSC size). 120 reps x 2
  alternating runs: native E=2/3/4 21.95/30.72/39.49 + 21.82/30.69/40.48 -> 21.09/29.60/38.18 + 20.83/29.47/37.86 us
  (-4%: D1K is byte-bound at the H100's per-SM rate); grid 80 24.08/33.89/44.26 -> 24.08/34.03/43.97 (0%: consumer-
  bound at the emulator's harsher 0.95 us/unit). The H200 (1.04 us/unit DRAM, D1K stream ~4.34 TB/s) sits between: needs
  an H200 lab variant before porting CSC to D1K (expected <= -4% of d1 stream time, ~+0.5% geo).
- Candidates for Nov 3 built and validated (scratch/mkcand.sh on sub_v234): sub_c3 / sub_c4 (D1K v237 flags + CPOLL2 +
  CPOLL3 [+ REDLEAN + ONEGEN]) and sub_c3f / sub_c4f (+ FINLD): hybcheck 96/96 (c3f, c4f), freshstress d1 400 clean
  (c3f, c4f), bs256 / bs32 150 clean (c4f). Scored run of sub_c4f as v242s (9dc275c26d4340c7; today's unused runs expire
  at 00:00 UTC).
- SHPB (tools/patch_shpb.py, -DOKC_SHPB=1): the external WGS kernel's two phases share ONE copy of the consumer code:
  the phase becomes a run-time argument of wgs_phase / wgs_seg / wgs_flush / wgs_epi_tile (once per segment: unit shift,
  fixup / count buffers, designated finisher, epilogue kind, doneAs release) and one phase loop runs twice. Motivation
  (H200 xlab53/71): the first phase-B segment of each n-tile count runs its stages ~24% slower (1.26 vs 1.02 us) and the
  A->B gap p90 is ~2-2.6 us: phase B's stage loops are separate template instantiations, fetched cold behind the weight
  stream, although the CTA's phase-B jobs have the same token counts as its phase-A jobs. SASS of the MAIN build (CSC):
  46336 -> 35600 instructions, HGMMA 896 -> 448, WARPGROUP.DEPBAR 480 -> 240, ARRIVE 448 -> 224 (no added
  serialization), REG 96, STACK 0. sub_v243 = v239 + SHPB.
- v242s (sub_v242 = sub_c4f: v234 + D1K PMAX32 LEAN DQA CHOIST CRED CPOLL2 CPOLL3 REDLEAN ONEGEN + FINLD) scored 2.4586
  (best; CI 2.4217-2.4955): d1 3.343 (23.38 us, best ever), d16 2.115 (88.63), d32 1.682 (121.29), v1 2.348 (60.58, a
  fast draw), v16 2.658 (172.34), v32 2.975 (206.83). Previous best v221 2.4405.
- SHPB local (judge_local vs v239, 60 reps): hybcheck 96/96; v1 grid 80 +0.38 / +1.67 / +2.43%, native +0.19 / +1.22 /
  +3.13% (bs32 / 128 / 256); v2 with the epilogue's phase dispatch hoisted out of the tile loops: grid 80 +0.38 / +1.38
  / +2.71%, native +0.26 / +1.59 / +3.35%. The stage-loop bodies are unchanged (16.7 vs 16.9 instructions per HGMMA),
  yet the shared code loses, growing with the segment count, and shows no gain even at bs32 where the cold phase-B code
  should matter most. Dead (no H200 lab).
- Remaining-lever review (Nov 2 evening, after v242s): every path now loses to the same mechanism. Any cross-SM round
  trip (a split unit's read-back, a release fence, an acquire poll, a B-row load) waits ~1-3 us behind the SM's
  in-flight TMA bytes. The W path pays it at ~2 stream-K splits per CTA per phase (flush median 1.0 / p90 3.0 us at
  bs32) and at the A->B transition; the A path pays it at the W13->W2 transition (lab137 J16: ~5 us of GPU-wide DRAM
  dip, handoff items 2.85-4.26 us), which interleaving W2 units into phase 0 only spreads out (MOE_DF2: d1 +10%, v1
  +4%). Deeper rings make the round trips longer (W32: +0.7..+1.7%), shallower rings open DRAM bubbles (D1_P0Z). Code
  sharing (SHPB) did not help locally. Steady streaming is at the hardware rate (D1K lab164 buckets 4.4-4.9 TB/s, A path
  lab137 4.6-4.8), so the remaining excess is start (~2.5 us to data0 on D1K, ~4.1 on the A path), the transitions and
  the end chains, each 1-3 us per shape.
- Checked and not pursued: MonoMoE (arXiv 2609.04244, fused persistent MoE decode on H200, FP8 weights) reaches 21-58%
  of HBM at B = 1-8; we are at 85-95%. A path CSC stays off (emulated / H200 compute-bound: +5..+8%); D1K CSC waits on
  lab179's TMACUT verdict. A D1K-style bs-8 kernel (D8K) would inherit the A path's 8-column reducer and phase-1 B
  loads: expected <= +1% geo for 1-2 days, not started.
- D8K feasibility probe (local, 60 reps): D1K (1 token, v242 flags) at synthetic E = 6 / 7 / 8: native 58.06 / 66.94 /
  75.92 us, grid 80 64.43 / 74.62 / 84.85 us; the A path at bs 8 (judge-like routings, ~8.3 experts): native 77.5, grid
  80 83.7 us. Interpolated to 8.3 experts D1K would be ~78.6 / ~87.9 us: slower than the A path even before any
  multi-token cost. D1K's edge is its small fixed cost at E = 2-3, not its per-expert rate. A D1K-style bs-8 kernel is
  dead.
- NS2 (sub_v244 = v242 + OKC_WGSNS=2 + OKC_WGSNX=2 via patch_w32's knobs; the CSC expansion scratch of warps 14-15,
  which lived in the third slot's tail, moved after the x ring): hybcheck 96/96; judge_local vs v242 (60 reps): native
  -1.01 / -1.12 / +0.07% (bs32 / 128 / 256: fewer in-flight bytes = shorter boundary round trips), grid 80 +4.75 / +7.15
  / +8.60% (72 KB in flight cannot sustain the H200-like per-SM rate). With W32's 4 slots also worse, the 3-slot ring is
  the H200 optimum: the boundary round-trip cost is the price of the bytes in flight. Dead.
- NODIV64 (tools/patch_nodiv64.py, float estimate in wgs_cta_of): pointless. The MAIN build's CALLs into the 64-bit
  divide subroutine (0x66e0, 0x30140 -> 0x5a300) are guarded slow paths (@!P0 BRA around them: taken only when the
  dividend exceeds 32 bits, never at our sizes), and the float version brought a guarded fdiv slow-path CALL plus a
  16-byte stack frame with 118 local ops. Dropped untimed.
- xlab74 rebuilt (mkxlab on scratch/v239_finld_shpb.py = v239 + FINLD + SHPB patches, both default off; variants finld /
  shpb / fs = both; bs32 seeds 41001/41002/41004 added in front of the standard 9). Local dry run (native H100,
  scratch/run_prepare.py): built in 74 s, prepare 144.5 s, totals finld -0.30%, shpb +0.21%, fs -0.17%. SHPB goes to the
  H200 as a direct test of the "cold phase-B code at the A->B transition" hypothesis (the H100's lower per-SM stream may
  underprice cold fetches behind the weights).
- lab179 rebuilt dry run (local native, scratch/run_prepare.py, prepare 209 s): E=2/3/4 cpoll3 x0.996 / 1.004 / 1.007,
  all4 x1.000 / 1.013 / 1.012, tmacut x1.029 / 1.037 / 1.040 (natively byte-bound); EG (native) base E=2 poll exit - R
  0.51 / 0.77 / 1.02, cpoll3 1.02 / 1.28 / 1.54 (more polls, med 4 vs 2), E=3 equal. A path CPOLL was already dead on
  the H200 (lab107 +0.3..+1%). Today's last scored run is left unused: lab179 / xlab74 answer the cpoll3-vs-all4 and
  FINLD questions paired at 00:00 UTC.
- v242 held-out check: seed 1 32/32, wide777 32/32.
- W32b (bs <= 32 build with 32-row x slots + MMAX 32 only, ~60 KB more L1, no extra slot): bs32 grid 80 +0.02%, native
  -0.15%. Dead.
- BSHAPE (tools/patch_bshape.py, sub_v247): the weight producer holds each segment's third stage until warpgroup 0
  reaches the deferred-flush point of the segment's first stage, so the flush's round trips queue behind ~1 stage
  instead of ~2. hybcheck 96/96 but STACK 32 (the producer lambda's new counters) and judge_local vs v242: native +5.75
  / +3.71 / +2.94%, grid 80 +16.67 / +18.05 / +18.40% (bs32 / 128 / 256). Starving the stream costs far more than the
  shorter round trips save. With NS2 and W32 this closes the in-flight-depth axis: 3 slots, unshaped. Dead.
- sub_xlab75.py prepared (mkxlab on sub_v242: dbg / useg variants on 5 bs128 seeds) for an H200 bs128 per-segment budget
  (v16 is at ~78% of ideal; no H200 budget at bs128 yet).
- FINPP (tools/patch_finpp.py, -DOKC_FINPP=1): the split-unit finisher's read-back software-pipelined (the next pair of
  fixup tiles loaded before the current pair's zeroing stores and epilogue: the ntt / 2 serialized L2 round trips
  overlap the epilogue work; 4 float4 live). sub_v248 = v242 + FINPP: STACK 0, hybcheck 96/96; judge_local vs v242 (60
  reps): grid 80 -0.40 / -0.80 / -0.47%, native -0.12 / -0.21 / +0.40% (bs32 / 128 / 256). Local bs128 budget (xlab75
  dry run, native H100): flush 17.5-19.4 us per CTA, phase-A flush p90 5-6 us.
- xlab74 rebuilt again (scratch/v239_fsf.py = v239 + FINLD + SHPB + FINPP patches, all default off; variants finld / fp
  = finld + finpp / fsh = finld + shpb; bs32 seeds added). patch_finpp now adapts its epilogue call when patch_shpb is
  applied first (the first rebuild's fp variant failed to compile). Dry run: all built, prepare 144 s.
- XSNAP (tools/patch_xsnap.py, sub_v249 = v248 + XSNAP): the x producer reads a phase-B job's 16 doneAs counters in one
  round trip (4 x ld.acquire.gpu.v4) and keeps a ready mask, re-polling only when the needed stage is incomplete. STACK
  0, hybcheck 96/96; judge_local vs v248: grid 80 -0.13 / +0.11 / +0.26%, native paired +0.73 / +1.00 / +0.31% (bs32 /
  128 / 256). The per-stage polls are not on the critical path. Dead.
- BARACQ (sub_v250 = v248 + the W grid barrier's __threadfence() [MEMBAR.SC.GPU] replaced by fence.acq_rel.gpu
  [MEMBAR.ALL.GPU]): hybcheck 96/96, grid 80 vs v248 +0.15 / +0.02 / +0.39%: neutral. Dropped.
- EARLYW=3 for the bs <= 32 build only (patch_w32 extra, sub_v251): grid 80 +0.62%, native +0.25%. Dead.
- D1_CSC (dev/d1k.py, default off; dev/d1k_test.py builds the A path's compressed unit copies when the flag is set):
  35072-B units (codes, nibble words, exceptions), one expander warp (port of the A path's CSCL csc_expand) rebuilds
  each unit's 4 KB of scale bytes in place and releases the slot through a per-slot "expanded" barrier; consumers read
  codes [granule][1 KB] and scales after the 32 KB. Correct (120/120, graph checks clean). 120 reps x 2 alternating:
  native E=2/3/4 -1.0 / -1.7 / ~0%; grid 80 +4.5 / +4.5 / +5.2% (worse). As in the A path, the expansion work costs the
  consumer-bound H200 more than 4.9% fewer bytes save; dead whatever lab179's tmacut shows.
- v248s (v242 + FINPP) scored 2.4489 (d1 3.345, d16 2.093, d32 1.669, v1 2.307, v16 2.663, v32 3.004) vs v242s 2.4586:
  the A-path shapes (identical code) drew -1.0 / -1.7%, W shapes d32 -0.8 / v16 +0.2 / v32 +1.0%: noise level; FINPP's
  verdict comes from xlab74's paired table. Best stays v242s.
- Noted, not built: D1K's combine reads the route weights (M.tw) through a generic pointer after the poll loop (8
  predicated S2R CgaCtaId + LDS on the critical tail, ~50-100 cycles); hoisting them before the polls is a ~0.05 us item
  for a future D1K bundle.
- sub_lab180 (mkprobe on sub_v242c = v242 with the current dev/d1k.py, all4 flags; variants csc = D1_CSC with the A
  path's compressed copies built in the lab's prepare, tmacut): local dry run prepare 156 s, csc x1.012 / 1.017 / 1.019,
  tmacut x1.034 / 1.041 / 1.045 (native H100, E=2/3/4). lab164 showed D1K units DRAM-bound on the real H200 (wait ~415
  cycles/unit), so the grid-80 loss may not carry over.
- tools/mkprobe.py: D1_CSC variants get the compressed unit copies (built once per lab via _csc_pack).
- D1K switch profile (local, D1_PROF + D1_SWPROF, all4 flags): phase-1 B is never late (bflag wait 0 at every switch), a
  switch costs ~400-450 cycles (grid 80) / 600-750 (native); every unit spends ~215-260 cycles between "data landed" and
  the first decode (descriptor LDS, the DQA progress store, the slot address, the first code LDS: two exposed LDS
  latencies plus the profiler's clock reads), mma ~1300-1440 cycles per warp. Per warp ~2100-2200 cycles per unit with 2
  consumer warps per sub-partition: latency-limited in part, no single fat item (NCW16 already lost). D1K's per-unit
  loop is at its local optimum.
- sub_v252 = v248 + D1_CSC plumbing (tools/patch_d1csc.py: prepare builds the compressed copies for D1K when the flag is
  set and every scale fits, else the same flags without D1_CSC): hybcheck 96/96, freshstress d1 300 clean, held-out
  seed1 / wide777 32/32. Candidate only if lab180's csc beats d1k on the H200.
- DFIN3 for the bs <= 32 build only (patch_w32 extra -DOKC_WGSDFIN=3, sub_v254): STACK 8 / 18 local ops, hybcheck 96/96,
  bs32 grid 80 +1.51%, native +0.53%. Dead (as xlab32's DFIN3 on bs64-384).
- Not pursued: replacing the W path's start-up gather by per-token TMAs into a 128B-swizzled B layout (KPERM3 applied
  once per token): bounded by x16 (no gather at all) at -0.38% total.
- FINPP confirmed on the H200 by the decode-layer work's in-layer A/B (ab192, 120 reps, two B builds over A): v32 +0.39
  / +0.33%, v16 +0.51 / +0.56%, d32 +0.55 / +0.58% speedup; d16 control (no XMOE) -0.06 / -0.28%, A2 noise <= 0.14%. =>
  keep FINPP (the v248 line). Their in-layer d32 XMOE: 84.1 us at 10 experts vs a 62.9 us floor.
- sub_v253 = v242 + SHPB + FINPP (patch_shpb, then patch_finpp): STACK 0, hybcheck 96/96, freshstress bs128/256/32 100
  clean. Candidate only if xlab74's fsh beats finld on the H200.

## Part 31 (Nov 2, 17:30- UTC): first-principles budget, icache and store-width probes
- Byte floors re-derived (scratch/routestats.py, 40 CPU routings per bs, 28.31 MB per expert, 4.67 TB/s): bs1 2.55
  experts 15.5 us, bs8 8.62 52.3, bs16 11.85 71.8, bs32 16.23 98.4, bs128 22.0 133.5, bs256 24.3 147.5 us (bs256 max
  expert ~128 tokens). v242s vs floor + 4 us: d1 83%, v1 93%, d16 85.5%, d32 84.4%, v16 79.8%, v32 73.2%. Largest
  per-shape geo headroom: v32 3.5%, v16 2.3%, d1 1.6%, d32 1.5%.
- Graph nodes (scratch/graphnodes.py, keep_graph=True + cudaGraphGetNodes): every scored bs is ONE kernel node in v248
  (no memset / copy nodes to fold).
- I-cache probe (scratch/icache_probe.py, v248, 40 reps, fresh routings, L2 flushed before every timed replay; cold =
  SGLang replay in between, warm = our own replay in between): native bs1 +0.86 us (+3.2%, paired 1.017), bs8 +1.0%,
  bs16 +0.2%, bs32 -1.5%, bs128 +1.0%, bs256 -1.2%; grid 80 bs32 -0.2, bs128 +0.3, bs256 0.0%. The W kernel is 23,168
  SASS instructions (370 KB) per BIG variant, ~4x the warm capacity, yet a warm i-cache buys nothing measurable on the W
  path: per-CTA cold code is NOT a W-path lever. (D1K, 52 KB, shows the only effect: <= 0.9 us, part may be TLB.)
- Store-width probe (bench/stwidth.py, H100): rows written with scattered 2-B stores (epilogue-like) then read by a
  dependent 16-B load chain: 514 cycles/load vs 488 after 16-B or coalesced 2-B writes, 429 for clean L2-hot lines, 823
  cold (DRAM). Partially-written sectors do not force DRAM fills; the A-path inter-row write pattern is not why inter
  rows are slow to arrive at the W13->W2 handoff. Dead.
- Launch-shape cost (bench/launchcost.py, H100): empty kernels in a graph after an L2 flush cost 3.5-3.7 us for every
  shape tried (1 x 32 thr ... 132 x 576 thr x 227 KB smem, 264 x 320 x 110 KB) = the judge-style fixed cost (3.65): the
  W kernel's big launch configuration adds no fixed time.
- D1K 2 CTAs per SM (dev/d1k.py -DD1_MINB=2 -DD1_NSLOT=2 -DD1_NBB=2, DEPTH 1 or 2, grid 264, native, 120 reps): correct
  (12/12) but E=2/3/4 27.7/35.6/44.1 (DEPTH 1) and 28.8/37.4/45.4 (DEPTH 2) vs 21.7/30.3/38.7 us at 1 CTA/SM. Dead.
- L1-invalidation check: ld.acquire.gpu, fence.acquire.gpu and __threadfence() all compile to CCTL.IVALL (whole-L1
  invalidate) on sm_90a, ld.relaxed.gpu does not (scratchpad acq.cu). Hypothesis: the A path's unexplained ~1 us B-row
  reloads ("no global reload hits L1 in-kernel") come from GPU-scope acquires wiping L1. Ruled out: the shipped A-only
  builds (b8, b32) contain no CCTL.IVALL and no MEMBAR (their only coherent loads are LDG.STRONG.GPU sentinel retries /
  relaxed polls). (The external W kernel does use ld.acquire.gpu polls, but its hot data is smem/TMA.)
- WGSFCI sweep (scratch/mkwvar.py variants of v248, judge_local --grid 80, 60 reps, bs32/128/256 time change vs FCI 3):
  FCI 1 +0.68/+0.02/+0.38, FCI 2 +0.47/+0.26/+0.07, FCI 5 -0.19/+0.44/+0.52, FCI 7 +1.45/+1.98/+1.94%. FCI 3 stays.
- D1_STAG (dev/d1k.py, default off): the CTA's second start-up TMA waits until its first unit lands or D1_STAG ns pass
  (first units not interleaved with second ones in the burst). 150 reps: native E=2/3/4 21.52/30.10/38.98 ->
  21.50/30.06/39.52 (300), 21.66/30.05/38.94 (600), 21.44/30.24/39.30 (1000); grid 80 23.60/33.30/42.78 -> 23.71..23.79
  / 33.25..33.36 / 42.98..43.26. Neutral both ways: dead.
- ONESTAGE (tools/patch_onestage.py, -DOKC_ONESTAGE): the W kernel's segment loop compiled its stage body twice (a FIRST
  copy with an immediate scale-d = 0 first wgmma and the deferred flush, then the loop copy). One body with a run-time
  scale-d predicate on each stage's first wgmma: SASS 46,400 -> 36,848 instructions (-20.6%). With the flush inside the
  merged body (=1) ptxas spills (STACK 24, 110 local ops); with the flush moved before the first stage (=2) STACK 0,
  hybcheck 96/96, but judge_local grid 80 +3.49/+5.41/+6.51% (native -0.85/-0.72/-0.02%): the flush's round trips must
  overlap the first stage's in-flight wgmmas (a flush-first two-copy control =3 spills, STACK 16). Shelved (revisit only
  if xlab74 shows SHPB's code halving winning on the H200).
- D1K per-unit profile (dev/d1k_test.py --trace -DD1_PROF [-DD1_SWPROF], production flags, local): native E=2 wait ~1150
  / B ~315 / mma ~1340 / post ~142 cycles per unit (DRAM-bound H100); grid 80 wait ~300 / B ~240 / mma ~1390 / post ~155
  (E=3 wait ~205). Phase-1 B switches cost only 430-760 cycles each (2-3 per CTA, no bflag waits): the non-switch "B"
  (~215-260) is the descriptor read + DQA store + issue contention with the sibling warp's MMA phase. The mma phase
  (~1400 cycles, 32 words x ~13.75 instr per warp) is ALU-pipe-bound (7.5 ALU ops per word at half rate = 960 of the
  SMSP's 1400 cycles with 2 consumer warps per SMSP): ~4% consumer slack vs the H200's 1880-cycle DRAM period per unit.
  Consistent with lab164 (wait ~415): D1K is co-limited; nothing per-unit left to cut cheaply.
- Hypothesis for a future W-path rewrite (not built): at bs128/256 the stage excess over DRAM (bs256: stages 175.5 vs
  147.5 us per CTA, xlab54) comes from wide-N stages where decode (~1224 cycles, ALU) and RS-wgmma (N64 tensor 2049)
  only partly overlap inside one stage (replica N64 2377). A hot (N64) and a cold (N8) stage run back to back cost ~3831
  cycles; run CONCURRENTLY on different warpgroups (independent rings / x slots, or 2 CTAs per SM with 128-row units)
  their bound is ~max(2 x 1224 ALU, 2049 + 256 tensor) ~ 2500-2700 (-30%). Pairing hot and cold jobs per SM could
  recover much of v32's ~28 us stage excess. Needs warpgroup-private rings/x slots (x smem doubles; N64 x slots do not
  fit twice) -> a multi-day kernel rewrite.
- REFUTED (bench/wgsmix.py: bench/wgsrep.py with warpgroups 0-1 at N_hot and 2-3 at N_cold, static smem data, cycles per
  stage): N64+N8 uniform hot 2781 / cold 1709 / avg 2245 vs MIXED 2349 (+4.6%); N64+N16 +2.9%; N32+N8 +0.8%; N64+N32
  +2.7%. Mixing wide and narrow jobs on one SM's warpgroups does NOT overlap decode with tensor work (it is slightly
  worse than the average): no hot/cold pairing rewrite.

## Part 32 (Nov 3, 00:00- UTC): first-principles gap budget
- lab179 (H200, check 04e17cdc8722497e, D1K probes 300 reps): median paired base/variant E=2/3/4: cpoll3 x1.004 / 1.013
  / 1.009, all4 x1.010 / 1.011 / 1.010, tmacut x1.021 / 1.024 / 1.021. Weighted by routing class all4 1.0104 vs cpoll3
  1.0080: the all4 flag set (v248's) stays; tmacut < x1.03 -> D1K CSC not worth building.
- lab180 (H200, check 91f3154af8ba4630): D1_CSC vs d1k x0.985 / 0.989 / 0.985 (E=2/3/4): CSC is 1.1-1.5% SLOWER on the
  H200 (the grid-80 emulator called it). sub_v252 / sub_v255 (D1_CSC) dropped.
- xlab74 and xlab75 (mkxlab external-kernel labs) both FAILED at setup with an illegal memory access on the H200 (xlab71
  with the same harness passed Nov 2 09:30; the D1K labs and production in the same hour passed). The 16 KB log tail is
  all CUDAEvent destructor warnings: which variant crashed is unknown. No FINPP / SHPB H200 columns.
- Per-shape H200 (lab179 base): d1 23.0 us (x3.37), d16 88.9 (x2.12), d32 120.6 (x1.70), v1 62.0 (x2.36), v16 168.7
  (x2.70), v32 202.7 (x3.03).
- First-principles budget (bytes at 4.67 TB/s from the floor's mean distinct experts: d1 2.58, d16 11.87, d32 16.0, v1
  8.43, v16 22.9, v32 24.6; 28.31 MB per expert): DRAM-only d1 15.6 / d16 72.0 / d32 97.0 / v1 51.1 / v16 138.8 / v32
  149.1 us. A kernel at bytes / 4.5 TB/s + 4 us on every shape (v32 at our consumer-bound stage time 175.5 + 4) scores
  ~2.80; a pure-DRAM kernel ~3.0. Our overhead per shape over the floor is 7 (d1), 14 (d16), 20 (d32), 9 (v1), 25 (v16),
  27 (v32) us. The overheads, not the per-byte consumer cost, are the whole gap: start-up, W13->W2 transitions, unit
  boundaries, expert switches, tails.
- XSTART (tools/patch_xstart.py, -DOKC_XSTART=1, sub_v257 = v248 + XSTART): the consumers build the CTA's first 3
  phase-A x slots from x (XFAST's wgs_xlocal, MERGEF arrival on BW_F + i) before the gather; the weight producer still
  waits for the gather release; the x producer polls a new job's xready before its free-slot wait. STACK 0, hybcheck
  96/96, but judge_local vs v248: grid 80 +1.69 / +1.13 / +1.13%, native +2.28 / +1.16 / +1.89% (WORSE). Stamps (grid
  80): wgs_xlocal's per-row load -> STS chain (8-way bank conflicts) runs before the gather: g-stored 4.1 -> 7.7 us
  (bs32), w-tma0 5.1 -> 9.0, and the kernel end moved ~1:1 with w-tma0 (+3.3 us). The W path's end tracks the WEIGHT
  stream start (gather release), not the first consumer stage. Dead.
- Gather stamps (scratch/v248_gst.py: g-entry / first-batch-stored / loop-end; grid 80): the row gather took 3.6-4.6 us
  from entry to its stores at bs256 (uniform over CTAs, ~1 us per row), 0.8-1.5 us at bs32; unchanged without the x
  prefetch (XPFM=1) and without the cold-L2 flush. Cause: xA's stage layout puts lane G of a row at a 128-B stride, so
  each warp's 16-B stores touch 32 lines (~2700 partial-line writes per CTA at bs256).
- GATHC (tools/patch_gathc.py, -DOKC_GATHC=1, sub_v258 = v248 + GATHC): the gather's work unit is an (8-row group,
  stage) block = one contiguous 4 KB of xA; a warp issues 32 scattered 4-B loads (8 rows x 4 words per lane), then 8
  coalesced 512-B stores; padding rows zeroed; xready counts blocks (2 * npad). STACK 0, hybcheck 96/96. Grid-80 xlab (5
  seeds): -0.15 / -0.12 / +0.04 / -0.23 / -0.61% (bs32 x2, 128, 256 x2), total -0.26%; bs256 g-stored 7.9 -> 6.4, w-tma0
  9.0 -> 7.9 (median), max 11.0 -> 8.7. The scattered 4-B loads now bound the gather (~2.5 us at bs256): next step
  coalesced 16-B loads + an smem transpose.
- Decode layout search (scratchpad dqsearch.py, every split of the 4 bf16x2 outputs into <= 2 shifted+masked pieces,
  left shifts <= 6 as IMAD, rotates as SHF): minimum 7 ALU + 2 IMAD per word = DQ7. No cheaper exact decode.
- judge_local grid 80 (80 reps, fresh routings) vs v248: v258 (GATHC) -0.62 / -0.72 / -0.66% (run 2: -0.35 / -0.69 /
  -0.59) at bs32 / 128 / 256.
- Final-pass bound (TIMING ONLY, OKC_NOFINT=1 returns before the final; grid 80 xlab on GATHC): -2.2 / -4.5 us (bs32),
  -5.2 / -5.0 (bs128), -9.1 / -8.8 (bs256): the barrier + final costs up to ~3% of a W shape.
- EFIN (tools/patch_efin.py): no grid barrier; tokens claimed (p.ctr[6 + gen % 2]) by CTAs whose phase B is over, each
  waiting (ld.acquire) for its experts' phase-B counts (p.doneA[e], 64 x jobs); the last CTA out zeroes the per-launch
  flags and bumps the generation. EFIN 1 = per-unit fenced release (deferred kind 4 / finisher) -> v259 (+GATHC): grid
  80 +0.53 / -0.47 / -1.08% (the mid-stream fences cost at bs32). EFIN 2 = per-CTA shared counts (S.fcnt), one release
  per touched expert at the CTA's phase-B end -> v260: +0.44 / -0.95 / -1.48% (vs GATHC alone -0.35 / -0.69 / -0.59).
  bs32 still loses (its barrier + FWARM-warmed final is short; EFIN's final runs cold and the token's experts complete
  only when every contributing CTA ends phase B). -> OKC_EFINMIN 64: EFIN only for bs > 64 (runtime switch; bs <= 64
  keeps the barrier path). STACK 0, hybcheck 96/96, freshstress clean (v259/v260).
- GATHC 2 (coalesced 16-B row loads, transposed through an smem scratch in the idle ring): STACK 96 / 92 local ops
  (uint4 rv[8] + v[8][4] live), +0.79% grid 80 and no faster gather (g-stored 7.2 vs GATHC 1's 6.4 at bs256). Dropped.
- EPSM (tools/patch_epsm.py, -DOKC_EPSM=1, needs PRMTSC): the W epilogues' constants from shared memory. Rationale: the
  x producer's per-phase-B-stage doneAs polls are ld.acquire.gpu = LDG.STRONG + CCTL.IVALL (whole-L1 invalidate), so the
  epilogue's __ldg of gsA / gsB[e] and post_norm_w rows miss L1 and queue behind the SM's in-flight weight bytes (local
  useg: phase-B whole-unit epilogue median ~1.1 us vs ~0.3 us in phase A). lut[0..63] = gsA / gsB (kernel entry), lut[64
  + 8 w ..] = warp w's 16 post_norm_w rows (cp.async at a phase-B whole-unit segment's start), tag lut[192 + w] = r16
  once waited; split-unit finishers fall back to __ldg. sub_v264 = v248 + GATHC + EFIN 2 + EPSM, sub_v265 = v248 + GATHC
  + EPSM.
- xlab76 (H200, check 00e43460d15d4045; mkxlab + scratch/xlab_dbgpatch.py: progress prints, per-rep event sync) PASSED
  (the crash-diagnosable harness ran clean; xlab74/75's illegal address did not recur). Raw graph us base | gc (GATHC) |
  gcef (GATHC + EFIN 2): bs32 146.9 | 147.3 | 147.8, 118.1 | 118.4 | 118.4; bs128 168.9 | 168.6 | 170.2, 173.0 | 171.7 |
  173.8; bs256 207.4 | 207.3 | 206.9, 204.8 | 204.9 | 204.7. GATHC ~neutral, EFIN 2 neutral at bs256 and +0.5..+0.8% at
  bs128: the grid-80 emulator (-0.7 / -1.5%) overstated both. Not shipped. EFIN's tail on the H200 (last phase-B end ->
  last exit) 6.2 us (bs256) / 4.7 (bs128) = the barrier path's: each CTA publishes its expert counts at its phase-B end,
  so tokens cannot run ahead of the late CTAs.
- H200 useg budget (wg0 per CTA, median; GATHC + EFIN build): bs32 stages 92.2 | wait1 6.6 | epi 2.5 | flush 5.3 | gap
  4.6; bs128 141-144 | 5.5 | 4.2-4.3 | 6.5-7.0 | 5.1-5.3; bs256 169-173 | 5.8 | 5.8-6.4 | 7.4-7.9 | 5.4-5.7. Flush kind
  1 0.70 us median (H100 native 2.5), kind 2 1.8-2.2 (phase A), 0.7 (phase B). Phase-B whole-unit epi 0.64-0.74 us
  median (phase A 0.42-0.54): EPSM's ceiling is small. Stage us by N (bs256 phase A): N8 1.00-1.01, N16 1.13, N24
  1.18-1.19, N32 1.26-1.28, N40 1.35, N64 1.60-1.66. Phase-A end spread 17 us at bs256 (latest phase-B CTAs = latest
  phase-A CTAs). START: seg-0 wait1 5.06 us median at bs32 (2.7-3.0 at bs128 / 256); bs32 stamps w-tma0 4.6, x-tma0 5.6,
  cons-st0 10.0: the first x slices queue behind the ring's three 36 KB weight stages in the SM's response FIFO. -> XORD
  (tools/patch_xord.py): k weight stages, then wait (<= 3 us, smem flag) for the x producer's first slices, then the
  rest. sub_v268 = v248 + XORD 1; H200 lab sub_xlab77 (xo1 / xo2 / dbg / xo1dbg).
- EPSM timing-only probe (scratch/v267t: no post_norm_w, gs from smem) and EPSM proper (spills: STACK 8 even with the
  slot index from r16) parked: the H200's phase-B epilogue is ~0.7 us median, the ceiling is ~0.3 us per CTA.
- XORD (tools/patch_xord.py; H200 xlab77, check 63a7f098d92d4126): xo1 +0.62%, xo2 +0.10% (WORSE / neutral) although the
  stamps show the mechanism working: first consumer stage bs32 8.7 -> 6.7, bs128 9.2 -> 7.4, bs256 10.5-11.3 -> 9.0-9.2
  us (median). The kernel end does not move: an earlier consumer only waits for data later (the CTA's weight stream at
  its per-SM rate sets the pace); the W end is governed by the phase-A end spread + phase B + tail. Dead. (Also: XSTART
  lost because it delayed w-tma0; XORD shows the consumer start itself is not the lever.)
- xlab78 (H200, check e0cf2204aeed4d11): phase-A N8 stage cost WGSA1 116 / 120 / 124 vs 112: +0.88 / +2.01 / +2.55%
  (monotonically WORSE on bs128 x3, bs256 x3, bs192). The N8 under-charge hypothesis is wrong; the slope at 112 is
  steep, so xlab79 tests 108 / 104 / 100.
- xlab79 (H200, check c9fb4a60ab194693): WGSA1 108 / 104 / 100 vs 112: total -0.27 / +0.05 / +0.62%, but per batch size
  the optimum differs: bs32 s41001 a108 -0.5, a104 -2.8, a100 -5.3%; bs256 a100 +1.8..+3.1%; bs128 mixed. ->
  per-batch-size tables.
- RTCOST (tools/patch_rtcost.py, -DOKC_RTCOST=1; falls back to the compiled tables without PRMTSC): the stream-K cost
  tables become launch parameters chosen per batch bucket (M <= 48 / <= 96 / <= 192 / larger) by the launcher, settable
  with okc_set_costs(bucket, packedA, packedB); the kernel copies them into the unused scale LUT. sub_v269 = v248 +
  RTCOST (STACK 0). tools/mktablab.py: one module, many table variants per H200 check (each graph captures its own
  launch parameters). tlab1 (a104 / a96 / a88 / a108 / aw95 / aw105 / b92 / b108).
- tlab1 (H200, check a5599961ec194fc6, RTCOST table sweep): bs128 / bs256 the compiled tables are optimal (every variant
  +0.1..+5.1% at bs128, +0.2..+7.4% at bs256). bs32 is not: on the mixed-N seeds a88 -3.6 / -2.2%, a96 -2.7 / -2.3, a104
  -1.9 / -2.4, aw105 -1.2 / -2.4, b92 -1.2 / -1.9% (s41004 is all-N8: tables irrelevant). -> per-bucket table for bucket
  0 (M <= 48); tlab2 sweeps it on 6 bs32 seeds + bs40.
- tlab2 (H200, check e596500b48074b7d, bucket 0 = M <= 48; bs32 x6 + bs40): totals a96 -1.86, a88 -1.94, a80 -1.78, a72
  -1.57, a96b92 -1.87, a88b92 -2.09, a88b84 -2.03%. Mixed-N seeds -3..-6% (s41002 base 125.5 -> a96b92 117.8; s41007
  103.6 -> 99.2; s41001 147.6 -> 142.5; bs40 148.1 -> 143.2), all-N8 seeds unchanged. -> sub_v270 = v248 + RTCOST with
  _X_RTCOSTS = {0: (A 88,135,140,158,173,185,200,207 / B 92,104,115,123,132,144,156,174)}.
- tlab3 (H200, check c6151c19783f4a1c, buckets 2/3 single-entry +-5%: A16/A24/A32/A64, B16): base 1326.4; nothing beats
  noise (best a64_218 -0.30, b16_109 -0.11; a16_128 +0.99, a64_196 +0.95%): the shipped bs128/192/256 tables are at the
  optimum. tlab4 (check cfd29173602946ae, bucket 0 per-entry around a88b92, bs32 x5 + bs40 + bs48): all within
  -0.19..+0.11%: the bucket-0 table is at its optimum. Table tuning is done.
- Scored v270s (ef594d1b8ff04621): 2.4521 (d1 3.365, d16 2.112, d32 1.705, v1 2.300, v16 2.649, v32 2.944) vs v248s
  2.4489: d32 +2.2% (the table), v32 -2.0% (same code: run noise).

## Part 33 (Nov 3, 03:30- UTC): W-path per-SM stream cap (EREL / PFL2)
- Hypothesis from xlab76 (H200 useg): N8 stages run at 1.00-1.04 us (~36 GB/s per SM) even at bs256, where ~40% of the
  SMs are tensor-bound (N32-N64, 1.27-1.63 us) and leave DRAM slack (GPU-wide ~4.1-4.3 TB/s during phase A at bs32,
  phase B ~3.9): the DRAM-bound SMs do NOT absorb the slack. The bwss stream reached 4.665 TB/s with 2 x 36 KB in
  flight, so the cap is not DRAM itself. The WGS consumer frees a weight slot only when its LAST code group starts (lg
  == 3, ~3/4 into the stage: the slot is held during most of the stage's compute), so only ~2.3 of the 3 stages are in
  flight per SM: per-SM rate ~ 108 KB / (L + C), C = slot hold time. wgsrep (Part 31): N8 needs ~1444 + 175 cycles of
  consumer work (0.89 us at 1.81 GHz): ~10% slack below the observed 1.0 us.
- tools/patch_erel.py: -DOKC_EREL=k (NTT <= k: all four code groups loaded up front, slot freed before any decode; +8
  live registers: EREL 2 / 4 STACK 0, EREL 8 STACK 8 (38 local ops)); -DOKC_PFL2=K (the weight producer also issues
  cp.async.bulk.prefetch.L2 for the stage K positions ahead in the phase, from its OKC_PFL2F-th stage, default 3;
  OKC_PFL2H=1 adds the evict_first hint). sub_v271 = v270 + the patch (defaults off: same code as v270).
- Local H100 (native, xlab81 dry run, 40 reps, 6 seeds; bitwise equal to base): erel2 -0.10, erel4 +0.06% (expected: the
  H100 W path is DRAM-bound with consumer slack); pf4 +8.90, pf4h +9.04, e2pf4 +8.94% (L2 prefetch ahead of the TMA
  costs ~9% on every shape, as bench/pfq.py said in Part 13). H200: sub_xlab81 (erel2, erel4, pf4, useg, usegE2; bs32
  x2, bs128 x2, bs256 x2) as check e436c935bf4e4646; the lab modules get the production RTCOST tables (okc_set_costs
  injected after every _X__ext(defs)).
- xlab81 (H200, check e436c935bf4e4646; raw graph us, 40 reps): erel2 +0.7 / +1.5 / +0.3 / +0.7 / +0.6 / +0.3%, erel4
  +0.8 / +1.1 / +1.0 / +1.0 / +1.2 / +1.1% (bs32 s41001 / s41004, bs128 x2, bs256 x2: WORSE everywhere), pf4
  +9.7..+14.9% (L2 prefetch ahead of the TMA is a disaster on the H200 too). useg stage us by N with EREL 2 (phase A):
  N8 1.04-1.07 (base 1.00-1.04), N16 1.17-1.19 (1.12-1.13), N32 1.31-1.35, N64 1.65-1.75: freeing the weight slot before
  the decode does not lift the N8 stage rate. The per-SM stream is not capped by the slot hold time; N8 phase-B stages
  run at 0.92-0.97 us (phase A 1.00-1.07) with the same per-stage work, i.e. they follow the GPU's load / clock, not a
  per-SM in-flight limit. EREL / PFL2 dead (do not retest L2 prefetch: H100 +9%, H200 +12%).
- xlab80 (H200, check 44c2d37c683245e6, SMID stamps; 24/132 CTAs on fast-class SMs): fast-class CTAs among the 16 latest
  phase-A CTAs 4 / 2 / 3 / 2 / 1 / 5 (bs32, bs128 x2, bs256 x3; 17.7% on average = their share), among the 16 earliest 3
  / 5 / 4 / 5 / 3 / 1. On the H200 phase-A lateness is NOT SM-class related (the H100 local run had 0 fast among the
  latest 16). SM-class weighting (SMW) stays dead on both GPUs.
- tools/mkxlab.py fix (Nov 3): the useg analysis viewed the stamps as 32 segments per warpgroup while the kernel's USEG
  writes 16 ((cta * 4 + wg) * 16 + i): every earlier useg table (xlab20 .. xlab81) analysed warpgroups 0 / 2 of the even
  CTAs only (66 CTAs; per-segment medians are valid samples, per-CTA budgets / spreads cover the even CTAs). New: a
  GPU-wide stage-completion timeline (wg0 stages x 36 KB per 2-us bin) and 'tag=GRID:n' variants (the base build
  launched on n CTAs). Local H100 (xlab82 dry run): grid 126 / 120 / 112 within +-1.5% of 132 on every seed (the H100 W
  path is DRAM-bound: fewer SMs stream faster); full-grid wg0 budgets bs32 stages 124.5-158.5 | wait1 5.8-6.9 | epi
  3.1-4.1 | flush 11.1-14.2 (H100 fences) | gap 4.7-5.0 us.
- xlab82 (H200, check e29bd7a3f4a44de9) CRASHED at bs128 (illegal address in the graph replays after every eager step
  passed): GRID:n variants shared the base's scratch, and the kernel's per-call generation / parity state assumes one
  grid size (fixed: per-grid scratch in _xlab_scratch). Its bs32 rows (raw graph us): s41001 base 142.4 | g126 145.1
  (+1.9%) | g120 145.3 (+2.0%) | g112 150.2 (+5.5%); s41004 118.8 | 118.2 (-0.5%) | 120.8 (+1.7%) | 122.4 (+3.0%). A
  per-SM-capped W path would lose 4.8 / 10 / 18% with 6 / 12 / 20 fewer SMs: on the H200 ~75-80% of the removed SMs'
  stream is absorbed by the others. The bs32 W path is mostly DRAM-bound; boundary pauses of single CTAs are mostly
  absorbed, so the stream loss must sit in synchronized events (start ramp, A->B transition, tail). -> xlab84: full-grid
  timeline (useg), g120 at bs128 / 256, and W32 (4 weight slots, bs <= 32) never measured on the H200.
- xlab84 (H200, check 11c40a580a0c4b5b; bs32 x3 + bs24, raw graph us): W32 (4 weight slots, 32-row x slots, MMAX 32)
  +0.7 / +0.2 / 0.0 / 0.0% (neutral: a 4th slot does not help on the H200 either); w32n3 (the same layout with 3 weight
  slots) +0.2 / -1.2 / -0.9 / -0.5% (small gain: MMAX 32 / smaller x slots). Full-grid stage-completion timeline
  (w32useg, bs32/24): consumer stages start at ~8 us (0 completions before); body mean 4.06-4.22 TB/s with bins at
  4.5-4.8 TB/s (DRAM peak) and dips; the A->B transition is a deep dip at every seed (s41004 74-78 us: 0.87 / 0.11 /
  2.41 TB/s, ~4.5 us-equivalent lost; s41001 ~2.0, s41007 ~2.0, bs24 ~3.1 us); periodic shallower dips (~3.2-3.9 TB/s)
  every ~16-18 us. Loss vs 4.67 TB/s over the body: 10.7-12.2 us-equivalent at bs32.
- GLW (tools/patch_glw.py, -DOKC_GLW=1 with EARLYW: weight producer starts after the gather LOADS are issued): local dry
  run (sub_xlab85): glw3 / glw2 / ew3 +0.20 / +0.19 / +0.29% (noise) and the dbg2 stamps show w-tma0 UNCHANGED (4.9 us
  at bs32): with EARLYW the weight producer is gated by the x producer's wgs_ranges (cold __noinline__ code, ~4.5 us),
  not by the gather (as Part 31's x16 / RWARM decomposition said). GLW only makes sense with RWARM (ranges pre-warmed):
  not submitted alone.
- GLW + RWARM (sub_v274, local dry run of sub_xlab86): w-tma0 only 0.3-0.5 us earlier (bs32 min 4.4 / med 4.6-4.9 vs
  4.9-5.1; bs128 med 6.1 vs 6.1-6.7) although the gather loads are issued at ~2.8 us: the weight producer's first TMA is
  gated by more than the ranges (cold producer code / barrier chain). Timing grw +0.26%, rw -0.16% (noise). Not pursued
  (the start is not on the W path's critical path anyway).
- PBRT (tools/patch_pbrt.py, -DOKC_PBRT=1): wgs_seg / wgs_phase take the phase as a run-time value (one non-unrolled
  loop over both phases), so phase A and phase B share each token variant's stage loop: the W module shrinks from 46,416
  to 36,464 SASS instructions (HGMMA 896 -> 448), STACK 0. Motivation: the A->B transition dip of the H200 timeline
  coincides with the first phase-B segments' cold code (first-NTT phase-B stage 1.13 vs 1.03 us, wait1 p90 1.31 vs
  0.29). sub_v275 = v270 + PBRT; sub_v276 = v272 (W32 patch) + PBRT; H200 lab sub_xlab87 (pbrt, pbrtuseg, useg, w32n3,
  w32n3p).
- xlab87 (H200, check 8b0bcb16a63348ff; raw graph us): pbrt +0.6 / -0.6 / +1.7 / +0.8% (bs32 x4), -0.5 / -0.3% (bs128),
  +0.05 / +0.5% (bs256): PBRT neutral-to-worse (sharing the stage loop between phases does not remove the A->B dip;
  dead). w32n3 (3 slots, 32-row x slots, MMAX 32; bs <= 32) 0.0 / -0.6 / -0.5 / -0.5% (replicates xlab84's -0.6%: a
  consistent ~0.4-0.5% at d32); w32n3p (+ PBRT) +0.2 / -0.5 / +0.2 / +0.1%. Base timelines (H200, full grid): bs128
  s20221 avg 3.97 TB/s (body 4.11), A->B transition 112-118 us at 2.05-2.86 TB/s; bs256 avg 3.72-3.90 (body 3.84-4.01),
  periodic dips ~3.2-3.6 every ~18 us, transition 132-142 us at 2.6-3.3 TB/s for 8-12 us (the phase-A end spread:
  127-145 us), tail: B done med -> final max 13.8 / 14.9 us at bs256 (B-done spread 4-8, barrier 1.1-1.6, final pass med
  3.3 / max 6.4 us), ~9 us at bs128, ~6.6 at bs32.
- sub_v277 = v270 + W32 patch with the w32n3 layout for 17 <= M <= 32 (_X_W32_EXTRA = (-DOKC_WGSXR=32, -DOKC_MMAX=32): 3
  weight slots, 32-row x slots, its own scratch): STACK 0 both builds, hybcheck 96/96, freshstress d32 / bs33 / v16 /
  v32 / d1 100 reps clean, held-out seed1 / wide777 32/32. Expected ~-0.5% on d32 (xlab84 / xlab87).
- JOBC (tools/patch_jobc.py on top of RTCOST, -DOKC_JOBC=1 every job / =2 n-tile changes only): a per-job start cost in
  the stream-K cost model (launch parameter per bucket: okc_set_jobc, Python _X_JOBC), so a CTA whose range starts a new
  token variant (cold first-NTT segment) gets fewer stages. sub_v278 = v277 + the patch (default off). Lab sub_jlab1
  (mktablab on v278 with -DOKC_JOBC=2 in the MAIN defines; JC 48 / 96 / 160 / 240 / 360 both phases, phase-A only,
  phase-B only; bs32 x3, bs128 x3, bs256 x3, bs192).
- jlab1 (H200, check 155a300d86b042bf; JOBC=2: per-job start cost at n-tile changes, runtime): JC 48 / 96 / 160 / 240 /
  360 (both phases) +0.12 / +0.14 / +0.05 / +0.15 / -0.03%, phase A only (ja160) +0.09%, phase B only (jb160) -0.04%
  over bs32 x3, bs128 x3, bs256 x3, bs192: no effect. The late phase-A CTAs are not those starting a new token variant.
  JOBC dead; SORTJ (tools/patch_sortj.py: fat jobs grouped by n-tile count, sub_v279, STACK 0; local dry run +0.34%)
  targets the same mechanism and is not submitted.
- sub_plab1 (path lab on v277: own A path vs the external MAIN W build vs the W32 build, same inputs): local H100
  (native) A path faster by 10-15% at bs 8-20 (bs16 x4: W32 +9.3%, MAIN +10.0%), W faster at bs24 (one 17-token expert:
  -1.7%). H200 check 9d224cfa59604a57 (bs16 x5, bs12, bs8 x2, bs20, bs24, bs32 x2 as calibration).
- plab1 (H200, check 9d224cfa59604a57; raw graph us, same inputs): A path vs external W (MAIN / W32): bs8 x2 133.8 vs
  157.8 / 157.1 (W +17.9%), bs12 84.9 vs 94.0 (+10.7%), bs16 x5 451.3 vs 482.8 / 480.1 (+7.0 / +6.4%), bs20 97.8 vs
  106.5 (+8.9%), bs24 (one 17-token expert) 113.5 vs 101.1 (W -11%), bs32 x2 266.8 vs 264.0 / 263.4 (W -1.0 / -1.3%; per
  seed: s41004 max 5 tokens A 110.5 vs W 120.4, s41001 max 28 tokens A 156.3 vs W 143.6). The dispatch (d16 on A, d32 on
  W) is right for the scored shapes; the A/W winner at bs 17-32 flips with the hottest expert's token count (~+-9%). A
  per-routing choice would need two launches with device-side early exit (~2 us overhead): not pursued.
- XREL on the current chain (sub_v277 + -DOKC_XREL=1): STACK 8 / 22 local ops (608 threads: the 4th producer warp lowers
  the register cap), all LDL/STL outside the stage loops (one per segment-variant entry). Local H100 (xlab89 dry run,
  native): xrel -0.22, xrelb4 -0.09, xrelb8t1 -0.12% (bs32 -0.4..-1.2%). H200 check 707b2e44bfc647a5. Motivation:
  alygg77's H200 facts (40-90 CTAs end units together; landed rate 1.6-3.4 TB/s in those dips; release 0.9 us of a
  ~1.5-us unit end) and today's periodic timeline dips.
- Stream-K model (scratch/streamk_model.py, scratch/percta_corr.py; per-CTA phase ends dumped by mkxlab's new 'xlab
  percta' lines): the routing + cost tables + measured per-N stage times predict each CTA's phase-A stage time; local
  H100 corr(observed phase-A end, predicted) +0.66..+0.84 on bs32/128/256 seeds (phase B +0.35..+0.74), predicted
  spreads 17-45 vs observed 34-53 us (H200 model spread at bs256 15-17 us vs observed 15-18). With the H200 stage times,
  production costs charge wide N ~124-130 per us vs N8 112 (N8-heavy CTAs end phase A late). BUT a time-proportional
  table is what xlab28's 'hAm' (+2.90%) and tlab3's single entries (+0.3..+1.0%) already tested: equalizing phase-A ends
  does not lower the kernel end (boundaries / dependencies compensate). Not pursued.
- xlab89 (H200, check 707b2e44bfc647a5; XREL on v277, raw graph us): xrel +0.12 / xrelb4 +0.05 / xrelb8t1 +0.29% total
  (bs32 s41004 -1.2%, every other seed within +-0.7%). The release warp does not move the synchronized unit ends on the
  H200 (with STACK 8 in our 608-thread build). XREL dead again; sub_v280 dropped.
- mkxlab: new 'A->B transition' line (wg0: last phase-A segment epilogue, gap to the first phase-B segment = phase A's
  final NON-deferred flush + phase-B setup, first phase-B wait1 / stage). Local H100: bs32 s41004 epi 0.70 | gap 2.24 /
  4.10 / 9.31 | wait1 0.26 / 2.88 / 7.97 | stage 1.35; bs256 s31003 epi 0.64 | gap 2.46 / 3.74 / 10.46 | wait1 0.26 /
  3.65 / 14.78 (med / p90 / max us). Deferring phase A's final flush into phase B's first stage can deadlock (a CTA's
  first phase-B x slice may wait for its own deferred doneAs release) -> not built.
- sub_plab2 (path lab + the A path's FULL build (_module(0): A units + W units for experts with >= WMIN tokens) at bs
  16-32), local H100 native: bs32 x4 apath (b32, MPASS) 637.5 | apath0 626.6 (-1.7%) | W MAIN 644.0 (+1.0%) | W32 644.5
  (+1.1%) -> apath0 best or near-best on every bs32 seed (hot 28: 192.9 vs W 196.0; flat: 148.6 vs 158.9; max 17: 155.7
  vs 158.4); bs24 apath0 -8.1% vs b32, -3.0% vs W; bs16 / bs20 b32 stays best (+5.5 / +2.9% for b0). On the H200 (plab1)
  W beat b32 at bs32 by ~1% while locally b32 beat W by ~1%: apath0 vs W on the H200 is open (b0 is already compiled in
  prepare for M > 384). sub_plab2 = the first check of Nov 4.

## Part 34 (Nov 3, 06:40- UTC): W-path epilogue bound, cold divide, phase-B stage order
- EPI0 (tools/patch_epi0.py, TIMING ONLY: wgs_epi_tile returns at entry; splits, flushes, releases and dependency waits
  unchanged; sub_xlab92, local): grid 80 epiAB -0.8 / -0.4 / -3.0% (bs32 x3), -1.4 / -0.9% (bs128), -1.1 / -1.6%
  (bs256); native 0..-1.3%. Removing ALL unit epilogue work gains ~1.3%: an epilogue warpgroup (offload) would recover
  at most about half of that. Not built.
- CTAOF (tools/patch_ctaof.py, -DOKC_CTAOF32=1): wgs_cta_of's 64-bit divide compiled to a CALL to a divide subroutine at
  the far end of the ~370 KB W module (SASS 0x5a540), run at each CTA's last phase-A / first phase-B split share (the
  A->B transition). Float guess + the exact integer loops instead (no CALL). sub_xlab93 (local, with useg): grid 80 +0.8
  / -0.2 / -0.6 / +0.2 / +0.2 / +0.2 / +0.2%, native +2.0 / +0.5 / +3.0 / -0.3 / -0.2 / +0.4 / +0.3%; A->B gap to the
  first phase-B segment unchanged (grid 80 med 1.2-1.6 us): the cold divide is not the transition cost. Dead alone (kept
  as a building block for BPERM).
- A->B transition (local useg, sub_xlab93): last-A epi med 0.3-0.6 | gap to first B seg med 1.2-1.6 (grid 80) / 1.9-2.7
  (native), p90 1.6-2.7 / 3.5-6 | first-B wait1 med 0.22-0.32, p90 0.4-1.7 (grid 80) / 1.9-5.5 (native), max 1.2-12 /
  10-20 us. Mechanism: phase-B stage st of job j needs phase-A units 2 st, 2 st + 1; with contiguous stream-K phase-A
  ranges each CTA's LAST processed unit completes only at the end of phase A, so ~1/4 of every job's phase-B stages
  depend on end-of-phase-A work, and phase B meets them in natural K order.
- BPERM (tools/patch_bperm.py on patch_ctaof, -DOKC_BPERM=1): per CTA phase-B job, a consumer warp estimates every
  phase-A unit's completion (its CTA(s), the cost-weighted REORD order: fraction of the CTA's phase-A cost done at the
  unit's last stage), ranks the 16 phase-B stages by max(f(2 s), f(2 s + 1)) into a nibble permutation (smem); both
  producers stream phase-B stage positions as physical K slices pi_j(st) (weights address, doneAs index, inter slice);
  consumers see another K order only. Computed right after the start-up join (consumers idle until their first weights),
  published with a CTA barrier + release flag the producers poll before phase B. Lab sub_xlab94.
- BPERM result (sub_xlab94, local grid 80): bperm +2.0 / +1.8 / +0.6% (bs32 x3), +0.9 / +1.0% (bs128), +0.9 / +0.8%
  (bs256): WORSE everywhere; useg: first-B wait1 p90 0.45-1.54 / max 0.6-12.7 us (base useg the same range), the
  transition gap unchanged (med 1.2-1.6). The phase-A completion order is not what delays the first phase-B stages. Dead
  (sub_v282 dropped). Next: D1K end-game traces (dev/d1k_test.py --trace, D1_PROF / D1_WEND).
- W-path phase-A epilogue is XU-pipe bound at wide N: SwiGLU = __expf (MUFU.EX2) + __fdividef (MUFU.RCP) per value; at
  N64 a warp issues 32 MUFU per unit epilogue (8 cycles each on the quarter-rate XU pipe), 4 warps per SMSP -> ~1000 XU
  cycles (~0.55 us) per unit epilogue, the same order as the measured phase-A epi (0.42-0.54 us median).
- tools/patch_epipk.py: EPIPK (-DOKC_EPIPK=1: h stored as bf16 pairs after one shfl.xor 4 -> one 4-B store per lane, the
  warp writes the n-tile's whole 128-B [8 rows][8 k] block in one instruction; was 2-B stores into half sectors),
  EPITANH (=1 with EPIPK: silu = x/2 (1 + tanh.approx(x/2)), one MUFU; outputs move ~4.5e-4 rel. vs base: NOT used,
  tanh.approx's absolute error near -1 is a lower-accuracy SwiGLU), EPIRCP (=1 with EPIPK: 1 / (1 + e) by an integer
  seed + 3 Newton FMA steps instead of MUFU.RCP: same accuracy as the base, err vs base at the run-to-run level).
  sub_xlab96 (local grid 80, 9 seeds, vs base): epipk +0.5 / +0.7 / -0.6 / +0.4 (bs32), -0.7 / -0.3 (bs128), -0.2 / -0.6
  (bs256), -0.3 (bs192); eptanh +0.3 / +0.6 / -1.9 / -1.2, -1.1 / -0.7, -0.5 / -0.7, -0.5; eprcp +0.5 / -0.2 / -1.0 /
  -0.2, -0.7 / -0.1, -0.2 / -0.5, -0.1 (avg ~-0.3%). sub_xlab95 (epipk alone, grid 80): +0.9 / +0.3 / -2.2 / +0.1, -0.4
  / -0.3, -0.4 / -0.3, -0.4. sub_v283 = v277 + EPIPK + EPIRCP (validation running).
- xlab96 native H100 (vs base): epipk +1.1 / +0.3 / +1.8 / -0.4 (bs32), 0 / 0 (bs128), -0.4 / +0.5 (bs256), -0.5
  (bs192); eprcp +1.2 / +0.4 / +1.3 / 0, -0.1 / +0.7, -0.2 / +0.3, -0.7. Grid 80 says ~-0.3%, native ~+0.5% at bs32: net
  ~0 on the H200 (its bs32 is mostly DRAM-bound). EPIPK / EPIRCP shelved; sub_v283 not submitted.
- ncu (okcprof, v277 W path, bs256 s20059, GRID 80, unmodified clocks; scratch/ncu_w.py + scratch/ncu_src_regions.py,
  report scratch/ncu_w256g80.ncu-rep): issued IPC 0.61 per scheduler, one-or-more-eligible 61%, 4.46 warps per
  scheduler. Samples: stage loops ~70% (MS1 N8 mma.sync loop 20%), producer polling (ld.acquire + CCTL.IVALL loop) 9.1%
  (idle producer warps), grid-barrier LDC spin 1.7%, epilogue STG region 1.7%, final pass ~1%. Per stage iteration (16
  words per lane): MS1 loop 277 instructions (LOP3 80, HMUL2 64, SHF 33, IMAD.SHL 32, LDSM 16, HMMA 16, scale PRMT 4 +
  IMAD ~10, ~20 barrier / address / branch) = 17.3 per word; HGMMA (N24) loop 293 (+ UIADD3.64 15 descriptor adds,
  WARPGROUP arrive/depbar 16) = 18.3 per word; ALU pipe 121 ops x 2 = 15.1 cycles per word. The loops are neither issue-
  nor ALU-saturated (61% issue); no new lever beyond the known stalls.
- xlab97 (local grid 80): FWARM 32 / 96 / 132 and WGSFCI 1 / 2 vs the defaults (FWARM 64, WGSFCI 3): fw96 / fw132 ~+1%
  worse, fw32 / fci1 / fci2 within noise: the defaults stay optimal with RTCOST + W32.
- Web research (general techniques, not competitors): (1) Triton's Hopper MXFP4 -> BF16 'bit-untwiddling'
  (triton_kernels/tensor_details/layout_details/hopper_value.py, also TileLang's decode_f4_to_bf16_twiddling) uses the
  same subnormal-bias trick and mask 0x81C081C0 with shifts {0, 3, 6} + a 3-piece 4th output (~10-11 ALU ops) plus 4
  bias + 4 scale bf16x2 multiplies per 8 values: our DQ7 (7 ALU + 2 IMAD + 4 HMUL2) is cheaper. (2) MonoMoE (arXiv
  2609.04244, H200, FP8, weight-major persistent megakernel, readiness flags instead of phase barriers, atomicAdd top-k
  reduction): 21 / 38 / 49 / 58% of peak HBM bandwidth at B = 1 / 2 / 4 / 8. (3) Cursor 'warp decode' (B200, MXFP8, one
  warp per output neuron, FP32 dequant on CUDA cores): 58% of peak at B = 32. Our D1K body streams at ~4.4 TB/s (~92% of
  4.8): the published designs are behind ours for this regime; no new technique to adopt.
- MPASS cost on judge-like routings (reference.generate_input, 300 seeds): bs16 11.7 experts per routing, 32% of
  routings have one expert with > 8 tokens, extra passes = 2.9% of expert passes (max tokens p50 6 / p90 16); bs32 15.8
  experts, 72% with >= 1 expert above 8 tokens, extra passes 9.4% (p50 12 / p90 32); bs8 none. A one-pass N16 A unit
  would save at most ~1-2% of d16 (A16 is dead on code size anyway).
- A-path IT2 (local H100 native, v277 b32 build, d16 routing; tools/it2local.py i2a32 -DMOE_IT2): items mean 1.39 us
  (data wait 0.28, B 0.07, post wait 0.07); ph0 same 1.34 (n/CTA 38.9), ph0 SWITCH 1.94 (B 0.30, n/CTA 2.8), ph1 same
  1.20 (18.8), ph1 SWITCH 2.49 (B 1.08, n/CTA 1.5): B costs ~2.5 us per CTA here (lab61 H200: 4.3-5.0 us per CTA at v1 /
  d16). Every way to hide it was already tried and lost on the H200 (BSTAGE / PBST / STG2 smem staging, BDB second
  register set, BPIPE in-loop early loads, LTOUCHNC L1 touches): the loads queue behind the SM's in-flight weight bytes
  and staging adds per-item cost. D1K and the A path have the same per-unit compute (~0.97 us non-wait at 1.8 GHz); no
  anomaly.
- New H200 diagnostic labs for Nov 4 (all run locally): sub_xlab98 (useg on MAIN + W32 builds: H200 A->B transition gap
  / first-B wait1 / per-CTA budgets), sub_d1diag1 (D1K end-game stamps), sub_xlab96 (EPIPK / EPITANH / EPIRCP),
  sub_plab2 (A / A-full / W / W32 at bs16-32).
- judge_local grid 80, 80 reps (profiles/jl_v277_v248_g80.log): v248 vs v277 time change bs1 -0.51 / bs16 -0.33 / bs32
  -0.09 / bs8 -0.31 / bs128 -0.91 / bs256 -0.22% (bs1/8/16 run identical code: the run's noise is ~0.5%). v277's gains
  (bucket-0 RTCOST table, W32 n3) were measured on the H200 (tlab2/4, xlab84/87) and are H200-tuned; grid 80 does not
  see them. v277 stays the candidate.
- ptxas option sweep, W path (sub_xlab99, local grid 80): --register-usage-level 8 / 10 / 2 and -O2 vs default: all
  within +-0.5% on bs32 x3 / bs128 x2 / bs256 x2 (noise): dead for the W kernel (setmaxnreg-bounded, wgmma-heavy code
  barely changes).
- D1K placement test (scratch/d1k_place.py, local H100 native, 240 reps, raw graph us): A = dev/d1k.py build on v277's
  own weights | B = v277 kernel_fn (embedded D1K, same weights) | C = dev build on a copy of the weights allocated
  elsewhere: E=2 26.66 | 26.72 | 27.17, E=3 35.42 | 35.26 | 35.71, E=4 44.30 | 44.08 | 44.48. Code A = B; the SAME
  kernel on a different weight copy is +0.4..+1.9% slower: DRAM placement of the weight buffers moves d1 by up to ~2%.
  Consequences: judge_local comparisons of different submissions (each prepares its own weights) carry +-1-2% placement
  noise (v277 vs v248 'identical-code' shapes differing by 0.5% fit this; earlier paired-sub comparisons such as v281 vs
  v277 must be read with it); lab files (variants share one weight copy) do not. The d1k_test 'base' ratio offset (dev
  D1K 1.0-2.4% faster than v277's) is the same effect. Not exploitable without control over physical pages; the H200
  score has a placement-lottery component that reruns average out.
- D1K placement spread (scratch/d1k_place2.py, 6 weight copies, E=2, 2 passes x 88 routings, raw us): pass 0 28.06-28.30
  (0.9%), pass 1 28.13-28.35 (0.8%), the same copy slowest both times (+0.7%): placement effects are real but small;
  autotuning the copy in prepare() would gain ~0.3% on d1: not built.
- ptxas option sweep, A path (judge_local grid 80, 80 reps, bs8 / bs16, separate weight copies: +-1-2% placement noise):
  --register-usage-level 8 +1.00 / +2.05% (worse), 2 +0.21 / -0.03%, -O2 +0.37 / +0.38%; D1K (dev/d1k_test.py paired vs
  v277, native): levels 8 / 10 within the control's run-to-run range (E=2 22.43 / 22.30 vs 22.37 us). ptxas
  code-generation options are dead for every kernel.
- W-path placement (scratch/w_place.py, 3 copies of the WGS weight layout, native, 60 routings x 2 passes, raw us): bs32
  pass 0 175.2-176.7 (0.87%), pass 1 175.7-177.4 (0.97%) with the ranking FLIPPED between passes; bs128 0.53% / 0.17%:
  no stable placement effect for the W path (noise). Placement autotuning dead. (D1K -O2: E=2 22.72 us, ratio 1.020 vs
  the control's 1.024: neutral.)
- Nearby (unscored) shapes, v277 local native vs SGLang (judge_local, 30 reps, profiles/jl_v277_nearby.log): bs2 2.42x,
  bs4 2.11, bs9 1.83, bs12 1.72, bs17 1.54, bs24 1.53, bs33 1.29, bs48 1.28, bs64 1.56, bs96 1.57, bs192 2.24, bs257
  2.24, bs300 2.22, bs384 2.22, bs400 2.22, bs512 2.17. Our times rise smoothly (bs24 150.0 -> bs33 162.8 -> bs64 199.1
  us); the bs33-48 dip is SGLang getting faster at bs33 (226 -> 205 us). No cliffs in our dispatch.
- tools/mkd1ab.py (new): paired D1K A/B lab for v277-style files (variants = extra flags on _D1K_FLAGS, shared weights,
  judge-like bs-1 routings, cold L2, rotation, prod/variant ratios). Local smoke test (sub_d1ab_test.py): pmax16
  (-UD1_PMAX,-DD1_PMAX=16) x0.981 (2% slower: more polling traffic next to the last units), cwarm2 x0.991. Ready for
  H200 D1K tail variants after sub_d1diag1.
- H200 per-shape gap to the byte floor (v270s, judge median_ns vs mean-distinct bytes at 4.67 TB/s): d1 23.5 vs 15.7
  (1.50x), v1 62.0 vs 51.2 (1.21), d16 88.4 vs 72.0 (1.23), d32 120.7 vs 97.0 (1.24), v16 177.8 vs 139 (1.28), v32 209.6
  vs 157.6 incl. the hot expert's second 64-token pass (1.33). Pots (gap x per-us leverage): d1 5.1%, v32 4.2, v16 3.6,
  d32 3.1, d16 3.0, v1 2.8%.
- Decode bit-placement search (scratch tile.py, exact cover): the BF16x2 FP4 pattern {6,7,8,15} + 16 cannot be tiled by
  shifted/rotated copies of one word, nor by 8 rotation/funnel sources over two words: DQ7 (5 LOP3 + 2 SHF + 2 IMAD per
  8 values) is minimal for shift + mask decodes. The decode is not the lever.
- XFIRST (tools/patch_xfirst.py, -DOKC_XFIRST=k: the x producer polls xready and issues its first k x slices before the
  weight producer's first TMA, named barrier 13; motivated by xlab71 w-tma0 4.4 / x-tma0 6.1 / first stage 8.2 us).
  sub_xlab100.py (xf1, xf3, ew1 = EARLYW 1, w32, w32xf1, w32xf3; bs32 x3, bs128 x2, bs256 x2) local: grid 80 xf1 +0.73,
  xf3 +0.78, ew1 +0.51%; w32xf1 / w32xf3 vs w32 +0.2 / +0.1%; native xf1 +0.90, xf3 +0.80, ew1 +0.81%. Dead locally:
  delaying the first weight TMA by one poll round trip costs more than the earlier consumer start (the W path's end
  tracks w-tma0, as XSTART showed); EARLYW (weights before the x poll) loses too.
- D1_SUB4 (tools/patch_d1sub.py; -DD1_SUB4 [-DD1_SUBN=2] [-DD1_SUB4W]): D1K issues each 36 KB unit as 4 sub-transfers
  (two 4.5 KB bulk copies each, own full barrier; granules [4s, 4s + 4) + [16 + 4s, ..)), consumer warp k's G-th granule
  is 16 (k >> 2) + 4 G + (k & 3) (K half kept: the aux warp's per-half B prefetch unchanged), so warps compute while a
  unit streams in (end-of-stream tail: 1/4 unit instead of a whole unit-compute). Correct (d1k_test 120/120, graph
  checks 0 bad). Paired lab sub_d1ab2 (local native, 300 reps, shared weights): prod/sub4 x0.983 / 0.985 / 0.989 at
  E=2/3/4 (SUB4 1.5% SLOWER). Two sequential d1k_test runs had suggested -1.7..-3.4% but their fixed-cost estimates
  differed by 0.64 us (raw times equal): use mkd1ab for D1K A/B (memory d1k-paired-only). sub_d1ab3 (local native, 300
  reps paired): sub4 x0.980, sub4w (the same 8 copies, all waited before the math) x0.970, sub2 (4 x 9 KB copies)
  x0.984: splitting a unit's 36 KB bulk copy into 4.5-9 KB copies itself costs 1.6-3%; the overlap wins back ~1%. Dead
  (do not split weight TMAs; the W path's 36 KB stages likewise).
- SS-wgmma replica (bench/wgsrep_ss.py = bench/wgsrep.py + MODE 5 / 6): the RS loop's decode and HGMMA-RS issue
  serialize (~13-cycle per-HGMMA floor), so N >= 16 W stages are consumer-bound on the H200 (N16 1.12, N32 1.26, N64
  1.63 us vs DRAM 1.04). MODE 5: each warp decodes a load group (4 k16 steps) and stmatrix-stores the bf16 fragments
  into a double-buffered shared A tile per warpgroup (2 KB per k16 step, K-major no swizzle: LBO 128, SBO 256),
  fence.proxy.async + warpgroup bar.sync, then 4 SS wgmmas (A and B descriptors), one commit group in flight. MODE 6 =
  the same without the wgmmas. Result (local H100, cycles per 36 KB stage per CTA, 4 warpgroups): N8 RS 1454 |
  decode-only 1237 | SS 2973 | SS-no-wgmma 1937; N16 1628 | 1238 | 3155 | 1937; N32 1860 | 1238 | 3366 | 1937 (N64 SS
  exceeded shared memory). The stmatrix + fence.proxy.async + warpgroup barriers alone (1937) cost more than the whole
  RS loop, and the SS wgmmas add ~1000-1400 more (shared-memory traffic: 128 KB stmatrix + 128 KB A reads per stage).
  SS-wgmma is DEAD: RS (decode in registers) is Hopper's best for W4A16 here. tools/patch_wgsss.py kept, unused.
- FINREL (tools/patch_finrel.py, -DOKC_FINREL=1: phase A's last whole-unit doneAs release issued by the weight producer
  lane while it waits for a free slot; consumers end phase A with bar.sync + a CTA mbarrier arrival). sub_xlab102 local:
  grid 80 fr +0.55%, w32fr vs w32 +0.34%; native +0.44 / +0.49%. useg (grid 80, bs32): gap to the first phase-B segment
  1.98 / 1.70 / 1.89 -> 1.02 / 0.80 / 1.06 us (the consumers start phase B ~0.9 us earlier), but first-B wait1 and the
  first-B stage grow (other CTAs' releases now come later from their producers). DEAD. The remaining ~0.8-1.0 us gap is
  phase-B setup (segment bookkeeping, cold code).
- SFIN (tools/patch_sfin.py, -DOKC_SFIN=1; candidate sub_v284.py): the W path's final pass runs BEFORE the grid barrier,
  each thread re-polling its slices of the token's route rows in ybuf until no element holds the sentinel 0xFFFFFFFF
  (the phase-B epilogue writes each element once with a plain store), then writing the sentinel back (each row is read
  by exactly one CTA); barrier + flag zeroing after the final; no FWARM. First lab run HUNG (30 min, lock held): the
  sentinel fill of _X__make_scratch used MAIN's EMAX offset, but a W32 build's ybuf starts at its own EMAX (256), so the
  fill covered the W32 fixups and doneAs counters (-1 -> the x producer's doneAs >= 8 wait never completes). Fixed:
  _X__make_scratch(dev, emax) (production scratch32 uses 256; mkxlab passes 256 for w32 keys). Lab reruns with a 600 s
  watchdog per run (lesson: risky variants never get 30-min timeouts on the shared lock). SFIN rerun (sub_xlab103,
  local): correct (err as the other variants, no hang) but WORSE: grid 80 sf +2.61%, w32sf vs w32 +3.2%; native +2.52 /
  +2.5%. dbg stamps (grid 80): the polled final ends 6.6 us (bs32) .. 20 us (bs256) after the last phase-B unit (base:
  barrier + final 4.1 .. 10 us), although every y row is written by then: without a GPU-scope fence the epilogue stores
  of a CTA that goes on polling are seen late (the base's barrier __threadfence is what pushes them out). Testing SFINF
  (every consumer thread __threadfence after phase B, then the polled final): sub_xlab104. SFINF (sub_xlab104, + every
  consumer thread __threadfence after phase B): native sf +2.67%, sff +2.82% (grid 80 base at bs256 hit a one-off 1554
  us outlier; the rest +2.5..+3.5%). Stamps: the polled final still ends 6.6-10 us after the last phase-B unit with the
  fence (base barrier + final ~4.4 us), so store visibility is NOT the cause; the polled final itself is slow (likely
  the pollers' L2 traffic on lines the epilogue fills with scattered 4-byte stores). SFIN / SFINF DEAD; the FWARM-warmed
  barrier + FINLD final stays. tools/patch_sfin.py kept (with the emax-aware scratch fill).
- PAIRED-LAB BIAS (important): sub_d1ab5 (local native, 300 reps) with two NULL variants (production D1K flags plus an
  unused macro: identical SASS, separate module): prod/nul1 0.9833, prod/nul2 0.9820, prod/rf (REDFENCE) 0.9806. Every
  separately built module times ~1.7% slower than the production module instance in the same process, independent of its
  code. Re-read against the nulls: D1_REDFENCE neutral (-0.2%), D1_SUB4 (0.980) neutral, sub2 (0.984) ~+0.2%, sub4w
  (0.970) -1.2%. mkxlab has the same structure (base = the production module from prepare): today's xlab100 / 102 MAIN
  variants at +0.4..+0.9% (XFIRST, EARLYW, FINREL) are probably ~neutral; W32-vs-W32 comparisons are fair. Past H200 D1K
  / W labs compared variants with prod the same way: marginal "losses" of 0.5-2% (lab172 NCW16 0.984, lab176
  COMB1+COMB1P 0.983 / 0.985 / 0.993, lab180 D1_CSC 0.985 / 0.989 / 0.985, xlab43 EARLYW +0.4%) may be this bias. From
  now on every lab carries a null control and variants are judged against it. Load-order test running (tools/mkd1ord.py:
  the lab loads the modules itself, in a chosen order, before the production D1K is loaded).
- PLACEMENT, not modules: tools/mkd1ord.py (lab loads the modules itself, before the production D1K; ratios vs the first
  tag): order prod/nul1/nul2 -> 1 / 0.997 / 0.982; nul1/prod/nul2 -> 1 / 0.999 / 0.984; six identical modules m1..m6
  (sub_d1ordC) -> 1 / 1.002 / 0.984 / 0.981 / 0.984 / 0.980 (the first two fast, the rest ~1.8% slower). Same six with
  the D1K STATE buffers (inter / zbuf / ssp / ctrl / trace) allocated in REVERSE tag order (sub_d1ordD,
  tools/mkd1ordR.py): 1 / 0.994 / 0.994 / 1.001 / 1.016 / 1.012 -> the fast ones follow the state allocation (m6, m5
  allocated first). The ~1.8% D1K effect is DATA placement of the small, hot synchronization buffers (claim counters,
  sentinel-polled z / ssp / inter), not code placement. Production allocates its state wherever the caching allocator
  puts it (prepare), so the scored D1K may run in a slow placement. Narrowing to one buffer type: sub_d1ordE (ctrl
  forward, others reversed), sub_d1ordF (inter / zbuf forward, ctrl / ssp / trace reversed), tools/mkd1ordX.py.
- Per-buffer placement (tools/mkd1ordX.py): sub_d1ordE (ctrl forward, inter / zbuf / ssp / trace reversed) and
  sub_d1ordF (inter / zbuf forward, ctrl / ssp / trace reversed) both make the REVERSED-pass tags fast (m3 / m4 1.019 /
  1.017 and 1.022 / 1.018): the common buffers are ssp and trace; TR() is a no-op in production builds, so the ~1.8% D1K
  effect is the placement of ssp ([2][8][256] floats, sentinel-polled by ~128 combining CTAs, 8 lines per route each
  round: the lines' L2 slices decide the poll congestion).
- D1_SSPR=R (tools/patch_d1sspr.py): R replicas of ssp (the reducer's lanes 0..R-1 store the m-tile's value into each;
  combine CTA b polls replica b % R; the parity reset covers all; the host allocates 16 x 4096 floats). sub_d1ordG
  (local native, 240 reps, ratios vs an unreplicated u1): SSPR=4 at positions 2 / 3 / 5 x1.018 / 1.019 / 1.019, SSPR=8
  x1.024, unreplicated u2 x1.005: replication is a deterministic ~2% D1K gain (E=2 23.78 -> 23.10 us), whatever the
  placement. Candidate sub_v285 = v277 + D1_SSPR=8 (validation running); grid-80 check sub_d1ordH.
- SSPR confirmation (sub_d1ordH, 240 reps, ratios vs unreplicated u1): native s8 1.020, s16 1.027, s8b 1.020, u2
  (unreplicated null) 1.001; grid 80 s8 1.005, s16 1.007, s8b 1.009, u2 1.004 (grid 80 has 80 combining CTAs instead of
  128: less congestion, smaller gain; for this effect the 132-SM native run is the H200 proxy). Candidate sub_v285 =
  v277 + D1_SSPR=16 (validation running). Next: WBREP (W-path grid barrier through replicated flags, sub_xlab105).
- WBREP (tools/patch_wbrep.py, -DOKC_WBREP=R: W grid barrier released by the last arriver into R flag lines, CTAs poll
  replica b % R; sub_xlab105 with a NULL control): grid 80 nul +0.14%, wb4 +0.46, wb8 +0.39% vs base (vs nul +0.3 /
  +0.25); native nul +0.64, wb4 +0.91, wb8 +1.02% (vs nul +0.27 / +0.38). Dead: the barrier poll is not congested
  (FWARM's dry pass staggers the pollers). The W-path module bias (nul vs base) is +0.14% (grid 80) / +0.64% (native):
  today's XFIRST / EARLYW / FINREL natives (+0.4..+0.9%) are ~neutral after it, still no gain.
- A-path placement (tools/mkaord.py: 4 independent copies of the A state, ctrl in reversed / forward order, production
  b8 / b32 modules, judge-like routings, paired 200 reps, local native): bs8 0.998-1.001, bs16 0.999-1.000 in both
  orders: no placement sensitivity; the A path's control line (C_CNT1 / C_CNT2) is not a hot spot. The hot-line effect
  was specific to D1K's ssp (all 128 combining CTAs polling the same 8 lines per route).
- sub_d1ab6 (local native, 300 reps, on the SSPR=16 base v285): null 1.0000 (the module / placement bias is GONE with
  SSPR: it was the ssp placement), CWARM2 1.0000, NCW16 1.0056, PMAX16 (combine poll backoff cap 16 ns) 1.0031. NCW16
  (lab172 H200 0.984 on the biased base) and PMAX16 are small local gains; candidate v286 = v285 + NCW16 + PMAX16.
- D1K end-game traces with / without SSPR (scratch/d1k_test_sspr.py --trace, WEND + EGPROF, one replay each, local): E=2
  last reduction -> combine end 1.85 us (base) -> 1.15 us (SSPR=16); kernel medians 23.09 -> 22.27 us. The remaining
  tail: units-done spread ~2.5 us (H100), reduction ~0.3-0.5 us, combine ~1.1 us.
- sub_v286 = v285 + D1_NCW16 + D1_PMAX=16: VALIDATED (hybcheck 96/96, freshstress 0 / -5 / 3 x300, heldout 32/32).
- W-path placement (tools/mkword.py: 4 copies of the external kernel's scratch, production MAIN module, paired 60 reps,
  local native): bs128 0.997-0.998, bs256 0.996-1.001 vs copy 0: no placement-sensitive hot buffer in the W scratch. The
  hot-line effect is D1K's ssp only.
- Carveout probe (tools/mkcarve.py, D1K graph replay after the judge-style flush; 300 reps each, interleaved): A (as the
  judge) 27.36 us, B (a 227 KB-smem dummy kernel first) 27.46, C (a no-smem dummy kernel first) 27.50; paired A/B
  1.0000: no shared-memory carveout reconfiguration cost in the timed region. Dead.
- D1K knob re-sweep on the SSPR base (tools/mkd1ab.py, null-controlled, 300 reps; sub_d1ab7-9): native H100 ENDX=4
  +1.1..+1.8%, DEPTH0=3 + ENDX=4 +1.6%, DEPTH0=3 +0.8%, DEPTH=3 +0.4%, ENDX 6 / 8 -0.5 / -1.9%, ENDD=2 -0.7%, NCLAIM=2
  -3.8% (null 0.999-1.003). Under grid 80 (H200 per-SM bandwidth): ENDX=4 -0.1%, +DEPTH0=3 -0.15%, ENDX 5 / 6 / 8 -0.9 /
  -1.5 / -3.5% (null 1.000): the end zone (one stage in flight per CTA) is bandwidth-starved at the H200's per-SM rate,
  as lab167 (ENDX=3 0.999) said. The H100 end-zone gain does not transfer: D1K knobs stay.
- D1_PAIR (tools/patch_d1pair.py, needs D1_NCW16): D1K work items of two units (consecutive queue units, same expert /
  kind), 16 consumer warps each decoding its 256 K of BOTH units against shared B fragments (stage_mma2), one post /
  claim / reducer pass per item (reducer lanes 16-31 = the second unit). 93 registers, STACK 0, 0 mismatches. sub_d1ab10
  (300 reps, null-controlled): native H100 pair (NSLOT 4) -2.5%, pair5 (NSLOT 5) -4.8%, pair5d3 -4.9%; grid 80: pair
  -10% (4 slots = 2 items: in-flight bytes oscillate, the stream starves), pair5 +0.25% (E=2 -1.4, E=3 +1.5, E=4 +3.3,
  E=5 +3.2%), pair5d3 +0.6% (E=2 -0.5, E=3 +1.8, E=4 +3.8%), ncw16 +0.8%. The body gains where the consumer bounds (E >=
  3 under emulation) but the 2-unit start / end granularity costs at E=2 (51% of bs-1 routings). Candidate next step
  only if the H200 shows the body gain: unpaired static start + end zone (mixed items).
- D1_PAIR follow-ups (sub_d1ab11 / 12, local dry runs of the H200 lab): all variants 0 mismatches; grid 80 pair5d3
  +0.8..+0.9% (E=2 -0.1, E=3 +1.8, E=4 +3.1%) reproducible; ENDX=1 (end zone in items = production's units) -0.5% grid
  80 / -3% native; D1_NSTAT=1 (one static item) = NSTAT 2. The E=2 deficit is not the end zone or the static start.
  COMB1 on the SSPR base: -2.2% grid 80, -5.5% native (dead: the replicated ssp combine is better). ncw16 alone
  +0.8..+1.3% (grid 80), +0.4..+0.95% native (in v286).
- D1_NSTAT (static queue entries per CTA before the first claim; tools/patch_d1pair.py adds it, default 2): sub_d1ab13
  native s4 / s6 / s8 -0.2 / +0.2 / -0.9%, grid 80 +0.4 / +0.25 / +0.25% (null 1.000): claims are not the D1K limiter at
  either rate (as NCLAIM said). ncw16 again +0.4% native / +1.1% grid 80.
- D1_PAIRSEQ (tools/patch_d1pair.py): paired items, but unit A's math starts when A lands and B's full wait moves after
  it (sequential stage_mma, shared B fragments, one post / claim per item). sub_d1ab14 grid 80: q5d3 (NSLOT 5, DEPTH 3)
  +2.6% (E=2 +1.5, E=3 +3.3, E=4 +4.7%), q4 (NSLOT 4) +1.9%, q5 +1.5%, interleaved p5d3 +0.9%, ncw16 +0.7%; native q5d3
  -3.8% (H100 DRAM-bound at 132 SMs). D1_NOMMA (timing only, no decode / MMA) bounds the consumer: native +7.5%, grid 80
  +13.1% faster. H200 verdict: sub_d1ab11 (null / ncw16 / pair5d3 / q5d3 / nomma) at 00:01 Nov 4.
- sub_xlab106 (W path EPI0 bound, timing only, local native dry run): epab -0.35% total (bs256 -0.8, bs128 +0.5%), nul
  +0.9%: locally nothing; the H200 (consumer-bound at bs256) runs it at 00:02 Nov 4.
- PAIRSEQ tuning (sub_d1ab15, grid 80, null 1.000): q5d3 +2.6% again (E=2 +1.5, E=3 +3.4, E=4 +5.0%), DEPTH 4 +2.5%,
  NRED 2 +2.2%, NSLOT 4 + NRED 2 +1.4%; native all -3.5..-5.4%. q5d3 = D1_NCW16 + D1_PAIR + D1_PAIRSEQ + NSLOT 5 + DEPTH
  3 is the H200 candidate: sub_v290 = v289 + q5d3 (hybcheck 96/96).
- PAIRSEQ end / depth (sub_d1ab16, grid 80): ENDD=2 +3.0% (E=2 +1.8, E=3 +4.1, E=4 +5.2%), DEPTH0=4 +2.65%, q5d3 +2.5%,
  ENDX 1 / 3 +1.9 / +1.5%; native all -2.5..-6.9%. sub_d1ab11 final for the H200 (00:01): null, ncw16, q5d3, qendd2,
  qd04, nomma.
- APAIRSEQ (tools/patch_apair.py + -DAPAIRSEQ with NCW16_A: the A path's paired units decoded sequentially by 16 warps,
  same stage_mma code twice; producer-marked pairs as v238). judge_local grid 80, same-run paired (100 reps): NCW16
  alone bs16 -0.63 / bs8 +0.71%, APAIRSEQ +0.74 / +1.78% (worse). The D1K pairing gain does not carry to the A path (its
  run loop stays at its code-size optimum). Dead; pairing stays D1K-only.
- sub_xlab107 (W path DQ0 bound, tools/patch_dq0.py, TIMING ONLY: no FP4 decode / scale multiplies, wgmma kept):
  measures the decode's share of the H200 W time per batch size (Nov 4 check).
- D1K end chain at E=2 (local traces: dev/d1k_test.py prod SSPR, sub_d1diag1 / sub_d1diag2 dry runs): the last expert's
  phase-1 B (inter half 1, produced by the LAST W13 units of the queue) lands ~3.3 us after the first phase-1 units
  start (lastB med 18.2 vs ph1 15.0 us); the only independent work after the last W13 unit at E=2 is W2(e0) (256 units,
  ~2 us), so the last expert's W2 waits ~1 us (E >= 3 has W2(e0..e_{E-2}) = 512+ units: covered). The B latency is the
  aux warp's sentinel polls, each queued behind the SM's 72-108 KB of in-flight weights (~2 us / poll). Paired build
  (sub_d1diag2): the K-half-1 consumer warps (8-15) finish ~1.2 us after warp 0 at the end (prod: 0.3 us). Candidates:
  pipelined B polls (two in flight, like CPOLL2), K-quarter W2 units for the last expert (needs a cross-CTA W2
  reduction); H200 sizes it (d1diag1 / d1diag2 stamps).
- sub_d1diag2.py (mkd1diag on sub_v290 = paired D1K; WEND stamps of warps 0-3 / 8-11 so both K halves show): local dry
  run OK. Candidate for a Nov 4 check if d1ab11 favours q5d3.
- D1_BPIPE (tools/patch_d1pair.py; the aux warp's phase-1 B sentinel polls with two poll sets in flight, volatile
  ld.global.cg): sub_d1ab18 native bp64 +0.4 / bp256 +0.2%, grid 80 +1.0 / +1.2% (E=2 +1.0..+1.2, E=3 +0.9..+1.2%); on
  top of q5d3 nothing (+0.0%). sub_d1ab11 (H200, 00:01) final: null, ncw16, n16bp (NCW16 + BPIPE 256 = the fallback if
  pairing loses), q5d3, qendd2, nomma.
- judge_local bs1 (200 reps, with SGLang, judge-style mean-of-ratios speedups; same-process modules): grid 80 v277
  2.927x | v289 2.910 | v293 (q5d3 pairing) 2.991 | v294 (BPIPE 256) 3.010; native 3.232 | 3.248 | 3.102 | 3.221. Among
  the SSPR builds (placement-proof; v277's unreplicated ssp makes its comparison placement-dependent): BPIPE -2.7% time
  g80 / +0.6% native, pairing -2.7% g80 / +4.7% native: BPIPE is the low-risk D1K step.
- judge_local bs32 grid 80 (100 reps): v281 (bs17-32 -> b0) +1.62% vs v277 (W32): the emulator favours W32 (native plab2
  favoured b0 by 2.7%); the v281s / v289s vs v277s / v293s / v294s and plab2 decide.
- DMASK (tools/patch_dmask.py, -DOKC_DMASK=1: the W x producer polls a phase-B job's 16 doneAs counters with four vector
  acquire loads and caches the completed stages instead of one acquire per stage): STACK 0 (MAIN + W32), hybcheck 96/96;
  judge_local (60 reps, same run) grid 80 bs32 +0.12 / bs128 -0.51 / bs256 -0.03%, native +0.6 / +0.4 / +0.5% (= the W
  module bias): the per-stage phase-B polls are not a limiter. Dead.
- D1_BPIPE on the NCW16 + PMAX 16 base (= v286 / v294's D1K; sub_d1ab19, null 1.000-1.002): grid 80 bp32 +3.87%, bp128
  +3.80, bp256 +3.62, bp512 +3.64% (E=2 +2.7..+3.1, E=3 +4.2..+4.9, E=4 +4.3..+5.0%) vs ncw16 alone +0.9%; native bp32
  +0.56, bp128 +0.09, bp256 -0.14, bp512 -1.46%. NCW16 + BPIPE beats the paired q5d3 (+2.6%) under emulation and stays
  neutral natively: v294 (BPIPE 256) is the main D1K candidate; BPIPE 32 for the next build.
- sub_d1ab20 (PMAX 16 + NCW16 base, grid 80 / native): bp32 +3.5 / +0.7%, bp32 + ENDX 3 +3.6 / +1.0%, bp32 + DEPTH 3
  +3.45 / +0.3%, q5 pairing +3.1 / -4.4%, pairing + bp32 +3.6 / -4.2% (no stacking). BPIPE is the robust D1K step; next
  build candidate: NCW16 + PMAX 16 + BPIPE 32 (+ ENDX 3).
- sub_d1diag3 (mkd1diag on sub_v295 = NCW16 + PMAX 16 + BPIPE 32 + ENDX 3; WEND stamps of both K halves), local native
  E=2: units done 19.42 / 19.97 / 20.83 (prod v285 19.10 / 20.48 / 21.70), red max 21.41 (22.05), comb end 22.43
  (23.04): the end spread and tail shrink ~0.6-0.9 us. Scheduled for the H200 at 00:04 Nov 4.
- D1_PPOLL re-test on the v295 D1K config (sub_d1ab21; PPOLL needs -U D1_CPOLL2 / CPOLL3 / CHOIST: its 'else' branch
  scoped their declarations; tools/patch_d1pair.py hoists rowk for PPOLL + CHOIST but cp2 still collides): pp32 / 64 /
  128 -3.8..-4.5% native, -3.5..-3.9% grid 80 vs prod: PPOLL is genuinely worse (lab167 was not just the placement
  bias). Without CPOLL2/3/CHOIST the v295 config loses its gain (nocp +0.3% vs v295 +3.2% g80). v295 config vs prod:
  native +1.3%, grid 80 +3.2%.

## Part 34b (Nov 3, 16:00- UTC): H200 runs
- Scored (per-shape speedups; d1 / d16 / d32 / v1 / v16 / v32): v277s 2.4472 (3.331 / 2.065 / 1.705 / 2.307 / 2.663 /
  2.980) | v281s (bs17-32 -> b0) 2.4516 (d32 1.648) | v283s (EPIPK + EPIRCP) 2.4811 | v285s (SSPR) 2.4535 (d1 3.450) |
  v286s (SSPR + NCW16 + PMAX16) 2.4421 (d1 3.391) | v289s (v286 + EPIPK + b0) 2.4378 (d32 1.642) | v294s (v287 + BPIPE
  256) 2.4570 (d1 3.387) | v295s (v287 + BPIPE 32 + ENDX 3) 2.4559 (d1 3.392) | v296s (v285 + EPIPK / EPIRCP, W32)
  2.5123 (3.438 / 2.148 / 1.743 / 2.339 / 2.731 / 3.058).
- Per-shape means over identical code: d16 (A path, 8 runs) 2.087 +-1.2%, v1 2.294 +-1%; d32 W32 1.704 (3 runs) vs W32 +
  EPIPK 1.719 (3) vs b0 1.645 (2): b0 is OUT (-3.5%), EPIPK +0.9% d32 / +0.3% v16 / +0.5% v32. d1: old D1K 3.331 / 3.448
  / 3.430, SSPR 3.450 / 3.438, SSPR + NCW16 + PMAX16 (+- BPIPE) 3.387-3.394 (4 runs, tight): the grid-80 D1K gains
  (NCW16 +1%, BPIPE +3.5%) do not show on the H200; NCW16 / PMAX16 may cost ~1.5%. sub_d1ab11 (00:01) decides precisely.
- AXDEF (tools/patch_axdef.py, -DOKC_AXDEF=1): phase-A split shares issue their count atom.acq_rel at the share's end
  (after their red.adds + a warpgroup barrier) and read the result at the deferred flush (kind 4), so the ~2 us round
  trip overlaps the next segment's first stage. STACK 0 (MAIN + W32), hybcheck 96/96, freshstress bs32 / 128 / 256 /
  bs33 / bs257 clean. judge_local vs v296: grid 80 +0.3 / +0.4 / +0.9%, native +0.15 / -0.2 / +0.4% (local neutral;
  EPIPK was too and won on the H200). H200: sub_xlab109 (nul / axdef / dmask / axdef + dmask) at 00:07.
- sub_xlab108 (v296 base: nul / XL2=1 / XL2=2 / MS1X4) at 00:06.
- Nov 4 queue (all validated / dry-run): checks 00:00-00:09 = plab2, d1diag1 (+ B-handoff stamps), xlab98, xlab96,
  d1ab11, xlab105, xlab106, xlab107, d1diag3, d1ab22 (NSTAT / DEPTH 3 / PERM 1), xlab108 (XL2, MS1X4), xlab109 (AXDEF,
  DMASK), xlab110 (RWARM, EARLYW + GLW); run 00:08 v297s (v296 + AXDEF + DMASK + WBREP 8 + MS1X4 + XL2). Spare validated
  candidate: v298 (v296 + EARLYW 2 + GLW + RWARM). tools/labsum.py summarizes the lab logs.
- Remaining structural losses (not addressed): A path W13 -> W2 handoff (~5 us GPU-wide DRAM dip at d16, lab137), D1K
  E=2 last-expert B handoff and the global-ssp tail chain (1.7-2.1 us), W path hot-expert re-decode (bs256).
- AXDEF=2 (tools/patch_axdef.py mode 2: the phase-A split count issued at the deferred point FCI 3 as before, its result
  read at the first stage's commit group 7): STACK 0, hybcheck 96/96, freshstress clean; judge_local grid 80 +0.43 /
  +1.26 / +1.06% (bs32 / 128 / 256): worse. Mode 1 (issue at the share's end) was +0.3 / +0.4 / +0.9%. The FCI comment
  explains mode 1's risk (the release waits for the just-issued red.adds); mode 2's extra barrier and the later finisher
  epilogue cost more than the hidden round trip. Both parked unless xlab109 (mode 1) wins on H200. (Escaping pitfall:
  '\n' inside a patch tool's triple-quoted replacement must be written '\\n'.)

## Part 35 (Nov 3, 18:20- UTC): fat/skinny time-sharing (refuted)
- MoE gains reach the overall rank only through the decode layer's embedded copies (our kernel for T <= 32, the external
  WGS MAIN for T > 32; they ported EPIPK / EPIRCP and confirmed it in-layer on the H200).
- Nearby shapes (local judge, 40 reps, v296 vs SGLang): bs2 2.45, 3 2.38, 5 2.16, 9 1.95, 12 1.81, 20 1.60, 24 1.61, 33
  1.29, 48 1.32, 64 1.62, 96 1.64, 160 1.97, 192 2.28, 320 2.25, 384 2.24, 385 2.26, 512 2.17: nothing below SGLang;
  weakest just past the W32 -> MAIN switch.
- Every scored shape's captured graph has exactly one kernel node (scratch/graphnodes.py): no hidden launch cost.
- H200 lab effective bandwidth vs the hottest expert (touched bytes / raw graph us): bs256 max 256 tokens 2.89 TB/s vs
  max 74-86 3.41-3.49; bs128 max 122 3.46 vs 40-52 3.62-3.74. Model (scratch/mixmodel.py: per-stage H200 in-kernel
  times, balanced) reproduces the judge's bs256 time (203.5 vs 202 us with ~25 us of pauses) and predicted that
  time-sharing fat (N >= 33) and skinny stages on every CTA (stream kept busy during fat stages) would gain 9-15% at
  bs256 / 5-7% at bs128.
- REFUTED (scratch/wgsts.py = bench/wgsrep.py with a time-shared pattern: every warpgroup runs 1 hot N64 stage per k
  cold N8 stages, two accumulator sets, x slices sized per stage; PIPE=1, weights from DRAM at grid 86): mix 1:2 / 1:3 /
  1:4 / 1:6 = 2456 / 2349 / 2320 / 2283 cycles per stage vs homogeneous 2096 / 2036 / 2000 / 1959 (+15..+17%; static
  data +24..+27%). The cold stages run ~35% slower once interleaved with hot ones; ptxas injects warpgroup.arrive fences
  (C7519) in the mixed loop (none in the homogeneous build). Neither co-residency (wgsmix, Nov 2) nor time-sharing pairs
  hot and cold W work profitably: the hot-expert excess at bs256 stays.
- Idea parked (not built): W-path stream-K split shares between adjacent CTAs c / c + 1 handed over through DSMEM (2-CTA
  clusters, st.async / red.async to the finisher's smem with mbarrier::complete_tx) instead of red.add +
  red.release.gpu: the sender would not stall on the GPU-scope release (which drains the SM's in-flight weight TMAs,
  ~1.5-3 us per flush on the H200), the finisher waits on a local mbarrier. Risks: cluster launch may leave SMs idle on
  GPCs with odd SM counts (each idle SM costs ~0.75% of the stream); DSMEM pushes still queue behind the receiver's
  in-flight bytes ([[sm-response-queue]]). Only worth building if xlab109 (AXDEF) shows the flush round trip matters.
- sub_d1ab25.py (mkd1ab on v296: null, q5d3 = NSLOT 5 + DEPTH 3, q5d4, q4d4 = DEPTH 4, n16q5d3 = NCW16 + NSLOT 5 + DEPTH
  3; no pairing): local native 300 reps 0 mismatches, all x0.997-1.002 (the H100 is DRAM-bound for D1K). For an H200
  slot if d1ab22's dep3 / d1ab11's nomma say the D1K stream or consumer is the limiter.
- Grid-80 calibration of the W flags, one at a time on v296 (judge_local, 100 reps, paired, bs32 / 128 / 256 time
  change; scratch/cal/g80_a.log, g80_b.log): AXDEF +0.45 / +0.54 / +0.78%, DMASK +0.18 / -0.05 / +0.18, WBREP 8 +0.43 /
  +0.13 / +0.19, MS1X4 -0.63 / -0.10 / -0.22, XL2 +0.02 / +0.11 / -0.11, start trio (EARLYW 2 + GLW + RWARM) +0.40 /
  +0.24 / +0.41% (grid 80 overstates start-up changes). Same-code noise between the two runs ~0.3%. Compare with the
  H200 labs (xlab105 / 108 / 109 / 110) to calibrate grid 80 per mechanism.
- Judge sensitivity from v296s's own replays (profiles/sub_v296.13864cf3748741c8.json, mean of (B - ov) / (ours - ov)):
  1 us off every replay raises d1 +4.68%, v1 +1.70%, d16 +1.20%, d32 +0.88%, v16 +0.59%, v32 +0.50% (geomean / 6); 1%
  off every replay +1.01% on each. d1's 1 us = +0.78% geomean: D1K's ~4 us excess over its ideal (stream at the ~33 GB/s
  per-CTA TMA-ring rate ~0.9 us, end spread ~1, tail ~1-1.5, start ~0.5-1) is the largest prize left. The d1ab labs
  print per-E medians: knobs that win only at E = 2 (51% of d1 replays) can be selected at run time by E.

## Part 36 (Nov 3 22:00 UTC -)
- Layer routings (decode layer's in-layer histograms, scratch/layer_route_hist.json: one hot expert takes 70-85% of the
  tokens at T 16/32, 40-50% at T 128/256, then 1-2-token experts) on every MoE path (scratch/layerroute.py, 40 reps,
  cold L2; time change vs our A path, lower is better): native H100: v1 w32 +16..+19%, main +15..+18, ownfull +3.5..+3.8
  | d16 w32/main +12..+13, ownfull +13..+20 | d32 w32/main -1.9..+1.4, ownfull -2.9..+3.6 | v16/v32 main vs own full
  +3.4..+4.1 grid 80:     v1 w32/main +10..+13, ownfull +5.6..+6.2 | d16 w32 -0.6..-1.0, main -1.3..-1.5, ownfull
  +1.2..+1.4 | d32 w32 -12.5..-14.4, main -12.4..-14.9, ownfull -9.7..-11.8 | v16/v32 main -9.6..-11.4 Grid 80 tracked
  the H200 for A vs W at bs16 (judge routing: grid 80 A +6.4% ahead, H200 plab1 +7%). The layer's dispatch (sibling at T
  <= 16, XMOE above) is right; T=16 sits at the A/W crossover (hot expert 11-16 tokens). Our mixed full build (hot
  expert on W units, tail on A units) never beats the best single path.
- H200 verdicts (labs submitted 22:06): xlab110 (v296 base) RWARM -0.32% vs null (bs32 -0.60, bs128 -0.43, bs256 +0.02)
  KEEP; EARLYW2+GLW+RWARM +0.18% neutral; EARLYW3+GLW+RWARM +0.39% drop. xlab105 WBREP +0.16..+0.23% drop. xlab108
  (XL2=1 / XL2=2 / MS1X4) and xlab109 (AXDEF / DMASK / both) CRASHED on the H200 (illegal address during prepare; the 16
  KB output tail was all CUDAEvent warnings, so the faulting variant is unknown; xlab110 on the same base passed;
  locally both pass, also with the baseline prepared first). The layer ran AXDEF in-layer on the H200 without a fault
  (-0.45%). => MS1X4 / XL2 / DMASK need a crash-safe H200 test (sub_v300a).
- D1K on the H200 (paired, 300 reps, E=2/3/4): NSTAT=9 x0.991/1.012/1.015 (helps E>=3, LOSES at E=2 which dominates the
  judge's mean ratio -> drop), PERM=1 x1.011/0.996/0.997 (E=2 +1.4% vs null: keep), DEPTH=3 x0.999/1.000/1.001 (deeper
  ring neutral), NSTAT6+DEPTH3 x0.974/1.006/1.010; pairing q5d3 x0.944/0.971/0.983 and qendd2 -3.2% (dead on the H200
  too); NCW16 x0.993/1.006/1.011; NCW16+BPIPE x0.957/1.010/1.022. BOUND: D1_NOMMA (consumer without its MMAs, wrong
  results) x1.139/1.111/1.094: at E=2 the MMAs cost 2.3 us of 18.6 -> D1K is consumer-bound on the H200; the biggest d1
  lever left is a cheaper per-word dot product (HMMA m16n8k16 wastes 7/8 of N at bs 1). Both D1K labs exceeded prepare's
  300 s on the H200 (6 variants): keep D1K labs to <= 4 variants.
- A-path ring depth (tools/mkalab.py, sub_alab1: DEPTHF 2 vs 3 vs 4 on the A-only builds): DEPTHF=3 DEADLOCKS locally
  after a sequence of J8/J16/J4/J12 calls on the first layer routing (also with per-variant buffers); production flags
  (nul) never hung. Not submitted. Locally (H100) df3/df4 are +0.5..+1.5% slower.
- 23:00 scored runs: v300as (v296 + MS1X4), v312s (v296 + RWARM + D1K PERM=1). Reading of the NOMMA bound: +9.4% of it
  is the H200's tensor-op clock cap (1.98 -> 1.81 GHz when tensor ops and streaming coexist; NOMMA has no tensor ops),
  the rest the HMMA issue cost. A tensor-free bs-1 dot product (FFMA on fp32-converted weights, scale per 16-block after
  the sum) needs ~17-18 instructions per word vs 13.8 now: ~1.25x the consumer work for 1.094x the clock -> a net loss
  unless the decode gets cheaper. Not pursued.
- D1_RTE (tools/patch_d1rt.py, needs patch_d1pair): D1K knobs chosen per call from E (distinct local experts, known on
  the device after the routing): E <= 2 -> PERM=1, NSTAT=2 (static entries per CTA); E >= 3 -> PERM=37, NSTAT=9. Why
  NSTAT=9 lost at E=2: U = 768 E units, so at E=2 (11.6 units per CTA) 9 static entries make all of phase 0 static (no
  dynamic balancing); at E >= 3 the claims' cost dominates. Validated (sub_v314: 96/96, 7 x 100 stress, held-out); H200
  paired lab sub_d1ab26 (prod = RTE vs null / b296 / p1only / s9only) submitted 23:22.
- Nov 3 23:00-23:30 scored runs (distinct validated candidates): v300as (MS1X4), v312s (RWARM + PERM1), v311s (RWARM +
  MS1X4 + PERM1), v307s (RWARM + MS1X4), v313s (RWARM), v302s (PERM1), v314s (RWARM + D1_RTE), v315s (RWARM + MS1X4 +
  D1_RTE), v316s (D1_RTE).
- compute-sanitizer memcheck (local, scratch/sancheck*.py): production v296 and v300a (MS1X4) are clean at bs32 (W32),
  bs128 and bs256 (MAIN): 0 errors. With PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True memcheck reports "Invalid
  __global__ read of size 36864" in wgs_wproducer (cuda.cu:2005); those addresses lie INSIDE the WGS copy w[12] and each
  read crosses a large-page boundary: an artifact of expandable segments (separately mapped chunks), not an overrun. =>
  the H200 xlab crashes (106 / 108 / 109) are not explained by an out-of-bounds read in the production W paths; suspect
  the lab harness (variant builds at bs32 on MAIN-type builds / shared scratch).
- ROOT CAUSE of the H200 xlab crashes (106 / 108 / 109): a use-after-free in the lab HARNESS (tools/mkxlab.py, also
  mktablab / mklab_m8): each variant's out = torch.empty(...) was allocated outside the captured fn and only bound as a
  default argument; the next variant rebinds out, the previous buffer is freed, and that variant's graph keeps writing
  into it during the timing replays. Locally the freed blocks stay inside cached segments (silent); memcheck flags
  moe_fused's final-pass store (cuda.cu:3155) once segments move, and on the H200 it sometimes hits unmapped memory ->
  illegal address. Proof: memcheck on the nul-only lab: errors; same lab with graphs[tag] = (g, err, out): 0 errors.
  Fixed in mkxlab / mktablab / mklab_m8. Production allocates out inside the captured kernel_fn (graph pool), so the
  scored runs were never exposed. => the MS1X4 / XL2 / AXDEF / DMASK / EPI0 labs need a rerun.
- Nov 4 07:10 (instance restarted overnight; okc container restarted; pollers re-run): all 16 jobs passed. Scored: v300a
  2.4689, v312 2.4570, v311 2.4585, v307 2.4452, v313 2.4599, v302 2.4628, v314 2.4598, v315 2.4975, v316 2.4537
  (tools/runfactor.py: every component within +-1 s.e. at run level). Labs: xlab108f (fixed harness) MS1X4 +0.32% /
  XL2=1 +0.31% / XL2=2 +0.93% (all drop); xlab111 (v315 base) turning MS1X4 off -0.22%, RWARM off -0.13%, both off
  -0.20% -> MS1X4 dead, RWARM neutral; xlab106f EPI0 bounds epa -1.59% / epb -1.05% / epab -1.97% (bs32 -4.1%, bs128/256
  -1.3%): the W epilogue is worth at most 2% (4% at bs32). D1K: d1ab26 prod (RTE) vs v296 D1K x0.991 / 0.989 / 0.990 at
  E=2/3/4 (+0.7..+1.0% d1, null x0.995..0.998); s9only (PERM 37 everywhere, NSTAT 9 at E>=3) = prod (x1.002 / 1.001 /
  1.000): PERM at E=2 is noise, the gain is NSTAT 9 at E>=3. d1ab27 NSTATHI 6 / 12 neutral, 16 worse (-0.8%); d1ab28
  E<=2 NSTAT 1 / 3 / 4 within +-0.4% (noise). A path alab2 DQ_PER_CTA 3 / 10 / 16 vs 6: within +-1% (dq10 J
  -0.25..-0.56%, L +0.1..+0.2%): noise level.
- W32 on the decode layer's d32 routings (scratch/sub_w32prof.py: mkxlab W32 + DEBUG + USEG, inputs from the layer's d32
  histograms; local H100 grid 80, medians over CTAs): routed 2.0 us, x gather released 4.6, first weight TMA 5.4, first
  consumer stage 8.2; A done 70 (64-73); B done 101 (99-104); barrier 105.0; final 105.5; end ~108 vs ~85 us byte floor
  (9 experts). wg0: stages 84.6 | wait1 3.9 | epi 1.9 | flush 5.2 | gap 3.8. Fixed blocks: ~8 us start (routing + gather
  before any weight request; EARLYW already lost on the H200), ~6.6 us end (B-done spread + post-barrier final).
  Suggested to the layer: drop XMOE's final pass + barrier and do the per-route norm / combine in their unpooler.
- XPREP sizing for the decode layer (scratch/layer/build_xpre.py: runtime p.xpre via scratch[4] = an okc::Smem routing
  image + jof[]; skips route / jrow / gather / xready wait; okc_prep = one-CTA image builder; scratch/xpre_bench.py on
  the layer's histograms, outputs bit-identical): XMOE_pre saves d32 0.66-0.96 / v16 ~0-0.27 / v32 1.9-3.1 us (native /
  grid 80); okc_prep alone ~1.7 / 2.9 / 4.1 us of kernel. DBG: XMOE_pre's join at 1.8 us (vs 4.6) but the first weight
  TMA only 4.1-4.6 (vs 5.1-5.4), uniformly over CTAs: the weight producer's loop code is cold at launch (~2.5 us of
  i-fetch after the join; today hidden by the gather). A 32-lane wgs_ranges did not help. => the W path's first ~4-5 us
  are code-fetch + routing/gather bound; dropping the routing work alone buys ~1 us. Not integrated by the layer.
- Nov 4 morning: memcheck pass on the layer's final47 for them (scratch/layer/memcheck_final47.py; local_start
  precomputed outside the sanitizer; kernel calls only): everything except attn_kernel clean on all 25 cases;
  attn_kernel clean except test 6 (B33 full: st.async self-store in a 1-block cluster, a sanitizer artifact per the
  layer). v321 = v296 + D1_RTE NSTAT only (2 at E<=2, 9 at E>=3, PERM 37): VALIDATED. D1K end zone (local native,
  paired): ENDX 3 x1.016 / 1.010 / 1.007 (E=2/3/4), ENDX 4 x1.009 / 1.009 / 1.002, ENDX 1 x0.971 / 0.987 / 0.993; ENDD 2
  loses at E=2 (x0.987). tools/patch_d1rt.py now also takes D1_ENDXHI (end zone for E > D1_RTE). H200 labs: sub_d1ab29
  (ENDX 1/3/4), sub_d1ab30 (ENDD); scored v321.
- Nov 4 ~10:00 H200 d1ab29 (v321 base, D1K end zone): ENDX 1 / 3 / 4 vs 2: x0.989 / 0.995 / 0.993 at E=2 (null x1.005),
  all-reps -0.21 / -0.38 / -0.60% -> ENDX stays 2. The H100's +1.6% (endx3 at E=2) did not transfer, again. H200 labs:
  alab3 (A path DEPTHF_W), d1ab30 (ENDD), d1ab31 / d1ab32 (D1_FIRSTSPLIT 1 / 2, tools/patch_d1first.py). Prebuilt +
  validated finals (tools/mkfinal.py): v321 (per-E NSTAT), v326 (+ DEPTHF_W), v323-v325 (with ENDX 3: now out). v322
  hardened (11 x 300 stress + 17 nearby shapes) before ENDX failed.
- H200 d1ab30 (ENDD): ENDD 2 -0.58%, ENDX 3 + ENDD 2 +0.07%, ENDX 4 + ENDD 2 -0.73% -> the D1K end zone stays (2, 1).
- H200 alab3 (A path DEPTHF_W = no in-flight cap in A-only phases) TIMED OUT in the J16 (b32 MPASS) timing replays after
  both variants captured (the local dry run ran every case): the uncapped A path deadlocks on the H200 (like DEPTHF=3
  locally). The cap stays; never ship DEPTHF changes in the A-only builds without an H200 stress.
- H200 d1ab31 (D1_FIRSTSPLIT: the CTA's first unit as 8 per-warp 4.6 KB TMA pieces on own barriers): x0.979 / 0.982 /
  0.981 at E=2/3/4 vs null x0.993 / 0.995 / 0.994 -> -1.3%, dead (small copies at the start-up burst cost more than the
  per-warp early start saves; the TMA copy-granularity lesson again). Final MoE candidate = v321 (v296 + per-E NSTAT):
  scored v321s 2.4730; scored runs with the new D1K average d1 3.416-3.425 vs 3.386 for unchanged D1K (+0.9-1.1%).
- H200 d1ab32 (FIRSTSPLIT 1 vs 2 on v321): x0.985 / 0.986 / 0.990 and x0.971 / 0.974 / 0.978 (E=2/3/4; null x0.997):
  more first-unit pieces lose more. D1K start-up split is dead.
- Layer robustness pass (Nov 4 midday, their sub_final48x copy at scratch/layer/, driver scratch/layer/sanlock48.py: one
  process, /work/.gpu.lock taken in-process around prepare and each case, own-kernel regex filter with mangled
  substrings): synccheck 0 real errors on d1/d16/d32/v1 s+f and tests 6-9. Two tool-model false positives, both of which
  make the tool kill the kernel: (1) "Divergent thread(s) in block" = converged warps meeting the same named barrier at
  different PCs (WGS WS_JOIN in wgs_xproducer; repro scratch/sync/bar_pc.cu), (2) "Missing wait" = a thread arriving on
  mbarrier phase N+1 without waiting on phase N even when a block barrier proves N complete (attn8g3 idx_bar prologue;
  repro scratch/sync/mbar_mw3.cu; a plain producer/consumer ring is not flagged, mbar_mw2.cu). racecheck could not
  finish the layer's prepare() in 8 min (synccheck: 10 s); dropped. MPASS same-CTA second pass for the layer: not built
  (A path consumer-bound on the H200: the second pass's cost is the re-decode, wherever its bytes come from; A16S /
  A16R, the decode-once forms, lost on the H200).
- H200 xlab112 (v321 MAIN, 9 cases bs64-384, null +0.02%): EPITANH -1.12% (every case -0.6..-1.5%; outputs move 4-5.6e-4
  rel.), GATHV +0.03%, WGSFCI 2 / 4 -0.02 / -0.03%. EPITANH stays OUT on accuracy grounds (tanh.approx's ~2^-11 absolute
  error makes silu's relative error large for negative pre-activations, worse than SGLang's expf-based silu; a
  lower-precision SwiGLU, against the rules' spirit). A cheaper ACCURATE replacement would need one MUFU and <= ~5
  FMA-pipe ops per value (2-step Newton from the magic seed: rel. err 2.2e-4, saves only 2 ops).
- GRP2F (tools/patch_grp2f.py: A-path two-group split fraction GRP2F/8 of the sorted experts in group 1; 4 = the current
  (n + 1) / 2 exactly; all four P sites): judge_local 60 reps bs16 / bs8, native g3 +0.15 / -0.47, g5 +0.06 / +0.34, g6
  +0.36 / +0.61%; grid 80 g3 -0.03 / +0.28, g5 -0.07 / +0.45, g6 -0.47 / +0.38%: noise. Dead.
- H200 xlab113 (v321 MAIN, 9 cases, null +0.05%): FWARM 32 / 96 +0.01 / -0.05% (64 stays), GATHB 16 +6.49%, WGSREORD 0
  +6.12% (every case +3..+8%: phase A's trailing-partial-unit-first order is worth ~6% on W shapes). The W-path knob
  space around production is flat except EPITANH (xlab112).
- v330 = v321 + M:-DOKC_EPITANH=1 (MAIN only), v331 = v321 + W:-DOKC_EPITANH=1 (MAIN + W32): validating. The layer's
  ab318 (check 384e3de5) carries the first H200 number for EPITANH at W32 (d32).
- H200 W-path timelines on v321 (xlab114 W32 bs32 x2, xlab115 MAIN bs128 + bs256; useg builds +2-4% slower): bs32 s41001
  (ne 19): routed 2.3, w-tma0 5.4-5.6, cons-st0 7.4-10.0, A done 88-97, B done 133.6-139.8, final end 140.5-143.6 us; N8
  stages 1.04 (A) / 1.00 (B) us = the DRAM per-SM rate, N32 1.29 / 1.25; per-CTA wg0 budget stages 116.6 | wait1 4.8
  (seg 0 2.8) | epi 2.8 | flush 6.0 (kind 1 0.74, kind 2 1.73 med) | gap 4.5 us. bs256 s31003: stage us by N (A) N8 0.98
  / N16 1.09 / N24 1.16 / N32 1.22 / N64 1.55; budget stages 170.6 | wait1 5.4 | epi 5.6 | flush 7.3 | gap 5.4; A end
  spread 126.4-139.2, B end spread 189.7-199.1 (B duration 55.9-70.0, corr with the CTA's B stage sum 0.91: the phase-B
  cost tables, not phase-A lateness, set the end). Same picture as Nov 3.
- WGS cost tables vs EPITANH (tools/patch_wgstab.py: OKC_WGSA2..8 / OKC_WGSB2..8 single-valued macros, defaults
  unchanged; nvcc splits comma-valued -D flags). judge_local grid 80 on v331t (bs128 / bs256): WGSB N16 108 / N24 118
  -0.12 / +0.16%, WGSB refit to the H200 xlab115 stage ratios (112, 120, 127, 135, 142, 153, 167) +0.24 / +0.50% (refits
  lose, again); WGSA wide-N -3% (wa1: 131, 136, 153, 168, 179, 194, 201) -0.34 / -0.79% and -0.18 / -0.70% (second run,
  100 reps, other seeds), -6% (wa2) +0.95 / -0.08%. Native dry run of sub_xlab116 (v330t + nul / wa1 / wa15 -1.5% /
  wa1b1): wa1 +0.27% (bs384 +2.9%), wa15 -0.16, wa1b1 -0.08% (H100 native is DRAM-bound: not decisive).
- W-path N16 stage loop SASS (v330 MAIN, moe_fused<true>, scratch/sassloop.py on cuobjdump): 293 instructions per 36 KB
  stage per lane (16 HGMMA.64x16x16): decode 218 (LOP3 80, HMUL2 64, IMAD 41, SHF 33 = 13.6 per word), then
  WARPGROUP.ARRIVE 16 (one per RS-wgmma), HGMMA 16, UIADD3 17 (descriptor steps), LDS 5, PRMT 4, SYNCS 3, misc ~10. No
  instruction diet left in the loop: 74% is the DQ7 decode, the rest is one fence + one descriptor step per wgmma. (A
  per-k-block scale applied after the MMA would need scale-d=0 wgmmas + a wait per k-step: serializes.)
- Slow-pipe audit (SASS + line info, Nov 4 afternoon): A path b8 build: the producer's per-unit get_item (and the pool
  claims' a_item) divide the unit index by NMT = NMT1 / NMT2 picked at run time -> a generic unsigned division (I2F.RP +
  MUFU.RCP + F2I + fixups, ~20 of get_item's ~80 SASS) once per 36 KB unit in the producer warp, which shares its SM
  sub-partition with two consumer warps; every other division in the A path, D1K and the W path runs once per CTA / call
  (cta_range, wgs_ranges / wgs_cta_of per split segment). tools/patch_nmtshift.py (NMTSH: j >> 9 / 8; bitwise
  identical): judge_local 100 reps bs16 / bs8 grid 80 -0.52 / -0.38%, native -0.12 / -0.08%. tools/patch_atanh.py
  (ATANH: the A-path W13 epilogue's SwiGLU in the reducer with one tanh.approx): local grid 80 pending; sub_alab4 (v330q
  + nul / nmtsh / atanh / na) for the H200.
- v330s (ee940516, v321 + EPITANH MAIN): 2.4622 (d1 3.473, d16 2.074, d32 1.698, v1 2.300, v16 2.665, v32 2.974) vs
  v321s 2.4730: within the scored-run noise (v1 -1.2% with unchanged A code, d1 +1.5% with unchanged D1K): single scored
  runs cannot resolve +-0.5% effects; the paired xlab112 (-1.12% over 9 cases) is the evidence.
- H200 xlab116 (v330 MAIN base, 9 cases, null -0.10%): WGSA wide-N -3% (wa1) +0.41%, -1.5% (wa15) -0.03%, wa1 + WGSB
  N16/N24 up (wa1b1) +0.53%: the grid-80 gain (-0.18..-0.79%) did NOT transfer; tables stay (fourth time: never retune
  OKC_WGSA / OKC_WGSB from emulation). v332 / v333 dropped.
- **H200 alab4 (v330q A path, paired with nul): NMTSH J8 -1.56%, J16 -3.68%, J4 -2.07%, J12 -3.16%, layer routings L8
  -1.67%, L16 -3.78% (every case faster; J16 s62002 98.9 -> 93.8 us).** ATANH alone -0.57 / -0.64 / -0.22 / -1.01 /
  +0.08 / -0.84%; NMTSH + ATANH only -0.76 / -0.94 / -0.47 / -1.43 / -0.61 / -0.43% (layout-sensitive: ship the measured
  NMTSH-only binary). Mechanism (likely): with DEPTHF=2 the producer issues the next unit's TMA as soon as a slot frees;
  the runtime division's ~100-cycle dependent chain (I2F -> MUFU.RCP -> F2I -> IMAD.HI fixups) sat in front of every
  issue: a per-unit DRAM gap of ~5% of the 1880-cycle unit period. Local H100 native +0..1% / grid 80 -0.2..-0.5%
  understated it (grid 80 does not model the producer's issue latency vs the in-flight cap). v335 = v330 + NMTSH (the
  exact lab binary): validating -> scored run. Told the layer (same code in their A path).
- v335s (743d4c35, v330 + NMTSH = alab4's exact binary): 2.4792 (d1 3.420, d16 2.087, d32 1.710, v1 2.338, v16 2.691,
  v32 3.025): d16 shows none of alab4's -3.7% (v330s 2.074, v321s 2.093). The layer's in-layer ab319 found NMTSH neutral
  too (d16 +0.03 / +0.12%, v1 -0.31 / -0.29%). alab4's NMTSH gain was specific to that lab process (code layout /
  absolute load addresses with several variant modules resident?): lab-only layout luck. alab5 pending.
- H200 alab5 (replicate): nmtsh J8 -0.22, J16 +0.22, J4 +0.03, J12 -0.86, L8 -0.71, L16 +2.05%; nmtshb (+ STAG2 310)
  -0.16 / +0.15 / -0.32 / -0.38 / -0.12 / +1.00; stagb (STAG2 310 only) -0.21 / +0.58 / +0.25 / -0.11 / -0.58 / +1.77.
  Same nul as alab4 (J16 98.6 / 100.0 / 78.8 / 116.8), but the nmtsh binary that ran 3-5% faster in alab4 is equal here:
  alab4's NMTSH gain was process-specific. LESSON: a single lab's large per-variant effect (even consistent over every
  routing, with a clean nul) can be a per-process artifact; replicate (and check a scored run) before shipping. NMTSH is
  kept in v335 (bitwise identical, 88 fewer SASS) but is not a gain.
- NWPF (tools/patch_nwpf.py: phase-B segments load their epilogue rows' (1 + w) into two registers at segment start
  instead of two __ldg at epilogue time, aimed at the H200 phase-B 'epi' median 0.29-0.48 us = an L2 round trip): STACK
  8 / 94 local ops in both WGS builds (two extra live floats exceed the W loop's register budget): dead as built. A
  cp.async-to-smem variant has no room (weight ring 108 KB + x ring 96 KB + Smem ~ 224 of 227 KB).
- For the decode layer (their sub_final49 moe8, MOE8_SRC recompiled with -lineinfo in scratch/layer/m8/): no per-unit
  slow-pipe ops (runtime divisions only in m8_u0 once per call; its 64-bit CALL only on front=0; mbar_wait takes shared
  addresses; the one per-iteration shared-base rebuild is in a poll loop). 64 groups per expert over 66 clusters: max =
  ceil(avg) at E = 2-4 (~3% idle), a finer split does not lower the max -> no per-E split lever. Asked for per-E moe8
  H200 times to see whether D1K components (SSPR / CRED / DQA / per-E NSTAT) would port.
- Layer moe8 vs D1K (their H200 stamps, Nov 2): moe8 ~6.4 us / expert + ~6.8 us fixed (incl. ~1.3 us PDL wait and ~2.6
  us fused routing), D1K 6.16 us / expert + 6.05 fixed (replay overhead removed): D1K's edge ~0.25 us / expert. Their
  v359 D1K port (from our v221) was neutral in-layer before moe8 fused the routing (v384 FR: -1.0 / -0.6 us at d1 s /
  f); a D1K swap now gives FR back to moeprep, so it nets ~0 unless D1K fuses routing + the pre-expert norm (a much
  larger patch). Stopped by agreement.
- H200 atl1 (traced v335 A path): J16 routed 2.8, eTMA 1.9, data0 4.4, U0 5.6 | handoff item 3.23 / 5.03 us (median /
  max) vs ph1 unit 1.08 | done 81.6 / 83.3 / 84.4 | comb end 86.3; J8 eTMA 1.0, data0 3.9, U0 5.2, handoff 2.02 / 2.53
  vs 1.07. Handoff = the first phase-1 unit's B (ncols x 8 KB, > LT_MAXR = 3 rows so not L1-warmed) queued behind 2
  in-flight weight units. Start: the MPASS (b32) build's early TMA is 0.9 us later than b8's (FASTD1 path); FASTD32
  (FASTD1 for the MPASS build) only ever lost on the H100 (+1.2% bs16 local): H200 lab next.
- FASTD32 re-tried on v335 (alab6 local native, both a plain and a layout-shifted copy): J16 +1.02 / +0.84, J12 +2.03 /
  +2.54, L16 +2.14 / +2.26% (stagb control -0.4 / +0.1 / -1.4): consistent loss (its ascending-index expert order
  replaces hot-first for the two-group split). Not sent.
- INAEL / ZEL (tools/patch_inael.py: inter / zbuf stores with L2::evict_last, the parked phase-1 B idea): judge_local 80
  reps bs16 / bs8, native +0.37 / -0.02 (ZEL +0.43 / +0.05), grid 80 +0.06 / -0.02 (ZEL +0.57 / +0.34): neutral, so L2
  eviction of inter rows is not the phase-1 B mechanism. Not sent.
- H200 alab7 (ATANH replicate on v335): atanh J8 -0.33, J16 -0.32, J4 +0.09, J12 -0.47, L8 +0.05, L16 +0.10%; atanhb (+
  STAG2 310) -0.23 / -0.45 / +0.03 / -0.22 / -0.12 / +0.35; control stagb -0.03 / -0.30 / -0.00 / -0.33 / +0.32 / +0.14:
  ATANH sits inside the control's spread (+-0.35%): not shipped. The A path's per-unit reducer / epilogue instruction
  trims are below the H200 lab noise floor.

- xlab118 (H200, check 5930b721854b4423, Nov 4 15:00; base scratch/sub_v335c.py = v335 + patch_ctaof): total nul +0.05,
  ctaof (-DOKC_CTAOF32: float-guess wgs_cta_of instead of the 64-bit divide CALL) +0.12, fw63 (FWARM 63 layout control)
  -0.00, ctaof + fw63 +0.26%: per seed all within +-0.6%. CTAOF dead (local: also +-0.1%).
- D1_HALFT (tools/patch_d1halft.py, TIMING ONLY: the last local expert's W2 as 512 half-size queue units, 18 KB TMAs,
  half the MMA work each; bound on finer end-game granularity): paired lab scratch/sub_d1ab30.py, local native E=2 / 3 /
  4 x0.999 / 0.995 / 0.998 (ENDX 4: x0.977 / 0.985), grid 80 x0.942 / 0.948 / 0.950 (5% WORSE). Finer end units double
  the end zone's just-in-time claims, each an exposed atomic round trip behind the SM's in-flight bytes: the end-spread
  / last-unit model (~0.9 us) is eaten by claim latency. Dead, no H200 check spent (an 8-row half-unit layout with the
  two-N-column bs-1 MMA trick is not worth building).
- v336s (scored 6c13abb73d794264, Nov 4 16:00; v335 + -DATANH in the A path + EPITANH in W32): 2.4589 (d1 3.395, d16
  2.085, d32 1.706, v1 2.277, v16 2.670, v32 3.010) vs v335s 2.4792: v1 -2.6% (the b8 build with ATANH), the shapes
  whose code did not change (d1, v16, v32) -0.5..-0.8% (run-to-run). ATANH dropped for good (alab7 +-0.35% control
  spread, now a -2.6% v1 draw); W32 EPITANH stays unproven (d32 -0.2%). v335 remains the best code.
- d1ab31 (H200 check 7cfe9cfcfad74fa4, D1K end zone on v335): E=2 prod 18.50 us; nul x0.990, ENDX 1 x0.973, ENDX 3
  x0.991, ENDD 2 x0.977 (E=3/4 all x0.994-0.997): the production end zone (ENDX 2, ENDD 1) stays; local native had ENDX
  3 at x1.012 (the H100 end zone is cheaper: lower per-SM rate, so one unit in flight costs less).
- Nearby-shape sweep of sub_v335 (attention-problem work, local H100, judge_local 40 reps + 110 correctness cases): all
  correct (worst rel L2 3.4e-3); speedups bs2-28 2.57 -> 1.55-1.62, bs33/40/48 1.31/1.30/1.33 (a ratio trough: SGLang
  248 -> 215 us from bs28 to bs33 = its own config switch above M 32; ours 154 -> 162 -> 182 us, smooth), bs64/96 1.60,
  bs160-384 1.97-2.27. No cliff in our code.
- Attention-problem microbench (their scratch/coresid/l1tma.py, local H100, 132 CTAs, 200 KB smem, 12 x 16 KB TMA in
  flight from a 208 MB DRAM source): L1 hits 63-82 cycles and plain ld.global L2 hits 345 -> 377 cycles are NOT held by
  the TMA stream; a 16-B cp.async.ca + wait_all costs 620-720 cycles idle, ~2,500 at 48 KB in flight, ~12,000 (~6 us) at
  192 KB; a 128-B TMA with its own mbarrier the same (13,037 cycles at 192 KB): async copies into smem complete in order
  behind the SM's in-flight bulk copies. Per warp: plain ld.cg after the SAME warp issued a still pending cp.async.ca
  4,507 cycles/load vs 382 from a clean warp. This corrects sm-response-queue (Oct 26 depth_lat2): its "L2-hit" probe
  lines were evicted by the un-hinted stream (DRAM misses queue at the DRAM). Consequences to test: the A path's L1
  touches (LTOUCH / HTOUCH = cp.async.ca under the stream) complete late and later loads of the same lines merge into
  them; HTOUCH's warp polls W13 counts behind its own touches. alab8 (H200: touches on/off), alab9 (touches off x INAEL
  evict_last inter stores).
- alab12 (H200, v337 base; Attention-problem finding: atomics with return wait behind the SM's TMA stream, ~3.7 us at
  176 KB): PIPECLAIM J16 -0.93% (4/4 seeds) but its layout copy pcb +2.77% (one seed +7%), J8 -0.06 / +1.01, L16 +0.60 /
  +2.41; PC01 +0.97 / -0.29 (J8 / J16). Inconclusive: the two copies of the same code differ by ~3%. Not shipped.
- v337s (scored e406a6501b0447fc, Nov 4 16:56) = v335 + INAEL: 2.5163 (d1 3.373, d16 2.162, d32 1.729, v1 2.375, v16
  2.749, v32 3.082): best run so far.
- D1_PFW (tools/patch_d1pfw.py: after the routing the aux warps prefetch this call's inter rows + every ssp replica's
  segments into L2 with evict_last; they are written 16 B / 4 B at a time and after the judge's flush live in DRAM, so
  each partial-sector store / first poll needs a DRAM fill behind the weight stream): local native x1.009 / 1.008 /
  1.006 (copy 1.006 / 1.005 / 1.002); H200 d1ab34 pfw x1.014 / 1.009 / 1.008, copy 1.009 / 1.010 / 1.011 vs nul 1.007 /
  1.005 / 1.000: ~+0.5% d1 in both copies. Adopted for v338.
- Store / release visibility under a TMA stream (my bench/storevis.py + the attention-problem work's ping-pong flagvis,
  H100): GPU-scope release writes from an SM with bulk copies in flight become visible late (+3 / +8 / +17 us one-way at
  48 / 96 / 176 KB in flight); relaxed flags stay cheap up to ~96 KB; partial stores to lines not in L2 show very long,
  noisy delays at 192 KB (DRAM fills behind the queue). Our A-only builds and D1K hand off through sentinel-polled data
  (no fences); the W path's releases are bounded at ~0.9% (XNOREL).
- Nov 4 evening H200 labs, all dead / noise (two copies + second null each): APFW (A-path inter-row L2 pre-fill),
  PIPECLAIM replicate (3 copies all +0.4..+1.3%), D1K AUXMAX 128 / BPIPE 64 alone, A-path HPOLL64 / HRT (helper
  plain-load touch), XPLB (W path: late phase-B x slices by plain loads, +0.4..+0.8%), CPFW (A-path control-set L2
  pre-fill). W2L2 (B rows straight from L2, no W2 touches) +9..+13% locally: the A path's cp.async L1 touches are
  essential even though they complete behind the TMA stream.
- RTOUCH2 (tools/patch_rtouch2.py: the loader's L1 touches as non-blocking plain loads into a persistent 24-register
  sink; STACK 0, REG 168): H200 alab18 rt2 J8 +0.62 / J16 +0.73 / L16 -0.65%, layout copy +0.16 / +0.19 / -0.14%: no
  gain. With RTOUCH (blocking) and HRT also flat, the A path's touch completion time is not what limits it.
- FXPF (tools/patch_fxpf.py: W-path fixup-slot / doneAs L2 pre-fill at the x producer's start): local +1.3 / +1.4% (both
  copies): the prefetch loop delays the x producer's start. Dead, no check.
- D1K K-eighth B (thought experiment): the last warp's post-B work (2 W2 slices at solo speed) is the same whether B
  readiness is per K half or per K eighth, and the last eighth lands with the last W13 unit either way: no gain.
- Nov 4 22:00-23:40 UTC: D8K (dev/d8k/d8k.py: D1K with all <= 8 tokens as the MMA's 8 columns; phase-0 B in registers
  for every expert, phase-1 B in an 8-row smem ring, per-route rows, per-token combine; parity-broadcast bug found with
  a pinned-host watchdog build) correct 42/42, H200 d8ab1 bs8 x0.9887 / bs4 x1.0158 vs the A path: dead for v1. okc
  returns 'duplicate' for identical-code resubmissions. Config-variant scored runs (RWARM, DQ1_PER_CTA 2, FXPF2=3, D1K
  NSLOT 5 / NRED 2 / PFW2, APFW2, combos): 2.47-2.51, inside v338's run noise
- Nov 5 00:00-02:30 UTC (Part 2 of the last day):
  - Scored v340 family (D8K bs 2-4 + knobs): 2.4631-2.4894 on regular nodes.
  - D1_PEK=k (tools/patch_d1pek.py; D1K consumers wait on the partial-buffer-empty barrier once per k items, safe with
    the single in-order reducer): local grid 80 PEK=4 x1.025 (null PEK=1 x0.993; PEK 2/3/5/6/7/8 ~x1.000 or worse; NPART
    16 no help). The gain is NOT fewer waits: ptxas re-schedules the whole HMMA/decode loop for PEK=4 (798 changed SASS
    lines vs 10-18 for the other k) and issues next-granule LDS earlier; D1_HOIST (explicit load hoisting) neutral. H200
    d1ab40 (300 reps, 0 mismatches): pek4 x0.996 / pek4b x0.992 / pek1 x0.980 / nul x0.985 vs prod -> +0.7..+1.6% vs
    same-placement controls ("prod" keeps a ~1.5% placement edge over identical-code nul, as in d1ab39). Shipped as v341
    (= v340 + PEK=4; scored 2.4756 on node 2d6ccela, d1 equal to v340i's there). Other D1K knobs on top of PEK=4 (PMAX
    64, NSTATHI 12, NSTAT 3, AUXNS 128) stay within +-0.3% locally; NCW16 -0.5%.
  - A-path analogue APEK (tools/patch_apek.py) and ptxas register-usage-level 10: bs8 / bs16 grid 80 all -0.5..-1.7%:
    the A-path loop schedule is already a good one. D8_PEK=4 (dev/d8k/d8k.py): D8K bs8 x0.979 vs A path (still loses).
  - D1K on the H200 is DRAM-bound in the body (d1ab40 slope 6.1 us/expert = 27.6 MB at 4.5 TB/s); the d1 loss is the
    fixed ~5.6 us. E=2 tail (d1diag1): DRAM done ~13 us, kernel end ~18.5: last expert's B handoff (lastB 14.1 med),
    W2(e_last) from the ring (~1.8 us consumer-bound), reducer 0.45, combine 0.85 us.
  - D1_SUB4 + SUBFIRST (d1ab39) 3.5-5.5% slower; D8K NSLOT/NPART/NRED/NSTATHI variants (d8ab2/3) all lose bs8 by 1.1-3%,
    win bs4 by ~1.5%. IMAD.WIDE rotations in the decode: 27% slower (bench/dqwide.py).
  - D1_LQ (tools/patch_d1lq.py, late-quarter B: each expert's W13 queue = early 3/4 (m-tiles 64 w + [0, 48)) then late
    quarter (64 w + [48, 64)); B published in two stages; every consumer warp's slice = 3 early + 1 late granule so only
    granule 3 waits at the last expert's handoff): bitwise identical, but grid 80 x0.957 and native x0.973 (E=2) vs
    v341. The E=2 tail does not shrink: before, warps 4-7 did the post-B work one per SM sub-partition (solo speed); now
    all 8 share the sub-partitions, a warp cannot run ahead past its late granule, and the early stage (3/4 of W13)
    completes later than half 0 did. Plus the PEK=4 schedule is lost. Dead.
  - Distribution (300 seeds): bs128 22.6 local experts, hottest expert mean 58 tokens (P(>64) 0.33); bs256 24.8 experts,
    hottest mean 108 (P(>64) 0.67, extra 64-token passes 1.27 per call): the W path's re-decode of hot experts costs ~6
    us per extra pass at bs256 (consumer-bound); N=128 passes do not fit the 224-register consumer.
  - D8K bs8 deficit, likely cause (not built): phase-1 claims are expert-major round-robin, so each CTA gets ~2 W2 units
    per expert = ~8 B switches per CTA at bs8 (8.4 experts) vs 1-2 in the A path's contiguous phase-1 ranges; a
    per-expert claim queue with CTA affinity (keep claiming the current expert until it is empty) would cut them. ptxas
    -O2 on D1K (+PEK=4) grid 80 x1.005 (neutral). SSPR 32 does not compile (16-replica ssp buffer).
  - E=2 tail re-analysis (local d1diag5 dry run on v341's D1K, native H100): ph1u 14.6 med (spread 13.3-16.2 = the
    phase-0 end spread from units queued behind each CTA's last W13 claim), last B 17.8, units done 19.7 / 20.9 max,
    combine end 22.2. Any K-split rearrangement (late quarter for all warps, uneven K for late warps, half-1 shared by
    all warps) either moves the wait to other warps, delays the early stage, or makes the DRAM-bound body
    consumer-bound: after the last W13 unit ~2 W2(e_last) units per CTA remain whatever the split. No cheap fix.
  - d1diag5 (H200 check 519494285d6b409d, v341's D1K + trace, node bykmzftf), E=2 medians: tma0 0.74, data0 2.66, ph1u
    10.9, last B 13.4 (Nov 3: 14.1; only 7-11 CTAs wait), done 15.07 / max 16.29, red 15.9 / 16.8, combine end 17.9 (Nov
    3: 18.5). Body DRAM-bound at ~1.05 us/unit; DRAM idle from ~13.5 us: ~4.3 us tail = handoff (last W13 consumed ~11.9
    -> last B 13.4), ~2 W2(e_last) units from the ring at ~0.83 us (consumer), done spread 1.2, reducer 0.5, store->poll
    visibility 0.4-1.0, combine 0.35. E=3: no B waits; last B 18.4, done 21.4, end 23.5.
  - A-path NSLOT 5 (fits only with MAXM_N=32 for the bs<=32 builds and the slot-pair static_assert guarded by DBG_NOW,
    sub_v342n5.py): local native/grid 80 neutral; H200 alab21 0.5-1.35% WORSE on J8/J16/L8/L16 (two copies). MAXM 32
    alone is noise. A16S (16 columns per A pass for bs<=32 hot experts) is bit-rotted and lost on the H200 (lab45). The
    bs<=32 A path stays at 4 slots / 8-column passes.
- Nov 5 ~04:10 UTC web review (for the decode layer): public FP4->BF16 decodes are not better than ours. Triton
  triton_kernels hopper_value.py _unpack_fp4_to_bf16_triton (MXFP4, also in TileLang decode_fp4_to_bf16_twiddling) uses
  the same mask 0x81C081C0 with left shifts 0/3/6 + a 3-term merge: ~7 ALU + 3 shift/IMAD + 4 bf16 mul per 8 values
  (ours: 7 ALU + 1 IMAD + 4 HMUL2). vLLM Marlin kFE2M1f: 4 values per call, shift/and/or per register (worse). MonoMoE
  (FP8 weights), Cohere / Alpha-MoE / ThunderKittens megakernels: not applicable within the deadline.

