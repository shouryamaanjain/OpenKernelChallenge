# muse_bf16_proj research log

## Problem facts
- 30 shapes, 6 loads (decode 1/16/32 = m 1/16/32; verify 1/16/32 = m 8/128/256), geomean of load speedups.
- H200 SGLang times per load (µs, judge): decode1 59.7, decode16 75.2, decode32 76.7, verify1 75.6, verify16 85.3, verify32 101.5.
- Earlier best (1.299x, code not available): decode1 1.54, decode16 1.35, decode32 1.17, verify1 1.75, verify16 1.06, verify32 1.03.
  Its kernels took `unsigned char*` weights (compressed) and it autotuned per shape in prepare().
- Leader 1.61x; top 3 needs about 1.55x.

## Lossless compression (works, in sub_v8/v9)
- BF16 = [sign|exp7..1] high byte + [exp0|mant7] low byte. The high byte has ~2.6 bits of entropy.
- 12-bit format: low byte verbatim + 4-bit code for (sign, exp>>1 - base) covering 16 octaves. About 1.4e-4 of
  values escape (tiny values); they decode to sign*2^(2*base-127) and get an exact correction x*w - x*v from a
  per-CTA escape list. Router: hi/lo BF16 split, both 12-bit (hi 286, lo 1071 escapes of 2.1M).
- Decode: 2 LOP3/shift + IADD per 4 high bytes, PRMT 0x5140/0x7362 to interleave with low bytes into mma A regs.
  k permuted inside each 64-wide chunk so each lane's x B-fragment is 16 contiguous bf16.

## Measured streaming limits
- H100 (3.35 TB/s): pure LDG streaming of 1.5 KB units, 16 warps x 2-4 units in flight: ~3.1 TB/s for >28 MB,
  ~0.7 us fixed. TMA bulk copies 10-20% slower than LDG for the same pattern.
- H200 (probe1 check run): LDG streaming 50.3 MB in 11.84 us (4.25 TB/s, u4 interleaved), 28.3 MB 6.96 us,
  12.6 MB 3.07 us, 6.3 MB 1.78 us. u4 beats u2 on H200 (u2: 12.7-13.2 us). TMA again slower (13.0-16.1).
- L2->SM bandwidth on H100 ~8 TB/s (so re-reading x per strip costs real L2 bandwidth at m=16/32).
- Cluster occupancy on H100 with 200 KB smem: size 2 -> 66 clusters (all SMs), size 4 -> 30 (120 SMs), 8 -> 15.

## Pitfalls found (each cost real time)
- 17-warp blocks: one SMSP holds 5 warps -> ptxas caps at 96 regs/thread -> spills. Use multiples of 4 warps.
- Shared-memory float atomicAdd compiles to a CAS loop (ATOMS.CAST.SPIN); with 16 warps on the same strip it cost
  ~1 us. Use per-warp slots + one final sum.
- A CTA barrier right after issuing loads that waits on a DRAM load (x staging) delays all warps by a round trip.
- Serial dependent DRAM loads (segment table, escape records) at kernel start: each ~1-2 us under load.
- TMA with many small (1.5 KB) bulk copies: issue blocks (~100 ns per copy). Use large copies.
- mbarrier parity with warps consuming different units of a shared ring: a fast warp can pass a wait on a slot
  that is 2 phases behind -> race. Give each slot a fixed consumer, or have every warp consume every round.
- split counter reset by thread 0 inside the warp branch races with other warps' increments -> hang.
- Kernel params > ~1-2 KB: the benchmark kernel slowed ~1 us (cold constant fetch); keep params small.
- NOCOMPUTE experiments that only consume one loaded word let the compiler delete the other loads: invalid.

## Status of the skinny kernel (m <= 8)
- v8/v9 on H200: qkv 10.0 (SGLang 13.1), o 5.6 (5.4), pooler 16.1 (20.1), unpooler 5.7 (5.4), router 5.8 (9.9),
  measured in prepare(). Pure streaming would be ~7.0, 3.1-3.6, 11.8, 1.8-2.2: a 2-4 us structural gap remains.
- On H100 a minimal build-up kernel (per-warp slots, 1 sync) was within ~0.3 us of pure streaming for pooler,
  but v8 was ~1.7 us slower; not yet explained.

## Session 3 findings (Oct 25 2026, after v20)
- v21 (sub_v21.py, src/sub21_tmpl.py) = v20 autotuner + sk18 + rt2 candidates: judge 1.3153 (CI 1.296-1.335), the new best.
  Router m=16 7.52 -> 6.06, m=32 8.65 -> 7.05, m=8 6.0 -> 5.39; qkv m=1 10.06 -> 9.69.
- Static __shared__ variables shift the dynamic smem base off 128 B: every cp.async then costs 2x the L2 sectors
  (ncu lts__t_sectors_srcunit_tex_op_read doubled). Keep all smem dynamic, __align__(128).
- Cross-CTA fixups at kernel end cost one L2 round trip each (~0.7-1.4 us under load). Counter + last-arriver
  read = 2 round trips (~2 us). Packed u64 (count<<56 | fixed-point sum) atomics = 1 round trip, but issue them
  all before reading any result. sk18 hides them by doing the shared ("spill") strips first and only checking
  the atomics' results after its own whole strips.
- L2 atomic throughput (H100, 128 CTAs): fp32 red (scalar or v4) ~0.78 G floats/us, u64 atomicAdd with return
  ~0.22 G/us, st.v4 ~1.1-1.4 G floats/us. Split-K reductions of MBs are therefore expensive (8 MB = 2.6 us).
- A single atomic hit by 128 CTAs (ticket counter) takes ~1.5 us; an atomic issued after a load burst returns
  only after the burst (memory FIFO). Per-CTA counters + issue before the loads fixed both (rt2).
- H200 probe14: sk18 (132 SMs) beats sk15 (72 CTAs) for qkv m=1 by 1.5 us (in-prepare); worse for o/pooler/
  unpooler (fixup cost > SM gain); local H100 shows no gain (it saturates its 3.35 TB/s with fewer SMs).
- H200 probe15 (mk diagnostics, in-prepare us): pooler m=32 mk(32,4,2) 17.9 (no-x 17.2, no-mma 16.6),
  mk(32,2,1) 19.7 (no-x 16.2: x traffic 3.6 us), pure streaming sk15 m=1 12.45; unpooler m=32 mk(32,4,1) 15.4
  vs streaming 12.7; qkv m=32: cuBLAS 13.3 beats every mk config (mk uses <= 72 CTAs on 144 strips).
- In-prepare timings disagree with the judge by up to ~1.5 us per config (mk(32,2,1) vs (32,4,2): tune said
  +2.9, probe15 -1.8, judge ~0). Trust only big differences; validate picks on the judge.
- Judge profile (profiles/*.txt) gives per-kernel GPU time. cuBLAS at m=128: pooler 64x64 tiles full K (25.7 us),
  unpooler 128x64 full K (20.1 us): ~190-256 MB through L2 at ~10 TB/s, L2-bound, no split-K.
- rt2 (router m<=32): 128 CTAs (4 strips x 32 K splits), x range copied to smem once, units all in flight,
  fp32 red.add into the output (zeroed by the row group's first CTA, which publishes the call epoch).

## Session 4 findings (Oct 25 2026, 17:00-23:00 UTC, v26..v29)
- v26 = v25 + rtw router (src/rtw_body.cu): judge 1.3501; router m=128 12.21 -> 6.86, m=256 14.96 -> 8.17.
  rtw: wgmma SS, x tile + W_hi + W_lo tiles per stage, hi and lo wgmma on the same x descriptor; split-K fp32
  red.add into the output, zeroed by the K range 0 CTA which publishes a per-call epoch (rt2's protocol).
- Tuner bug: torch.cuda.graph() calls empty_cache() on entry, which can unmap a freed candidate's output that an
  earlier captured graph still writes -> illegal address in a later replay. Keep all candidate outputs alive.
- **barrier.cluster.arrive (default .release) compiles to MEMBAR.ALL.GPU + UCGABAR + CCTL.IVALL**: a GPU-scope
  fence under full memory load, ~0.6-0.8 us per call. Same for mbarrier.arrive.release.cluster (rt14).
  Fix: push partial sums with st.async.shared::cluster.mbarrier::complete_tx (data + signal, no fence), and move the
  one needed cluster wait (receiver barrier initialised) to kernel start under the first loads. mk CL=2: -0.6..-1.3 us
  (H100), dg relaxed barrier: -0.44..-0.72 us.
- DSMEM bandwidth with all SMs exchanging: ~23 GB/s per SM (bulk, push or pull alike). Same as fp32 red.add via L2
  (~3.1 TB/s GPU-wide). K-split reductions of large tiles are expensive either way.
- Calibration (H200): graph with one tiny kernel = 5.12 us raw; judge ~= (graph - that) + 1.35 us.
  Streaming floors (judge-equivalent, 12-bit units, R>=3 units/warp): 50.3 MB 13.35, 28.3 MB 8.7, 12.6 MB 5.3,
  6.3 MB 3.8 us. m=1 kernels are 0.1-1.2 us above; m=8 0.9-1.6; m=16/32 1.2-4.4.
- Pure streaming depth on H200: R=1 13.9, R=2 12.3, R=3 12.2, R>=4 12.0 (50 MB). R=3 is enough.
- sk15 pooler m=1 ablations (H200): escapes cost ~0.6 us (record load + check + correction), epilogue ~0.4 us,
  x ~0.05. Register-loaded records do not help.
- mk(32,4,2) pooler m=32 (H200): no-mma -0.9, no-x -0.4; even with neither it is 3 us above pure streaming:
  the structure (x ring coupling + epilogue) costs.
- Per-SM speed is fixed by GPC position (run-to-run corr 0.97): ~26 SMs (smid 32-43, 78-89, 126-127 on both GPUs)
  stream ~25% faster. Rebalancing work by %smid does not help: DRAM-bound either way (H100 and H200).
- x-like L2 traffic on top of a 50 MB stream (H200): +0.5 us at 1 KB/unit, +0.5 at 1.5 KB/unit.
- mkw (mk with wgmma RS: A = decoded units, B = x from the TMA ring; needs natural-k units, compress_nat) is
  correct but 0.5-1 us slower than mma.sync mk on both GPUs (warpgroup coupling). Dropped.
- DeepGEMM bf16 on SM90 = cuBLASLt (same times). Entropy of these weights: 10.5 bits (exponent 2.54 bits vs the
  4 we spend); a cheaper variable-length decode would be needed to use it.
- (cont.) v30 (judge 1.3809): mk with cluster-3 uneven K split (KB / CL ranges, owners NG / CL with integer
  division) gives qkv (144 strips) 108 CTAs: qkv m=16 12.70 -> 11.16, m=32 13.36 -> 12.57. Per-phase producer lanes
  for the x ring (lane q feeds slots == q mod KSTEP) are neutral on H100.
- Hoisting mk's first weight loads above the barrier init made it 0.2-0.5 us slower (x TMA queued behind the burst).
- rtw (wgmma router) also beats rt2 at m=16/32 on H100 (9.4 vs 10.1, 9.2 vs 11.4 in-prepare): candidates in v32+.
- cg (src/cg_body.cu): compressed RS-wgmma GEMM, 64-row tiles, 2 k-phase warpgroups, x via TMA sub-rings,
  push epilogue for CL > 1. Correct; H100: unpooler m=128 21.98 vs cuBLAS 24.26 (CL=1), pooler m=128 ~= cuBLAS,
  qkv/o m=128 and all m=256 worse (x traffic per CTA = 1-2 MB through 3-4 slots: latency-bound).
- dg with token tiles (m=256) runs at ~53% MMA efficiency: worse than cuBLAS. CUTLASS 4.5 stream-K (from flashinfer's
  headers) compiles in ~35 s per kernel and is slower than cuBLAS on all 8 shapes (m=128/256). quack's autotuned
  GEMM: slower too (35.97 vs 32.98 pooler m=256) with 110 s tuning. cuBLASLt heuristic offers only 8 algos, none
  better. m=256 stays at cuBLAS parity.
- dg push epilogue (STG >= 100 selects it): dedicated receive buffer after the ring, non-owner warps st.async their
  fragments from registers, owners wait on the mbarrier: -0.2..-0.75 us vs barrier + bulk copies (H100).
- Escape correction as an A-register patch (instead of 2 correction mma): timing-neutral on H100 (reverted).
- Warm-L2 ingest (all CTAs read the same 1 MB): ~20 TB/s total, ~150 GB/s per SM (H100). TMA tile loads with 4 stages
  and a CTA sync per tile: ~47 GB/s per SM (latency-bound). Multicast slower in that test. 64-108 SMs nearly
  saturate H100 DRAM (64: +1.35 us over 132 on 50 MB).
- ok (src/ok.cu, o at m <= 32: x resident in smem, one warp per 16-row strip over all of K, no reduction):
  correct; H100 m=8 6.51 vs cuBLAS 6.74, m=16 6.61 vs 6.50, m=32 worse (4 warps/SM cannot hide the mma chains).
- **m=128/256 are L2 -> SM bandwidth bound (~8.8 TB/s for distinct data per CTA)**: dg m=256 (128x128 tiles, CL=2)
  main loop 29 us for 2 MB/CTA = 256 MB -> 8.8 TB/s, same as cuBLAS (128x64 tiles + 1x2 multicast, ~260 MB). The
  20 TB/s warm-L2 figure only holds when all CTAs read the same lines. Bigger tiles need cluster-4/8 at 128 CTAs,
  which H200 cannot co-schedule (cluster-4 <= 30-31 clusters). Compressed W does not help L2 traffic (x dominates at
  m >= 128). Conclusion: m=256 stays at cuBLAS parity; m=128 ceiling ~16-17 us for pooler (dg ~23).
- Escape handling costs ~0.5 us per shape (H100 qkv m=32, mk): per-unit loop ~0.3 + records load ~0.2 (ab16 vs ab1).
  Branch hints do not help. Deferred corrections (records = [k, row, delta], x prefetched, applied after the loop) were
  exact in a first version but slower (prefetch stalls); not pursued further yet.
- mk epilogue (H100, ab4): 1.0 us (CL=1) .. 1.4 us (CL=3) after the slowest warp: smem round trip + push latency +
  global store latency.

## Session 5 (Oct 25 2026, from 20:30 UTC)
- Hardware compressible memory (cuMemCreate + CU_MEM_ALLOCATION_COMP_GENERIC, granted on H100): 128 B granularity,
  only mostly-zero blocks compress (all-zero / constant / 1%-dense bytes: 2x faster streaming; alternating 128 B
  zero/random: 1.48x, i.e. a compressed block costs ~1/3 of a raw one). Dense data (random, bf16 weights, byte planes,
  nibbles, constant high bytes, 50% zero bytes in 16 B runs) gets nothing. Useless for dense weights.
- L2 prefetch-size hints (cp.async .L2::128B/.L2::256B, ld .L2::256B): no gain on H100 streaming. LDG U=4 ~1% faster.
- Launch cost (H100, graph after an L2 flush): tiny kernel 1x32 / 132x512, 1 KB..220 KB dynamic smem, cluster 2/3/4,
  2 KB params: all within 0.3 us of each other. No per-launch lever.
- mk pooler m=32 (32,4,2,3) ablations on H100 (graph us; pure 50 MB stream 16.2-16.8): full 19.78, no esc records 18.85,
  no x ring 19.18, no epilogue 18.03, no mma 18.96, none of the four 17.15, esc loop off (records loaded) 19.42.
  Timeline: first unit lands 2.6-3.3 us (pure stream 1.6), loop ends 15.6-18.9, end 17.7-19.7: the K-split pair waits
  for the slower partner, then DSMEM + stores.
- Exponent-pair entropy 1.63 bits (full bf16 10.46 bits). 2-bit pair window covers 98.65% (pooler/qkv), 98.75% (o),
  97.5% (unpooler): an 11-bit format would need ~1.35-2.5% escapes (patch cost per unit too high for ~6% fewer bytes).
- **probe24 (H100 local; W 50 MB DRAM stream + x tiles 16 KB via TMA ring, 128 CTAs, no math)**: W only 17.5 us;
  x only: 134 MB of shared x tiles in 6.9 us (~20 TB/s: L2 serves tiles shared by many CTAs far above the 8.8 TB/s
  distinct-data rate); W + x with 64-row tiles (x bytes = 2.7x W): XS=4 23.0, XS=6 19.3, XS=8 18.8, XS=10 19.4 us;
  128-row tiles: 18.1-18.7. So m=128 with 64-row tiles and K split 2 is NOT L2-bound; it needs >= 8 x slots in flight.
  Cluster-2 multicast of x (CUTLASS-style cross-CTA empty barriers, remote arrive .release.cluster): 2x SLOWER (36.7).
  DSMEM push (st.async, cluster 2, 132 CTAs, nothing else running): 16 KB 0.38 us, 32 KB 1.2, 48 KB 1.8, 64 KB 2.6.
- cg (compressed RS-wgmma, m=128) H100 timelines: loop ~ loads-only floor, but the K-split epilogue cost 2-4 us because
  each thread handled 4 groups in order and an owner-group wait came before its own pushes (serialized the two ranks).
  Push-first (all non-owned groups first, then wait) -> qkv m=128 CL=3 19.84 -> 17.89 us, pooler CL=2 -0.4 us.
- W units via LDG into registers + wgmma RS (kern2, 8 warps, no producer warp): 1.5-2x SLOWER. wgmma.fence waits for
  pending register loads, so every step waits for its own unit. Keep W in shared memory for wgmma kernels.
- 9-warp CTAs: ptxas caps at 168 regs/thread (3 warps on one SMSP); 8-warp CTAs get 255.
- **Public competitor repo NathenFernandes/muse-bf16-proj (MIT, per-shape CSV): beats our v30 on every load.** Ideas:
  (1) register-direct small-m GEMV: W units LDG'd straight into registers (ld.global.nc.L1::no_allocate), x fragments
  via L1-cached ld.global.nc (warps/CTAs of an SM share x through L1), no smem in the loop, many small CTAs (e.g. pooler
  m=1: 256 CTAs x 8 warps along K, 2 units in flight, in-CTA smem reduce), units repacked in "stream order" so the whole
  grid reads one contiguous span per step; (2) cuBLASLt with pinned algo configs (algo 66, W pre-transposed [K, N]) for
  m=128/256: pooler m=256 30.96 -> 24.19 us on H200.
- Own cuBLASLt search (src/lts.cu + scratch/ltsearch.py; probe25 for H200): H100 pooler m=256 33.4 -> 25.8, qkv m=128
  19.0 -> 14.6, qkv m=256 20.2 -> 17.8, unpooler m=256 27.1 -> 24.4, unpooler m=128 24.9 -> 23.2 (algo 66 everywhere).
- rd (src/rd.cu, register-direct, stream-ordered units): H100 in-prepare wins only o m=16/32; strip-major unit order was
  ~1 us slower than stream order (DRAM page locality).
- rr (src/rd.cu: one-shot register-direct router, hi/lo 12-bit units adjacent per k-block, every warp loads all its
  units + x up front, cluster K split 8/16 (non-portable 16 works on H100) adds the CTA sums): correct (2.5e-6); H100
  wins only router m=8. Idea from the public entry's routertail kernel (bf16 hi/lo, P=4 owner ranks).
- Public entry's faster decode ("d9"): code byte = [sign(g) | e3(g+8) | sign(g+8) | e3(g)] (bit 7, 6-4, 3, 2-0), so
  hg = (C & 0x87878787) + base4 and hg8 = (rot4(C) & 0x87878787) + base4: 9 ALU ops per 8 weights vs our 14.
- rd with RT=2 strips per warp (x fragment shared by 2 units, half the CTAs): correct but 0.5-1.6 us SLOWER on H100
  (pooler m=32 20.7 vs 19.2, qkv m=32 17.4 vs 15.8). x traffic is not rd's limiter.
- **d9 decode layout in rd (H100)**: same results, faster: qkv m=16 14.72 -> 13.70, o m=32 5.79 -> 5.18, pooler m=32
  19.30 -> 18.72, pooler m=1 18.37 -> 18.05 (probe26 sweep: up to -0.9 us, a few configs +0.3). The rd kernels are
  partly issue-bound even on H100. Units converted by units_d9() (permute the code-byte bits; escapes unaffected).
  TODO: switch compress_bf16/compress_nat and every decoder (sk15/16/18, mk, rt2, cg, rr, ok, wg) to d9.
- Global d9 switch (scratch/d9global.py: compress_bf16/compress_nat return d9 units after the lossless check, kernels
  build with -DD9_LAYOUT, every decoder goes through the HG2 macro): all candidates pass the FP64 check, 9/9 tests
  locally. sub_v39d9.py = v39's candidates in the d9 layout; submitted next to v39 at 00:01 Oct 26 as an A/B.
- rd with L2 evict_first weight loads (createpolicy + ld .L2::cache_hint): no gain on H100 (all within +-0.5 us).
- rd qkv with an 8-way cluster K split (1152 small CTAs, better SM balance): slower on H100 (m=16 14.9 vs 13.3 for
  (2,2,8,1)); the 144-strip imbalance costs less than the cluster reduction.
- rrb (router one-shot on uncompressed hi/lo bf16 units in A-fragment order, bf16_units()): H100 m=1 4.03 (rr 4.38),
  m=8 4.26 (rr 4.19), m=16 4.51 (= rr), m=32 5.92 (rr 5.41); rt14 still best at m=1 locally. All in v40's candidates.
- Pipeline for the next versions: scratch/make_v40.py [rd|nodata out] (H200 lt/rd winners from runs/probe25.txt,
  probe26.txt + rrb candidates) -> scratch/d9global.py (d9 layout) -> src/mk.py -> local harness -> okc submit.
- cg CL=1 epilogue via TMA store (phase 1 -> smem [j][thread] fragment order, phase 0 adds + bf16 into a 128B-swizzled
  [MT][64] tile, one cp.async.bulk.tensor store): unpooler m=128 H100 22.1-22.6 -> 21.3 us. x TMA box for m < MT: only
  ceil8(m) rows (expect_tx = box bytes; stale rows only feed unstored columns): unpooler m=100 26.8 -> 21.3 (the
  zero-filled out-of-bounds rows were a slow TMA path).
- Stagger runs; scratch/retry_run.sh retries on 429.
- rd "XJ" (weights prefetched ST deep, x fragments loaded just in time from L1): H100 worse except qkv m=32 (14.75 vs
  15.01); ST >= 3 at MT=4 drops to 1 CTA/SM (28 us). Kept behind a flag (D9 bit 1) for an H200 sweep.
- cg K-split epilogue rewrite (phase hand-over in fragment order, warp blocks owned by rank s % CL, non-owners push
  their 8 KB block from registers, owners add + bf16 tile + per-warp TMA store): H100 pooler m=128 CL=2 24.3-24.9 ->
  22.85 us (lt pin 23.9), qkv m=128 CL=3 17.9 -> 17.1 (lt pin 14.6 still better).

## Session 5 H200 results (Oct 26 batch)
- **v39 judge 1.4132, v39d9 (global d9 decode) 1.4166** (new best). cuBLASLt pins: verify16 1.20 -> 1.255, verify32
  1.085 -> 1.214. d9: decode shapes -0.3..-0.5 us each; verify16/32 shapes (cuBLASLt, no decode) moved +-1 us = noise.
- probe25 (cuBLASLt, H200, graph - fixed): pooler m=256 29.50 -> 22.88 (L3 [66,18,..,2]), qkv m=256 17.86 -> 15.87,
  pooler m=128 22.75 -> 17.86 (L3 [66,15,1,0,0,5,35,0,5]), unpooler m=256 23.17 -> 22.69, unpooler m=128 18.98 -> 17.47,
  o m=256 7.52 -> 7.10, o m=128 5.70 -> 5.47, qkv m=128 15.52 -> 14.08. Pinned in v40.
- probe24 (H200): W only 50 MB 12.45 us; + x tiles 64-row (x = 2.7 W) XS=8 15.46 (+3.0), 128-row 13.66 (+1.2);
  multicast 32.4 (bad); DSMEM push 16 KB 0.86 us, 32 KB 1.34, 48 KB 1.82.
- probe23 (H200, graph - fixed): mk m=32 ablations: pooler (32,4,2) full 15.42, no-esc 14.37, records-but-no-loop
  14.21, no x ring 14.14, no epilogue 13.34, no mma 14.66, none 11.97; unpooler (32,4,1) 14.66 / 13.86 / 13.44 / 13.57
  / 12.90 / - / 12.06; qkv (32,4,3) 11.33 / 10.18 / 10.18 / 9.70 / 8.70 / 10.72 / 7.33. **The per-unit escape LOOP costs
  ~1.1 us (records load ~0); epilogue 1.8-2.6 us; x ring 1.1-1.6 us.** cg m=128 on H200: loop ends 18.7-21 us, slower
  than the lt pins (cg is out for m=128 on H200 unless its loop gets much faster).
- probe26 (rd sweep, H200): rd 2-3 us slower than sk16 at m=1/8 with 16 warps/SM; the public entry's pooler m=1 route
  uses 32 warps/SM (1024-thread CTAs: 2 strips x 16 k-warps, ST=1, <= 64 regs). rd "occupancy mode" (launch bounds
  min blocks 32/WK): H100 pooler m=1 18.5 -> 17.1, o m=1 5.6 -> 5.2; MT >= 2 spills (64 regs). In v40 for m <= 8.

## Session 6 (Oct 26 2026, from 01:00 UTC)
- **v40 judge 1.4372** (best): verify16 1.265, verify32 1.225 (H200 lt pins), verify1 1.90 (o m=8 rd 5.78 vs 6.67);
  in-prepare picks regressed pooler m=1 (rd 14.55 vs sk16 13.88) and m=16 (15.84 vs 15.21): tuner noise ~0.7 us.
- **wq** (src/wq_body.cu): compressed RS-wgmma GEMM, 128-row tiles (2 consumer WGs on different rows sharing the x
  tile), separate W ring (bulk copies, released per warp right after its LDS) and x ring (TMA, released per WG after
  wgmma retired), cluster split-K + DSMEM push epilogue, TMA store. Correct (probe rows exact).
  - ptxas C7514 (every wgmma serialized) was caused by scalar bf16 shared stores of the accumulators in the
    epilogue; shuffle-pack row pairs (lane g ^ 1 swap) + 32-bit stores fixes it.
  - Two producer lanes of one warp waiting on different mbarriers serialize each other: one producer warp per ring.
  - H100 unpooler m=128 (NWG=2, CL=2, WS=9, XS=5): 22.7 us vs cuBLAS 24.7. Ablations: memory streams alone 17.9,
    decode+wgmma alone ~16 (at 1.83 GHz the local H100 clock), skeleton 6.7.
  - cluster-4 fits only 30 clusters (pooler NWG=2 CL=4 needs 32 -> 2 run in a second wave).
  - 64-row tiles double x bytes per SM; deeper W rings (taking smem from the x ring) made it slower.
  - wgmma RS microbench (scratch/wgb): 2 WGs x 4 x m64n128k16 per k-block with double-buffered A and wait<1>
    reaches 100% of peak, also with 3 LDS.128 per thread per k-block; the kernel's loop only reaches ~60%.
- **wq escape cost**: the warp-wide escape loop (shuffle-driven, in front of the warpgroup-collective wgmma) cost
  2.5-3.7 us at m=32/256 (every escape stalls the warpgroup at the wgmma fence). Per-lane records with a scan were
  worse (up to 32 dependent LDS per escape). Fix: linked records (next index of the same lane in bits 26-31 + a
  per-lane first-index byte table, plan_wq) + decode-ahead pipeline (k-block j+1 loaded/decoded/patched while the
  wgmma group of j runs): escapes now ~free (unpooler m=128 21.89 vs 21.92 without escapes).
- wgmma microbench lesson: dynamic indexing of the A buffer (it & 1 with % 5) in a benchmark loop produced a fake
  "rotating B halves throughput" result; with static unrolled buffers RS wgmma hits 100% with rotating B tiles.
- H100 wq (fixed) vs cuBLAS default: unpooler m=128 21.9 vs 24.5, pooler m=32 21.3 vs 26.0, unpooler m=32 20.3 vs
  23.5, qkv m=128/32 ~equal, o worse, unpooler m=256 29.9 vs 26.5 (compute-bound).
- probe27 (H200, wq timelines; t = graph - fixed): pooler m=32 1 WG: 20.90 (no escapes 18.78, memory only 15.17,
  compute only 19.68); 2 K-phase WGs (KQ=2): 15.42 (compute only 12.45, memory only 14.14); unpooler m=128 NWG=2:
  20.35 (memory only 15.39, compute only 18.02) vs cuBLAS 18.6. On H200 the wq compute chain is the bottleneck.
- KQ=2 race: escape records rode on W slot 0's barrier; phase 1 starts at k-block 1 and read them early -> random
  patches. Records now have their own barrier (recbar).
- mk with linked escape records (mke, abl bit 1024): exact, neutral on H100 (memory-bound); H200 TBD (v44 check).
- v42 check 1.4442 (no wq picks), v41 1.4588 (no wq picks: noise on small layers).
- v44 check 1.4306 (noise + tuner picked worse lt configs at m=256: unpooler 25.6 vs 23.8 before). Judge noise per
  shape ~+-0.5 us for the SAME route (qkv m=128 dg: 14.06 .. 15.16). scratch/route_stats.py tabulates every judged
  run's route + time per shape; v45 (scratch/make_v45.py) pins CANDS to the best 1-2 routes per shape.
- Public entry's m=16 routes (scratchpad nathen_src/): pooler16 = "decodediet" CPSSM gemv, MT=2, RT=1, ST=2, RED=0,
  cfg (WR 1, WK 8, KU 16, S 1) with cp.async-staged W (CP=2); unpooler16 = m32x round3 decoder9; qkv16 = push_d9_cap6.
  Same structure as our rd (register-direct x, stream-ordered units, order_point, S=1 in-CTA reduction), yet probe26
  had rd (2,1,8,1) at 14.56 t vs their ~12.5 t. Added CP (cp.async W ring) to rd (D9 bits 3-4) to test.

## Session 7 (Oct 26 2026, from 03:40 UTC): wq loop latency, setmaxnreg
- Local rd cp.async (CP=2, fixed): helps only o m=16 (7.46 -> 6.14 H100); worse elsewhere; still behind the public kernels
  (qkv m=16 13.5 vs 11.04, o 6.14 vs 4.90, unpooler 19.0 vs 17.1). Dropped as the main m=16 route.
- Scenario model (scratch/scen.py): best-of-both (public + ours per shape) = 1.529; + compressed wgmma at m=128/256
  near roofline = 1.641; 12-bit ideal everywhere = 1.83. d32 (m=32) is the weakest load for everyone (ideal 1.86).
- **wq bisection (H100, unpooler m=128 (128,2,2,9,5), t in-prepare; ablation bits in wq_body.cu)**: pure wgmma loop
  (446) 12.42 (loop ~90% of tensor peak); + decode 12.93; + LDS 13.22; + LDS + decode 13.98; + W barriers 13.76;
  + x barriers 13.12; + both barriers 14.91; everything but data (14) 16.70; + decode (10) 17.44; full 22.08.
  Each component adds latency to ONE serial chain per k-block per warpgroup (~800 clk with everything), which two
  warpgroups cannot hide (256 clk of wgmma each). Fix = more independent warpgroups (KQ K-phases), not fewer ops.
  Epilogue (CL=2 DSMEM + TMA store) ~1.5-2 us on top.
- Ablation 16 (no W producer) used to deadlock since records got their own barrier: consumers now skip the record wait.
- NT=256: ptxas serializes every wgmma (C7512, 320 threads -> 200 regs) -> setmaxnreg split (RAc in wq_body.cu):
  producers a full warpgroup at 24 regs, consumers grow by exactly what it frees (else setmaxnreg.inc never returns).
  384 threads: launch 168, consumers 240; 640 threads (4 consumer WGs): launch 96, consumers 112.
- KQ generalized to any phase count (phases 1..KQ-1 hand partials to phase 0 through the x ring).
- ncu needs `docker exec --privileged` (ERR_NVGPUCTRPERM otherwise) and a precise --kernel-name (regex:2wq4kern).
- Stream order (W [step][CTA]) on H100: unpooler m=128 -0.1, pooler m=128 KQ=2 -0.7, pooler m=32 -0.16 us.
- probe29 (H200, in-prepare t): wq K-phase routes KQ=4 DP=1 SO=1: pooler m=32 14.40 (memory-only 13.63, compute-only
  10.11), m=16 13.76; unpooler m=32 13.92, m=16 13.15; o m=32 5.18, m=16 4.58; qkv m=32 10.94, m=16 9.82 (worse than mke).
  m=128: unpooler (128,2,2,7,6,dp1,kq2) 18.82 (compute-only 17.06), (128,2,2,9,5,dp2) 20.26 vs cuBLAS 17.9.
- **v46 judge 1.4512** (job e7de7736a5ee4086; v45 1.4539 = same within noise): d16 1.419 -> 1.449, d32 1.373 -> 1.391
  (o m=16 6.77 -> 6.31, o m=32 6.95 -> 6.69, pooler m=32 16.20 -> 15.95, unpooler m=32 15.48 -> 15.18) but d1 -2.2%
  on identical routes (noise). Judge tuner kept rt2/rrb/rtw for the router (rrt in-prepare tie).
- rrt (src/rd.cu: routertail-like router, 16-way cluster split, per-warp contiguous hi+lo, 2 MMA chains, P owners): H100
  m=8 3.81-3.87 vs rrb(8,8) 4.29; m=16 4.45 vs 4.80-4.99. On the H200 tuner: ties with rt2/rrb/rtw (9.0-9.6 incl. ovh).
- **wgmma + integer ALU work contend** (wgd microbench, H100): 2 WGs x 4 m64n128k16 per group; independent PRMT/LOP3 per
  warp per group: 32 ops 100%, 64 ops 80%, 128 ops 61%, 256 ops 38% of tensor peak (NT=256: 128 ops still 93%). A
  dependent LDS chain of 4-8 loads is nearly free. So decode ops/weight, not latency, cap RS-decode wgmma at m=128.
  DP=3, decode interleaved between the wgmma of a group (WQ_IL=0), 2 k-blocks per group (UB=2), 4 WGs with DP=1:
  none beat DP=2 compute-only (17.2-17.5 us H100 unpooler m=128; pure wgmma loop 12.4).
- WQ_EARLY (producer inits its ring and issues the first ring of loads before __syncthreads): neutral on H100.
- 11-bit format (sign + 3-bit full-exponent window + 7 mantissa): 1.25-1.36% escapes (router lo 4%); 11.43 bits with
  32-bit records, 11.2 bits with 16-bit records (-6.5% bytes vs 12). Exponent entropy 2.54 bits (10.54-bit floor).
- probe30 (H200 tuner times incl. ~4 us overhead): rd at m=16 is 1.2-2.4 us slower than mk/wq on the H200 (pooler rd
  20.1-20.8 vs wq/mk 19.1), though on par on the H100. o m=16/32 with a 16-slot x ring (all x at t=0): 10.0 vs 10.0/10.2.
- **v47 judge 1.4757** (best; job 001980cfa78c4161): rrt router with plane-major hi/lo units (lane-contiguous 64 B per
  lane made each sector come from L2 twice): router m=8 5.25-5.79 -> 4.18, m=16 5.15-5.51 -> 4.56, m=32 rrt 5.40.
  H100 router: rrt plane m=8 3.52-3.87, m=16 3.04-3.39, m=32 (MT 4, WK 4, P 4) 3.97 vs rrb 4.6-7.7.
- probe31 (H200 tuner): dg (dense SS-wgmma, all stages up front) for o m=16/32 11.4-12.4 vs wq 10.1-10.3 (incl. ovh):
  uncompressed loses. wq pooler m=16 XS=16 ~= XS=8; WS=24 worse. Judge noise: same routes d1 1.56-1.62 across runs.
- Per-SM bandwidth (H100, 16 SMs streaming): TMA bulk 3 KB slots 27 GB/s, 6 KB 45, 12-24 KB 56-58; per-warp cp.async
  rings 52-56 GB/s. At 132 SMs all are DRAM-bound. Graph launch shape costs only 0-0.35 us (132-576 CTAs, 210 KB smem).
- wq WC (per-warp cp.async W rings, DPX = DP + 20; no W producer / W mbarriers): H200 unpooler m=128 (4,5): full 18.94,
  compute-only 16.86 (loop 13.8 us = 854 clk/k-block vs 512 ideal), memory-only 14.62; (4,8) 18.43; TMA (9,5) 20.19
  (compute-only 18.37). pooler m=128 (128,1,2,4,8,22,2) 19.33 vs (6,6) 21.47 (x ring depth matters at 64-row tiles).
  ~cuBLAS level (lt pins ~17.6-18.9 in-prepare): no win yet. Epilogue (CL=2 DSMEM + TMA store) ~1.8 us.

## Session 8 (Oct 26 2026, from 06:20 UTC): rd fixed unit count, public CPSSM comparison
- Subagent comparison (scratch/cpssm_cmp/: their CPSSM kernel verbatim for measurement only, our rd, bisect copy rdx):
  on the H100 their pooler/unpooler m=16 kernel was 16.6-16.9 vs rd17 18.5-20.1 us. Causes: (1) rd's per-slot
  `if (n >= nu) break` between the unrolled slots serialized slot 1's cp.async wait / LDS behind slot 0's MMAs
  (~1.3-1.8 us); (2) the escape-record load issued after the W/x burst (unit 0 waited behind it) and 16 B records;
  (3) runtime shapes (their own kernel loses 0.3-0.6 us with runtime shapes); (4) unpooler WK=8 = 1.94 waves.
- Ported into src/rd.cu: template KUC (compile-time unit count, `#pragma unroll 1` outer loop over whole ST groups,
  no per-slot exit) + order_point right after the escape load; selected by D9 code bit 32 (host checks
  KB / (CS WK) == KUC). Instantiations: RD_KUC (submission set), RD_KUC_MORE (tests). Test: scratch/rdk/rdkuc.py.
  H100: pooler m=16 (2,2,8,1,49) 17.09 (rd17 18.53), unpooler m=16 (2,2,4,1,49) 16.93 (19.74), qkv m=16 (2,2,8,1,49)
  11.20 (13.86), o m=16 (2,2,4,1,49) 5.38 (7.17). MT=4 (m=32) with KUC is much slower (spills / 1 CTA/SM).
- **v50 judge 1.4971**: pooler m=16 13.79 (was 15.17), unpooler m=16 13.98 (14.89), pooler m=1/8 -0.2..-0.3. On the H200
  tuner rd lost for qkv m=1/8/16 (mke/sk16 better; H100 says the opposite).
- m=128 analysis: per 128-row k-block the compressed RS-wgmma kernel moves 72 KB through shared memory (W TMA 12 +
  LDS 12, x TMA 16, wgmma B reads 2 x 16): >= 563 clk/k-block at 128 B/clk, vs 512 clk tensor and ~632 clk HBM at the
  floor. SMEM, tensor and DRAM all bind near 10 us for pooler; realistic loop ~12-13 us (judge ~15.5) vs lt 20.3.
  Decode-to-SMEM + SS-wgmma needs 104 KB/k-block (infeasible). At m=256 even cuBLAS-style SS is SMEM-bound (128 B/clk
  at full tensor rate for 128x256 tiles).
- Public router m=128/256 ("routerwide", decoded from their zlib source for reading only): swap-AB SS wgmma m64n64k16,
  W hi/lo as A (64 experts) and x as B (64 tokens), 64 CTAs (4 expert x 2 token tiles x cluster 8 along K), 8 TMA
  stages (24 KB each), 1 consumer WG, distributed-owner DSMEM reduction (st.async), L2 promotion 64B. Judge ~6.3 us
  vs our rtw 6.85-7.32 (128 CTAs, fp32 red.add + epoch protocol).
- Score value of 1 us per load: d1 0.45%, v1 0.43%, d16 0.34%, d32 0.31%, v16 0.24%, v32 0.20%.
- **m=128 64-row K-phase wq (NWG=1, CL=1/2/3, KQ=4, DP=1)**: compute-only H100 12.26-12.38 us (loop ~79% of tensor
  peak, epilogue ~0.4 us: no cross-CTA reduction); H200 probe35 unpooler: full 17.82, compute-only 12.70, memory-only
  (no MMA, fake decode) 15.36, no-wgmma 15.23 vs cuBLAS ~17.5-18.6; pooler (CL=2) full 18.78, memory-only 16.64; qkv
  (CL=3) full 13.06, compute-only 9.73. v52 H200 tuner: qkv wq 18.5 vs dg 18.4, pooler 23.9 vs lt 23.5, unpooler 22.9
  vs lt 22.1, o 12.3 vs 10.7: ties at best. The 64-row tiles need 1 MB of x per SM (all CTAs read all x) + 384 KB W.
- **x multicast (wq DPX >= 40, cluster of 2 adjacent row groups, issuer = slot % 2, consumers re-arm their own full
  barrier and release at the issuer with mbarrier.arrive.relaxed.cluster)**: correct, but H200 probe36 unpooler
  memory-only 18.21 vs 15.23 without, full 19.49 vs 17.73 (H100 also slower). Not L2-egress bound: per-SM ingress /
  in-flight bytes. Little's law: 1.4 MB per SM in ~11 us at ~2 us loaded latency needs ~255 KB in flight > smem.
  128-row tiles (0.9 MB/SM) fit, but the K-split epilogue (DSMEM ~25 GB/s per SM, 32 KB -> ~1.3 us + KQ hand-over)
  eats the gain (H100 compute-only 14.27 vs 12.38; H200 full 18.82). m=128 stays at cuBLAS level.
- NT=256 64-row KQ=2 at m=256 (H100): compute-only 21.6 us (~80% tensor), full ties/loses to cuBLAS.
- rtc (src/rtc_body.cu: router swap-AB SS wgmma, 64 experts x NT tokens, cluster 16 over K, distributed-owner
  st.async reduction, no atomics): exact, but cluster-16 co-residency is 7 (needs 8 for 128 CTAs) -> 10.4 us vs rtw
  5.6 (H100 m=128); 64-CTA variant (NT=128) 7.8. Dropped; rtw stays.
- DeepGEMM 0.2.1 (judge image) bf16_gemm_nt ties cuBLAS on all m=128/256 shapes (H100, +-0.3 us).
- Judge per-shape overhead subtracted: replay_overhead.overhead_ns ~3.7-4.4 us (raw event time - overhead).
- In-flight accounting for m=128 wq: an x slot is held from landing until the consuming warpgroup's wgmma group
  retires, so the x ring must cover in-flight bytes (rate x ~1.5-2 us) PLUS held slots. 64-row KQ=4 needs ~270 KB,
  128-row KQ=2 CL=2 ~234 KB (> 227 KB): explains full ~= memory-only + 2.5 us in both. Added wq AL option (DPX >= 80,
  host bit 27): the CL > 1 receive buffer aliases the x ring past the K-phase hand-over area (extra cluster barrier
  before the pushes). Correct on H100 (unpooler m=128 (6,9) 20.93 ~ others, DRAM-bound there); H200: probe38.
- cuBLAS m=256 kernels (judge profile): qkv nvjet 72x64 (no split-K, ~2.2 MB ingress per SM -> 52% tensor), pooler
  128x64, unpooler 128x128, o 256x64. qkv m=256 is ingress-bound; better tilings need a 7-way K split (16 MB fp32
  partials): no cheap fix.
- probe38 (H200, in-prepare t): unpooler m=128 64-row KQ4 17.63-17.70; 128-row KQ2 CL2 (7,6) 18.56; AL (6,9) 18.46-18.66,
  (5,10) 18.72, (7,8) 18.37; cuBLAS default 18.3-19.2. Loops end ~16.1-16.4 either way, epilogue ~2 us. AL memory-only
  15.33. o m=128 AL 8.13 vs cuBLAS 5.73. m=32 128-row KQ2 CL2: unpooler 14.59 vs 64-row 13.50, o 5.38 vs 4.99. All
  dropped (AL code kept, unused).
- **rd small-m options (subagent study, scratch/smallm_cmp/, H200 probe40)**: rd::kern gained OPT (1 no order points,
  2 late escape load, 4 owner-distributed cluster sum, 8 next-early), XJ=2 (x before the decode), WR strips per CTA
  (warp = wk WR + wr; host units view(S/WR, WR, CS, WK, KU) and records cta = (strip/WR) CS + rank, warp = wk WR +
  strip%WR) and explicit launch-bounds min blocks. rd_run code bits: 64 noop, 128 late esc, 256 owner, 512 next-early,
  1024 (with 2) XJ2, 2048/4096 WR = 1 << ((c >> 11) & 3), bits 13-16 min blocks. Instantiated via RDX(mt, st, wk, cs,
  kuc, code) lists (RD_SMALLM = submission set, RD_KUC_MORE = tests, RD_XLIST ad hoc). All 93 tested configs exact.
  probe40 H200 (in-prepare t): o m=1 (1,2,8,1,2149 WR2) 3.81, (229) 3.94, sk15 3.97; o m=16 theirs 4.13, (2,1,4,1,1123)
  4.35, current (2,2,4,1,49) 4.51; unpooler m=1 sk15 2.69 best; unpooler m=8 theirs 2.88, (1,2,8,4,101) 3.07, sk15
  3.23; qkv m=1 (1,1,16,1,101) 8.10 < theirs 8.32 < old 8.48; qkv m=8 theirs 8.00, ours 8.22 (old 8.38); o m=32 theirs
  (uncompressed OLAYER) 4.64 vs cuBLAS 5.31 / our wq ~5.0. H100: qkv m=16 rd (2,1,4,4,50275) 10.50 vs mke 12.19.
- **Judge log keeps only the last 16000 chars** (result.log_tail): probe40 lost its first sections (o m=8, qkv m=16).
  Keep probe output short or print the important lines last.
- **v53 check 1.5058, v54 check 1.5018** (noise band). v54: unpooler m=8 rd (1,2,8,4,101) 3.68 judge (sk15 was 4.1-4.7);
  rtc router (cluster 8, 64 CTAs) lost on H200 (tune 11.1-11.2 vs rtw 10.8); no-order-point rd variants ~ties.
- rtw packed hi/lo ([256/NC][128 kb][2][NC][64], one contiguous TMA per stage; rtw_run with empty lo): H100 m=128
  5.73 -> 5.63 (KSPL 8: 5.89 -> 5.70), m=256 7.68 -> 7.55. dg packed W: WORSE on H100 (qkv m=128 16.83 -> 18.05).
- ol (src/ol_body.cu): uncompressed swap-AB SS wgmma (A = 64 W rows, B = NT tokens), all 16 k-blocks at t=0, TMA
  store; exact. H100 o m=32 6.08 vs cuBLAS 6.62 (wq ~6.46); m=16 5.70. v55 candidate for o m=16/32.
- 11-bit format study (scratch/f11/f11.py): 2-bit window on the high byte's exponent bits covers 98.64% (qkv),
  98.75% (o), 98.65% (pooler), 97.51% (unpooler). Bytes vs 12-bit with 4 / 3 / 2-byte escape records: pooler -4.8 /
  -5.7 / -6.6%, unpooler -1.7 / -3.4 / -5.0%. Decode ~13 ops / 8 weights (offset plane + sign plane) vs 9; escapes
  (~14 per 1024-weight unit) would need a post-loop correction pass (SMEM atomics into the reduction buffer).
  Estimated net +0.6-0.8% score. Not started.
- rd escape records are padded to 32 per warp (128 B): o 512 KB = 4% of its 12.6 MB, pooler/qkv ~1%; actual max
  per warp is small (o ~3-4, pooler ~8): compacting to 8-16 slots is a cheap byte saving (todo).
- Where could a 1.64 come from? With our current small-m and v32 loads, reaching 1.6367 by v16 alone would need v16
  below its physical floor, so the leader must also be faster at small m. A near-entropy weight format (bf16 of
  N(0, s^2) is ~10.5-10.6 bits: 8 low byte + 1 sign + ~1.63 bits for the 7 high exponent bits) would cut small-m
  bytes ~12% and explain ~+6%. Our 12-bit spends 3 bits on those exponent bits (1.37 bits/weight over entropy).
  11-bit (2-bit window + 1.35% escapes) captures ~5%; a per-lane variable-length exponent code ~9% (decode cost?).
- SMEM-bandwidth accounting for m=256 SS wgmma 128x256 tiles: per 128 clk of tensor work ~10 KB operand reads + ~6 KB
  TMA writes ~ 127 B/clk ~ the 128 B/clk limit: large-tile Hopper GEMMs are SMEM-bound near full tensor rate, so
  cuBLAS's ~76-80% at m=256 is close to practical; little room there for anyone.

## Session 9 (Oct 26 2026, from 11:00 UTC)
- v56 = v55 + RD_ESR=16 (rd escape records 16 per warp) + rrc router candidate (prep wrapped: a warp with > 16
  escape records skips the candidate). Local H100 harness: 9/9 pass, 1.5201x; rrc loses to rt14/rrt on H100 (+0.4-3 us).
- **wr (src/wr_body.cu): wq with the weights streamed global -> registers (per-warp D-deep LDG ring, no W smem ring),
  x via TMA ring, setmaxnreg split (1 producer WG at 24 regs, consumers 240).** Correct (probe rows exact). H100
  unpooler m=128 (128 rows, CL=2): 25.6-26.0 us vs cuBLAS 24.3 vs wq ~22; memory-only (W LDG + x, decode consumed,
  no wgmma) 24.4 (D=8) / 28.5 (D=4) vs wq TMA memory-only 17.9: LDG W streams reach only ~2.4 TB/s here (TMA bulk
  ~2.8). Ring depth 4-8 and x ring 4-10 change nothing for the full kernel. Pitfalls found: 288-thread CTAs cap
  ptxas at 168 regs (3 warps on one sub-partition) -> spills; a register-ring copy before the wgmma made every wgmma
  wait for the next unit's load (fix: decode straight from the ring slot + an empty asm "+r" pin after the wgmma).
  Dropped for m=128.
- **Streaming floor (scratch/ovh/stream.py, H100, judge-style t minus a trivial-kernel graph)**: a kernel whose warps
  issue all their 16 B loads at t=0 and xor them: 34.6 MB 10.98-11.17 us, 69.2 MB 22.05 us (3.13 TB/s marginal,
  intercept ~0), 8.65 MB 2.91-3.2, 4.33 MB 1.60-1.86, 2.16 MB 1.06-1.18. Our small-m kernels on H100 (tuner t minus
  the 4.9 us trivial graph): unpooler slice 3.1 (stream ~2.3), o m=1 4.9 (~4.1), qkv m=1 10.1 (~9.1), pooler m=1
  16.8 (~16.1); m=32: qkv 13.1, pooler 18.9, unpooler 18.6, o 6.1 (2-4 us over the floor).
- H200 tuner: unpooler slice 8.0 us (incl. graph) on BOTH H100 and H200: small kernels get nothing from the H200's
  bandwidth (latency/overhead bound). Judge overhead = 2 one - two (one = graph with one trivial kernel ~5.18 us on
  the H200, two ~6.30): a kernel's judge time includes ~1.1 us for its own launch/first access.
- probe/sp_kernels.cu + scratch/ovh/sp.py (H100) / probe/gen_probe43.py -> probe/probe43.py (H200 check): stream
  kernels with the pieces of our small kernels switched on one by one (dependent record load first, CTA reduction,
  cluster barrier, DSMEM push, bulk copies, big shared-memory carve-out).
- **H100 stream/ring probe (scratch/ovh/sp.py, t minus trivial graph; noisy: shared GPU)**: 6.3 MB all-at-t0 stream
  1.9-2.4 us (best 384 CTAs x 8 warps x 4 loads, or 256 x 16 x 3); + dependent first load +0.2-0.35; + CTA reduction
  ~+0.03-0.16; + cluster barrier at the end (CL 4) +0.7-1.15; + DSMEM push to +0.4-0.9 (CL 2-8); cluster launch alone
  ~0; 160 KB smem carve-out +0.13 (1 CTA/SM). 12.6 MB 4.2-4.5, 28 MB 8.8-9.2, 50 MB 15.9-16.1. TMA ring streams (one
  producer thread, 6-24 KB bulk slots, 96-192 KB in flight, 128-132 CTAs) reach the floor for 50 MB (16.0-16.7 us); 3-6
  KB x 32 slots worse (17.2-17.9). 28 MB: 108 CTAs 10.4 vs 144 CTAs LDG ring 9.8 vs all-at-t0 8.8-9.2. Compare wq m=32
  on H100 (tuner minus 4.9): pooler 18.9 / unpooler 18.6 vs ring floor 16.5: ~2.4 us of wq overhead beyond its memory
  path.
- **Latency chains**: qkv m=1/8 rd(1,1,16,1) has ST=1 and 8 units per warp (one load in flight per warp, ~26 KB
  per SM): a chain of 8 DRAM latencies ~ the whole kernel (28 MB in 8 us is below DRAM rate), while pooler hides it
  (bandwidth-bound). Same for qkv m=16 rd(2,1,4,4) (ST=1, KUC=8) and o m=16 (ST=1, KUC=4). New candidates (v57+):
  rd(1,2,16,1,1127) (ST=2, XJ2, 64 regs, 0 spills), (1,2,16,1,103); qkv m=16 rd(2,2,4,4,50275/1123); pooler/unpooler
  m=16 3-deep cp.async W ring rd(.., 121) (v59). ST=4 at 64 regs spills (300-600 B); without the occupancy bound
  ST=2/4 need 112-128 regs = 1 CTA/SM (144 CTAs would not fit in one wave).
- **x first-touch prefetch**: wq option xpf (abl_dp bit 28, Params.xpf): the x producer prefetches x tiles into L2
  (cp.async.bulk.prefetch.tensor). First version (every CTA prefetches all of its tiles) was much WORSE on H100:
  pooler m=128 21.0 -> 37.7 us, m=32 18.8 -> 21.7 ("first" 1.8 -> 6.7-17 us: up to 64x duplicate requests flood
  L2/DRAM). Fixed: tile j prefetched only by row group j % ngrp. rd option (code bit 20, OPT 64): each CTA bulk-
  prefetches a distinct 1/G chunk of x (cp.async.bulk.prefetch.L2) at t=0 (for XJ1/XJ2 configs).
- H100 probe45 (wq, t vs cuBLAS): m=32 qkv 13.06 (mem-only 11.90, compute-only 5.31), pooler 18.78 (18.46 / 6.82),
  unpooler 18.91 (17.50), o 5.54 (cuBLAS 6.14); m=128 qkv (CL3) 13.82 vs cuBLAS 18.14 (!), pooler 20.96 vs 24.67,
  unpooler 19.90 vs 23.97 (H100: wq wins m=128 by 3.7-4.3 us; on the H200 it tied cuBLAS in v52).
- H100 probe45b (distributed xpf; noisy, probe ran without the GPU lock): xpf neutral at m=32 (qkv 13.15 -> 12.99,
  pooler 18.46 -> 18.59, unpooler 18.11 -> 18.59, o 5.38 -> 5.63) and worse at m=128 (+0.7-1.3). Deeper W ring
  WS=30 is WORSE (pooler m=32 20.61 vs 18.46; ring probe 6 KB x 32 also worse than x 16). pooler m=32 breakdown:
  full 18.46, mem-only (abl 5) 18.43, no x data (abl 2) 18.21, W ring only (abl 7) 17.34, compute-only 7.04, pure TMA
  ring probe 16.5: ~0.8 us wq structure (mostly the KQ + cluster epilogue, ~0.5 us loopend -> end) + ~1.1 us x path.
- **r8 (src/r8.cu + scratch/r8/r8host.py)**: m <= 8 GEMV on 8-row strips with the mma operands swapped (A = x rows =
  tokens, B = W^T), units = the usual 1536 B 12-bit units with rows g / g+8 reinterpreted as k-blocks 2u / 2u+1 of one
  8-row strip (decoder unchanged), k permuted so lane c's x run is x[g][64 kb + 16 c ..+15]. One CTA per strip over
  the whole K: no cluster/cross-CTA reduction. Exact (probe rows at escape columns). H100 unpooler slice: m=1 NW=32
  2.82 us (rd cluster-2 3.04, sk15 ~3.1), m=8 NW=16 2.82. v61 candidate for unpooler m=1/8.
- H100 rd timelines (scratch/rdk/rdtl.py, RD_TL stamps): qkv m=1 (144 CTAs): CTAs on doubled SMs end only ~0.25 us
  later (imbalance is NOT the issue); first unit 1.8 us, loop end 9.2, end 9.7 (= the DRAM floor on H100, so ST=1 is
  fine there; ST=2 variants are 0.7-1.4 us SLOWER on H100). pooler m=1 at the floor. o m=1: all data at 4.35, end
  4.61 (floor). unpooler slice rd cluster 2: data at 2.56, end 3.07 (0.5 us cluster tail). qkv m=16 (576 CTAs, cl 4)
  uses only 124 SMs (5 or 4 CTAs per SM).
- H100 wq m=32 structure ablation (unpooler, CL=1, (32,1,1,16,8) DP1 KQ4 SO1): full 18.37, mem-only 17.89, W ring
  only (no wgmma, no x data, fake decode) 16.99, + no escapes 17.31 (noise), no x producer 17.09, pure TMA ring probe
  16.6 => ~0.4 us structure, ~0.9 us x stream, ~0.5 us compute overlap. KQ=1 full 22.50 (per-warpgroup chain too
  slow), KQ=2 18.34 ~ KQ=4.
- rtw (router m=128/256) traffic per CTA: W 64 KB + x (MT x K-range x 2) + red.add partial (MT x NC x 4): NC=32
  KSPL=16 (current) 208 KB; NC=64 KSPL=32 or NC=128 KSPL=64: 160 KB. v62 adds those (instantiated, never tuned on H200).
- Tonight (Oct 27 00:00 UTC): submit v61/v62 scored; checks probe43 (stream floors), probe45 (wq m=32/128 incl. W-ring
  ablations + xpf), probe44 (rd timelines), probe41 (subagent small-m).
- H100 probe45c, unpooler m=128: 64-row KQ4 CL1 full 19.84, mem-only 19.46, compute-only 12.13; 128-row KQ2 CL2 (7,6)
  full 21.28, mem-only 19.49, compute-only 13.92: halving x per SM (1 MB -> 512 KB) did not speed the memory path, so
  on H100 it is neither x ingress nor DRAM alone (W ring floor 16.5). m=128 conclusion stands: compressed RS-wgmma
  is SMEM-bandwidth-limited (~44 KB/k-block per 64 rows vs 256 clk tensor); cuBLAS is ingress-limited (2 MB/SM);
  both land ~equal on H200. Deprioritized.
- wq launcher: clusters > 8 now set cudaFuncAttributeNonPortableClusterSizeAllowed (for CL=11 qkv m=32 tests: 36 x 11
  = 396 CTAs = 3/SM; GPC packing may need <= 56 KB smem per CTA for one wave).
- **qkv m=32 balanced: wq (32, NWG 1, CL 11, WS 2, XS 3-4, DP 2, KQ 1)**: 36 row groups x 11-way cluster K split = 396
  CTAs = 3/SM (uneven 11-12 k-blocks per rank). Needs <= ~56 KB smem for all 36 clusters in one wave (maxcl 37 with
  WS=2-3/XS=3-4; 28 with WS=4-6 -> second wave, 14.9-16.1 us). With warp-block ownership only ranks 0-3 own outputs
  (20 KB DSMEM each, ~1.3 us epilogue) -> **piecewise ownership (GG::PW when CL > NCW)**: pieces = one float4/lane
  (a warp block's 8-token column), piece p owned by rank p % CL, owners store bf16 straight to global (Params.out):
  epilogue ~0.5 us. H100: 11.49 us (WS2 XS4) vs CL=3 baseline 12.93; exact (probe rows; m=33 two token tiles too).
  v64 candidates for qkv m=32. Launch skew: late clusters start up to ~3 us after the first.
- Small-CTA cluster split elsewhere (H100): pooler m=32 CL=6 (384 CTAs, KQ1, WS2 XS4) 18.11 vs CL=2 KQ4 18.91 (v65
  candidate); CL=8 (512 CTAs) only 62 clusters co-resident -> 2 waves (22.85); unpooler m=32 CL=3 18.72 vs 18.53 (no gain).
- v64 local (H100): 9/9 pass, prepare 151 s, tuner picks wq CL11 for qkv m=32 (16.6 vs 18.0 incl. overhead).
- v66 local (H100): 9/9 pass, prepare 151 s; tuner picks wq CL11 qkv m=32, wq CL6 pooler m=32; rd still wins m=8/16 on
  H100 (wq CL11 qkv m=16 16.1 vs rd 15.7; pooler m=16 wq CL6 23.2 vs rd 22.1 incl. overhead).
- **Decision points for Oct 27 (from the H200 runs)**: (1) probe44 qkv m=1/8/16 timelines: latency chain (ST=1, 8 units
  per warp, ~1 unit in flight) vs bandwidth -> if chain-bound, ST=2 rd (1127/103) or wq CL11 should win in v66's tuner;
  (2) probe43 stream floors: if small kernels sit near the H200 floor, only fewer bytes help (f11 ~5-6.5%);
  (3) probe45: wq m=32/128 breakdown on H200 (W-only vs mem-only vs full) and the new cluster configs' timelines.
- scratch/night/summarize.py <okc status --json file>: per-shape/per-load table, tuner picks, probe lines.
- o m=16/32 wq CL2 (256 small CTAs): H100 m=32 5.73 vs 5.95 (v67 pick), m=16 5.47 vs 5.79 (rd 1123 still better);
  unpooler m=16/32 CL2/CL3: worse on H100 (kept as H200 candidates in v68).
- **Tonight's scored candidate: sub_v68.py** (9/9 local, prepare 151 s fresh build): all of the above as tuner
  candidates; the H200 tuner decides per shape.

## Session 10 (Oct 26 2026, from 13:20 UTC)
- Standing vs the public entry (same judge GPU, per shape scaled to our baselines): within +-0.5 us on most shapes;
  we lose o m=32 (+0.92 us: their uncompressed wgmma), router m=128 (+0.93), unpooler m=16 (+0.58), qkv m=32 (+0.47).
  Public per load: d1 1.685, d16 1.598, d32 1.411, v1 2.034, v16 1.279, v32 1.241. The leader (1.6367) is +7.8% over it.
- Streaming floors in judge terms (probe1 fit: ~1.2 launch + 0.4 + B / 4.4 TB/s): qkv 8.03, o 4.46, pooler 13.03,
  unpooler slice 3.03, router (8.4 MB) 3.5 us. Our v53 gaps: d1 ~4 us, v1 ~4.3, d16 ~6.6, d32 ~12.9 (m=32 is the
  weakest small-m load). Pooler m=1/8 sit on the floor (2 CTAs/SM, 48 KB in flight); qkv m=1/8 (144 CTAs, ST=1, 24 KB
  in flight per SM) do not: Little's law on H200 wants ~35-45 KB per SM -> the ST=2 candidates (v57+).
- **L2 bulk prefetch of the weight stream (rd code bit 21 + distance bits 22-23; wq abl_dp bit 29 + 30-31): WORSE on
  H100 everywhere**: qkv m=1 rd 10.37 -> 11.55-12.93, latency-bound rd WK=8 12.61 -> 12.48-15.49, pooler m=1 16.26 ->
  19.0-19.2, qkv m=16 10.53 -> 12.86; wq m=32 qkv CL11 11.20 -> 13.98-14.53, pooler CL6 18.02 -> 20.06-22.59,
  unpooler 18.98 -> 19.49-20.13 ("first" moves late: the prefetches sit ahead of the demand loads in the memory
  queues). Same verdict as the x prefetch. Code kept (off by default), no candidates.
- **wq dynamic K (DK, intra-cluster k-block grabbing from a global counter, static head of dks0 k-blocks per rank,
  one producer feeding both rings in grab order, whole-K escape records): exact but SLOWER on H100**: qkv m=32 CL11
  11.33 -> 12.16-12.48, pooler m=32 CL6 17.98 -> 19.71. The loopend spread barely shrank (8.70-11.01 -> 9.98-11.78):
  the tail is per cluster (a cluster sits on one GPC; GPCs stream at different rates), which intra-cluster balancing
  cannot move, and DK loses stream order (SO). Code archived in scratch/wq_body_dk_wpf_experiment.cu, src reverted.
- H100 CTA start times (wqtest now prints start): all CTAs of CL11 / CL6 configs start within 0.5 us (no launch skew);
  their loopend spread is 2.3-2.8 us vs 0.25 us for the 128-CTA KQ4 configs (1 CTA/SM, deep rings).
- **Compile time**: torch/extension.h costs ~48 s per .cu (load_inline also prepends torch/types.h, ~30 s); the whole
  v68 CUDA source took ~148 s single-threaded (headers ~48 + device ~100). v69 = v68 candidates with a trimmed build
  (no wg / sk18 / rt2 / cg / ok, RD_NO_LEGACY / MK_NO_LEGACY guards around unused instantiation lists, src/mk2.py drops
  the torch/extension.h + CUDAContext includes): fresh prepare 151 s -> 62 s, 9/9, same picks.
- v70 = v69 + two-stage tuning (best 3 re-timed with 135 reps) + candidates. H100 wq m=32 sweeps (t, graph-fixed):
  unpooler CL2 WS4 XS4 17.70-17.82 (vs CL1 KQ4 18.5-18.8, CL2 WS2 18.56, CL2 WS6 18.11, CL3 WS2 17.89, CL3 WS4 19.42);
  pooler CL3 WS4 18.43 (CL6 WS2 18.69, CL4 18.66-19.17, CL6 WS3/4 19.2-19.5); qkv CL11 WS2 XS4 11.58 stays best
  (CL11 WS3 XS3 12.38, CL7 11.81-12.22); o CL2 5.95 (CL4 7.71); m=16 wq (unpooler CL2 WS4 17.63, pooler CL3 WS4 17.70)
  lose to rd on H100. rd ST=4 / WK=8 variants all slower on H100 (kept two as H200 candidates).
- Router m=128 on H100 (graph incl. / minus trivial graph): public routerwide 10.46 (5.50); our rtc (same tiles: 64
  experts x 64 tokens, cluster 8 along K, 8 stages) 11.74 (6.78); rtwp ~11.1. rtc2 (src/rtc2.cu): rtc with consumer-
  issued refills (no producer warp / empty barriers), packed hi+lo in one TMA box, fragment-order float4 st.async to
  owners, L2 promotion option.
- rtc2 H100 (standalone, graph incl.): m=128 public 10.62 / rtc2 (64,8,8,promo 64) 10.98 / (64,8,6,64) 10.91 / promo 256
  11.46 / rtc 11.84; m=256: public 16.32, rtc2 CS8 16.99 (16 clusters of 8 > ~15 co-resident -> 2nd wave), CS4 13.98
  (rtw 13.15 in tuner terms); m=64/33: public 10.02/10.08 vs rtc2 10.50/10.21. In v70's tuner (H100) rtc2 wins
  router m=128 (10.69 vs rtwp 10.88); rtw keeps m=256. L2 promotion 64B is worth ~0.5 us here.
- **rd deferred escapes (code bit 28; post-loop + x w - x d on the owning lanes, records n | row | k + d / w bits):
  exact but SLOWER on H100**: qkv m=1 10.40 -> 10.78, m=8 9.98 -> 10.46, m=16 10.14 -> 12.32, o m=1 4.64 -> 4.86,
  o m=16 4.99 -> 5.60, pooler m=1 16.51 -> 16.93, pooler m=16 16.90 -> 19.81: the post-loop x loads are dependent L2
  round trips, serialized per record. The in-loop patch costs only ~0.25 us on H100 (probe46 ablation NOESC); a
  version with the x values prefetched at t = 0 would at best recover that. Archived scratch/rd_desc_experiment.cu.
- rd ablations on H100 (probe46 dry run, t): qkv m=1 full 10.30 / no-mma 10.50 / no-x 10.11 / no-esc 10.05 / all off
  9.98 (DRAM-bound); qkv m=16 10.78 / 10.91 / 10.21 / - / 10.02; o m=16 5.73 / 5.25 / 5.34 / - / 4.83; pooler m=16
  17.47 -> 16.61 all off; unpooler m=16 17.09 -> 16.77; o m=1 5.09 -> 4.99.
- H100 wq m=32 more sweeps: o CL2 WS2 XS4 5.44 stays best (WS4 5.92, XS6 5.60, WS3 5.66); pooler CL3 WS4 17.95
  (WS6 18.59, CL2 WS4/8 20.4/21.1); qkv CL11 XS5 11.36 ~ XS4 (XS6 11.74); unpooler CL2 WS3 17.63 ~ WS4; deeper W
  rings with fewer x slots all worse (qkv CL11 WS3-4 XS2-3 12.0-12.8, pooler CL6 WS4 XS2 20.3, CL3 WS6 XS2 26.4).
- rtc2 small token tiles (H100, graph incl.): router m=32 NT32 CS16 ST4 9.60 (public 10.34, rrt ~9.7-9.8); m=16 NT16
  CS16 9.18 (rrt ~8.8 in the tuner); m=8 9.31 (rrt ~8.7). v71 adds them; its H100 tuner picks rtc2 for m=32 only.
- qkv m=16 cluster-free rd (full K per CTA, 144 CTAs) is much worse on H100: (2,1,16,1,101) 23.97, (2,1,8,1,1123)
  13.34 vs cluster-4 (2,1,4,4,50275) 10.82 (MT=2 at 64 registers spills; fewer units per warp need the K split).

## Session 11 (Oct 26 2026, from 19:50 UTC): first-principles gap budget
- Leader 1.6367; we are at 1.4971. Needed vs v53 (1.5058): +0.55 in sum of ln(load speedup).
- Value of 1 us per load (1 / our load time): d1 2.8%, v1 2.7%, d16 2.05%, d32 1.82%, v16 1.47%, v32 1.21%.
- v53 per-shape excess over (pure stream of 12-bit bytes + ~0.4 us tail), judge us: m=1 qkv 1.0 / o 0.6 / unpooler 0.6 /
  router ~0.1-0.5; m=16 qkv 1.5, o 0.9, pooler 0.7, unpooler 0.8, router 1.1; m=32 qkv 3.2-3.6, o 1.8, pooler 2.2,
  unpooler 1.9, router 1.8; m=128 (vs a ~12-16 us compressed roof) qkv ~4, o ~1.6, pooler ~3.5, unpooler ~3, router ~2.7.
  Everything "realistic" closed = +0.7 in sum of ln (~1.70); the leader needs ~75% of that or a better format.
- Ruled out today: (1) cold TLB after the 256 MB flush (scratch/tlb/tlb.py: pre-touching one line per 64 KB of the
  weights changes 6-50 MB stream times by < 0.1 us on H100); (2) cold instruction fetch of straight-line code
  (scratch/icache.py: 31-62 KB of cold unrolled code costs nothing over a compact loop when the code has ~4 clk of
  dependent latency per instruction); (3) any entropy format below ~11.2 bits with cheap decode: per-lane fixed budgets
  land at 11.25 bits (same as a 2-bit window + 1.35% escapes), warp-level variable-length (10.8 bits) needs ~5 ops/weight
  of serial decode (ALU-bound at m=1). Format work dropped (<= +0.6% score).
- Public code scan (agent, Oct 26): lee101/openkernels v22 (Apache-2.0): same 12-bit c12 format, cuBLASLt search for
  m=128/256, router m=128/256 "wgr" (x as A operand, hi/lo as two B tiles, 16-CTA split-K through a global workspace
  with a monotonic per-tile counter, every CTA reduces 1/16).
- Co-residency (1 CTA/SM) caps 128-CTA cluster grids: cluster 4 -> 31, 8 -> ~15, 16 -> 7 clusters. The m=128 router
  "stacked hi/lo" idea (wgmma m64 = hi rows of 32 experts + lo rows of the same experts, 8 expert tiles) needs 16 clusters
  of 8 at 128 CTAs: does not fit; not built.
- **rx (src/rx.cu)**: rd with the CTA's x slice resident in shared memory: one TMA burst at t = 0 (box 64 k x ceil8(m)
  rows, 128B swizzle, issued before the weight loads), B fragments by 2 conflict-free LDS.128 per token tile (chunk c of
  token row t at c ^ (t & 7)); units / records / decode / owner-distributed cluster sum as rd. Exact (probe rows at
  escape columns). H100 (scratch/rx/rxtest.py, t): o m=32 (4,1,4,1,4) 5.18 (wq CL2 5.44, tuner pick in v72 local);
  o m=16 (2,1,8,1,4) 5.09 vs rd 5.02; o m=8 5.02 vs rd 4.77; pooler/unpooler m=16 +0.4-0.5 vs rd; unpooler m=32 18.66
  vs wq 17.7; qkv m=16/32 much worse (14.5-16.7: 144-CTA layouts). ST=1 best for rx on H100.
- H100 wq m=32 checks: x fully resident (XS = all k-blocks; unpooler NWG=2 CL2 19.10 vs CL2 WS4 17.31; qkv CL11 XS12
  needs 2 waves) and per-warp cp.async W rings (WC: pooler 19.1-20.6 vs 19.0, unpooler 20.1 vs 18.0) are both worse.
  The H100 cannot show the H200's m=32 bottleneck; deeper in-flight rd (ST 4) is also consistently slower on H100.
- **Sweep probes (scratch/make_sweep.py + scratch/sweeps/<name>.py -> probe/sw_<name>.py)**: v72 with CANDS replaced
  by a sweep (non-swept shapes fall back to torch) and the wq / rx / rd instantiation lists cut to what the sweep needs;
  ~60-72 s prepare, 9/9 tests. One check run = H200 tuner times of ~40 candidates. Oct 27 00:00 batch: v72 scored,
  sw_m32a (33 m=32 candidates), sw_m16a (40 m=16), sw_m1a (40 qkv/o m=1/8), probe45/46/43/44.
- rd cp.async W ring with the occupancy cap (code 117 = CP 2, 125 = CP 3; ST=1, 64 regs, 2 CTAs/SM) for qkv m=1/8: exact;
  H100 10.27 / 11.07 vs 10.11 (ST=1 registers). Deep-in-flight variants without the occupancy cap lose on H100 because
  144 CTAs at 1 CTA/SM need a second wave on 12 SMs. Round-2 H200 sweep candidates.
- Robustness (make_v72.py): every candidate's preparation runs in try/except (a plan with too many escape records in a
  warp, e.g. on held-out weights, skips the candidate instead of failing prepare()), and a shape without any working
  candidate falls back to torch. sub_v72.py rebuilt with it (same candidates).

## Session 12 (Oct 27 2026, from 00:00 UTC): night batch, v73, 11-bit format study (parked)
- **v72 scored 1.5128** (job d23a9f878b3b4aa3): d32 1.441 (was 1.39). Sweeps (H200): m32a d32 52.21 us (pooler m=32 wq
  (2,12,12) 19.0 vs (2,16,8) 19.4 tuner; qkv (3,16,12) 14.9); m16a d16 47.87 (o m=16 rx (2,1,8,1,4) 9.09); m1a qkv m=1
  sk16 ~ rd 101/229/549; m128a: x L2 prefetch (xpf) does NOT help wq at m=128 (24.0 vs 23.6) or m=32 -> hypothesis dead;
  router m=128 rtc2 (64,8,8,128) 9.92 vs rtw 10.3. v73 = merge_cands top-3 of all runs (job 7aae4eb2feae4e8a).
- Score = geomean over loads of (sum SGLang / sum ours).
- **11-bit format (F11, rd code bit 21; scratch/f11/f11.py packer + emulator, scratch/f11/f11test.py A/B harness)**: sign +
  2-bit exp>>1 window + low byte, 1408 B units, lossless (emulated + GPU probe rows exact); escapes 1.25-1.36% (unpooler
  2.49%; a shifted pairing (e8+1)>>1 would give 1.25%). Effective 11.2 bits vs 12.03. H100 pure stream with escapes left
  wrong (11nr) vs 12-bit: qkv m=1 9.4-9.7 vs 10.0-10.2, pooler m=1 15.0-15.4 vs 16.4-16.8, o m=1 3.9-4.2 vs 4.5-4.9,
  unpooler m=8 2.5-2.75 vs 3.0-3.4, o m=8 4.0-4.2 vs 4.7-5.0, qkv m=16 9.5-9.9 vs 10.1-10.6, o m=16 4.2-4.4 vs 4.8-5.1.
  **Every exact escape scheme gave the gain back** (all exact, all measured): per-unit smem staging + red.xor (v1),
  double-buffered xor planes (before or after the mma), records interleaved after unit 0 (F11R), deferred FMA pass with
  x gathers (F11D: pooler m=8 30.9 us! uncoalesced 2-byte gathers ~1 L1 request/clk/SM), 12-bit deferred (ED), per-unit
  16-byte escape headers (EH), step-0 fixup from an inline header (FX: spills at the 64-reg occupancy cap). Pooler (1,1,16)
  is the only shape where F11 + planes wins (15.5-15.9 vs 16.3-16.6).
- Timeline (RD_TL) + ablations: a record list stored apart from the units arrives at a random point of the initial DRAM
  burst and every warp waits for the later of the two (11np vs 11nr +0.4-0.8 us); the existing 12-bit RD_ER4 path pays
  the same: **12-bit with escape code removed (12ne, wrong) is 0.2-0.6 us faster on every small shape** (o m=1 4.3-4.5 vs
  4.5-4.9; unpooler m=1 2.2-2.9 vs 2.8-3.4). SASS: the escape-record SHFL sits right after the load burst (stall) and a
  BSSY'd while-loop separates each unit's decode from its MMAs. A forced wait without the patch code (12nw) recovers
  ~half (qkv) to all (o) of the gap: both the wait and the per-step code cost. Noise floor of these A/Bs ~ +-0.3 us.
  Open: a correct escape path with 12ne speed (worth ~3 us over d1/v1/d16 on H100); F11 only pays if that exists.
- **probe45 (H200, wq with ablations; t = in-prepare graph time minus a trivial graph, ~judge - 0.7)**: pooler m=32
  (2,16,8 KQ4, 128 CTAs) full 13.95 | no wgmma + no decode (abl 5) 13.54 | + no x (abl 7) 12.67 | no producers (48,
  compute on stale data) 7.07: the m=32 kernels are memory-path bound; the W stream alone is at the byte floor, x adds
  ~0.9 us (32 MB of x re-reads vs 50 MB W: every 64-row CTA reads x of its whole K range), compute ~0.4. unpooler m=32
  (1,16,8): 13.31 / 13.28 / 12.67 / 6.43. qkv m=32: CL11 (396 CTAs = exactly 3 per SM) 9.57 vs CL3 KQ4 (108 CTAs)
  10.82; CL11 memory path alone 8.48 (floor ~7.4), so ~1.1 us is compute/memory overlap. o m=32 4.93 (xpf 4.74),
  cuBLAS 5.09-5.28. m=128: qkv (3,8,8) 13.25 vs cuBLAS 15.65; pooler (2,12,8) 18.75 vs 24.58 (!); unpooler (1,12,8)
  18.21 vs 17.92; unpooler memory path alone (abl 5) 15.07 (KQ4) / 15.20 (KQ2 CL2).
- probe46 / probe43 output was lost: the judge's profiler floods the log after prepare (USDT lines) and only the last
  16000 chars are kept. Probes must re-print their results at the very end (sweeps' [tune] lines survived).
- Nsight (H100, o m=1 rd (1,2,8,1,101), cold): escape path vs none 8.00 vs 7.33 us (base clocks), +33% instructions
  executed (199 vs 150 per warp, mostly the patch body in the ~24% of warps with an escape); stall sampling: the
  escape-record SHFL (waits for the record load) is 7.4% of samples, the rest of the profile is the same (first HMMA
  30%, EXIT 22%). The startup record wait is the main cost.
- **F11 now in submissions (scratch/make_v74.py: compress11 + lossless GPU emulation check in prepare, plan_rd11, F11
  dispatch on rd code bit 21; bit 30 with F11 = shifted pairing F11S)**. F11 + xor planes wins only where many warps
  hide its latency: H100 tuner pooler m=1 20.86 vs 21.76 (229|F), m=8 21.02 vs 21.92, m=16 (2,2,8,1,113|F, needs the
  new F11 cp.async ring path) 21.44 vs 22.05; o m=1/8 (1,1,8,1,613|F) 9.57-9.60 vs 9.73-9.92. qkv / unpooler lose
  (unpooler even with F11S: escapes 1.25% but the exp0 subtraction costs as much). v74 = v73 + F11 (pooler, o, qkv
  m=1/8); v75 = + pooler m=16 F11 ring; v76 = + rd MT=4 for pooler m=32 ((4,1,8,1,1635): H100 tuner 23.62 vs wq 23.90;
  rd MT=4 was never offered to the H200 tuner at m=32; it loses for unpooler 24.0 vs 22.98 and qkv 19.8 vs 16.93).
  Local H100 loads v76 vs v73: d1 1.772/1.709, d16 1.677/1.621, d32 1.579/1.540, v1 2.205/2.071 (~+3% geomean).
- qkv balance (144 strips on 132 SMs): cluster-8 K splits (1152 CTAs) are much slower (11.3-20 vs 10.1 us H100).
- m=32 128-row tiles (wq NWG=2, small rings so cluster-4 grids are co-resident) lose on H100 (pooler 26-33 vs 23.7);
  queued on H200 as probe/sw_m32x.py (job fbcb39a969b542f6) since the H100 cannot show the x-traffic penalty.
- Research agent (Oct 27): nothing published reaches memory-bound fused decode at <= 11.2 b/w; NF12 (12-bit, ICLR/
  NeurIPS'26) gets ~91% of ideal; for M=128-256 wave quantization (grids not filling 132 SMs) is the documented lever.
- **v73 scored 1.5147** (job 7aae4eb2feae4e8a; v72 1.5128): d32 52.73 (pooler m=32 14.78 vs 15.52, qkv m=32 11.04 vs
  11.41) but the other loads moved by noise: same kernel configs differ run to run by up to +-0.3-0.6 us per shape
  (router m=256 7.89 vs 8.49), so one scored run is good to ~+-0.5% of the geomean; compare candidates by the in-run
  tuner lines (45 + 135 reps), not across runs. Status JSON now: result.records (event == "benchmark"), result.log_tail.
- qkv m=256 with dg (128-token x 64-144-row tiles, cluster 2; or 256 x 136): H100 tuner 27.3-62 vs pinned lt 23.4: no.
- Router agent (scratch/agent_router, interim): new 'rtws' variants H100 m=128 5.57 vs rtc2 6.30, m=256 7.68 vs rtw
  8.45 (exact). Agents also on o (scratch/agent_o) and m=32 (scratch/agent_m32).
- Design (not built; build if the H200 escape probe confirms ~0.3 us/shape): **virtual escape unit (VEU)** for the 12-bit
  rd path. Per (strip, cluster rank): the ~18 escapes become 2 virtual k-columns each ([w | -v], v = the offset-0
  decode, both exact bf16) in one extra raw-bf16 A-fragment unit (16 rows x 64 virtual columns = 2 KB, + 128 B of u16
  source columns), +1-1.3% bytes. Warp 0 of the CTA cp.asyncs it into shared memory at t = 0 (no wait), gathers
  x[t][k_j] for its B-fragment slots after the first ST group (L1 hits: the warps just read those columns), and adds
  one MMA group (4 k16 steps x MT) at the end of its loop: acc += A_v x B_v. The main loop carries no escape code (12ne
  speed: -0.2..0.6 us per small shape on H100). Only for the 12-bit format (F11's 1.3% escapes would need +44% bytes).
- **H200 escape-path cost (sw_esc, tuner first pass)**: 12-bit vs escape-free diagnostic: qkv m=1 13.4/12.6, pooler m=1
  17.4/17.0, unpooler m=1 7.7/7.5, m=8 7.9/7.4, qkv m=16 13.6/13.0, pooler m=16 17.9/17.2, unpooler m=16 17.9/17.1:
  ~0.5 us per shape on the judge GPU (~+2.5% if removed exactly). VE (rd code bit 23: escapes corrected after the loop
  by one mma.sync per 8 escapes, A = (w, -v) pairs at static fragment positions, x from L1; exact, probe rows exact)
  measured ~= 12-bit on H100 (not 12ne); VEI (records inline after unit 0) no better; forcing 12ne to consume the
  record after the loop keeps it fast, so record arrival is not the cost. VE is being timed on the H200 (sweep esc2);
  a local esc2 harness run hit an illegal memory access in the benchmark phase (VE configs run clean in isolation
  and under compute-sanitizer; being reproduced with CUDA_LAUNCH_BLOCKING).
- **Router kernels from agent (scratch/agent_router; src/rtws.cu, src/rrz.cu; scratch/make_v79.py)**: rtws (rtw with
  hi + lo in one wgmma, N = 2 NC): H100 m=128 5.34-5.44 vs rtc2 6.13, m=256 7.81 vs rtw 8.14; rrz (rrt on escape-free
  13-bit hi / lo, canonical split with lo zeros coded): m=16 3.44 vs rrt 3.60, m=32 4.08 vs 4.27. v79 = v77 (+og o
  m=128) + these; local tuner picks all four; submitted 096b9cad53154b86.
- og (scratch/agent_o -> src/og.cu): o m=128 6.56 vs lt 6.62-7.26 (median ~6.94) H100; m=256 tie; m=32 no gain.
  Finding: x TMA box must be ceil8(m) rows when m < NT or TMA takes a slow zero-fill path (m=33: 8.16 -> 6.62); our
  wq / dg / rtc2 / ol use NT-row boxes (only matters for nearby shapes; TODO before the final review).
- **H200 verdicts (tuner lines of v74 / v76 / sweeps; the H100 is a poor proxy for these memory-bound kernels)**: F11 does
  NOT help on the H200: pooler m=1 tie (17.2-17.3), m=8 worse (17.4-17.6 vs 17.3), m=16 ring 20.1-20.9 vs 18.0 (!), o
  m=1/8 9.2-9.6 vs 9.0-9.2, qkv 15.8-16.4 vs 13.3. rd MT=4 pooler m=32 20.7 vs wq 18.9 (x traffic). 128-row m=32 wq
  (m32x) pooler 24.5-32 vs 18.9, unpooler 19.0 vs 18.8. qkv multi-strip CTAs (qkvx) worse (m=8 14.5+ vs 13.3).
  v74 scored 1.5180, v76 1.5196 (v73 1.5147): within noise.
- **Nearby-shape fix (wq)**: the submission template inlines src/wq.cu, GENERATED from src/wq_body.cu by
  src/build_dg.py: re-run build_dg.py after editing any *_body.cu! With the x box (and the output-store box) = ceil8(m)
  rows when m < NT: kernel_fn pooler m=33 34.4 -> 25.4 us, m=64 32.3 -> 25.8, unpooler m=64 34.4 -> 24.6 (all now <=
  the m=128 time). Scored shapes unchanged (m = NT). Still slower off-bucket: rtw / rtws router m=200 14.05 vs m=256
  11.20, m=100 9.95 vs 9.18 (multi-token-tile kernels: needs a second x map for the partial last tile; TODO). ol, rrz,
  rd fine. m32 agent: no H100 win at m=32; found wq bugs: KQ > 1 with WS or XS not a multiple of KQ -> stale mbarrier
  parity (launch failure), UB=2 + KQ=4 -> wrong results; now rejected in make_sweep / neighbors.py / prepare().

## Session 13 (Oct 27 2026, from 06:45 UTC): v82 (VE) 1.5454, m=128 RS-loop anatomy
- **v79 scored 1.5073** (job 096b9cad53154b86; router m=32 rrz 4.49 good, rest noise), **v82 scored 1.5454** (job
  22a07da63f6a4d4e; = v81 + VE variants (rd code | 1 << 23) of every small-m rd candidate, F11 candidates dropped): qkv
  m=1 9.20, m=8 9.38, m=16 9.42; unpooler m=16 13.44, m=8 3.68; pooler m=16 13.67; o m=16 5.35. VE wins 0.2-0.5 us per
  small rd shape on the H200 (sweep esc2v, same-run tuner lines). scratch/cmpruns.py a.txt b.txt... = per-shape table of
  scored runs (profiles/*.txt).
- Gap budget vs 12-bit streaming floors (judge fit 1.2 + 0.4 + B / 4.4 TB/s): d1 ~4.0 us, v1 ~4.4, d16 ~4.7, d32 ~10.9
  (qkv m=32 +3.4, pooler +2.1, router +2.0, unpooler +1.8, o +1.6). Small m at the floors + our large m = ~1.65 (> the
  leader): the leader is mostly ahead at small m. Value per us: d1 0.45%, v1 0.42, d16 0.36, d32 0.32, v16 0.25, v32 0.20.
- **wq m=128 loop anatomy (H100 = same compute as H200; scratch/pp/wqpp.py layer:m:NT:NWG:CL:WS:XS:DPX:KQ[:SO[:ABL]],
  TL=1 prints per-CTA timelines, WQFLAGS=-DWQ_CLK per-stage clock64 sums of the consumer loop)**: unpooler m=128
  (128,2,2,9,5) DP2: pure-wgmma loop 9.7 us (86-93% of tensor peak), compute-only (abl 10) loop 14.9 us (56%), +0.5 us
  prologue +2 us epilogue (CL=2 DSMEM push + TMA store). Per k-block a consumer warp spends ~950 clk (2 WGs x 4
  m64n128k16 = 512 clk of tensor): x mbarrier poll ~110, fence+4 HGMMA issue ~180, wait<1> ~10 (the pipe is idle, the
  chain is the bottleneck), W mbarrier poll + 3 LDS.128 issue ~330, decode (waiting on the LDS) ~165, fin ~110.
  LDS latency under HGMMA load ~140 clk (70 idle; abl 16384 probe). Independent extra LDS / ALU ops cost nothing
  (abl 512/1024 probes); everything on the dependent chain costs its latency.
- Tried and failed (all exact, all on H100 compute-only + full): **ping-pong** of the two warpgroups through named
  barriers (DPX +160: 17.5 -> 19.2 us compute-only), **relaxed** consumer arrives (-DWQ_RELAXED: no change), producer
  poll backoff (-DWQ_PSLEEP: no change), **look-ahead** W loads one k-block early (DPX +320: the cost moves into the
  decode, ~same), **named-barrier signaling** (DPX +640: two signaler warps mirror the TMA full barriers onto per-slot
  bar.sync ids: x wait 110 -> 36 clk but the time moves to the decode / signaler; total ~same), DP=4 (14.3 vs 15.1
  us loop). Conclusion: one consumer warp per SMSP per warpgroup cannot hide ~800 clk of shared-memory round trips per
  k-block, and more warpgroups do not fit the registers (acc 64 + A 32 + unit 12). At m=256 (NT=256, 2 WGs) the loop
  reaches ~85-88% of pure, but the K-split epilogue (64 KB DSMEM push, ~3.8 us) loses to cuBLAS. Options kept in
  src/wq_body.cu (PP / LA / NB / relaxed / probes), unused; host decodes DPX = DP + 10(UB-1) + 20 WC + 40 MC + 80 AL +
  160 PP + 320 LA + 640 NB from abl_dp bits 16-19, 25-27, 29, 30, 31 (scratch/make_v83 must pass bits 29-31 if used).
- wq escape handling at m=32/128 (abl 256 vs 0, H100): pooler m=32 -0.1 us, unpooler -0.13, qkv m=32 CL12 -0.32, qkv
  m=128 -0.19: a VE-style post-loop correction for wq is worth <= ~0.3 us per shape.
- m32b sweep (H200): qkv m=32 cluster 12 14.88 vs 11 15.20 (tuner), pooler XS16 tie, unpooler x multicast no gain.
- **probe43b (H200, job c9e81b08743a4aec; probe/gen_probe43b.py, results re-printed at exit)**, t = graph - trivial
  graph (judge ~ t + 1.15): all-loads-at-t0 LDG streams: 6.3 MB 1.41-1.50 (4.2-4.5 TB/s), 8.4 MB 1.86-1.92, 12.6 MB
  2.88-2.94, 28.3 MB 6.14-6.46, 50.3 MB 10.72-10.78 (4.7 TB/s). Judge floors: 2.6 / 3.0 / 4.05 / 7.3 / 11.9 us (lower than
  the old probe1 fit). Pieces on a 6 MB stream: dependent first load +0.26-0.36; CTA reduction ~0; cluster barrier
  +0.35-0.45; DSMEM push +0.3-0.4 (CL2-4), both +0.75-0.85; bulk copies instead of LDG +0.2-0.26 (12 MB +0.4); cluster
  pushes on 8-28 MB +0.5-0.8. (Its "160 KB smem" rows are 2-wave artifacts: 256 CTAs at 1 CTA/SM.) Rings on 50 MB:
  TMA 6-24 KB slots 11.1-12.1 (24 KB x 8 best), LDG 8-deep x 8 warps x 256 CTAs 10.94-11.23, 4-deep 11.55-11.94;
  28 MB: LDG ring 144 CTAs x 16 warps x 8-deep 6.37-6.53 (only +0.2 over all-at-t0) vs TMA 108/144 CTAs 6.91-7.49.
  => v82 small-m gaps vs floors: m=1 qkv +1.9, pooler +1.5, unpooler slice +1.3, router +1.06, o +1.0; m=8 qkv +2.1,
  pooler +1.4, router +1.4, o +1.3, unpooler +1.1; m=16 qkv +2.1, pooler +1.8, unpooler +1.5, router +1.4, o +1.3; m=32
  qkv +4.15, pooler +3.2, unpooler +2.9, router +2.0, o +2.0. Halving all of them would be worth ~+7% (-> ~1.66).
- **cp1 sweep (H200, job 66849bb26097402b)**, tuner us: qkv m=1 229|V 13.2, CP2 117|V **12.70**, NE 741|V 12.83,
  101|512|V 12.80, CP3 125|V 13.5, WK8 CP3 15.6; qkv m=8 NE 741|V **12.83** vs 13.25-13.3; pooler m=1 NE 16.96 ~ 16.99;
  pooler m=8 37 best; o m=1 NE ~ baseline 8.58; o m=8 baseline; unpooler m=1 rd(1,2,8,4,101) 7.58 ~ r8 7.65. -> v83.
- scratch/make_tl.py <spec> -> probe/sw_<name>.py: sweep probe built with -DRD_TL that, after tuning, replays every rd
  candidate after an L2 flush and prints per-CTA globaltimer percentiles (start / first ST group / loop end / partials
  / end), split by CTAs per SM. H100 (local): qkv m=1 first 1.5 us, loop end 9.0 (8 dependent unit loads per warp),
  o m=1 first unit only at ~4 us (whole 12.6 MB requested at t=0), pooler m=16 first 4.35 us.
- **tl1 (H200 timelines, job c62465bf7e0142cb, scratch/make_tl.py; RD_TL build, globaltimer 32 ns on the H200 but
  256 ns on the H100)**, us from the first CTA start, min/median/p90/max over CTAs: qkv m=1 (229|V): first unit done
  1.25 med, loop end 6.50 / 7.52 max, end 7.10 / 8.35 max; the 12 SMs holding two of the 144 CTAs end ~0.6 us later
  (8.35 vs 7.62): qkv is latency-bound per warp (~0.74 us per sequential unit, ST=1) and imbalanced. qkv CP2: first
  2.66 (bigger initial burst), end max 8.51; NE: end max 8.19. pooler m=1: first 1.95, loop 10.98 / 11.71, end 12.06
  max vs pure stream ~10.75. pooler m=16 (CP2): first 3.26. o m=1: all data by ~3.0 (= pure stream 2.9), loop 3.26,
  end 3.55 / 4.06 max: post-arrival ~0.55 us (VE pass ~0.25 + reduction/store ~0.3) plus spread. In the RD_TL build
  unpooler m=16 runs a second wave (extra registers): ignore its line. H100 clock64 (RD_TL2): the CTA reduction is
  ~220 clk + ~130 clk stores; H100 "red -> end" gaps are globaltimer quantization.
- **VEP (rd code bit 22 with VE; replaces the never-shipped VEI)**: the VE correction's x values are gathered right
  after the prologue (records arrive with the first loads), so the post-loop pass has no dependent loads. Exact (all
  shapes, scratch/pp/candcheck.py). H100: o m=1 9.54 vs 10.05, unpooler m=8 rd 8.48 vs 8.67, but MT=2 configs lose
  (pooler m=16 +1.2, unpooler m=16 +4.3: +2 MT registers cross an occupancy step). H200 sweep vep1 job 613af6aed55d4017.
- RS-wgmma + register-streamed W (src/wr_body.cu) is fundamentally blocked: wgmma.fence (WARPGROUP.ARRIVE) waits for
  every in-flight register load of the warp, so a D-deep LDG ring drains at every k-block (its H100 memory-only time
  24.4 vs TMA 17.9 us). At m=128 W must pass through shared memory, where HGMMA B reads saturate the port: issuing the
  3 LDS.128 of a unit takes ~330 clk (abl 32768: skipping the odd k-blocks' barrier waits changes nothing).
- **sv (src/sv.cu, scratch/sv/svtest.py; shelved)**: qkv m<=16 over exactly 132 CTAs (strip c + 1/11 of one of the 12
  extra strips), every unit cp.async'ed at t = 0 into shared memory (216 KB/CTA), extra strips combined by red.add into
  a self-resetting fp32 workspace + counter (last of 44 contributions converts). Exact (probe rows at escape columns,
  3 replays, workspace clean). H100 (vs rd 9.9-10.9): full 12.8 / 15.0 / 19.1 us (m=1/8/16). Stream-only without
  extras 8.3-8.6 (faster than rd), but the cross-CTA protocol costs ~1.8 us (its fence / atomics queue behind the
  stream; even on dedicated warps) and in-order processing adds 1.2-3.5 us (a warp waits for its first unit; m>1 x
  fragments are dependent L2 loads). Would need out-of-order unit processing (mbarrier per unit) and no in-kernel
  cross-CTA protocol. With rd ST=2/CP3 also losing on the H200 (sweeps), qkv small-m stays rd.
- **v84 scored 1.5156** (job 48e5b8b479c6466c; v82 1.5454): same tuner picks, but every in-prepare time of the run was
  0.2-0.45 us slower and the identical cuBLAS m=256 shapes moved 0.3-0.6 us: each scored run lands on a different H200
  node (result.machine.node), node-to-node variation is ~1-2% of the geomean. Compare versions by in-run A/B only.
  v84 = v83 cands + VEP for o m=1/8 + a quieter tuner (scratch/make_v84.py: 101 / 301 reps, +4 s prepare).
- **r8 VE (src/r8.cu OB bit 3, plan_r8_ve in scratch/make_v85.py)**: post-loop exact escape correction for the swapped-
  operand r8 (B = (w, -v) pairs at the record's row, A = x[token][k] in both k slots). Exact; H100 tie. Candidates
  ('r8', 16|32, 9) for unpooler m=1/8 in v86.
- **Nearby shapes (scratch/nearby2.py, SUB=<submission>)**: the pinned cuBLASLt configs ("lt") were 1.5-2x slower off
  their bucket's m (H100 kernel_fn: qkv m=129 37.1 vs m=256 22.9, pooler m=129/200 45.5/47.5 vs 31.3, unpooler m=129
  49.4 vs 29.6) - slower than SGLang. scratch/make_v86.py: "lt" only at the exact bucket m, else the default cuBLAS
  path (SGLang's): pooler m=129/200 35.6/39.0, unpooler 30.6/31.1, qkv m=129 27.7 (m=200 39.7 is cuBLAS's own
  heuristic, = SGLang). Router m=33-64 (rtc2 64-token tiles, partial-tile TMA) 12.5-13.3 vs m=32 9.4 / m=128 10.7 and
  m=200 15.3 vs m=256 13.6: still faster than SGLang there; partial last token tile fix still TODO (rtc2/rtw/rtws).
  v86 (job 356efbc049744ab3) = v84 + r8 VE candidates + the lt guard.
- **Router partial last token tile fixed (src/rtc2.cu, src/rtws.cu, src/rtw_body.cu -> build_dg.py)**: a second x
  tensor map with box = ceil8(rows of the last tile) and a matching expect_tx for the last token tile (stale rows past m
  only feed unstored outputs). H100 kernel_fn: router m=33 13.28 -> 10.18, m=64 12.51 -> 10.05, m=129 13.63 -> 11.78,
  m=200 15.30 -> 12.96 (all <= m=256 now). scratch/pp/nearcheck.py <sub> layer:m ...: the judge's own checker at off-
  bucket m: v87 passes router m=33..255 and qkv/pooler/unpooler/o m=33/100/129/200 (normal + outliers).

## Session 14 (Oct 27 2026, from 11:00 UTC): escape-record starvation, RS / VEI, router rq (v88)
- **v87 scored 1.5367** (job 5e5d6f75606c4d2e; v82 1.5454, v86 1.5222): node noise; v87 = v86 + router partial-tile fix.
- **tl3 (H200 timelines with ablations, scored-run probe b31236954a54418f)**: qkv m=1 CP2 117|V: first unit 2.69 us,
  single-SM end 7.55-8.38; the same kernel without escape handling (bit 27, diagnostic): first 2.08, single-SM end
  6.98-7.07 (all 120 single-SM CTAs within 0.1 us!), doubled-SM end max 7.62. => escape handling costs ~0.9-1.2 us on
  qkv m=1 and ~0.3-0.4 on pooler m=1 (H200); the doubled SMs another ~0.55. Per-SM tail correlation (new [TL] line) is
  0.5-0.9 across runs: the slow SMs (ids 124-131, 0-6) repeat.
- **Mechanism (H100 SASS + timelines)**: the VE record words are a scattered side read; DRAM serves them late (the
  weight stream's row hits go first, FR-FCFS). (1) In the CP2 build ptxas put the record LDG on the same scoreboard
  (SB5) as the first x fragments, so the first unit waited ~1 us for the records. (2) In the NE build (64 regs, at the
  2-CTA/SM cap; no-escape build 60) the cost is the post-loop pass + register pressure. Not the cause: in-order L1TEX
  returns (microbench: an L1/L2 hit is not held behind an older DRAM miss), smem carve-out reconfiguration (no cost).
- Harness pitfall: run.py takes /work/.gpu.lock only for its timing phase; prepare() (tuner + timelines) runs unlocked
  and other sessions' jobs perturb it. scratch/san/tlrun.py runs a probe's prepare() directly: wrap in flock.
- **rd RS (code bit 31)**: each warp's 16 VE records by one 64 B TMA bulk copy into smem (own mbarrier), read only after
  the loop. Exact (35/35 candidates, candcheck). H100: fixes the CP2 first-unit delay (2.74 vs 3.58 us) but the tail /
  tuner time barely moves (15.9 vs 16.0; NE configs 0.3 worse). H200 verdict pending (sweeps rs1 / vei1).
- **rd VEI (code bit 33) + VEG (34)**: records inline after each warp's unit 0 (stream step 0 = [G][1536 + 64]),
  loaded with unit 0; VEG gathers the correction's x values after the first ST group. Host side in scratch/make_v89.py.
- rd XF (code bit 32: x fragments before the CP prologue): no effect.
- **Router rq kernels (agent, src/rq.cu, H200 probe 196ddee0d57b4446)**: m=1 rqf (FP32 rows as given, no reduction)
  2.05 vs rt14 2.56 (t), m=8 rqzc 2.59 vs 2.82, m=16 2.85 vs 3.01, m=32 tie. v88 = v87 + rq candidates (9/9 local,
  nearcheck router m=2..31 pass).
- **m=32 sab kernel (agent, src/sab.cu)**: exact, lost on the H200 (job 0e64034674734f97: unpooler 19.42 vs wq 18.78,
  pooler 20.19 vs 19.14, qkv 18.91 vs 15.10, o 10.62 vs ol 10.18); escapes ~1.1 us and x ~1 us of sab's time; inline
  records (EIN) recover most of the escape cost on the H100. Follow-up probe scratch/agent_m32c/sw_m32d_probe.py.
- wq: the consumers wait on the escape-record bulk copy (a separate side read) before their first k-block; probe wqe1
  (wq ablation 16384 = no records, repurposed from the old latency probe) measures that wait at m=32 and m=128 on the
  H200. make_sweep.py now times "diagnostic" candidates (rd bits 24-27, wq tuple field 10) without selecting them.
- Local (H100) m=16 ablations (tl11, v87 picks): no escapes -0.3..-0.5 us everywhere; **x is the big m=16 cost**: pooler
  (2,2,8,1,113|V) first unit 4.35 us with x vs 2.5 without, loop end 17.9 vs 16.1 (x through L1/L2 ~64 MB vs 50 MB of W:
  512 CTAs x 128 KB K-half slices). RS / VEI / VEG: no H100 gain at m=16; RS and VEG fall off an occupancy cliff on
  unpooler m=16 (+4 us). rx (x resident in smem, WR strips share it) is the natural m=16 fix; it lost on the H200 before
  partly because it waits for its separate record words before the loop -> rx ri (records inline after unit 0, runtime
  flag in WR bit 8; host make_v90) in sweep wqe2.
- vei1 locally: all 57 candidates exact (candcheck); H100 tuner differences within +-0.3 us (H200 decides).

## Session 15 (Oct 27 2026, from 17:00 UTC): v91 (rtx), public scan, qkv balance (MINI)
- **Router agent 3 (src/rtx.cu, scratch/agent_router3/)**: rtx = W hi/lo as the wgmma A operand (hi / lo rows interleaved
  per 8 experts, folded in registers), x as B (N = 128 / 256 tokens), K split 128 / KBC, TMA reduce-add epilogue into
  the FP32 output, per-call epoch + output zeroing by a helper warp. Exact (FP64 rel 2.5-2.8e-6, off-bucket m pass). H100:
  m=128 rtx(128,1,8,5) ~ rtc2 - 0.2..0.45, rtws still best locally; H200 decides (probe_rtx.py at midnight).
  **v91 = v90 + rtx candidates** (GEN=agent_router3/make_rtx.py, scratch/agent_router3/rtx_cands.txt): 9/9, candcheck 0,
  nearcheck router m=33..256 + qkv m=100 + pooler m=129 pass. Scored run armed for Oct 28 00:01:30 (frozen copy
  scratch/sub_v91_frozen.py), replacing v90.
- **Public scan (agent, scratch/public_scan_oct27.md)**: new: chenwainuo/okc (Apache-2.0) beats us on qkv m=128 (12.75
  vs 15.23), pooler m=128 (18.29 vs 19.89), qkv m=32 (10.36 vs 11.18), router m=1 (3.76 vs 4.02): m=128 "rq" kernel =
  128 weight rows x all tokens per CTA (2 math WGs, register-decoded 12-bit A, x by TMA), K split in one wave (pooler 32
  x 4, qkv 18 x 7), BUT the split-K partials are summed in BF16 by TMA bf16 reduce-add (2-7 roundings,
  nondeterministic): below FP32 accumulation -> not for us; with an FP32 sum (~8 MB of reduce-add, ~0.45 + V / 3.5 TB/s)
  their advantage shrinks to ~0.5-1.3 us. Guild forum: H200 cold-cache stream ~ 1.9 us + bytes / 4.64 TB/s; SM clock
  1.70-1.79 GHz under load.
- Gap table (v87 judge us vs ~realistic targets; % of geomean): router 4.8%, qkv 5.5%, pooler 4.7%, unpooler 3.8%, o 3.1%.
  m=128/256 designs are boxed in (smem B reads 64 B/clk at full wgmma rate, split-K partials 4-17 MB, cluster-4/8
  co-residency, DSMEM ~20 GB/s per SM on the H200) - cuBLAS is near a local optimum there.
- **qkv balance premise (probe/sw_bal1.py, H200 at midnight; scratch/bal/gen_bal_probe.py)**: rd qkv picks on the real
  2304 x 8192 (144 CTAs) vs a synthetic 2048 x 9216 (same bytes, 128 CTAs, 9 units per warp) vs 2048 x 8192, for VE /
  escape-free / RS / VEI. H100: no clear difference (+-0.3 us). H200 tl3 had shown doubled-SM CTAs ending 0.55 us late.
- **rd MINI (code bit 35, OPT 2097152; src/rd.cu, host scratch/bal/mini.py, test scratch/bal/mini_test.py)**: 128 CTAs x
  (16-row strip + 2 escape-free "mini" rows); mini rows via one extra mma per k16 step (A = x fragments as M = tokens,
  B = mini weights in lanes 0..7), mini words of a warp's 8 units inline after unit 0 (1536 B, 12 registers, 6 shuffles
  per step), output rows through a host table appended to the escape records. Exact (probe rows at escape columns).
  Lesson: a per-step separate mini block (192 B / warp) was a late side read: +1.1 us at m=8 (ablation: consuming the
  mini words costs 1.1 us, the extra mma nothing). H100: m=8 tie, m=1 +0.4 us; integrate only if bal1 shows an H200 gain.
  Bug caught by candcheck (max |diff| == 0 vs the bf16-rounded FP64 reference on escape-column probe rows): MINI first
  skipped the non-inline escape-record load (ERI meant both "step-0 layout" and "records inline"); split into ERI /
  ERI_REC. A relative-norm probe check (mini_test) cannot see one tiny escaped weight: always run candcheck.
- **v92 generator (scratch/make_v92.py)**: v91 chain + MINI host side (st[<layer>_mini]: stream / VEI stream / esc + row
  table). Test build sub_v92t.py (v91 cands + MINI qkv m=1/8): 9/9, candcheck 0, nearcheck qkv m=1/3/8/9/16 pass.
- **wq timelines (scratch/make_wqtl.py, src/wq_body.cu stamp 5 = SM id; probe/sw_wqtl1.py at midnight)**: H100 local:
  qkv m=32 cluster-12 (432 CTAs) and cluster-11 (396) both run on only 116 SMs (84 / 68 SMs hold 4 / 3 CTAs, 16 idle):
  GPC-constrained cluster placement; CTAs on 4-CTA SMs end ~0.5 us later. qkv m=128 (108 CTAs): loop end 11.7-12.9,
  epilogue (DSMEM push + sum + store) ~1.5 us; pooler m=128: ~1.2 us.

- **Cluster placement (H100 wq timelines, scratch/sweeps/wqtl2.py)**: qkv m=32 layouts: cluster 12 / 432 CTAs -> 116 SMs
  (84 x 4 + 32 x 3); cluster 6 / 216 -> 124 SMs (92 x 2 + 32 x 1), tuner 16.83 vs 17.3 (best local); NWG 2 cluster 6 /
  108 -> 100 SMs + 8 doubled, some variants start a second wave at ~11 us; cluster 4 / 144 (KQ 4) -> second wave.
  Cluster co-scheduling is GPC-bound and GPC shapes differ per chip (disabled TPCs), so large-cluster kernels can vary
  node to node. Added cluster-6 (+ RI) qkv m=32 to the H200 wqtl1 probe.
- **Cluster placement map (scratch/clplace/clplace.py, H100, empty kernels holding their SM)**: cluster 16 x 256 CTAs
  (router rrt / rqzc / rrz at m=8-32) -> 116 SMs at 1-3 CTAs each (and 32 CTAs in a second wave at 2 CTAs/SM); cluster
  4 / 8 x 128 CTAs at 1 CTA/SM -> 8 CTAs in a second wave (120 SMs); cluster 7 x 126 -> 21 second-wave CTAs; cluster
  12 x 432 / 11 x 396 -> 116 SMs; rd S=4 x 576 (qkv m=16) -> 124 SMs (44 x 4, 80 x 5); only cluster 2 / no cluster
  fill all 132. (Worth an H200 run of the same map: GPC shapes differ per chip.)
- rtx (no clusters, FP32 TMA reduce-add into the output) at small m (NT=64, H100): m=8 4.83, m=16 5.12, m=32 5.31 us
  (graph - trivial) vs the cluster-16 picks ~3.4 / 3.7 / 4.2: no. The cluster placement loss is smaller than rtx's
  uncompressed W + short-pipeline cost at small m.
- wq UB=2 (12 KB W copies at NWG=1) with KQ=2 is also WRONG (err 0.18; KQ=4 was known): guards in make_v79.py / make_sweep.py now reject UB2 with any KQ > 1. UB2 + KQ1 is exact but slower (pooler m=32 tuner 25.2 vs 23.5 H100).
- **wr JIT (src/wr_body.cu ABL 1024; H100 unpooler m=128, 128 CTAs)**: every unit L2-prefetched D k-blocks ahead
  (cp.async.bulk.prefetch.L2, no register load -> no fence drain) and loaded just in time (LDG right after the wgmma
  issue, consumed before the next fence): 41.3-42.0 us (D = 4 / 8 / 12, the same with no wgmma) vs register-ring wr 26.4,
  cuBLAS 24.3. Each warp's 32 serial loads cost ~1.1 us each: the prefetch does not make them L2-fast, and one load
  in flight per warp is far too little (needs ~40-60 KB in flight per SM). Dead end; m=128 W must come through smem rings.

## Session 16 (Oct 28 2026, from 00:00 UTC): night batch results
- **vei1 (H200, job b458a127ed7c4060)**: VEI / RS / VEG give nothing on the H200: qkv m=1 VEI 12.77 vs VE 12.83, m=8 tie,
  m=16 VE best; pooler m=1/8/16 VE best (VEI +0.13..0.3); o m=1 VE = VEG 8.70; unpooler m=8 VEG 7.49 vs VE 7.55, m=16 VE
  17.54 (RS / VEG +5 us: occupancy cliff). The escape cost seen in timelines is not the late record read.
- **wqe2 (H200, 36a6f43a25714042)**: wq RI no gain anywhere; no-escape diagnostic (16640) pooler m=32 18.62 vs 19.30 (escape
  handling ~0.7 us), unpooler 18.62 vs 18.91, qkv m=32 ~0. m=128: lt pooler 23.71 / unpooler 22.88 vs wq 24.5-25.4;
  qkv m=128 wq ~18.8 vs dg 19.36 (this node). rx ri: still 0.6-2.8 us behind rd at m=16 (qkv 16.35 vs 13.57), o m=32 ol
  10.08 vs rx ri 10.18.
- **tl11 (H200)**: qkv m=16 (2,1,4,4) S=4 cluster: 576 CTAs on 124 SMs (44 x 4 + 80 x 5) - the same placement as the H100
  map; per-SM loop-end spread 0.26-0.67 us.
- **DSMEM is fast (scratch/dsm/dsmbulk.py, H100, cluster 2, 132 CTAs, nothing else running)**: 64 KB pair exchange in
  0.38-0.51 us (130-170 GB/s per SM) with one bulk copy (cp.async.bulk.shared::cluster.shared::cta), per-warp bulk
  chunks or element-wise st.async (137 GB/s); 96 KB 0.45 us with 4 bulk chunks. The old "64 KB push 2.6 us" figure
  included other costs. Cluster-2 K-split reductions of 64-128 KB cost ~0.5 us; cluster 2 is the only size that fills
  all SMs (placement map), so the m=128 tile tension remains: 128 CTAs with K split <= 2 force 64-row tiles (x 128 MB).
- Cluster placement with 2 CTAs/SM allowed (H100): cluster 4 / 8 x 128 CTAs -> 120 SMs (8 doubled, 12 idle); cluster 4 x 256 -> 124 SMs (8 hold 3). Only cluster 2 tiles all 132 SMs; the H200 qkv m=16 S=4 grid matched the H100 map (124 SMs).
- **rq2 (H200, job 2d17335df64c4c44)**: router m=1 z1(16,2) 2.18 vs rt14 2.62 (t); m=8 zc(1,16,8,4,128,1,3) 2.62 vs rrt 2.78;
  m=16 rrt 2.82 best; m=32 zc(4,16,8,8,2432) 3.55 vs rrz 3.68. zc m=8 ablations: no cluster sum 2.40, + no cluster
  launch 2.05, + no decode / mma 1.73: the 16-CTA clusters cost 0.57 us (launch / placement 0.35 + DSMEM sum 0.22).
- **GRED (router zck without clusters: red.global.add into the FP32 output + rtx-style epoch zeroing; attempt saved in
  scratch/agent_router2/rq_gred_attempt.cu, reverted)**: exact, but ~1 us SLOWER on the H100 (m=8 3.94-4.03 vs ~3.3,
  m=16 4.10-4.51 vs 3.10): 16 K ranks red.adding the same output lines serialize in L2 atomics (and an illegal address
  showed up in m=32 graph timing). Not pursued.
- **m32d (H200, 7cb854f7c39e4db4)**: sab loses everywhere: the fastest unpooler m=32 row ('sab', 4, 2, 8, 2, 1, 2081) 18.50 is a
  DIAGNOSTIC (OPT bit 32, inexact: candcheck max |diff| 9.2); valid sab (2049 / 1 / 3) 19.0-19.3 vs wq 18.94;
  pooler wq 18.43 vs sab 19.78; qkv wq CL11 14.82 vs sab 15.39; o ol 9.63 = rx 9.66 vs sab 10.30.
- **probe_rtx (H200, b1833ebf6d024dd3)**: rtx loses everywhere: m=128 rtc2(64,8,8,64) 4.96 vs rtx best 5.41, rtws 5.38; m=256 rtw 6.85 vs rtx 7.74 (t). Off-bucket: rtc2 / rtw best too.
- **tl12 (H200, 253457138757448b) - the key qkv m=1 picture**: end (single-SM CTAs min/med/p90/max | doubled-SM max):
  VE CP2 7.46/7.84/8.07/8.32 | 8.70; RS 7.39/7.70/7.94/8.13 | 8.42; **VEI 7.23/7.36/7.39/7.46 | 8.35**; escape-free
  7.07/7.10/7.20/7.23 | 7.65; NE 741|V 6.72/7.10/7.40/7.68 | 8.13. VEI removes the escape spread on single-SM CTAs
  (almost escape-free), but the 12 doubled SMs end ~0.9 us later and set the kernel end: VEI + balance (MINI) is
  the combination worth ~1.2 us on qkv m=1 (and m=8).
- **wqtl1 (H200 wq timelines, 2b2d2a0cd0f24a51)**: qkv m=32: cluster 12 -> 336 CTAs on 4-CTA SMs end 8.51 med / 9.73 max vs
  96 on 3-CTA SMs 7.81 / 8.67; cluster 6 worse (184 CTAs on doubled SMs end 10.72); cluster 3 (108 CTAs, 1 per SM) end
  8.90-9.41 and the in-run tuner pick (14.46 vs cl12 14.75, cl11 15.3). pooler / unpooler m=32 (128 CTAs, 1 per SM):
  perfectly balanced (loop ends within 0.6 us) but the loop streams 50 MB in 12.8-13.3 us = ~3.8 TB/s vs the 4.7 TB/s
  stream floor: the W path (6 KB TMA copies) is the m=32 bottleneck -> sweep w32b (deeper / bigger W rings, WC).
  RI slower everywhere (records inline delay step 1). qkv m=128 epilogue ~1.4 us, pooler m=128 ~1.2 us.
- **Scored v91 1.5223 (6336c345b40543f1), v88 1.5321 (4bf445f63c494dcd)** vs v87 1.5367: per-shape moves are node noise
  (+-0.3-0.5 us) except router m=1 4.02 -> 3.60/3.63 (rq z1 picked). The night's variants (VEI / RS / RI / rx ri / rtx /
  MINI) bought nothing on their own.
- **bal1 (H200, 549c6973b0514346)**: same bytes on 128 CTAs (syn 2048x9216) m=1 VE 7.07 vs qkv 144 CTAs 7.62 (-0.55 us;
  m=8 equal 7.81 vs 7.74). **MINI is +0.6..0.8 us worse on the H200** (m=1 8.45 vs 7.62, m=8 8.54 vs 7.74, m=16 8.77 vs
  8.16) although it tied on the H100: dropped. Balance next via rd S=2 (cluster pairs, 288 CTAs): sweep qs2.
- launch cost (H100, empty kernels, scratch/launch/lcost.py): 132-144 CTAs ~0 over a 1-CTA kernel; 256 x 512 +0.19, 512 x 256 +0.22, 1024 x 128 +0.54, cluster 12 x 432 +0.29, cluster 4 x 576 +0.32 us. In real kernels dispatch overlaps the first CTAs' work (timelines: all CTAs start within 0.1 us): small lever.

## Session 17 (Oct 28 2026, from 02:30 UTC): where the leader's 6% must come from; fl; chunked-W wq
- Per-load (v88): d1 1.70, d16 1.62, d32 1.48, v1 2.07, v16 1.27, v32 1.21. Gaps vs the H200 stream floors (probe43b,
  judge ~ t + 1.15): small m 1-2 us per shape, m=32 2-3.6 us: reaching floor + 0.3 us at m <= 16 alone would be ~+8%.
- Entropy check (scratch/ent/): bf16 weights 10.46 bits (exponent 2.54 bits, hb 2.63, lb 7.97); fixed-length tuple codes
  need ~3 bits/exponent for < 1% escapes; F11 (11-bit + escapes) already lost on the H200 (escape cost). Format is not
  the lever; per-kernel overheads are.
- tl12 re-read: rd qkv m=1 first unit 0.9-2.4 us, CTA end 0.4-0.8 us after warp 0's loop end (slowest warp + epilogue;
  per-warp k-range streams turn DRAM variance into CTA skew), doubled-SM CTAs +0.7 us. The pure 144-CTA LDG stream
  (probe43b) shows no doubled-SM penalty: a DRAM-bound kernel gives every CTA an equal share; rd's CTAs are latency-bound.
- **probe47 (H200, 25eb092332be435d; probe/gen_probe47.py, scratch/ovh/sp_cfgs47.py; node ~0.4 us slower than 43b's)**:
  50.3 MB TMA 48 KB x 2 slots, 16 consumer warps, 128 CTAs 11.17-11.33 (best; beats all-at-t0 LDG 11.42-11.46 and LDG
  8-deep 11.65); 24 KB x 4 at 256 CTAs 11.33; 24 KB x 8 with 16 warps 11.68 and 16 KB x 12 11.71-11.78 (more slots is
  worse); 28.3 MB: LDG 8-deep 144 CTAs 6.59-6.69, TMA 24 KB x 6 at 128 CTAs 6.69-6.72, 48 KB x 2 at 144 6.72-6.78;
  12.6 MB LDG 3.26 vs TMA 3.30-3.42; 6.3 MB LDG = TMA 24 KB x 2 = 1.92. => big copies, ~96 KB in flight per SM.
- **Agent fl (scratch/agent_fl/, src/fl.cu)**: small-m kernel with CTA-wide TMA chunks consumed by all warps in lockstep
  (no warp skew), x in smem; m=1/8 first, then m=16/32 with x chunks in smem (fixes the m=16/32 x traffic).
- **wq chunked W (src/wq_body.cu DPX + 1280 GS; abl_dp bits 33-34; tuple field 12 = GS; scratch/make_wqg.py; harness
  scratch/pp/wqpp_g.py)**: 2^GS consecutive k-blocks of a CTA per bulk copy / ring slot (WS counts chunks), chunked
  stream order [KBm / GW][G][GW][WB]. Exact on H100 (pooler/unpooler/o/qkv m=32, pooler/unpooler m=128). Limits: KBc %
  GW == 0, no RI; m=128 KQ=4 needs XS >= 8 (K-phase hand-over), so 48 KB chunks do not fit there. H200 sweep wg1.
- MW2 (rd MW mini warps cp.async their units at t=0): exact; fully unrolled version 18.6 us (spills?) -> unroll 1.
- H100: chunked-W wq pooler m=32 18.21 (pick) vs GS2 WS3 18.75 / WS4 18.98 / GS3 WS2 19.81; unpooler m=32 18.53 vs
  GS2 WS4 18.30; pooler m=128 21.70 vs GS2 WS3 21.50 (H100 DRAM-bound: copy size barely matters there; H200 sweep wg1).
- MW2 with unroll 1: H100 m=1 11.10 vs base 10.14, m=8 20.6 vs 10.1: the mini warps cost more than the H200's 0.55 us
  balance gain -> MW shelved (code kept, no candidates); qkv balance goes through fl instead.
- **wg1 (H200, 0d86f75648194eef; tuner us incl. graph overhead)**: chunked W does not fix wq: pooler m=32 pick 18.50 vs
  GS2 WS3 19.26 (worse); unpooler m=32 GS2 WS3 18.62 vs 18.91 (-0.3, keep as candidate); o m=32 ol 9.92 (wq 10.18,
  chunked 10.59); qkv m=32 CL3 14.66 (chunked CL8 16.93); pooler m=128 tie 24.32/24.38; unpooler m=128 lt 22.27 (wq
  chunked 23.39 vs 23.78). wq at m=32 sits ~2 us above a pure TMA stream with its ring parameters: consumer chain + x +
  the cluster K-split epilogue, not the copy size. fl at m=32 (whole K per CTA, x chunks in smem) avoids both.
- **r8 RI (src/r8.cu OB bit 5: VE records inline after each warp's units; scratch/make_r8ri.py)**: exact (candcheck 0,
  nearcheck unpooler m=1..33 pass; sub_v92c.py = v91 + RI + chunked unpooler m=32, 9/9). **ri1 (H200, d2f3be352e1e44e9)**:
  unpooler m=1 RI (32,41) 7.49 vs (16,9) 7.58 (noise), m=8 (16,9) 7.62 best (RI 7.74); unpooler m=32 chunked wq 17.92 vs
  18.14 (-0.22, repeat of wg1). The slice's ~1 us over its 6.3 MB floor is not the escape-record read.
- r8 AC2 (OB bit 6: two accumulator chains; exact): H100 unpooler slice m=1 2.88 vs 2.88, m=8 2.98 vs 3.01 (t, all
  variants 2.88-3.01; RI at NW=32 m=8 3.42): neither the mma chain nor the record read explains r8's ~1 us over the
  6.3 MB stream floor. Kept as candidates (OB 73 / 105), no expectation.
- **m=128 agent (src/wqg_body.cu, scratch/agent_m128/: wqg_host.py, wqgtest.py, gen_probe.py -> probe_wqg.py)**: 128-row
  RS-wgmma CTAs (2 row blocks x 2 K phases, 4 consumer WGs at 112 regs + producer WG), K split S = 2/4/7 on cluster
  pairs, pair exchange 8 KB pieces (no cluster barrier), S > 2 through an FP32 staging buffer with per-piece counters +
  per-call epoch. Exact (probe rows at escape columns, off-bucket m=33..127). H100: loop 79% of tensor peak compute-only
  (wq 65%), unpooler loop 16.4 vs wq 17.7 us, but the epilogue costs 2.6 us (unpooler: phase sum 1.0, partner 1.0, store
  0.5) to 5.4-5.6 us (pooler / qkv: + staging round trips) vs wq ~0.5: full wqg qkv 18.30 / pooler 23.49 / unpooler 20.96
  vs wq 14.59 / 21.31 / 19.94, cuBLAS 18.75 / 24.90 / 24.13. H200 probe 19bd54fed0424941. Suggested next: split the 4
  WGs by token halves instead of K phases (no phase sum).
- wq for o m=128 (NT=128, KQ4 / KQ1, CL1/2) and o m=256 (NT=256, KQ1): exact (wqpp_g CHK); H200 sweep mix1.
- **probe_wqg (H200, 19bd54fed0424941; t = graph - gfix)**: wqg loses everywhere: qkv m=128 dg 13.44 / wq 13.66 / wqg
  15.81; pooler lt 18.43 / wq 19.39 / wqg 20.42; unpooler lt 17.47 / wq 18.21 / wqg 18.21 / mm 18.43. Ablation lines
  (agent to decode): unpooler 8.96 / 14.37 / 14.98 / 17.18, pooler 11.52 / 16.22 / 17.50 / 18.66, qkv 9.73 / 12.29 /
  13.73 / 13.92; TL loop end unpooler ~15.9, pooler ~15.4, qkv ~10.2: the m=128 memory path (14-17 us vs a ~11.3 us
  50 MB stream) binds on the H200, as it did for wq (probe35 memory-only 15.36).
- **mix1 (H200, a60cc7fab504488c, tuner us)**: o m=128 og 10.40 / lt 10.56 / wq(128,1,1,8,8,1,4,1) 11.81 (KQ1 13.0,
  CL2 17.2); o m=256 lt 12.45 / og 12.51 / wq NT=256 14.88+: wq is no answer for o. Unpooler slice r8 variants within
  noise (m=1 RI 7.39 / base 7.46 / AC2 7.55; m=8 AC2 7.62 / base 7.68). Today's sweeps say every existing kernel family
  sits at a local optimum; the structural bet is fl (lockstep TMA chunks, no warp skew, x in smem).
- **m=128 agent final (H200 decode of probe_wqg)**: ablations +10 compute-only, +5 memory-only, +7 W only, +13 x only
  (all keep the epilogue). qkv: compute 13.73 / mem 13.92 / W 12.29 / x 9.73; pooler: 18.66 / 17.50 / 16.22 / 11.52;
  unpooler: 17.18 / 14.98 / 14.37 / 8.96. Compute-only >= memory-only everywhere: on the H200 the m=128 RS-wgmma design
  is bound by the decode + wgmma loop (70-79% of tensor peak, ~13 us pooler / unpooler) + the K-split epilogue
  (2.6-5.4 us), not by memory. Token-split WGs (2 row blocks x 2 token halves) are worse (H100 unpooler 23.74 vs 20.90:
  the per-warp chain covers half the tensor work). **m=128 closed: cuBLAS / dg / wq stay.**
- **probe48 (H200, df115c5fd5e5445c; src/r8.cu -DR8_TL stamps; globaltimer resolution ~0.26 us)**: pure 6.3 MB LDG
  stream t 2.11 (end median 2.05); r8 m=1 (16,9) 2.59, RI 2.72, AC2 2.62; m=8 (16,9) 2.78, (32,9) 2.62, RI 2.59, AC2
  2.53. r8 data lands ~1.8 us (median), loop end ~2.05, CTA end ~2.3-2.56: r8 is only 0.4-0.7 us over the pure stream
  (the post-arrival decode / mma / barrier / reduce / store); the cross-run "1 us" was partly node offset.
- **v92c scored 1.5338 (job 6fd60a9988d048c8, CI 1.511-1.557)** = v91 + r8 RI/AC2 + chunked unpooler m=32: loads d1
  1.661, d16 1.596, d32 1.507, v1 2.037, v16 1.294, v32 1.237 (node: qkv m=256 17.23 vs 18.40 before, pooler m=32 14.56,
  unpooler m=32 14.46). Board best stays v82 1.5454.

## Session 18 (Oct 28 2026, from 05:45 UTC): fl verdict, x-traffic probe, SWE, v94 1.5477
- **fl on the H200 (v93 scored 1.5370, job 328dc933ce574d37; v93 = v92c + 23 fl candidates)**: fl loses everywhere
  (tuner us): qkv m=1 13.4 vs rd 13.1, m=8 14.5 vs 13.1; pooler m=1 18.0 vs 17.5, m=8 18.7 vs 17.4; o m=1 9.4-10.1 vs
  ~9.0. The lockstep TMA-chunk structure is no better than rd on the H200 either. fl closed (src/fl.cu kept).
- **x-traffic probe (scratch/xl2/: xr_kernels.cu, cfgs49.py, xr_local.py; H100 only so far)**: a 48 KB x 2 TMA W ring
  plus per-chunk x copies of a shared buffer (the activations of the chunk's k range) and consumer smem reads: 50 MB W
  16.2 us; + x at m=8 / 16 / 32 ratios +0.4 / +0.6 / +1.25 us; qkv-like 28 MB at m=1 +0.2-0.45, at m=8 (18.9 MB of x)
  +1.5 us; o-like 12.6 MB m=32 +0.3. Rotating the x order per CTA: no effect. **CTA pairs coupled through remote
  mbarrier arrives (cluster 2, empty barriers counting both CTAs) cost +50% even WITHOUT x** (W only 23.8 vs 16.2):
  per-chunk coupling of two streams is ruinous; that is why x multicast lost.
- Public scan (web, Oct 28): vLLM RFC #63626 = the same 12-bit format (sm8 + 4-bit exponent index + CSR exceptions);
  ZipServ (ASPLOS'26, TCA-TBE: 3-bit codes for 7 consecutive exponents + 16-bit fallbacks, ~11.3 bits, decode via
  bitmaps + popc) reports it may not beat cuBLAS on A100/H800: no format news.
- **SWE (rd code bit 37, OPT 8388608; src/rd.cu, backup src/rd_pre_swe.cu)**: VE corrections by one extra side warp
  (records of all warps at t = 0, x staged in smem, lane t walks the records: no atomics), main warps without any
  escape code. Exact (candcheck 0). Lesson: **shared-memory float atomics (atomicAdd or red.shared.add.f32) in the side
  warp cost +21 us at m=16** (576 adds per CTA) - serialize per token instead. H200 (v94 job 820105f938244be4): SWE
  wins only qkv m=1 (117|V|SWE 12.9 vs 13.0, picked); +0.4-1 us at m=1/8 elsewhere, cliffs at unpooler m=8/16 (the
  extra warp lowers the register cap of the occupancy-mode builds to 60 and adds a 17th warp per CTA).
- **v94 scored 1.5477 (820105f938244be4)** = v92c + SWE: new board best (v82 1.5454). d1 1.686 (qkv m=1 8.89 vs 9.33:
  mostly node), router m=8 4.14 (vs 4.53).
- **v95 (scratch/v95_cands.txt, make_v95_cands.py)**: v94 minus the losing SWE variants + x-traffic variants at m=8/16
  (WR 2/4 strips per CTA, cluster-2 K splits): x per call at m=16 was 64 MB (pooler, WR 1), 64 MB (unpooler), 16.8 MB
  (o) vs 50 / 50 / 12.6 MB of weights. Validated 9/9, candcheck 0, nearcheck 0; scored run 77b3571941c8445a.
- **Router robustness (v97 / v98)**: the judge's own router weights sometimes skip every rq kernel: (a) exact zeros in
  hi (zck had no hi zero code) -> zck OPT 8192 = hi zero code (ZC=2 decode; pack_z13 hi_zero_code); (b) lo exponent
  range of 16 E-values + the zero code -> split_nz (scratch/agent_router2/make_rq.py): an exact alternative hi / lo pair
  with no zeros (lo == 0: hi' = next bf16 toward zero, lo' = ulp; w == 0: (s, -s)), both 13-bit windows keep 16 values;
  rqz1 HZC bit 2 = lo without zero code. Window failures over 60 seeds: 13 -> 1. v98's judge weights still skipped all
  rq (wider range), but rq beats its fallbacks (rrt / rtc2 / rqf) by only ~0.1 us there. v97 1.5521, **v98 1.5585**.
- **probe49 (H200, ecb2b6ac8222460d; scratch/xl2)**: 50 MB W stream 11.7-11.8 (6 KB x 12 copies ~= 48 KB x 2); + x at m=8 /
  16 / 32 ratios +0.4 / +0.6 / +1.45 (smem reads of x: +0.75 of it); K-split pairs (32 MB x) +1.05; qkv-like m=8 x (18.9
  MB) +2.0 (!); o-like m=32 +0.2. pooler at m = 1 / 8 / 16 already sits within ~0.3 us of its W + x floor.
- **SWQ (wq DPX + 5120, tuple field 11 == 2; src/wq_body.cu, scratch/make_swq.py, plan_swq)**: escape corrections by a side
  warp at m=32. NOTE src/wq.cu is GENERATED: src/wq_body.cu with '// @@WGRS@@' replaced by src/wgrs.inc (a stale wq.cu
  ran the old kernel with SWQ plans -> hang). Exact for CL <= 2 (candcheck), but CL=3 (qkv) shows a nondeterministic
  corruption of row pairs in one row block per call (race in the CL=3 epilogue path); H100 timings no better. Shelved,
  not shipped (backup src/wq_body_pre_swq.cu; production src/wq_body.cu + wq.cu reverted to pre-SWQ; the SWQ version is src/wq_body_swq.cu).
- the m=128 / 256 loads (v16 1.29, v32 1.24 vs physical floors ~2.1 / 1.7) are the only lever big enough. Agent m128b:
  unpooler m=128 compressed GEMM below cuBLAS (128-row tiles x K/2 cluster pairs, fast epilogue, loop efficiency).
- **v100 (d6f9ca37232b4c5a) 1.5456**: qkv m=32 wq CL4 with KQ 2 / 3 (2 CTAs per SM, 144 CTAs in one wave, 72 regs) is
  2.2-2.6 us SLOWER than CL3 KQ4 (108 CTAs): 16.4-16.8 vs 14.2 tuner. Fewer K-phase warpgroups per CTA cost more than
  24 idle SMs. Closed. (o m=128: og is already the no-split full-K design; x through L2 (32 MB) bounds a compressed
  variant to ~-0.4 us: not pursued.)
- **probe50 (H200, b7e4cf12024c40f8) cluster placement**: identical to the H100 map: cluster 2 places 128/132 CTAs at
  1/SM; cluster 4 and 8 hold <= 120 CTAs (128 -> 8 late); cluster 3 x 108 fine; cluster 7 x 126 -> 21 late.
- **Agent m128b wqx (src/wqx_body.cu, scratch/agent_m128b/; H200 probe ee11e5861f6c4b99)**: unpooler m=128, 128-row tiles
  x K/2 cluster pairs, 2 consumer WGs x 64 rows over all k-blocks (no phase sum), double-buffered A, token-half owner
  exchange: (6,7) 16.61 / (7,6) 16.70 vs lt 17.73, mm 17.86 (t): **first m=128 win, -1.1 us**, exact. Diagnostics (7,6):
  x-only 7.84, W-only 14.02 (!! vs ~11.5 pure 50 MB stream), compute-only 14.78 (loop end 13.06 = ~70% tensor),
  memory-only 14.98, no reduction 15.62 (epilogue ~1.1 us; loop end -> CTA end ~1.5 us in the timeline). Next: W path.

## Session 19 (Oct 28 2026, from 11:50 UTC): four agents on the big levers, wqx plumbing, L2 egress
- v98 per-shape gap budget (judge us vs 12-bit stream floors, judge ~ probe t + 1.15): m=1/8 at the floor (+0-0.7 per
  shape); m=16 +0.3-1.7; m=32 qkv +2.2-2.9, pooler +1.6-2.3, unpooler +1.35-2, o +0.9-1.7, router ~+2; m=128 (mostly lt /
  dg / og): qkv 13.98 (floor ~8.5-9), o 6.66 (~5), pooler 20.0 / unpooler 18.5 (~13), router 6.07 (~3); m=256 (all lt):
  qkv 17.36 (compute floor ~10), o 8.94 (~5.5), pooler 24.62 / unpooler 23.78 (compute ~17.4 at 989 TFLOP/s), router 8.41.
  Value of 1 us: d1 0.47%, v1 0.49%, d16 0.36%, d32 0.33%, v16 0.26%, v32 0.20% of total score.
- Agents (all report by SendMessage; H200 probes run by me with okc check): m128b (wqx unpooler m=128, probe #2 =
  CH2 + ST + LF main line, midnight), router4 (router m=128/256, src/rtz.cu), m256 (new: m=256 GEMMs from wqx,
  src/wqy*.cu, scratch/agent_m256/), m32 (new: m=32 then m=16 shapes to the stream floor, scratch/agent_m32/).
- **wqx plumbing**: scratch/make_wqx.py (GEN layer over make_r8ri.py: kernel snapshot src/wqx_body.cu -> src/wqxs.cu
  (env WQX_SRC), host wqg_starts / wqg_stream / plan_wqx, _run + prepare branches); make_from_cands.py emits WQX_LIST.
  sub_v101.py (v98 + 4 wqx unpooler m=128 cands, scratch/make_v101_cands.py): 9/9, candcheck exact, nearcheck m=33 /
  100 / 128 pass (local prepare 118 s with a cold compile).
- **L2 egress (H100, scratch/l2bw/l2bw.py, 132 CTAs)**: distinct data (16 MB) ~7.1-7.4 TB/s for LDG, TMA bulk and
  cp.async alike; a small buffer many SMs read concurrently (1-4 MB, like x): LDG 15-16.4 TB/s (512 thr x 8 x 16 B in
  flight), single-issuer TMA ~7-7.6 TB/s for any copy size, multi-warp TMA 13-16.6 TB/s only at 1 MB, cp.async 16 B
  5-6.6 TB/s. (m128b: multi-issuer x TMA "XM" was slower in wqx on H100: x-only 10.94 vs 9.12.)
- Identical code returns the cached result.

## Session 20 (Oct 29 2026, from 00:20 UTC): night probes, v102, hardware compression
- probes submitted by hand 00:24-01:00 (scratch/runs29/*.txt, waiter scratch/waitjob29.sh). Agents resumed via
  SendMessage.
- **m128b probe #2 (f98c0f3087134ad9, t)**: wqx CH2+ST+LF (4,3) 16.54 / (3,3) 16.77 / STAG 16.83 / CH1 (5,8) 16.86 vs lt
  17.50 / mm 17.92 (-0.96). Diag: x-only 9.02, NOWAIT 12.22, compute-only 13.50 (loop end 11.52), W-only 13.92, memory-only
  14.85. ARR: W chunks every ~745 ns per SM (~4.2 TB/s of W) + x ~44 GB/s per SM: memory-paced loop.
- **router4 probe (343e8df89f75485a)**: rtz m=128 4.48 vs rtc2 4.93; m=256 6.75 vs rtwp 6.94 / rtw 6.98; tile-fastest +
  plain launch wins on the H200 too (cluster-attribute launch halves shared-data ingest: cp.async SH8 1.54 vs 2.30 us).
- **m256 probe (a705163fe2064ea3)**: wqy unpooler m=256 26.14 vs lt 22.56 (compute-only 23.33, memory-only 20.16);
  o m=256 wqy 10.43 vs lt 7.39. **H200 SM clock under load 1.62-1.75 GHz** (peak ~890 TFLOP/s at 1.65): lt is ~85% of
  that on pooler/unpooler m=256 -> little left there; m256 agent pivots to qkv m=128/256 + o m=256.
- **m32 probe #1 (eff3f94f461b4228)**: xq (big TMA chunks, x resident, VE pass) loses everywhere: pooler m=32 15.39 vs wq
  13.34, unpooler 14.59 vs 13.12, qkv 11.71 vs 9.02, o 5.89 vs ol 4.70; m=16 rd wins.
- **Hardware inline compression (scratch/hwcomp/hwcomp.py, H100)**: cuMemCreate COMP_GENERIC is granted; zeros read 2x
  faster (5.37 vs 2.67 TB/s logical) but BF16 weights, the sign/exponent byte plane and random bytes get nothing. Dead end.
- **v102** = v98 + wqx unpooler m=128 + rtz router m=128/256 (validated 9/9, candcheck 0, nearcheck 0): scored cff150f41c304478.
- **m32 agent verdict (scratch/agent_m32/NOTES.md)**: no win at m=32 / m=16 / o m=128. xq (new wgmma kernel, src/m32_body.cu)
  loses or ties (even with escapes + epilogue removed only ~0.3 us ahead of wq); x traffic is cheap with big TMA boxes
  (dropping x saves 0.1-0.3 us at m=32); rd WR=2/4 at m=32 worse than WR=1 (2-3 us behind wq); og o m=128 is per-SM-ingress
  bound (128 KB W + 256 KB x per SM), plain launch +-0.1 us, compressed W <= 0.3-0.4 us, K/2 pairs and x multicast lose.
- v102s (= v102 + rts router m=8/16/32, router4) scored 1.5498: rts picked only at m=32; 3 of 8 rqzc router candidates
  FAILED on the judge's weights (13-bit window misfit) -> robustness sweep over weight seeds assigned to the m32 agent.
- m256 agent: compressed split-K for qkv m=128 is reduction-bound: DSMEM ~16 B/clk/SM for any method (64 KB pair exchange
  ~4.1-4.4k clk), L2 split-K reduce ~4.6 us (sync 2.4 us of it); qkv m=128 est. 13.4 vs dg 12.83; m=256 near the 1.65 GHz
  limit -> reassigned to router m=128/256 (copy of rtz).
- Idea sent to m128b: "early/late pieces" for unpooler m=128 (64-row tiles, two K-half groups, each CTA does an early piece
  of one tile (partial published mid-kernel) and a late piece of another (adds the partner's early partial at the end):
  no cluster, no DSMEM, no tail sync, plain launch; same W / x per CTA as wqx).
- **m32 robustness sweep (scratch/agent_m32/robust.py, robust_v102.log/.json; 12 weight seeds)**: every non-router candidate
  survives bitwise on all seeds (escape-record margins >= 1.6x); only non-zero-free router variants (rqzc zero-code OPTs,
  rqz1 (16,1), rrz) fail on 3/12 seeds; the judge's fragile pick (router m=16 rqzc 136) has tied fallbacks (rrt).
- **router4 small-m (rts / rqz)**: red.add designs lose to zck clusters at m=8/16: with all loads issued at t=0 any
  store -> fence -> flag chain waits for the ~7 MB load queue to drain (store acks queue behind data), so zero-and-publish
  costs ~1-1.3 us; only rts at m=32 wins (tuner 8.03 vs 8.7). Separate zeroing kernel node +1.3 us (PDL -0.3 at best).
- **probe_r (m256 agent, rtzy = rtz + zeroing CTAs 512 / staged issue 1024; a117ee4361c14fec)**: m=128 baselines win (4.32
  vs 4.51-4.70); m=256 641 / (2,8,6,..,1152) 6.18 vs 6.34-6.40 (-0.2 us). Per-SM ingest ceiling ~88-107 GB/s (H200, rtz).
- **CORRECTION: the "early/late pieces" idea does not save x for unpooler / pooler m=128.** A CTA's two pieces (different
  row tiles) need the SAME K-half x k-blocks at different times, so x is either re-loaded (1 MB per CTA instead of 512 KB)
  or must stay resident (512 KB: does not fit). Only o m=128 fits (x K-half = 128 KB resident; per-SM ingest 384 -> ~256 KB,
  est. ~-1 us); o m=256 (256 KB K-half) does not. Not built.
- agents stopped, I work directly (subagents only as sidekicks).
- probe_m128b3 (XPF, src snapshot scratch/agent_m128b/wqx_body_probe3.cu, gen_probe3.py; wqx_run has stg/sync args):
  local fast run all exact; H100 shows x chunk 0 at 1.02 us with XPF vs 3.58 without; H200 job e941e8602c9046f6.
- **oel (src/oel.cu, scratch/oel/: o m=128 "early/late": CTA pairs split K, x half resident, early tile's partial to the
  partner)**: exact (cluster DSMEM variant and a global-memory GX variant with a publisher warp; graph replays bitwise
  stable). H200 probe 929f7b16ae274ed0 (t): og 5.38, oel plain no-exchange diag 5.47 (!), lt 5.79, oel cluster 8.58
  (cluster launch: early tile done at 4.86 us). => og is NOT per-SM-ingress bound on the H200 (35% less ingress, no
  exchange: no gain); it is paced by the 16.8 MB dense W stream (~3.7 us) + ~1.3 us start / tail. Cluster launches slow x
  ingest; a global flag publish under an in-flight load queue lands ~4 us late (H100). Shelved. Only compressed W
  (12.6 MB, ~-0.9 us) could help o m=128, and wq (KQ4, NT=128) lost to og by 1.4 us (mix1).
- probe_m128b4 (W ring depth): (5,2) with only 2 x slots 17.66 vs (4,3) XPF 16.42 (x starves); W-only 14.1 for both ring
  depths -> W ring depth is not the wqx limiter. probe49r8 (r8 x loads first, OB bit 7): no effect (+-0.1 us).
- **Mixed 11/12-bit per-chunk format (idea, not built)**: per chunk of 8 (16) weights, 11-bit if all exp>>1 values fit
  the 4-value window [A..D], else 12-bit (+1 flag bit / chunk; no new per-element escapes). Real weights: chunk fit
  8: pooler/qkv 0.897, o 0.904, unpooler 0.818 -> 11.22-11.31 bits (-6 to -6.7% vs 12.03); 16: 0.80-0.82 / unpooler 0.67.
  Not pursued: 3-bit codes do not byte-align (spreading to the 0x87 byte layout costs ~3-4x the 12-bit decode), and a
  variable code stream needs per-lane offsets (popc of flags) or a dependent load in latency-bound rd; est. +1.2-1.5%
  overall if the decode were free, 2-3 days in rd.
- **v103 1.5565 (8cd0e653e3c14a93) / v103b (same code) 1.5681 (5a53e993ae364963).** v103b loads: d1 1.673, d16 1.600,
  d32 1.529, v1 2.145, v16 1.346, v32 1.258.
- **qb3 qkv balance (sidekick; src/m32qb3.cu, scratch/agent_m32/probe_qb.py; H200 f59e8171457f4356)**: 132 CTAs = main
  strip + 1/11 of an extra strip, a helper warp streams the extra units and publishes the piece, a combiner per extra
  strip; exact everywhere (graph replays too). H200 t: m=1 rd 7.78 vs qb3 best 8.03 (+0.26; no-combine diag 7.78 =
  tie), m=8 rd 7.84 vs 8.51 (+0.67). The doubled-SM penalty is not what limits rd qkv m=1 on the H200. Closed.

## Session 21 (Oct 29 2026, from 05:45 UTC): F11 on the H200, m=32 rings, small-m checks
- **sweep f11h (H200 2016ae103c4d4848, tuner us)**: F11 with escapes left wrong (F11A = 1, diagnostic) vs 12-bit picks:
  pooler m=1 16.2 vs 17.2, m=8 16.2 vs 17.3, m=16 16.5 vs 17.5 (-1.0 us each); qkv m=1/8 13.1-13.2 vs 12.7 (F11 slower
  for qkv even without escapes); o m=1/8 8.4-8.5 vs 8.6. 12-bit escape cost (code bit 27 off) ~0.3 us per shape.
  Exact F11 (xor planes) 17.1 / 17.6 / 19.9 = no gain. m=32 rings: unpooler (1,12,12) 18.11-18.2 vs pick 18.6, pooler
  (2,12,20) 18.66 vs (2,12,12) 18.8, qkv (3,16,16) ~ (3,16,12) 14.1-14.2.
- **sweep f11r (H200 029171e9caa04605)**: F11R (record block inline after unit 0; host layout scratch/make_f11r.py,
  exact) is WORSE: pooler m=1 17.7 vs F11 17.1 vs 12-bit 17.2; ablations F11R wait + counts only 16.9, + plane reads
  17.1, no records 16.3: receiving the records costs ~0.6 us, the scatter ~0.6. The 1.35% escapes of any 11-bit fixed
  code cannot be handled cheaply in rd: format closed again (upper bound was -1.0..-1.1 us per 50 MB shape at m<=16).
- Local only: rd ST=2/4 for o m=16/32 and qkv m=1/8/16 slower or equal (mix2, H100); smem carveout after a flush
  kernel has no launch cost (scratch/launch/carve.py); rd VE builds use 64 regs / no spills (scratch/regs2/ptxv.py), so
  VE's ~0.3 us is not register pressure.
- v104 = v103 + the m=32 ring configs (scratch/make_v104_cands.py), validated 9/9, candcheck 0, nearcheck 0.
- **v105 1.5400 (d2ed45083f664a06), v106 1.5502 (23b84124b6e44e3e)**: same small-m level as v103b (d1 1.69-1.70, v1
  2.08-2.15, d16 1.60-1.64) but v16 / v32 1.28-1.29 / 1.22-1.23 vs v103b's 1.346 / 1.258 with unchanged m=128/256 code:
  v103b was a lucky run (+1%); true level ~1.55. Tuner flips cost real time (v105: pooler m=128 picked wq at 24.35 vs
  lt 24.54 in-prepare -> judge 21.09 vs lt ~19.7-20.2); v106 prunes losers by judge evidence (scratch/route_judge.py:
  mean SGLang / ours per picked route over all saved runs).
- **sweep wr1 (H200 aad46ad217a4425f)**: one CTA per SM with WR = 2 / 4 strips and ST = 2 / 4: qkv m=1/8 worse (fewer
  SMs streaming), pooler m=1/8 +0.3, m=16 MT=2 ST=4 spills (28-35 us); **o m=16 (2,4,4,1, V | W4 | 97) 8.99 vs 9.31**
  (in v105 / v106).
- **sweep rdab (H200 95035b563d7643b5)**: rd ablations (bits 24-27): bare load pattern (all off) vs full: pooler m=1
  16.7 vs 17.1, qkv m=1 12.1 vs 12.7, o m=1 8.1 vs 8.7, pooler m=16 16.6 vs 17.5, unpooler m=16 16.8 vs 17.6, qkv m=8
  12.2 vs 12.8 (tuner us, t ~ -5.1): rd's LDG pattern is only ~0.35 us slower than the best pure TMA stream (50 MB
  11.2-11.3 t); decode + mma + x + escapes add 0.4-0.9 us.
- F11D (deferred escape correction, host = scratch/make_f11d.py): exact, but H100 pooler m=1 22.9 vs 12-bit 21.9 /
  F11 NR 20.6, m=8 36.7, m=16 70 (serial per-lane x gathers). wq at m=16 (NT=16, sweep wq16, H100): 0.6-1 us slower
  than rd everywhere. rd x L2 prefetch (code bit 20): neutral on H100.
- **GX (src/wqx_gx.cu from scratch/gx/make_gx_src.py; host scratch/make_wqxg.py; harness scratch/gx/gxtest.py)**: wqx with
  K split S >= 3 on plain-launched CTAs and a global reduce-scatter epilogue (st.global.cg partials, bar + st.release
  flag per warpgroup with the call epoch, acquire polls, ld.global.cg adds, one BF16 rounding). Exact (candcheck 0;
  pooler S=4, qkv S=6/7). H100: pooler S=4 29.3 = lt 29.3 (LL design 29.8-30.3), qkv S=7 24.3 / S=6 23.5 vs dg 21.5.
  TL: send -> partner flags acquired 2.8 us (pooler) / 4.1 us (qkv S=7) after the loop end vs 0.5 us for the S=2
  DSMEM pair exchange: 6-7 MB of FP32 partials pushed through L2 at once by every CTA = the m=128 split-K wall.

## Session 22 (Oct 29 2026, from ~08:40 UTC): variable-length exponent format (VL) -> closed by the INT pipe
- Entropy (Gaussian std 1/sqrt(K), our generator): exponent 2.544 bits, half exponent (e7..e1, our coded field)
  1.626 bits/weight (o 1.71) vs the 3 bits the 12-bit format spends; 4-tuple entropy 6.50 bits.
- **VL format (scratch/vl/vlenc.py, lossless round trip verified)**: low byte + sign raw (fixed planes, 1152 B / unit,
  register-direct as rd), half exponents coded per 4-tuple (one A-fragment quarter) with a package-merge
  length-limited prefix code (max 13 bits, 1600 common tuples, h - 48 in the table nibbles; rare tuples = escape
  codeword + 4 x 7 raw bits, 0.03% of tuples). Stored size incl. lane padding (per-warp E region, lanes interleaved
  by word): pooler / qkv 10.95 bits/weight (-8.7% vs 12), o 11.38. Code alone 10.68.
- **rv kernel (src/rv.cu, scratch/vl/rvtest.py)**: rd-like skeleton, FMT 0 = VL (8192-entry table + E region per CTA
  by one bulk copy, per-lane bit window, 1 LDS table lookup per 4 weights), FMT 1 = 12-bit d9 (no escapes). H100,
  pooler m=1: VL never beats d9 (best +1.1 us; spills at 64 regs; +2..+7 us elsewhere). ncu: VL executes 7.03M warp
  instructions vs 3.11M (2.26x), 0.42 issue/scheduler, not memory-bound (1.9 TB/s).
- **Root cause: Hopper's INT32 pipe is half rate (16 lanes/clk per scheduler).** The decode is all integer/logic ops
  (SHF, LOP3, IADD, PRMT); at H200 rates (~15 weights/clk/SM at 4.5 TB/s) the budget is ~4.3 int ops per weight at
  100% of the pipe; d9 uses ~1.1, a table-driven variable-length decode needs ~4.5-5. Any entropy format at m <= 16
  must decode in ~2 int ops/weight: VL closed (with F11's escapes, the format path is closed for good).
- wq m=32 timeline (local H100, our weights): the same 6 CTAs (65, 77, 79, 81, 83, 85 = of clusters 32, 38-42) straggle
  as on the judge's H200 with the judge's weights -> structural (placement / layout), not escapes.
- **wq m=32 consumer bound, root cause (probe wqw3, H200 bb92bdda8e114343; WATCH, pooler CL 2 12/12)**: CTA end / last W
  ready: full 15.30 / 14.05, no escape patch 15.14 / 13.92, no decode 14.91 / 13.70, no x 14.88 / 13.66, **no wgmma
  12.93 / 11.84**, W-only 12.58 / 11.52 (unpooler: full 15.10, no wgmma 12.80, W-only 12.38). DP 2 worse (15.81), MP tie.
  Each K-phase warpgroup starts a k-block only every ~1390 clk: its serial chain (W poll, LDS, decode, escapes, x poll,
  4 RS m64n32k16 wgmma that queue behind the other 3 phases' groups on the tensor pipe, wait_group 0) is longer than
  the W stream's ~168 ns per k-block per CTA.
- Local H100 consumer-only breakdown (abl 8 = no W memory; tuner us incl. ~5 fixed): 16.1; + no wgmma 12.8, no decode
  15.2, no x 14.6, no escapes 15.2, bare handshake skeleton (abl 301) 10.1 -> consumer ~11 us = skeleton ~5 + wgmma 3.3
  + x 1.5 + decode 0.9 + escapes 0.9 (H200 clock ~15% lower: ~12.8 > the 11.5 us W stream).
- **MMS (wq DPX + 40960, tuple field 15): mma.sync m16n8k16 per warp + ldmatrix B from the swizzled x tile** (exact,
  candcheck 0): consumer-only SLOWER than the RS wgmma (pooler 17.6 vs 15.9, unpooler 16.8 vs 15.7, qkv 14.2 vs 13.9):
  Hopper's legacy mma path + ldmatrix cost more. Kept in src/wq_body.cu (off by default), not worth an H200 run.
- Chain variants (sweep wqc1/wqc2, all exact): consumer-only pooler base 16.7, DP 2 16.2, DP 3 18.0, LA 17.0, NB (4/8)
  16.4, LA+NB 16.5 -> no variant cuts the consumer work; a fix needs more warpgroups per SM (registers forbid 2
  CTAs/SM: <= 56 regs) or less work per k-block. m=32 parked.
- **Bug fixed (scratch/make_wqer.py)**: tuple field 6 was packed as (ch[6] // 20) << 25, but wq_run decodes PP / LA / NB
  from bits 29 / 30 / 31 (bit 28 = XPF): a PP / LA / NB tuple dispatched the wrong variant (or "no instantiation").
  Flags are now packed bit by bit (values < 160 unchanged, so earlier builds were unaffected).
- **ncu of wq pooler m=32 consumer-only (abl 8, H100; scratch/pp/ncu1.py runs one candidate of a built module)**:
  24.2k cycles (~14.2 us at H200 clocks > the 11.5 us W stream), issue 47%, ALU pipe 50%, tensor 21%, smem 23%;
  4.7M warp instructions = ~146 per warp per k-block (LOP3 25, IMAD 18, PRMT 16, SHF 12, VIADD 10, R2UR 9 (wgmma
  descriptor halves moved to uniform registers, 2 per HGMMA, the constant high word re-materialized each time), ISETP
  9, BRA 8, SYNCS 6, LDS 4, HGMMA 4). SASS fast path ~108: ring math ~24 (signed j % 16, j / 12 magic), descriptors 16,
  decode 36, escape check + 16-way predicated patch (66 instructions, ~14% of warp k-blocks). Stall samples: wait
  (fixed-latency chains) > barrier > selected/not_selected > warpgroup_arrive (each wgmma fence syncs the 4 warps of a
  phase, so one warp's escape patch delays all four) > math throttle.
- Unsigned ring arithmetic (src/wq_body.cu, kept: exact, harmless) and WS 8 / 12 / 16: consumer-only unchanged (16.3-
  16.4). Instruction count is not the limiter; escapes (abl 264: 15.2 vs 16.4) are the only cheap measurable piece.
  At the H200 stream rate the d9 decode alone needs ~60% of the half-rate INT pipe: m=32 needs a different consumer
  architecture (decoupled decode / more chains per SM without the register cliff), not tuning.
- **Kernel-parameter latency (scratch/plat/plat.py, H100, cold-L2 graph replays)**: trivial kernel 3.23 us, + one param
  read 3.26; 132 x 512 threads streaming 1 / 6 / 16 MB with the W base as a param vs a literal compiled into the code
  (unit count compile-time, params touched only after the loads issue): 4.26 / 5.60 / 9.12 vs 4.22 / 5.66 / 9.25.
  Params are effectively prefetched at launch; the ~1 us to first data is cold DRAM / TLB latency. Address baking: no.
- **Cloudflare "Unweight" (Cf-TR-2026.04, Hopper H100/H200, BF16 MLP weights)**: inference path = 16-value exponent
  palette (4-bit, i.e. our 12-bit format), branchless __byte_perm palette resolve, rows with non-palette exponents stored
  verbatim; Huffman only for distribution / offline decode; ~30% compression; states Hopper leaves "almost no free compute
  cycles or memory bandwidth to hide decompression work" (ZipGEMM-style fused decode loses on datacenter GPUs). Confirms
  12-bit as the practical fused-decode format.

### Session 23 (Oct 30): wqc3 H200 result (check 881c9053edd24beb)
m=32 consumer-chain variants all lose or tie on the H200 (t, tuner):
pooler base 18.4 | DP2 18.6 | KQ5 18.7 | LA 19.2 | WC 20.0-20.1 | NB 21.4
unpooler base 18.1 | DP2 18.3 (2nd-pass tie 18.14) | KQ5 18.4 | LA 18.9 | WC 19.6 | NB 21.2
qkv base 14.0 | LA 14.4 | DP2 14.6 | WC 15.9 | NB 16.2;  o: ol 9.8 still beats wq 10.0
WC (no W-producer handshake) is +1.6-1.9 us: the TMA producer is not the m=32 bottleneck on the H200.
m=32 consumer-chain line is CLOSED; v107 picks stand.

## Session 24 (Oct 30 23:00 - Oct 31 UTC): mq, a lean mma.sync kernel for m = 16 / 32 (H200 probe at 16:00)
- Board Oct 30: we are; #1 naklecha 1.6498. v107 was already scored (54b993c6164a4171, 1.548).
- Per-shape excess over the pure 12-bit stream (judge us, v103b): d1 6.3, v1 5.6, d16 7.9, d32 11.0; m = 128 / 256 loads are
  ~25% above realistic floors. m = 32 diagnosis (wqw3): removing wgmma alone drops wq pooler m=32 15.30 -> 12.93 us.
- **mqbench (scratch/mq/mqbench.py, compute-only, smem-resident data)**: mma.sync m16n8k16 + d9 decode, warp = 32 rows x 32
  tokens (RT 2, MT 4), 12-16 warps: 28.2 weights/clk/SM (MT 2: 42); wq's consumer ~10.8; the H200 stream needs ~14.
  64 rows per warp loses to register pressure.
- **mq kernel (scratch/mq/mq_v9.cu; test harness mqtest.py; host mqhost.py; integration add_mq.py)**: CTA = NRG x 32 rows
  over the whole K (S = 1) or a K rank of a cluster (S > 1); 1 producer warp (TMA: W bulk copy + x tiles per slot of Q
  k-blocks), C = NRG * P consumer warps (warp (g, ph): row group g, k-blocks kb = ph mod P), each copies its k-block into
  registers, releases the slot, decodes all 32 A registers, patches escapes (per-warp records in smem via one bulk copy,
  uniform switch on the register index), 32 mma.sync. Epilogue: K-phase partials through smem, coalesced 16 B stores;
  S > 1: st.async FP32 partials to the row owner. Exact (candcheck 0, nearcheck m 9..31).
- Bugs found: (1) harness lambdas freed captured tensors (graph pointers dangling -> illegal address in multi-config runs);
  (2) **parity aliasing**: consumers that skip ring slots (P / Q > 1) can wait on a slot whose PREVIOUS fill is still
  pending (TMA completions out of order) -> try_wait.parity passes 2 phases early -> launch failure. Fix (v9): one sub-ring
  per phase group (slot s -> group s % (P/Q), physical group * NSG + (s / (P/Q)) % NSG), every warp waits on every slot of
  its sub-ring in order. (3) a side warp that releases ring slots must wait for each slot's full barrier first.
- Escape handling cost (H100 unpooler m=32): in-loop patch per (st, strip) +1.1-1.4 us (scheduling barriers in the unrolled
  loop), side warp with global x gathers +0.6 (starved reads), side warp on the ring +1.4 (gates slot recycling),
  **decode-all + uniform switch patch ~0.4** (v8/v9).
- 16+ warps per CTA spill: Hopper splits the register file per SMSP (17 warps -> 5 on one SMSP -> 96 regs). Keep <= 16
  warps (128 regs) or <= 12 (170).
- H100 tuner (in-process, clean): mq wins pooler m=32 (23.1 vs wq 24.0), unpooler m=32 (23.3 vs 23.5), pooler m=16
  (22.5 vs rd 22.7); loses o m=16/32 (+0.7 / +0.4), unpooler m=16 (+0.4), qkv (cluster S=3: epilogue ~2 us, GPC
  imbalance of cluster placement). On the H100 everything is memory-bound; mq's consumer headroom (~2x) should matter
  on the H200 where wq is consumer-bound.
- H200 probe ready: scratch/mq/probe_mq1.py (v107 + 15 mq candidates + [mqtl] timelines), validated 9/9 + candcheck 0 +
  nearcheck 0.
- **mq v10 epilogue** (swizzled [token][row] FP32 tiles, LDS.128 phase sums, direct 8 B stores; 2 barriers): -0.2 us on
  every shape (H100 unpooler m=32 17.54 -> 17.30, pooler 17.25 -> 17.04, o m=32 5.66 -> 5.46). Clock64 stamps (v9e):
  the old epilogue was ~1400 cycles after the last warp (serial P-length LDS/FADD chains ~900 + staged store ~450).
- **mq v11: Q > P** (a slot of Q k-blocks, each warp takes Q / P of them, every warp uses every slot: deeper x in flight).
  H100 prefers small slots (Q = 2); the H200 stream probe (probe47) preferred 48 KB copies -> both in the H200 probe.
- **Robust 13-bit router packing (scratch/mq/fix_z13.py)**: _z13_planes / _rq_fields raised on any value below the
  16-entry exponent window, so EVERY rqz1/rqzc candidate was skipped on the judge (KeyError "failed" in the H200 log).
  Now the rare out-of-window values (0-2 per matrix, tiny lo / tiny hi) are clamped to the smallest in-window magnitude
  (|change| < 2^-34 abs, far below the hi + lo split error). H100 seeds 2/3/5: all 13-bit candidates run, exact
  (candcheck 2.3-2.9e-6 = the split's own error) and win: m=1 7.9 vs rqf 8.2, m=8 8.2-8.3 vs rrt 8.7-8.9, m=16 8.5 vs
  8.8, m=32 9.2 vs rtc2 9.9 (tuner us) -> est. +0.7% on the board if the H200 agrees.
- **mq at m = 1 / 8 (MT = 1)**: H100 tuner ties rd on pooler (21.7 vs 21.5), loses o (10.0 vs 9.6).
- **mq18 (v12 MINI: 128 CTAs x 18 rows for qkv = strip + 2-row mini in virtual rows 0 / 8)**: exact after padding the W
  part of a slot to 1024 B (x tiles must stay 1024 B aligned for the 128B swizzle - a misaligned TMA tile silently
  scrambles x). x-ingress bound: 18-row CTAs re-read x 128 x (64 MB at m=32 vs 28 MB of W); with Q = 2 sub-rings only
  ~32 KB of x is in flight per SM (Little's law ~30 GB/s/SM). Best (Q = P = 8, NS 3): m=32 11.97 (~ wq), m=16 11.17,
  m=8 10.69, m=1 10.40 vs rd ~10.0-10.9: shelved.
- H200 probe for 16:00 UTC: scratch/mq/probe_mq5.py = v107 + robust z13 + mq v11 candidates (m = 1/8 pooler,
  16/32 pooler/unpooler/o (small + big slots), 16/32 qkv S=3) + [mqtl] timelines; validated 9/9, candcheck 0,
  nearcheck 0 (also with every pooler/unpooler/o bucket forced to mq, m = 1..32).

## Session 25 (Oct 31 2026, 03:30 UTC -): first-principles gap budget, mq v13 cluster fix, dg-RS
- **Where the 5.2% to #1 could be (judge us vs pure-stream / compute floors, v103b)**: small m: overhead over the 12-bit
  pure stream (t = 1.45 + bytes / 4.78 TB/s, judge = t + 1.15): d1 +2.0, v1 +1.1, d16 +3.4, d32 +6.5 (qkv m=32 +2.0,
  unpooler +1.4, pooler +1.3, o +0.9, router +1.0). Removing all of it = +4.8% geomean: the largest pool, mostly m=16/32.
  m=128 load +20 us over memory floors, m=256 +8 us over 85% of tensor peak (qkv, o, router).
- **Closed again (analysis, not built)**: block-adaptive 2/3-bit exponent codes (8-weight blocks, fixed-size units with
  an extension area): best fixed window gives 11.23-11.4 bits (-5..-6.5%), but the narrow window must be the upper
  half of the wide one for a branch-free decode (pooler/qkv narrow coverage 96.6% -> ~11.56 bits, -3.6%) or the decode
  needs a per-block select (~+1-1.6 int ops/weight on the half-rate INT pipe). Not worth it. m=128 pooler: every
  tiling hits either the 31-cluster co-residency limit (cluster-4 x 32 tiles), L2 egress ~15-16 TB/s (64-row tiles,
  S <= 2), or an L2 split-K reduction (2.5-3 us); no build.
- **mq v13 (scratch/mq/mq_v13.cu): cluster barriers split.** v12 did barrier.cluster.arrive.release + wait at kernel
  start (before the producer's first copy) and at exit; release = GPU-scope MEMBAR. v13: relaxed arrive at start (the
  inits are published by fence.mbarrier_init.release.cluster), wait only right before the DSMEM sends, no exit sync
  (every rank waits for its own incoming bytes; the receive area is a dedicated region). H100 qkv m=32 S=3 13.31 ->
  12.29 us, m=16 S=3 12.26 -> 11.81 (exact). In-process tuner (H100): qkv m=32 mq S=3 17.4-17.7 vs wq 16.9-18.0, m=16
  16.9 vs rd 15.8-16.0. Epilogue still ~1.3-1.5 us after the cluster's last loop end (S=1: 0.5).
  H200 probe rebuilt with v13: **scratch/mq/probe_mq8.py** (= probe_mq7 with mq v13), validated 9/9, candcheck 0,
  nearcheck 0.
- **dg (qkv m=128 pick) is SS-path bound**: SS m64n80k16 needs A 2 KB + B 2.5 KB through the ~64 B/clk wgmma operand
  path = 70 clk vs 40 clk of tensor work (57%); 32 k-blocks x 2 WGs x 4 -> ~10.5 us loop = the H200 t 12.97 minus
  start/epilogue. RS (A = x fragments by ldmatrix.x4 from the 128B-swizzled tile, B = W descriptor) only puts B on that
  path -> ~6 us of tensor work; then the BF16 W stream (37.7 MB, ~8.8 us) binds: est. ~10.8 t (-2.2 us). Prototype
  scratch/dgrs/dg_rs.cu (+ dgrstest.py, MODE bit 0 = RS, bit 1 = compute-only).
- **dg-RS H100 verdict (scratch/dgrs, exact)**: qkv m=128 (NC 80, CL 4) full SS 15.94-16.27 vs RS 15.98-16.35 (H100
  memory-bound), compute-only SS 11.17-11.55 vs RS 10.35-10.75 (-0.8). Pooler (NC 64, CL 2) / unpooler (NC 64, CL 1)
  m=128: RS compute-only SLOWER (16.7 vs 15.5-15.7). Double-buffered A fragments (lambda per half-iteration) much
  worse (14.6-24 us). The 64 B/clk "operand path" model does not explain these 2-WG kernels; total smem traffic is
  the same for SS and RS. Only the qkv m=128 RS candidate goes to the H200 (dg 1107 in probe_mq9/10, v108b/c).
- **mq v14 (scratch/mq/mq_v14.cu): S > 1 epilogue without the staging pass.** clock64 phases of the v13 S=3 epilogue
  (qkv m=32): red+bar ~1050 clk, phase sums -> FIN ~960 (FIN stores 8-way bank conflicts), cl_wait 84, sends 370,
  rcv wait 310, sums 320, stores 220: ~3600 clk vs ~850 for S=1. v14: swizzled [tok][row] tiles as for S=1, LDS.128
  phase sums of 4-row x 1-token chunks sent straight to the owning rank ([src][tok][row] receive slots, st.async;
  own rows by STS), owner sums S float4 -> 8 B BF16 stores. H100: qkv m=32 S=3 12.00 -> 11.23 us, m=16 11.39 -> 10.88
  (epilogue after the cluster's last loop end 1.50 -> 0.90 / 1.18 -> 0.67), exact. Now ahead of wq at m=32 locally.
  Probe: scratch/mq/probe_mq10.py (= probe_mq9 with v14); scored candidate: sub_v108c.py (= v108b with v14).
- **wgmma throughput micro-benchmark (scratch/wgbench, H100, smem-resident tiles, back-to-back groups of 4 with
  commit + wait_group 1)**: SS and RS m64nNk16 both run at N/2 clk per instruction (= 100% of tensor peak) for N = 64,
  72, 80, 96, 128, 256 with 1, 2 or 3 warpgroups. **The "~64 B/clk SS operand path" model in the router notes is
  wrong** (SS m64n64 reads 128 B/clk at full rate). What limits the m=128 kernels is total smem traffic (operand
  reads + TMA writes + LDS, ~128 B/clk) and per-warpgroup chains: e.g. dg qkv m=128 (N 80, 2 WGs, BF16 SS) moves
  ~62 KB of smem per 320-clk stage = 194 B/clk -> <= 66% (the measured ~58-65%); RS only moves the A reads to the
  LDS path (same total). A 12-bit RS tile (A = decoded W via 1.5 B/weight LDS, B = x, R = 128, T = 128) needs
  ~143 B/clk -> <= 90%. Short K-splits (qkv S = 6-7, ~18-21 k-blocks per CTA) still pay ~2 us start + fill/drain
  (GX qkv S=7 loop ~9.4 us on the H200 = 59%), so a cluster-6 wqx for qkv m=128 is estimated at only ~-0.5 us: not built.
- **sweep2 (scratch/mq/sweep2.py, cands/sweep2.py)**: 24 mq v14 instantiations (P / Q / NS variants) at m = 16 / 32 for
  pooler / unpooler / o / qkv (other shapes: first v107 candidate only); validated 9/9, candcheck 0, nearcheck 0, local
  prepare 122 s.
- **mq x path (H100 x-only ablation = ABL 264, consumer + x ring, no W)**: pooler m=32 S=1 (4,1,8,2,8) 14.05 us (512 KB
  of x per CTA through 2-k-block slots: ~32-64 KB of x in flight -> ~43 GB/s per SM) vs Q = 8 (4,1,8,8,3) 10.38,
  (4,1,8,4,4) 10.70; S = 2 (64-row CTAs, x halved) 10.3-10.9; unpooler m=32 9.6-9.9; pooler m=16 (2,1,8,8,4) 8.86 vs
  (2,1,8,2,8) 13.55. Consumer-only (ABL 266) pooler m=32 9.82 (P 8) / 8.99 (P 12), unpooler 9.12; mma ~0.7 of it.
  On the H100 everything is W-DRAM bound (17-17.5 us), so the tuner cannot see these; on the H200 (W stream ~11.3 us,
  probe47/49: + x at m=32 +1.45, m=16 +0.6) small-slot S=1 pooler configs would be x-bound. probe_mq12 adds the
  (4,1,8,4,6) pooler candidate and times (4,1,8,8,3) in the [mqtl] lines. Expectation at m=32 on the H200: the pooler
  is already within ~0.4 us of the W + x stream floor (wq loop 12.8-13.3 vs 11.3 + 1.45): mq can gain little there.
- tensormap prefetch in mq (v15): no measurable effect (first k-block ~1.2 us pooler / 1.8 us o = initial-burst queueing).
- **H200 run kit**: scratch/h200run.sh <check|submit> <file> <name> (no-wait launch, wait, scratch/runs31/<name>.txt
  with [tune] / [mqtl] lines, per-shape and per-load judge tables). Order: probe_mq12 (check) -> sub_v108e (submit) ->
  sweep2 (check). All three validated (9/9, candcheck 0, nearcheck 0; prepare 122-124 s locally with a cold build).
- **Cluster co-residency measured (H100, 1 CTA/SM, 640 threads, 180 KB smem; cudaOccupancyMaxActiveClusters,
  scratchpad clocc.py)**: size 2: 66, 3: 39, 4: **30**, 5: 22, 6: **17**, 7: 15, 8: 15, 12: 7, 16: 7. So 18 x cluster-6
  (qkv m=128 at 128-row tiles, or mq NRG 4 S 6) runs in two waves (that was the 31 us mq config); dg qkv m=128 (29 x 4)
  and mq qkv S=3 (36 x 3) fit. Use S = 5 (22) for 18 qkv tiles.
- **mqx (scratch/mq/mqx.cu + mqxtest.py; host mqx_prepare / mqx_kperm in mqhost.py): RS-wgmma m=128 kernel**, 128-row
  CTAs x 128 tokens, 4 consumer WGs (2 row halves x 2 K phases, 112 regs via setmaxnreg; producer WG at 24), d9 units
  in natural-k order (W columns permuted per k-block so mq's decode yields the wgmma A fragment), K split S over a
  cluster: K-phase sum through smem, owner token-group reduce-scatter (bulk DSMEM copies of [h][group][128 t] slices,
  cluster barrier phase 2 before writes so the receive slots can live in the ring), BF16 tile + 16 B stores. Exact
  (0 elements off by > 1/64, 99.94% bit-equal to the FP32 -> BF16 reference) for S = 1..6. **H100 qkv m=128: S=5
  16.4-16.6 us vs dg ~16.0-16.3, cuBLAS 18.4** (S=4 17.1-17.3, S=3 20.9, S=6 28 = two waves). Ablations: memory path
  alone (no wgmma) 16.1, compute alone (no copies) 14.4 (~60-70% of tensor peak with 4 WGs). Timeline: first k-block
  ~2.0 us, loop end ~12.3, end ~16.1: the 5-way exchange epilogue is ~4 us (per-thread st.async sends were 1.76 us ->
  bulk copies, but the all-to-all receive still ~1.2 us and the BF16 staging has 8-way STS conflicts). Loop: prefetching
  the next k-block's raw unit under the running group (LF-style) cut per-warp loop cycles 22.4k -> 17.9k but not the
  wall time; per-phase producers: no change. Parked: needs both a ~85% loop and a ~1 us epilogue to beat dg on the H200.
- **Held-out weight seeds (WSEED 7 / 1234 / 99) on sub_v108e: candcheck bad 0** (all mq / dg-RS / z13 candidates exact).
- **smem contention micro-benchmark (scratch/wgbench/wgbench2.{cu,py}, H100)**: RS m64n128k16 with in-loop 12-bit LDS +
  d9 decode (double-buffered A, 4 wgmma per commit, wait_group 1) runs at **100% of tensor peak with 2-3 warpgroups**
  (98.7% with 4); concurrent TMA bulk g2s copies cost ~5% on SS / RS / RSdec alike, independent of their byte rate
  (8.6 vs 17 B/clk); 4 extra STS / LDS warps slow RSdec to 74-92% (issue / LSU contention), plain SS / RS barely. So the
  m=128 RS loop is not limited by smem bandwidth or decode: wqx / mqx losses are structural (start ~2 us, x ingress,
  epilogue).
- **Launch config costs nothing (scratch/launch/lbench.py, judge-style timing after a flush kernel)**: dynamic smem 0 ..
  227 KB, carveout preference, cluster 2, 132 vs 264 vs 528 CTAs all within +-0.1 us; cluster 4 at 132 CTAs +1.9 us
  (= the second wave: 30 co-resident clusters). The ~2.6 us per-kernel fixed cost is DRAM latency / ramp, not launch.
- **wqx S = 4 / 6 with a one-way pair exchange (src/wqx_px.cu, scratch/wqxp/wqxptest.py)**: P cluster pairs per 128-row
  tile; in-pair DSMEM reduction as S = 2, then token half c is summed by reader pair c % P (R0, ABL 1024: pair 0 reads
  both halves) from LL words (data + per-CTA call epoch from an idle producer warp) written by the other pairs; writers
  never wait, so no co-residency deadlock. Exact (probe rows bit-equal, judge checks pass). Batched LL loads (all pieces
  in flight, then epoch verify) fixed a serialized 16-32 round-trip read (pooler 26.75 -> 24.22). H100: pooler S=4 23.3
  (R0 + skew 2) - 24.2 vs cuBLAS 25.5, but the identical-work unpooler S=2 is 20.4: the cross-pair L2 chain costs
  ~2.9 us (reader LL stage ~4300 clk; writer LL stores ~1250 clk); qkv S=6 18.0 vs dg ~16. On the H200 (GX lost by
  1.5 us there) this cannot beat lt / dg: **closed**. BK (16 KB bulk DSMEM copy per warpgroup instead of st.async for the
  in-pair exchange, staged in the x ring): no faster (sent -> recvd ~0.5-0.8 us either way) and wrong when staged in
  the x ring (the sibling warpgroup's last wgmma still reads it); removed.
- Local full harness on sub_v108e (`run.py ... --no-tests --check-graph`, H100): every graph-replayed shape PASS (probe
  rows exact), local geomean 1.6255 (H100 SGLang is relatively slower; not comparable to the H200 board).
- Side-warp escape correction (SWE / SWQ) and qkv balance (MINI / qb3) were already closed on the H200 (Sessions 15-18,
  21): do not retry.
- **probe_px1 (scratch/wqxp/probe_px1.py = sub_v108e + wqxp, scratch/wqxp/add_wqxp.py)**: src/wqx_px.cu renamed to
  namespace wqxp / wqxp_run (coexists with the GX wqx copy), candidates ("wqxp", WS, XS, S, ABL, SKEW): pooler m=128 S=4
  R0 skew 0 / 2, qkv m=128 S=6 R0 skew 2 / 4; persistent zeroed LL staging + per-CTA tick buffers per (layer, S).
  Expectation from gx1 (H200: GX pooler S=4 25.0-25.6 vs lt 23.5 tuner us = cross-pair exchange ~3.5-4 us there) and
  wqxp ~1 us better than GX on the H100: likely +0.4-1.4 us vs lt; an H200 check of it closes the m=128 split-K line.
- probe_px1 validated (scratch/wqxp/val_px.sh): 9/9 tests, prepare 134 s, candcheck bad 0 (all 4 wqxp exact), nearcheck
  pooler / qkv m=64/100/127 PASS. H100 in-run tuner: pooler m=128 wqxp skew 2 28.3-28.8 vs lt 29.3-29.4 (picked); qkv
  wqxp S=6 23.3-23.7 vs wq 19.4-19.6.
- Arithmetic: our d1 / v1 are within ~1.3 us of the 12-bit stream floor; putting d16 and d32 at their floors alone gives
  ~1.625; so the field's 1.60+ most plausibly comes from m=16/32 (x ingress, qkv) plus moderate m=128/256 gains. d32
  potential: qkv -1.9, pooler -0.7, unpooler -0.9, o -0.8, router -1.0 us. Tonight's mq S=2/3 results (probe_mq12 /
  sweep3) are the test.
- **Cross-bucket candidates (scratch/runs31/add_xbucket.py, helper add_cands.py)**: MT = 1 rd routes serve the m = 1
  and m = 8 buckets, but H200 winners of one bucket were never offered in the other: pooler m=1 lacked the m=8 winners
  2277 / 8390885 (WR 2; m=8 runs ~0.3 us faster than m=1 on the judge), pooler m=8 lacked the m=1 winner 8389349, qkv
  m=8 lacked the m=1 winner 137447342197, o m=1 lacked 12585189, unpooler m=1 lacked the m=8 rd winners. -> sub_v108f.
- sweep4 (scratch/mq/sweep4.py, unpooler m=16/32 S=2 with 128-row CTAs, NRG 4 x P 2; Q = 8 exceeds smem): validated
  9/9, candcheck 0, nearcheck PASS; H100 tuner slower than S=1 (24.1-24.9 vs 23.0): an H200-only question.
- **occ (scratch/occ/occ.cu)**: cudaOccupancyMaxActiveClusters for a 384-thread / 200 KB CTA, cluster sizes 1..16;
  H100: 1:132 2:66 3:39 4:30 5:22 6:17 7:15 8:15 9:9 10-16:7. sub_v109a logs it as an [occ] line at the end of prepare
  (the H200 number decides whether a cluster-4 pooler m=128 S=4 with an in-cluster DSMEM reduce-scatter is viable).
- **DSMEM all-to-all throughput (scratch/dsm/dsm.{cu,py}, H100, 1 CTA/SM)**: ~15 B/clk per SM (8-16 B/clk for small
  chunks), the same for per-thread st.async and one bulk copy per peer, for clusters of 2, 3 and 4 (cluster 2: 32 KB per
  CTA 2200-2450 clk; cluster 4: 48 KB 3230-3330 clk, 96 KB 6250-6480 clk). This is wqx's ~1.3 us in-pair epilogue and
  rules out in-cluster S = 4 reduce-scatters (~1.9 us for the pooler's 48 KB per CTA) whatever the H200 co-residency.
  Any m=128 split-K pays ~1.3 us per 32 KB moved per SM, DSMEM or L2.
- sub_v109a validated (9/9, prepare 125 s, candcheck bad 0 incl. wqxp / cross-bucket); sub_v108f validated (9/9,
  candcheck 0, nearcheck 0). Window launchers: launch_1600.sh (probe_mq12, sweep3, sweep2 checks), launch_1601_px.sh
  (probe_px1 check), launch_1602_v109a.sh (sub_v109a scored submit at 16:02 UTC).
- sub_v109a exact on held-out weight seeds 7 / 1234 (candcheck bad 0 incl. wqxp; local tuner still picks wqxp skew 2
  for pooler m=128 there). Pruning tool: `python3 scratch/runs31/prune.py [--margin 0.5] <run.json> ...` -> DROP dict
  of candidates that lost by > margin in every run they were timed in (feed to scratch/runs31/add_cands.py).
- Tonight's open H200 questions, all in flight: mq m=16/32 vs wq / rd (probe_mq12: x ingress, bigger W copies), mq18
  (balanced 128-CTA qkv layout; bal1 measured -0.55 us for a balanced layout at m=1), pooler S=2 (sweep3), robust z13
  router (all m <= 32), cross-bucket rd candidates and wqxp (v109a), cluster co-residency ([occ] line in v109a).
- sub_v109a local full harness (--check-graph): 30/30 graph-replayed shapes PASS; local geomean 1.5776 vs v108e's 1.6255
  earlier, but a router-only A/B/A (v108e / v109a / v108e, 60 reps) puts v109a inside the v108e band (load sums e.g.
  d1 171.4 / 162.1 / 163.8 us): local run-to-run noise on the shared H100 is ~5% for small kernels; no regression.
- Housekeeping: `docker exec okc bash -lc "pgrep -f '<pattern>'"` matches its own bash -lc command line, so
  `until ! ... pgrep -f` waiters never exit (8 stuck pollers killed today); wait on a log line instead.
- **TMA issue / ingress facts (scratch/l2in, scratch/issue; H100)**: one thread issues a TMA copy every ~80-90 clk with
  its own mbarrier arm, ~126-145 clk when copies share one barrier, ~131 clk per 4 KB 2D tensor copy (tma_2d).
  Per-SM ingress from L2 ~97-105 B/clk with >= 16 KB copies (one issuer suffices; 8 KB copies -> 48, 4 KB -> 24 B/clk
  per issuer); 132 SMs reading the SAME lines in lockstep are as fast as staggered reads (aggregate ~11.7 KB/clk with
  32 KB copies): no L2 hot-spot penalty, K rotation would not help x. DRAM streams on the H100 ~3.0 TB/s for any issuer
  count / chunk size. (An earlier "per-issuer serialization" reading was an artifact of 64-bit `%` in the bench loop.)
- **Consequence for mq on the H200**: the producer (one thread) issues 1 W copy + Q x tma_2d copies per slot; at m=32
  with 32-row CTAs (NRG 1) that is ~147 (Q 8) - 195 (Q 2) clk per k-block, while the H200 W stream delivers a
  k-block's 3 KB in ~136 clk (22 B/clk per SM): producer-issue bound on the H200, not on the H100 (budget ~236 clk).
  **mq v16 (scratch/mq/mq_v16.cu) X3 (abl 1024)**: x as a 3D tensor map {64, m, KB} with strides {2K, 128} B and box
  {64, 8 MT, Q}: one copy per slot lands the Q tiles in the same 128B-swizzled layout. Exact (mqtest 0 off; sweep5
  candcheck bad 0); H100 time unchanged (DRAM-bound there). **sweep5** (scratch/mq/sweep5.py; X3 twins of the main
  m=16/32 configs next to the 2D ones) runs at 16:00:40 UTC (launch_1600b_s5.sh). wq at m=32 was consumer-bound
  (wqw3) and its 4-lane multi-producer option tied, so X3 targets mq only.
- **sub_v109b** (scratch/runs31/sub_v109b.py, module muse_proj_v109b2): v108e candidates with mq v16 + X3 twins of the
  producer-issue-bound configs (32-row pooler m=1/8/16/32 incl. new Q = 8 X3 at m=1/8; mq18 qkv m=1/8/16/32: 18-row
  CTAs have only ~79 clk per k-block of W at the H200 rate, 1.85x over budget with 1 + Q copies per slot) +
  cross-bucket rd + wqxp + [occ]. Validated 9/9, prepare 130 s, candcheck 0 (also on weight seed 7), nearcheck 0.
  Scored submission at 16:02 UTC.

### Oct 31 ~11:30-11:45 UTC
- **sweep5 (8f5cb4a4bfd64fed, check)**: mq v16 X3 vs identical 2D-x twins: equal or slightly slower everywhere (pooler
  m=32 18.4 vs 18.1 / 18.8 vs 18.7 / 18.5 vs 18.5, unpooler 18.4 = 18.4, qkv 14.8 vs 14.7 tuner us). **The
  producer-issue hypothesis is wrong**: mq is not issue-bound on the H200. mq only ties wq / rd at pooler / unpooler /
  o m=16/32 and loses at qkv (+0.5-0.6).
- **probe_mq12 (2dcf3b40a95342ad, check) 1.5644**: z13 router now runs on the judge's weights (rqzc / rqz1 picked at
  m=1/8/32). [mqtl] pooler m=32 (4,1,8,8,3): first k-block 2.2 us (behind a ~21 MB initial burst), producer done
  11.4, loop end 13.3, end 13.7: ~87 ns per k-block vs ~82 ns W+x stream and ~79 ns consumer rate: all three limits
  coincide; nothing left to fix in mq at m=32. Tuner noise visible: pooler m=8 picked rd 229 (judge 13.59 vs 12.93 for
  2277 in v103b), qkv m=8 8388837 (9.55 vs 9.06).
- **sweep3 (8654ae08aac44b83)**: pooler S=2 (64-row CTAs, half the x) loses (18.9-19.8 vs wq 18.4); qkv S=3 big
  slots lose. **sweep6 (96ea3376fd704706)**: X3 ring shapes tie at best (o m=32 10.0 = ol; unpooler m=32 18.3 vs wq
  18.4); mq18 (balanced qkv) loses by 0.4-1.4 even with X3. **mq line closed**: current rd / wq / mq sit at the W+x
  stream level at m=16/32.
- **[occ] on the H200 = H100**: cluster co-residency 2:66 3:39 4:30 5:22 6:17 7:15 8:15 (cluster-4 designs out).
- **Scored v109b 1.5556 (7aafcad7cb244130)**, **v110 1.5503 (f257e9f0c40841af)** = v109b with candidate lists pruned
  to judge-validated routes (scratch/runs31/keeplist.py over scratch/route_judge2.py data: within 1.5% of the best route
  with >= 3 judge samples, + robust fallbacks; 55 instead of 290 candidates). Both at the ~1.55 true level; per-shape
  ratios swing +-3-5% run to run even with identical picks (qkv m=8 same route 1.554 / 1.517 / 1.483), loads +-1%.
  Pruning fixed the router m=16 mis-pick (rrt 3.49 vs z13 rqzc 3.29) but cannot be distinguished from noise overall.
- Board best still v103b 1.5681 (lucky).
- **Next lever: 64-row m=128 tiles (src/wqx64.cu)**: H100 data-path test (scratch/x64): 128 MB of lockstep x reaches 128
  CTAs in 6.8 us (19.7 TB/s); W 50 MB + that x = 17.49 vs W-only 16.82 us (+0.67). 64-row CTAs remove the split-K
  epilogue for the unpooler / o (S=1) and reduce the pooler to a cluster pair (S=2, 16 KB DSMEM each way).

### Oct 31 12:00-13:30 UTC: m=128 compute path (H100), 64-row kernels
- **Where m=128 / m=256 stand on the H200 (v111 profile)**: pooler m=128 runs cuBLAS nvjet (20.6 us kernel, judge
  20.04), unpooler wqx 17.4 (17.85), qkv dg 14.4 (14.55), o og 7.3 (7.02); every m=256 shape is cuBLAS. Bounds at
  m=128: pooler / unpooler ~13 judge (50 MB at 4.78 TB/s + fixed), qkv ~9, o ~5: ~19 us of headroom in the m=128 load
  (65.22 -> ~46 would be +40% on that load, +6% geomean). m=256 is compute-bound (sol 17.4 / 17.4 / 9.8 / 4.5) and
  cuBLAS sits at ~74% of it: little room for a 12-bit kernel there.
- In-run tuner (v111, H200): pooler m=128 lt 23.8 vs wqx64 (1 consumer WG, S=2) 24.7 / 25.6; unpooler wqx 21.9 vs
  wqx64 24.4 (tuner us).
- **wqx64k (src/wqx64k.cu, scratch/wqxp/wqx64ktest.py)**: 64-row CTAs, two consumer warpgroups in K phase (warpgroup h
  = sub-index h of every 2-k-block chunk), phase partials merged in FP32 through the consumed x ring. Exact. First build
  had acc indexed by a runtime warpgroup index in the epilogue -> 256 B stack frame (acc in local memory) and +8 us;
  fixed with a template-constant half (`epiKP(std::integral_constant<int, H>)`). H100 unpooler m=128: full 19.74 (wqx64
  19.49), compute-only 14.98 (15.81), no-wgmma 18.72, skeleton 7.78; pooler S=2 21.41 (wqx64 20.42); o 7.46.
- **Compute-only loop = 356 clk per k-block (72% of tensor)**. Ablations (loop clk / k-block): no patch 303, no decode
  302, neither 261, no full waits 308, pure MMA (+ fake LDS) 264 (97%). Every piece of non-MMA work adds ~45-50 clk
  per k-block instead of hiding behind the other warpgroup's MMA.
- **Clock-stamp trace (KT, ABL 512)** per warpgroup step (1 k-block, 4 wgmma): start->issued 230-280 clk (the 4 wgmma
  issues block the warp ~64-70 clk each while the pipe is busy), issued->retired ~150-180 (W try_wait ~80 + LDS +
  wait_group), x release + decode ~200-210, escape patch ~140, W release ~50. **Both warpgroups run in lockstep**
  (identical timestamps). Without MMA (skeleton) the same decode takes 57 clk and the patch 115: **ALU work runs ~3.6x
  slower while the tensor pipe executes** (the patch check is slow either way: BSSY / divergent-branch structure).
- PP (ABL 128: pingpong issue order through named barriers 4 / 5) made it slightly worse (23.9k vs 22.8k loop clk).
- wgbench2 rerun: RS + in-loop decode (36 ALU instr per k-block) does reach 100% tensor with 2 warpgroups -- but that
  chain is short enough to fit the ~4x-slowed ALU into the other warpgroup's 256 clk; the real chain (~60-70 instr +
  barrier round trips) does not.
- **wqk2 (src/wqk2.cu, scratch/wqxp/wqk2test.py)**: clean rewrite, warpgroup h takes whole chunks c = h, h+2, .. (8
  wgmma per group), warp-uniform early-exit escape test (mask re-indexed in patch-call order on the host,
  scratch/wqxp/wqk2_host.py). Exact. Compute-only 333 clk/k-block (14.69 us), pure MMA 267, but the full kernel is
  slower (23.94 us: each warpgroup now has only half the ring depth in flight). Trace: 8 wgmma issue ~550 clk, 2-unit
  decode 400-540, two patches ~190; warpgroups still in lockstep.
- **Shared-memory budget (the H200 limit for 64-row tiles)**: per tensor clk at full rate, wgmma B reads alone take
  64 B/clk (any m64nNk16: 32N bytes per N/2 clk), x TMA writes 4096/R, W TMA + LDS 6144/T (R rows, T tokens per CTA).
  R=64, T=128: 64 + 64 + 48 = 176 B/clk (> 128 -> floor 344 clk per k-block); R=128: 144 (wqx: ~89% max);
  R=128, T=256: 120. At the H200 W pace (~300 clk per 64-row k-block) the 64-row design needs ~150 B/clk with the TMA
  W ring, ~107 without any W smem traffic. -> W should bypass shared memory.
- wqx (128-row, S=2) compute-only on the H100: loop 572 clk per 128-row k-block (89.5% tensor), 13.34 us judge-like
  (first 1.28, loop end 11.52, end 13.06): start + split-K epilogue ~2.8 us.
- **wqkl (src/wqkl.cu, scratch/wqxp/wqkltest.py)**: 64-row K-phase kernel with W loaded by LDG.128 straight into
  registers (4 raw buffers, LDG 4 steps ahead) + cp.async.bulk.prefetch.L2 of W chunks by the x producer PW chunks
  ahead of the x ring; no W ring / barriers; diagnostic WL2 (ABL 16: every CTA streams row tile 0's W, L2-resident =
  unlimited DRAM) to emulate H200-class bandwidth on the H100.
- **Micro-benchmarks (scratch/alumma)**: (1) alumma.py: an ALU warp (LOP3 / IADD / PRMT chains) next to a warpgroup
  running back-to-back wgmma: 0.58 instr/clk alone -> 0.38 with RS or SS m64n{64,128,256}k16 running (1.5x slower,
  RS = SS; the wgmma itself loses ~3%). The 3.6x decode slowdown in the kernels is latency + two lockstep warps, not
  an ALU collapse. (2) issuet.py: HGMMA issue on an idle pipe: first ~66 clk, then ~25 clk each (8 issue in ~240 clk);
  with another warpgroup keeping the pipe busy the first ~4 issue at ~25-30 clk and every later one waits ~60 clk:
  **the tensor queue holds ~4 wgmma per SMSP**; beyond that the issuing warp blocks one wgmma time per issue.
- **wqkl results (H100)**: v1 (runtime ring slots, 64-bit LDG address recomputed per step, ~119 instr per step):
  compute-only 11.71 us (loop 269 clk per k-block = 95% of tensor), but full 25.3 us (first k-block at 6.1 us: the
  W L2-prefetch burst ~15 MB + LDGs flood DRAM; x loads share the TMA unit with the prefetches). WL2 is a hot-spot
  test (all CTAs read the same lines), not an H200 proxy. v2 (XS = 4 with a 4-step unroll -> compile-time slots,
  running LDG pointer) and v3 (consumer instantiated per warpgroup -> x descriptors in uniform registers, 0 R2UR,
  ~91 instr per step): compute-only 11.3-11.9 us = pure MMA (11.36): **the decode / patch / barrier chain is fully
  hidden** (262 clk per k-block). Full kernel still 22.1-23.4 us: LDG streaming reaches only ~2.9 TB/s in the loop
  (TMA ring ~3.2) and the start is ~1 us later; PFS (no initial prefetch burst) best: 22.1-22.3; NPF 23.2; PW 2 / 8
  worse than 4. Suspect: per-SM limit on outstanding L1 misses (48 KB in flight via LDG) -> may cap the H200 near
  H100 bandwidth unless the L2 prefetch lands ahead of the LDGs.
- **wqkt (src/wqkt.cu, scratch/wqxp/wqkttest.py)**: the wqkl consumer (per-warpgroup instantiation, compile-time
  slots, EP x probes, uniform patch) with W through a 4-slot TMA ring (LDS 2 steps ahead, 8 warp releases per
  chunk). Exact. H100: unpooler full 20.16, compute-only 14.11 (314 clk per k-block: W wait + LDS + release ~50 clk),
  pooler S=2 21.41, o 7.84 (cuBLAS 7.39). Early W probe added (testing).
- **probe_kt1** (v111 + wqkl + wqkt) was REJECTED by okc: **submissions must be <= 1,000,000 bytes** (1,013,624; no
  check consumed). Rebuilt on v110 (885 KB) as **probe_kt2** (949 KB, wqkt with the early W probe: H100 compute-only
  13.34 us), validated 9/9, candcheck 0, nearcheck 0.
- **probe_kt2 H200 check (b85d121bc64d46ba, 1.5595)**, tuner us: pooler m=128 lt 23.4 (2nd 23.20) = wqkt 23.4 (23.26)
  > wqkl 27.0; unpooler m=128 wqx 21.4 < wqkt 22.4 < wqkl 25.2 / 25.7 (PFS / initial burst); o m=128 og 10.5 < wqkt
  11.7 < wqkl 12.7. **W by LDG streams badly on the H200 (as feared); 64-row tiles with a TMA W ring only tie cuBLAS
  on the pooler** (smem: x write + B read per 64 rows is twice the 128-row cost). The 64-row line does not beat the
  current m=128 picks; wqkt's consumer structure (per-warpgroup instantiation, compile-time slots, EP probes, uniform
  patch) is the reusable part.
- **probe_tl1 (5596682613ad4c4f, H200 timelines of the unpooler m=128 wqx (4,3,2) pick, us from the first CTA start,
  medians)**: full: first k-block 2.8-3.3, loop end 14.85-15.36 (loop 20.2k clk = 630 per 128-row k-block), sent +0.5,
  received +0.5, end 16.4-16.9. No-W: first 1.0, loop 18.4k clk, end 13.6. No-x: loop 19.4k, end 15.1-15.4.
  Compute-only: loop 18.1k clk (566 per k-block, = H100), end 12.8-13.1. WATCH: W chunk (24 KB per CTA) arrivals
  c0 2.30, c4 4.86, c8 7.5, c12 10.5, c15 12.54 (~0.68-0.70 us per chunk = ~4.5 TB/s); x c0 1.02. Clock ~1.72 GHz.
  **The loop is at the W stream rate (consumer ~matched, ~0.74 us per chunk incl. smem contention); the costs above
  the stream are the start (~2-2.3 us to the first W chunk) and the S=2 epilogue (~1.5-1.8 us).**
- **probe_st1 (59d0991a18d744d7)**: STAG (chunk 0 first, rest after it lands) 22.4 vs base 21.6 tuner us (first chunk
  only ~0.25 us earlier, loop slower); PR (pipelined receive) 21.7 = base; STAG+PR 22.4. The ~2 us start is DRAM
  pipeline latency, not burst size (a 3 MB first burst still lands at ~2.05 us).
- **wqkt ring depths (H100)**: XS3/WS6 21.44, XS2/WS8 31.55 (x starves), XS4/WS6 with a 12-step unroll 24.96
  (compute-only 18.46: code no longer fits the instruction cache) vs XS4/WS4 20.16-20.54. 64-row tiles stay
  smem-bound (~420 clk per k-block on the H200 at a realistic ~105 B/clk) -> ~cuBLAS level for the pooler.
- **probe_px2 (e37314d8060446a0, H200 timeline of wqxp pooler m=128 S=4 (4,3,4,R0,skew 2))**: tuner 24.5 vs lt 23.7.
  Reader pair (ranks 0/1, +4 k-blocks): loop end 15.4-15.6, end 18.9-19.2 (~3.5 us epilogue: pair DSMEM ~1 us, then
  ~2.5 us of LL reads + adds + store); writers (ranks 2/3): loop end 14.34, end 17.15-17.41 (~1.8 us for 64 KB of LL
  words). A plain FP32 cross-pair copy + one release flag would save ~1-1.5 us: ~cuBLAS + 0..1 us gain. Not pursued.
- **probe_mq13 (ed4e2c95ebb64781, H200, pooler m=32 mq (4,1,8,2,8,1,256) timelines, medians)**: full: first 1.25-1.38,
  producer done 11.3-11.4, loop end 12.54-12.58, end 13.0; no-x: end 12.5; no-W: end 10.6; compute-only: loop 8.5 us,
  end 9.5. **The m=32 pooler loop runs at ~4.5 TB/s of W (94% of the pure-stream slope); x traffic costs ~0.5 us;
  the consumer alone needs ~8.5 us (overlaps).** Total headroom vs the pure-stream bound ~1 us (start + loop + tail).
  Small-m kernels are within ~5-10% of what the H200 delivers; the 11-bit F11 format was closed earlier (escape cost).
- **probe_wqtl (2c155db0278a4cec, H200 wq m=32 timelines, medians)**: qkv (108 CTAs, CL3): first 1.79, loop end
  8.19-8.45 (28.3 MB at ~4.35 TB/s), exchange +0.25, end 8.96; unpooler (128 CTAs, S=1): first 1.54, loop end 12.80
  (~4.47 TB/s), end 13.06-13.31; pooler wq S=2: loop end 12.54, end 13.06. **All small-m loops run at 91-94% of the
  pure-stream slope; tails 0.26-0.5 us.** Remaining small-m pool: x interference ~0.5 us per big m=32 shape, qkv on
  108 SMs, tails.
- Status Oct 31 15:30 UTC: no single lever worth the 5.4% to #1 found; remaining items each ~0.1-0.4% geomean:
  pooler m=128 S=4 plain cross-pair exchange, qkv m=32 on 132 SMs, kernel tails, router m=128/256.
- wqxp NP (reader without the separate flag poll; every thread loads its LL pieces at once and re-polls stale ones):
  H100 pooler m=128 S=4 29.09 / 30.91 us (skew 2 / 1) vs 23.23 with the poll: when the writers are late, 128 threads
  per reader spinning on stale words flood L2. Reverted. **pooler m=128 S=4 line closed** (best case ~cuBLAS - 0.5 us).
- **probe_dgtl (d4fadea2ecfd4604, H200, qkv m=128 dg (128,80,4,1107), 116 CTAs = 29 clusters of 4)**: first 1.54-1.79,
  loop end 11.0-11.3 (BF16 W 37.7 MB at ~4 TB/s; ~510 clk per k-block ~ the smem traffic of SS m64n80 (62 KB per
  k-block / 128 B/clk = 484)), median end 12.03 but p90 / max 13.06 / 13.3-13.6: ~1.3 us of cluster tail. NC 72 would
  give 32 clusters of 4 > the 30 co-resident on the H200 (two waves); NC 80 is the constrained optimum.
- **Rules check (openkernelchallenge.dev/llms.txt, rules version 2026-10-22.1)**: weights lossless at their precision
  (router: BF16 hi + lo with FP32 accumulation); activations stay BF16 where SGLang keeps them BF16; "compute at lower
  precision than the rules allow" is removed. Split-K partial sums are not mentioned explicitly; SGLang's kernels
  accumulate in FP32 -> BF16 partial sums (TMA bf16 reduce-add, as one public competitor does at m=128) stay excluded
  for us.
- Correction to the wqkl diagnosis above: the LDG W path is slow because **wgmma.fence waits for every in-flight
  register load of the warp** (already found with src/wr_body.cu, Session 22): the D-deep LDG ring drains at each step.
  Not an L1 miss-queue limit.
- **Do not re-run**: wqxptest unpooler m=128 (4,3,2) with 134615040 + EV (2097152) / EQ (4194304) / EV+EQ / EC
  (33554432) (and their compute-only twins) hung the H100 for 25 min (killed by timeout, exit 137, no output after the
  lock): EV / EQ / EC are not compatible with the LF + CH + ST + XPF pipeline as built. Expected gain was ~0.2% anyway.
- **carve test (scratch/carve/carve.py, H100)**: a no-op 1-CTA/SM kernel after the judge's L2 flush times the same with
  0-227 KB dynamic smem: no carveout-reconfiguration cost per replay.
- **wqkn (src/wqkn.cu, scratch/wqxp/wqkntest.py; wqkt with the token tile NT in {16, 32, 64, 128}, m64nNTk16)**: exact;
  H100 unpooler m=32 18.56 / pooler m=32 19.55 / m=16 18.69 / 19.55, compute-only m=32 10.53 (227 clk per k-block).
  **H200 probe_kn1 (ef0f7e2ff8b6495a, validated 9/9 + candcheck + nearcheck): loses everywhere** (tuner us): pooler
  m=16 20.1 vs rd 17.5, m=32 20.7 vs mq 18.4; unpooler m=16 19.4 vs mq 17.4, m=32 19.7 vs wq 18.3; o m=32 10.4 vs ol 9.8.
  The tuned small-m kernels start streaming earlier and carry less fixed cost than the K-phase TMA design.
- **cuBLAS (H100 torch.profiler, scratch/carve/cublas256.py)**: pooler m=256 nvjet 128x64 (1x2) 30.1 us (570 TFLOP/s),
  unpooler m=256 128x128 (2x1) 28.0, qkv m=256 96x64 (2x4) 20.4, pooler m=128 64x64 (2x1) 26.3. On the H200 the m=256
  pooler runs ~23 us: H100 is partly memory-bound there; 128x64 SS on the H200 implies ~181 B/clk of operand reads +
  TMA writes if both shared one port -> TMA writes likely do not share the operand-read budget.
- **wqkt data-path decomposition (H100, W wrapped in L2 = no DRAM limit, loop clk per 64-row k-block)**: all 361-395;
  no wgmma 334; no x 330; no x + no wgmma 219; compute-only 312; skeleton 119. x (16 KB per k-block per CTA, all of x
  through every CTA) loads the L2->SM fabric (~14.5 TB/s on the H100), but with x traffic halved (multicast between
  row-tile pairs) the 64-row design would still sit at its ~312 clk compute path = wqx's per-row rate: best case
  ~-0.7 us on the unpooler m=128. Not built.

### Oct 31 16:35-18:00 UTC (session 27): first-principles re-check, H100 microbenchmarks
- **Per-load gap vs a "perfect 12-bit" kernel set (v111, judge us)**: perfect = 12-bit pure stream (1.15 + 1.45 + bytes
  / 4.78 TB/s) at m <= 128 memory-bound shapes, ~85-90% tensor at m = 256 -> ~1.74 geomean. ln gaps: v16 0.246, v32
  0.174, d32 0.131, d16 0.054, v1 0.023, d1 0.015 (d1 / v1 shapes sit on the pure-stream line except qkv +0.53).
- **LDG stream layout (scratch/tlb/tlb2.py, H100)**: CTA-major (each CTA its own contiguous span) streams **~30% slower**
  than step-major (50 MB: 22.27 vs 17.06 us; 28 MB 12.77 vs 10.34). rd is step-major (fine). TLB warm-up (touch 1 line
  per 64 KB after the flush) saves ~0.1-0.25 us vs a control touch (step-major) - not actionable (needs work outside the
  timed call).
- **TMA bulk streams are layout-insensitive (scratch/tmalay/tmalay.py, H100)**: CTA-major vs step-major 1D bulk copies,
  24-32 KB chunks: 17.06 vs 16.93 us (50 MB), within noise for 8-32 KB chunks / 4-12 slots.
- **First-chunk landing time (scratch/first/first.py, H100, after a 256 MB flush, 132 CTAs, step-major)**: a CTA's
  first TMA chunk completes when its LAST line lands: 24 KB chunks (4 in flight) median 2.35 us / max 3.44; 12 KB x 8:
  1.94 / 2.79; 8 KB x 4: 1.72 / 2.45; first quarter (6 KB) of a 24 KB chunk 1.68; a 1 KB piece 0.98. Consumer-bound
  kernels (wqx m=128, dg) could start ~0.4-0.6 us earlier with a small first piece per CTA; stream-bound ones gain
  nothing (the DRAM is busy from ~1 us either way).
- **Global reductions (scratch/bred/bred.py, H100, 128 CTAs)**: plain st.global.v4 of 64 KB per CTA (8 MB) takes
  2.1-2.9 us (~3-4 TB/s into L2), 16 KB per CTA 0.38 us; red.global.add.v4.f32 0.55-0.74 G floats/us; **TMA bulk
  reduce (cp.reduce.async.bulk .add.f32) is no faster (0.55-0.74 G floats/us)**. Any S >= 4 cross-pair exchange
  (>= 32 KB written + read per CTA) costs >= ~1 us more than S = 2: pooler m=128 S=4 stays closed (est. best ~cuBLAS -1).
- probe_dgtl re-read: dg qkv m=128 loops end tightly (10.75 / 11.26 / 11.52 / 11.78 min/med/p90/max) but the cluster-4
  DSMEM reduction stores land at 11.52 / 12.03 / 13.06 / 13.31: the 0.8-1.8 us epilogue (not the loop) is the tail.
- **Re-derived again today (already closed, see Sessions 14-17)**: qkv m=1/8 carries ~0.5-0.7 us more fixed cost than
  pooler / o; the 12 SMs holding two of qkv's 144 rd CTAs end 0.7-0.9 us late on the H200, and every balance attempt
  (MINI 128x18 rows, qb3 helper warp, rd CS=2 288 CTAs, CS=4 576 CTAs) lost on the H200. H200 probe built anyway
  (scratch/runs31/probe_rdtl.py, [rdtl] per-CTA timelines of the current rd picks, compile-checked) - not spent.
- **F0 (src/wqx_gx_f0.cu, ABL 512, exact by construction)**: the deployed wqx (unpooler m=128) waits for its whole 24 KB
  W chunk 0 (lands ~2.3 us on the H200) before the first wgmma, and the loop is consumer-bound for the rest of the
  kernel (last W chunk 12.5 us, loop end 14.9-15.4). F0 issues chunk 0 as warpgroup 0's 6 KB of k-block 0, warpgroup
  1's 6 KB, then k-block 1 (12 KB on wfull[0]); each warpgroup's prologue waits for its own 6 KB (H100 first.py: a 6 KB
  piece of a 24 KB chunk lands ~0.67 us before the whole chunk). Expected ~-0.3..-0.6 us on the H200 (not on the
  H100, where this shape is DRAM-bound). H200 artifacts: scratch/runs31/probe_f0.py (v111 + F0 cands + [rdtl]),
  sub_v112f0.py (v111 + F0 cands); builder scratch/runs31/mk_probe_f0.py.
- **F0 H100 result (scratch/agent_m128b/f0test2.log)**: exact (probe rows bit-equal at m=128 / 100, WS 3 / 4). With the
  peeled step 0 (group 0 issued right after the warpgroup's own 6 KB piece; k-block 1 / chunk 1 waited for after the
  issue / decode) the prologue ends ~0.5 us earlier (first 1.54/2.05/2.56 vs 2.05/2.56/3.33 min/med/max), loop end /
  end unchanged and timing 20.58 vs 20.51 us: the H100 unpooler m=128 is DRAM-bound, the H200 (consumer-bound) decides.
  Candidate set for the H200: ('wqx', 4, 3, 2, 134615552), ('wqx', 3, 3, 2, 134615552) + the v111 picks (sub_v112f0.py).
- Idea queued (only if F0 wins on the H200): skewed one-way pair exchange for S = 2 (ranks take 33 / 31 k-blocks; the
  early rank ships its whole 64 KB partial over DSMEM while the late rank finishes) ~-0.3..-0.4 us more.
- **v112f0 scored 1.5616 (f10187b3a75a474e) = v111 + F0 candidates: F0 does NOT help on the H200** (tuner unpooler
  m=128: F0 (4,3) 21.89 vs base 21.92, F0 (3,3) 22.02; judge 17.84 vs v111 17.85). The early warpgroup start does not
  shorten the kernel: the CTA end is not set by the consumer's start. F0 closed. Run-to-run node noise in this run vs
  v111: pooler m=128 21.18 vs 20.04, o m=128 6.51 vs 7.02, qkv m=256 17.20 vs 17.73, pooler m=256 23.72 vs 24.55 ->
  single runs cannot resolve 0.1-0.3% items; loads d1 34.68 d16 46.84 d32 51.04 v1 36.05 v16 65.18 v32 80.10.
- **v112b scored 1.5630 (00535ea4b39748b9) = v111 + dg 144-row pooler m=128 candidates (29 clusters of 4 = 116 CTAs,
  BF16 SS, fits the co-residency limit)**: H200 tuner lt 23.5 vs dg (128,144,4,4) 26.4 / (4,6) 27.8 / push 26.0, wqx64
  24.7. Not DRAM-bound: each SM ingests ~1.09 MB (x 512 KB + W 576 KB) and per-SM TMA ingest with 4-6 stages tops out
  near ~50 GB/s (early note "TMA tile loads ... ~47 GB/s per SM") -> ~22 us. Closed (the "dg ~23" note was right).
  Exact at pooler m=33 / 100 / 128 (onecand, candcheck). Today: scored v112f0 1.5616, v112b 1.5630 (v111 1.5674).
- **Premise correction (fresh-eyes review, session 27)**: the small-m "pure-stream line" used in this session double-counted
  a transfer; probe43b's own judge floors fit judge ~ 1.27 us + bytes / 4.73 TB/s (6.3 MB 2.6, 12.6 MB 4.05, 28.3 MB
  7.3, 50.3 MB 11.9). m <= 32 shapes sit 0.4-2.3 us above it (qkv m=1 +1.8, pooler m=1 +1.1, o m=1 +0.8): the small-m
  post-arrival tail / escapes / CTA skew are still the largest pool.
- **probe_rdtl2 (H200 check 148e74aa051a4817; v111 + RD_TL/RD_TL3 stamps + escape-free twins, tuner us)**: escape cost
  of the current picks = pick vs bit-27 escape-free twin: o m=1 VE 9.25 vs 8.77 (0.48), pooler m=1 inline 17.47 vs
  17.15 (0.32), qkv m=1 VE 13.18 vs 12.83 (0.35). Timelines (256 ns ticks): o m=1 VE pass (stamp 6 -> 2) ~1 tick,
  reduction + store ~1 tick after warp 0's last unit; qkv m=1 SWE pick ends like the escape-free twin (SWE is free
  there, but SWE's 17th warp breaks the occupancy builds elsewhere, Session 18). H100 locally: o 0.1-0.4, qkv 0.2-0.3,
  pooler 0.1 us.
- **VEE (rd code bit 38 -> OPT 16777216, with VEP; scratch/runs31/sub_v113vee.py)**: the VE correction mma (same two
  exact products per escape) runs right after unit 0's step - the warp's first DRAM wait - instead of after the loop;
  VEP already gathers the escape x values before the loop. Post-loop VE block skipped. Twins of every MT=1 VE pick
  (o m=1/8, qkv m=1/8, pooler m=1/8, unpooler m=8). FP32 order only changes (exact unless an escape sits > 16 binades
  under the window floor; judge probe tolerance 0.1% per row anyway).
- **v113vee scored 1.5549 (e69a49eb768b4cc7; slow node: d1 35.91, router m=1 3.98) = v111 + MT=1 VEE twins**: H200
  tuner: unpooler m=8 VEE 7.68 vs VE 7.94 (picked; judge 3.48 vs 3.73-3.95 before), o m=1 tie (8.51 vs 8.48), o m=8
  8.86 vs 8.93, pooler m=1/8 and qkv m=1/8 worse (qkv m=8 +0.7). The 0.48 us o escape cost is NOT the post-loop pass:
  likely the VEP start stall on the late scattered record word (and the tail gathers for plain VE). Next: record block
  prefetched to L2 as the CTA's very first request, or VEI-style inline records + VEE.
- **v113vee2 scored 1.5687 (db00baa8097343fe) = new board best (v103b 1.5681)** = v111 + VEE twins (VEP and no-VEP; VEE
  no longer needs VEP: without it the moved pass gathers its own x right after unit 0). H200 tuner picks VEE: unpooler
  m=8 7.55 vs 7.78, pooler m=1 17.31 vs 17.44, pooler m=8 17.34 vs 17.50, o m=16 8.86 vs 8.99, o m=8 8.70 vs 8.77;
  qkv m=1 SWE stays (12.80; no-VEP VEE 12.90), qkv m=8 VE stays (VEE +0.3), qkv m=16 tie, pooler m=16 VEE +0.35,
  unpooler m=16 mq stays. Loads d1 34.57 d16 47.12 d32 51.96 v1 35.62 v16 65.00 v32 81.86.
- **VEE2 (code bit 39 -> OPT 33554432; x gathered after unit 1, VE mma after unit KUC - 2)**: exact; H100 no better than
  VEE (qkv m=1 +0.2, m=16 +0.2, pooler / unpooler m=16 +0.5..0.9); in scored run v113vee3 (H200) for the record.
- **SW0 (code bit 40 -> OPT 67108864; scratch/runs31/sub_v113sw0.py)**: SWE's escape work (all records of the CTA, x
  staged, cancel / escape sums per (row, token) in smem, added in the final reduction cancel-first) done by main warp
  0 before its own loop instead of a 17th side warp: main warps escape-free, no extra warp (SWE's occupancy cliff),
  nothing after the loop. Twins of the VE picks at m = 1 / 8 / 16 for o, qkv, pooler, unpooler.
- **v113vee3 scored 1.5523 (5d63d8918dae43b6, slower node) = v113vee2 + VEE2 twins**: VEE2 never picked on the H200
  (pooler m=1/8 VEE equal or better, qkv m=1 SWE 12.77, qkv m=8 VE 12.96, qkv m=16 VEE). VEE2 closed. Board best stays
  v113vee2 1.5687.
- **SW0 closed (H100, val_v113sw0.log)**: much worse everywhere (o m=1 12.3 vs 9.7, o m=16 15.2 vs 9.9, pooler m=8 27.5
  vs 22.1, unpooler m=8 10.4 vs 7.5 tuner us): the record -> x gather -> serial walk chain (several us of dependent
  latency) delays warp 0's own units and the CTA reduction waits for warp 0. SWE works only because its 17th warp runs
  the chain in parallel. Not sent to the H200.
- **Corrected-floor view for m = 16 / 32 (judge ~ 1.27 + B / 4.73)**: d32 shapes sit ~2-3.5 us over (qkv +3.5, pooler
  +2.8, unpooler +2.6, o +2.1, router ~+2: ~13 us, worth ~+2.8% if halved), d16 ~8 us over. The ring-based m = 32
  kernels pay a slower loop (4.45 vs 4.73 TB/s), a later start and a drain; rd at m = 16 moves more x (64 MB from L2)
  than W (50 MB) -> ~78 GB/s per SM of ingest. This (not m = 128) is the largest remaining pool.
- **m = 32 plan (Nov 1 H100 phase)**: by the corrected floor the m=32 pooler (mq, tuner ~18.3) sits ~2 us (tuner) over
  the best H200 TMA stream pattern (probe47: 48 KB x 2 slots, t 11.2) and wq / mq loops run ~94% of it. Evidence so
  far: wq stream-only (no wgmma + no decode) 13.54 vs full 13.95 (probe45) -> stream-bound, with x costing ~0.9 and
  6 KB step-major W copies slower than big chunks; chunked wq (GS) and mq Q=4 lost on the H200 (consumer waits for
  big chunks); wqkn (pipelined RS wgmma, NT=32, 16x fewer MMA instructions than mma.sync) lost by 2.3 us to mq.
  Question for tomorrow: why does the pipelined wgmma consumer lose at m=32 (start? K-phase merge? ring depth?) -
  per-CTA timelines of wqkn vs mq, then a design that gets big-copy stream efficiency with fine-grained consumption
  (several small mbarrier-tracked copies of CTA-contiguous W, consumer starting on the first piece).
- Unused today: 2 scored + 7 checks (no candidate worth >= 0.3% ready).
- **zs4 router (src/rq.cu zs4k + rq_zs4_run, pack_zs4 in scratch/agent_router2/rq_host.py, test_zs4.py; Oct 31 ~21 UTC)**:
  zsk on 4-row strips with hi / lo as the 8 mma B columns (one mma per k16 covers both halves), 64 strips x cluster 2 =
  128 CTAs (66 co-resident: no cluster-16 placement / second wave), x A-fragments straight from global (m x 8 KB per
  CTA). Exact (one-hot rows bit-equal, err 2.6e-6). **H100 slower**: m=8 best (P=1) 3.68 vs zc 3.33 us; m=16 4.19 vs zc
  3.58; zsk cluster-4 3.68 / 5.15. The x ingest (64-128 KB per SM, same lines in every CTA) costs more than the 16-CTA
  cluster overhead it removes (H200 ablation: 0.57 us); the H200's faster W stream makes it worse. Closed.
- **L2 partition probe (scratch/l2part/l2p2.cu, l2p3.cu, l2bw3.cu; H100, Oct 31 ~21 UTC)**: first-touch latency after a fresh
  write is bimodal (~265 vs ~425 clk): each SM sees ~25% of 1 KB chunks as far; SMs form two groups (by SM id pattern
  0-1 / 8-13 / 16-17 ...) whose far quarters differ. Hot L2->SM bandwidth (1024 thr x 8 x 16 B in flight per SM, 128 KB
  per SM, REP 22 - REP 2): distinct per-SM data **7.0-7.9 TB/s** (53-60 GB/s per SM), all SMs reading the same data
  **13.4 TB/s** (101 GB/s per SM); per-SM lists of near-only chunks 7.05-7.10 TB/s = random 7.04-7.45. **The partition is
  not the distinct-data limiter: partition-aware placement closed.** The same-line advantage (one L2 read, many
  deliveries) is what multicast / lockstep x can exploit.
- **Intra-CTA dynamic unit claiming (scratch/dyn/dyn.cu toy: rd-like m=1 GEMV on random 12-bit-sized units, 16-row
  strips, d9 decode + mma.sync, no escapes; static per-warp K ranges vs warps pulling units from a smem counter)**:
  H100 looked good (pooler dynamic 15.94-16.16 = bare stream 15.87-16.16 vs static 16.38-16.42; o -0.13..-0.19; qkv
  +0.3..+0.6 worse). **H200 check 71ad2ec9fefc4d5e (scratch/dyn/probe_dyn.py, [dyn] lines, t = graph - trivial)**:
  pooler stream 11.42 / static 11.84 / dynamic 12.10; qkv 7.26 / 8.26 / 9.18; o 3.23 / static NW8 ST2 3.78 / dyn 4.22.
  **Dynamic loses on the H200 (claim round trip on each warp's critical path vs the faster stream): closed.** Useful:
  with the identical 144-CTA structure the bare qkv stream is 1.0 us faster than the static GEMV (pooler 2 CTAs/SM:
  0.42): qkv's excess is per-warp decode + mma latency at 16 warps per SM, not DRAM or imbalance.
- **probe_tq (H200 check bf99211d405747f6; scratch/dyn2/tq.cu toy, t = graph - trivial)**: qkv-gap decomposition at the
  rd structure (144 CTAs x 16 warps, ST1): stream 7.42, static 8.61, NE 8.58, no-mma 8.16, no-x 8.26, no-decode 7.81.
  K split over 2 CTAs per strip (no cross-CTA sum in the toy): **288 x 16 warps (KU 4) static 7.36 = stream + 0.16**
  (-1.25 us vs the rd structure), 288 x 8 static 8.00 / NE 7.87, 288 x 16 NE 9.12 (!). Pooler: 256 x 16 static 12.13,
  512 x 8 static 11.97 (stream 11.65-11.78), 512 x 16 13.02. o: 1024 x 8 static 3.62 vs the rd-like 512 x 8 ST2 3.90
  (stream 3.42-3.65). Warps per SM (latency hiding of the per-unit decode / mma) and CTA balance decide, not in-flight
  bytes (ST2 does not substitute for warps). Real rd needs 54-64 registers: 288 x 16 at OB 3 (42 regs) spills
  (H100 24-37 us tuner), so the testable real candidate is 288 x 8 = ('rd', 1, 1, 8, 2, code) (cluster pair).
- **sub_v114qs2 (scratch/runs31/mk_sub_qs2.py; check 571709788a5e4957)** = v113vee2 + ('rd', 1, 1, 8, 2, code) twins of
  every qkv / pooler m=1/8 rd candidate (+ owner-split OPT 4 and plain-step variants), 16-warp OB3 twins (spill;
  data only), unpooler m=1 offered the m=8 VEE rd winner (H100: 8.03 vs r8 8.16). Local: 9/9, all candidates pass
  the tuner's FP64 check; H100 tuner ties (qkv m=8 picks a pair twin 15.30 vs 15.33).
- **v114qs2 H200 check (571709788a5e4957, same-run tuner us)**: real rd cluster-pair twins at 8 warps only tie the
  current qkv picks (m=1 12.93 SWE-pair vs 12.96 VEE; m=8 12.99 vs 13.09); pooler pair twins equal or worse (17.25 vs
  17.28); 16-warp OB3 twins spill (40 regs + 56-152 B stack) -> 21-34 us. **unpooler m=1: rd VEE (1,2,8,4,274890489957)
  7.58 vs r8 7.70** (same run) -> offer it at m=1 in the next scored build. v114qs2 validated (9/9, candcheck 0,
  nearcheck PASS) but no >= 0.3% gain: not scored.
- **probe_tq3 (H200 check 8571c257d5314338; scratch/dyn3/tq3.cu = tq + cluster-pair DSMEM sum (mode 6) + VE-like
  post-loop pass (mode 7))**: qkv 288 x 16 no cluster 7.30 (stream 6.72-7.36); + cluster pair 10.27 (!), + pair + VE
  8.51; 288 x 8: 8.00 / pair 8.38 / pair + VE 8.90; rd-like 144 x 16: 8.64. **The 288 x 16 win exists only without a
  cluster launch** (cluster co-scheduling of 3 x 512-thread CTAs per SM breaks it), and the pair sum + escape pass eat
  0.4-0.9 us at 8 warps. A lean cluster-pair qkv kernel is not worth building; a K split needs a cluster-free
  reduction, or no split (8-row strips, W as the B operand: r8 style, closed earlier on registers).
- **probe_tq4 (H200 check fc08c591bedf44aa; scratch/dyn4/tq4.cu)**: 8-row half strips (W as A, rows 8-15 zero, no
  cross-CTA sum) at 288 x 16 warps, 40 regs (3 CTAs/SM): static 8.38 vs rd-like 16-row 144 x 16 static 8.22 (+VE 8.93
  vs 8.67); at 44 regs (2/SM) 11.55 (second wave). **The K-split toy's 7.30 came from fewer sequential unit round
  trips per warp (4 vs 8 at ST1) with 2x the warps, not from row count**: half strips keep 8 rounds -> no gain. Pooler
  half strips worse (13.7-15.7 vs 12.06).
- tq5 (H100 only, scratch/dyn5): cluster launch alone costs nothing (288 x 16: 9.34 vs no-cluster 9.60); the toy's DSMEM
  pair with a full cluster barrier +3 us, a global flag pair +1.4 us. rd's own pair (st.async + mbarrier waits alone) is
  cheaper (real (1,1,8,2) twins tie on the H200).
- **qkv m=1/8 plan (next H100 phase)**: the lever is 2 CTAs per strip (K halves) with 16 warps and <= 40 registers
  (3 x 512 threads / SM): toy 7.30 vs 8.6 at rd's structure (~ -0.7 us judge per shape after the pair sum and escapes,
  ~+0.6% overall if real). Routes: (a) lean rd step for (1,1,16,2,KUC 4) - per-k16-step decode + mma, no NE, VE / VEE
  escapes, st.async pair sum - verify SASS <= 40 regs, 0 spill; (b) uneven warp splits at S=2 (WK 12 / 10: 384 / 320
  threads, 3 CTAs/SM at <= 56 / 68 regs; needs a packer for uneven per-warp unit counts (step-major with padding) and
  uneven VE plans). Both judged only by same-run H200 tuner A/B. Ready for the next scored build: unpooler m=1 rd VEE.
- **LEAN rd (code bit 41 -> OPT 134217728; scratch/runs31/mk_sub_lean.py -> sub_v114lean.py)**: with VE escapes and no
  NE, each k16 step's decode is followed at once by its mma (x taken before the decode): (1,1,16,2) qkv at OB3 = 40
  registers, 0 stack (VEE + LEAN still spills). Exact (candcheck 0, nearcheck 0). **H200 check af6619cc8488435d (same-run
  tuner)**: qkv m=1 LEAN 288 x 16 12.7-13.0 vs picks 12.61-12.8; m=8 12.9-13.1 vs 12.67-12.70 -> tie / loss. The toy's
  288 x 16 advantage (7.30 vs 8.6) was relative to a toy baseline weaker than real rd: **qkv structure line closed**.
  Unpooler m=1 rd VEE 7.20 vs r8 7.49 (second same-run win) -> sub_v114b = v113vee2 + that candidate only.
- **v114b scored 1.5598 (ccce49ce645c4b27, CI 1.536-1.583) = v113vee2 + unpooler m=1 rd VEE**: unpooler m=1 judge 3.69
  (board run 4.01); small-m loads up (d1 1.7329 vs 1.7196, d16 1.6367 vs 1.6176, v1 2.1491 vs 2.1287) but this node was
  slow on m=128/256 (v32 1.2134 vs 1.2575: SGLang pooler m=256 29.28 vs 31.31 baseline swing, our qkv m=256 18.25 vs
  17.14). Board best stays v113vee2 1.5687;. The m=256 load swings +-4% between nodes (baseline included).
- **Session 28 summary (Oct 31 20:20-22:20 UTC)**: tested and closed on the H200: zs4 router (x ingest), L2-partition
  placement, intra-CTA dynamic claiming, half strips, cluster-pair 8-warp rd twins, LEAN rd at 288 x 16 (40 regs). One
  real gain: unpooler m=1 rd VEE (-0.3 us judge; in sub_v114b, the newest best code). Lesson: toy kernels (scratch/dyn*)
  overstate structural gains because their baselines are weaker than tuned rd; only same-run tuner A/Bs of real
  kernels count. Next H100 phase: (1) m=16 x ingress (pooler/unpooler/qkv: 64 MB of x vs 50 MB of W at WR 1; first
  unit lands ~1 us later than at m=1) - x shared per SM through smem rather than L1, or bigger row groups per CTA with
  the same register budget; (2) o m=1/8/16 end-of-stream processing (2 units per warp decoded after the last data);
  (3) router m=16/32 cluster-16 costs (0.57 us at m=8). All judged by same-run H200 A/B only.
- **probe_m16diag (H200 check 4334afb63524424a; scratch/runs31/mk_probe_m16diag.py; same-run, 301 reps)**: pick vs no-x
  (code bit 26, AB_NOX) / escape-free (bit 27) twins, tuner us: pooler m=16 rd VE 17.82: no-x -0.29, esc-free -0.29;
  qkv m=16 rd VEE (S 4) 13.41: -0.45 / -0.22; unpooler m=16 rd 18.40: -0.93 / -1.12; pooler m=8 VEE 17.41: -0.29 /
  -0.35; qkv m=8 VEE 13.34: -0.64 / -0.54; o m=16: twins slower (+0.38 / +0.90: codegen, ignore). **Escapes still cost
  0.2-0.5 us per small-m shape with VEE, x delivery 0.3-0.9 us.** WARNING: the escape-free twins pass the tuner's
  5e-3 tolerance and the tests (escaped weights are tiny), so the tuner PICKED them in this check (score 1.5825 is not
  legitimate). Escape-free / no-x / any inexact twin must never be in a scored build's CANDS (a lossy weight path is
  forbidden by the rules even when it passes the checks). The scored builds (v113vee2, v114b) contain none.
- **Plan: external escapes (EXT) for rd (next H100 phase, H200 judge)** - target the measured 0.2-0.5 us escape cost
  per small-m shape (~1% overall if ~80% of the escape-free gain survives). Same launch, extra escape CTAs dispatched
  first (lowest blockIdx): each takes a slice of the matrix's escape list (row, k, true bf16 w, decoded v), and for
  every token adds the two exact products (w x, -v x) with red.global.add into a persistent zeroed FP32 buffer [N][m],
  then fence + flag. Main CTAs run the escape-free loop (bit 27 path: no records, no VE pass); from mid-kernel on
  warp 0 polls the flag between units, loads its 16 rows x m corrections into smem, re-zeroes that slice, and
  atomically counts itself consumed (the last consumer resets flag and counter for the next call: nothing on the
  kernel's end path, no extra graph node). The CTA epilogue adds the smem corrections before the BF16 store. Probe-row
  exactness as VE (two exact products, FP32 order only). Short kernels (o m=1, unpooler slice ~3-4 us) may keep VE.
- EXT implementation notes: escapes (rows, cols, hb, lb) are what prepare already feeds plan_rd_ve; the main decode
  turns an escaped weight into v = bf16(((hb & 0x80) | b7v) << 8 | lb) with b7v = base4 & 0x7F (VE's pairof), so the
  buffer gets w x and -v x per token. Main path = the escape-free loop (code bit 27 -> OPT 1024, which also turns VE
  off). rd final store (sub_v114b ~line 3516): float4 v = (tok, rA), (tok+1, rA), (tok, rB), (tok+1, rB) with rA =
  (strip + r) 16 + (ln >> 2), rB = rA + 8, tok = 8 i + 2 (ln & 3): with a [N][8 MT] FP32 buffer the corrections of one
  store are two float2 loads. Restrict v1 to S == 1 or (S > 1, no OWNER: stores everything), MT <= 2, E escape CTAs
  (multiple of S) at blockIdx 0.. E - 1, main CTAs use blockIdx - E. MT = 1: the 32 storing threads are warp 0 (a
  __syncwarp guards the consumed count); MT = 2: warps 0-1 (named barrier).
- **EXT v1 built and exact (scratch/runs31/mk_sub_ext.py -> sub_v115ext.py; scratch/ext/exttest.py)**: rd code bit 42 ->
  OPT 268435456, 4 S escape CTAs at blockIdx 0.., control block via the esc pointer, mid-loop fetch by warp 0, flag +
  consumed protocol (the consumed atomic's result read only at the end, last consumer resets). exttest: every EXT
  candidate bit-exact over 16 consecutive calls (8 eager + 8 graph replays, x rewritten in place) incl. cluster-4
  variants; harness 9/9. **H100 tuner: far slower** (pooler m=1 24.6 vs 21.7, m=8 40-44 vs 22, m=16 70 vs 22, unpooler
  m=16 77, qkv m=8 27.6 vs 15.2): the escape CTAs walk each escape's m tokens with x loads serialized behind atomics
  (~50 dependent round trips per thread at m=16) and the main CTAs then block on the flag; warp 0's ld.acquire polls
  also stall a streaming warp. v2 to do: (escape, token) work items with batched independent x loads (all loads of a
  batch, then the reds), E ~16 CTAs, and a pipelined relaxed flag poll (load at step j, branch at j + 1, correction
  loads consumed at j + 2) so no main warp ever waits; judge on the H200 only.
- **EXT v2/v3 (scratch/runs31/mk_sub_ext2.py, mk_sub_ext3.py -> sub_v115ext3.py; exact x16 in exttest, harness 9/9)**:
  v2 = one escape per thread + pipelined warp-0 fetch (relaxed flag load -> cp.async -> consumed), CP == 0 only. H100
  cost split (scratch/ext/extcost.py on the debug build scratch/ext/sub_extdbg.py): escape-free twins = picks on the
  H100 (escapes cost ~0 there); EXT main side +0.4-1.9 us (dependent header loads), escape work at m=8 ~30 us (16 reds
  per escape on one 32 B row segment serialize). v3 = escape work by row (one thread per escaped row, exact products
  summed in registers, plain vector stores, no atomics, no consumer re-zeroing) + buffer offset in rs: H100 tuner pooler
  m=1 22.5-22.7 vs pick 21.8-21.9, m=8 23.2-23.4 vs 22.1, qkv m=1 15.6 vs 15.3-15.4, m=8 16.2 vs 15.2; short kernels (o,
  unpooler slice ~3-4 us) +3 us (the escape chain is as long as the kernel: keep VE there). Registers <= 64, no spill.
  Decision needs the H200 (escape cost 0.2-0.5 us there): check v3 EXT twins for pooler / qkv m=1/8 against the VEE
  picks (same-run tuner); if close, per-CTA timelines of the main-side overhead (suspects: escape CTAs taking main-CTA
  slots when the grid exactly fills the GPU, e.g. pooler 256 + 8 = 264).
- **v115ext3 scored 1.5638 (5313d01d075d42d0; validated 9/9, candcheck 0, nearcheck 0, exttest x16)**: H200 same-run
  tuner, EXT v3 vs picks: pooler m=1 17.8-18.0 vs 17.18, m=8 18.2-18.9 vs 17.28; qkv m=1 13.5 vs 12.86, m=8 14.6 vs 13.02,
  m=16 18.0 vs 13.44; o / unpooler slice +3 us. **EXT closed**: its own cost (extra full-size escape CTAs + the
  main-side fetch) is 0.6-1.7 us on the long kernels, above the 0.2-0.5 us escape cost it removes. Board best stays
  v113vee2 1.5687. Day total Oct 31: scored 10/10, checks 20/20.
- **sub_v116vei (scratch/runs31/mk_sub_v116.py) = sub_v114b + VEI + VEE twins** (code bits 33 + 38: records inline after
  unit 0, VE correction right after unit 0; VEP dropped where set) for pooler / qkv / o / unpooler m=1/8. Validated:
  9/9, candcheck 0 (all twins exact), nearcheck 0. H100 tuner: ties (expected). it costs nothing if the tuner rejects
  them.
- **Next escape design (VS, not built): in-step correction mma with the step's own x fragments.** Records inline after
  unit 0 (VEI layout, ER4 word: seq | lane << 8 | elem << 13 | hb << 18; the true low byte is already in lane L's unit
  registers). After a step's main mma (not before it: no BSSY loop between decode and mma, unlike the old ER4 patch),
  a warp-uniform loop over the records whose seq is this unit: lane L builds A1 = true w and A2 = -v at register
  (elem >> 1) & 3, half elem & 1, of k16 step st = elem >> 3 (other lanes zero), and two mma use that step's B
  fragments (uniform 4-way switch on st). No x gathers, no extra CTAs, no post-loop pass; cost when a unit has no
  escape: one uniform compare per step. Target: the H200 escape-free gap (0.2-0.5 us per small-m shape).
- **VS built (rd code bit 43 -> OPT 536870912, with VE + VEI; scratch/runs31/mk_sub_vs.py -> sub_v117vs.py)**: per unit,
  after its main mma, a warp-uniform loop over that unit's VE records (sorted by unit, inline after unit 0): lane L gets
  the pair (w, -v) in A register (row >> 3) + 2 ((col & 3) >> 1), the lanes of the escape's k column duplicate their own
  x of that step into the matching B register (perm layout: lane (row & 7) 4 + (col & 63) >> 4, step (col & 15) >> 2,
  half col & 1), one fused mma per escape. **candcheck: every VS twin bit-exact** (m = 1 / 8 / 16). H100 tuner: m=1/8
  ties the picks (escapes ~free on the H100); m=16 twins slow (MT 2 VEI builds at 122-124 regs, VEI + CP 2): dropped.
  sub_v117b = sub_v116vei + VS twins at m=1/8 (pooler, qkv, o, unpooler).
- **Bug caught by candcheck (fixed)**: the VEI inline-record unit stream is cached per weight layout (uk + "_vei"), so
  in a build holding both a VEI + VEE twin and a VS twin of the same layout, VS reused the VEE twin's unsorted records
  and dropped escapes (m=8 twins: max |diff| 2.4-3.4e-4). VS now has its own stream (uk + "_veis", records sorted by
  unit; both builders patched). Note the same cache key is shared by rx inline records (ER4 format) - never mix
  rx-inline and rd-VEI candidates of one layout. sub_v117b re-validated: 9/9, candcheck 0, nearcheck 0.

## Session 29 (Nov 1 2026, from 00:50 UTC)
- **A2A S=4 exchange for pooler m=128 (src/wqx_px2.cu = wqx_px.cu + ABL 128; injector scratch/a2a/swap_wqxp2.py,
  timelines scratch/a2a/tl.py)**: every CTA owns a token quarter, sends quarter ks^1 to its pair partner (DSMEM st.async)
  and the other pair's two quarters through L2 (plain FP32 stores, bar.sync + fence.acq_rel.gpu + flag, CUTLASS-barrier
  style), adds 4 contributions in rank order. Exact (onecand probe rows 0 diff). **Slower**: H100 tuner 30.9 vs the
  old LL R0 skew-2 wqxp 28.9 (lt 29.2, wqx64 25.7). Timeline (H100, us from first CTA): loop end 18.4 -> stores + fence +
  flags done 21.8 (3.3 us: the gpu-scope completion of 4 MB of L2 writes) -> L2 flags seen 22.8 -> end 24.8. The R0
  skew design hides that latency behind the readers' extra k-blocks; a symmetric pull exchange cannot. Confirms
  "S >= 4 split-K exchange >= 1 us worse than S = 2": pooler m=128 S=4 closed again (do not retry).
- **Judge evidence prune (scratch/route_judge2.py)**: pooler m=128 wqx64 (4,4,2) 1.200 x3 vs lt 3 1.249 x56; the
  in-prepare tuner prefers wqx64 by ~0.2 us (picked in v114b: judge 21.02 vs lt ~20.3). sub_v118 = v117b minus all
  wqx64 candidates (scratch/runs31/mk_sub_v118.py). Other multi-candidate shapes are judge ties.
- **More judge-evidence pruning in sub_v118** (scratch/runs31/mk_sub_v118.py DROP; candidates that lose when picked, each shape
  keeps a plain-VE fallback): pooler m=32 wq (1.479 x15 vs mq 1.496 x15), unpooler m=1 r8 (1.809 x25 vs rd VEE 1.897 x5),
  unpooler m=8 rd 25778192485 (1.801 x28 vs VEE 1.902 x12), o m=8 rd 12583141 (1.324 x11 vs VEE 1.363 x12). 95 -> 86 cands.
- rd MT=4 multi-strip at m=32 (scratch/m32rd/mk_m32rd.py: WR=4 S=2, WR=4 S=1, WR=2 S=2): H100 tuner pooler 24.8 vs mq 22.8,
  unpooler 24.1 vs wq 23.2, qkv 24.3 vs wq 17.5, ST=2 spills (51-53): closed (as Session 20's "rd WR=2/4 at m=32").
- **Where the top teams' ~5% probably comes from (by elimination, Nov 1)**: small-m kernels are within ~0.4-0.8 tuner-us of a
  pure stream (rdab), the pure stream is ~93.5% of HBM peak, m=128/256 have documented walls (smem 89%, S>=4 exchange,
  ingest, cluster co-residency 30 for size 4). The only lever big enough is weight BYTES at small m (a ~11-bit format with a
  fused decode <= ~1.5 int ops/weight and near-free exceptions): F11's 1.35% escapes and VL's 4.5 ops/weight both failed.
  Open problem; any new format idea must beat F11-without-escapes (pooler -1.0 us, qkv +0.4 us on the H200).
- **VS local-memory bug (found with -Xptxas=-v)**: v117b/v118's VS twins (rd code bit 43) had 16-64 B stack frames: the
  escape loop's x pick `for q: bx = (q == 2 s + kh) ? b[i][q] : bx` made nvcc keep the x fragments b[][] in local memory
  for the WHOLE kernel (MT=1 pooler / qkv: 16 B spill at the 64-reg cap; unpooler m=1/8 S=4: 32 B frame; MT=2: 64 B).
  Fix = select tree on literal indices (scratch/runs31/mk_sub_v118s.py -> sub_v118s.py): 0 B stack everywhere; H100 tuner
  VS twins 0.2-0.7 us faster than before (pooler m=8 22.8 -> 22.1, unpooler m=1 9.2 -> 8.5, qkv m=1 15.8 -> 15.3), now
  within 0.1-0.6 us of the VEE picks (H100 cannot see escape cost). sub_v118s validated 9/9, candcheck 0, nearcheck 0.
- Same class, smaller: VE pass `for (j0 = 0; j0 < ne; j0 += 8)` indexed vpx[(j0 >> 3) & 1] at run time -> 8 B frame in
  the VEP/VEE picks (o m=1/8 274890490085, unpooler m=1/8 274890489957; once per warp, after unit 0). Unrolled literal
  group loop in sub_v118t.py: 0 B stack in every rd candidate. **Audit rule: build with -Xptxas=-v and grep "stack
  frame" for every CANDS kernel before an H200 run** (current routes other than rd: none).
- m=16 escape twins (scratch/runs31/mk_sub_m16vs.py): VS at MT=2 (before the fix) 13.5-39 us vs 10-22 (local memory);
  VEI+VEE ties / +0.2..1.1 us: not added.
- **mq VS (scratch/runs31/mk_sub_mqvs.py, ABL 4096 with ESC)**: escapes as a correction mma after the k-block's main mma
  (instead of patching A between decode and mma); exact (candcheck 0), 0 B stack; H100 slower: pooler m=32 22.9-23.0 vs
  22.6-22.7 (2nd round), unpooler m=16 22.4-22.5 vs 22.1-22.2. Not shipped. mq escape cost (H100 diag): pooler m=32 0.42,
  pooler m=16 0.61, unpooler m=16 0.16-0.19 us; the H200 numbers come from probe_mqdiag.
- sub_v118u = v118s + pooler m=16 VS / VEI+VEE twins (H100: VS 21.8-22.5 vs VEE 22.2, tie): validated 9/9, candcheck 0,
  nearcheck 0.
- **PL = wqxp R0 cross-pair exchange as plain FP32 + one release flag per warpgroup (src/wqx_px2.cu ABL 512; built with
  scratch/a2a/swap_wqxp2.py "pooler:128:4:3:4:134616576:SKEW")**: writers (pair 1, fewer k-blocks) store their pair sums
  k-major (512 B per warp instruction), bar + fence.acq_rel.gpu + st.relaxed flag = call epoch; readers (pair 0) poll one flag
  and read 32 KB instead of 64 KB of LL words. Exact (probe rows 0 diff, m=128 / 100 / 77). H100 tuner (2 runs): PL skew 2
  27.8-28.0, skew 3 28.1, skew 1 28.3-28.6, LL R0 skew 2 28.7-28.9, lt 29.0-29.3. H100 timeline: readers' post-exchange
  epilogue 2.05 vs 2.4-2.6 us (LL); writers spend ~1.8 us on stores + fence (hidden by the skew). Refinement in the
  current src/wqx_px2.cu: readers poll + load the writer sums BEFORE waiting on the partner's DSMEM data (old = wqx_px2_pl1.cu).
- **VEB closed (Nov 1 ~04:30 UTC, src/wqx_px2.cu ABL 8192)**: batched post-loop escape correction for wqx/wqxp. First
  build was inexact (6 of 128 escapes, nondeterministic): the sub-block loop rewrote the RS A registers (Ac) while the
  previous async wgmma could still read them (WAR; PTX: A-fragment registers are undefined until wait_group) -> wait<0>
  per sub-block, then exact (dbg_veb2 4 reps 0 bad, onecand probe diff 0). H100 timeline (scratch/a2a/tl.py, stamps
  5/9/10/11): loop unchanged (unpooler loopdone 17.92 both), correction +2.3 us median / +4 us max (vst[32] in local
  memory: 64 B stack, tile build ~1.3 us + per-sub-block wgmma waits ~1 us). Decisive: **compute-only (NOW, ABL 32)
  H100 loops**: unpooler base 9.22 us (first 1.28 -> loopdone 10.50), VEB 9.48, escape-free 9.22 (loopdone 10.24);
  pooler PL 9.21 / VEB 9.73 / escape-free 9.08. The wqx/wqxp RS loop already runs at ~95% of tensor peak compute-only
  and the in-loop patch costs <= 0.26 us: nothing for VEB to win even with a free correction. (The m=128 H200 loss vs
  compute-only is memory/smem interference: ~144 B/clk of smem traffic needed vs 128.)
- **L2H: emulating the H200 m=128 regime on the H100 (Nov 1 ~06:00 UTC; src/wqx_px2.cu -DWQX_L2H, diagnostic)**: every
  CTA streams CTA 0's W chunks (L2 hits): full TMA + smem + compute traffic, no DRAM bound (wrong output). H100 TL
  (scratch/a2a/tl.py) unpooler m=128 wqxp S=2: base loopdone 12.29-12.54 / end 13.82-14.08 (ctime 14.1); compute-only
  (NOW) loop 9.5 / end 11.8; **escape-free (ABL 67108864) loopdone 11.52 / end 13.06: in-loop escape handling costs
  ~0.8-1.0 us once memory and compute overlap** (only 0.26 us compute-only). Pooler m=128 PL skew 2: base end 16.26-16.51
  vs escape-free 14.85-14.98 (-1.4..-1.7 us). The H200 judge regime looks like L2H (wqx loop ~12.9 us there).
  VEB with the in-loop stash anywhere (right after the commit, or at the end of the step, local or register stash):
  loop as slow as base or slower (12.80-13.06); VEB with no stash (WQX_VEB_NOSTASH, diagnostic): loopdone 11.52 =
  escape-free. => any escape work by the consumer warps inside the loop costs ~1 us; the x values must come from
  outside the loop. VEB v3: cp.async 4 B gathers of the escape x pairs (token row t) from global x into the idle
  receive area right after the two peeled steps (no registers, so no wgmma.fence waits), consumed after the loop;
  consumer warps' first cluster arrive moved after the correction (the partner may fill the receive area only then).
- **Cluster-barrier rule (VEB v3 deadlock, Nov 1)**: consumer warps skipping the kernel-start barrier.cluster.arrive
  (arriving only after the loop) while the producer warps arrive and then EXIT inside the still-pending phase hung
  every launch (dbg timeout, GPU exclusive). Fix: keep phase 0 = everyone's early arrive; add a phase 1 among the
  consumers (barrier.cluster.wait for phase 0, then arrive) and let the epilogue's existing wait cover phase 1 (as FCS
  does after the producers exited). Exact and no hang.
- **VEB v3 (cp.async gathers from global x) LOSES BIG**: exact (onecand diff 0, dbg 0 bad), but H100 ctime unpooler
  m=128 31.0 us vs 20.3 (wqxp base) / 20.1 (wqx), pooler PL 34.6-34.9 vs 22.7; under L2H the loop itself is 2.2 us slower
  (loopdone median 14.7, max 17.7 vs 12.5). Cause: every escape gather touches 128 token rows = 128 random 32 B sectors of
  x, issued while x is still cold in DRAM (~3-8k scattered sector reads per CTA next to the weight stream). Rule: never
  gather scattered x columns from global memory in the m=128 kernels; take them from the TMA'd x tiles. Next (v4):
  the x PRODUCER warp copies the escape columns out of each landed x ring slot into the receive area (it controls the
  slot's reuse; ~6 LDS/STS per lane per chunk), signals a stash mbarrier, joins cluster phase 1, exits; consumers do
  no escape work in the loop.
- **VEB v4-v6 (Nov 1 06:10-07:20 UTC, all exact; H100 L2H TL + real-DRAM ctime, unpooler m=128 wqxp S=2)**:
  stash warp 11 copying escape columns out of landed x slots (third xempty arrival). Diagnostics: gating alone
  (NOCOPY) = escape-free loop; LDS-only +0.5 us median, STS-only ~0, full LDS->STS chain +1.3 us (the warp's dependent
  per-escape LDS->STS latency delays its xempty arrival -> x starvation). Batched per-chunk list (host words 136-264:
  CTA escapes sorted by k-block + per-k-block starts): loop = escape-free (loopdone 11.78 vs base 12.42-12.54).
  Correction: consumer select chains 1.3-1.8 us; precomputed A tables (w / -v halves, LDS.128 + 2-4 RS wgmma on
  32B-swizzle B tiles, make_desc32) ~0 us, but zeroing 32 KB at start delayed the first k-block ~0.5 us, zeroing at
  the stash warp's tail made consumers wait ~0.5 us on stbar; the receive-area guard (cluster phase 1, or a
  per-warpgroup remote-mbarrier rfree handshake) adds 0.25-0.6 us. Best end-to-end: L2H end 14.34 vs base 14.08;
  real H100 ctime +0.7..+2 us. Every variant re-pays the ~0.75-1 us it removes from the loop.
- **Existing patch variants under L2H (wqxp unpooler m=128 S=2, Nov 1 07:40)**: base end 13.82 (loopdone 12.29); EC
  14.08; EV 14.08; EV+JT 14.34; escape-free 13.57 (loopdone 11.78); **EQ (ABL 4194304) HANGS with the LF pipeline in
  wqxp (rc 124 at 150 s)** - never put EQ in candidates. L2H run-to-run noise is ~0.25-0.5 us on the end time (tick
  0.26 us): the in-loop escape cost is 0.5-1.0 us on loopdone but only 0.25-1.0 us end to end. VEB line closed on the
  H100; reopen only if tonight's H200 [diag] escape-free twins (probe_mqdpl: wqx unpooler / PL pooler m=128) show
  >= 1 us.
- **Nearby shapes vs SGLang (Nov 1 ~07:50, H100, scratch/a2a/nearby_vs.py <sub> layer:m ...)**: v118u at m = 2..200
  is at or above SGLang everywhere except **qkv_gate m=33..76 on dg (128-token tiles)**: ratio 0.82 (m=33), 0.85 (40),
  0.89 (48), 0.92 (64), 0.97 (72); crossover ~m=78 (80: 1.02, 100: 1.11). Guard added to kernel_fn of sub_v118u /
  sub_v118v / probe_mqdpl / probe_smtl: dg for qkv only at m >= 77 (else SGLang's own x @ W^T path). Scored shapes
  unchanged; nearcheck qkv m=33/40/76/77/100 PASS, harness tests 9/9.
- **PL skews (H100, Nov 1 ~08:00)**: ctime pooler m=128 PL skew 2 22.53-22.88, 3 22.75-22.85, **4 22.46-22.78**, 5 22.91-23.23,
  6 22.88-22.91 vs lt 23.36-23.58; L2H ends 17.28 / 16.90 / 16.26 / 16.51 / 16.26 (noisy run). Skew 4 added to probe_mqdpl
  and sub_v118v (exact, nearcand m=65/100/127/128 PASS); PL at off-bucket pooler m=33..127 is 1.09-1.25x SGLang.
  Re-validated both files: 9/9 tests, candcheck pooler/unpooler bad 0 (scratch/runs31/val_final1.log).
- **o m=128 on wqxp S=2 (12-bit, 128-row tiles, 8 k-blocks per CTA)**: exact, but H100 ctime 7.84-8.03 vs og 6.66-6.91;
  L2H end 5.89 (escape-free 5.63). Start + pair exchange dominate an 8-k-block loop. Closed.
- **PL critical path (H100 L2H per-rank TL, skew 2)**: readers (ranks 0/1) loopdone 13.57, sent 14.08, recvP 15.62, end
  16.90; writers (2/3) loopdone 12.29, sent 12.54-12.80, recvP (pair DSMEM) 13.57, end 15.87: the writers' 32 KB of
  st.global.cg + bar + fence.acq_rel.gpu + flag take ~2.3 us (~14 GB/s per SM; the old LL writers moved 64 KB of LL
  words without a fence in ~1.8 us), and the readers spin on that flag ~0.5-1 us. Testing cheaper releases
  (WQX_PLREL 2: one st.release.gpu flag store; 3: per-thread red.release.gpu.add counter, reader waits for 128 ep).
- **PL epilogue variants (H100, Nov 1 08:20-08:40; macros in src/wqx_px2.cu, default off)**: WQX_PLREL=2 (st.release.gpu
  flag instead of fence.acq_rel + st.relaxed): identical (writers end 15.62-15.87, ctime 22.6-22.9). WQX_PLREL=3 (per-
  thread red.release.gpu.add counter, reader waits 128 ep): much worse (readers wait ~6 us; ctime 26.7-27.4). One fence
  per warpgroup is the cheapest release. WQX_FCS_EARLY (S >= 4: FCS arrive right after the CTA's own receive wait, wait
  at exit): readers' post-recvP 1.3 -> 0.5 us relative to loopdone in L2H, but end-to-end within noise (ctime 22.8-23.3
  vs 22.8-23.2). PL stays as is; skew 2 vs 4 within noise on the H100.
- **rd vpx local-memory bug (Nov 1 ~08:55 UTC; same class as the VS select fix)**: ptxas -v audit of the full v118u
  extension: 25 kernels with stack frames/spills; the VEE+VEP and VEI+VEG rd kernels had 8-16 B frames because the VE
  pass read the gathered x array with a runtime index (`vpx[(j0 >> 3) & 1][i]`, j0 = runtime loop over records), so
  vpx lived in local memory and **every VEP gather store waited for its DRAM x load** (the gather was meant to be
  fire-and-forget, consumed after unit 0). Affected picks: o m=1, o m=8, unpooler m=1, unpooler m=8 (all VE+VEE+VEP),
  plus VEP candidates at qkv / pooler m=1/8. Fix: static select `((j0 >> 3) & 1) ? vpx[1][i] : vpx[0][i]` in the
  embedded rd source of sub_v118u / v118v / probe_mqdpl / probe_smtl and src/rd.cu: 25 -> 14 flagged kernels (left:
  unused rrc / r8 / sk16 / old OPT 1/9/65 configs, and OPT 16789513 (a qkv m=1 VEE+VEP+NE candidate, not the pick) now
  spills 4 B). Exactness + before/after timing: scratch/a2a/t_vpx.log.
  vpx fix result: candcheck (o / unpooler / pooler / qkv) bad 0; H100 ctime same-session old vs new: o m=1 VEE+VEP
  4.13-4.16 vs 4.26-4.29 (non-VEP twin +0.07 too: drift), o m=8 4.13-4.19 vs 4.03-4.10, unpooler m=1 2.40-2.43 vs
  2.53-2.62, m=8 2.46-2.56 vs 2.53-2.56, qkv m=1 VEP 10.14-10.43 vs 9.92-10.27: no measurable H100 effect (the stalled
  gather overlapped the warp's first DRAM wait). Kept (exact, no local memory); tonight's 4 builds re-tested 9/9.
- **Nearby-shape sweep #2 (v118u with the qkv guard, H100, 80 shapes: m in 3..240 off-bucket x 5 layers)**: worst ratio
  vs SGLang 0.98 (pooler m=136 / m=36 / m=90, qkv m=36: all on SGLang's own path = noise); nothing slower than SGLang.
  Paired same-process A/B (scratch/a2a/ab_two.py, 201 alternating pairs): old - new vpx = -0.06 (o m=1), 0.00 (o m=8),
  0.00 (unpooler m=1), +0.06 (unpooler m=8), -0.10 us (pooler m=8): neutral on the H100. ab_two.py is the tool for
  small paired A/Bs between two builds (removes session drift).

## Session 31 (Nov 1 2026, from ~09:50 UTC): cluster policy, token halves, PFA
- **Cluster scheduling policy (cudaLaunchAttributeClusterSchedulingPolicyPreference) for the zck router (scratch/clpol/)**:
  occupancy query: LoadBalancing raises co-residency only for multi-CTA/SM shapes (3 CTAs/SM: cluster-16 35 -> 37,
  cluster-4 154 -> 162); 1 CTA/SM unchanged (cluster-4 = 30). Paired A/B (ab_two.py, H100): Spread m=8 -0.10 / m=32 +0.16 us,
  LoadBalancing m=8 +0.03 / m=32 -0.19 us: noise level (+-0.2). Closed.
- **TH = m = 32 as two m = 16 token halves (rd_run code bit 50: grid.y token tiles, x / out / m shadowed by blockIdx.y;
  scratch/runs31/mk_sub_v119th.py)**: exact path, but o m=32 H100 ctime 9.2-10.1 us vs ol 5.9-6.2: doubling the CTAs and
  the W L2->SM traffic costs far more than the m=16 kernel saves. pooler / unpooler / qkv m=32 would double 30-70 MB of
  x + W traffic as well. Closed (review idea 2).
- **PFA (rd code bit 44 -> OPT bit 30: each warp issues prefetch.global.L2 for every line of all its units right after
  its prologue loads; scratch/runs31/mk_sub_v119pf.py, 17 twins)**: exact path, **much worse on the H100** (ctime, same
  process): qkv m=1 9.7-9.8 -> 11.6-12.1, m=8 9.7 -> 12.5, m=16 10.1-10.2 -> 12.8-13.0, o m=1 4.2 -> 5.3-5.4, o m=8 4.2 ->
  5.5-5.6, unpooler m=8 2.6 -> 3.0-3.2 us: as the older rolling L2 prefetch (Session 11). ncu has no counter permission
  here (ERR_NVGPUCTRPERM), so double fetch vs queueing is unresolved. H200 timeline probe scratch/runs31/probe_pfa.py
  (builder mk_probe_pfa.py: [rdtl] pick vs PFA twin) kept as a low-priority check only.
- **OW (wqx ABL 1024, S=2 one-way skewed pair exchange; scratch/runs31/mk_sub_v119ow.py)**: gives up SKEW k-blocks
  (wqg_starts(KB, 2, CL=1, skew)) and st.async's its whole FP32 tile (32 KB per warpgroup) into a 64 KB receive area of,
  which adds both token halves and TMA-stores all 128 tokens (FCS keeps alive). Exact (tuner check). Needs 64 KB of
  receive space: (4,3) CH2 overflows smem, so tested at (4,2) CH2 / (3,2) / (5,6) CH1. Bug found on the way: the host
  WQXL macro recomputes Geo (RB) and must match the kernel. **H100 ctime: loses at every skew** vs the same rings with
  the symmetric exchange: (4,2) sym 20.35-20.54 vs OW skew 0 21.76-21.95 / 2 20.77-20.86 / 4 21.41-21.54; (5,6) CH1 sym
  19.58-19.90 vs OW 2 20.32-20.51 (64 KB one-way DSMEM +'s doubled epilogue, and the skew is not free: 64 SMs cannot
  keep the stream at full rate). Closed. Side result: **(5,6) CH1 (ABL 134352896) beats the deployed (4,3) CH2 pick by
  0.3-0.5 us on the H100** (20.13-20.38) -> CH1 ring sweep for the H200 tuner. H100 [rdtl] of probe_pfa (local run.py):
  PFA destroys the step order: qkv m=1 first unit median 2.56 -> 5.89 us (every unit of every warp requested at t = 0,
  so a warp's unit 0 lands at a random point of the whole 28 MB stream), end max 10.50 -> 13.06; o m=1 first 4.10 ->
  5.12, end 4.86 -> 5.63. Mechanism = request reordering (+ possible L2 partition thrash for 28 MB). Any whole-stream
  prefetch must preserve the step order (prefetch only a few steps ahead).
- **Per-SM stream speed (scratch/smspeed/smspeed.py; 132 CTAs x 512 thr, 1 per SM, equal work, 50 MB step-major,
  40 cold-L2 runs, per-SM end vs run median)**: H100 run 1: LDG spread (max - median) 1.44-1.66 us, per-SM means
  -0.4..+0.6, split-half r 0.59-0.66; TMA 48 KB x 2 slots spread 0.99 with SMs 124-131 consistently +0.7-0.8 (r 0.98);
  TMA 24 KB 1.25. **Run 2 (40 min later, inside probe_pfa's prepare): LDG spread 1.31, means -0.31..+0.27, r 0.42;
  TMA48 0.70 (slowest +0.25: different SMs, not 124-131); TMA24 0.93, r 0.30.** => the per-run max is mostly random
  per-SM noise (std 0.4-0.6 us); the structural part is small and not stable over time on this H100, so an
  SM-aware (%smid table) work assignment would gain <= ~0.2 us here. Stable: big TMA chunks have a ~0.5 us smaller
  tail than LDG streams. H200 numbers: [smsp] lines of tonight's probe_pfa check.
- **Literature check (Nov 1, web)**: "Approaching Shannon Bound with Lossless LLM Weight Compression" (arXiv 2606.15789,
  tile rANS decoded by one producer warp into smem, fused with GEMM): explicitly decoder-bound at small batch, degrades
  to decode-then-GEMM there; gains come from bigger batches (memory footprint), not batch-1 speed. ZipServ (ASPLOS'26,
  TCA-TBE ~11.3 bits, 3-bit codes for 7 exponents + fallbacks), NyoomFloat12 (12-bit fixed, escapes, 13-op decode),
  Cloudflare Unweight (Hopper, exponent-only / palette pipelines, ~22% smaller): all at our 12-bit d9 level. Nothing
  faster than our decode for the H200 small-m regime; the format line stays closed.
- **VEF (rd code bit 45 -> OPT bit 25, with VEE: the VE pass before the main loop; scratch/runs31/mk_sub_v119vf.py)**:
  exact, **worse on the H100** (ctime): o m=1 3.8-4.2 -> 4.5, o m=8 3.9-4.35 -> 4.7-4.9, unpooler m=1 2.7 -> 3.2, m=8
  2.8 -> 3.3, qkv m=1 9.8-10.0 -> 10.4-10.6, pooler m=1 tie. The pass blocks the warp on its escape records, which come
  from a separate allocation and are served late (DRAM row hits of the weight stream go first), so unit 0 waits
  behind them. Escapes can only be corrected once records ride with the units (VEI); closed.
- **PLT (wqxp ABL 512 | 128: PL writers publish their pair sum by one TMA bulk store per warpgroup from their own
  receive slots + bulk wait + fence.proxy.async.global + st.release flag; saved as scratch/a2a/wqx_px2_plt.cu, src
  reverted)**: exact; H100 ctime ties PL (skew 2 22.91-23.23 vs 22.91-22.94; skew 4 22.98-23.26 vs 23.14-23.42; lt
  24.1-24.2). L2H per-rank medians: skew 2 writers end 16.13 (PLT) vs 15.62 (PL) -> the bulk store publishes no faster;
  skew 4 the writers' publish (end 14.6) is off the critical path either way. **PL critical path in L2H = readers:
  loopdone ~14.3 -> in-pair DSMEM exchange ~1.3-1.5 us -> writer sums + adds + store ~1.3 us -> end ~17.0-17.4**, i.e.
  ~2.8 us of S=4 epilogue vs ~0.5 for an ideal reduction. Closed (PLT); the reader epilogue is the remaining PL cost.
- **FCS relaxed (src/wqx_px2.cu -DWQX_FCS_RELAXED): the wqxp final cluster barrier (keep-alive until the partner
  received this CTA's st.async data) arrives .relaxed instead of .release.** ECLK under L2H (PL skew 4, clock64 per
  phase, median): readers' store + FCS phase 1725-1952 -> 668-815 clk, writers' 939-1008 -> 248-252 clk, reader total
  5219-5295 -> 4168-4214 clk (~-0.55 us). H100 ctime PL skew 2 / 4: 22.21-22.40 / 22.18-22.27 vs ~22.9 before (lt
  23.9-24.1). Same lesson as dg's comment ("a release here costs a GPU-scope MEMBAR under full memory load"): the
  .release arrive waits for this thread's earlier global stores (writers: 32 KB of staging) to be acknowledged. Safe: the
  partner arrives only after its receive mbarrier saw our data. Among the scored kernels only wqxp had a release
  cluster arrive (mk / wqx64 also do, unused). Scored candidate **sub_v119c** = v119a + regenerated wqxp section
  (current src, PLT reverted) + -DWQX_FCS_RELAXED.
- ECLK under L2H for the S=2 pair epilogue (wqxp unpooler m=128 (4,3,2,134615040), no FCS; proxy for the deployed wqx):
  cluster wait 67, st.async issue ~600 (32 KB at ~53 B/clk = DSMEM send bandwidth), receive wait ~670-740, adds ~285,
  tile + bar ~290, TMA store + read wait ~500; total ~2630-2760 clk (~1.4 us). Bandwidth-bound, no release stall: no
  cheap fix (FP32 partials cannot shrink).
- DSW (wqx ABL 16777216: stmatrix tile + per-warp 16 B global stores, no TMA store / read wait) for unpooler m=128:
  H100 ctime ties (4,3) CH2 19.97-20.22 vs 19.90-20.19; (5,5) CH1 19.74-19.81 vs 19.55-19.84. Not added.
- PL skews with the relaxed FCS (H100 ctime, sub_fcsr): skew 2 22.08-22.21, 3 22.24-22.43, 4 22.27-22.50, 5 22.59-22.75,
  6 22.53-22.59 vs lt 23.65-23.87: skews 1-4 (as in v119d) cover the optimum; PL ~6.5% under lt on the H100.
- **rd cluster scheduling policy (rd_run code bits 46 LoadBalancing / 47 Spread on CS > 1 launches; mk_sub_clp.py)**:
  every cluster-4 rd launch (qkv m=16 (2,1,4,4), unpooler m=1/8 (1,2,8,4), qkv m=1 (1,1,4,4)) runs on 124 of 132 SMs
  (H100 and H200 timelines). Paired A/B (scratch/a2a/ab_cands.py: two candidates of one build, 201 alternating pairs):
  unpooler m=8 default - LB +0.03, - Spread +0.03 us; qkv m=16 +0.10 / -0.06 us: noise. Closed.
- Unpooler slice (m=1/8, 6.3 MB; judge 3.94/4.07 vs stream floor ~3.07, H200 TL: cluster-4 reduction ~0.25-0.5 us +
  CTA spread): CS=2 twins of the CS=4 VEE pick (scratch/runs31/sub_v119cs2.py), paired A/B (ab_cands, H100): (1,2,16,2)
  +0.03 (m=1) / +0.13 (m=8) us slower; (1,2,8,2) (4 units per warp) +1.5 / +1.7 us. CS=4 stays.
- FCS relaxed + early arrive (WQX_FCS_EARLY's arrive now honors WQX_FCS_RELAXED): L2H ECLK skew 2: readers' store+FCS
  750 -> 500 clk but receive wait +350 (totals 4586-4654 vs 4534-4552); paired A/B (ab_two, H100 normal mode): skew 2
  0.00, skew 4 relaxed-only faster by 0.16 us. Keep relaxed only (as in sub_v119d).
- **VEH (rd code bit 48, host only: VE records as a block right before the weight units in ONE allocation;
  scratch/runs31/mk_sub_v119vh.py on sub_v119vf)**: paired A/B (ab_cands, H100) vs the VEE pick: o m=1 VEH alone 0.00,
  VEF+VEH +0.35 us slower; o m=8 VEF+VEH +0.32; unpooler m=8 +0.67; qkv m=1 VEH +0.16, VEF+VEH +0.42. Records placement is
  not what blocks a pre-loop VE pass: its x gather is a dependent read of x, which is itself cold in DRAM at kernel start.
  The correction can only run once the warp's own x fragments are in (VS / VEE). Closed.

## Session 32 (Nov 1 2026)
- Window start: all three 16:00:30 checks got HTTP 429 ("too many submissions; retry in a minute": a rate limit shared by
  the account's projects, which all launch at 16:00). New launcher scratch/runs31/launch_retry.sh (h200run.sh + retry on
  429). Use it for every window launch.
- **v119d_chk (45f8e18bb2bb4be4) 1.5734**: 26 of 30 shapes above the history median (fast node + v114-v118 fixes). Tuner:
  pooler m=128 lt L3 23.42 / L1 23.42 vs PL (relaxed FCS) skew 1/2/3/4 24.3/23.7/23.9/23.9 -> lt; unpooler m=128 CH2 (4,3)
  21.41 vs CH1 (5,5) 22.08 / (5,6) 22.02 -> CH1 lost. Loads d1 1.722 d16 1.622 d32 1.497 v1 2.200 v16 1.320 v32 1.250.
- **v119d_s scored (f2dc8fd878ec40b1) 1.5663** (same routes as the check; node noise): board best stays v113vee2 1.5687.
- **mqdpl (e88104f8b347414b) 1.5742**, PL with the RELEASE FCS (tuner 24.3-24.9 vs lt 23.5). H200 [pltl] medians: first
  k-block 2.30-2.82 us; readers loopend 15.87-16.38, sent +0.26, recvP 17.66-17.92, end 18.94; writers loopend
  13.57-14.59, recvP 14.85-15.62, end 16.38-17.66. Readers wait ~1.3-1.5 us after their own exchange for the writers'
  L2 data; ~3 us of S=4 epilogue after the readers' loop. [diag] H200: PL escape-free -0.70 us, no-x -0.70; wqx unpooler
  m=128 escape-free -0.45, no-x -0.77; pooler m=32 mq escape-free -0.26; pooler m=16 -0.32; unpooler m=16 -0.16. (Below the
  1 us bar set for reopening VEB.)
- **pfa (95f06f489e424d48)**: PFA twins lose on the H200 too (qkv m=1 16.7 vs 13.0 tuner): closed. [smsp] H200 per-SM
  stream speed: LDG 50 MB spread 1.34 us, split-half r 0.37 (random); TMA48 spread 0.70, r 0.81 but the slowest SMs are
  only +0.13..+0.27 us (a FAST group at -0.65 exists, useless); TMA24 r 0.18. No slow-SM group >= +0.5 us: SM-aware rd closed.
- **smtl (3848503fc45348ee)** H200 per-SM end times: pooler m=1/8 flat (rho 0.09 / -0.20, max - median 0.25-0.5 us);
  **qkv m=1 and m=8: CTA end median 7.17, max 8.19; the slowest SMs are the 12 SMs holding two of the 144 CTAs
  ([0, 2, 4, 6, 124..131], top-12 overlap 11-12/12)**: a structural ~1 us tail on qkv m=1/8 (qb3 balance lost earlier).
  o m=1 flat (3.33-3.58).
- **ALU headroom probe (scratch/runs31/mk_probe_stress.py -> probe_stress.py; H200 check c3c3c36023234141, 1.5703)**: rd code
  bits 49 / 50 (OPT 26 / 27, diagnostic) add a dependent SHF / LOP3 / IADD / PRMT chain of STRESS = 8 / 16 / 24 ALU ops per
  8 decoded weights (folded into hg through a runtime zero; twins bit-exact). Tuner us vs base (+8 / +16 / +24):
  qkv m=1 +1.38 / +2.88 / +4.64; qkv m=8 +0.42 / +1.86 / +3.36; qkv m=16 +0.93 / +2.21 / +3.42; pooler m=1 0.00 / +0.35 /
  +0.48; m=8 +0.22 / +0.64 / +1.09; m=16 +0.45 / +1.86 / +3.71; o m=1 +0.19 / +0.32 / +0.51; o m=8 +0.13 / +0.26 / +0.64;
  o m=16 +0.58 / +1.09 / +1.31; unpooler m=1 +0.22 / +0.58 / +0.93; m=8 +0.13 / +0.51 / +0.80 (H100: about half).
  **The H200 small-m rd loops are ALU/latency-sensitive, not purely stream-bound**: +1 op per weight already costs up to
  1.4 us (qkv m=1: the 12 doubled SMs). A mixed 11/12-bit format (~11.3 bits, -5.7% bytes, ~+2 ops per weight of
  decode) would lose everywhere: format line closed for good. Conversely, REMOVING ALU work from rd should pay,
  most on qkv m=1/8/16, o m=16, pooler m=16.
- rd qkv m=1 pick SASS (rd<1,1,16,1,..,16789505>, CP=2 cp.async ring): ~86 instructions per 1024-weight unit = decode 36
  (per k16 step: SHF + 2 LOP3 + 2 IMAD.IADD (the base add runs on the FMA pipe) + 4 PRMT), ~20 address / predicate ops
  for the next unit's cp.async + x LDG (64-bit IMAD.WIDE recomputed from n * sstride), 8 IMAD.MOV (x fragments copied
  from the prefetch registers every iteration), LDC of base4 every iteration, 3 LDS + 3 LDGSTS + 2 LDG, 4 HMMA, loop 3.
- **FUN / UN2 (scratch/runs31/mk_probe_fun.py, rd code bits 51 / 52 -> OPT 28 / 25: the KUC unit loop fully unrolled /
  unrolled by 2; H200 check c0ce1330a27f46d7, 1.5818 = fast node, v119d routes)**: FUN spills at the 64-register cap
  (STACK 16-32 on qkv m=8/16, pooler m=8) and loses on the H200 (pooler m=1/8/16 +0.22/+0.35/+0.22, qkv m=1/8 +0.58).
  **UN2 (no spills) is neutral to slightly better**: pooler m=1 -0.19, qkv m=1 -0.19, o m=8 -0.10, o m=1 / unpooler m=1 /
  qkv m=16 -0.06, others 0.00 (tuner us, 401 interleaved reps). H100: UN2 +-0.1 except qkv m=8 +0.48.
- **Stress types (scratch/runs31/mk_probe_stress2.py; H200 check 8efb7fb949914710, 1.5803)**: +16 extra ops per 8 weights
  (= +64 instructions per 1024-weight unit, base loop ~86): dependent ALU chain / dependent IMAD chain (FMA pipe) / 4
  independent ALU chains, tuner us: qkv m=1 +3.94 / +3.52 / +4.58; qkv m=8 +2.72 / +2.30 / +3.49; qkv m=16 +3.04 / +2.11 /
  +3.49; pooler m=16 +2.53 / +1.95 / +3.68; pooler m=8 +0.83 / +0.77 / +1.41; pooler m=1 +0.42 / +0.61 / +0.51; o m=16
  +1.12 / +0.90 / +1.25; o m=1/8 +0.3..0.8; unpooler m=1/8 +0.4..0.8. **Independent >= dependent and IMAD ~70-90% of ALU:
  the H200 small-m rd loops are ISSUE-bound** (qkv m=1 time grows ~0.6x the instruction growth). Every instruction per
  unit counts: x-fragment register copies, 64-bit index math, predicates, constant reloads, the base add.
- **UN2 / LEAN (scratch/runs31/mk_probe_lean.py; LEAN = code bit 53 -> OPT 30: the loop's next-unit W / x loads from
  running pointers; H200 check d302c5cf3500429b, slow node 1.5636)**: LEAN cuts the qkv m=1 loop 86 -> 75 instructions
  per unit. Tuner us vs base, UN2 / LEAN / UN2+LEAN: qkv m=1 -0.35 / -0.38 / -0.38; qkv m=8 -0.22 / -0.26 / +0.13; qkv m=16
  +0.13 / +0.13 / +0.10; pooler m=1 -0.19 / -0.10 / -0.22; pooler m=16 -0.03 / -0.10 / -0.13; o, unpooler, pooler m=8 ~0.
  Exact. Not additive. Left in the LEAN loop: 8 IMAD.MOV (take_x copies xv -> b every unit), LDC base4 per iteration,
  ~5 slot-address ops, 3 ISETP, 8 IMAD.IADD (base add), 3 never-executed LDS.
- **v120 SCORED af519dcb3edf4a47 = 1.5753; was v113vee2 1.5687)**: v119d + UN2 / LEAN / UN2+LEAN twins of the 11 rd
  picks (scratch/runs31/mk_sub_v120.py; validated 9/9, candcheck 0, nearcheck 0, seeds 7 / 1234). The H200 tuner picked
  twins on 9 of 11 rd shapes (UN2+LEAN: o m=1/8/16, pooler m=1/16, qkv m=1, unpooler m=8; UN2: pooler m=8; LEAN: qkv
  m=8). Loads d1 1.732 d16 1.616 d32 1.489 v1 2.194 v16 1.329 v32 1.258.
- **PP (x ping-pong over an explicit 2-unit loop, no take_x copies; scratch/runs31/mk_probe_pp.py; H200 check
  9016563d1077445a)**: exact, but ~neutral on the H200 (qkv m=8 -0.13, pooler m=16 +0.13, others +-0.06) and PP+LEAN is
  worse than LEAN alone (qkv m=1 -0.13 vs -0.35). The 8 IMAD.MOV per unit run on the FMA pipe and were not binding:
  together with stress2 (independent ALU >= dependent ALU > IMAD) the rd loop is bound by the **ALU pipe** (SHF / LOP3 /
  PRMT / ISETP), not total issue. The d9 decode itself is 28 of the ~34 ALU ops per unit (4 SHF + 8 LOP3 + 16 PRMT).
  PP closed; OR-base (removes FMA-pipe IMAD.IADD) not worth its host-side cost.
- **MQL (mq ABL 2048: slot / parity / qpos from per-warp constants + running counters instead of per-k-block divisions,
  ~-20 instructions per k-block; scratch/runs31/mk_probe_mql.py; H200 check 4d98b7db026f4e4c)**: exact; H100 -0.16 / +0.10 /
  -0.13, **H200 neutral** (pooler m=32 +0.03 / -0.03, unpooler m=16 0.00). The m=16/32 mq consumers are not issue-bound;
  the trimming wins are specific to the 16-warp rd loops at m <= 8 (the doubled-SM qkv especially). Closed.
- Router m=8 pick (rq::zck<1,16,8,4,4096,1,3>) is one-shot (1 k-block per warp, no loop) and latency-bound (loads ->
  decode -> 8 HMMA -> 16-CTA cluster sum): instruction trimming does not apply.
- wq m=32 consumer: ~45 instructions per k-block + ~40 decode; signed `int j` ring math ((j / GW) % WS, j % XS) costs
  ~5 instructions per index (unsigned would be 1-2) - not pursued after MQL was neutral at m=16/32.
- **sub_v121** = v120 + UN2 / LEAN / UN2+LEAN twins of the rd candidates the H200 tuner picked on some node tonight but had
  no twins (tally of 12 runs: qkv m=1 8389221 x5, 137447342197 (SWE) x3; qkv m=16 8438883 x6; pooler m=16 274886295665 x2).
  Validated 9/9, candcheck 0, nearcheck 0, seeds 0 (scratch/runs31/mk_sub_v121.py, val_v121.log).
- LEAN was gated to XJ == 0, so the qkv m=16 (XJ == 2: x loaded just in time at each step) LEAN twins were base-identical
  (hence "neutral"). **sub_v122** = v121 + LEAN for XJ == 2 (running pointer for the just-in-time x load; load_n skips x
  when XJ != 0) - scratch/runs31/mk_sub_v122.py.
- Decode-layer session (muse_decode_layer) ported UN2 + LEAN from mk_sub_v120.py to its own rd copy (told: SWE needs host
  records; MQL neutral; mq beats rd for unpooler m=16 on the H200).
- **v122 SCORED b1e9563f97394ca1 = 1.6007). Fast node: every shape is above its history median, including unchanged
  m=128/256 kernels (+2.5..+8%), so the true mean of this code is ~1.58. Loads d1 1.775 d16 1.648 d32 1.524 v1 2.201 v16
  1.348 v32 1.272. Picks: qkv m=1 8389221|UN2, qkv m=16 8438883|UN2|LEAN, pooler m=1 274886296293|UN2, pooler m=8 |LEAN,
  pooler m=16 |UN2|LEAN, o m=1 |LEAN, o m=8 |UN2|LEAN, unpooler m=1/8 |UN2|LEAN, pooler m=128 PL skew 2 (relaxed).
  Same-day checks of the same routes ranged 1.5540-1.5818: single runs carry +-1.5% of node noise.
- **sub_v123** = v122 + twins of the unpooler m=16 rd candidates and qkv m=8 alternates; **sub_v124** = v123 + o m=32 rd
  (MT 4, XJ 2) ('rd', 4, 1, 4, 1, 8391779) + twins (pruned since v107). Both validated (9/9, candcheck 0, nearcheck 0
  incl. o m=24/31/33, seeds 0). **v124 H200 check 02a7c07605b740be 1.5731**, same-run tuner: **qkv m=8: 274886296293|UN2
  12.86 vs the long-time pick 8389349 13.2 (-0.3 us)**, UN2+LEAN of 274886296293 / 8804691346149 12.9; unpooler m=16 rd
  274886295601|UN2 17.66 = mq 17.8 (tie); o m=32 rd|LEAN 10.05 vs ol 9.98 (tie), rd|UN2 12.5 (MT 4 unroll hurts).
  Lesson: twins of ALTERNATE bases can beat the trimmed pick -> twin every rd candidate (sub_v125, 102 more twins).
- **sub_v125** = v124 + UN2 / LEAN / UN2+LEAN twins of all 34 remaining rd candidates at m=1/8/16 (102 twins, 69 RDX,
  267 candidates, 992,616 bytes; local compile 145 s, judge prepare_s 107 s incl. compile; tuning itself ~8 s).
  Validated 9/9, candcheck 0, nearcheck 0, seeds 0. **H200 check 316c88e057494506 = 1.5850** (normal node; m=128/256
  slightly low): twins picked on 8 of 9 rd shapes; qkv m=8 274886296293|UN2|LEAN 12.48 (was 12.86-13.2), unpooler m=16
  rd 274886297649|UN2 17.31 beats mq, qkv m=1 8389221|UN2 12.42. **sub_v126** = v125 with the tuner's 2nd round over the
  5 fastest (was 3): many near-tied twins.
- **v126 SCORED 39200e49817b4064 = 1.5734** (slow node: v16 1.317, d1 1.711; prepare_s 129). Board keeps v122_s 1.6007.
  Same code family scored 1.5734-1.6007 tonight: single runs are +-1.5% samples.
- **Escape cost left in the trimmed picks (scratch/runs31/mk_probe_escdiag.py; H200 check 9f2dfbf7f7994175, 1.5856)**: pick
  vs escape-free twin (code bit 27), tuner us: pooler m=8 -0.26, unpooler m=16 -0.45, qkv m=1 -0.13, qkv m=16 -0.10,
  qkv m=8 / pooler m=1 ~0; VEE / VEI picks show the escape-free twin SLOWER (o m=16 +0.86, pooler m=16 +2.69, unpooler
  m=1/8 +0.26/+0.32: turning VE off changes the VEE / VEI code paths, not a clean baseline). Escapes are no longer a
  big pool after the trims. Router m=1 (z1k) and m=8 (zck) are one-shot latency-bound kernels: no trimming lever.
- **Cluster-pair qkv rd with trims (sub_v127 = v126 + ('rd', 1, 1, 8, 2, 8389221 / 8389349) + UN2 / LEAN twins; 288 CTAs
  x 8 warps, KUC 8; validated 9/9, candcheck 0)**: H200 check 20a2e82e44f74fe6 (1.5653, slow node): m=1 pair twins 12.7 vs
  the 16-warp 8389221|UN2 12.13 (2nd round); m=8 pair UN2+LEAN 12.5 vs 16-warp 12.48. Closed again: the 12 doubled SMs
  are not fixed by K-split pairs. v126 stays the best code.
- **Session 32 summary (Nov 1 16:00-19:20 UTC)**: board 1.5687 -> **1.6007 (v122_s)**. Key finding: H200 small-m rd
  loops are ALU-pipe / issue bound; UN2 + LEAN twins (and twins of alternate bases) are picked on most small-m shapes.
  Same code family scored 1.5540-1.6007 across nodes; true mean of v126 ~1.58. Closed on H200: mixed 11/12 format, FUN,
  PP, MQL, router trims, SM-aware rd, PFA, CH1 rings, cluster-pair qkv, escape work (now ~0.1-0.45).
- **PL with relaxed FCS, H200 [pltl] (probe_pltl2 = v126 + _pl_tl hook; check a3b2355c12174c92)**: tuner lt 23.0 vs PL skew
  1/2/3/4 24.0/23.6/24.0/24.0. Skew 2 per-rank medians (first/loopend/sent/recvP/end): readers 2.30/15.62/15.87/17.41/18.18,
  writers 2.56-2.82/14.34-14.59/14.85/15.62/16.64 (release FCS earlier tonight: readers end 18.94, writers 17.41-17.66 ->
  relaxed saves ~0.76 us). Readers idle ~1.5 us after their own send waiting for the writers' L2 data; the writers'
  chain after their loop = pair DSMEM exchange ~1.1 us + publish ~1.0 us (+ ~0.8 us until the readers see it).
  **Next PL idea: writers publish their raw 64 KB partial (both halves) right after the loop, skipping the writer-pair
  exchange; readers read 2 x 32 KB from L2 + the reader-partner half by DSMEM** (est. -0.5..-0.9 us on pooler m=128).
- PL "writers publish raw" re-check: each writer would store its whole 64 KB partial (64 writer CTAs x 64 KB = 4 MB of L2
  writes; A2A measured ~3.3 us for 4 MB under load) instead of 32 KB after the DSMEM pair sum: the publish doubles and
  eats the skipped exchange. PL's pair-then-publish is the bandwidth-optimal order; skew 2 is the H200 optimum. PL
  epilogue line closed again.
- **[smtl] with the trimmed picks (probe_smtl2 = v126 + RD_TL; H200 check 85c0f2bb2422432b)**: CTA end median / max: qkv m=1
  6.91 / 7.68 (was 7.17 / 8.19), qkv m=8 7.17 / 7.94, pooler m=1 11.52 / 12.03, pooler m=8 11.78 / 12.03, o m=1 3.33 / 3.84,
  unpooler m=1 2.05 / 2.56. qkv's slowest SMs are still the 12 doubled SMs (top-12 overlap 10/12): a ~0.77 us structural
  tail at m=1 and m=8. Perfect balance gives every SM 144/132 = 1.09 strips: expected gain 0.24 (per-SM bound) ..
  0.55 us (DRAM bound; bal1 synthetic). Earlier balanced builds (MINI, qb3, cluster pairs, 288 x 16 at 40 regs) all
  paid more overhead than that. A balanced design must keep rd's inner loop and per-warp unit count uniform (finer
  extra units, e.g. 1-k16-step units for the 1/11 strip pieces, folded into every warp) and reduce the 12 extra strips
  off the critical path (pieces first, FP32 red.global into a zeroed scratch, last contributor converts and re-zeroes).

## Session 33 (Nov 1 2026, from ~19:45 UTC)
- Re-check before new work: the qkv m=1/8 "balanced 132-CTA" design is NOT new: qb3 (Session 20, Oct 29) built it (main strip
  + 1/11 of an extra strip, helper warp, combiner) and lost on the H200 (m=1 +0.26, m=8 +0.67 tuner us). Closed for good;
  the doubled-SM tail is not what limits rd qkv m=1/8.
- Per-case gap table (v126 job 39200e49, judge us vs a 12-bit pure stream / clocked tensor floor): biggest ln gaps are
  v16 (m=128: pooler on cuBLAS 20.18, qkv dg 14.28, unpooler wqx 17.80) and v32 (m=256, all cuBLAS); small-m rd shapes
  are within ~0.2-0.5 us of the stream model. lt (cuBLASLt) pins were already chosen from an H200 sweep (probe25).
- **ALN + ROT (scratch/runs31/mk_sub_v128.py / mk_sub_v129.py -> sub_v129.py)**: rd code bit 55 -> OPT 28 (ALN): the host
  encodes W 2^k (k even, exact) so the 8-value exponent window starts at a multiple of 8; the decode's base add becomes
  an OR folded into the mask LOP3 and the epilogue multiplies by osc = 2^-k (power of 2: bitwise-identical outputs).
  rd_run passes k in base bits 40-44 (rs masked to 24 bits). Code bit 56 -> OPT 27 (ROT, with ALN): the nibble rotate
  SHF.R.W (ALU pipe) becomes IMAD + IMAD.HI by m28 = 2^28 from a kernel parameter (rot(c, 4) = hi(c 2^28) + lo(c 2^28);
  a parameter so ptxas cannot strength-reduce it back to shifts). SASS, qkv m=1 LEAN+UN2 loop per 2 units: base 127
  instr (ALU 62: 32 PRMT, 16 LOP3, 8 SHF, 6 other; FMA 44: 24 IMAD.MOV, 16 IMAD.IADD, 4 WIDE/X); ALN+ROT 126 instr
  (ALU 54, FMA 52: +8 IMAD/IMAD.HI, 31 IMAD.MOV). ALN alone only removes FMA-pipe IMAD.IADD (expected neutral after PP);
  ROT is the ALU-pipe test: -13% ALU ops in the loop. The 24-31 IMAD.MOV per 2 units are the predicated-prefetch phi
  copies (`if (n + ST < nu) load(...)`: copy old value, then predicated LDG into the same registers): a peeled last
  unit (unconditional loads in the steady loop) would remove them (FMA pipe; PP says FMA-pipe trims are not binding).
  sub_v129: 30 ALN+ROT twins of the recent H200 rd picks (12 shapes), 998,033 B, compile 156 s (H100).
- sub_v129 H100-validated (9/9, candcheck 0, nearcheck 0, seeds 0) at 20:12; a robustness fix followed (ALN escape
  records in their own tuple rv_, so a failed ALN preparation cannot leave the layer's records swapped for later
  candidates); re-validated 20:19. okc API down (HTTP 530 from ~20:12 UTC; site 200); launch_retry.sh now also
  retries on 5xx.
- **PEEL (scratch/runs31/mk_sub_v130.py -> sub_v130.py; rd code bit 57 -> OPT 26; KUC > 0, CP == 0)**: the KUC loop runs
  units 0 .. KUC-ST-1 with step(s, n, full = true) (the `n + ST < nu` load predicate folds away) and the last ST units
  after it. The 12 IMAD.MOV per unit were NE's `cur = wv[s]` copies kept alive by the predicated-prefetch phi.
  SASS qkv m=1 per 2 units: PEEL 109 instr (0 IMAD.MOV; ptxas moved the 16 base adds to VIADD), ALN+ROT+PEEL 107
  (ALU 54 = ALN+ROT, FMA 33 vs 52). sub_v130 = v129 + 50 PEEL twins (plain picks and their ALN+ROT twins) - 95
  never-picked UN2/LEAN twins (seen >= 2x on the H200, never chosen) - 143 unreferenced RD_XLIST entries:
  993,890 B, compile 142.6 s (H100), validated 9/9 / candcheck 0 / nearcheck 0 / seeds 0.
- **mma.sync peak (scratch/mmapeak/mmapeak.py, H100)**: m16n8k16 bf16 back-to-back, 1 CTA/SM: max ~2,700 FLOP/clk/SM
  (640 TFLOP/s at 1.8 GHz) = 66% of the wgmma dense rate (4,096). An LDG-W + mma.sync m=128 design (no wgmma.fence
  drain) would be compute-capped at ~14 us for the pooler loop (8.6 GFLOP / 132 SMs) = no better than PL's smem-bound
  wgmma loop. Closed.
- **Warm-L2 H100 A/B of the v130 twins (scratch/rotab/warm_ab.py: W L2-resident, no flush = compute-bound regime;
  median us of 7 x 50 graph replays)**: qkv m=1 UN2+LEAN base 8.31 / ALN+ROT 8.57 / PEEL 8.43 / ALN+ROT+PEEL 8.18;
  qkv m=8 base 8.78-8.97, twins +0.0..+0.6; qkv m=16 twins +0.3..+0.8; o m=1/8 +-0.1; unpooler m=1 PEEL -0.1;
  pooler m=1 twins +0.1..+0.3. => on the H100 the rd loop is not ALU-pipe bound: ROT (SHF -> IMAD + IMAD.HI, +7 MOVs
  from register pressure) is slower; instruction count alone (PEEL -15%) does not predict time either. H200 check
  pending (API down).
- **rtzy router m=256 ablations (H100, scratch/agent_m256/test_rtzy.py, t = graph - trivial, cold)**: (2,8,7,2,3,1,*,641)
  full 7.07 | no wgmma 6.43 | no reds 5.95 | no W copies 5.95 | no x copies 6.21 | no W + no x 4.64 | no data + no reds
  2.94. The 4 MB of red.global.add.v4.f32 cost ~1.1 us (1.7 us with no data); per-CTA ingest 256 KB. Config trade-off
  (ingest/100 GB/s + reds): RW1/KBC16 ~4.4, RW2/KBC8 ~3.7 (current), RW4/KBC4 ~4.2 -> current is the best global-red
  split; a store + per-tile-counter + distributed-sum epilogue (no zeroing, no atomics) might save ~0.4-0.8 us on the
  H100, less on the H200 (reds 0.76 there): <= +0.1% geomean. Router m=256 deprioritized.
- The real field at the top is ~1.62-1.63; ours ~1.58 (board 1.6007, fast node). Gap ~3%.
- Remaining-pool estimates (geomean, if fully realized): router m=256 epilogue (store + counters instead of 4 MB of
  red.add) <= +0.1%; router m=32 ~+0.3%; o m=128/256 compressed or re-tiled ~+0.2% each; qkv m=32 on 132 SMs <= +0.05%
  (DRAM-bound at 93%); m=128 compressed (pooler / qkv) blocked by the smem budget (144 B/clk at R=128) + S>=4
  exchange; m=256 bounded by cuBLAS at ~85-88% of the clocked tensor peak. F11 with a deferred sparse escape pass
  (upper bound -1.0 us per pooler shape at m<=16, Session 21) is the only small-m byte lever left; its escape costs
  (records ~0.6 + scatter ~0.6 us in F11R) are the blocker.
- v130 switched from a check to a scored submission (today's scored runs expire at 00:00; v130 = new code);
  launch_retry2.sh (MAXA attempts).
- **Per-SM ingest model explains cuBLAS at m=128**: total L2->SM ingest = W x (128 / T) + x x (N / R) over 128 CTAs at
  ~100 GB/s per SM. cuBLAS pooler m=128 (64x64 tiles, BF16): 67 x 2 + 2 x 64 = 262 MB -> 2 MB per SM -> ~20 us (judge
  20.18). 128x128 tiles, S=4, 12-bit: 50 + 64 = 114 MB -> 0.9 MB per SM -> ~9 us (not binding); its cost is the S=4
  exchange (PL readers' tail 2.6 us; L2 exchanges pay ~3 us of gpu-scope write completion, Session 29). A 128x128
  BF16 S=4 design is also ingest-fine (1 MB per SM) but smem-bound at ~80% (SS 160 B/clk).
- **Launch-shape overhead (scratch/launchov/launchov.py, H100)**: a single near-empty kernel node adds +2.30..2.37 us
  (warm) / +2.43..2.59 us (after a 256 MB flush) over an empty graph for every shape tried (grid 1..512, block 32..512,
  dynamic smem 0..200 KB, cluster attribute 0/2/4): no launch-configuration lever on the fixed per-case cost.
- **Correction to this session's first note (balanced qkv "closed")**: qb3 lost because its 1/11 extra piece was streamed
  by ONE helper warp per CTA (11.6 units serially at ~2 units in flight = latency-bound ~5-6 us), and MINI / MWX stream
  the 2 extra rows with 2 extra warps (same problem), not because balance cannot pay. H200 smtl2: single-SM CTAs end at
  the DRAM-bound line (qkv m=1 median 6.91 = ~1 us start + 28.3 MB / 4.78 TB/s), the 12 doubled SMs at 7.68 (their 32
  warps contend for ALU / issue); the DRAM idles in that last ~0.77 us. A balanced rd with the extra strips' units
  spread over the MAIN warps (132 CTAs = strip c + 1/11 of extra strip 132 + c mod 12, ~0.73 extra unit per warp in the
  same step-major stream and prefetch pipeline; CTA-level smem reduction of the extra partial, fp32 red.add + epoch
  counter, last of 11 contributors converts and re-zeroes) should end near ~7.0-7.2: ~-0.5 us on qkv m=1 and m=8
  (+~0.5% geomean; bal1 synthetic said -0.55). Top candidate for the Nov 2 H100 phase. The v130 ROT / PEEL twins are a
  cheap probe of the same hypothesis (fewer ALU ops on the doubled SMs).
- pooler m=1 (smtl2): CTA end median 11.52 = ~1 us + 50.3 MB / ~4.8 TB/s: at the HBM peak; no ALU trim can help it.
- **bq_probe (scratch/bq/bq_probe.py, H100; qkv rd picks on 2304 rows = 144 CTAs vs 2112 = 132 vs 2048 = 128; t = graph -
  empty graph)**: cold (DRAM-bound on the H100): 132/144 = 0.932-0.933 (work ratio 0.917: no doubled-SM penalty);
  warm L2: m=1 0.894 / 0.901, m=8 0.856 (vs 0.917): the 12 doubled SMs cost 2.5-6% beyond their work share once the
  loop is not DRAM-bound (the H200 regime: smtl2 tail 0.77 us = 11%).
- **BQ design (Nov 2)**: 132 CTAs x (16 main warps + 1 side warp), 1 CTA/SM (128 regs). Main warps: their extra unit (1 of
  the 1536 units of strips 132-143; CTA c takes strip 132 + c % 12, piece c / 12 of 11) FIRST, then the 8 main units;
  write the extra partial to smem + mbarrier arrive. Side warp: all escape corrections (main + extra; SWE-style), the
  CTA's extra-piece reduction, fp32 red.add into scratch[strip], fence, atom.add counter (epoch), the 11th CTA converts
  + stores + re-zeroes. Every fence / atomic is on the side warp, off the main warps' critical path; the combine
  finishes long before the main loops end.
- **BQ built (scratch/runs31/mk_sub_bq.py; rd code bit 24 -> OPT 128, the retired AB_NOMMA ablation)**: 132 CTAs x (16 main +
  SWE side warp + BQ combine warp), OB 1. Main warps: extra unit (strip 132 + c % 12, k-block piece c / 12 of 11) loaded
  first, decoded + mma'd before the main loop into accx, handed over via smem + bar.arrive 7. Combine warp: record word
  + x gathers at t = 0, bar.sync 7, sum + escape corrections, red.relaxed.gpu.add.f32 into scratch[e][16][8],
  fence.acq_rel.gpu, atom.acq_rel counter; the 11th contributor (old + 1 = 0 mod 11) has lane 0 read the scratch
  (program order after its acquire), converts / stores the strip, re-zeroes. Exact on probe rows (candcheck 0); random-x
  outputs equal the 144-CTA base except for rare last-bit flips of the extra strips (FP32 atomic add order).
  H100 (t, us): v1 (combine on the SWE warp after its pass) warm +1.7..1.9; BQ_NOCOMB diag warm m=1 2.82 vs 3.74,
  m=8 2.94 vs 4.45 (the balance itself is worth 25-34% in the compute-bound regime); BQ_NOEXTRA +1.2 (the combine chain
  ~2 us of serial round trips). **v5 (dedicated combine warp)**: warm m=1 2.94 vs 3.46 (-15%), m=8 3.20 vs 4.19 (-24%);
  cold (DRAM-bound) +0.42 / +0.45 (8% fewer warps in flight: 132 vs 144 CTAs). The H200 sits between the two regimes.
- **sub_v131bq** = v130 - all ALN / ROT / PEEL twins (code kept) + BQ twins for qkv m=1 / m=8 (CP 2, CP 3, LEAN, UN2+LEAN)
  + OB-1 control: 998,314 B, compile 133 s, validated 9/9 / candcheck 0 / nearcheck 0 / seeds 0. Queued SCORED behind the
  API outage (launch_retry2.sh, MAXA=150), after v130.
- **Judge-like cold flush matters**: my first cold A/Bs flushed L2 with a 256 MB fill_ (writes: dirty lines drain into
  the kernel's DRAM time, qkv at ~2 TB/s); a 256 MB READ flush (like the judge) gives ~2.7 TB/s and different rankings.
  scratch/bq/bq_ab.py now flushes by reading. Use read flushes for every cold A/B.
- **BQ variants, H100, read flush (t us, cold / warm)**: m=1: SWE base OB2 12.96 / 2.53, BQ 13.31 / 2.37, BQ CP3 13.22 / 2.46,
  BQ LEAN 13.25 / 2.46, **BQ UN2+LEAN 12.90 / 2.37** (2nd run 12.70 / 2.58), VE pick1 13.18 / 5.95, VE pick8 12.56 / 5.41;
  m=8: base 12.96 / 3.10, BQ 13.34 / 2.08, **BQ UN2+LEAN 12.90 / 1.98** (2nd run 12.77 / 2.86), pick8 12.51 / 5.34.
  BQ of the VE picks (sub_v132bq, generalized: combine warp = NW + SWE): within +-0.1 cold / +-0.3 warm of the picks.
  The SWE family is ~2.3x faster warm than the VE family (escape work off the main warps); BQ UN2+LEAN keeps the SWE
  warm speed with no cold penalty. sub_v131bq (queued) carries it; sub_v132bq (VE-BQ twins too, 998,846 B) built only.
- **SWE twins for pooler / o / unpooler (scratch/runs31/mk_swe_twins.py -> probe_swe.py; scratch/bq/swe_ab.py, H100 read
  flush)**: worse everywhere: o m=1/8 cold +0.8..1.1 us, o m=16 +3.5 us, pooler m=1 +0.25, unpooler m=1/8/16 tuner +1..3 us;
  a pooler m=8 SWE twin broke graph capture. SWE stays a qkv-only option (where BQ needs its combine warp anyway).
- **BQ fix (v133bq)**: the last contributor's scratch read was 32-64 `asm volatile` loads by lane 0, each followed by a
  shared store of its value: with the "memory" clobber that is a chain of serial round trips (64 loads: +2 us cold).
  Now every lane does ld.acquire of the counter, then its own 2 float4 loads (parallel). BQ generalized to MT = 2
  (qkv m=16: (2, 1, 16, 1) SWE + BQ + UN2/LEAN; scratch rows of 16 tokens).
  H100, read flush (cold / warm us): m=1 SWE OB1 12.83 / 3.58 vs **BQ UN2+LEAN 12.86 / 2.59**; m=8 13.09 / 4.48 vs
  **12.77 / 2.94**; m=16 picks 13.09-13.20 / 6.75 vs **BQ2 UN2+LEAN 13.28 / 5.02**; m=12 13.07 / 6.78 vs 13.31 / 4.38.
  **sub_v133bq** (= v130 - ALN/ROT/PEEL twins + BQ m=1/8 (4 variants + OB1 control) + BQ2 m=16 (2 variants)): 999,518 B,
  compile 131 s, validated 9/9 / candcheck 0 / nearcheck 0 / seeds 0. Queued SCORED (replaces the v130 / v131bq queue).
- **BQ timeline (probe_bqtl = v133bq + -DBQ_TL globaltimer stamps; scratch/bq/bq_tl.py; H100 read-flush cold, us from the
  first CTA start, medians of 30)**: m=1: main loop end med 9.47 / max 10.11, combine past bar.sync 2.82, past atom med
  6.91 / max 7.42, last convert done max 9.98, CTA end med 9.98 / max 10.50; m=8: 9.73 / 10.24, 2.56, 6.66 / 6.91, 9.09,
  10.24 / 10.50; m=16 (MT 2): 9.98 / 10.75, 3.07, 6.66 / 7.17, 8.45, 10.50 / 11.01. The red.add -> fence -> atomic
  chain takes ~4 us under DRAM load (acks queue behind the stream) and the convert another 1.5-3 us: the combine ends
  right at the main loops' end on the H100. On the H200 (loop end ~6.9 us) it fits only if those latencies shrink
  with the faster drain (~0.7x -> ~6-7 us). Risk noted; the per-node tuner decides. CP 3 for BQ2 (m=16): cold 14.11 vs
  13.47 (worse).
- okc API back ~22:27 UTC. **sub_v133bq SCORED job c5476e340a5c4758** (accepted 22:27:13; queued > 15 min: post-outage
  backlog) and **sub_v130 check e605fbf501934c63** (ALN/ROT/PEEL verdict; accepted 22:33:23).
- **BQ combine v2 = one 64-bit atomic per element (sub_v134bq)**: each scratch word = count (bits 56-63) + biased
  fixed-point sum (2^-40 resolution, bias 2^51 per contribution); every contributor does atom.add.u64 of (1 << 56) + its
  biased fixed-point partial, the one that gets count 10 back already holds the other ten, converts / stores / re-zeroes
  the word. No fence, no counter, no re-read; integer adds make the extra strips EXACT and order-independent (bitwise
  stable across graph replays; nearcheck values identical to pre-BQ). Bug fixed on the way: atomics must all be issued
  before any result is tested (an asm volatile atom followed by its test serializes the next atom). H100 read flush
  (cold / warm): m=1 BQ UN2+LEAN 12.77 / 2.62 vs SWE 12.90 / 3.46; m=8 12.80 / 2.66 vs 13.06 / 4.38; m=12 BQ2 13.34 /
  4.06 vs pick 13.09 / 6.66; m=16 BQ2 13.50-13.92 / 4.48-4.64 vs picks 13.15-13.18 / 6.6 (MT 2 cold +0.35..0.75: fewer
  warps in flight than the 576-CTA pick; no spills: 75-77 regs MT 1, 90-91 MT 2). sub_v134bq: 999,177 B, validated 9/9 /
  candcheck 0 / nearcheck 0 / seeds 0.
- **BQ ST=2 (probe_bqst2, H100 read flush, cold / warm)**: m=1 BQ ST2 UN2+LEAN 12.54 / 2.88 vs BQ ST1 12.70 / 2.62 vs SWE
  12.96 / 3.55; m=8 12.64 / 3.20 vs 12.77 / 2.78 vs 12.83 / 4.54 (ST 2 better cold, worse warm: a twin for the H200
  tuner); MT 2 (m=16) ST 2 worse (13.86-14.08 vs 13.73; pick 13.09-13.18).
- **m=128 first-principles re-check (Nov 1 23:10, confirms Sessions 13-29)**: smem per tensor clk = 64 (wgmma B reads, any N)
  + 4096 / R (x TMA writes) + 6144 / T (12-bit W via TMA + LDS) -> 144 B/clk at R = T = 128 (89% cap); measured wqx 630
  clk / k-block = 81% (114 B/clk used). Removing W from smem needs W in registers via LDG with batched fences (no load
  in flight at a fence): B = 3 k-blocks fits registers (acc 64 + A 2x48 + raw 36 ~ 196) but only ~36 KB per SM in
  flight: at the H200's loaded DRAM latency (~1.5-2 us; rd sustains 4.8 TB/s with ~64 KB per SM) that caps W at
  ~2.5-3 TB/s. So W must come through smem rings; the m=128 headroom is in loop interference (81% -> 89%),
  the S=4 exchange (PL 2.56 us) and the start (~2.5-3 us to the first TMA chunk).
- **H200 verdict, BQ v1 (v133bq SCORED c5476e340a5c4758 = 1.5548, slow node; loads d1 1.712 d16 1.618 d32 1.488 v1 2.160
  v16 1.302 v32 1.219)**, tuner us: qkv m=1 VE UN2 pick 12.7 | SWE BQ UN2+LEAN 12.8 = SWE 12.8 = SWE OB1 12.8;
  qkv m=8 VE LEAN / UN2+LEAN 12.8 | SWE BQ UN2+LEAN 13.0 | SWE OB1 13.6 (BQ helps SWE by 0.6, but SWE is the wrong base
  at m=8 on the H200); qkv m=16 VE (2,1,4,4) 13.2 | BQ2 14.2-14.4 (loses 1.0). With the slow v1 combine, balance gained
  nothing measurable at m=1 (as qb3). Follow-ups queued: v134bq SCORED c386de8e9cec425c (fast counted-atomic combine,
  SWE-BQ), **v136bq CHECK** (fast combine; BQ of the VE picks 8389221 / 8389349 with UN2+LEAN / LEAN, SWE-BQ UN2+LEAN
  ST1/ST2; no m=16 BQ2; 999,181 B; validated).
- **BQX (scratch/runs31/mk_sub_bqx.py <src BQ build> <dst> <module> [BQX])**: the CTA's extra-strip piece (11-12 units)
  is streamed by BQX dedicated extra warps (units j, j + BQX,..., double-buffered loads) instead of one extra unit per
  main warp; main warps run exactly the base loop (8 units); partials -> smem -> combine warp (bar 7, (BQX + 1) * 32) ->
  counted fixed-point atomics as v134bq. Warps = 16 + SWE + 1 + BQX: 21 warps -> one SMSP holds 6 -> ptxas cap 80 regs
  (MT 1: 78-80 regs, no stack; MT 2: STACK 120-128 = spills -> keep total warps a multiple of 4 for MT 2). H100 read
  flush (cold / warm us): BQX3 m=1 BQ 12.74 / 2.86, UN2+LEAN 12.83 / 2.98 vs SWE base 12.99 / 3.58; m=8 12.70 / 2.94 vs
  12.93 / 4.38 (= BQ v134 within noise). BQX2 (6 units per extra warp) cold +0.8 slower (13.60): extra warps on the
  critical path. NE vs base = FP32 order only (candcheck exact). **sub_v137bqx** = v136bq + BQX3 (dead main-warp extra
  loads removed): 999,987 B, 9/9, candcheck qkv 0, nearcheck qkv m=3/5/12 0, seeds 7/1234 0.
- **Counted atomics as a general split-K epilogue? No (scratch/ovh/sp_at.py + probe/sp_kernels_at.cu, H100 stream probe,
  same run)**: 6.3 MB / 256 CTAs x 8 warps: CTA reduction only 2.59 us, + DSMEM push (CL 4) 2.98, + 16 counted u64 atomics
  per CTA (no cluster launch) 2.98, + 128 atomics 3.14, cluster barrier arrive + wait at the end 3.26, barrier + push 3.62.
  12.6 MB / 512 CTAs: 4.61 | barrier + push 5.76 | 16 atomics 4.93 | 128 atomics 5.22. 28 MB / 576 x 4 warps: 9.66 |
  10.66 | 128 atomics 10.18. rd's S > 1 path already arrives (relaxed) at kernel start and only pushes at the end (~ the
  DSMEM-push row), so atomics would tie at m = 1 and lose at m = 8. Atomic throughput also rules out large-S split-K at
  m = 32 (N m S atomics: qkv m=32 S=11 = 811K).
- **H100 per-SM CTA end timelines (scratch/bq/smtl_local.py on probe_smtl2)**: qkv m=1 median 9.47 / max 10.24, pooler m=1
  16.13 / 16.64 (per-SM 15.87 / 16.13 / 16.38), o m=1 4.35 / 4.86, unpooler m=1 2.56 / 3.07: the same "max = median + 2
  globaltimer ticks (0.256 us)" picture as the H200. Judge-vs-timeline offset: H200 judge = max CTA end + ~1.0 us (pooler
  13.03 vs 12.03, qkv 8.74 vs 7.68); H100 tuner - trivial graph = max end + ~0.56. Not launch-configurable (launchov).
- **Gap ledger vs the H200 pure-stream line (judge = 1.27 + MB / 4.73 TB/s; fit of the probe floors 2.6 / 3.0 / 4.05 / 7.3 /
  11.9 us)**, v122: m=1 extra = pooler 1.16, qkv 1.49, o 0.70, unpooler 1.13, router (6.8 MB) 0.78 (d1 5.3 us); d16 8.2,
  d32 12.5 us; v16 / v32 are 21 / 29 us above BF16 SOL. Per-load leverage of 1 us: d1 1.0, v1 0.97, d16 0.72, d32 0.66,
  v16 0.52, v32 0.41 (d1-equivalent us); +3% geomean = ~6 d1-equivalent us.
- **probe_tl4 (scratch/runs31/mk_probe_tl4.py; small-m rd per-phase CTA timelines, globaltimer + clock64) - H100 first look
  (uncalibrated stamps)**: per CTA from its own start, median / p90 / max: pooler m=1 first unit (warp 0) 4.07 / 4.74 / 5.82,
  loop end 15.69 / 15.96 / 16.47, all partials in smem 15.87 / 16.13 / 16.56, end 16.12 / 16.36 / 16.79 (DRAM-bound: the
  first unit waits for the t = 0 burst); qkv m=1 loop 8.96 / 9.43 / 9.86, end 9.52 / 9.89 / 10.32; o m=1 (2 units per
  warp) loop 4.07, end 4.39; unpooler m=1 loop 2.29, end 2.63 / 2.92 / 3.26. Epilogue per CTA ~0.4 us (loop -> smem =
  slowest warp of the CTA ~0.18, smem -> end ~0.25, partly stamp cost: v2 of the probe takes clock64 before globaltimer
  and adds a calibration stamp). The tail (max CTA end - median) ~0.5-0.8 us on every kernel. Cross-CTA tail stealing
  would need an end-of-kernel atomic round trip (~0.4 us, sp_at) for the stolen strips: about what it could win.
- **probe_tl4 v2 (clock64 first + calibration stamp, H100)**: one stamp = 17-38 ns, so the phases are real: CTA "partials in
  smem" -> end = 0.22-0.26 us on every rd pick (o m=16 WR4 0.50), "warp 0 loop end" -> "smem" 0.09-0.40 (qkv m=1 0.40,
  m=8 0.32, pooler m=8 0.33). SASS of the pooler m=1 pick: the reduction is one thread per slot: 16 LDS.128 (batches of
  11 + 5 at the 64-reg cap) + a 15-deep FADD chain per component + 64-bit address math + 2 STG.U16, ~150 instructions
  of warp 0 (~430 clk incl. cold i-cache) after the barrier.
- **FE (rd code bit 25 -> OPT 256, the retired AB_NODEC; scratch/runs31/mk_sub_fe.py): warp-parallel CTA reduction
  (WK-lane groups, one LDS.128 per member + xor butterfly) = SLOWER, +0.5..+0.85 us on 11 of 13 picks (H100 read-flush
  A/B, scratch/bq/fe_ab.py; same 64 regs, no spills).** The member mapping (q = lane % WK reads partial q of slot g)
  puts the 16 lanes of a half-warp on a 512 B stride = one bank group (~16-way conflicts) and makes all 16 warps
  shuffle; a conflict-free layout could at best save ~0.1 us per kernel. Dropped.
- **TL2 (rd code bit 25 -> OPT 256; scratch/runs31/mk_sub_tl2.py): the last unit's loads one step early (tail buffer) =
  neutral / worse on the H100** (bit-exact; read-flush A/B scratch/bq/tl2_ab.py): qkv m=1 +0.00, qkv m=8 +0.19..+0.43,
  qkv m=16 +0.48, pooler m=1 -0.03..+0.10, pooler m=8 -0.16..+0.06. The ST=1 kernels' wider CTA-end spread is not the
  stragglers' last serial round trip (or the DRAM is still saturated then). Not shipped.
- **H200 verdict, v130 (CHECK e605fbf501934c63 = 1.5626; d1 1.744 d16 1.618 d32 1.498 v1 2.134 v16 1.312 v32 1.231)**:
  PEEL / ALN+ROT / PEEL+ALN+ROT twins sit within +-0.2 tuner-us of their bases everywhere (picked where they tie: o m=16
  P, pooler m=1 P, unpooler m=1/8/16 twins). The decode / loop micro-trim line is exhausted on the H200.
- **Cold instruction fetch (scratch/icache/icache.py, H100; 132 CTAs, thread 0 runs N unfoldable IMADs then 1 load;
  judge-style t minus trivial, 256 MB read flush)**: 296 / 1064 / 4136 SASS instructions (4.7 / 17 / 66 KB) cost
  0.32 / 1.34 / 6.05 us cold vs 0.16 for N=0: ~40-57 ns per KB of straight-line code fetched cold after the flush
  (beyond execution). Our rd kernels issue the first W loads after ~50 instructions (0.8 KB) and the last CTA's epilogue
  code is already in L2 (earlier CTAs fetched it): not a lever. **Warm A/B columns in bq_ab / bq16_ab were invalid**:
  without a GPU-side gap before each replay the CPU cannot enqueue graph launches ahead (trivial graph "warm" 8.9-10.9 us
  vs 5.4 cold); torch.cuda._sleep(20000) between replays only partly fixes it. Trust cold (read-flush) columns only.
- **Public lossless-BF16 work (web, Nov 2)**: DFloat11 (Huffman exponents, separate decode pass), NWC (unary-rank exponent
  codes, fused register decode: 11-13 SM clk per 64 weights on an A16 = ~5-6 weights / clk / SM), Xilinx mlir-aie #4001
  (4-bit high-byte code + exception tail, ~12.2 bits = our d9 idea), BF16X (~14 bits). The H200 at 4.78 TB/s needs ~14
  weights / clk / SM at ~10.7 bits: the best published fused entropy decoder is ~2.5x too slow. Format line stays closed.
- **BQX4 (rd code bit 26 -> OPT 512 with BQ = 4 extra warps; scratch/runs31/mk_sub_bqx4.py -> sub_v141)**: H100 read-flush
  cold, qkv m=1: VE pick 15.31 | BQX3 v1 15.62, BQX4 v1 15.74 | BQX3 v8 15.55, BQX4 v8 15.41; m=8: pick 15.46 | BQX3 v8
  15.65, BQX4 v8 15.62 | BQX3 v1 15.58, BQX4 v1 15.65 (H100 DRAM-bound: balance cannot pay here; H200 tuner decides).
  sub_v141 (= v140 + 8 BQX4 twins, 999,708 B) validated 9/9, candcheck qkv 0, nearcheck 0, seeds 0.
- **mk_slim.py (dead kernel families out: sk15 sk16 mk rt14 rtw r8 rx rtws rtx wqx64 arz/rrz rrc; their launchers,
  declarations, pybind names; Python branches left)**: sub_v141 -> sub_v141s 744,033 B (-255 KB), 21 extension functions
  (was 33), compile 117 s on the H100. Full validation running (all layers' candcheck, nearcheck, seeds).

## Session 34 (Nov 2 2026, 00:00-16:00 UTC)
- Builds for the 16:00 window (all validated: 9/9, candcheck, nearcheck, seeds 7/1234): **sub_v141s** (744 KB) = v137bqx
  + BQX qkv m=16 VE twins (v138) - 33 never-picked cands (>= 2 per bucket; scratch/runs31/never_picked.py + mk_prune.py)
  + TL2 exact twins of the 5 ST=1 H200 picks (mk_sub_tl2.py) + BQX4 twins (mk_sub_bqx4.py) - dead kernel families
  (mk_slim.py); probe_tl4 (per-phase CTA timelines). Launcher scratch/runs31/launch_nov2_1600.sh.
- Measurement lesson: graph-replay A/Bs must keep a GPU-side gap (flush kernel or torch.cuda._sleep) in front of every
  replay, else the first event fires before the CPU has submitted the graph (CPU launch latency inside the timing).
- probe_tl4 (rebuilt: clock64-first stamps + calibration + a VE-BQX "BQ alt" timeline next to the qkv m=1/8 picks) 9/9 on
  the H100: qkv m=1 pick end med/p90/max 9.52/9.91/10.32 vs BQX alt 9.62/9.96/10.40 (H100 DRAM-bound: no balance win
  expected here). sub_v141t = v141s + compact [tune] lines (12 fastest + "+N more", fits the 16000-char log tail).
- **Cold-epilogue theory (scratch/icache/epi.py, epi2.py, H100): busted.** The rd epilogue's 0.22-0.26 us (0.48 at o m=16)
  is not a cold instruction fetch of the epilogue code: with one copy of the epilogue inside a 2-pass loop whose dry
  pass 0 (runtime flag) executes it right after the loads are issued, the real pass-1 epilogue takes the same clocks
  (64 / 256 / 1024 IMADs: 693 vs 687, 891 vs 895, 2481 vs 2456 clk median) and the kernel the same time. (epi.py's
  first version called a __noinline__ dry epilogue while 128 loads were in flight: the call drained them, +2.6 us.)
- sub_v141u = v141t with an accurate module docstring (the shipped kernel families; docstring only, same compiled module
  muse_proj_v141t), 9/9. Window launcher: v141u check + probe_tl4 check. Peer (muse-decode-layer) asked about qkv T<=16
  start-up / pooler T=128 / PDL: answered with the H200 timeline numbers; noted that the BQX extra warps' x loads and the
  combine warp's escape x gathers are NOT behind the rd LAYER_WAIT() hook (fine standalone: the hooks are empty here,
  but a PDL embedding must add the wait at the top of both blocks).
- **o m=32 one-shot compressed wq (scratch/bq/o32_ab.py, H100 read-flush cold, tuner-style absolute us)**: rd (4,1,4,1)
  10.98 | wq (32,1,1, WS 12/16, XS 16/8) 11.23-11.39 | ol (BF16) 11.36; o m=16: rd 9.98-10.11 vs wq 10.98. The 25% fewer W
  bytes buy nothing at o m=32 even on the DRAM-bound H100 (12.6 MB = 3.8 us at 3.35 TB/s vs ~6.1 us kernels): rd pays x
  ingest (MT 4: 4 KB of x per 1.5 KB unit, all of x per CTA), wq its per-k-block consumer chain, ol its one producer
  thread issuing 32 TMA copies. No quick o m=32 win.
- **Spill audit (cuobjdump --dump-resource-usage) caught tonight's additions**: BQX4 twins (21 warps -> 80 regs, the MT 1
  main loop wants ~92) spilled 16-24 B; the m=16 BQX MT 2 kernels spilled 88-96 B at the 96-reg cap (double-buffered
  extra warps); a TL2 twin of a WR 2 pick 8 B. **sub_v142** (scratch/runs31/mk_sub_v142.py) = v141u - BQX4 twins, MT >= 2
  BQX extra warps single-buffered: BQ kernels 0 B stack (MT 2: 90-94 regs, MT 1 VE: 92). Window build switched to v142.
- **probe_v142tl** (= v142 + tl4 timelines; scratch/runs31/mk_probe_tl4.py now anchors on any functions=[ list) 646,995
  B, 9/9 on the H100. Local tuner picked the spill-free BQX2 for qkv m=16 ((2,1,16,1) 13510798907277921).
- **H200 verdict, v134bq (SCORED c386de8e9cec425c = 1.5680, normal node; d1 1.747 d16 1.621 d32 1.511 v1 2.123 v16 1.319
  v32 1.240)**: fast counted-atomic BQ on the SWE base, same-run tuner us: qkv m=1 plain SWE 12.8 | SWE-BQ U2L 12.8 | VE
  picks 12.7 (balance ~0 at m=1); **qkv m=8 plain SWE 13.6 | SWE-BQ U2L 13.0 (-0.6: balance pays at m=8)** | VE picks 12.6
  (SWE is a 1.0 us handicap there); qkv m=16 SWE-BQ2 (main-warp extra unit) 14.2 vs VE (2,1,4,4) 13.1. Decisive next:
  VE-based BQ (v136bq CHECK) and VE-BQX (v137bqx CHECK + SCORED), still queued (#6 / #9 / #14 of the account queue).
- **Nov 2 04:30 UTC: v136bq CHECK 744dfb5f6fa749b9 = 1.5867** (check run; loads d1 1.777 d16 1.639 d32 1.511 v1 2.201
  v16 1.318 v32 1.250). **VE-based BQ loses**: qkv m=1 VE-BQ 13.1-13.3 vs best non-BQ 12.6 tuner us; m=8 13.2-13.3 vs
  12.6. Only the SWE-BQ ST=2 twin (1, 2, 16, 1, 13510936346230897) wins at m=1 (12.35-12.4 vs 12.6, -0.2; judge 8.99 =
  v134bq's 8.99); at m=8 every BQ variant loses (+0.6). Unpooler m=8 picked the UN2+LEAN twin (judge 3.48 vs 4.01 in
  v134bq: node / pick noise). BQ's 0.77 us structural-tail target is mostly eaten by its own overhead on the H200.
  Pending: v137bqx CHECK + SCORED (VE-BQX).
- FP32-output rd / mq patch for the decode-layer session (scratch/peer/: mk_f32out.py, f32out_vs_v142.patch,
  f32test.py): rd::kern typename OT (default BF16) + RD_F32_XLIST, mq ABL bit 20; FP32 out rounded == BF16 out bit for
  bit at N = 4608, no timing cost on the H100. All 30 H200-picked routes launch exactly one kernel per call (no hidden
  graph-node cost; scratch/peer/count_kernels.py).
- **Nov 2 05:22 / 06:11 UTC: v137bqx CHECK d45be3e6 = 1.5751, SCORED 2c3b96ad = 1.5876** (board stays v122_s 1.6007).
  BQX (VE-BQ with 3 streaming extra warps): qkv m=1 the SWE-BQ ST=2 twin picked (tuner -0.3 / 0.0 vs non-BQ), m=8 BQ
  ties (0.0 / +0.1); judge qkv m=1 8.77-8.84, m=8 8.79-8.90. BQ / BQX closed as a ~0.1% item.
- **MX (scratch/runs31/mk_sub_mx.py -> sub_v143mx.py, rd code bit 58 -> template MX)**: attacks the doubled-SM tail
  without touching the 132 main CTAs: qkv's CTAs 132..143 (the extra strips, 2nd CTA on 12 SMs) stream their strip as
  BF16 mma A fragments (host mx_pack, [u][e][warp][lane][step] uint4, device pointer rd::mx_w set in prepare) with a
  decode-free / escape-free 2-deep loop + 16-warp smem sum. +0.79 MB DRAM (~0.17 us) vs the ~0.77 us tail (H200 smtl2:
  doubled SMs end at 7.68 vs median 6.91, ALU / issue contention). 14 MX twins (qkv m=1: 9, m=8: 5).
- **MX results (H100)**: exact (BF16-identical to the base on dense x; candcheck / nearcheck / forced MX m=1..8 / seeds 0).
  First layout ([lane][step] per warp, 64 B per lane) was uncoalesced: +0.7..3.0 us; step-major ([step][lane], 512 B per
  load) fixed it: cold +0.06..+0.48 (the 0.79 MB at 3.35 TB/s), warm (GPU-spin gaps) m=1 -0.61..+0.13, m=8 +0.22..+0.58.
  The H100 cold regime has no doubled-SM penalty to remove; only the H200 tuner can judge MX.
- **Unpooler slice K splits (scratch/runs31/mk_slice_exp.py, slice_ab.py; H100 cold)**: (1,2,32,1) = 64 CTAs x 32 warps,
  no cluster reduction, and (1,2,16,2) cluster pairs vs the (1,2,8,4) picks: all within ~0.15 us (2.40-2.66 best), but
  the local tuner picks (1,2,32,1) at m=1 and m=8 and its tl4 last-CTA end is 3.07 vs 3.33 us (CS4 pick, H100).
- **Tonight (16:00:05 background launch)**: CHECK probe_v143mxstl (MX + slice twins + tl4) and SCORED sub_v143mxs
  (v142 + 14 MX twins + 12 slice twins; validated 9/9, candcheck 0 all layers, nearcheck, seeds 7 / 1234).
- **Nov 2 08:30-09:50 UTC H100 checks (all closed / no signal)**: structural twins (WR2 / WK / ST variants of each small-m
  bucket's top H200 codes, mk_struct_exp.py + bucket_ab.py): the existing structures stay on top within ~0.1 us (staged
  as the H200 check exp_struct anyway). qkv m=16 per-CTA ends (qkv16_cta.py): the extra strips' CTAs are NOT the late
  ones; cluster-4 placement uses 124 SMs (80 x 5 CTAs + 44 x 4), 5-CTA SMs ~0.26 us later -> no m=16 MX. SWE / escape-free
  diag twins at m=16 (mk_swe_exp.py, LOCAL ONLY): escapes cost <= 0.2 us on the H100, SWE +2..4 us worse. Nearby-shape
  audit (forced MX / slice CS1, nearby_vs.py): every shape >= 1.5x SGLang. Router m=16 rrt is the judge-evidence best;
  rts (m=32, one 3.131 sample) not in the build any more, not worth re-adding. probe25 cuBLASLt top-4 are within
  0.1-0.2 us: no lt lever.
- **MX made state-local (Nov 2 ~11:00 UTC)**: the BF16 extra strips no longer sit behind a process-global device pointer
  set in prepare (a harness holding two prepared weight sets would have fed the wrong strips to one of them). They are
  appended to each MX candidate's own escape-record table (int32 [G x NW x RD_ESR] + packed strips; kernel reads
  esc + gridDim * NW * RD_ESR), so every call carries its own data; rd_set_mx / rd::mx_w removed. Rebuilt tonight's
  three files (sub_v143mxs, probe_v143mxstl, exp_struct; same names, launcher unchanged); new test
  scratch/runs31/mx_twostate.py (two weight seeds prepared in one process, each state's MX picks checked vs its own W).
  Extra held-out seeds 99 / 31337: candcheck 0 on all layers (before the change; MX path itself unchanged).
- Nov 2 07:59 UTC: rebuilt (state-local MX) tonight's 3 files fully validated (scratch/runs31/val_nov2_final.txt): sub_v143mxs 9/9, candcheck 0 all layers, nearcheck 0, seeds 7/1234 0, two-state 0, forced MX 0; probe 9/9 + candcheck 0; exp_struct 9/9 + candcheck 0.
- **Launch / completion overhead study (H100, scratch/runs31/launch_gap{,2,3}.py)**: in a graph [stamp A] -> [B] -> [stamp C]
  the gaps around real rd kernels are 1.47-1.57 us (A end -> first CTA) + 1.06-1.12 us (last CTA -> C), and EMPTY kernels
  with rd launch shapes (144-512 CTAs x 256-512 threads) show the same 2.1-2.4 us vs 1.5 us for one 32-thread CTA:
  grid size, not code (registers / smem / body irrelevant). But judge-style EVENT timing of one-kernel graphs hides most
  of it: empty 1x32 4.96, 1x512 4.93, 144x512 4.93, 256x512 5.09, 512x256 5.38 us (torch's add kernel, the harness's
  fixed cost, 5.34: its cold load/store makes the subtraction 0.4 us generous). So only CTA counts >= ~256 cost
  (+0.16 / +0.45 us at 256 / 512), and the tuner already measures it. o m=1/8 (512 CTAs) WR2 (256) was +0.12 slower on
  the H100 anyway. The ~1.3-1.5 us between the H200 timelines' last CTA end and the judge time is mostly measurement
  framing (timeline t0 = first CTA start), not a fixable per-shape tax.
- **Fewer-CTA twins (CTA_EXP=1 mk_struct_exp.py -> exp_cta.py, H100 cold bucket_ab)**: o m=1 / 8 WR4 (128 CTAs x 1024
  threads) 4.38-4.48 / 4.64-4.74 vs the 512-CTA WR1 picks 4.32 / 4.61 (tie-to-worse); qkv m=16 (2,1,4,4) WR4 11.7-15.4 and
  WR2 29-35 us (pathological with the cluster-4 K split) vs 10.30. Per-CTA efficiency outweighs the ~0.45 us launch cost
  of 512 CTAs. Closed.
- **VEI / VS twins at m=16 (H100 cold bucket_ab, all exact / candcheck 0)**: unpooler m=16 (exp_u16.py): VS twins
  4512404318718001 (WR2) 16.77 / 4512404318715953 (WR1) 16.80 vs picks 16.61 / 16.64 (VEI-only twins 16.93-17.25);
  qkv m=16 (exp_vs16.py) VS 10.40-10.85 vs 10.08-10.18; o m=16 VS 5.44-5.50 vs 4.67-4.86 (much worse). VS won pooler m=16
  on the H200 where the H100 could not tell, so v144 may carry the two unpooler m=16 VS twins as H200 options
  (mk_v144.py --add "unpooler:16:('rd', 2, 2, 4, 1, 4512404318718001)" --add "unpooler:16:('rd', 2, 2, 4, 1, 4512404318715953)").
- **Partial-warm H200 emulation (bucket_ab.py PWARM=0.5: after the flush, every 2nd 1 MB chunk of the candidate's weight
  buffer re-touched into L2, ~5 TB/s effective) does NOT predict the H200**: qkv m=1 ranks the H200 winner (SWE-BQ ST2,
  12.35-12.4 H200 tuner) near the bottom (12.58 vs 10.30 best) and splits candidates into two groups ~2 us apart (all
  buffers correctly touched: pwarm_dbg.py), unlike both the cold H100 (all within ~0.3 us) and the H200. Mixed L2-hit /
  DRAM latency per unit changes the schedule-sensitive variants differently. Closed; the H200 tuner remains the only judge.
- Per-load value of 1 judge-us (geomean %): d1 0.50, v1 0.48, d16 0.36, d32 0.33, v16 0.26, v32 0.20 -> small-m us are
  worth 2-2.5x m=256 us. Excess over the H200 stream floor (1.9 + MB / 4.64, v137bqx_s judge us): d1 qkv +0.77 / unp
  +0.47 / pooler +0.31 / router +0.04 / o -0.05; v1 qkv +0.90 / router +0.84 / pooler +0.74 / unp +0.42 / o +0.13; d16
  qkv +1.33 / pooler +1.06 / router +0.97 / unp +0.95 / o +0.37; **d32 qkv +2.62 / unp +2.00 / pooler +1.70 / o +1.48 /
  router +1.46 (9.3 us = the biggest small-m pool, ~3% geomean if fully closed)**. Re-derived and found already closed:
  F11 + side-warp escapes (SWE alone costs +0.25..+3 us on pooler / o / unpooler), zs4-style cluster-pair router at
  m=8/16 (x ingest), m=128 retilings (ingest vs exchange model: qkv m=128 designs within ~10% of dg on paper), m=256
  custom GEMMs (smem port). New, cheap: o m=32 rd WR=4 / WR=8 twins (x read once per 64-128 rows instead of per 32;
  scratch/runs31/exp_o32.py via mk_v144.py --add), H100 A/B pending.
- **o m=32 strips-per-CTA A/B (exp_o32.py, H100 cold bucket_ab, all exact)**: rd (4,1,4,1) WR2 LEAN (current cand) 5.63 |
  WR4 5.82 (no LEAN) / 5.98 | ol 6.14 | (4,1,2,1) WR4 6.75 | (4,1,8,1) WR2 6.85 | WR8 7.97 | 1024-thread WK8xWR4 / WK4xWR8
  9.79 / 12.58 (64-register cap -> STACK 64 / 72 B: never ship 1024-thread MT=4 rd). Sharing x across 4-8 strips buys
  nothing locally; the <= 512-thread WR4 twins go to the H200 tuner anyway (exp2). o m=16: the plain (2,4,4,1) WR4 code
  8392801 is fastest on the H100 (3.97 vs 4.26-4.61 for the UN2/LEAN twins the H200 picks) - H100 again opposite to H200.
- **og MW=2 for o m=256 (scratch/runs31/mk_ogmw2.py)**: og already supports 128-row CTAs with NT-token tiles (grid.y,
  og_run's `MW > 1 && m % NT == 0`); never instantiated / dispatched (Python passed MW=1). New twins ('og', 128, NWG,
  1, STG, 1, 2): 128 rows x 128 tokens, grid (64, 2) = 128 CTAs, per-SM ingest 512 KB (W 256 + x 256) vs og(256)'s
  640 KB (W 128 + x 512). kernel_fn guard: an MW=2 pick at m % 128 != 0 falls back to the bucket's MW=1 og (og(256)
  covers m <= 256). REG 90 (NWG 1) / 58 (NWG 2), no stack. In exp2 (+ pooler / unpooler m=32 rd WR4 x CS2 twins that
  the H200 never timed, o m=32 WR twins, unpooler m=16 VS twins).
- **exp2 (scratch/runs31/exp2.py, module muse_proj_exp2d; validated 9/9, candcheck 0 o / pooler / unpooler, nearcheck +
  og guard PASS at o m=129 / 200 / 255) local H100 A/B (cold bucket_ab)**: o m=256 lt 8.10 / og(256) 8.19 vs og MW=2
  9.06 (STG 6) / 9.28 (STG 5) / 9.86 (NWG 2); pooler m=32 mq 17.57-17.73 vs rd MT4 WR4 CS2 19.39-19.87, WK8 WR2 CS2
  21.41; unpooler m=32 wq 18.18-18.56 vs rd WR4 CS1 19.07, CS2 21.95; (4,1,2,2) WR8 CS2 fails at launch ("invalid
  argument") -> dropped; unpooler m=16 VS twins 16.70 / 16.93 vs picks 16.58-17.18 (tie); o m=32 WR4 5.63 vs WR2 5.73
  (tie). Sent to the H200 anyway (exp2_chk): the small-m rd verdicts have flipped there before.
- **o m=32 / m=16 no-x ablation (exp_nox.py, rd code bit 26 without BQ = AB_NOX, wrong output, H100 cold)**: o m=32 rd
  (4,1,4,1) WR2 5.34 (non-LEAN) / 5.31 (LEAN) vs no-x 5.15 -> x loads cost ~0.2 us locally; o m=16 no-x is slower (path
  change). The "x in shared memory" rd mode (XS) for o m=32 is worth <= ~0.2 us on the H100: not built without H200 evidence.
- **[diag nox] hook (scratch/runs31/mk_diag_nox.py, now inside tonight's exp2.py; 9/9 PASS, no new stack)**: prepare() times
  each base rd candidate vs its plain (no UN2 / LEAN) twin vs plain + AB_NOX (code bit 26, x replaced by constants, WRONG
  output, never in CANDS) and prints the x-load cost. H100 (in-prepare timing): o m=32 +0.29, qkv m=16 +0.16, pooler m=16
  +0.10, unpooler m=16 +0.19 us (o m=16 -0.32: path change). The H200 numbers decide whether an x-in-smem rd mode pays.
- **XPF twins (rd code bit 20: each CTA bulk-prefetches its 1/grid share of x into L2 at t = 0, exact)**: "neutral on
  H100" (Session 20) and never timed on the H200; no current candidate used it. Tonight's exp2 now also carries 22 XPF
  twins of the top-2 v137 H200 codes (o / pooler / qkv m = 1 / 8 / 16) and of the unpooler m = 1 / 8 / 16 lead
  candidates (module muse_proj_exp2x, 756 KB, 222 cands). Rationale: on the H200 the first x misses queue behind the
  W burst; the [diag] nox lines and the XPF twins together say whether x delivery matters there.
- **Option-bit survey of the current rd candidates (sub_v143mxs, 148 rd cands)**: o / unpooler m = 1 / 8 never vary CP (0),
  NE, XJ or OB; their variation is only escape handling (VEI / VEE / VS / b22) and trims (UN2 / LEAN). pooler m = 1
  varies NE; qkv m = 1 / 8 vary occupancy, CP, NE, BQ, SWE, MX; m = 16 picks run CP 2. Every option here survived
  several H200 tuner rounds and judge-evidence pruning; XPF (bit 20) is the only rd option never timed on the H200
  (tonight's exp2). The cheap twin space is close to exhausted; further gains need kernel changes.
- exp2 also gets wq **xpf** twins for qkv m=32 (('wq', 32, 1, 3, 16, 16|12, 1, 4, 1, 1): ch[9] -> abl_dp bit 28, the x
  producer prefetches the CTA's x tiles into L2 at the start; runtime flag, no new instantiation). xpf was H100-neutral
  at m=32 (qkv 13.15 -> 12.99) and survives in the unpooler m=32 list, but qkv m=32 never had an xpf twin on the H200.
- **exp2 final (muse_proj_exp2x, 756 KB, 224 cands: + 22 rd XPF twins + 2 qkv m=32 wq xpf twins + [diag] nox hook)**:
  9/9 PASS, candcheck 0 (o / pooler / qkv / unpooler). [diag] nox, H100 in-prepare (401 reps): x-load cost o m=32 +0.42,
  qkv m=16 +0.42, unpooler m=16 +0.35, pooler m=16 +0.22 us. XPF twins, H100 cold bucket_ab: pooler m=8 -0.09 / -0.13,
  pooler m=16 +0.10 / +0.16, unpooler m=16 -0.06 / -0.19, qkv m=8 -0.13 us (noise level). If the H200 x cost per m=16 /
  32 shape is >= ~0.3 us, the next kernel step is rd "XR": x fragments through the per-warp cp.async ring (slot + MT KB,
  lane-interleaved 16 B chunks), arriving with their unit instead of via just-in-time LDG.
- XR (x through the cp.async ring) held back: the H200 small-m rd loops are issue-sensitive, and XR replaces each x LDG
  by a cp.async plus an LDS (more instructions); the instruction-cutting lever for x is ST (strips sharing one x
  fragment), which exp_struct's ST twins already test tonight. Re-decide after the H200 [diag] nox numbers.
- What a ~1.64 entry plausibly looks like vs v137bqx_s (per-load): d1 +1.3%, d16 +2.7%, d32 +6%, v1 +1.3%, v16 +7%,
  v32 +4% -> about -3 us at d32, -4 us at v16, -3 us at v32: the leaders most likely have better m >= 32 kernels
  (qkv m=32/128/256, o m=32/256, routers m >= 128), not a better small-m format.
- **Unpooler slice ST=1 twins (exp_slice2.py, H100 cold bucket_ab, 151 reps; noisy: other projects' unlocked GPU jobs)**:
  m=1 (1,2,32,1) 1.95-2.66 / (1,2,16,2) 2.08-2.62 / (1,2,8,4) 2.14-2.82 / new (1,1,16,2) 2.40-2.69 / (1,1,32,1) 2.43-2.53;
  m=8 (1,2,8,4) 2.59-3.39 / (1,1,16,2) 2.59-2.94 / (1,1,32,1) 2.66-2.91. No local signal beyond +-0.3 us; the 8 ST=1
  twins ride in exp2 (module muse_proj_exp2y, 232 cands) next to tonight's (1,2,32,1) / (1,2,16,2) slice twins.
- New helper scratch/runs31/auto_v144.py <base.py> <logs..>: per bucket, every candidate not in the base build vs the
  base's best (round 1 / round 2 tuner us) and the mk_v144.py --add lines for picks or >= MARGIN wins.
- **probe_v143mxstl H200 check (9681e62aa5bf4673, 1.5450 with RD_TL stamps; ran 16:11-16:13)**: **MX loses** (qkv m=1
  MX-base -0.1 / +0.0, best MX 12.9 vs non-MX 12.8; m=8 +0.2 / +0.2 / +0.2 / +0.0; tl4: MX alt end max 8.48 vs pick 7.57 at
  m=1) -> v144 drops MX. **Unpooler slice (1,2,32,1) (64 CTAs x 32 warps, no cluster) wins** m=1 7.4 vs (1,2,16,2) 7.5 /
  (1,2,8,4) 7.6, m=8 7.6 vs 7.8 / 7.8 (tuner; picks (1,2,32,1) at both). pooler m=8 TL2 twin -0.2 (pick).
  tl4 phases (us from each CTA's start, med/p90/max over CTAs, median of 16 runs): big streams end on a CTA tail:
  pooler m=8 loop 10.91/11.23/11.76, end 11.61/12.01/12.29; pooler m=1 loop 10.91/11.19/11.66; unpooler m=16 loop
  11.35/11.67/12.17; qkv m=1 loop 6.51/6.80/7.18, end 7.04/7.26/7.57 -> **loop-end spread (max - med) 0.67-0.85 us** plus
  **post-loop 0.45-0.7 us** (loop -> smem barrier 0.13-0.44 = intra-CTA warp skew; smem -> end 0.24-0.42 = WK-partial sum +
  BF16 stores). o m=1/8/16: all data at ~3.0-3.4 (= DRAM time), post 0.33-0.46. Slice (1,2,32,1): data 1.89, end 2.34/2.45.
- **CTA loop-end spread is mostly random per run (scratch/runs31/spread_sm.py, H100, RD_TL build, 24 cold runs of the H200
  picks)**: within-run max - median 0.61-0.81 us (o m=16 0.39); rank correlation of per-CTA loop ends between runs only
  +0.26..+0.34 (pooler m=1/8, unpooler m=16, o m=16), +0.55 qkv m=1; per-CTA std across runs 0.35-0.46 us ~ the spread of
  per-CTA means (0.39-0.46); blockIdx -> SM mapping is stable; the run's slowest CTA changes from run to run. => a static
  per-SM rebalance could address at most ~1/3 of it; dynamic cross-CTA balancing needs a combine (BQ-style u64 atomics
  ~0.5 us round trip, or ~0.75 us cluster barrier + DSMEM) that costs about what it saves. Weight L2 prefetch (rd bit 21,
  PFA bit 44) was much worse earlier. Spread stays.
- **AR (barrier-free CTA reduction by red.shared.add.f32 + last-arriver store, scratch/runs31/mk_ar.py, code bit 59 via
  MX & 2): exact (candcheck 0) but MUCH slower on H100** (bucket_ab, 201 reps): pooler m=1/8/16 +0.29/+0.29/+0.51,
  unpooler m=1/8/16 +1.16/+0.67/+1.16, o m=1/8/16 +1.18/+1.31/+1.60 us. sm_90 compiles shared FP32 (and u64) atomic add
  as an ATOMS.CAST.SPIN loop; warps that finish together (all of them, at small m) storm the same 128 words. Closed.
- **SCORED sub_v143mxs (2c780d85b91b4996) = 1.5778** (slow node: d16 46.87 / d32 51.25 / v16 65.51 vs v137bqx_s 46.16 /
  50.73 / 64.49; board best stays v122_s 1.6007). Tuner: qkv m=1 picks an MX + TL2 twin (MX-base -0.1, best qkv m=1 judge
  so far 8.45), qkv m=8 MX loses again (+0.3) -> drop MX at m=8 only; unpooler slice structures tie (m=1 all 7.3, m=8
  (1,2,8,4) 7.3 vs (1,2,32,1) 7.5: the probe's (1,2,32,1) win was noise); TL2 twins win qkv m=1 (-0.3/-0.2), pooler
  m=1/8 (-0.1/-0.2). o m=32 picked rd (9.60 vs ol 9.82 tuner) but judged 6.52 (ol 6.10 in v137bqx_s).
- **Judge evidence for cross-family picks (route_judge2.py + per-run tuner margins)**: o m=256 og picked -> judge ratio
  avg 1.068 (3 runs), lt picked -> 1.046 (9 runs) while the tuner margins are +-0.1-0.6 us noise -> v144 drops lt at
  o m=256. o m=32: rd picks judged 6.22 / 6.52 vs ol 5.95-6.10 (12 runs) although the tuner ranked rd ahead -> v144
  drops rd at o m=32. qkv m=1: TL2 twins (with or without MX) tie at the top (round 2 12.35 / 12.35); the MX+TL2 pick
  judged 8.45 vs 8.77 for the SWE-BQ-ST2 pick on an equally fast node (sglang 13.89 both) -> keep MX at m=1, drop at m=8.
- Dynamic cross-CTA unit claiming with BQ-style u64 fixed-point combines (idea for the random CTA spread): estimated net
  ~0.2 us per big small-m shape (spread 0.7-0.85 minus the remaining work at full DRAM rate ~0.3 minus one L2 atomic
  round trip ~0.3 on the critical path) -> not built.
- **[diag] esc (scratch/runs31/mk_diag_esc.py: base vs escape-free twin, code bit 27 with BQ / SWE stripped, timing only,
  never in CANDS)**: CHECK exp3d (= v144draft + diag, muse_proj_exp3d, 753 KB, 9/9 PASS, no new stack) launched
  16:38:38 as 5db8fc5dc2854ee2. H100 in-prepare (2 runs): o m=1/8/16 +0.06..+0.67 (escape-free SLOWER), pooler m=1/8
  -0.16..-0.22, pooler m=16 +1.86 (twin path slower), unpooler slice +0.16/+0.32, unpooler m=16 -0.13/-0.29, qkv m=1/8/16
  -0.03..-0.35 us: locally the escape path costs <= ~0.3 us; the H200 numbers decide whether escapes still matter.
  v144draft = v143mxs --mx-drop m8, drop rd at o m=32, drop lt at o m=256 (178 cands).
- **CHECK exp_struct (02c7468aad974407) = 1.5879** (d1 33.30, d16 46.13, d32 50.59, v1 34.03 (best so far), v16 64.10,
  v32 82.24): of the 57 WR2 / WK / ST twins only o m=8 (1,2,8,1) WR2 274890492133 was picked (round 2 -0.09 = noise);
  pooler m=16 WK / ST variants +0.4..+2.5, o m=16 (2,2,8,1) +1.3. Structural twin space closed. qkv m=1 again picks the
  MX+TL2 twin (MX-base -0.2/-0.1, judge 8.62); qkv m=8 MX +0.2/+0.3 (drop confirmed). o m=32 rd pick judged 5.88 this
  time (rd: 6.22 / 6.52 / 5.88 vs ol 5.95-6.10): keep ol only (lower variance). o m=256 og 8.94.
- **CHECK exp2 (8bf8903460914259) = 1.5641** — no new winners: og MW=2 at o m=256 loses (13.47-14.88 vs og 12.74 / lt
  12.64 tuner us); o m=32 rd WR4 / WR8 +0.5..+2.8 vs WR2; pooler / unpooler m=32 rd MT4 (CS 1/2) 21.9-25.3 vs mq 18.6 /
  wq 18.3; rd XPF twins mostly +0.1..+0.5 (o m=16 +0.3/+0.5, qkv m=8 +0.4; best qkv m=16 -0.3 / +0.0); wq xpf qkv m=32
  +0.2/+0.2; unpooler slice ST=1 twins tie (m=8 picked (1,1,16,2) at 7.52, all within 0.15). pooler m=128 picked wqxp
  (judge 20.59 vs lt's usual 19.95-20.15). **[diag] nox on the H200 (x-load cost of the rd base, 401 reps): o m=32 +0.64,
  qkv m=16 +0.45, unpooler m=16 +0.26, pooler m=16 +0.19 us (o m=16 -0.35: no-x changes the path)** -> an rd x-delivery
  change (XR / XS) could recover a part at m=16 (~0.2-0.4 us on d16), o m=32 runs ol.
- **SCORED sub_v144 (2f31ac079f3c457a, launched 16:46:46)** = v143mxs - MX twins at qkv m=8 - rd at o m=32 - lt at o
  m=256 (178 cands, muse_proj_v144; validated: 9/9, candcheck 0 all layers, nearcheck 0 incl. o m=129/200/255 on og,
  seed 99 0, stack 0 except 8 pre-existing 8 B kernels).
- **qkv cluster-8 WK=2 twins (exp4.py: (2,1,2,8) / (1,1,2,8), 1152 CTAs of 64 threads, OB 10, ~8.7 CTAs per SM vs the
  m=16 pick's 4/5 split on 124 SMs)**: exact (candcheck 0, 9/9) but H100 cold A/B far slower: qkv m=1 11.68 vs 10.02,
  m=8 12.64-12.74 vs 9.73, m=16 13.31-13.38 vs 10.14 us (1152-CTA launch + 8-way cluster reduction). Closed, not sent.
- tonight's same- family runs 1.5641-1.5879 (single-run node noise +-1.5%). Closed tonight (H200 / H100 evidence): MX at
  m=8, slice structures (tie), struct twins, og MW=2, rd at m=32, XPF, AR epilogue (CAS atomics), cluster-8 qkv, dynamic
  CTA balancing (net ~0.2 us). Measured H200 pools still open (all ~0.1-0.4% geomean each): (1) x-load cost at m=16 rd
  (qkv 0.45, unpooler 0.26, pooler 0.19 us; XS impossible (slices > smem), XR = +4 cp.async per unit); (2) TL2-style
  early tail loads for ST=2 configs (o m=1/8, pooler / unpooler m=16; TL2 gave -0.1..-0.3 on ST=1 configs on H200); (3)
  small-m post-loop 0.45-0.7 us (barrier skew + WK-partial sum + scalar BF16 stores) - only non-atomic rewrites; (4)
  [diag] esc result (exp3d) decides whether escapes still matter. Big structural levers (m=128/256 walls, format,
  router) re-derived and closed again.
- **CHECK exp3d (5db8fc5dc2854ee2) = 1.5827** (= v144draft + [diag] esc; best d1 33.06 / d16 45.45 / d32 50.42 so far).
  **H200 escape cost (base minus escape-free twin, 401 reps)**: pooler m=1 0.26, m=8 0.19, unpooler m=16 0.51, qkv m=1/8/16
  ~0 (0.00 / 0.03 / 0.03), o m=1 0.03 us; positive deltas (escape-free slower: o m=8 +0.32, o m=16 +0.83, pooler m=16
  +2.72, slice +0.42/+0.45) are path changes of the twin, not costs. => escapes still cost ~0.2-0.5 us on the big streams
  only (~1 us over d1 / v1 / d16, <= ~0.3% geomean): not a lever worth a new escape design.
- TL2 for ST = 2 configs (o m=1/8, pooler / unpooler m=16): infeasible as is - o m=1/8 run OB 4 (4 x 256-thread CTAs per
  SM) at the 64-register cap (61-64 used), pooler / unpooler m=16 at ~100-128 registers with 2 CTAs per SM (cap 128); a
  2-unit tail buffer (+24 registers) would cost occupancy. Not built.
- **SCORED sub_v144 (2f31ac079f3c457a) = 1.5789** (d1 34.50 slow node, v32 80.77 best so far; board best stays v122_s
  1.6007). Tonight's same-family runs: 1.5778 / 1.5789 scored, 1.5879 / 1.5827 / 1.5641 checks -> true level ~1.58-1.585.
  cuMemGetAllocationGranularity on H100: minimum = recommended = 2 MB (no larger pages via VMM): TLB/page-size idea closed.
- **WR4 twins (128 CTAs x 1024 threads instead of 512 x 256) for o m=1/8 + unpooler m=16 (exp5.py, exact, 9/9)**: H100
  cold A/B noisy (shared GPU): o m=8 274890494181 WR4 3.74 vs 4.32 in run 1 but 4.48 vs 4.32 in run 2; o m=1 best WR4
  4.22 vs 4.29; unpooler m=16 WR4 +0.3..+0.6 (worse). Sent as CHECK exp5 (the 512-CTA launch skew is an H200 question).
- **CHECK exp5 (641ef3bb88a04727) = 1.5682** (slow node): WR4 (128 CTAs x 1024 threads) twins - o m=8 274890494181 picked at
  round 2 -0.10 (noise; judged 4.91, ratio 1.356 vs the WR1 picks' 1.38 average), o m=1 +0.10..+0.20, unpooler m=16
  -0.10/+0.03 and +0.70. The 512-CTA launch skew is not recoverable this way. Closed.
- **Night summary Nov 2 (H200 16:00-17:30)**: 2 scored (1.5778, 1.5789) + 5 checks (1.5450 instrumented, 1.5879, 1.5641,
  1.5827, 1.5682); board best stays v122_s 1.6007. Every twin family tried tonight is closed or a tie; the code family's
  true level is ~1.58-1.585. Newest best code: scratch/runs31/sub_v144.py.
- Escape-path variants for the big-stream picks are already covered (VEP: MT=2 occupancy step, H100 +1.2 / +4.3 us;
  VEE / VEE2 / VEI / VS / SWE all H200-tested): the measured 0.2-0.5 us escape cost (pooler m=1/8, unpooler m=16) is what
  remains after them. Outlook written 17:35 UTC: remaining measured pools are ~0.1-0.4% geomean each (x-load at m=16,
  escapes on big streams, post-loop reduction); #1 needs ~+4.5% true. Keep harvesting; no luck-farming scored runs.
- **CHECK exp6 (qkv m=1/8 TL2 twins: + LEAN / VEE / VEP / BQ-SWE bases; exact, 9/9, candcheck qkv 0 on seeds 5151 / 99,
  one new 8 B stack kernel)** launched as an H200 question (TL2 was the only clear H200 win tonight: qkv m=1 -0.2..-0.5).
- **CHECK exp6 (8124cb0ce0a8416b) = 1.5978** (v1 33.92 / v16 63.61 best so far: mostly node luck): qkv m=8 picks the new
  BQ+SWE+TL2 twin 13510936379785329 (round 2 -0.09) judged 8.53 (ratio 1.598 vs 1.558-1.595 for its non-TL2 base in
  tonight's runs); qkv m=1 BQ+SWE+TL2 ties (+0.04); LEAN / VEE TL2 twins +0.2..+0.3.
- **SCORED sub_v145** = v144 + qkv m=1/8 BQ+SWE+TL2 twin + o m=8 WR2 (274890492133) / WR4 (274890494181) twins (all picked
  once tonight; 182 cands, muse_proj_v145; validated 9/9, candcheck 0 all layers, nearcheck 0, seed 99 0, no new stack).
- **SCORED sub_v145 (940510fa6cec42e1) = 1.5773** (d1 1.792 best so far, v1 2.189; slow big shapes: d32 1.495, v16 1.308,
  v32 1.230). qkv m=8 BQ+SWE+TL2 twin picked again, judged 8.86 (ratio 1.594; 1.598 in exp6 vs 1.558-1.595 for the base):
  ~+1% on qkv m=8 (~0.09 us). Board best stays v122_s 1.6007. Tonight scored: 1.5778 / 1.5789 / 1.5773; checks 1.5879 /
  1.5827 / 1.5978 / 1.5682 / 1.5641 (+ 1.5450 instrumented): same family, true ~1.58-1.585. Newest best code: sub_v145.py.
- **Tuner mis-pick audit (scratch/runs31/tune_agg2.py over 12 H200 logs)**: picks are almost always the best-mean
  candidate; expected excess of the picked vs the best-mean candidate summed over all buckets ~0.5 us (pooler m=8 +0.05,
  pooler m=128 +0.06, qkv m=1 +0.07, unpooler m=1 +0.05): <= ~0.15% geomean. **sub_v146 = v145 minus 61 candidates that
  were never picked in >= 4 H200 runs and averaged >= 0.25 us behind** (>= 3 kept per bucket; 121 cands; validated 9/9,
  candcheck 0 all layers, nearcheck 0, seed 99 0, no new stack). Sent as CHECK v146_chk (base for Nov 3, not scored).
- **CHECK v146_chk (86306ce25dfa48e3) = 1.5790** (pruned 121-candidate set works on the H200; d32 1.545 best so far, v32
  1.219 slow node). Tonight ends with 2 scored + 2 checks unused (no new code worth a scored run; no luck-farming).
  Base for Nov 3: scratch/runs31/sub_v146.py (= v145 pruned). rx at o m=32 could be re-added cheaply (RX_LIST line 56 +
  CANDS; judge 1.122 x4 vs ol 1.114) but is worth ~0.04 us.
- **TPF (scratch/runs31/mk_tpf.py; rd code bits 60-61 -> MX template bits 2-3): lane 0 of every main warp bulk-prefetches
  (cp.async.bulk.prefetch.L2, evict_last) its last 1 / 2 units right after the prologue loads**: exact (9/9, candcheck 0;
  2 new 32 B stack kernels). H100 cold A/B (151 reps): pooler m=1 +1.31 / +1.73, pooler m=8 +0.73 / +1.34, unpooler m=16
  +0.41 / +0.35, qkv m=16 -0.10 / +0.38 us (TPF 1 / 2) - the old prefetch verdict again on the 50 MB streams. Sent as CHECK
  exp7 anyway (free; the H200 differed from the H100 on TL2).
- **CHECK exp7 (bd531b84fe354496) = 1.5782: TPF loses on the H200 too** (round 1 vs base): pooler m=1 +0.30 / +0.70 (TPF
  1 / 2), pooler m=8 +0.40 / +0.80, pooler m=16 +0.20 / +0.10, unpooler m=16 +0.30 / +0.20, qkv m=8 +0.90 / +1.00, qkv m=16
  +0.20 / +0.30, o m=16 +0.80 / +0.80. The small-m loops run at about the DRAM rate, so any front-loaded L2 prefetch
  traffic delays the start by more than the L2-resident tail saves. Prefetch line closed for good (rolling, all-unit,
  tail-only, weights and x).
- Idea queued for the Nov 3 H100 phase: **dual-path split-K exchange** for dg (qkv m=128, cluster-4 epilogue tail
  0.8-1.8 us = 30 KB per CTA at the measured ~23 GB/s/SM DSMEM rate) and wqx (unpooler m=128 S=2 epilogue ~1.8 us):
  route about half of each CTA's outgoing partials through DSMEM (st.async) and half through L2 (st.global + cluster
  barrier release/acquire, owner reads), so both ~23-30 GB/s/SM channels run in parallel. Estimate -0.5..-1.0 us on qkv
  m=128 and ~-0.6 on unpooler m=128 (~+0.3% geomean together) if the L2 round trip overlaps.
- **SCORED sub_v146** (= v145 minus 61 never-picked candidates; validated + H200-checked 1.5790) submitted 18:06 UTC: the
  newest best code; if it tops 1.6007 it becomes the board-best run whose code the final reruns use (instead of v122's).
- **SCORED sub_v146 (0616446b573849db) = 1.5708** (slow node: d1 34.45, v1 35.74). Tonight's scored runs 1.5778 / 1.5789 /
  1.5773 / 1.5708 (median ~1.5776), checks 1.5641-1.5978: the code family's true level is ~1.58. Board best stays v122_s
  1.6007. Stopped for the night with 1 scored + 1 check unused.
- **Out-of-order unit consumption probe (scratch/runs31/ooo_probe.cu + ooo_local.py, H100, graph-relative us, 8 units of
  1536 B per warp, 3 x 16 B per lane + 0 / ~40 ALU ops per unit)**: qkv size (144 CTAs x 16 warps, 28 MB): register double
  buffer (rd ST=1 style) 9.28 / 9.57 | TMA ring, one bulk copy per unit, in order: CP2 15.04 / 14.40, CP4 18.69 / 18.82 |
  same ring consumed in completion order (per-slot mbarrier test_wait): CP2 11.84 / 12.35, CP4 18.11 / 17.73. pooler size
  (128 x 32 warps, 50 MB): register 15.94 / 16.10 | TMA in order CP2 15.68 / 16.19, CP4 16.83 / 17.22 | completion order
  16.77-18.11. => out-of-order consumption needs per-unit TMA completions, and per-SM bulk-copy issue (~80-145 clk per
  copy) makes 1.5 KB units far slower than register LDG rings; bigger copies re-couple the warps. The register ring is
  at the stream floor on both sizes. The sv note's "needs out-of-order processing" line is closed by this.
- **Router ring depth (exp8: rtz / rtzy STG 3 / 4 / 5 twins of the m=128 / 256 picks; exact, candcheck 0; H100
  scratch/runs31/router_ab.py, 201 reps)**: m=128 STG 8 10.59-10.75, STG 5 10.59, STG 4 11.65, STG 3 13.02; m=256 STG 7 12.51,
  STG 5 12.74, STG 4 13.15, STG 3 14.88 us. Shallower rings lose: the routers are per-SM-ingest bound (256 KB per CTA at
  ~100 GB/s), not serialized data/compute (the "no data -2.4 us" ablation is the ingest itself). Closed.
- **Unpooler slice with fewer warps / all units in one step (exp9: (1,4,16,1), (1,2,16,1), (1,8,8,1), (1,4,8,1), occ bit
  cleared; exact, candcheck 0)**: H100 cold A/B (301 reps, the slice behaves alike on H100 / H200): m=1 2.91-3.26 vs best
  existing 2.40-2.66; m=8 2.72-3.04 vs 2.56-2.62 us. Closed.
- **Deeper cp.async rings for the big streams (exp10: CP 2 / 3 twins of pooler m=1 / 8 and CP 3 of pooler / unpooler m=16
  picks; exact, candcheck 0)**: H100 cold A/B (151 reps): pooler m=1 CP2 tie / CP3 +0.8..+1.0, pooler m=8 CP2 +0.4 / CP3
  +1.0..+1.2, pooler m=16 CP3 +0.2..+0.4, unpooler m=16 CP3 +0.6..+0.9 us. Sent as tonight's last CHECK exp10 (the H200 has
  disagreed with the H100 on ring / tail effects before: TL2).
- Every timed shape launches exactly one kernel (scratch/runs31/launch_count.py, torch.profiler): no hidden launches.
- **Literature check (Nov 2 18:45 UTC; web)**: ZipServ TCA-TBE (3-bit top-7 exponent codes + full-BF16 fallbacks via
  popc-indexed buffer, ~11.2-11.3 bits/weight; mma.sync register decode; 1.3x over cuBLAS only on RTX4090 / L40S, "limited
  on A100 / H800"), Cloudflare Unweight (Apr 2026, H100/H200: Huffman exponents over a 16-value palette + verbatim rows,
  ThunderKittens WGMMA reconstructive matmul; END-TO-END PENALTY vs BF16 of 41% at batch 1 .. 30% at 1024 on H100),
  DFloat11 (Huffman + SMEM LUTs, decoupled decode), SplitZip (KV cache; fixed 4-bit top-16 exponent code + sparse escapes,
  = our d9 idea). None beats BF16 on Hopper at small batch; our 12-bit d9 (~1.1 int ops / weight, ~25% faster than BF16
  streams on the H200) is ahead of the published state of the art. No format to adopt.
- **Dynamic tail claiming probe (scratch/runs31/dyn_probe.cu + dyn_local.py, H100)**: each warp streams KU - T units
  statically, then claims the pool of every warp's last T units through one global counter (prefetched claim) and adds
  lane partials with BQ-style u64 count+value atomics (last contributor stores; pool counter self-resets): qkv size
  (144 x 16 warps) static 9.54 vs dynamic T1 14.94 / T2 16.67; pooler size (128 x 32) 16.19 vs 24.48 / 27.65 us. The claim ->
  load -> atomic chain per tail unit (~2-3 us) dwarfs the 0.3-0.85 us spread it should remove. Closed (with the earlier
  intra-CTA claiming loss, dynamic balancing is closed in every form tried).
- **exp10 H200 check (445e2e8c985445e8, 1.5861)**: deeper cp.async rings (CP2/CP3 twins of the pooler m=1/8 picks, CP3 of
  pooler / unpooler m=16) never win on the H200 either: pooler m=1 CP twin +0.00/+0.07 (tie), others +0.1 .. +1.3 us.
  Ring depth closed on both GPUs.
- **DSMEM pull vs push (scratch/dsm2/dsm2.cu + dsm2.py / dsm2b.py, H100, 384-thread CTAs, 1 CTA/SM)**: remote loads
  (ld.shared::cluster.v4, 256 / 384 threads, 4 / 8 loads in flight, summed as a split-K reduce would) move the same
  ~13-16 B/clk per SM as st.async / bulk pushes (cluster 2: 32 KB 2265 clk pull vs 2263 bulk push; cluster 4: 96 KB
  6266 vs 6217), and even ONE cluster alone gets only 16.4-18.5 B/clk per SM: a per-SM DSMEM port limit, not fabric
  contention. With the L2 leg's release / flag latency (~1 us under load) the queued "dual-path DSMEM + L2 split-K
  exchange" cannot beat DSMEM alone for 16-64 KB exchanges: closed before building. The m=128 split-K epilogues
  (dg cluster 4, wqx pair) stay ~1.3 us per 32 KB exchanged.
- **CHECK exp11 (eceb685f003941cf, launched 19:27:47)** = v146 + L2H twins (scratch/runs31/mk_l2h.py: rd code bit 59 ->
  MX & 2, every rd::kern weight load as ld.global.nc.L1::no_allocate.L2::256B) of the 12 small-m picks (qkv / pooler /
  o / unpooler m=1/8/16); local: 9/9, candcheck 0, no new stack frame (the 9th 8-B kernel is the L2H twin of the pooler
  m=8 pick, whose base already has it); H100 bucket A/B: twins = bases (qkv m=1 10.56 vs 10.50, pooler m=1 16.64 vs
  16.67, o m=16 4.77 vs 4.93): an H200 DRAM-burst question only.
- **rd "XS" (x slice resident in shared memory, fragments by LDS) feasibility**: the x slice is per CTA, so it only fits
  where few CTAs share an SM: o at every m <= 32 (K = 1024: 2 / 16 / 32 / 64 KB; o m=16 pick (2,4,4,1) WR 4 = 128 CTAs x
  16 warps, o m=1/8 (1,2,8,1) ~4 CTAs/SM x 2-16 KB) and the unpooler slice m=1/8. Not the big m=16 picks: unpooler
  (2,2,4,1) runs ~4 CTAs/SM (4 x 128 KB), qkv (2,1,4,4) ~4.4 CTAs/SM (x 64 KB each), pooler m=16 x 256 KB. Upper bound
  = the H200 [diag] nox cost (o m=32 rd 0.64 us; m=1/8 smaller): ~+0.2-0.35% geomean if rd + XS takes o m=32 from ol
  and trims o m=1/8/16. Queued for the Nov 3 H100 phase (twins: XJ 2 + XS bit, bulk copies of the m slice rows by m
  threads into a 16-B-padded [token][k] tile, one mbarrier, wait before step 0).
- **CHECK exp11 (eceb685f003941cf) = 1.5626 (slow node: d32 1.502, v32 1.198)**: L2::256B-hint twins tie their bases on
  the H200 (round 1/2 deltas -0.10..+0.40; picked 4x at -0.03..-0.06 = noise; pooler m=1/8 +0.3/+0.4, qkv m=16 +0.2):
  the prefetch-size hint does not change the DRAM behaviour of the small-m streams. Closed.
- **GS = cluster-free K split (scratch/runs31/mk_gs.py; rd code bit 60 -> MX & 4)**: S plain CTAs per strip (blockIdx =
  strip S + rank, the cluster split's unit / record layout), each reduces its WK warps as for S = 1, then every output
  (row, token) goes through one counted fixed-point u64 word (atom.relaxed.gpu.add.u64, count bits 56-63, 2^-40 fixed
  point, bias 2^51 per contribution = the BQ combine); the contributor that gets count S - 1 back stores BF16 and
  re-zeroes ([N][16] u64 scratch behind the record table, zeroed in prepare; exact + order-independent). Why: the H200
  toy probe_tq3 had qkv m=1 at 288 x 16 warps (K halves, 3 CTAs/SM) at the bare stream (7.30 vs 8.6 at rd's 144 x 16)
  ONLY without a cluster launch (+ cluster pair 10.27); the real LEAN (1,1,16,2) test of Oct 31 used cluster pairs, so
  the cluster-free version was never measured. exp12 = v146 + 5 GS twins ((1,1,16,2), OB 3, VE + LEAN, +- UN2 / TL2 /
  order points) in qkv m=1 and m=8.
- **GS H100 results (exp12 / exp12b, scratch/runs31/exp12*_local.log; bucket_ab 101 reps, cold read flush)**: all GS
  candidates exact (candcheck 0, BF16-equal to the bases), tests 9/9. Registers: (1,1,16,2) at OB 3 = 40 regs spills
  32-184 B (VE+LEAN 15.7 us, +UN2 24.1, order points 35.9 = loop spills; the TL2 variants spill only 32 B: 10.40 / 10.53
  vs the best base 9.70 at qkv m=1); (1,1,8,4) at OB 5 = 48 regs spills 8-80 B (VE+LEAN 8 B: 10.66 at m=8, +TL2 10.14 vs
  base 9.66-9.89; +VEE 17.4, no LEAN 19.3). qkv m=16 GS (2,1,4,4) (74 regs, 0 stack) 11.78 vs cluster 10.40; unpooler
  slice GS (1,2,8,4) (62 regs) 3.07 / 3.26 vs 2.56 / 2.66. => on the DRAM-bound H100 the u64 combine costs ~0.4-1.3 us
  vs the DSMEM cluster sum; only the H200 (where the toy's 288 x 16 loop ran 1.3 us faster) can say whether the extra
  warps pay for it.
- exp12c validated (scratch/runs31/val_exp12c.log): 9/9 tests, candcheck 0 (all layers), nearcheck 0, seed 99 0,
  forced-GS nearcheck 0 (qkv m=1/2/5/8/9/12/16, unpooler m=1/3/6/8 with ONLY GS candidates); stack: the GS kernels'
  own spill slots (8-40 B) + the 9 pre-existing 8-B kernels. **SCORED sub_v147gs (= exp12c, module muse_proj_v147gs)
  submitted 19:45:23 as e694cdeb50304c90** (tonight's last scored run; new code, tuner falls back to v146 picks).
- **SCORED sub_v147gs (e694cdeb50304c90) = 1.5695** (node-limited; d1 1.731, v1 2.177, v32 1.246). **GS loses on the
  H200** (tuner round 1 vs the picks): qkv m=1 (1,1,8,4) GS +0.5 us, m=8 +0.7 ((1,1,16,2) TL2 +1.2, (1,1,8,4) TL2 +1.4),
  qkv m=16 (2,1,4,4) GS +1.1 / +0.96 (round 2), unpooler slice (1,2,8,4) GS +0.3 / +0.4. The u64 combine round trip plus
  the 40/48-register spills cost more than the extra warps per SM gain; the toy's 288 x 16 advantage does not carry over
  to the real kernel even without a cluster launch. Closed (router zck GS likewise not worth building). Tonight (Nov 2)
  final: scored 1.5778 / 1.5789 / 1.5773 / 1.5708 / 1.5695, checks 1.5450 (instrumented) / 1.5879 / 1.5641 / 1.5827 /
  1.5682 / 1.5978 / 1.5790 / 1.5782 / 1.5861 / 1.5626: same family, true ~1.578.
- **rtzy router m=256 timeline (H100, scratch/agent_m256/test_rtzy.py TL=1, pick (2,8,7,2,3,1,*,641))**: full 6.98 us:
  copies issued 0.77, first k-block data 2.30, k-blocks every ~0.48 us (32 KB per CTA per k-block = ~67 GB/s per SM;
  8.4 MB of BF16 hi/lo W at ~3 TB/s is the H100 floor of the loop), loop end 5.89, ready 6.14, end 6.91. No data + no
  reds (ABL 14) 3.23: the k-loop's ~2.5 us is the tensor work itself (128 tok x 128 rows x 512 k per CTA = 8.4M MACs,
  2.3 us at 2048 MAC/clk) - the "2.9 us skeleton" is compute, not overhead. A 128-token x 256-expert tile (x read once,
  K split 66) would cut ingest to ~160 KB/SM but make 17 MB of FP32 partials (vs 4 MB): the ingest / reduction
  trade-off of the earlier config table stands. Router m=128/256 closed again.
- **Literature check 2 (Nov 2 20:00 UTC)**: Hopper DSMEM per the 2025 microbenchmark study (arXiv 2501.12084): aggregate
  ~2.78 TB/s at cluster size 4 (~21 GB/s per SM), falling with more competing blocks = our measured ~15 B/clk per SM
  port; published batch-1 decode reaches only 27-78% of H100 HBM bandwidth (arXiv 2605.30571, Hazy megakernel) vs our
  small-m loops at 91-94% of the H200's. No technique found that beats the documented walls.
- **v1 m=8 vs m=1 gaps (judge, same runs)**: qkv +0.3..+0.5 (m=1 has MX, m=8 BQ: MX +0.3 at m=8; x 1 KB per unit at
  m=8 vs 128 B, H200 nox 0.13), router +0.5 (m=1 z1k = one expert row x all K per CTA, no reduction; at m=8 that
  re-reads 32 MB of x, so m=8 needs the cluster-16 K split, 0.57 us), slice +0.3. All structural; no m=8 lever left.
- Note on the old "DSMEM is fast (dsmbulk.py: 64 KB pair exchange in 0.38-0.51 us)" entry (Session 16): that number is
  graph replay minus a trivial graph, and the trivial graph's own DRAM round trip (after the flush) is longer than the
  DSMEM kernel's fixed cost, so the subtraction under-counts. The in-kernel clock64 measurements (dsm.py, dsm2.py: 32 KB
  pair exchange ~2260 clk ~1.2-1.3 us), the H200 probe24 (16 / 32 / 48 KB 0.86 / 1.34 / 1.82 us) and the literature
  (~21 GB/s per SM) agree: DSMEM moves ~15-20 B/clk per SM. Trust those.
- **m=16 occupancy twins (exp14 / exp15; H100 bucket_ab 101 reps)**: the m=16 picks run 16 warps/SM at 100-128 regs
  (unpooler (2,2,4,1) CP2 102-128 regs x 4 CTAs of 4 warps, 16 units per warp; pooler (2,2,8,1) 100 regs x 2 CTAs of 8
  warps). Twins at 32 warps/SM with XJ 2 + LEAN + VE and an explicit register budget: unpooler (2,1,8,1) OB 4 (512 x 8
  warps, 8 units per warp) 64 regs, 0 stack: **16.67 = the pick 16.67** (H100 DRAM-bound; +UN2 / ST 2 spill 8-24 B:
  18.4-19.2); pooler (2,1,16,1) OB 2 64 regs, 0 stack 17.22 vs 16.83 (+UN2 / ST 2 spill: 18.4-19.2). qkv m=16 cluster
  pairs (2,1,8,2) OB 2/3 (132 SMs instead of cluster-4's 124): 10.24-10.43 vs 10.08-10.40, 71-94 regs, 0 stack. All
  exact (candcheck 0). The H200 decides (the toys said warps/SM matter there): exp15 = v146 + unpooler (2,1,8,1) OB4 VE
  / +TL2 / VEE / VEE+TL2, pooler (2,1,16,1) OB2 VE / +TL2 / VEE, o m=16 (2,1,8,1) / (2,2,8,1) OB4, qkv m=16 (2,1,8,2)
  x4.
- **exp15b (= v146 + the non-spilling occupancy twins: unpooler m=16 (2,1,8,1) OB4 VE / VEE, pooler m=16 (2,1,16,1) OB2
  VE / VEE, o m=16 (2,1,8,1) OB4 VE, qkv m=16 (2,1,8,2) x4; muse_proj_exp15b, 749 KB) validated**: 9/9, candcheck 0,
  nearcheck 0, seed 99 0, stack = the 8 pre-existing 8-B kernels only, forced-new nearcheck (only the new twins in the
  m=16 buckets; unpooler / pooler / o / qkv m=9/12-13/16) 0. H100 A/B (exp15): unpooler twin 16.51 = fastest (picks
  16.54-16.64), pooler twin 16.80 vs 16.48-16.77, o twin 4.42 vs 4.35-4.48.
- **XS = x slice resident in shared memory (scratch/runs31/mk_xs.py; rd code bit 61 -> MX & 8; cp.async fill of the
  CTA's [m][KBc x 64] slice into a 16-B-padded tile after the prologue's weight loads + one noinc mbarrier; XJ 2
  fragments by LDS)**: exact, no stack, but MUCH slower on the H100 (exp16, bucket_ab 151 reps): o m=1 5.12-6.53 vs
  4.13-4.58, m=8 5.95-7.46 vs 4.45-4.58, m=16 5.76-6.66 vs 4.70-4.90, m=32 7.65-9.50 vs rd 5.57-5.73. Every rd warp owns
  a contiguous K range, so step 0 already needs the whole slice: all warps wait for the slice, which queues behind the
  weight burst. Fine-grained chunks cannot help (the warps' first k-blocks span the slice). Closed. (Side note: rd o
  m=32 (4,1,4,1) WR2 / WR4 5.57 / 5.73 beat ol 6.21 again on the H100; on the judge rd lost to ol - kept ol.)
- **exp17 (H100)**: CP2 versions of the m=16 occupancy twins (W through a cp.async ring, +UN2 / VEE) are all slower than
  the register twins: unpooler 17.25-18.30 vs 16.51, pooler 17.28-18.11 vs 16.80, o 5.31-5.95 vs 4.74 us. Dropped;
  exp15b (register twins only) stays the Nov 3 16:00 check.
- **BQM v1 (scratch/runs31/mk_bqm.py -> exp18; rd code bit 62 -> MX & 16 with BQ)**: qkv on 132 CTAs x 32 MAIN warps
  (4 main units each, 1024 threads, no extra / combine / SWE warps); warps 0..11 stream the extra-strip piece unit w
  first, main warp 31 runs the BQ combine after its loop. Exact (candcheck 0, BF16-equal), 64 regs, 0-16 B stack, but
  H100 +1.1 us (qkv m=1 10.72-11.07 vs 9.60-10.62, m=8 10.72-11.04 vs 9.28-10.11) although the H100 is DRAM-bound:
  the combine's piece-record load and x gather are two dependent global round trips that BQ's dedicated combine warp
  ran from t = 0, here they start after warp 31's main loop (+ the atomic round trip). A v2 would hoist those loads
  into warp 31's prologue and put the piece unit + combine in the middle of the main loop (results consumed at the end).
  Parked: only worth building if the Nov 3 exp15b check shows a large warps-per-SM gain on the H200.
- **BQM closed (analysis)**: with 32 main warps x 4 units the CTA's 11.6 extra-strip units can only go to whole warps,
  so 12 of 32 warps carry 5 units vs 4 (+25% critical path); BQ avoids this with dedicated extra warps (16 x 8 main +
  3-4 extra warps of 3-4 units that also run the combine during the main loop), and a 1024-thread CTA has no thread
  budget left for them. 144 CTAs x 1024 threads (MX-style) needs 2048 threads on 12 SMs (<= 32 regs). qkv m=1/8 stay
  at the BQ / MX structures; the qkv strip count (144 on 132 SMs) remains the binding constraint.
- PWARM=0.3 re-run on exp15b (Nov 2 22:20) shows the documented PWARM artifact again (the cold-H100 best unpooler m=16
  pick reads 20.5 us warm vs 16.6 cold while the occupancy twins read 17.6): mixed L2-hit / DRAM latency per unit
  regroups schedule-sensitive variants. Not evidence either way; the 16:00 H200 check decides.

## Session 36 (Nov 3 2026, 00:00-02:00 UTC)
- **Judge-style time = kernel span on the H100** (scratch/runs32/gap.py, RD_TL build of probe_v143mxstl): flush + graph
  replay - x.add_ graph equals first-CTA-start -> last-CTA-end within +-0.1 us (pooler m=8 16.96 vs 16.90, qkv m=1 10.18 vs
  10.24, o m=16 4.99 vs 5.12). The ~1.3-1.75 us the H200 judge adds over in-prepare spans is the judge's own offset
  (same for SGLang), not a launch / completion cost of our kernels.
- **Loop-end spread is accumulated during the stream, not inherited from the start** (scratch/runs32/spread_first.py,
  H100, 16 reps): corr(first-unit arrival, CTA end) +0.13 pooler m=8, +0.16 pooler m=1, +0.22 qkv m=1, +0.77 o m=16 (o is
  all-in-flight); first max-med 1.0-1.7 us but CTA end max-med only 0.58 us. Nothing to gain from start ordering.
- **XR (scratch/xr/: x as the wgmma A operand straight from global memory, W TMA ring as B, dg's cluster split-K push
  epilogue; xr_kern.inc + xrtest.py A/B vs a same-build copy of dg)**: motivation = dg-RS on the H200 is smem-bound
  (x TMA write 16 KB + ldmatrix 16 KB + W 10 KB + B reads 20 KB = 62 KB per k-block vs 320 tensor clk -> ~484 clk/k-block
  -> 32 k-blocks = 8.85 us + ~2.3 us start = the measured ~11 us loop end of probe_dgtl). Exact (rel L2 1.66e-3 = dg),
  but 2-3x SLOWER on the H100 (qkv m=128 cold 29-30 vs dg 16.0-16.5 us, warm 21 vs 6-9; pooler 51-55 vs 25; o 17 vs 8).
  Findings: (1) an A quad mixes two token rows (g, g+8), so 16-byte loads need register moves -> ptxas C7513
  ("non wgmma instructions defining input registers ... serialized"), and 32-bit loads touch 8 lines per warp
  instruction (L1-wavefront bound); (2) any code after a setmaxnreg.dec producer path that keeps accumulators live
  spills (fix: producer returns right after its loop); (3) wgmma.fence waits for every pending x load, so a batch's loads
  must be issued after the previous batch's wgmma and covered by it; (4) LDG returns cross the same L1/smem SRAM, so XR
  saves only the ldmatrix read (62 -> 46 KB per k-block, est. -1.8 us loop at best, then DRAM-bound at 8.1 us). Closed:
  register-sourced x with pipelined loads fights ptxas's wgmma pipeline rules; not worth more hours for <= ~0.5%.
- **Pacing toy (scratch/runs32/pace_probe.cu + pace_test.py, H100, 50.3 MB, 128 CTAs x 16 warps x 16 units)**: fast CTAs
  yield DRAM queue slots (warp 0 publishes its unit count; a monitor warp compares with the mean of all CTAs; streaming
  warps __nanosleep before their next prefetch while flagged). Lessons: polling 128 progress slots every 300 ns from 128
  monitors = +28 us (hot L2 lines); a sleeping monitor delays its CTA's exit (stop watching 3 units before the end); the
  epoch read at kernel start (dependent load before the first loads) + the end atomic cost ~1.5 us -> without them the
  overhead is ~0.2 us, but pacing does NOT shrink the loop-end spread (1.28-1.54 us max-med with or without). Closed.
- **UNR twins (scratch/runs32/mk_unr.py; rd code bits 59-60 -> MX & 2 UN4 (#pragma unroll 4) / MX & 4 UNF (full
  unroll); TL2's own loop gets the same choice)**: exact; H100 cold A/B within noise at m=1/8 (pooler m=1 UNF 16.16 best
  vs base 16.22; qkv m=1 UN4 9.70 vs 9.66), slower at m=16 (UN4 +0.25..+3.2 us, UNF +0..+0.3); UNF under the 64-register
  cap spills 16-72 B. Tests the per-warp latency-chain hypothesis on the H200 (exp20 / exp21 checks, Nov 3 16:00).
- **dg stagger (scratch/runs32/mk_dgstag.py; dg STG code + 10000 k -> producer issues stage 0, sleeps 250 k ns, then the
  rest of the ring)**: exact; H100 within 0.16 us (DRAM-bound). probe_dgtl: first stage lands 1.54-1.79 us with the whole
  7-stage ring requested at t = 0; dg's loop is smem-bound, so an earlier start may move its end (est. <= 0.4 us).
- **TPL = late tail prefetch (scratch/runs32/mk_tpl.py; rd code bits 61-62 -> MX bits 3-4; the last 2/3/4 units of each
  main warp prefetched into L2 two steps before the first of them)**: v1 (one cp.async.bulk.prefetch.L2 per unit from
  lane 0) H100 pooler m=1/8 +1.7..+2.8 us (bulk prefetches queue behind the SM's single TMA issuer), v2 (per-lane
  prefetch.global.L2::evict_last) still pooler m=1 +1.6/+2.5, m=8 +0.6/+3.0, qkv m=1 -0.1/0.0. In the exp21 check only
  for the H200's verdict (TPF at kernel start lost on both GPUs on Nov 2).
- Nov 3 H200 plan: CHECK exp15b (m=16 occupancy twins) 16:00:30, CHECK exp20 (= exp15b + 18 UNR twins + 2 dg stagger
  twins, 753 KB, validated) 16:01:30, CHECK exp21 (= exp20 + 15 TPL v2 twins, 755 KB, muse_proj_exp21b, validated)
  16:02:30. Analyze each with auto_v144.py against sub_v146.py.
- **SM -> L2 write bandwidth (scratch/wbw/wbw.py, H100, judge-style)**: 128 CTAs x 64 KB st.global.v4 = 1.82 us (4.6 TB/s
  aggregate, 36 GB/s per CTA), x 256 KB (33.5 MB, L2-resident) 4.2 TB/s, x 1 MB (DRAM) 3.5 TB/s; 32 CTAs x 1 MB 50.6 GB/s
  per CTA (uncontended per-SM ceiling); 16 KB per CTA 0.16 us (posted). Write + grid barrier + read the partner's slice:
  16 KB 2.05 us, 64 KB 4.38 us. => the L2 absorbs only ~4.5 TB/s of writes (1/4 of its read rate): split-K exchanges via
  L2 are as walled as DSMEM (~25 GB/s per SM), and a GEMM's final output burst costs m N 2 B / ~4.5 TB/s (o / unpooler
  m=256 4 MB ~0.9 us, m=128 2 MB ~0.45 us) unless tiles finish at different times. Closes the "faster exchange" hope.
- **Tuner round 3 (scratch/runs32/mk_tune3.py)**: when round 2's two best are within 0.15 us, the round-2 top 3 are re-timed
  at 1001 reps (prepare uses ~80 of 300 s on the H200). exp22 = exp21 + round 3, fully validated (9/9, candcheck 0 all
  layers, nearcheck 0, seed 99 0); SCORED at 16:03:30 UTC Nov 3 (launch_nov3_exp22s.sh).
- **ACC2 (scratch/runs32/mk_acc2.py; code bit 61 -> MX & 8 on an exp20-based build, NOT the TPL bit of exp21)**: odd k16
  steps of rd's main mma accumulate into a second register set, folded in before the CTA reduction (halves the per-unit
  MMA dependency chain). Exact (outputs equal the base except 0-9 one-ulp BF16 roundings per shape; same FP64 error).
  H100 cold A/B mixed: qkv m=8 -0.29 / +0.26 (two bases), pooler m=1 -0.06, pooler m=16 -0.07, o m=16 +0.86, unpooler
  m=16 +0.42 (register pressure). exp23 = exp20 + 13 ACC2 twins (validated) -> CHECK 16:04:30 UTC Nov 3.
- **EF (scratch/runs32/mk_ef.py; code bit 62 -> MX & 16 on exp23)**: rd weight loads with an L2::evict_first policy
  (createpolicy once per thread), twins of the m=16 picks (pooler / qkv / unpooler / o) and pooler / qkv m=8. The global
  RD_EVICT_FIRST switch had only been H100-tested. exp24 = exp23 + 6 EF twins (validated) -> CHECK 16:05:30 UTC Nov 3.
- **exp25 (= exp24 + 26 combination twins via scratch/runs32/mk_bits.py: UNF+ACC2, UNF+EF, ACC2+EF, all three on the qkv
  m=1/8/16 and pooler m=1/8/16 picks; ACC2+EF on o / unpooler m=16)**: validated (9/9, candcheck 0 all layers, nearcheck
  0, seed 99 0; the combo twins spill 16-104 B under the 64-register cap). CHECK 16:06:30 UTC Nov 3.
- **Withdraw question settled (per-shape speedups, v122_s vs the median of 12 newer runs)**: v122_s is ahead on almost
  every shape INCLUDING shapes whose kernels did not change (lt pins at m=256: pooler 0.960, qkv 0.978; dg qkv m=128
  0.960) = its 1.6007 was mostly a fast node; the newer code is ahead only where it changed (qkv m=1 +2.4%, m=8 +1.4%;
  ~+0.2% geomean in reruns). if it reruns everyone, it gains ~0.2%. Decision: keep v122_s; a better new scored run
  replaces it automatically.
- **probe_wbw (scratch/runs32/mk_probe_wbw.py on sub_v146; [diag] wbw at the end of prepare)**: the wbw.py write-BW /
  exchange microbenchmarks on the judge's H200 (H100 in-prepare: 128 x 64 KB 1.76 us 4.77 TB/s, 128 x 256 KB 4.05 TB/s,
  8 x 1 MB 0.47 TB/s, exchange 16 KB 2.34 us / 64 KB 4.45 us). If the H200 L2 takes writes >> 5 TB/s, reopen L2 split-K
  for m = 128. CHECK 16:07:30 UTC Nov 3 -> scratch/runs31/pwbw_chk.txt.

## Session 37 (Nov 3 2026, from ~03:00 UTC)
- **Cold instruction fetch is not a start-up lever (scratch/runs32/icache/icache.py, H100, judge-style after the 256 MB
  flush)**: n straight-line FADDs per thread, 132 x 512 threads: cold vs second-launch time 4 KB code 0.38 / 0.70, 16 KB
  2.30 / 2.18, 64 KB 13.41 / 12.90, 128 KB 36.1 / 29.9 us. For 4-16 KB of code (rd median 9.3 KB, max 38 KB; wqx 46-53 KB)
  the cold-code cost is <= ~0.1-0.3 us. Closed.
- **H200 judge time vs in-kernel span (same run, smtl2 check 85c0f2bb2422432b: judge medians vs RD_TL span maxima)**:
  qkv m=1 9.26 vs 7.68 (+1.58), m=8 9.23 vs 7.94 (+1.29), pooler m=1 13.52 vs 12.03 (+1.49), m=8 13.92 vs 12.03 (+1.89),
  o m=1 5.10 vs 3.84 (+1.26), unpooler m=1 3.69 vs 2.56 (+1.13 us). The H100 gap.py (same graph-replay method) found ~0
  (-0.13..+0.06). The smtl spans were eager runs, so this needs a same-method H200 measurement: **probe_gap**
  (scratch/runs32/mk_probe_gap.py on sub_v146 + -DRD_TL; [diag] gap per rd pick = judge-style vs RD_TL span of the SAME
  graph replays + CTA start skew; [diag] lk = launch-shape cost of empty / stamping kernels (grid 1-576, block 32-1024,
  smem 0-200 KB, cluster 0/2/4); [diag] lks = a plain 50 MB LDG stream judge-style vs span; [diag] icache on the H200).
  If ~1.3 us per shape sits outside the span and depends on the launch shape or on something rd does, it is the
  largest small-m pool left (5 shapes per load).
- **probe_gap local (H100, scratch/runs32/probe_gap.py: sub_v146 + -DRD_TL + [diag] gap/lk/lks/icache; 9/9 tests,
  prepare 121.5 s)**: judge-style vs same-replay RD_TL span -0.03..-0.35 us for all 12 small-m rd picks (globaltimer 256
  ns steps), empty-kernel launch shapes (grid 1-576, block 32-1024, smem 0-200 KB, cluster 0/2/4) within +-0.3 us of the
  trivial graph, plain 50 MB LDG stream -0.6 us. Session 36 already read the H200 offset as the judge's own (SGLang pays
  it too); this is the same-method confirmation on the judge's GPU.
- **exp26 = exp25 + the 15 TPL twins of exp21 on rd code bits 44-45 (MX template bits 5-6; scratch/runs32/mk_tpl2.py,
  so TPL coexists with ACC2 / EF on bits 61-62) + tuner round 3 (mk_tune3.py)**: the v148 superset, fully validated
  (scratch/runs32/val_exp26.log: 9/9, candcheck 0, nearcheck 0, seed 99 0; stack: 2 x 104 B combo twins, rest <= 72 B).
  v148 = exp26 minus the families tonight's checks reject.
- **qkv m=1/8 finer K splits at <= 56 registers (scratch/runs32/mk_newrd.py; q48 / q56 test builds)**: (1,1,8,4) OB 5
  (576 CTAs x 8 warps, 48 regs, ~40 warps/SM) spills 8-104 B; (1,1,4,8) OB 9 (1152 x 4 warps, cluster 8) 50-56 regs,
  0 stack. H100 cold bucket_ab: (1,1,8,4) VEE 10.18 / no-NE 10.24 vs pick 9.60 (m=1), 10.37 vs 9.82 (m=8); 80+ B spills
  19 us; (1,1,4,8) ~+1 us. Unpooler slice (1,1,8,8) 46 regs 2.78 / (1,1,16,4) 3.36 vs 2.50-2.56. All cluster launches,
  which probe_tq3 showed kill the multi-CTA-per-SM gain on the H200: low prior, not queued.
- **Stagger twins for the ring kernels (exp30)**: mq (ABL 4096 / 8192 = 250 / 500 ns sleep after ring slot 0;
  scratch/runs32/mk_mqstag.py; pooler m=32 + unpooler m=16 mq candidates), wq (template ABL 4096 / 8192 via candidate field
  13 = 14-field tuples; mk_wqstag.py; unpooler / qkv m=32 picks: W chunk 0 and x tile 0 first), og (ABL 4096 / 8192 via
  candidate field 6; mk_ogstag.py; o m=128 / 256: stage 0 first). Same bytes / copies, exact by construction. Prior
  is LOW: wqx STAG (chunk 0 first, rest after it lands) lost on the H200 (probe_st1: first chunk only ~0.25 us earlier,
  "the ~2 us start is DRAM pipeline latency, not burst size"); a cheap re-test on the other ring kernels next to
  tonight's dg stagger twins (exp20). exp30 = exp26 + q48/q56 qkv twins ((1,1,8,4) OB5 VEE / no-NE, (1,1,4,8) OB9 VEE+NE /
  no-NE) + unpooler slice (1,1,8,8) + the mq / wq / og stagger twins; CHECK 16:09:30 UTC Nov 3 (gated on
  scratch/runs32/val_exp30.log) -> scratch/runs31/exp30_chk.txt.
- Window triage: `bash scratch/runs32/triage.sh` (status, load speedups, [diag] lines, auto_v144 suggestions vs
  sub_v146 at MARGIN 0.15 for every result present). v148 = exp26 (or exp30) minus rejected families + tune3, validate
  with val_v144.sh, SCORE.
- **CRASH found by validation: wq stagger twin on the CL = 3 cluster config (qkv m=32 ('wq', 32, 1, 3, 16, 12, 1, 4, 1) +
  ABL 4096) dies with "unspecified launch failure" (sticky: the tuner's try/except cannot survive it, every later
  candidate and the whole run fail)**; deterministic in isolation (scratch/runs32/wqdbg/one.py), the base config is
  fine. Dropped from exp30 (rebuilt: wq stagger only on the CL = 1 unpooler m=32 picks). Being examined with
  compute-sanitizer: a timing-exposed race in the CL = 3 / KQ = 4 path would also threaten the deployed base pick.
  Rule: every new candidate family gets a one-process-per-candidate isolation run (scratch/runs32/wqdbg/iso.sh) before
  a full validation.
- **exp26** (validated superset: exp25 + TPL on bits 44-45 + tune3) replaced exp22 as the scored candidate.
- wq CL=3 stagger crash: memcheck under prepare() was too slow to reach the launch in 10 min; stopped. SASS of the stagger
  build (scratch/runs32/wqdbg/) keeps BSSY/BSYNC reconvergence and WARPSYNC.ALL before BAR.SYNC / UCGABAR_ARV, so it is
  not a divergence bug; root cause unknown. The base CL=3 pick has run in 20+ H200 runs without failure; the stagger
  variant is simply excluded (low prior anyway). If wq ever needs timing changes on CL > 1 again, build a lean
  reproducer that skips prepare's tuner before running memcheck / synccheck.
- **Nearby-shape speed survey (scratch/runs32/nearspeed.py on exp26, H100 judge-style vs the SGLang baseline)**: every
  off-bucket m <= 128 shape is faster than SGLang (qkv m=2..24 1.32-1.65, o 1.06-1.49, pooler m=2..96 1.23-1.54, unpooler
  1.18-2.27, router 2.6-5.9); m = 160 / 200 / 240 and qkv m=64 run the same cuBLAS fallback as SGLang (0.87-1.01: cuBLAS's
  own run-to-run variance at odd m, e.g. qkv m=200 28-36 us). The m=256-tuned lt configs at off-bucket m
  (scratch/runs32/lt_off.py) are exact but erratic (unpooler m=160 40.7 vs F.linear 24.8, qkv m=160 24.0 vs 32.2): the
  "lt only at its tuned m" guard stays. SGLang's dispatch = F.linear at all these shapes (fallback_ab.py).
- **wq stagger is broken on CL = 1 too** (iso: 3 of 4 unpooler m=32 twins crash, 1 passes): all wq stagger twins dropped.
  mq / og stagger twins and the dg stagger twins (x300) pass isolation. mk_bits.py fixed: it now picks the base RDX entry
  with the layer's own unit count (a code shared by o and unpooler m=16 got o's KUC). exp30 rebuilt = exp28 (exp27 + mq
  stagger) + og stagger + 14 occupancy combo twins (UN2 / PEEL / TL2 on exp15b's m=16 32-warp twins).
- exp30 (rebuilt: exp28 + og stagger + 14 occupancy combo twins) isolation: all 16 tested twins exact and crash-free
  (o / unpooler / pooler / qkv m=16 UN2 / PEEL / TL2 combos; registers 64-80, stack 0-48 B; mq stagger; og stagger).
  Full validation running (scratch/runs32/chain2.sh in the container -> val_exp30.log, chain2.done).
  Process note: `ps | grep one.py` misses a chain that is waiting on the GPU lock or compiling; check `pgrep -af iso2`
  before re-launching (a duplicate's `> log` redirect truncates the log the first chain is still writing).
- (2) family verdicts: `python3 scratch/runs32/families.py
  scratch/runs31/{exp15b_chk,exp20_chk,exp23_chk,exp24_chk,exp25_chk,exp26_s,exp30_chk}.txt` and `python3
  scratch/runs32/families.py --tpl61 scratch/runs31/exp21_chk.txt` (KEEP = a twin picked or within NEAR=0.10 us of the
  pick); (3) node-normalized per-shape comparison: `python3 scratch/runs32/ratios.py scratch/runs31/sub_v146_s.json
  scratch/runs31/exp26_s.json`; (4) v148 = `python3 scratch/runs32/mk_v148.py scratch/runs32/exp30.py
  scratch/runs32/sub_v148.py muse_proj_v148 --drop-bits... --drop-... --drop-cands <prune hints,
  scratch/runs32/prune_hints_nov3.txt>` (CANDS-only edit of a validated build: the 9 tests + nearcheck suffice), then
  SCORE.
- Not built (EV too low after re-estimation): F11 + post-loop deferred correction for the pooler (the per-warp padded
  F11D record blocks are ~2.6 MB vs the 4.2 MB the format saves: net ~-0.2 us per pooler shape before the pass);
  smaller router clusters (cluster-8 zck variants exist and were pruned as losers).
- **Local judge replica (H100, shared GPU) exp30 vs sub_v146**: 1.5927 vs 1.5959 (d1 1.826 / 1.839, d16 1.671 / 1.697, d32
  1.540 / 1.542, v1 2.182 / 2.248, v16 1.318 / 1.299, v32 1.208 / 1.175). At m=8 exp30's tuner picked EF / ACC2+EF twins
  (pooler 4620693492601981157, qkv 6931039964020867185) that timed +0.4 us in the harness vs v146's picks: inside the
  H100's noise, but watch tonight whether the H200 tuner's EF / ACC2 picks also lose in the judge's per-shape times
  (ratios.py exp26_s vs sub_v146_s per shape); if so drop EF / ACC2 from v148 even where the tuner liked them.
- **Tuner incumbent margin (scratch/runs32/mk_tune4.py; incumbents = most frequent H200 pick per bucket over 16 recent
  v14x runs, scratch/runs32/incumbents.py)**: a challenger must beat the incumbent by >= 0.10 us in the last round that
  timed both, else the incumbent is kept (" | inc" in the [tune] line). Guards scored runs against new twins that win
  in-prepare by noise (the local replica caught EF / ACC2+EF m=8 picks timing +0.4 us). exp30i = exp30 + margin
  (CANDS identical to the validated exp30; 9/9 tests; local: o m=128 og-stagger near-tie -> incumbent kept). Plan: v148 =
  mk_v148.py on exp30i (drop rejected families + prune hints), 9 tests + nearcheck, SCORE.
- **Local judge replica, 3 pairs (H100 shared GPU)**: exp30 / exp30i 1.5927, 1.6129, 1.5899 (mean 1.5985) vs v146 1.5959,
  1.6074, 1.5999 (mean 1.6011): -0.16% at a run-to-run sd of ~0.8% = no regression, no H100-visible gain (expected: the
  occupancy / stagger / TPL / EF / ACC2 families target H200 latency effects). The H200 tuner + judge decide tonight.
- **TLB / page-spread probe (scratch/runs32/pagetest/pagetest.py, H100, judge-style after the 256 MB flush, 132 CTAs)**:
  CTAs that each start in their own 2 MB page vs one contiguous block: 4 KB per CTA LDG 0.58 vs 0.35 us (+0.23), TMA 1.02 vs
  0.83 (+0.19); 24 KB LDG 2.21 vs 1.89 (+0.32), TMA 2.05 vs 1.89 (+0.16); 96 KB LDG 6.53 vs 6.43, TMA 5.38 vs 5.18 (+0.1-0.2).
  => first touches of many distinct pages after the flush cost ~0.2-0.3 us (page walks). Our layouts are mostly
  step-major / interleaved (rd units, wq SO, mq ILV, wqx per-K-rank stream, rtz tiles: 1-4 pages at the start); only dg
  (qkv m=128, BF16 [N][K] row tiles: ~18 pages), lt qkv m=256 (lt 0: untransposed W, ~18 pages) and og (CTA-major packed,
  ~8 pages) start spread: est. <= 0.05-0.15 us each. Not built; a step-major dg pack is the candidate if revisited.
- **Literature re-check (Nov 3, general papers only; a GitHub repo describing a 12-bit Hopper GEMV on the H200 was
  deliberately NOT opened, possible contestant)**: "Approaching Shannon Bound" (arXiv 2606.15789, tile-level rANS fused
  with GEMM via shared memory): decoder-bound at small batch, gains only from larger feasible batches (up to ~1.2x of
  CUTLASS on H200 at large batch). ZipServ (arXiv 2603.17435, TCA-TBE: 3-bit codes over 7 consecutive exponents + 16-bit
  fallbacks in a separate array, per-8x8-tile bit-plane bitmaps + popcount offsets, per-element branch): 11.3 bits avg,
  ~3-4% fallbacks, ALU utilization 66% on RTX4090 / L40S / 5090; "may not always match cuBLAS" on A100 / H800; no H100 /
  H200 data. Together with Cloudflare Unweight (4-bit exponent palette = our 12-bit for the fused path): the 12-bit
  fused format is the practical optimum on Hopper's ALU budget; format lever stays closed.
- **Consumer-throughput microbenchmark (scratch/wgbench/wgbench3.{cu,py}, H100 = the H200's SM; 132 CTAs, data resident in
  shared memory, clk per 64-row x 64-k block of 12-bit d9 decode + 4 x RS wgmma m64nNk16)**: N=32 with 4 warpgroups:
  interleaved (double-buffered A, as wq) 120.7 | decode only 92.5 | wgmma only 67 | phased (decode 4 blocks, then 16 wgmma)
  115.3 | phased + CTA-wide alignment barriers 150; N=16: 108 / 92 / 52 / 106; N=64 (3 WGs): 158 / 93 / 128 / 152. The
  "3.6x ALU slowdown under tensor load" does NOT make small-N RS loops decode-bound: interleaving costs only ~30% over
  decode-only, phase separation gains <= 5%. A lean m=32 consumer digests ~34 weights / clk / SM = 2.6x the H200 DRAM
  rate (13.3 weights / clk / SM at 12 bit).
- **wq m=32 ablations on the H100 (scratch/runs33/wqabl.py + wqabl_time.py; judge-style us minus a trivial graph; abl via
  WQ_ABL_LIST)**: unpooler (32,1,1,12,16, DP 1, KQ 4): full 18.24 (DRAM-bound) | no W / x data 9.79 | no wgmma 17.54 |
  no decode 18.27 | skeleton (no data / wgmma / decode) 5.73 | no W data + no x producer 9.54; qkv (32,1,3,16,12): 12.80 /
  7.71 / 11.71 / 12.64 / 4.74 / 7.01. => decode + wgmma cost ~4 us per CTA on top of a ~3.4 us skeleton (ring mechanics,
  escape-record load, epilogue): the consumer is far faster than the H200 stream (probe_wqtl: unpooler m=32 loop at
  ~4.47 TB/s, tail 0.26-0.5 us). The m=32 excess over a pure LDG stream is the TMA-ring first-data latency (~1.5 us) and
  the 5% slower ring stream, not consumer work; no m=32 consumer redesign pays.
- **wgmma B-operand smem cost (scratch/wgbench/wgbench4.{cu,py}, H100)**: one warpgroup at 100% tensor rate (RS
  m64n128k16, back-to-back pairs) leaves 8 LDS warps only 31.4 B/clk of shared-memory bandwidth (122 B/clk without the
  wgmma): the B reads (64 B/clk nominal) cost ~90 B/clk of capacity. Identical for a pair sharing one B descriptor vs two
  B tiles (no B reuse across consecutive wgmma) and for every layout tried (K-major 128B / 64B / 32B swizzle, no
  swizzle, MN-major 128B / 64B). Confirms the m=128 RS loops' ~75-81% cap; no layout lever.
- **ROOT CAUSE of the wq stagger crash (scratch/runs32/mk_wqstag.py)**: it put the stagger on wq ABL 4096 / 8192, but in wq
  those bits are the diagnostics "skip the W full-barrier wait" / "skip the x full-barrier wait" (ldw / mma waits), so the
  twins consumed rings before the data landed -> "unspecified launch failure". (mq / og stagger bits 4096 / 8192 are free
  in those kernels; dg uses a separate SG template parameter: only wq collided.) **Fixed builder
  scratch/runs33/mk_wqstag2.py**: candidate field 13 (1 = 250 ns, 2 = 500 ns) travels in abl_dp bits 35-36 and reaches
  the kernel as ABL bits 16-17 (no wq code tests bits >= 16). All 8 twins of the qkv / unpooler m=32 picks pass one-per-
  process isolation (scratch/runs33/iso_exp32.log), H100 ctime within noise of the bases.
- **wqx stagger (scratch/runs33/mk_wqxstag.py; free wqx ABL bits 128 = 250 ns / 512 = 500 ns)**: W chunk 0 in the prologue,
  the rest of the initial ring SG ns after the CTA sync (STAG waited for chunk 0 to land and idled the stream). Motivation:
  probe_tl1 (H200) W chunk 0 lands at 2.30 us vs x chunk 0 at 1.02 us and the unpooler m=128 loop is consumer-bound
  (0.74 vs 0.68 us per chunk), so an earlier first chunk should move the loop end. Exact; H100 ctime (4,3,2) +0.2..0.3,
  (5,6,2) within noise (DRAM-bound H100).
- **exp31 / exp32 (both fully validated: 9/9, candcheck 0 x 2, nearcheck 0, stack 0 for the new kernels)**: exp31 =
  exp30i + 4 wqx stagger twins (unpooler m=128) -> scratch/runs31/exp31_chk.txt; exp32 = exp31 + 8 fixed wq stagger
  twins (qkv / unpooler m=32) -> exp32_chk.txt. triage.sh / families.py know WQXSTAG / WQSTAG.
- **olc = compressed one-shot o GEMM (scratch/runs33/olc.cu + mk_olc.py -> exp33.py; ol's skeleton on wq NWG=1 / CL=1
  stream units + plan_wq records, RS wgmma, 1 consumer warpgroup, all 16 k-blocks + records at t = 0)**: exact (candcheck
  o: 0 error on escape-column probe rows; 66 / 74 regs, 0 stack) but SLOWER on the H100 (judge-style): o m=32 ol 5.86-5.95 |
  olc 6.34-6.43 | wq (32,1,1,16,8,1,4,1) 5.92-5.95 | rd (4,1,4,1) 5.34-5.41; o m=16 rd pick 4.54-4.61 vs olc 5.89-5.98.
  olc's time is m-independent: one warpgroup decoding 16 one-shot chunks in order (~200 clk per k-block at N=32,
  wgbench3 nwg=1) cannot keep up at the end of the burst; 4 K-phase warpgroups = wq again (which loses to ol on the
  H200, judge 1.051 vs 1.114). Not queued; o m=32 stays ol.
- **Incumbent audit vs judge evidence (scratch/runs33/inc_audit.py; per bucket the judge's same-run SGLang / ours ratio of
  each historically picked route)**: the tuner's most frequent pick is also the judge's best in 24 of 30 buckets; implied
  gain if every bucket ran its judge-best route ~+0.2% (1-2 sigma per bucket). Where the tuner TIES the routes (within its
  0.1 us noise) but the judge prefers another one, the incumbent is switched for v148 (scratch/runs33/incumbents2.py):
  unpooler m=1 -> ('rd', 1, 2, 8, 4, 13511073772601445) (judge 1.936 x9 vs incumbent (1,2,32,1) 1.884 x6), o m=8 ->
  ('rd', 1, 2, 8, 1, 13511073772601573) (1.407 x9 vs 1.387 x33). Not switched: o m=16 / router m=32 (the tuner times the
  judge's choice 0.1-0.4 us slower, above the margin; evidence thin). Expected ~+0.1%.
- (2) families: `python3 scratch/runs32/families.py scratch/runs31/{exp15b_chk,exp20_chk,exp23_chk,exp24_chk,exp25_chk,
  exp26_s,exp30_chk,exp30i_s,exp31_chk,exp32_chk}.txt` + `--tpl61 scratch/runs31/exp21_chk.txt` (new families WQXSTAG,
  WQSTAG); (3) `python3 scratch/runs32/ratios.py scratch/runs31/sub_v146_s.json scratch/runs31/exp26_s.json
  scratch/runs31/exp30i_s.json`; (4) v148 = `python3 scratch/runs32/mk_v148.py scratch/runs33/exp32.py
  scratch/runs33/sub_v148.py muse_proj_v148 --incumbents scratch/runs33/incumbents2.py <--drop-... of rejected
  families>` (exp32 = exp30i + wqx stagger + fixed wq stagger), then `flock... scratch/runs31/val_v144.sh` (9/9,
  candcheck 0 x 2, nearcheck 0), SCORE.
- **Robustness of tonight's superset (exp34 = exp30i + wqx / wq stagger + o m=1 WR twins; scratch/runs33/robust_exp34.log)**:
  candcheck bad 0 on held-out weight seeds 12345 and 777 (all layers, all candidates), nearcheck bad 0 on 32 more nearby
  shapes x {normal, outliers} (qkv m=3..200, o m=2..100, pooler m=2..250, unpooler m=2..200, router m=2..200).
- **og output burst (H100, judge-style; og no-store ablation abl 4)**: o m=256 og 7.68-7.84 vs no-store 6.66-6.98 (~1.0 us
  = the 4 MB bf16 output at the ~4.5 TB/s L2 write rate), o m=128 6.43-6.82 vs 6.08-6.43 (~0.35 us).
- **ogq = og with the CTA's 64-row W slice resident in smem and NQ sequential token passes whose async TMA stores
  overlap the next pass (scratch/runs33/ogq.cu + mk_ogq.py -> exp35.py; exact)**: much SLOWER (H100): o m=256 og 8.0 |
  ogq NQ 4 15.6 | NQ 2 12.2; o m=128 og 6.5 | NQ 2 9.8-10.1 | NQ 4 14.9. The resident 128 KB W leaves only ~64-80 KB for
  in-flight x tiles (og keeps ~200 KB of W + x stages in flight); x = 512 KB per CTA from L2, so the x ring becomes
  latency-bound. Re-streaming W per pass doubles W traffic instead. Closed; og's store burst stays.
- **Missing loop-trim twins on current incumbents (found Nov 3 ~09:40)**: LEAN (code bit 53) and TL2 (code bit 25) were added
  at v120 / v130 to the picks of that time; later picks never got them. (a) qkv m=1 incumbent = MX + TL2 + UN2 WITHOUT LEAN
  (MX + LEAN twins exist only without TL2): new twin MX + TL2 + UN2 + LEAN ('rd', 1, 1, 16, 1, 301741175075766885): main
  loop 106 instr per 2 units vs 130 (ALU-pipe 61 vs 75, IMAD 20 vs 30), 64 regs / 0 stack as the incumbent (LEAN's first
  H200 test gave qkv m=1 -0.35 us for 86 -> 75 instr per unit). (b) unpooler m=16 incumbent (2,2,4,1) UN2 without LEAN:
  LEAN twin 13511073768409137 -18% loop instructions (479 vs 582, ALU 207 vs 269), 126 vs 102 regs (same 2 CTAs / SM),
  0 stack. (c) TL2 twins of the qkv m=8 / pooler m=1 incumbent (13511073801962213; ST 1, KUC 8). exp37b = exp34 + (a) +
  (b) + (c) (ogq dropped); validation scratch/runs33/val_exp37b.log.
- **H100 ctime of the new twins (judge-style)**: qkv m=1 MX + TL2 + UN2 + LEAN 9.95-10.05 vs incumbent 10.02-10.18 (better
  in all 3 rounds); unpooler m=16 LEAN 16.86-16.96 vs 16.38-16.58 (+0.45, 126 regs); qkv m=8 TL2 9.60-9.76 vs 9.47-9.60;
  pooler m=1 TL2 16.16-16.29 vs 16.16-16.26 (tie). All exact. TL2 also looked neutral on the H100 before it won on the
  H200, so they ride as H200 twins behind the 0.10 us incumbent margin.
- **Scored slot 16:10:30 switched to exp37s** (= exp37b + incumbents2; 9/9 tests, exp37b fully validated: candcheck 0 x
  2, nearcheck 0, seeds 12345 / 777 / 99 on its exp34 base) via scratch/runs33/launch_nov3_exp37s.sh (falls back to
  exp30i if the logs are not clean) -> scratch/runs31/exp37s_s.txt.
- **Nov 4 follow-up note**: tonight's rd families (UN4 / UNF / ACC2 / EF / TPL, exp20-exp25) are twins of the OLD incumbents
  (qkv m=1: MX + TL2 + UN2 without LEAN). If tonight's H200 tuner prefers the new MX + TL2 + UN2 + LEAN twin AND one of
  those families, build their combination on the LEAN base first (same for TL2 / UN2 / LEAN twins added in exp37b / exp38).
  exp38 = exp37b + pooler m=8 UN2 twin (13511073801963749; 64 regs / 8 B stack = incumbent) + qkv m=16 TL2 twin
  (13511073802011747; 80 vs 75 regs, 0 stack, still 6 CTAs / SM).
- **Scored slot 16:10:30 -> exp38s** (= exp38 + incumbents2: 266 candidates; exp38 fully validated 9/9, candcheck 0 x 2,
  nearcheck 0, 4/4 isolation; exp38s 9/9) via scratch/runs33/launch_nov3_scored2.sh (pid 2331000; falls back to exp37s,
  then exp30i) -> scratch/runs31/exp38s_s.txt. v148 base for later tonight: scratch/runs33/exp38.py.
- **H100 ctime of the exp38 twins**: pooler m=8 UN2 16.42-16.58 vs incumbent 16.35-16.42; qkv m=16 TL2 10.50-10.66 vs
  10.21-10.30 (80 vs 75 regs). Of the six new loop twins only qkv m=1 MX + TL2 + UN2 + LEAN is ahead on the H100; the
  others tie or lose by 0.06-0.45 us (TL2 also looked neutral on the H100 before winning on the H200) -> H200 tuner
  questions behind the 0.10 us incumbent margin. Local judge replica of exp38s under heavy GPU sharing (other projects'
  unlocked jobs; tuner times +30%) 1.583 vs exp32 1.627 / exp30i 1.613 earlier: uniform drop on every load incl. v32,
  whose kernels did not change -> contention, not a regression signal.
- **Nov 3 H100 phase summary (03:00-11:30 UTC)**: measured and closed - small-N RS consumer throughput (2.6x the DRAM
  rate), phase-separated decode, wgmma B-read smem cost (~90 B/clk, layout-independent, no reuse), TMA start penalty
  (none on the H100), wq m=32 consumer (not the bottleneck), olc (compressed one-shot o), ogq (overlapped og output), og
  NWG / MW variants (re-confirmed), dual-path exchange (re-confirmed). Built for the H200: wqx stagger, fixed wq stagger
  (old crash = ABL bit collision), o m=1 WR2 / WR4, MX + TL2 + UN2 + LEAN qkv m=1 (-18% loop instructions; the only new
  twin ahead on the H100), TL2 twins (qkv m=8 / m=16, pooler m=1), LEAN (unpooler m=16), UN2 (pooler m=8),
  judge-informed incumbents (unpooler m=1, o m=8). Robustness: seeds 12345 / 777 / 99 + 32 more nearby shapes pass.
- **Window helper scratch/runs33/auto_v148.py**: runs families.py over tonight's result logs, drops the families that no
  bucket picked or kept within 0.10 us (dg / mq / wq / og / wqx stagger flags, UN4 / UNF / ACC2 / EF / TPL bits, new rd
  shapes; OCC / WR are kept for manual review) and prints the mk_v148.py command on scratch/runs33/exp38.py with
  incumbents2, plus the validation and scoring commands. Only valid on tonight's bit numbering (exp26+).
- **Decision tree for the pgap ([diag] gap / lk / lks) result tonight**: (a) gap ~1.3 us for every kernel incl. the empty
  one -> the judge's fixed framing, no lever; (b) grows with the CTA count (e.g. 512 vs 132 CTAs) -> fewer-CTA twins:
  o m=1 WR2 / WR4 are in exp34 (o m=8 already has WR2 / WR4); next qkv m=16 (576 CTAs), unpooler m=1 / m=8 (256 CTAs);
  (c) grows with dynamic smem -> smaller-STG twins of the ring kernels (og STG 5-8 x 24-40 KB, dg 7 x 26 KB, wqx, wq
  WS / XS, ol 192 KB); (d) cluster attribute costs (H200 zc m=8: launch / placement 0.35 us) -> cluster-free variants
  where a K split is avoidable (unpooler slice (1,2,32,1) CS1 exists; qkv m=16 CS 4 / router m=8 CS 16 need a
  cluster-free reduction). (b)-(d) also need the [diag] lks LDG stream as the reference.
- **Tuner vs judge pairing bias (Nov 3 ~11:30-12:30; scratch/runs33/{pin_o16.sh, adjtest.py, pairtest.py})**: is the tuner's
  candidate-vs-candidate alternation ranking routes differently from the judge's SGLang-paired median-of-ratios? (a) local
  replica with o m=16 pinned to A = ('rd',2,4,4,1,274886299745) vs B = A + UN2 + LEAN (13511073768411233): B 1.420 / 1.408 vs A
  1.379 / 1.387, but ctime A 4.42-4.45 vs B 4.58-4.67; (b) adjtest (random sequences, X timed after each predecessor
  {A, B, z} with the flush between): no self-adjacency / predecessor effect (A 4.03-4.54, B 4.48-4.64 after any); (c)
  pairtest (ONE process, same state + judge inputs: judge-style = each candidate's kernel_fn graph paired with the real
  baseline graph via harness time_pair, 6 interleaved rounds; tuner-style = candidates alternated): o m=16 judge A 1.405 /
  B 1.405, tuner 4.85 / 4.88; single 40-rep judge rounds swing 1.349-1.483. o m=32 (sub_v143mxs: ol vs rd (4,1,4,1)): judge
  1.114 vs 1.214, tuner 6.03 vs 5.52 -> both methods agree (rd ahead on the H100). => no systematic method bias; the o m=16
  B edge and the H200 o m=32 reversal are judge noise or H200 route effects, not a tuner artifact. Closed.
- **Ring prologue start latency (scratch/runs33/tmaring.py, H100, 132 CTAs, judge-style + globaltimer stamps, 256 ns
  steps)**: 1 x 12 KB per CTA: TMA judge-style 1.25 (chunk 0 1.28) vs cp.async 0.93 / LDG 0.90 (1.02): TMA +0.3 us on a
  lone copy. 16 x 12 KB burst: TMA 8.86 (c0 1.79, all 9.47) | per-thread cp.async 8.51 (c0 2.82, all 8.96) | LDG c0 + TMA rest
  8.61 (c0 1.28) | TMA c0 by 8 lanes 9.06 | cp.async c0 + noinc arrive + TMA rest 9.06 (c0 1.79). 8 x 24 KB: TMA 8.80 vs
  cp.async 8.58; 4 x 32 KB: TMA 6.05 vs cp.async 5.92 / LDG c0 + TMA 5.76. => an all-thread cp.async burst ends 0.13-0.5 us
  before TMA bulk copies; only an LDG first chunk lands chunk 0 earlier (cp.async c0 + noinc does not).
- **Ring producer A/B (scratch/runs33/ringprod.py, H100, 132 CTAs, warp 4 producer + 4 consumer warps reading the slot)**:
  28 / 50 MB through NS x CB slots: TMA vs cp.async producer warp (noinc arrive, count 32) vs cp.async prologue + TMA:
  16 x 6 KB 12.35 / 13.57 / 12.64 and 19.97 / 23.94 / 20.29 (a 32-lane cp.async producer is too slow for small slots);
  8 x 12 KB 11.58 / 11.30 / 11.42 and 18.78 / 18.27 / 18.69; 4 x 24 KB 10.75 / 10.72 / 10.62 and 17.86 / 17.70 / 17.82;
  2 x 48 KB 11.46 / 11.52 / 11.49 and 17.63 / 17.66 / 17.57. Chunk 0 lands 1.54 (6 KB) .. 3.58 us (48 KB) for every
  producer. => on the H100 the producer type is worth <= 0.3-0.5 us only at 12 KB slots; no ring-producer lever here
  (the H200 may differ: probe47 found big TMA copies best there).
- **H200 ring probe queued: CHECK probe_ring at 16:14:30 UTC Nov 3** (scratch/runs33/mk_probe_ring.py on sub_v146 ->
  scratch/runs33/probe_ring.py; launcher launch_nov3_pring.sh -> scratch/runs31/pring_chk.txt; local 9/9, prepare 120 s,
  H100 [diag] lines in scratch/runs33/val_probe_ring.log; also a v146 sample on tonight's node). [diag] trs = prologue
  burst (TMA / per-thread cp.async / LDG chunk 0 + TMA / cp.async chunk 0 + noinc + TMA: judge-style, chunk 0 median, all
  chunks); [diag] rps = steady-state W ring (28 / 50 MB, 16x6K .. 2x48K slots; TMA vs 32-lane cp.async producer vs
  cp.async prologue + TMA). Decision rule: a producer or start change is worth building only if the H200 shows >= 0.4 us
  on the slot shapes our ring kernels use (wq / mq ~6 KB W k-block slots, og / dg / wqx 24-48 KB stages); H100 shows
  <= 0.3 us at >= 12 KB and cp.async producers far worse at 6 KB.
- **exp39 = exp38 + WR2 / WR4 twins of qkv m=16 (2,1,4,4) (576 -> 288 / 144 CTAs) and unpooler m=1 / m=8 (1,2,8,4) (256
  -> 128 / 64 CTAs)** (scratch/runs33/mk_wrtwins.py; codes qkv 13511073768459363 /..461411, unpooler 13511073772603493
  /..605541): pre-built for the pgap decision tree branch (b) (H200 gap grows with the CTA count), run as CHECK
  exp39_chk. auto_v148.py now also reads exp39_chk; if the WR twins win there, build v148 from scratch/runs33/exp39.py
  instead of exp38.py (superset).
- Our true level ~1.58 -> #1 needs ~+7%. Budget check: d1 / v1 already sit at the 12-bit pure-stream bound plus the
  per-shape fixed costs (judge = t + 1.15, t ~1.26-1.45 + bytes / 4.7-4.78 TB/s); even a Shannon-bound format (~10.5
  bits) would only take d1 from 1.75 to ~1.96; d16 / d32 hold ~2.5 / ~6 us over their stream bounds, v16 ~19 us over
  memory floors (smem-port bound designs), v32 sits at ~85% of the throttled tensor peak. A +7% jump would need gains on
  every load at once; no single lever of that size is left in our measured budget.
- **H200 history, qkv m=16 by shape (82 runs with a qkv m=16 [tune] line, first-round delta to the run's best)**:
  ('rd',2,1,4,4) CS4 best in all 82; ('rd',2,1,16,1) CS1 (144 CTAs) median +0.30 (14 runs, once tied); mq (2,2,4) +0.50;
  ('rd',2,2,4,4) +0.90; mq (2,1,8) +1.30. => a cluster-free qkv m=16 twin is not worth building unless pgap shows a large
  H200 cluster launch cost; the WR twins (exp39: 288 / 144 CTAs, CS 4 kept) are the CTA-count hedge.
- (2) `python3 scratch/runs33/auto_v148.py` (family verdicts; base = exp39 when val_exp39 is clean AND exp39_chk picked
  or kept a new WR twin within 0.10 us, else exp38; mk_v148 + incumbents2; dry-run tested on old logs: 230 candidates,
  775 KB); (3) `python3 scratch/runs32/ratios.py scratch/runs31/sub_v146_s.json scratch/runs31/exp26_s.json
  scratch/runs31/exp38s_s.json`; (4) pgap decision tree (above) + [diag] trs / rps decision rule; (5) validate v148
  (val_v144.sh), SCORE; (6) send the decode-layer peer session the winners (tuple / code bits, judge delta, builder
  script + RESEARCH.md entry) - it asked for them for its Nov 4 in-layer port.
- **Nov 4 plan**: H100 00:00-16:00: combine tonight's winners on the LEAN / TL2 bases (mk_bits.py); act on pgap / pring
  (launch-shape or ring-producer twins only if the H200 shows >= 0.3-0.4 us).
- **exp39 validated (13:14 UTC)**: 8/8 isolation OK, 9/9, candcheck 0 x 2, nearcheck 0. Stack audit: the qkv m=16 WR2 twin
  (rd::kern<2,1,4,4,..,OB 6,..,WR 2>) is capped at 40 registers by its launch bounds -> 144 B stack (spills); WR4 68 regs /
  0 stack, unpooler WR2 / WR4 62 regs / 0 stack (= base). The WR2 qkv candidate (13511073768459363) was removed from
  exp39's CANDS (instantiation kept, unused; pre-drop copy exp39_prewr2drop.py); trimmed file 9/9 (val_exp39b_tests.log).
  Lesson: mk_wrtwins.py copies the base's OB; WR > 1 with OB 6 halves the register budget - audit stacks after WR twins.
- **Local judge replica A/B (scratch/runs33/replica_ab38.sh, shared GPU with another project's jobs)**: exp38s 1.5779 /
  1.5835 vs sub_v146 1.5710 / 1.6077 (v32 differs 2.6% on identical m=256 kernels -> +-1-2% replica noise). No H100-visible
  difference, as expected for H200-targeted twins.
- **Ring prologue, more modes (probe_ring re-validated 13:25 UTC, muse_proj_pring2, H100 numbers in val_probe_ring.log)**:
  4 x 32 KB per CTA: TMA chunk 0 lands 2.56 us whether or not the rest is staggered by 300 ns (TMAstag300 c0 2.56); with
  chunk 0 = 8 KB it lands 1.54 (judge-style 4.90 vs 5.86, less data); a lone 12 KB copy lands 1.28 (cp.async / LDG 1.02);
  LDG chunk 0 + TMA rest 1.28 vs 1.79 at 16 x 12 KB, while cp.async chunk 0 (noinc) lands with the TMA copies (1.79).
  => a TMA bulk copy lands progressively at a per-SM rate (a big chunk 0 costs ~1 us of first-data latency by its own
  size, not by queueing behind the rest), and only LDG-path loads bypass the async-copy queue. Prediction for tonight:
  exp31's wqx stagger twins (chunk 0 first, 250 / 500 ns) do not help. Lever for CONSUMER-bound ring kernels (wqx unpooler
  m=128 on the H200: loop 0.74 vs 0.68 us per chunk, W chunk 0 at 2.30 us): a small first chunk or the first 1-3 k-blocks
  of W by LDG straight into the decode registers (RS A operand), x tile 0 by TMA (lands ~1.0 us) -> consumer start
  ~1 us earlier. Not for stream-bound kernels (wq / mq m=32) nor SS kernels (og / dg) without an RS first k-block.
  Decide after the H200 [diag] trs lines (TMAc0=8K, LDGc0+TMA vs TMA c0 on the H200).
  CORRECTION (13:30): the wqx first-chunk split was already built and judged - F0 (Oct 31, src/wqx_gx_f0.cu: first-chunk
  split + peeled step) scored v112f0 with unpooler m=128 17.84 vs 17.85: no H200 gain (x chunk 0 is 32 KB at CH = 2 too,
  and the start is not the binding cost). The small-first-chunk / LDG-first lever above stays closed for wqx; the trs
  lines tonight are general data only.
- **exp39 robustness (scratch/runs33/robust_exp39.log)**: candcheck bad 0 on held-out weight seeds 12345 and 777 (all 271
  candidates incl. the WR twins and the exp37b / exp38 loop-trim twins), nearcheck bad 0 on 32 wider nearby shapes x
  {normal, outliers}.
- **exp39 WR twins, H100 ctime (judge-style)**: qkv m=16 WR4 15.26-15.36 vs base 9.95-10.08 (+5.3 us: 4 strips per CTA at
  the same warp count is latency-bound); unpooler m=8 WR2 / WR4 3.04-3.46 / 2.98-3.49 vs base 2.24-2.88 (+0.2..0.6).
  With the Nov 2 "struct" WR / WK / ST twins already lost on the H200 (exp_struct), the exp39 CHECK is now CONDITIONAL
  (launch_nov3_exp39.sh): it waits for pgap_chk.txt (until 21:00) and launches only if the H200 empty-kernel launch cost
  at grid 576 x 128 exceeds grid 132 x 512 by >= 0.25 us; otherwise the check slot is saved for v148 follow-ups.
- **auto_v148.py additions (13:45 UTC, dry-run tested)**: (1) base = exp39 only if exp39_chk ran and one of its new WR
  twins was picked / within 0.10 us, else exp38; (2) the 14 prune hints (scratch/runs32/prune_hints_nov3.txt; each in one
  bucket, none an incumbent, never picked in 5-20 H200 runs, mean +0.25..+0.62 us) go to mk_v148 --drop-cands unless one
  of tonight's [tune] lines picked it or timed it within 0.10 us (dry run on old logs: 11 dropped, 3 kept; 219
  candidates); (3) the printed BUILD line is shell-quoted (eval-able). New helper scratch/runs33/mk_incumbents3.py:
  incumbents2 + tonight's consensus picks (>= MINRUNS = 3 runs and >= half of the runs that tuned the bucket, in the base
  CANDS) for a possible v149 once enough of tonight's runs are in (v148 keeps incumbents2).
- Window limits re-read (TASK.md): prepare <= 300 s untimed, a whole run <= 10 min incl. compile; judge prepare_s of past
  builds 81-148 s (v126 with 267 candidates 129 s) -> tonight's 266-271-candidate builds fit. The setup record's copies /
  prepare_pad fields are randomized per run (copies 2 with 81 s, copies 1 with 129 s): not a second prepare.
- **Nov 4 candidate design, gated on tonight's [diag] rps (copy size at a FIXED 96 KB in flight: 16x6K / 8x12K / 4x24K /
  2x48K; probe47 found ~96 KB in flight per SM optimal and more in flight worse, so wq m=32's 16 x 6 KB ring is at the
  in-flight optimum and only the copy size can still cost)**: if 6 KB TMA copies are >= ~0.4 us slower than 24-48 KB on
  the H200 at 50 MB, build "GW + small head" for wq (chunked-W path exists: DPX >= 1280, GW = 2^n k-blocks per bulk copy
  / slot, consumers wait wfull[(j / GW) % WS] per k-block): producer issues chunk 0 as GW sub-copies (6 KB each, own
  head barriers wh[0..GW-1]) and completes wfull[0]'s phase 0 with a plain arrive; consumer k-blocks j < GW wait wh[j]
  (uniform branch outside the wgmma group); slots / empties / parities unchanged. Goal: small-copy start (GS lost by
  waiting ~1 us for the first big chunk) + big-copy stream; est. -0.3..-0.5 us on pooler / unpooler / qkv m=32 (d32 +0.3-0.5%),
  then the same for mq (pooler m=32 pick). If rps shows no copy-size effect: closed.
- **Local hang (13:40-13:50, H100 only, never in a judge build)**: a new ringprod.py mode P 3 ("TMA, chunk 0 as 6 KB head
  pieces with their own barriers") kept the full barriers' init count at 32 (the cp.async modes' count) while arriving
  once per phase (TMA) -> consumers spun forever (100% util at 126 W) holding the shared GPU lock; killed after ~7 min.
  Rule: every new probe / kernel mode runs to completion locally before it goes into any judge build (probe_ring was
  never touched); mbarrier init counts must match the arrival scheme of every mode.
- **Ring "small head" mode, H100 (ringprod.py P 3, fixed; scratch/runs33/ringprod_head.log)**: chunk 0 as 6 KB head pieces
  lands the first piece at 1.79-2.05 vs 2.30-3.58 us (24 / 48 KB slots) but the stream totals get 0.1-0.2 us WORSE (28 MB
  4x24K 10.85 vs 10.69, 2x48K 11.49 vs 11.36; 50 MB 17.86 vs 17.76, 17.82 vs 17.60; at 16x6K the same copy). => a head
  only pays where the consumer start binds (F0 already showed it does not for wqx on the H200); for the m=32 rings the
  decision rests on tonight's rps copy-size columns alone. Not added to probe_ring (validated build kept unchanged).
- **pairtest router m=32 (cluster kernels; exp38)**: rqzc (4,16,8,8,2304,1,3) judge-style 3.559 vs rtc2 (32,16,8,64) 3.262;
  tuner-style 3.94 vs 4.54 -> both methods agree (rqzc). The H200 route evidence favouring rtc2 (3.052 x12 vs 3.014 x70)
  is cross-build / selection, not a method bias: the prune hint for rtc2 stands. Method-bias question closed for rd, ol and
  cluster router kernels.
- **Local replica, 5 alternating rounds (replica_ab38.log + replica_ab38b.log)**: exp38s 1.5779 / 1.5835 / 1.5745 / 1.5810 /
  1.5920 (mean 1.5818) vs sub_v146 1.5710 / 1.6077 / 1.5856 / 1.6001 / 1.5817 (mean 1.5892): paired -0.47%, t ~ -1.0 (n.s.).
  Expected: exp38s's incumbent margin keeps H200-derived routes that need not be H100-optimal.
- **scratch/h200run.sh now retries the submit (14:20 UTC)**: HTTP 429 always (never accepted; Nov 1's 16:00 launches hit the
  account-wide limit), 5xx only for checks (a 5xx after acceptance must not double a scored run: scored 5xx = manual).
  Window monitor: `bash scratch/runs33/window_status.sh` (last line of every launcher log + result files present).
- **H100 tuner pick stability (exp38s prepare x 3 + 1, shared GPU; scratch/runs33/tunestab_*.txt)**: 17 of 30 buckets pick the
  same route in all runs; the other 13 alternate among near-ties (e.g. pooler m=1 round 3: three candidates at 19.74 /
  19.74 / 19.74; o m=1 round 2 spread 9.63-9.76). The incumbent margin acts as designed (a challenger 0.22 us ahead in the
  last round that timed both may replace the incumbent). Pick variation inside ~0.1 us is noise-level for the judge too.
- **Nearby-shape speed survey of exp38s (scratch/runs33/nearspeed_exp38s.log, H100 judge-style vs SGLang)**: every off-bucket
  m <= 32 shape well ahead (qkv m=2..24 1.36-1.65, o 1.05-1.49, pooler 1.48-1.57, unpooler 1.30-2.80, router 4.45-6.34);
  the only < 1.0 ratios (0.97-0.99) are shapes that run SGLang's own cuBLAS path (qkv m=48 / 64 under the dg m >= 77
  guard, m = 160 / 200 / 240 fallbacks, unpooler m=160 / 200) = cuBLAS run-to-run noise. Same picture as exp26.
- **Literature re-check (Nov 3 14:30, papers only, github.com excluded)**: nothing new beyond the known Shannon-bound tile-ANS
  (2606.15789), Unweight, ZipServ (2603.17435), DFloat11 (2504.11651); "Dissecting GPU Utilization for LLM Inference on
  Hopper" (2609.12923: small-batch decode GEMMs fill 64-row GMMA fragments poorly) is background. "NyoomFloat12" (alphaxiv
  listing, lossless 12-bit, fused GEMV 1.26-1.30x over BF16 GEMV on A100/H100/B200) = the 12-bit format class we already
  run at the stream bound; deliberately NOT opened (October timing + 12-bit fused GEMV: possibly a contestant's write-up).
  Head-variant recipe (if built Nov 4): wq tuple = ('wq', NT, NWG, CL, WS, XS, DP, KQ, SO, f9, f10, RI, GS, STAG[, HEAD]);
  abl_dp = (DP % 20) << 16 | KQ << 20 | SO << 24 | (DP // 20) << 25 | f9 << 28 | RI << 32 | GS << 33 | STAG << 35 (| HEAD << 37
  new), wq_run passes ABL bits 16-17 = STAG (add bit 18 = HEAD); chunked W needs SO = 1, no RI, (WS * 2^GS) % KQ == 0,
  XS % KQ == 0; W in flight = WS * 2^GS * NCW * 1536 B (unpooler m=32 pick (32,1,1,12,16,1,4,1): 12 x 6 KB = 72 KB; qkv
  (32,1,3,16,..): 96 KB). Twins at equal in-flight bytes: unpooler ('wq', 32, 1, 1, 3, 16, 1, 4, 1, 0, 0, 0, 2, 0, 1)
  (3 x 24 KB + head), qkv ('wq', 32, 1, 3, 4, 16, 1, 4, 1, 0, 0, 0, 2, 0, 1); kernel: Geo NBAR + GW head barriers, producer
  chunk 0 = GW sub-copies on wh[i] + plain arrive on wfull[0], consumer j < GW waits wh[j]; new WQ_LIST instantiations.
- **exp40h built + armed (14:50 UTC)**: scratch/runs33/mk_wqhead.py on exp38 -> exp40h.py (wq HEAD = ABL bit 18 via candidate
  field 14 / abl_dp bit 37; Geo + 8 barriers; producer chunk 0 as GW per-k-block copies on head barriers + plain arrive on
  wfull[0]; consumer k-blocks j < GW wait their head barrier). Twins for unpooler m=32 only: ('wq', 32, 1, 1, 3, 16, 1, 4, 1,
  0, 0, 0, 2, 0, 1) (3 x 24 KB + head) and its chunked control (.., 2); qkv m=32 is impossible (CL 3: 42 / 43 k-blocks per
  rank, not a multiple of GW -> no chunked layout). Both exact in isolation (err 1.66e-03 = base); H100 ctime pick 17.98-18.11 /
  chunked 17.60-18.27 / head 17.82-18.69 (DRAM-bound tie). Validation chain_exp40h.sh running; CHECK launcher
  launch_nov3_exp40h.sh fires only if pring_chk's 50 MB TMA columns show min(4x24K, 2x48K) + 0.4 <= 16x6K (H100: 17.70 /
  17.38 vs 19.71 would already pass - the H100's 6 KB ring is slow too, but the pick ties there anyway).
  Why exp40h is worth its check: the probe's own H100 rps already shows TMA 16x6K 19.58 vs 4x24K 17.60 / 2x48K 17.44 us on
  50 MB (one producer lane: mbarrier poll + ~80-145 clk per bulk copy per 6 KB, needed every ~490 clk at H100 rates) while
  the real wq unpooler m=32 12 x 6 KB pick ties the 24 KB chunked variant on the H100 (its stream keeps up there). At the
  H200's 43% higher rate a 6 KB copy is needed every ~330 clk -> plausible cause of the measured "m=32 ring loop ~5%
  slower than a pure stream" (and of mq's producer-issue bound): 4x fewer copies per byte should restore the H200 stream
  rate, and the head keeps GS's late start away. If exp40h's head twin wins: chunked + head for mq (pooler m=32) and a
  GW-aligned K split for qkv m=32 (e.g. 44 / 44 / 40 k-blocks per CL-3 rank) on Nov 4.
- **exp40h fully validated (14:55 UTC)**: iso 3/3 OK (err 1.66e-03), 9/9, candcheck 0 x 2, nearcheck 0, stack audit: the two new
  wq kernels (WS 3, XS 16, DPX 2561 = GW 4, ABL 0 / 262144) 64 / 62 regs, 0 stack. Armed: launch_nov3_exp40h.sh (pid 2463229)
  -> CHECK exp40h_chk after pring_chk if the H200 50 MB TMA columns pass the copy-size rule; triage.sh lists exp40h_chk.
  Read: unpooler m=32 [tune] line (pick (32,1,1,12,16,1,4,1) vs chunked (..,3,16,..,2) vs head (..,2,0,1)).
- qkv m=32 chunked prerequisite (Nov 4, only if exp40h wins): the K split (kp * KB) / CL is used by the wq kernel (kb0 / KBc),
  wq_stream (stream order) and plan_wq (escape records) and the chunked layout asserts KBc % GW == 0 per rank; a
  GW-aligned split (kb0 = GW * ((kp * (KB / GW)) / CL): 40 / 44 / 44 k-blocks at CL 3) must change all three consistently.
- **Warm-L2 test of exp40h (scratch/runs33/ctime_warm.py = ctime without the flush; unpooler m=32 W ~25 MB stays L2-resident,
  so the ring is fed far faster than any DRAM)**: pick 12 x 6 KB 12.93 / 14.50 / 14.21 | chunked 3 x 24 KB 13.28 / 15.23 / 14.78
  | chunked + head 14.82 / 16.48 / 16.19 us. => at high feed rates the REAL wq ring is not producer-issue bound with 6 KB copies
  (the probe's 16 x 6 KB slowness comes from its own 1-lane producer / 4-consumer-warp structure, not from copy size), and
  the head variant costs +1.5 us there. Producer-rate hypothesis rejected for wq; exp40h stays armed only as an H200
  re-test of chunked W at unpooler m=32 (Oct 28 wg1: GS2 WS3 18.62 vs 18.91 then-pick = -0.3 on the H200) with tonight's pick.

## Session 38 (Nov 3 16:00 UTC -): mq LW (W by LDG) for m = 16 / 32
- Tonight's checks (all true ~1.57-1.60, no step change): exp15b 1.5959, exp20 1.5800, exp21 1.5740, exp23 1.5734, exp24
  1.5703, exp25 1.5705, pwbw 1.5848, exp30 1.5684, exp31 1.5765, exp32 1.5941, exp34 1.5922, pgap 1.5646, pring 1.5606.
  Scored: exp26 1.5723 (2419e32c), **exp38s 1.6056 (b8085aa5).
- **pgap (447ff60c)**: empty kernels cost ~0 judge us for any grid / block / smem / cluster config (-0.06..-0.22): launch
  configuration is not a lever (exp39 WR twins skipped). Judge-style time = in-kernel span (gap -0.1..+0.16 us).
  lks 50 MB pure LDG stream: 132 x 512 threads 14.46 us vs 264 x 512 / 132 x 1024 12.99 (more loads in flight).
  icache columns are execution-bound (n instructions x 16 warps / 4 SMSPs), NOT cold-fetch cost: no lever.
- **probe_ring (45b816b7) rps 50 MB (96 KB in flight)**: TMA 16x6K 17.63 / 8x12K 13.95 / 4x24K 13.06 / 2x48K 12.99
  (28 MB: 10.59 / 8.64 / 7.87 / 8.32); c0 (first chunk) 1.28 / 1.54 / 2.05 / 2.82. The probe's 6 KB ring is far slower
  than real kernels with 6 KB copies (mq pooler m=32: 48 KB in flight, ~13.2 us t), so the absolute gap does not
  transfer; exp40h (wq chunked + small head, unpooler m=32) launched on this condition (f035bab5).
- Per-shape excess over floors x value (median of 5 runs): v16 pooler m=128 6.7 us (1.7%), qkv m=128 5.8 (1.5%),
  unpooler m=128 4.7 (1.2%), d32 qkv 2.5 (0.8%), d32 unpooler 1.9 / pooler 1.8 / router 1.7 / o 1.5, v32 qkv 2.7,
  v32 router 2.7, v16 router 1.9 (floors: 12-bit stream 1.9 + MB / 4.64; m >= 128 max(stream, compute / 0.9) + 2.4,
  optimistic: ignores the split-K exchange).
- v148 = exp38 + incumbents2 + 22 never-picked drops (auto_v148: all families KEEP but NEWRD): validated 9/9,
  candcheck 0, nearcheck 0, seed 99 0, stack = exp38; scored 23c897f16cdf4785 (16:31).
- **mq LW (scratch/runs34/mk_mqlw.py -> exp41.py)**: mq ABL 16384 = the weights by LDG straight into each consumer
  warp's registers (ring of D = 2 k-blocks, + 32768: D = 3), producer copies only x tiles + records. Motivation: m = 32
  kernels sit ~1.3-1.5 us above a pure LDG stream (TMA ring first data + slower ring), rd LDG streams within ~0.5 us
  at m <= 16; mq is mma.sync, so register loads avoid the wgmma.fence drain. Twins: pooler m=32 (4,1,8,2,8),
  unpooler m=32 (4,2,4,2,4 / 4,2,6,2,6), qkv m=32 (4,2,4,2,4, S 3), o m=32 (4,2,4,2,4), unpooler / pooler m=16.
- **H100 judge-style A/B (pair_exp41.log, pairtest.py)**: LW loses to the TMA mq everywhere (pooler m=32 1.442 vs 1.485,
  unpooler m=16 1.321 vs 1.369, pooler m=16 1.478 vs 1.511, qkv m=32 1.374 vs 1.470); the TMA mq (4,2,4,2,4) beats the
  H200 picks on the H100 (qkv m=32 S3 1.470 vs wq 1.306, o m=32 1.210 vs ol 1.112, unpooler m=32 1.342 vs wq 1.302),
  but the H200 history has it ~0.4 us behind wq at qkv / unpooler m=32: the H100 cannot rank TMA ring kernels.
- **exp39 check (95bc36e1, 1.5760)**: WR4 qkv m=16 not in the top 12 (> 13.5 vs 13.2), WR2/WR4 unpooler m=1/8 7.7-8.0
  vs 7.6: WR twins closed on the H200 (pgap had already removed their launch-cost motivation).
- **exp41 check (7262eb53, 1.5923)**: LW closed on the H200 too: pooler m=32 LW 19.7 / LW 10 warps 19.4 vs mq 18.5;
  qkv m=32 LW 15.5 vs wq 14.4; unpooler m=32 LW 19.2 vs wq 18.3; o m=32 LW 10.4 vs ol 10.0 (= TMA mq 10.0). Deeper TMA
  mq rings (more W in flight) also lose: pooler NS 12 19.0 vs NS 8 18.5, qkv / unpooler NS 8 14.9 / 18.8.
  => the m=32 limit is not W in flight nor TMA-vs-LDG delivery.
- **m=32 per-CTA rate (H200, judge numbers)**: pooler (128 CTAs) 50.3 MB / 128 / 11.9 us = 32.9 GB/s per CTA; qkv
  (108 CTAs) 28.3 MB / 108 / 8.1 us = 32.5 GB/s: the same ~33 GB/s (~13 weights / clk / SM) at 4.2 and 3.5 TB/s total,
  so qkv m=32 is per-CTA bound, not DRAM bound: 132 balanced CTAs would give ~4.3 TB/s (-1.4 us judge, +0.46%).
  Needs a 132-CTA partition of 36 x 64-row tiles (stream-K: 34.9 k-blocks per CTA, global fixup of 8 KB partials).
- **mq OCC (scratch/runs34/mk_mqocc.py -> exp42; mq ABL 65536 / 131072 = __launch_bounds__ minBlocks 2 / 3; small CTAs
  of 4 consumer warps, family A NRG 1 x P 4 (56 KB, 3 per SM), B NRG 2 x P 2 (80 KB, 2 per SM), 124-125 regs, no
  spills)**: H200 check 630fbb7e (1.5824): o m=32 A (256 CTAs) **9.95 vs ol 10.14 (picked, -0.2 us)**; unpooler m=32 A
  18.7 vs wq 18.5; pooler m=32 A S2 19.4 / B S4 26.3 vs mq 18.5; qkv m=32 A S2 / B S4 (144 CTAs) 16.8-16.9 vs wq 14.6.
  H100 judge-style: qkv tie (1.317-1.324), pooler A 1.472 vs 1.498 (B S4 1.052), unpooler A 1.379 vs wq 1.309.
  => the ~33 GB/s per CTA of the m=32 TMA kernels is not lifted by more CTAs per SM: the per-CTA-rate idea (stream-K
  qkv m=32) loses its basis. Only the o m=32 OCC A twin is worth keeping.
- **v149 = v148 + o m=32 mq OCC A twin** (scratch/runs34/mk_mqocc.py --o32; validated 9/9, candcheck 0, nearcheck 0,
  seed 99 0): scored aa288daf 1.5761 (noise band); o m=32 OCC picked again 9.44 vs ol 9.76.
- **exp43 (ec774a8d, 1.5711) = v149 + OCC A twins at m=16 (MT 2, scratch/runs34/mk_occ16.py)**: o m=16 9.3 vs rd 9.0,
  pooler m=16 S2 18.1 vs rd 17.5, qkv m=16 S2 not in the top, unpooler m=16 17.7 (round 3 near-tie, incumbent rd kept):
  m=16 OCC closed. o m=32 OCC won a third time (9.76 vs ol 10.14): keep.
- **m=32 bottleneck recap (H200 wqw3 + tonight)**: no wgmma -2.4 us is the biggest single ablation; more K-phase
  warpgroups (KQ 5), more consumer warps (P 12: +2.5 us), more CTAs per SM (OCC), deeper rings, LDG weights: none lifts the
  ~33 GB/s per CTA. It is a per-SM resource on the H200 that the H100 does not reproduce; next step would be an H200
  ablation probe of the mq / wq consumers (no-wgmma / no-x / no-decode twins at m=32), not another blind variant.
- **m32diag (H200 de1e3d8b, probe = v149 + [diag] hook, twins never in CANDS; local H100 run first)**, tuner us, 301 reps:
  wq unpooler m=32 (32,1,1,12,12) 17.92 | no-wgmma 17.54 (-0.38) | fake-decode 17.86 (-0.06) | no x + no W data 14.88
  (-3.04); mq pooler m=32 (4,1,8,2,8,256) 18.27 | no-mma 18.21 (-0.06) | no-x 18.02 (-0.26) | no-W 15.33 (-2.94).
  H100 same build: 23.20 / 22.56 / 23.17 / 14.94 and 22.59 / 22.53 / 22.72 / 15.26. => on the H200 the m=32 picks are
  W-STREAM bound (compute and decode are nearly free, x costs ~0.26).
- **Per-SM DRAM rate cap (H200)**: every memory-bound kernel tops out at ~33-36 GB/s per streaming SM: rd pooler m=1
  (256 CTAs on 132 SMs) 35.7, rd qkv m=1 (144 on 132) 34.2, mq pooler m=32 (128) 32.9, wq qkv m=32 (108) 32.5, pgap lks
  pure LDG 30.0 (512 thr / SM) / 33.8 (1024). Deeper rings, more warps / CTAs per SM, LDG vs TMA do not raise it, so
  bandwidth scales with the NUMBER OF SMs streaming: 132 SMs ~4.5-4.7 TB/s (= DRAM peak), 128 ~4.2-4.4, 108 ~3.5.
  This explains the o m=32 OCC win (256 CTAs on all SMs vs ol's 128) and tonight's negatives. Shapes not streaming on
  all 132 SMs: qkv m=32 (wq 36 x CL 3 = 108 CTAs: ~-18% => ~1.4 us), pooler / unpooler m=32 (128: ~0.35 us each),
  pooler m=16 (rd RT 2: 128 CTAs?), o m=16 (rd (2,4,4,1): 128?). Fix = a balanced 132-CTA partition: stream-K over
  (tile, k-block) with a global fixup (red.add into a zeroed FP32 buffer + per-tile counter, last arrival converts and
  re-zeroes); qkv m=32 net ~-0.9..-1.15 us after a ~0.3-0.6 us fixup (+0.3%).
- **smcap probe (H200 0c4181ca; scratch/runs34/probe_smcap.py = probe_gap with only lks: pure LDG stream, 1024
  threads, 8 x 16 B loads in flight per thread)**: 50 MB grid 108 / 120 / 128 / 132: 12.90 / 12.74 / 12.99 / 12.96 us;
  28 MB grid 108 / 132: 7.94 / 7.49. => NO per-SM DRAM cap for LDG streams: 108 SMs pull 4.5 TB/s (~42 GB/s per SM).
  The ~33 GB/s per CTA is specific to our m=32 TMA-ring kernels (insensitive to ring depth, copy size, CTAs per SM,
  x traffic), so it is a per-CTA limit of those kernels: qkv m=32 (108 CTAs, 3.5 TB/s) still gains from 132 balanced
  CTAs (stream-K, est. -1..-1.45 us before fixup), and a TMA-ring kernel that streamed like lks (~42 GB/s per SM) would
  gain ~20% of the stream time on every m=32 shape (the bigger, still unexplained prize).
- **Stream-K qkv m=32: shelved (design costed, not built)**. 132 CTAs x 34.9 k-blocks of the (tile, k-block) order: every
  64-row tile is shared by 3-5 CTAs, so each tile needs a global fixup (FP32 red.add into a zeroed buffer + per-tile
  counter + fence, last arrival reads 8 KB, converts, re-zeroes): ~0.5-1 us on the critical path at kernel end, against
  a stream gain of ~1.1-1.46 us (108 -> 132 CTAs at ~33 GB/s each). Net +0.1-0.3% for a large wq / mq rewrite; the
  doubled-SM alternatives (144 CTAs) make stragglers (OCC qkv 16.8 vs 14.6). Cluster splits cannot reach 132 (36 x
  3.67; cluster 7 / 11 co-residency). Open question kept: why the m=32 TMA-ring CTAs stream ~33 GB/s when an LDG stream
  reaches ~42 GB/s per SM (smcap) and the probe ring with >= 24 KB copies matches LDG.
- **v150 = v149 + consensus incumbents** (mk_incumbents3 over tonight's 23 runs, MINRUNS 4: unpooler m=16 -> ('rd', 2,
  1, 8, 1, 9007199263163491) 17/23 picks; o m=32 -> the OCC A twin by hand, 3/3 wins): validated 9/9, candcheck 0,
  nearcheck 0, seed 99 0.
- **exp44 = v150 + GW-aligned wq K ranks (scratch/runs34/mk_wqgw.py)**: kernel kb0 = GW ((kp (KB / GW)) / CL) (= old
  split at GW 1), wq_stream / plan_wq / the C++ KB check follow; qkv m=32 chunked twins (CL 3: ranks 40 / 44 / 44 at GW 4,
  42 / 42 / 44 at GW 2): ('wq', 32, 1, 3, 4, 16, 1, 4, 1, 0, 0, 0, 2), (3, 16, ..., 2), (8, 16, ..., 1). Isolation OK
  (all exact; GW 1 picks unchanged). Purpose: the only per-CTA-bound TMA shape (108 CTAs, 3.5 TB/s) is where a copy-size
  effect could show (exp40h tested it at the DRAM-limited unpooler m=32). Nov 4 first check.
- **The m=32 per-CTA cap reproduces on the H100 with reduced grids (scratch/runs34/percta.py: a layer's matrix shrunk
  so only 32-64 CTAs run, DRAM far from saturation; graph - trivial, cold)**: wq unpooler (32,1,1,12,12) 32 CTAs 35.9 GB/s
  per CTA, 64 CTAs 34.8; mq pooler (4,1,8,2,8) 32 CTAs 40.2, 64 CTAs 38.4 (H200 ~33). Pure LDG reference (lks_ref.py,
  32 CTAs): 1024 threads (128 KB in flight) 86.9 GB/s, 512 (64 KB) 47.9, 256 (32 KB) 24.2 -> Little's law at ~1.3-1.5 us.
  The TMA-ring kernels hold 72 KB (wq) / 48 KB (mq) of W ring but stream like ~50 KB of LDG: their rings are not kept
  full (slots held by the consumers?). The H100 can now be used to find the cause (sweep running).
- **H100 per-CTA sweep at 32 CTAs (percta_sweep.log; wq unpooler-shaped N 2048 K 4096 base 12.26 us = 35.9 GB/s / CTA)**:
  WS 16 / XS 8 11.39 (39.0) | WS 12 / XS 16 12.32 (35.7) | chunked 3 x 24 KB (exp40h) **10.43 (43.1)** | no-wgmma 9.89
  (45.8) | fake decode 11.94 (37.0) | no data 9.25 (49.5). mq pooler-shaped N 1024 K 8192 base 11.07 (40.2): Q 4 (12 KB
  copies) 10.40 (43.2) | no-x 10.05 (44.9) | no-W 9.79 (46.3) | no-mma (ALU stand-in) 11.55. => in the per-CTA-bound
  regime bigger W copies and fewer consumer stalls (wgmma) raise the per-CTA rate; at 128 CTAs on the H200 the same twins
  were neutral (near the DRAM limit).
- **qkv m=32 chunked twins at reduced grids (H100, exp44, CL 3)**: 36 CTAs base 8.70 us | GW 4 WS 4 8.45 | GW 4 WS 3 8.42
  | GW 2 WS 8 8.19; 72 CTAs base 8.77 | 9.22 | 9.25 | 9.15 (worse). Short per-CTA streams (~43 k-blocks) pay the later
  first chunk + the 40 / 44 / 44 split; the H200's 108 CTAs are closer to the 72-CTA case: exp44 expected to tie / lose.
- **Stream-K fixup cost (H100 microbenchmark scratch/runs34/fixup.py: 132 CTAs, 36 tiles, 8 KB FP32 partial per segment,
  red.global.add.v4 into a zeroed buffer + __threadfence + tile counter, last arrival reads / converts / re-zeroes)**:
  +2.98 us (one segment per CTA) and +15.8 us (two segments per CTA, ~7 contributors per tile) over plain stores
  (same with an 8000-clk work spin). Same-address FP32 reds from several CTAs serialize at L2. A per-contributor slot
  layout would still pay fence + counter + read-back (~1 us) against the ~1.4 us gain: **stream-K closed** for qkv m=32.
- **Fixup benchmark, clean (tile tables from the host)**: no fixup 0.06 us (4.42 with an 8000-clk spin) | red.add fixup
  +3.52 / +3.55 us | per-contributor slots + read-back +4.70 / +4.54 us (H100, 132 CTAs, 36 tiles, 8 KB partials, every
  thread fences). Any cross-CTA global fixup at kernel end costs ~3.5+ us here: stream-K is dead for these sizes.
- **qkv m=32 more K phases (exp45 = exp44 + wq KQ 5 / 6 / 7 twins, 63-64 regs, no spills; static_assert "K phases"
  needs XS >= 13 at KQ 7)**: H100 reduced grids (36 / 72 CTAs): KQ 4 (16,16) 8.64 / 8.90 us | KQ 5 (15,15) 9.38 / 9.47,
  (20,10) 9.57 / 9.79 | KQ 6 (18,12) 9.63 / 9.95, (12,12) 9.70 / 9.82 | KQ 7 (14,14) 10.24 / 10.37: monotonically worse.
  The wq m=32 consumer is not short of parallel chains (more phases add reduction / tensor-pipe contention). Closed;
  with ring depth, chunking, OCC, LW and stream-K closed too, qkv m=32 stays at wq (32,1,3,16,16).
- **rd pooler m=1 at reduced grids (H100)**: 32 CTAs 55.7 GB/s per CTA, 64 CTAs 42.6 (2.72 TB/s), 256 (full) 3.32 TB/s
  (DRAM-bound). With ~2 CTAs per SM in production, rd has ~3x the H200's per-SM DRAM share: the small-m rd kernels are
  DRAM-bound on the H200 (4.5-4.85 TB/s effective); no issue-rate lever left there.
- **Where the remaining excess sits (value-weighted, Nov 3 runs)**: router shapes ~2.4% in total (d32 1.66 us, v32 2.66,
  v16 1.93, d16 0.88, v1 0.59, d1 0.33 over 12-bit / compute floors), m=128 projections (boxed by smem / split-K),
  qkv m=32 (per-CTA bound, every lever closed). Router m=8-32 = cluster-16 K split (256 CTAs, x re-read per strip:
  8 MB of x vs 6.8 MB of W at m=32; DSMEM partial sums ~0.57 us at m=8); bigger K splits make 4 MB+ of partials
  (fixup cost 3.5+ us). No cheap router lever identified.
- Scored tonight: exp26 1.5723, exp38s 1.6056, v148 1.5815, v149 1.5761, v150 1.5987; checks 20/20. Real gains found: o
  m=32 mq OCC A twin (-0.2..-0.4 us, 3/3 H200 wins), consensus incumbents (v150). Closed: mq LW, deeper mq rings, OCC
  elsewhere, WR twins, chunked + head (exp40h), launch config (pgap), per-SM DRAM cap (smcap: none for LDG), stream-K
  (fixup 3.5+ us), wq KQ 5-7, qkv m=32 chunked at 72 CTAs (H100). Next: exp44 check Nov 4 16:00.
- **exp44 scored 6200b95d: 1.6033** (good draw, board best stays exp38s 1.6056). qkv m=32 chunked twins on the H200:
  GW 4 WS 3 14.6, GW 2 WS 8 14.7, GW 4 WS 4 14.8 vs pick (16,16) 14.0 (rounds 2-3 14.11-14.14): lose by 0.6-0.8 us,
  exactly as the H100 72-CTA proxy predicted (9.15-9.25 vs 8.77): **the reduced-grid H100 method predicts the H200 for
  m=32 TMA-ring variants**. Chunked qkv m=32 closed.
- **Overlooked-winner scan** (same-run deltas vs the incumbent over every H200 [tune] line, candidates absent from
  v150): router m=32 rts (-0.7 / -0.6, n=1 each), qkv m=16 rd 13511073769505891 (-0.3, n=1), unpooler m=32 mq
  (4,2,4,4,3,1,1280) (-0.3, n=1), o m=16 rd (2,2,4,1,13511073768411233) (0 / -0.6); pooler m=32 "-3.x" rows = one
  anomalous run.
- **exp46 = v150 + rts re-added for router m=32 (scratch/runs34/mk_rts2.py; src/rts.cu with RTS_LIST = T 32 only;
  router isolation via scratch/runs34/one_router.py, err 2.5e-6 at m 16 / 25 / 32; validated 9/9, candcheck 0, nearcheck
  0, seed 99 0)**: scored 9516af59 1.5628 (low draw elsewhere) but **router m=32 rts (32,8,0,128) 8.51 vs rqzc 9.06-9.09
  tuner (picked); judge router m=32 4.66 us vs 5.03-5.19 typical (ratio 3.30 vs ~2.95-3.0)**: a real -0.4..-0.5 us
  (+0.15% d32), second win in two trials. Keep rts in every build from now on; incumbent router m=32 -> rts.
- **v151 scored eb14febf 1.5711** (= exp46 + router m=32 incumbent rts + re-added qkv m=16 rd...505891, o m=16 rd
  (2,2,4,1,...411233), unpooler m=32 mq (4,2,4,4,3,1,1280); validated 9/9, candcheck 0, nearcheck 0, seed 99 0). rts 3/3
  wins (8.42 vs 8.99 tuner; judge router m=32 4.47 us, ratio 3.41). The three re-added single-sample candidates led
  round 1 by ~0.1 us each but lost / tied in rounds 2-3 (incumbents kept): ties, no gain. wqx64 (pooler m=128, picked
  once in v112f0) loses to lt in 9 of 10 same-run lines: not a missed winner either. Current best code: sub_v151.py (o
  m=32 OCC + rts + incumbents).
- **o m=32 OCC variants (exp47 = v151 + 4 twins; H100 judge-style pairtest, ratio / tuner us)**: ol 1.143 / 5.90 |
  OCC A (4,1,4,2,4, MINB 3) 1.258 / 5.30 | NS 6 1.226 / 5.50 | Q 4 NS 2 1.262 / 5.28 | P 2 1.097 / 6.00 | **MINB 2
  (65792) 1.282 / 5.12**. All 125-126 regs, no spills, exact. Keep MINB 2 and Q 4 as H200 twins of the A3 pick.
- **v152 scored 41ff250d: 1.5837** (= v151 - 3 tie candidates + o m=32 OCC twins MINB 2 / Q 4; validated 9/9, candcheck
  0, nearcheck 0, seed 99 0). d32 load x1.544 = best of the night (o m=32 5.77, router m=32 4.66 judge). o m=32: A3 9.50
  / MINB 2 9.47-9.50 (tie) / Q 4 9.82 / ol 9.76; rts 4/4 wins (8.10 vs 8.67). Nov 3 totals: scored 9 (exp26 1.5723,
  exp38s 1.6056, v148 1.5815, v149 1.5761, v150 1.5987, exp44 1.6033, exp46 1.5628, v151 1.5711, v152 1.5837), checks
  20. Best code now: scratch/runs34/sub_v152.py.
- **TMA-sharing test (H100, 32 CTAs, mq pooler-shaped; probe_tmash.py)**: with x: NS 8 40.0 GB/s / CTA, NS 12 34.5,
  NS 16 36.7 (deeper is worse); no-x: NS 8 44.5, NS 12 43.1, NS 16 44.1 (flat). The SM pushes ~92 GB/s of TMA (W 40 +
  x 52) with x present, so no per-SM TMA byte ceiling at ~38 B/clk (forum figure) here; the W bulk stream alone flattens at
  ~44 GB/s per CTA at any depth. ncu (mq at 32 CTAs): issue 0.33 / scheduler, 66% no-eligible; stall cycles wait 6523 >
  long scoreboard 5460 > selected 3112 > short scoreboard 2316; 25.5% of stall samples in the full-barrier try_wait
  loop, 7.4% on the decode's first LOP3 (waiting on the W LDS); ALU 45% of 894K warp instructions (~99 ALU / 2048-weight
  k-block). => per-copy TMA cost for 6 KB W copies + consumer data waits; 12 KB copies help at 32 CTAs (Q 4 +7.5%).
- **qkv m=32 chunked + small head (exp48 = exp44 + mk_wqhead patch ported to CL 3, scratch/runs34/mk_wqhead2.py)**, H100
  36 / 72 CTAs: base 8.54 / 8.86 | head GW 4 WS 4 8.80 / 9.86 | GW 4 WS 3 9.06 / 9.79 | GW 2 WS 8 8.93 / 9.63 (worse than
  plain chunked 9.15-9.25 and base). Chunked qkv m=32 closed for good.
- **Robustness (v152)**: per-candidate plan building is wrapped in try/except ("skipped in preparation") and the tuner
  skips candidates that fail to run, so a held-out-seed escape overflow (mq_records8 > 32 per warp) drops a candidate
  instead of crashing the run. Extra-seed candcheck (router + o, seeds 7 / 31337): bad 0.
- **v153 scored 6295f81c: 1.5784** (= v152 + rts T=16 for router m=16 + mq OCC twins at unpooler m=32; validated 9/9,
  candcheck 0, nearcheck 0, seed 99 0; rts T16 exact at m 8 / 9 / 16): router m=16 rts 8.35-8.38 vs rrt 8.38 (tie, rrt
  kept); unpooler m=32 OCC 18.5 vs wq 18.4 (tie / behind); router m=32 rts 5/5 wins (8.58 vs 9.06). Best code stays
  sub_v152.py (v153 = v152 + neutral twins).

## Session 39 (Nov 3 2026, from 21:35 UTC): m=256 o / router analysis, og MW = 2 twin
- **Judge timing (profile JSON, replay_overhead)**: time = median(event span) - fixed, fixed = 2 one - two of a trivial
  graph (~4.06 us of 5.02); one trivial kernel costs ~0.96 us of judge time, so every shape carries ~1 us of kernel
  launch / completion on top of its GPU duration (unpooler m=1: judge 3.68 vs profiled 2.7 us).
- **cuBLAS qkv m=256 pick decoded**: (66, 124 = TILE_72x64, 1, .., 35 = STAGES_64xAUTO, 0, 2 = cluster 1x1x1): 32 x 4 =
  128 CTAs, no split-K, 2.2 MB of x + W per CTA in ~16.3 us = ~137 GB/s per SM. The H200's per-SM L2 ingest is not capped
  at the ~100 GB/s seen in rtz; og o m=256 (640 KB per CTA, ~81 GB/s) is shared-memory bound, not ingest bound (SS wgmma
  m64n256: 80 KB of smem traffic per 1M MACs = 640 clk vs 512 of tensor work). pooler m=128 lt (66, 15 = TILE_64x64,
  cluster 1x2x1): 64x64 SS tiles need ~2x their tensor time in smem traffic -> ~50% MMA efficiency, as measured.
- **o m=128 early / late pieces: not worth building**: og o m=128 sits at three nearly equal limits on the H200 (DRAM
  16.8 MB ~3.7 us, per-SM ingest 384 KB, smem ~3.4 us model); the redesign only cuts ingest / smem (-12%), DRAM stays.
- **exp49 = v152 + og MW = 2 twins for o m=256** (128-row x 128-token CTAs on a (64, 2) grid: ingest 512 KB vs 640 KB per
  SM, same smem traffic per MAC; scratch/runs34/mk_ogmw.py; kernel_fn guard: og MW > 1 needs m % NT == 0, nearby o
  m=129..255 fall back to ('og', 256, 1, 1, 5, 1)). Isolation exact (probe rows 0 diff), validated 9/9, candcheck 0,
  nearcheck 0, seed 99 0, new kernels STACK 0. H200 check 959ad4b87bf14bae (queued > 25 min at 22:27).
- **probe_tl128 (scratch/runs34/mk_probe_tl128.py)**: exp49 + -DOG_TL + a [diag] hook printing per-CTA globaltimer
  timelines (median / max over CTAs) of o m=128 / 256 og (incl. MW = 2) and router m=128 rtz / m=256 rtzy: start,
  first k-blocks, loop end, epilogue, end. CHECK probe only.
- **exp49 H200 check 959ad4b8 (1.5764, queued 25 min)**: o m=256 og (256, 1, 1, 5, 1) 12.6 | stagger twins 12.8-13.0 |
  **MW = 2 twins 13.3 / 13.5 / 13.9 (lose 0.7-1.3 us)**. og o m=256 is not per-SM-ingest bound on the H200 (the
  smem-traffic model); 128-row CTAs (two consumer warpgroups re-reading one x tile) are slower still. Closed.
  Loads: d1 1.748 d16 1.629 d32 1.528 v1 2.187 v16 1.311 v32 1.231.
- **Nov 3 22:49-22:54 scored batch**: Every build is a validated v152-lineage configuration (no comment-only resubmits;
  content-hash dedup would return the cached result anyway): exp49_s 634848e2 (v152 + og MW 2 twins + o nearby guard) |
  v154_s f824a858 (v153 + TUNE_MARGIN 0.05) | v155_s eca47a28 (v152 + margin 0.2) | v157_s d0c5f015 (v153 + margin 0.2)
  | v159_s e9fb4d91 (v153 minus 41 never-picked candidates from 100 H200 tuner logs, CUDA source unchanged) | v156_s
  9ac95d0a (v152 + o m=256 lt (66,21,..,4,..) + unpooler m=256 lt 0 (66,20,..,5,..), isolation exact) | v158_s 0b283114
  (v152 + og STG 9 for o m=128, isolation exact) | v160_s 24712ce6 (v159 + the v156 / v158 additions). Local: v154 /
  v155 9/9.
- **TMA copy-count ceiling (scratch/runs34/tmacap.py, H100, pure ring streams of a cold buffer, consumers only wait /
  release; per-CTA GB/s at 32 CTAs)**: the rate follows the COPY SIZE, not the bytes in flight: 1 KB copies x 64 slots
  10.8 | 3 KB x 32 / x 48 21.2 / 21.4 | 6 KB x 8 / 16 / 24 41.3 / 41.7 / 41.4 | 12 KB x 8 / 16 74.5 / 77.7 | 24 KB x 8 78.5
  (saturated). ~8 bulk copies outstanding per SM (rate ~ 8 x C / ~1.2 us). Extra issuing lanes help little (3 KB: 2 /
  4 / 8 lanes 20.8 / 24.4 / 27.4; 12 KB: no change); a cp.async ring from one warp is slower (17-45 GB/s) and a TMA +
  cp.async hybrid only drags the TMA half down. At 108 / 132 CTAs the H100 is DRAM-bound (~23-27 GB/s per CTA for all
  modes). So small W copies (3-6 KB per slot, plus the x copies sharing the ~8 outstanding) explain the per-CTA ~33 GB/s
  of the m=32 rings at REDUCED grids; at the H200's full grids those loops already run at 91-94% of the pure-stream slope
  (probe_wqtl / mq13), so the remaining m=32 gap is start + tail, not this ceiling. Rule: any new TMA stream should move
  >= 12 KB per copy (or several copies per slot), and count x copies against the same ~8.
- **probe_tl128 H200 (ab00e834, 1.5905 check; globaltimer ticks 0.256 us; us from the first CTA start, median / max over
  CTAs)**: og o m=128: kb0 1.28 / 1.79, kb15 5.38, loop end 5.63 / 5.89, end 6.14 / 6.40 (0.27 us per k-block = 24 KB
  per CTA, ~89 GB/s per SM; W ~3.8 TB/s). og o m=256: kb0 1.28, kb15 6.66, loop end 7.17, end 7.94 / 8.19: **0.36 us per
  k-block = the smem model (625 clk at 1.75 GHz)** -> og o m=256 is shared-memory bound; MW = 2: 0.41 per k-block, end
  8.96 / 9.22 (as the exp49 tuner said). Router m=128 rtz (..,129): kb0 1.54 / 2.05, loop end 3.58 / 3.84, **epoch 4.10 =
  0.5 us after the loop end** (the zc CTA's zero + fence + release waits behind its own copy stream), rdy 4.10 / 4.35,
  end 4.61 / 4.86: ~0.5 us of epoch wait + ~0.5 us of reds. Router m=256 rtzy (641): copies issued 0.77, **kb0 2.05 /
  2.56** (7 stages requested at once, DRAM interleaves them), 0.4 us per k-block, loop end 5.12 / 5.63, zeroing CTAs'
  epoch 4.35 (in time), rdy 5.38, end 6.14 / 6.40. Known costs (Oct 29 router4 notes; zeroing-CTA / staged-issue fixes
  tied or lost on the H200); nothing new to exploit cheaply.
- **og CH2 (exp50, scratch/runs34/mk_ogch2.py: og::kern_ch2 = 2 k-blocks per stage, one 16 KB packed-W bulk copy + one 3D
  x copy (x viewed [KB][m][64], box rows ceil8(m), tile kk at + kk * xbytes); abl bit 16384)**: exact (isolation: probe
  rows 0 diff for o m=128 STG 4 / 3 and o m=256 STG 2). H100 percta (graph - trivial, cold; 32 / 64 / 128 CTAs via N =
  2048 / 4096 / 8192): o m=128 base og (8 stages) 4.10 / 4.51 / 6.56 | CH2 STG 4 3.90 / 4.83 / 6.46 | CH2 STG 3 4.96 /
  6.08 / 7.97; o m=256 base 6.91 / 6.85 / 8.10 | CH2 STG 2 8.90 / 10.91 / 13.38. Mixed on the H100 (the per-CTA regime
  gains 5% at 32 CTAs, loses 7% at 64); keep only ('og', 128, 1, 1, 4, 1, 16384) as an H200 twin for o m=128.
- **exp49_s scored 634848e2 = 1.5841** (d1 1.768 d16 1.637 d32 1.519 v1 2.133 v16 1.334 v32 1.263); board best unchanged.
- **Nov 4 builds for the 16:00 window**: sub_v164.py = v160 + og CH2 STG 4 twin for o m=128 (validated: 9/9, candcheck o 0,
  nearcheck o m=24/129/200/255 0, seed 99 0, new kernels STACK 0); sub_v165.py = v164 + o m=32 OCC X3 twins
  ('mq', 4, 1, 4, 2, 4, 1, 132352 / 66816) (isolation exact; H100 percta 32-256 CTAs: X3 within +-0.1 us of the OCC bases
  -> H200 question only; TMA copy-count rationale).
- **v154_s scored f824a858 = 1.5846** (d32 x1.549; v32 1.195 on that node). Board best unchanged.
- **rtzy TL (scratch/runs34/mk_rtzyt.py, OPT bit 4096)**: router stages loaded by TMA (helper warp 1 lane 0: per stage one
  2D x copy (box 64 k x 128 tokens, rows >= m zero-filled) + one 4D copy of the RW m64 W tiles from router_pkz [8][128 kb]
  [64][64], both 128B-swizzled = the cp.async layout); consumers release by empty-barrier arrivals. Exact (one_router2.py:
  m 256 / 249 / 200 / 129 and 128 / 121 / 65; FP32 rel err 2.5e-6). NOTE: running one rtz / rtzy config at token counts
  with a different token-tile count (m <= 128 vs > 128) on the same tick / ready counters desynchronizes the epoch
  protocol and traps (unspecified launch failure) - production never does (one config per bucket, own counters), but
  isolation tests must keep m on one side of 128 (one_router.py's m // 2 did not). H100 A/B (cold graph, tuner us):
  m=128 rtz 129 10.56-10.59 vs TL (1,8,8,1,3,1,0,4737) 10.43-10.46 (-0.13); m=256 rtzy 641 12.42-12.58 vs TL 7 stages
  12.58-12.83 / 6 stages 12.54-12.83 (+0.2; H100 router is DRAM-bound). H200 twins in sub_v166 (= v164 + TL, validated
  9/9, candcheck o + router 0, nearcheck 0, seed 99 0) and sub_v167 (= v165 + TL).
- **dg CH2 (scratch/runs34/mk_dgch2.py -> sub_v168.py; 3D x / W maps, 2 k-blocks per stage, RS A fragments of both
  k-blocks in distinct registers)**: STG 2 exact, **STG 3 WRONG (rel err 1.75e-2, probe rows exact)** -> likely the RS
  A-register WAR across stages (next stage's ldmatrix overwrites registers the previous stage's async wgmma may still
  read; wait<1> only retires the group before). Timing-dependent = unsafe for the judge: dropped (v168 not to be used).
  If revisited: double-buffer the A fragments by stage parity (manual 2-stage unroll) or wait<0> per stage.
- **v155_s scored eca47a28 = 1.5817**.
- **Judge-evidence prune (scratch/runs34/judge_prune.py; ~140 judged runs)**: drop candidates picked >= 10 times whose mean
  judge ratio is >= 1.5% below the shape's best route (picked >= 8 times), never the incumbent, keep >= 2 per shape, keep
  ol / cublas / lt fallbacks. Current-CANDS drops include qkv m=16 rd 8438883 (-1.8% x46) / 274886345827 (-1.8% x15), qkv
  m=1 4503599635759717 (-3.4% x12), pooler m=16 8388721 (-1.8% x54), unpooler m=8 2305843284104183909 (-2.5% x11) /
  274890489957 (-1.5% x38), unpooler m=16 mq (2,2,6,2,6,1,256) (-2.1% x39), router m=32 rqzc (-7.8% x96), router m=256
  rtz (..,128) (-2% x12), qkv m=128 dg 107 (-1.5% x40; a 15.06 us judge mis-pick on Nov 3). Applied to sub_v164-v167
  (13-14 candidates each; 9/9 re-tested).
- **dg CH2 race found and fixed, then closed on speed**: exp53 (wait<0> per CH2 stage) made STG 3 exact -> the race was the
  RS A fragments (next stage's ldmatrix overwrote registers the pending 8-wgmma group still read). sub_v169 fixes it by
  double-buffering the fragments by stage parity (two-stage unrolled loop): CH2 STG 3 / 2 exact and deterministic over
  200 paired calls (scratch/runs34/stress_dg.py); production dg 1107 / 11107 / 21107 / 107 also exact + deterministic over
  200 paired calls (their 4-wgmma groups do not trip it). But H100 percta (32 / 64 / 116 CTAs): 1107 11.07 / 11.74 / 16.38
  vs CH2 STG 3 14.40 / 15.62 / 17.98, STG 2 25.4 / 25.7 / 27.5 -> fewer, bigger stages starve the pipeline. dg CH2 closed
  (v169 validated but not to be scored). Lesson: copy count is only one of several per-CTA limits; stage granularity rules.
- **v157_s scored d0c5f015 = 1.5890** (v153 + margin 0.2).
- **v159_s scored e9fb4d91 = 1.5947** (v153 - 41 never-picked candidates; best of the Nov 3 night batch so far).
- **v156_s scored 9ac95d0a = 1.5734** (slow node; o m=256 tuner picked the re-added lt (66,21,..,4,..) 12.16 vs og 12.29 in prepare, judge 9.24 vs og's usual ~8.8: a tuner / judge disagreement, as the route evidence said (lt 1.050 x76 vs og 1.055-1.068)). Removed the o m=256 and unpooler m=256 lt alternatives from sub_v164-v167 / v170 / v171.
- **v158_s scored 0b283114 = 1.5868** (v152 + og STG 9 twin at o m=128).
- **v160_s scored 24712ce6 = 1.5887** (v159 + lt / og STG 9 alternatives).
- **v161_s scored 1414d6fe = 1.5721** (v159 + margin 0.05).
- **Tuner vs judge (v161 = v159 + TUNE_MARGIN 0.05, 1.5721)**: every shape where the low margin let the in-prepare tuner
  override v159's incumbent got SLOWER on the judge: unpooler m=16 13.28 -> 14.33, unpooler m=1 3.21 -> 3.82, pooler m=1
  13.12 -> 13.44, router m=16 rrt 4.37 -> rts 4.67, qkv m=8 8.57 -> 8.86, unpooler m=128 17.80 -> 18.01. The in-prepare
  tuner has systematic biases vs the judge; judge-proven incumbents should rule. **scratch/runs34/judge_incumbents.py**:
  per shape the route with the best mean judge ratio (>= 4 picks) among CANDS; sub_v172 (= v167) and sub_v173 (= v164)
  get those incumbents (7 changes: o m=16, o m=256 og 4096, pooler m=8 / 16, pooler m=128 lt 1, qkv m=8, unpooler m=1
  (1,2,32,1) = v159's 3.21 us) and TUNE_MARGIN 0.3. 9/9.
- **Tuner - judge offset per kernel family (~110 H200 runs; tuner us of the pick minus its judge us)**: custom kernels
  3.58-3.80 (sd 0.2-0.3 per run) on every shape -> the in-prepare ranking of our own kernels is unbiased but noisy
  (+-0.25 us), so overriding a judge-proven incumbent on a 0.05-0.1 us in-prepare edge mostly picks noise (v161).
  cuBLASLt differs by shape: pooler m=128 3.37, o m=256 3.41, pooler m=256 3.29, unpooler m=256 4.25 -> lt looks ~0.3 us
  better in prepare than on the judge at pooler m=128 / o m=256 (the o m=256 lt mis-picks). => judge-best incumbents +
  TUNE_MARGIN 0.3 (sub_v172 / v173) is the right policy; keep cuBLAS-vs-custom ties on the incumbent.
- **v162_s scored 13043f5a = 1.5956** (v160 + margin 0.2; best of the night). Night batch complete: exp49_s 1.5841,
  v154_s 1.5846 (margin 0.05), v155_s 1.5817 (0.2), v156_s 1.5734, v157_s 1.5890 (0.2), v158_s 1.5868, v159_s 1.5947
  (pruned), v160_s 1.5887 (pruned), v161_s 1.5721 (pruned, 0.05), v162_s 1.5956 (pruned, 0.2). Pruned builds mean 1.588,
  unpruned 1.583; margin 0.05 worst. Board best still exp38s 1.6056 (#29).
- **Incumbent hedging**: H100 paired A/B (scratch/runs34/slice_ab2.py) has the unpooler slice cluster pick (1,2,8,4)
  ~0.1 us ahead of the cluster-free (1,2,32,1) at m=1 and m=8 (the H200 judge evidence for (1,2,32,1) at m=1 is 4 picks,
  +0.8%: noise-level). sub_v172 keeps all 7 judge-best incumbent changes (>= 4 picks); sub_v173 (= v164) only the 3 with
  >= 8 picks (o m=16 rd ...411233 +0.8% x11, pooler m=16 ...538865 +0.9% x18, qkv m=8 ...785329 +1.4% x10;
  scratch/runs34/judge_incumbents8.py), both TUNE_MARGIN 0.3, 9/9.
- og CH2 repeat (H100 percta x2 more): 32 CTAs base 3.97 / 4.06 vs CH2 3.87 / 3.90; 64 CTAs 4.48 / 4.45 vs 4.83 / 4.80
  (CH2 consistently +0.35); 128 CTAs 6.88 / 6.56 vs 6.59 / 6.53. Mixed by regime (real, not noise) -> H200 decides.
- **Nearby-shape exactness of the new H200 twins** (final review reruns nearby shapes): og CH2 at o m=65 / 77 / 100 / 127 /
  128 (scratch/runs34/near_ogch2.py, 3 reps each), o m=32 OCC X3 twins at m=17 / 24 / 31 / 32 (near_mqx3.py), rtzy TL at
  router m=129 / 200 / 249 / 256 and 65 / 121 / 128 (one_router2.py): all exact (probe rows 0 diff). Full candcheck of
  sub_v172 / v173 on two weight seeds: bad 0.

## Session 40 (Nov 4 2026, from 07:10 UTC): paced TL router twins
- **User (07:20)**: all 20 scored + 40 checks may be used any time before the 00:00 reset; spread them so experiments
  keep going. The 16:00 launcher was killed; batches go out by hand.
- Scored 07:21-07:41: v172_s 7d738039 (v167 twins + 7 judge-best incumbents, margin 0.3), v175_s d2b1f4f1 (selection only),
  v176_s 65c15af9 (v175 + judge top-3 routes per shape, scratch/runs34/judge_topk.py; 9/9), v173_s 4a7a2bb9.
- New tool scratch/runs34/tuner_db.py <layer> <m>: every H200 tuner line ever logged (130+ runs), per-candidate median
  delta to the line's best. m=256 pooler / unpooler / qkv have only ever had their lt pins measured (probe25 swept lt).
- Re-derived and left closed (all already measured): qkv balance (qb3 lost +0.26 / +0.67), F11 (+F11D / F11R / F11S),
  m=128 retiling (smem + DSMEM + 30-clusters-of-4 co-residency), qkv m=256 (cuBLAS 72x64 ingest-bound; any bigger tile
  needs split-K partials of ~14 MB), stagger of og / dg / router OPT 1024 (tie or lose on the H200).
- **exp54 = v172 + paced TL router twins (scratch/runs34/mk_rtzyp.py, OPT 8192 / 16384 / 24576 = P 2 / 3 / 4)**: the TL
  helper issues stage j < NS only after stage j - P landed (keeps P stages per CTA in flight instead of the whole ring).
  Premise: router m=256 rtzy requests 7 x 32 KB per CTA at once (10.5 MB unique DRAM bytes) and its first k-block lands
  at 2.05 us while the loop is smem-bound (0.4 us / k-block, DRAM 12.4 MB ~2.75 us); one stage-round is ~1.5 MB unique, so
  P = 2-3 rounds in flight still saturate DRAM. Risk: the og / dg / router staggers that delay later stages lost. Twins:
  m=256 (2,8,7,2,3,1,0, 12929 / 21121 / 29313), m=128 (1,8,8,1,3,1,0, 21121 / 29313). Isolation exact (err 2.5e-6 at
  m 256 / 249 / 200 / 129 and 128 / 121 / 65), REG 122-128, STACK 0.
- probe_tl54 (scratch/runs34/mk_probe_tl54.py; CHECK only): exp54 + [diag] timelines for every router m=128 / 256 and og
  o m=128 / 256 candidate (start / issued / kb0 / kb3 / kb7 / loop end / epoch / end), to test the paced premise directly.
- **Help for muse_decode_layer**: their layer runs our rd only for qkv at T <= 16 with v120-era codes (229 base + VE
  (+LEAN)). Same-run H200 tuner deltas: base 613 (NE) is -0.18 us at m=1, base 741 -0.19 at m=8; 741+VE+LEAN
  (9007199263130341) judge 9.05 vs 9.55 us for their 8388837 at m=8. They adopted the code-word-only switch (v489: T=1
  613+VE+LEAN, T 2-8 741+VE+LEAN; in-layer A/B ab311 queued). UN2 patch for their rd copy:
  scratch/runs34/dl_rd_un2_patch.py (+494 B, compile-checked under a private module name, REG 64 / STACK 0); they hold
  it until ab311 lands. Tool: scratch/runs34/route_judge_shape.py <layer> <m>.
- Scored builds v172 / v175 / v176 / v173 / exp54 / v177 (= judge top-3 routes + every twin, 87 candidates) / v178 (=
  v177 with the twins forced as incumbents for direct judge evidence: router m=128/256 paced TL P 3, o m=128 og CH2, o
  m=32 X3 OCC; nearcheck router m 33 / 48 / 64 / 100 / 129 / 200 / 256 and o m 17 / 24 / 31 / 40 / 64 / 100 / 128 PASS),
  CHECK probe_tl54. H100 timelines (scratch/runs34/rtzy_prologue.py, random pack): rtzy work CTAs reach "issued" ~0.5 us
  after rtz's with or without zeroing CTAs (cause not found); on the H100 (DRAM-bound) rtz ends first, paced P 3 ends
  0.25 us before plain TL (its zeroing CTAs publish the epoch earlier, 4.35 vs 5.63 us); H200 decides.
- **v172_s scored 7d738039 = 1.5862** (loads m1 1.779 m8 2.183 m16 1.628 m32 1.523 m128 1.317 m256 1.256; slow node for
  router m=8-32 / qkv with unchanged picks). H200 tuner on the new twins: o m=32 X3 (MINB2+X3 66816) 9.44 vs incumbent
  131328 9.50-9.54 (-0.06..-0.1, below margin); o m=128 og CH2 ties og (10.43 vs 10.37-10.40); router m=256 TL STG 6
  (2,8,6,..,4737) 11.39-11.42 vs 641 11.46-11.49 (tie), TL STG 7 tie; **router m=128 TL (4737) +0.3 us WORSE** than rtz 129.
- **Tuner flaw found (v172 unpooler m=1)**: the incumbent margin rule only fired if the incumbent survived round 1's top
  5; the judge-best incumbent (rd (1,2,32,1,274890489957), judge 3.57 us n=4)th by 0.1 us of round-1 noise and the pick
  became (1,2,32,1,2319354082986295397) (judge 3.81 us). Fix scratch/runs34/mk_tunefix.py: round 2 = top 5 + incumbent,
  round 3 = round-2 top 3 + incumbent. sub_v179 = v177 + fix.
- **rtzy prologue (H100 clock64, scratch/runs34/mk_rtzy_pdiag.py, LOCAL only)**: thread 0's barrier init ends at ~480-620
  clk after CTA entry, __syncthreads ~70 clk later, SPLIT configs' setmaxnreg.inc ~400-500 clk more for the consumers
  (TL issue is in a helper warp, after the barrier). og / dg / wq / wqx issue their first ring BEFORE the CTA barrier;
  mq and the routers (rts / rtz / rtzy) do not. -> exp55 = v177 + **mq EARLY** (ABL 262144, scratch/runs34/mk_mqearly.py:
  thread 0 inits the barriers and issues the first ring + escape records before __syncthreads) twins: pooler m=32
  262400, o m=32 393472 / 394496 (X3).
- **mq EARLY H100 A/B (scratch/runs33/pairtest.py, judge-style, 5 rounds)**: o m=32 base A3 131328 1.256 (tuner 5.15) vs
  EARLY 393472 **1.297 / 1.302** (two runs; tuner 5.06), X3 132352 1.274, X3 EARLY 394496 1.277-1.287; pooler m=32 base
  1.507 (tuner 17.28) vs EARLY 262400 1.509 (17.14). Exact (iso pooler / o m 17 / 24 / 32, probe rows 0), REG 125-126,
  STACK 0. **sub_v180 = exp55 + tuner fix with the EARLY twins forced as o / pooler m=32 incumbents** (9/9, nearcheck o /
  pooler m 17 / 24 / 31 / 32 PASS): scored a76d8405.
- rd has no CTA barrier before its first W loads (per-warp LDG at the loop start): no early-issue lever there.
- exp56 = v180 + rtzy TLE (OPT 32768, scratch/runs34/mk_rtzye.py): thread 0 issues the no-wait TL stages right after the
  barrier init; twins m=256 (2,8,7,..,37505 / 53889 = TL / paced P3 + TLE), (2,8,6,..,37505), m=128 (1,8,8,..,37505 /
  53889). Isolation + H100 timelines: scratch/runs34/iso_exp56.sh.
- **v175_s scored d2b1f4f1 = 1.5723** (selection only): slow node for small-m shapes with unchanged picks (o m=1 r 1.414
  vs 1.502 in v162, router m=1/8, pooler m=32 1.450 vs 1.501) -> single-run noise (~+-1%) dominates selection effects.
- **exp56 TLE (rtzy early TL issue) H100 timelines (scratch/runs34/rtzy_tle_tl.py)**: m=256 base 641 end 6.66 | TL 4737
  6.91 | TLE 37505 6.66 (kb0 2.05 vs 2.30) | paced P3 21121 6.91 | **paced P3 + TLE 53889 6.40** ; m=128 rtz 129 5.63 | TL
  4737 5.38 | **TLE 37505 5.12** | P3 + TLE 53889 5.12. Exact (iso m 256 / 249 / 200 / 129, 128 / 121 / 65). H100 is not
  predictive for TL at m=128 (H200 tuner had TL +0.3 vs rtz), so -> **sub_v181 = exp56 with router incumbents forced to
  53889 (m=256) / 37505 (m=128)** for direct judge evidence (fixed tuner reverts if they are >= 0.3 us worse).
- **v176_s scored 65c15af9 = 1.5919** (v175 + judge top-3 routes). Decode layer: dg RS patch for their PX copy
  (scratch/runs34/dl_dg_rs_patch.py, +1810 B; RS = code + 1000, judge 14.41 vs 14.68 us at qkv m=128; on a private-name
  copy: compiles, 1107 bit-identical to 107 at m=128 / 100 / 65, deterministic 50/50). wqx ABL 4096 = XPF in both copies
  (the "UB = 2" doc line in our wqx header is stale); XPF ties in our H200 tuner -> not recommended.
- **v173_s scored 4a7a2bb9 = 1.5961** (v164 + og CH2 twin + 3 well-supported judge-best incumbents, margin 0.3).
- **rts EARLY (exp57, scratch/runs34/mk_rtsearly.py: cp.async at entry, per-stage wait_group + fence.proxy.async + named
  barrier, no data mbarriers) LOSES on the H100**: router m=32 judge-style 3.364 vs base rts 3.662 (tuner 4.26 vs 3.76),
  m=16 3.787 vs rrt 4.377. Early issue helps the TMA-fed kernels (mq EARLY, rtzy TLE) but the cp.async/wait_group variant
  serializes; closed (exact though: iso m 32 / 25 / 17, 16 / 12 / 9).
- Router m=8 judge ratio over 114 runs is unimodal (6.0-7.0, center 6.5) and every node reports the same H200 cluster
  occupancy ("[occ]" 384 thr / 200 KB: 1:132 2:66 3:39 4:30 ... 8:15 ... 16:7): no node-dependent cluster-placement cliff.
- Re-read (rdab, Nov 1): rd's LDG pattern is ~0.35 us behind a pure TMA stream; decode + mma + x + escapes add 0.4-0.9;
  the by-elimination lever for the top teams' edge stays a ~11-bit format with near-free exceptions (open; F11 / VL failed).
- **H100: rd small-m picks already stream at the pure-TMA rate** (cold L2, event span, scratch/runs34/rd_vs_stream.py vs
  scratch/runs34/stream50.py): pooler m=1 rd 20.29 us for 50.3 MB vs a 132-CTA TMA ring (24-48 KB copies) 20.2-20.9 us for
  51.9 MB (19.6-20.3 scaled); pooler m=8 / unpooler m=16 20.61. A TMA-fed rd (CTA-level 24 KB step ring) can only be judged
  on the H200 (rdab gap 0.35 us); parked (coupled warps, blind bet).
- TMA-fed rd dropped for good: rd's CP (smem ring) path excludes NE (no in-loop escape patching needs CP == 0), so a
  smem-fed variant would lose NE / LEAN / TL2 and pay the in-loop escape patch back. Router m=1 z1k loads at entry (no
  barrier); router m=8 zck uses a relaxed cluster arrive only. o m=32: ol / mq / rd / wq / rx / NRG 2 all within 0.2 us.
- **exp54_s scored e6ec9970 = 1.5798** (m256 1.203 low = node). Same-run H200 tuner: router m=256 paced P3 21121 11.55-11.6 /
  P4 29313 11.6 vs 641 11.49-11.6 (tie), P2 12929 12.0, TL STG6 11.7 -> **pacing does not help on the H200**; router m=128 every
  rtzy TL variant (4737 / P3 / P4) 9.95-10.3 vs rtz 129 9.57-9.7 (+0.3..0.6) -> TMA router line closed on the H200 (the
  H100 timelines misled). o m=32: X3 MINB2 66816 9.50 vs incumbent 131328 9.63 (picked through the old tuner flaw: the
  incumbent missed round 3); o m=128 og CH2 10.30-10.34 vs 10.37-10.40 (tie).
- **v177_s scored c498bfbb = 1.5890** (judge top-3 + every twin): router m=256 picked paced P3 21121 (judge 8.06 = 641's
  usual 7.87-8.09; picked through the old tuner flaw, incumbent 4th in round 2); router m=128 TL variants +0.2-0.4 vs rtz.
  Today: v172 1.5862, v175 1.5723, v176 1.5919, v173 1.5961, exp54 1.5798, v177 1.5890 -> mean 1.586, sd 0.008.
- **True level of the incumbent configuration (all judged runs, mean judge ratio of each shape's incumbent route x
  median SGLang time)**: loads m1 1.767 m8 2.188 m16 1.643 m32 1.531 m128 1.321 m256 1.241 -> **1.587** (= today's run
  mean 1.586, sd 0.008). exp38s's 1.6056 was a ~2.5 sd draw; final reruns of any of our builds should land ~1.585-1.59.
- probe_tl54 check b41ca556: judge infra_error (refunded, not our code). Not resubmitted (router TMA line already closed
  by exp54 / v177 tuner data).
- v178_s fc87f556: judge infra_error (refunded). 09:31 the judge fleet dropped to 40 kernel GPUs (from 152), backlog 1231:
  submit the final configuration early; v178 (forced twins, now mostly answered by exp54 / v177) not resubmitted.
- **Session 40 summary (Nov 4 07:10-09:40 UTC)**: scored v172 1.5862, v175 1.5723, v176 1.5919, v173 1.5961, exp54 1.5798,
  v177 1.5890 (mean 1.586 = the all-runs true-level estimate 1.587); v178 + probe_tl54 infra_error (refunded); queued
  v180 (mq EARLY forced + tuner fix), v181 (+ router TLE forced), v182 (= final config: v181 kernels, router incumbents
  rtz 129 / rtzy 641, router TMA twins dropped, mq EARLY forced, tuner fix). Real changes today: tuner fix (incumbent
  always in the final rounds), mq EARLY (H100 o m=32 +3% judge-style), decode-layer qkv code words. Closed: router TMA /
  paced / TLE (H200), rts EARLY (cp.async), og CH2 (tie), X3 OCC (tie / -0.1), TMA-fed rd, qkv balance, F11, m=128 / 256.
  Next: on v180's verdict keep or revert the mq EARLY incumbents (fallback for o m=32: X3 MINB2 66816, two H200 tuner wins of
  ~0.1 us); judge infra is degraded (40 GPUs) -> few, high-value submissions.
- **v180_s scored a76d8405 = 1.5843; mq EARLY verdict (H200 tuner, same run): pooler m=32 EARLY 262400 20.54-20.6 vs base 256
  18.46-18.5 (+2.1 us!), o m=32 EARLY 393472 9.73-9.8 vs 131328 9.70-9.76 (tie)** -> the H100 A/B (o +3%, pooler tie)
  misled; mq EARLY closed (fixed tuner rejected the pooler twin by margin). sub_v183 = v182 with the EARLY twins removed
  and o / pooler m=32 incumbents back to 131328 / 256: the clean final config (judge-best incumbents everywhere, tuner fix,
  og CH2 + X3 OCC challengers).
- **probe_lt (scratch/runs34/mk_ltsweep.py; CHECK)**: v183 + [diag] cuBLASLt sweep (lts_enum all algos x tiles x stages x
  clusters, layouts 0 / 1, + lts_expand of the best: FP32 split-K, swizzle, custom, cluster) for pooler m=128 / 256,
  unpooler m=256, qkv m=256, cold-L2 graph timing, pins re-timed in the same run (sweep ~58 s). H100: every pin is the
  best (qkv m=256 pin 22.62 vs next 24.13; pooler m=128 lt 1 (66,15,1,0,0,0,35,0,2) ties the pin). H200 check queued.
- SUBMITTED v183_s f34f4c58 (clean final config), CHECK probe_lt 2f75acb8, v184_s 102966a7 (= v183 + incumbents o m=32 X3
  MINB2 66816, qkv m=1 LEAN 301741175075766885, pooler m=128 lt 3: each -0.1..-0.2 tuner with judge >= equal).
- Open question (not pursued): why mq EARLY costs the pooler m=32 +2.1 us on the H200 (o m=32 tie). Hypothesis: tighter CTA
  sync at start -> all 128 CTAs request the same x k-block lines together (L2 hot lines); a per-CTA k-rotation would test
  it but needs the escape-record order changed too.
- mq's consumer is mma.sync m16n8k16 (TMA-fed W + x rings, LDS + PRMT decode); its escape records are keyed by the warp's
  loop iteration (rec >> 24 == it), so a per-CTA k-rotation would need mq_records8 re-indexed too: not built.
- v184 broad nearcheck (5 layers x m 2..255, 20 values, normal + outliers): 200/200 PASS.
- **TLB probe (Nov 4 ~11:30, scratch/tlb/chain.py, H100)**: dependent ld.global.cg chains after the harness flush
  (_FLUSH.sum() of 256 MB): L=64 loads in ONE 2 MB page 28.35 us vs 64 DISTINCT pages 28.58 us (slope ~0.367 us per
  dependent DRAM load either way). No first-touch-per-page (TLB) penalty: page layout is not a startup lever. (No-flush
  "warm" spans carry ~5 us of host submission latency: only compare flushed spans.)
- **mq ROT (scratch/runs34/mk_mqrot.py -> exprot.py / exact exprot2.py; ABL 524288: CTA blk starts its slot sequence at
  k-block group rot = (blk nsl / G) rounded to a multiple of NG, host records re-keyed)**: hypothesis "lockstep CTAs
  hot-spot the shared x lines" (from mq EARLY's +2.1 us) REFUTED on the H100 (percta, graph - trivial, cold):
  pooler m=32 N 1024 / 2048 / 4096: base 11.39 / 11.36 / 17.47 vs ROT 13.22 / 13.47 / 18.30; o m=32 N 2048 / 4096 / 8192:
  3.23 / 3.65 / 5.15 vs 3.49 / 4.03 / 5.60. Desynchronizing the CTAs costs +0.3..+1.9 us: the ILV stream layout
  ([slot][CTA] chunks adjacent) wants CTAs in lockstep (DRAM / L2 locality of the concurrent requests). Closed.
  mq EARLY (H100 stamps, N=1024): first data 1.44 vs 1.18 us, producer issue end 14.27 vs 10.11, loop end 14.72 vs 10.72
  (the whole stream runs slower, not just the start); cause still unknown, line closed.
- **probe_lt (CHECK 2f75acb8 = 1.5984) H200 cuBLASLt sweep (1200 configs per shape, sweep 50 s)**: pins are at or within
  ~0.4 us of the sweep best: qkv m=256 pin 21.12 = best (next 23.01); pooler m=256 pin 27.52 = best; unpooler m=256 best
  (66,21,1,0,0,4,35,0,2) 27.46 vs pin 27.90; pooler m=128 best (66,15,1,0,0,4,35,0,2) 23.74 vs pins 24.00 / 24.13.
  Single-shot sweep numbers: differences <= 0.4 us are inside its noise. v184 scored 102966a7 = 1.5833; v183 1.5911.
- The layer's RDX rd launches had no PDL attribute (LAYER_WAIT a no-op). scratch/dlpdl/dl_rd_pdl_patch.py (code bits
  60-62: PDL launch + cp.async.bulk.prefetch.L2 of 2^(v-2) units before LAYER_WAIT): H100 pooler-shape rd behind a 3 us
  PDL predecessor T=1 17.86 (plain) / 17.50 (PDL) / 16.35 (PDL + 2 units) us, T=8 17.89 / 17.60 / 16.54; race check
  PASS. Sent to the layer session for an in-layer H200 A/B (their PRD pooler-on-rd lost by 3 us at d16 for lack of this
  prologue).
- **v185 = v184 + H200 lt-sweep challengers** (pooler m=128 (66,15,1,0,0,4,35,0,2) / (66,15,1,0,0,7,35,0,5), unpooler
  m=256 (66,21,1,0,0,4,35,0,2) / (66,20,1,0,0,4,35,0,2); TUNE_MARGIN 0.3 keeps the incumbents unless >= 0.3 us better):
  9/9, candcheck (pooler, unpooler) 0; SUBMITTED scored ae881988fa2047d8 (13:22 UTC).
- Layer PRD + dl_rd_pdl v3 (the layer session's build_v494, local H100 in-layer): loses at every T (d1 s +4.5%, v1 s
  +4.3%, d16 s +3.2%): rd's 288-strip grid = 2.2 waves on 132 SMs vs wgemmc's balanced 132 CTAs. Closed for the layer.
- Re-confirmed closed (notes lines 152 / 1558): LDG-fed W + RS wgmma (wgmma.fence waits for every in-flight register
  load), so the m=128 "rd-style W in registers" kernel is not a lever.
- **qkv m=32 mq 96-row tiles x cluster-5 K split (120 CTAs; scratch/runs34/exp_mq96.py, percta_mq96.sh, H100 full grid)**:
  wq (32,1,3,16,16) 12.29 us vs mq (4,3,{2,4},2,{6,4},1,256|1280,5) 17.98-19.74 (per CTA 12.8-14.1 vs 23.9 GB/s). Dead.
- **v185 scored ae881988 = 1.5674** (slow node: router m=8 4.24, qkv m=8 9.06, pooler m=128 20.69, unpooler m=128 18.07 vs
  usual 3.77 / 8.76 / 20.05 / 17.73); the lt challengers lost their tuner rounds (incumbents kept by the 0.3 margin).
- **Board entry switch**: judge-evidence level of each build's INCUMBENT config (scratch/runs34/build_level.py): exp38s
  1.5802 vs v182-v185 1.5872-1.5875 (+0.45%: m16 1.631 -> 1.646, m32 1.512 -> 1.532). The exp38s run (b8085aa53baf4cc7,
  1.6056) was a high draw of an older build, so it was withdrawn; v182 (93600cf4eb704403, 1.6052) became the entry.
- **Carveout / dynamic-smem launch cost after the harness flush (scratch/carve2/carve.py, H100, trivial 132-CTA kernel,
  judge-style spans, 4 x 401 reps)**: 0 / 16 / 100 / 200 / 227 KB smem and carveout -1 / 0 / 100 all within -0.13..+0.05
  us of each other (span quantum ~0.032 us): no smem-reconfiguration penalty. Not a lever.
- **v182 nearby-shape speed (scratch/runs34/nearspeed_v182.log, H100, shared GPU)**: small m 1.3-6.2x SGLang; off-bucket
  m in (128, 256) fall back to plain cuBLAS (pins only at their tuned m): flagged ratios 0.85-0.99 there. A/B of the
  fallback calls (scratch/carve2/fallback_ab.py): x @ W.T vs F.linear vs SGLang's _bf16_gemm_dispatch_impl tie within
  noise (qkv m=200 31.3 / 30.0 / 30.3 us; cuBLAS itself is slow at qkv m=160/200 vs 18.3 at m=240) -> the flags are
  contention noise on identical kernels; no nearby-shape slowdown to fix. (Optional robustness idea, not built: pad
  off-bucket m to the bucket and use the bucket's pin, e.g. qkv m=200 -> m=256 pin ~17.4 + pad ~1 us.)
- Re-checked (Nov 4 ~14:10) and still closed: stream-K / split-K qkv m=32 on 132 SMs (fixup microbenchmark +3..+4.7 us,
  notes above), bigger / fewer m=32 TMA copies (mq Q 4 / Q 8 + X3 already instantiated, never beat Q 2 on the H200;
  m32diag: the m=32 picks are W-stream bound, no-x only -0.26 us). Nothing left in the bf16_proj kernel space that fits
  the remaining day.
- **F11 re-costed (Nov 4 ~14:40)**: the H200 F11-NR edge (-1.0 us per pooler shape, escapes left wrong) was measured against
  the Oct 29 12-bit picks; today's 12-bit incumbents are ~0.4 us faster (LEAN / UN2 / TL2 / VEE, all incompatible with
  F11 units), and exact escapes cost >= ~0.6 us (record receive, F11R ablation) even with the correction moved to the
  loop end (u32 records 1.8 MB vs 4.2 MB saved on the pooler). Net <= ~0.1 us: closed for good.
- **exp_nbr (scratch/runs34/mk_nbr.py; CHECK aaafc3f11a324c71, 14:44 UTC)**: v185 + 21 never-H200-measured single-bit
  neighbors (feature switched ON) of the small-m rd incumbents: o m=1 PEEL / UNF / ACC2, o m=8 PEEL / UNF, pooler m=1 / 8
  UNF / UN4 / ACC2 / TPL1, pooler m=16 UNF / UN4, qkv m=1 PEEL / UNF / UN4 / ACC2, unpooler m=1 PEEL / UNF / ACC2, m=8
  UNF / ACC2, m=16 UNF / UN4 / TL2 / UN2 (TPL needs KUC >= TPLN + 3: static_assert). 9/9, candcheck 0, prepare 172 s.
  Purpose: same-run tuner deltas vs the incumbents; adopt any >= 0.15 us winner after a second confirmation.
- **exp_nbr CHECK aaafc3f1 = 1.5831: the 21 untried single-bit neighbors lose or tie** (same-run tuner, rounds 2/3):
  o m=1 PEEL 8.35 = inc 8.35, UNF 8.38, ACC2 8.8; o m=8 UNF 8.32 / PEEL 8.32-8.38 vs inc 8.45-8.48 (-0.13, single run,
  below the 0.15 bar); pooler m=1 UN4 16.48 / UNF 16.8 / TPL1 16.83 / ACC2 18.7 vs inc 16.38; pooler m=8 ACC2 16.64 tie,
  UN4 17.1, TPL1 17.0, UNF 18.2 vs 16.61-16.67; pooler m=16 UN4 17.9 / UNF 18.7 vs 17.18; qkv m=1 PEEL 12.35 tie, ACC2
  12.51, UN4 12.7, UNF 13.1 vs 12.35; unpooler m=1 UNF 7.20-7.23 / PEEL 7.30 / ACC2 7.23-7.30 vs 7.26-7.30 (ties);
  unpooler m=8 ACC2 7.26 vs 7.30 (tie), UNF 7.33; unpooler m=16 TL2 18.6 / UN4 18.8 / UN2 19.3 / UNF 19.7 vs 17.12.
  => the small-m incumbents are a local optimum in feature space. (Older candidates also tie or edge them by <= 0.2 us
  in this run: qkv m=1 292733975821025893 12.19 vs 12.35; pooler m=8 9007474174593253 16.38 vs 16.61, consistent with
  the judge-evidence ties.)
- **Cross-run tuner deltas (scratch/runs34/tune_delta.py over 176 saved H200 runs)**: candidates the in-prepare tuner
  favours over the run's incumbent by >= 0.1 us (qkv m=8 274886296293 -0.22 n=38, pooler m=16 274886295665 -0.11 n=47,
  o m=32 rd MT4 -0.11..-0.13 n=7-9) are NOT better on the judge when picked (route_judge_shape: qkv m=8 incumbent
  13510936379785329 8.86 us n=24 best; pooler m=16 6931048631214538865 13.62 n=30 best): in-prepare vs judge
  disagreement, the 0.3 us incumbent margin is doing its job. Configuration-level search is exhausted. A replicate check
  of exp_nbr was rejected as "duplicate" (identical content): not circumvented.
- Attention session (Nov 4 ~15:00): a PDL successor co-resides with its predecessor only when its smem carveout config
  matches (cores2.py; ncu LaunchStats "Shared Memory Configuration Size"); likely why the layer's PRD + dl_rd_pdl v3 showed
  no prefetch gain (rd PDL launch used the default carveout). Not relevant to bf16_proj's single-kernel graphs.
- H200 tuner history for rd at m=32 (MT 4): +2.1 (n=8).. +6.9 us vs the mq / wq picks: the m=32 regime needs the TMA
  rings; their per-CTA cap (H100 32-CTA probe: W bulk stream flat at ~44 GB/s at any depth; Q 4 / Q 8 copies lose on the
  H200) remains unexplained but every tested lever failed. bf16_proj work stops here unless a new mechanism appears.
- **pooler m=32 64-row cluster-pair K split (x traffic halved; scratch/runs34/exp_mq2s.py, percta_mq2s.sh, H100)**: full grid
  (N 4096, 128 CTAs) base 17.38 us vs (4,2,4,2,8,1,256,2) 18.66 / NS 6 18.50 / P 2 20.03 / X3 18.75; 64-CTA grid 11.46 vs
  11.10-11.55. Loses where it matters on the H100; not sent.
- **Layer TL co-residency map (for the layer session; scratch/layertl/)**: final52 at all 12 shapes: T <= 32 boundaries all
  overlap; v16 / v32 serialize at every dg / og / wqx / nvjet boundary (0.4-0.9 us each) because the ported dg / og /
  wqx kernels have no griddepcontrol and are launched without PDL. Writing the PDL patch (knob MUSE_PXPDL).
- **dl_pxpdl_patch (scratch/pxpdl/; for the layer's final52)**: PDL for the ported dg / og / wqx (runtime px_set_pdl in the
  PX and UK modules, kernel arg / Params.pdl gating every griddepcontrol, og prologue W-then-wait-then-x only when pdl;
  og at T=256 dropped: wgmma_ss<256> ~2.9 KB). sub_pxpdl52.py +1,657 B. 13/13 at knob 0 / 1; race probe v16 s bitwise
  identical, v16 f deviation = the layer's own run-to-run spread (rel ~3e-4, ids identical). Layer session's local TL
  (earlier version): dg's trigger alone moved the v16 attention start to ~6 us. Handed over for their H200 A/B.
- **Layer H200 A/B ab326 (check 09a01af9, 300 reps) of dl_pxpdl (bit 1)**: v16 s 237.1 -> 232.8 us (-4.3), v16 f 372.5 ->
  367.1 (-5.5): v16 load +1.6-1.7%, ~+0.28% on the decode-layer score (the day's biggest single gain; final53 = this patch,
  being scored). Lesson: our kernels ported into a multi-kernel layer must carry PDL wait / trigger + the launch attribute.
- **og at T=256 (bit 2; sub_pxpdl52b.py, +4,364 B)**: wgmma_ss<256> generated in the layer's <128> style; profiler confirms
  og::kern<256,1,1,5> replaces nvjet for the o-proj at v32; outputs BITWISE identical to nvjet (both accumulate K=1024
  sequentially in the same k16 wgmma order, no split-K); 13/13 at knob 0 / 1 / 3. Sent for the layer's v32 H200 A/B.
- Layer qkv T=1 headroom vs our H200 judge evidence: their rd word 613+VE+LEAN lacks UN2 (+0.17 us) and TL2 (+0.25 us;
  their copy's OPT 256 is AB_NODEC, so TL2 would be a real port). ~0.4 us at d1 s/f = ~+0.1% layer: below their 0.5 us
  bar; dl_rd_un2_patch.py (UN2 only, +494 B) remains available.
