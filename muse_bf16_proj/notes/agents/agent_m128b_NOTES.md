# agent_m128b notes (unpooler m=128 compressed GEMM vs cuBLAS)

Goal: unpooler m=128 (W 8192 x 4096, 12-bit D9 units) >= 3 us under lt (H200 t 17.47) -> t <= 14.5 us.
Baseline (prior agent, H200 probe 19bd54fed0424941, t = graph - gfix): wqg 18.21 (best) / 18.72 (B=39136);
ablations x-only 8.96, W-only 14.37, memory-only 14.98, compute-only 17.18 (all incl. ~2.6 us epilogue).
H100 run7 (wqg B=39136): full 20.90, compute-only 17.06; TL compute-only first 1.28, loop end 13.82, end 16.38.

Files: src/wqx_body.cu (copy of src/wqg_body.cu, namespace wqx), scratch/agent_m128b/wqxtest.py.
GPU: docker exec okc bash -lc "cd /work/muse_bf16_proj && flock /work/.gpu.lock timeout N <cmd>"

## Measurements (H100 local unless noted; t = graph replay - trivial graph, cold L2)

### run1 (H100, wqx v1 = 2 consumer WGs x 64 rows, DP=2, decode of j+1 after the commit of j, wait<0> at the top; WS7 XS6 S2)
Exact: probe |diff| max 0, relL2 1.65e-3 (abl 0 / 128 / 512 / 640). t (us), TL = globaltimer (256 ns ticks on H100):
| variant | t | TL first -> loopend (med) |
| full (128)                 | 20.58 | 2.05 -> 17.41 (spread 16.13..19.20) |
| full, source-interleaved decode (0) | 20.54 | ptxas splits the 2nd unrolled step's group (C7519, gsb0 per HGMMA) |
| compute-only (138)         | 15.52 | 0.77 -> 13.57 (loop 12.8) |
| memory-only (133)          | 19.46 | 2.30 -> 16.90 |
| no reduction (144)         | 19.94 | end - loopend ~0.5 |
| NOWAIT pure wgmma (494)    | 12.67 | loop 10.0 (~90-94% of tensor peak) |
| NOWAIT + decode (430)      | 12.90 | loop 10.0-10.2 |
| NOWAIT + LDS (426)         | 12.90 | loop ~9.7-10.2 |
| NOWAIT + escapes (170)     | 13.12 | loop 10.5 |
| wqg B=39136 / compute-only | 20.96 / 16.61 | |
| cuBLAS                     | 24.22 | |
=> decode / LDS / escape patching cost ~0.5 us of loop; the mbarrier handshakes (x/W full polls + empty arrives) cost
   2.3 us (10.5 -> 12.8) even with no data: their smem round trips sit on the per-warpgroup chain.
=> epilogue (full): loopend -> sent 0.5, -> recvd 0.5, -> end 0.77 (TL medians, coarse ticks).

### run2 (H100, loop v2: wait<1> pipeline + early test_wait probes of x full (j+1) / W full (j+2) before the issue)
| variant | t | loop (TL first -> loopend med) |
| full v2 (0)                    | 20.16 | 2.05 -> 17.41 |
| full old loop (1024)           | 20.74 | |
| full v2 without probes (2048)  | 20.51 | |
| compute-only v2 (10)           | 14.75 | 0.77 -> 12.80 = 12.0 |
| compute-only old (1034)        | 15.52 | 12.8 |
| compute-only no probes (2058)  | 15.78 | 12.8 |
| memory-only (5)                | 19.36 | 2.05 -> 16.90 |
| NOWAIT const-A (366)           | 12.16 | ~10.2 (asm-volatile movs: not a lower bound) |
| NOWAIT + decode (302)          | 11.65 | 9.2 |
| NOWAIT + decode + LDS (298)    | 11.39 | 9.2  (= 512 clk / k-block at ~1.78 GHz: ~tensor peak) |
| NOWAIT + escape patch (42)     | 12.80 | 10.5 (patch +1.3: dependent next-record LDS in a divergent loop) |
=> the 2-WG DP=2 loop itself reaches tensor peak; the costs are escape patching (~1.3 us) and barriers (~1.5 us).

### run3-run6 (H100; noise on the shared GPU is +-0.3-0.5 us per line, compare within a run)
- escape stats (scratch/agent_m128b/escstats.py): unpooler base 54, 3299 escapes (9.8e-5), 3.2 per warp (max 12), only
  9.6% of warp-k-blocks have any; pooler 4559 (1.4e-4), qkv 2661. e7 range in the weights 54..61 (aligned window
  [56,63] would raise escapes ~16x: no cheaper decode via an OR-able base).
- clock64 stage sums (WQX_CLK) perturb too much (compute-only 18.8 vs 14.5): not usable for attribution.
- escape records with a same-k-block successor flag (next-record LDS off the chain): no clear gain (patch still ~1 us
  in compute-only; the patch branch constrains ptxas' scheduling of the decode, not its own work).
- run4: UB=2 (2 k-blocks per wgmma group): compute-only 14.69 vs UB=1 14.75 -> no gain. First UB=2 build serialized all
  wgmma (C7514): NVVM carried the accumulators through the back-edge as integer registers (64 mov.b32 %f, %r after the
  fence) because the 2nd step of the unrolled pair was conditional -> loop now has 2 unconditional steps per iteration.
- run5: decode interleaved between the wgmma issues (IL 8192, wait_group 0 after the first wgmma): ptxas injects a
  WARPGROUP.ARRIVE before every HGMMA (C7519) -> compute-only 15.46 (UB1) / 15.33 (UB2) vs 14.21 non-interleaved.
- run6 bisection (compute-only 14.85): no full-barrier waits (arrives kept) 13.95; + no patch 12.67; NOWAIT 11.84;
  NOWAIT + early probes (ignored) 11.84 => probe instructions free, empty arrives ~0.8, full waits ~0.9-1.2, patch ~1.
  The chain is at the tensor limit already in NOWAIT mode (each warp blocks in wgmma issue until its previous wgmma
  starts), so every chain instruction shows up ~1:1.
- best so far: UB=1, non-interleaved, early probes: compute-only 14.2-14.85, full (H100, DRAM-bound) 19.9-20.4.

### H200 probe #1: scratch/agent_m128b/probe_m128b.py (gen_probe.py); local fast run OK (prepare 67 s, all exact).

### H200 probe #1 results (job ee11e5861f6c4b99, t = graph - gfix, judge ~ t + 1.15)
| config | t |
| wqx (6,7) / (7,6) / (8,6) / (9,5) exact | 16.61 / 16.70 / 16.86 / 17.66 |
| wqx (7,6) UB=2 | 17.95 |
| lt pinned / torch.mm | 17.73 / 17.86 |
| diag (7,6): x-only 7.84, W-only 14.02, compute-only 14.78, memory-only 14.98, no reduction 15.62 |
| TL (7,6) full: first 1.54/1.79/2.05, loop end 13.82/14.59/15.62, sent 15.10, recvd 15.62, end 15.36/16.13/16.90 |
| TL compute-only: first 1.02, loop end 12.29/13.06/14.08, end 14.59 |
| TL (9,5): loop end 14.59/15.62/16.90 (fewer x slots hurt) |
| near m=100: wqx 16.35 vs mm 19.30 |
=> -1.1 us vs lt. W path: W-only 14.02 incl. ~1.5 us epilogue vs a pure 50 MB TMA stream 11.2-11.8 (probe47);
   epilogue ~1.5 us (no-reduction saves 1.08); compute-only loop 12.0 us (~70-75% of tensor peak).
H100 epilogue clock breakdown (WQX_ECLK, thread 0, median CTA, clk @1.83 GHz): cluster wait 65, st.async sends 390-650,
receive wait ~800, LDS + adds ~320, bar + BF16 tile ~320, TMA store issue + read wait ~500; total ~2700 (max CTA 4300).

### run7-run11 (H100): epilogue + chunked slots
- direct BF16 stores (DS 65536, 16 st.global.u32 per thread) are slower than tile + TMA store (store stage 1230 vs 813 clk).
- ST (131072): stmatrix.x4.trans BF16 tile in the oldest W slot (after waiting its empty phase) + prefetch.tensormap of
  the output map: tile stage 317 -> 226 clk, no extra bar.sync; exact. Epilogue total ~2650 clk (sends 400-660, receive
  wait ~780, adds ~330, tile ~220, TMA store + read wait ~450): the 32 KB-each-way DSMEM exchange (~0.4 us) and the
  smem-bound reduce (~96 KB of smem traffic) dominate; floor of this design ~0.8-1.0 us.
- CH2 (262144: 2 k-blocks per x / W ring slot, 24 KB W bulk copies, barrier ops once per 2 k-blocks): compute-only
  13.50 (4,3) / 13.79 (3,3) vs 14.88 for CH1 (7,6) (loop 11.0 vs 11.5 us); no patch 12.90 vs 13.73; NOWAIT 11.71 vs
  11.84; exact. H100 full (DRAM-bound): (3,3) 19.42-19.78, (4,3) 20.13-20.32, CH1 (7,6) 20.13.
- warp-uniform escape mask (2 words per warp in the 44-word records): no measurable change.
- escapes and the CTA spread: compute-only loop-end spread is 1.3 us with patching vs 0.25 us without (run6: 11.78/
  12.54/13.06 vs 11.78/11.78/12.03): CTAs with many escapes end late, and a patching warp gates its warpgroup's next
  wgmma (~35% of k-blocks have an escape in at least one of a warpgroup's 4 warps). The patch body was ~60-70
  instructions (16-way predicated select); JT (524288) compiles the switch into a branch tree (~15-20 per event).

### run12-run14 (H100): escape patch variants (all exact) - none beats the predicated 16-way select
- JT as C++ switch (ptxas: branch tree): compute-only 14.34 vs 13.73; JT via brx.idx in one asm block: 13.82 vs 13.73;
  EV (mask shift + warp vote, uniform outer branch): 13.41 vs 13.47; EQ (2-deep record queue, no LDS stall per
  event): 13.76-13.89 vs 13.76. No-patch reference 12.35-12.90.
- SASS (no-patch vs EV build): executed chain between HGMMA groups ~92 vs ~102 instructions per step (+9 for the check);
  the loop is chain-bound (each chain instruction costs ~2-4 clk), so the patch costs ~10 instructions per k-block +
  ~100-150 clk per escape event (~13 events per warpgroup) -> ~1 us. Post-loop (VE) correction would need ~6-15 KB of
  gathered x columns in smem (none left) or would break bitwise exactness (separate FP32 correction buffer).
- ptxas does use the setmaxnreg.inc budget (test: 200 live floats -> R206, no spills, while it reports "168 registers").
- STAG (8388608): W chunk 0 first, rest of the initial ring after it lands. H100 WATCH: x chunk 0 arrives at 4.35 us
  (median) without STAG (its DRAM miss queues behind 12 MB of initial W requests) vs 2.05 with STAG; first k-block
  2.05 vs 2.30 (max 2.30 vs 3.07-3.58).

### probe #2 = scratch/agent_m128b/probe_m128b.py (gen_probe2.py; probe #1 kept as probe_m128b_v1.py)
CH2 (4,3)/(3,3)/(2,4) + ST, STAG, EQ+EV, CH1 (6,7)/(5,8)/(4,9) + ST; diagnostics on CH2 (4,3): compute-only, memory-only,
W-only, x-only, no-reduction (NORECV) incl. (5,3)/(4,4) ring sweeps, compute-only no patch, NOWAIT; CH1 compute-only;
timelines + W / x chunk arrival curves (WATCH). Local fast run: all exact, prepare 38 s.

### run15-run20 (H100): epilogue stores, escape cost root cause, LF, XM
- DSW (per-warp 16 B st.global of the stmatrix tile instead of the TMA store): no gain (full 20.22 vs 19.84).
- per-CTA loop cycles (clock64 around the loop, median / max over CTAs; much less noisy than t): compute-only CH2:
  no patch 18.0k, predicated patch 20.4k (max 21.4k), BRX 20.7k, EV 20.3k, EQ 20.3k, EC (converged vote loop) 20.7k,
  NOWAIT 17.1k (534 clk / k-block = 96% of tensor peak). Patch code present but never firing (records ignored): 18.0k
  -> the whole cost is in escape events, independent of the event code.
- root cause: wgmma.fence (WARPGROUP.ARRIVE) waits for every in-flight register load. The 3 W LDS.128 of k-block j + 2
  were issued at the end of step j (after the patch), right before the next fence, so their latency (and any delay from
  an escape event before them) sat on the chain. LF (134217728): raw units double-buffered, LDS issued right after the
  commit (ptxas hoists it between the HGMMA issues; no injected arrives once there is no branch around it; an LDS placed
  between the fence and the first wgmma is not possible: ptxas sinks the fence to the first HGMMA).
  => compute-only CH2 20.4k -> 18.6k clk (max 21.4k -> 19.7k), t 13.50 -> 12.83; escapes now ~0.6k. RQ (records in a
  4-deep register queue; max 3-4 records per lane on these weights) adds nothing on top. CH1 (6,7): no change (21.7k).
- XM (536870912; 32-token x sub-boxes from 3 issuing warps): exact (m 128 / 100 / 33) but slower on H100: x-only 10.94
  vs 9.12, full 20.86 vs 19.71 (first x chunk 2.3 vs 0.8 us).
- (2,4) with LF is W-starved (25.7): with 2 W chunk slots the early LDS needs a chunk freed only one step before.
probe #2 regenerated (main line CH2 + ST + LF), see gen_probe2.py.
- PR (pipelined receive, 8 per-part barriers per warpgroup): exact, no gain (8 cluster-acquire waits ~= the hidden work).
- LF W-wait placement: waiting for the chunk of k-block j + 2 after the commit (so the first group needs only W chunk 0)
  stops ptxas from hoisting the LDS between the HGMMA issues (compute-only 19.4k clk); final: the two first steps are
  peeled with the late wait, the loop keeps the pre-fence wait -> compute-only 18.2k clk median (max 19.1k), t 12.58.
- WATCH (H100) shows the first x chunk lands ~3.6 us after start when the full W ring is requested at t = 0 (x's DRAM
  miss queues behind the W burst), ~2.0 us with STAG; "first" (TS 1) is taken before the x wait, so it hides this.
probe #2 at 15:00 UTC = gen_probe2.py with kernel src snapshot scratch/agent_m128b/wqx_body_probe2.cu (validated locally).

### Oct 28 late: pooler S = 4 (src/wqx_body.cu after the probe #2 snapshot; probe #2 = wqx_body_probe2.cu)
- S = 4: 128-row tiles x K/4 = 128 CTAs, cluster pairs (ks 0,1), (ks 2,3); CTA (p = ks >> 1, c = ks & 1) owns token
  quarter 2c + p; per warpgroup: 8 KB st.async to the pair partner + 2 x 8 KB to the cross-pair CTAs via global staging;
  call epoch from a per-CTA tick (atomicAdd by producer warp 10 at kernel start); one FP32 sum, one BF16 rounding.
- v1 (st.global + fence.acq_rel + st.release flag + ld.acquire poll): exact (m 128 / 100), but the epilogue costs ~7 us
  (H100 clk: stores + st.async + bar ~3000, fence + flag ~3900, poll ~1800, loads + adds ~2000, store ~480):
  pooler 26.27 vs cuBLAS 25.34 (H100).
- v2 = NCCL-LL style: every 8 B word = FP32 data + call epoch (staging zeroed once; epoch 0 never matches), 16 B
  st.global.cg, the reader re-loads until both epochs of a 16 B pair match: no fences / flags.

### H200 probe #2 (job f98c0f3087134ad9, Oct 29 00:24; results scratch/runs29/probe_m128b.txt), t = graph - gfix
| config | t |
| main CH2+ST+LF (4,3) / (3,3) / STAG | 16.54 / 16.77 / 16.83 |
| CH1+ST (5,8) / (6,7) | 16.86 / 16.96 |
| XM / old CH2+ST no LF | 17.60 / 17.73 |
| lt / mm | 17.50 / 17.92 |
| diag (4,3): x-only 9.02 (XM 10.66), NOWAIT 12.22, compute-only no patch 12.48, compute-only 13.50, W-only 13.92, memory-only 14.85; no reduction (4,3) 15.68, (4,4) 15.30, (5,3) 15.81; CH1 compute-only 15.58 |
| near m=100: 16.19 vs mm 19.01 |
TL main: first 2.05, loop end 14.08/14.59/15.10, sent 15.10, recvd 15.62, end 15.62/16.13/16.64 (epilogue ~1.5 us).
ARR (WATCH): W chunk 0 at 1.79 us, then 745 ns per 24 KB chunk per SM (32 GB/s/SM, ~4.1 TB/s); x chunk 0 at 2.82 us and
x lags W by ~0.8-1 us for the whole loop (x c15 13.31 vs W c15 12.54); loop end 1.3 us after the last x chunk.
STAG: x chunks 0-2 at 1.79-2.05 (no lag), but W chunk 1 only at 3.33 (rest of the W ring issued after chunk 0 lands).
=> -0.96 us vs lt. On the H200 the loop is now memory-paced and x-gated (compute-only 13.50 < memory-only 14.85):
   x's first DRAM misses queue behind the 12 MB initial W burst and the 3-chunk x ring never catches up; (4,4) without
   the receive buffer is 0.38 us faster than (4,3) -> x in-flight matters.
Next: XPF (bit 4096, reusing the dropped UB=2 bit): every CTA b prefetches x token rows b, b + G, .. into L2
(cp.async.bulk.prefetch.L2, 8 KB) before its W burst, so the x tiles hit L2 and track W.
S = 4 LL: with nanosleep backoff the full-speed run hangs (no trap); S = 4 needs all 4 CTAs of a row tile co-resident
(cross-cluster spin), which other projects' kernels on this shared GPU can break; works under compute-sanitizer.
