# agent_m256 notes (m = 256 "verify 32" load: compressed-weight RS-wgmma GEMM, src/wqy_body.cu)

Targets (judge us, v98; SGLang in parentheses): qkv 17.36 (20.10), o 8.94 (9.39), pooler 24.62 (31.62),
unpooler 23.78 (24.19). Judge ~= probe t + 1.15 us. Tensor floors at 1.83 GHz: unpooler / pooler 17.4, qkv 9.8, o 4.5.

Files: src/wqy_body.cu (kernel; v1 saved as scratch/agent_m256/wqy_body_v1.cu), scratch/agent_m256/wqy_host.py
(copies of wqg_starts / wqg_stream / plan_wqx + wqy_ranks / wqy_stream / plan_wqy for per-rank k-block orders),
wqytest.py (local build + exactness + judge-style timing; spec layer:m:WS:XS:S[:ABL[:TAIL]]), ptxcheck.sh, sass.py,
dsmx.py (DSMEM exchange micro-benchmark shaped like the epilogue).
GPU: docker exec okc bash -lc "cd /work/muse_bf16_proj && flock /work/.gpu.lock timeout N <cmd>" (wqytest takes the lock).

## Design (wqy v1/v2)
CTA = 128 W rows (2 consumer warpgroups x 64 rows, m64n256k16, A = decoded 12-bit units from registers, 128 FP32 acc
per thread) x all 256 tokens; producer warpgroup (24 regs) issues W bulk copies (12 KB / k-block) and x TMA (32 KB /
k-block, 128B swizzle). K split S = 2 on cluster pairs; epilogue exchanges the non-owned 128-token half (64 KB per CTA)
by st.async, adds, stmatrix BF16 tile, TMA store. 128 CTAs for unpooler / o (S = 2).
smem budget: x ring XS x 32 KB + W ring WS x 12 KB + 64 KB receive (dedicated) -> (WS, XS) = (5, 3) is the max.

## Measurements (local H100; t = graph replay - trivial graph, cold L2)
- run1 (v1): unpooler (5,3) 25.95 exact (probe rows bitwise, relL2 1.65e-3) vs lt L1 24.48, cuBLAS 26.43;
  AL (receive aliasing the x ring, sends wait for the partner's loop end) 28.22 (worse); compute-only (no x / W data)
  22.62, memory-only (no wgmma) 23.49. o (5,3) 10.40 vs lt 8.26.
  TL full: first 2.05 | loop end 23.04 | sent 24.32 | recvd 24.83 | end 25.86 (median CTA).
- run2: **SM clock over the loop: full 1.71 GHz, compute-only 1.82 GHz** (clock64 / globaltimer, thread 0).
  compute-only loop 34.0k clk for 32 k-blocks = 1063 clk / k-block (96% of the 1024-clk tensor floor);
  full 35.9k clk = 1122 clk / k-block (91%).
  Epilogue (ECLK, thread 0, clk): cluster wait 64 | st.async sends 1544 | receive wait 791 | LDS + adds 539 |
  BF16 tile + bar 288 | TMA store + read wait 782 | total ~4000 (2.3 us). No-reduction epilogue ~1900-2100 clk.
- run3: BK (stage the half in the own x ring + one 32 KB bulk DSMEM copy per warpgroup): WORSE, receive wait ~4000 clk
  (26.37-26.62 vs 25.60). In this kernel DSMEM moves ~43 B/clk per SM (st.async) -> 64 KB costs ~1.4 us.
- run4 (v2 = LF loop from wqx + AT asymmetric tail): LF gives nothing at n256 (26.24-26.56 vs v1 25.6-25.95: the chain
  is hidden behind 1024 clk of tensor work anyway). AT (non-owned half final after the main range, sent at the start
  of an m64n128 tail on the own half; tail k-blocks shared by both ranks): exact, receive wait drops to ~110 clk, but
  d=2 27.14-27.36, d=4 27.90-28.26, d=6 29.15-29.47 (worse): (1) issuing 16 st.async per thread blocks the warp
  ~1.3-1.5 us (sent stamp 1.3-1.5 us after the tail start), (2) a tail k-block (n128) costs ~0.42 us vs 0.6 us for a
  full n256 k-block (chain-bound, ~1.4x per unit of tensor work).
  => the 64 KB exchange is ~1.4-1.5 us of DSMEM time that can only be hidden if the sends do not block compute warps.
- ptxas: reading the n256 accumulators (the send) while an n128 group is in flight serializes all wgmma (C7514):
  the SEND step drains with wait<0>.

## Coordinator inputs
- (Oct 28) L2 egress: TMA from one thread ~7-7.6 TB/s for shared small footprints; LDG ~15-16 TB/s.
- (Oct 29) router4: cluster-attribute launches place consecutive CTAs in one GPC; CTAs sharing lines should sit in
  different GPCs (router m=256 7.20 plain tile-fastest vs 8.61 attr). wqy: all rank-r CTAs read the same x k-block in
  lockstep -> ~8 sharers per GPC. Next: rotate each CTA's K start by its slot in the GPC (ROT) and A/B.
- run5 (Oct 29, H100) ROT / plain launch: x-only (13) loop ~12.3 us (128 MB of x: ~10.4 TB/s) rot1; rot8 + cluster
  launch 11.0 us (better); rot16 worse; **plain launch + rot8 17.1 us** (round-robin placement puts all sharers of
  an x k-block in one GPC: the router4 mechanism confirmed). Plain vs cluster launch at rot1: same (14.30 vs 14.05).
  Full kernel: rot1 26.75, rot8 27.30, rot16 27.81 (worse: first k-block later, more distinct cold x lines at the
  start; on the H100 the full loop is W/HBM-bound, not x-bound). memory-only rot1 23.14 / rot8 23.58.
- dsmx.py (H100, 128 CTAs x 64 KB pair exchange, all at once, 384 threads, 140 / 220 KB smem): EVERY method costs
  ~4000-4500 clk (~2.5 us): st.async 4022, bulk 32 KB per WG 4505, bulk per warp 4644, bulk 64 KB 4517, 16 x 4 KB
  4539, st.shared::cluster 4888; STS-only reference 771. => aggregate SM-to-SM network ~3.3 TB/s (~25 GB/s per SM
  when all exchange). The RESEARCH "DSMEM is fast" micro-benchmark (scratch/dsm/dsmbulk.py) was a reference-
  subtraction artifact. A K-split pair exchange of 8 MB (unpooler) needs ~2.5 us of network time; in wqy the loop
  ends are spread, so it shows as ~1.5 us per CTA.

## Design analysis (Oct 29)
- Per-SM data / smem budgets at full tensor rate (1024 clk per k-block step, both warpgroups):
  * 128-row x 256-token tile (wqy): x 32 KB + W 12 KB per step -> ~75 GB/s/SM ingress; smem = wgmma B reads 64 B/clk
    + x TMA 32 + W TMA 12 + W LDS 12 = 120 B/clk (<128 OK). Needs a K split (unpooler / o S=2, pooler S=4, qkv S=7)
    -> exchange of half the 128 KB FP32 tile per CTA (8 MB for unpooler / o = ~2.5 us of SM-to-SM network).
  * 128-row x 128-token tile, full K (cuBLAS-like, no exchange): n128 per warpgroup -> chain-bound (~720 clk per
    k-block measured in the AT tail vs 512 tensor) and smem 144 B/clk (>128).
  * 64-row x 256-token tile, full K (2 WGs on alternate k-blocks, local reduction): x traffic doubles (2 MB/CTA,
    ~109 GB/s/SM needed vs ~85-90 measured for TMA x) and smem 148 B/clk.
- => at m=256 every decomposition pays either the exchange (~2.5 us network, overlappable only at the cost of a
  chain-bound n128 tail), chain-bound n128 loops, or x ingress / smem bandwidth. Realistic gain vs lt: unpooler ~1 us
  (AT v2: sends spread over the tail steps, tail x chunks packed 2 per slot, received data loaded early), o ~0-0.5,
  pooler (2-level exchange) and qkv (7-way) hard.

## H200 probe #1 (job a705163fe2064ea3; scratch/runs29/probe_m256.txt), t = graph - gfix
- unpooler m=256: lt L1 22.56 / L0 23.04 / mm 23.20 vs wqy 26.14 (rot8 27.07, AT d=2 27.04, STAG 27.10).
  Diagnostics: compute-only 23.33, memory-only 20.16, W-only 15.30, x-only 16.86 (rot8 14.37), no-reduction 24.48,
  compute-only + no-reduction 21.57. TL full: first 1.79 | loop 23.30 | sent 24.58 | recvd 25.09 | end 25.86.
- **H200 SM clock: full 1.645 GHz, compute-only 1.727 GHz** (loop 35.1k clk full / 34.8k compute-only for 32 k-blocks:
  ~1090 clk per k-block = 94% of the 1024-clk floor). At 1.645 GHz the 128-CTA tensor floor for unpooler is 19.9 us:
  lt (22.56) is already ~88% of it -> no room for wqy (exchange + prologue cost more than the loop gains).
- o m=256: lt 7.39 / mm 7.58 vs wqy 10.43. Near m: unpooler m=200 mm 19.55 vs wqy 25.6; o m=129 mm 6.59 vs 10.30.

## Pivot (Oct 29): qkv m=128 / m=256 + o m=256
Targets (H200 t): qkv m=128 dg 12.83 (judge 13.98; SGLang 16.74), floors: compressed W 28.3 MB @ 4.4 TB/s 6.4 us, dense
8.6 us, compute 5.4 us @ 1.65 GHz. qkv m=256 lt 16.2 (judge 17.36), compute floor ~11 us. o m=256 lt 7.39, compute 4.8 us.
- qkv m=128 plan = **wqq** (src/wqq_body.cu): 128-row x NT-token tiles (NT = 128), 18 row tiles x S = 7 K ranks =
  126 CTAs (plain launch, no clusters; 18-19 k-blocks per CTA, odd counts via a peeled step), compressed RS loop (LF),
  global FP32 split-K reduction with distributed token-chunk ownership (n-blocks 3,3,2,2,2,2,2 per rank): PLAIN
  (st.global + fence + per-tile arrival counter + ld.acquire poll) or LL (8 B {data, epoch} words, no fences).
  Requires all 7 CTAs of a row tile co-resident (126 <= 132 SMs, 1 CTA/SM; bounded spin -> __trap).
  Estimate: prologue ~1.8 + loop ~7 (W-stream paced, m128b's 4.05 TB/s) + reduction 1-2 -> 9.8-10.8 vs dg 12.83.
- qkv m=256 with the same kernel (NT = 256): loop ~12.6 us + 2x the reduction volume (~110 KB per CTA each way)
  -> ~17 us vs lt 16.2: not promising unless the reduction overlaps the loop.
- o m=256: overhead-dominated (lt 7.39 vs 4.8 compute); no K-split-free decomposition beats ~7 us with this loop.
- Micro-benchmarks queued: dsmx2.py (DSMEM vs L2 pair exchange, congestion scaling), redx.py (7-way reduction
  protocols PLAIN / LL / per-warp fence on 126 CTAs).

## Reduction cost measurements (Oct 29, H100 local; shared GPU, so +-noise)
- dsmx2.py (DSMEM vs L2 pair exchange, 64 KB per CTA): DSMEM st.async ~4100-4400 clk whether 128, 64, 32 or 16 CTAs
  exchange -> a PER-SM limit (~16 B/clk ~ 26 GB/s per SM), not congestion. L2 path (st.global + fence + release flag +
  acquire poll + ld.global): 9229 clk with 128 CTAs, 5565 with 16 (latency-heavy). Half/half: no better.
- redx.py (qkv m=128 split-K: 126 CTAs = 18 tiles x 7 ranks, 64 KB FP32 partials, distributed token-chunk ownership):
  PLAIN (stores, CTA bar, fence.acq_rel + atom.release counter, acquire poll, batched loads): stores 2082 | sync 3975 |
  loads+adds 1966 = 8051 clk median, max CTA 4.64 us. LL (8 B data+epoch words): 29.6k clk (2x bytes + spin loads).
  Per-warp fences: worse (9.9k). => ~7 MB of split-K partials through L2 costs ~4.6 us at the end (L2 write ~3-4.7 TB/s
  aggregate + fence drain + one read round).
- Consequence: wqq (qkv m=128, 128x128 tiles, S=7) ~ 1.8 prologue + ~7 loop + ~4.6 reduction ~ 13.4 us vs dg 12.83: no.
  dg (dense, 80-row tiles, cluster-4 DSMEM, 40 KB partials, 30 KB sent per CTA) is a good compromise; compressed W needs
  64-row granularity (A = W rows in registers), so 18 x 7 or 36 x 3.7 tiles: either the 7-way reduction or 2x x traffic.
- wqq loop works (no-reduction diagnostic runs); the PLAIN reduction run first crashed (unspecified launch failure,
  run6 with -DWQQ_ECLK) and then could not run for >10 min behind other projects' GPU jobs (debug pending).
- wqq PLAIN reduction validated (wqqdbg.py, qkv m=128, 126 CTAs): relL2 1.58e-3, counters 7 -> 14 per call; the run6
  "unspecified launch failure" was GPU contention on the shared node (the bounded spin trapped), not a logic bug.

## VERDICT (Oct 29, for RESEARCH.md)
- m=256 pooler / unpooler: no win for compressed RS-wgmma. H200 runs at 1.645 GHz under load (1.727 compute-only);
  lt is ~88% of the 128-CTA tensor floor. wqy's compute-only diagnostic (no data at all) is already 23.33 vs lt 22.56.
- Split-K reductions are expensive on Hopper at these sizes: DSMEM ~16 B/clk per SM (per-SM limit, flat from 16 to
  128 exchanging CTAs); an L2 split-K reduction of 64 KB FP32 partials over 126 CTAs costs ~4.6 us (L2 write throughput
  ~3-4.7 TB/s + fence drain + one read round); LL (data+epoch words) 3.7x worse.
- qkv m=128 / m=256: compressed RS needs 64-row W granularity -> 18 x 7 tiles (7-way reduction ~4.6 us at m=128,
  ~2x at m=256) or 36 x 3.7 (x traffic 2x, chain-bound n128): neither beats dg (m=128) / lt (m=256).
- o m=256: no K split needed with 128x128 tiles, but the n128 loop is chain-bound (~570-650 clk / k-block vs 512);
  ~7.3-8 us vs lt 7.39.

## Router m=128 / m=256 (Oct 29): rtzy = rtz + OPT 512 zeroing CTAs / 1024 staged first issue / 2048 bulk-reduce
- src/rtzy.cu: copy of src/rtz.cu (agent_router4), namespace rtzy, macros RTZY_LIST / RTZYL (no clash with rtz.cu).
  OPT 512: 4 dedicated zeroing CTAs (blockIdx 0..3, idle SMs): zero the output columns [64 z, +64) and publish by a
  release-INCREMENT of each covered tile's ready counter (no tick atomic on the publish path, one fence); work CTAs
  never zero, helper warp 0 polls ready >= tick epoch. OPT 1024: loaders issue stage 0, __nanosleep(300), then the
  rest. OPT 2048: per-row cp.reduce.async.bulk .add.f32 epilogue (H100: SLOWER, m=128 5.79 vs 5.41, m=256 8.13 vs
  7.42; do not ship). Harness: test_rtzy.py (common_r.py = copy of agent_router4/common4.py).
- H200 probe a117ee4361c14fec (scratch/runs29/probe_r.txt; t): m=128 rtz 129 / 128 4.32 / 4.35 beat 640 4.51, 1152
  4.64, 641 4.67, 1664 4.70 (zeroing CTAs publish at 1.79-2.05 but the kernel is slower: the 4 extra CTAs' stores /
  the late issue cost more than the epoch saves). m=256 (2,8,7,2,3,1,0,641) 6.18 and (2,8,6,2,3,1,0,1152) 6.18 vs
  rtz (2,8,6,..,128) 6.34 / (2,8,7,..,129) 6.40 -> -0.2 us. Near m=200: 641 5.95 vs 129 6.34.
- make_rtzy.py snapshots src/rtzy.cu into src/rtzys.cu with RTZY_INST, adds @@RTZYS_CU@@ after @@RTZ_CU@@, rtzy_run
  (function list after rtz_run / rts_run), the dispatch, and shares st["router_pkz"] / st["rtw_sync"][ch] with rtz.
  Patterns verified against src/sub101z_tmpl.py and src/sub102s_tmpl.py (each matches once). For an rts base use
  RTZY_BASE= agent_router4/make_rts.py (+ its own env). Every rtzy candidate must be in RTZY_INST.
- kept as a fallback only.
