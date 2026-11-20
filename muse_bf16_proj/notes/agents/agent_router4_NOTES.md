# agent_router4 notes (router m=128 / m=256)

Goal: router GEMM (x BF16 [m, 8192] @ W FP32 [256, 8192]^T as BF16 hi + lo, FP32 out) at m = 128 / 256 much faster
on the H200. Baselines (H200 t = graph - trivial graph; judge ~ t + 1.15): m=128 rtc2(64,8,8,64) ~5.15, m=256 rtw ~7.15.

## Session log
### Micro-benchmarks (H100, scratch/agent_router4/mb.cu, mb.py, mb2.py; 128 CTAs, all loads issued at t=0)
- **TMA ingress is capped at ~50 GB/s per SM** for L2-resident (shared) data, whatever the chunk size (4/16/64 KB) or
  issuer count (1 or 4 threads): warm 128 KB/CTA done at 2.8 us (SH 1/4/8 alike) vs cp.async 16 B / LDG.128 1.28 us
  (SH4/SH8). TMA multicast pairs 1.79 (each SM's TMA issues half). Cold (graph t, us): 128 KB SH4: TMA 2.46-2.59,
  MC 1.76, cp.async 1.50, LDG 1.63; SH8: TMA 2.0-2.2, MC 1.47, cp.async 0.93, LDG 0.86. SH1 (16 MB distinct) all ~5.5
  (H100 DRAM). => rtw / rtc2 / routerwide (all TMA, 384 KB per CTA) are bound by the per-SM TMA rate; use cp.async / LDG.
- red.add tails (128 CTAs, all at once, graph t): 8 KB/CTA (1 MB) 0.06-0.48; 16 KB/CTA (2 MB) v4 0.54-0.64, v2 0.19-0.67;
  32 KB/CTA (4 MB) 1.3-2.2 us (plain stores of 4 MB: 0.77). Keep the K-split partials <= ~2 MB (better 1 MB).
### rtz v1/v2 (RS wgmma, W LDG'd straight into A registers, x by cp.async; saved as rtz_rs.cu): DEAD END
- Exact, but slow: H100 m=128 5.70 (rtc2 6.18, rtws 5.34), m=256 8.35-9.9 (rtws 7.90, rtw 8.45).
- Cause (SASS, tools/sassctl.py decodes control bits): ptxas puts every W LDG on one scoreboard and the
  WARPGROUP.ARRIVE (wgmma.fence) before each k-block waits for that whole scoreboard, i.e. for ALL register loads in
  flight. With every load issued at t = 0 the first wgmma waits for the whole W stream; with an issue window D the
  loop becomes D k-blocks per ~1.3 us round trip. Same thing that sank wr. RS from in-flight LDGs cannot pipeline.
- Ablations m=256 RW=2 (loop end us): compute only 3.07 (2.3 us of wgmma at full rate), x only 3.84, W only 6.66,
  no wgmma 6.66. Compute-only kernel t = 4.67 (0.5 start + 2.3 wgmma + ~1.3 staging/red/end for 32 KB/CTA partials).
- LDG in-flight: 128 threads x 64 loads per CTA is slower than 256 x 32 (per-warp limits); issue of > ~128 KB per SM
  stalls (LSU capacity).
### rtz v3 (SS wgmma, both operands by cp.async; H100)
- m=128 rtz(1,8,8) 5.38 vs rtws 5.57 / rtc2 6.24 (H100 DRAM-bound: memory-only loop end 4.86). m=256 rtz(2,8,6) 9.25
  vs rtws 8.03 / rtw 8.16.
- **SS wgmma is limited by a ~64 B/clk smem->tensor path**: compute-only (no copies) loop, per k-block (8 x m64n128k16
  per 2 WGs): SS 0.37 us vs RS 0.28 us (= tensor peak); 1 WG SS 0.25 us vs RS 0.16 us (peak 0.14). Model: a wgmma
  m64nNk16 needs (A bytes if SS: 2048) + 32 N bytes over that path at ~64 B/clk -> RS runs at peak (B alone = 64 B/clk),
  SS m64n128 at 67%, SS m64n64 (rtws / rtc2 / routerwide) at 50%. Next: RS with A by ldmatrix (LDS path).
- **cp.async has a per-warp in-flight cap** (mb4.py, H100, 128 CTAs, all copies at t=0, SH8): 128 KB per CTA done at
  6.4 us with 1 warp, 3.3 (2), 2.3 (3), 2.05 (4), 1.28 (8), 1.28 (16 warps) warm; cold 6.9 / 3.6 / 2.8 / 2.3 / 1.5 / 1.3.
  192 KB: 16 warps 1.54-1.79. ~20 GB/s per warp; need >= 8 issuing warps per SM. rtz with 3 loader warps (helper WG)
  delivered one k-block per ~1.3 us round trip (m=256 12+ us).
### rtz v4 (OPT bits 3-4: copy issuers; NH helper warpgroups; setmaxnreg split at >= 384 threads)
- setmaxnreg pitfall hit again: consumers may only grow by what the helpers free *within the launch allocation*
  (L = 65536 / NTH rounded down to 8), else setmaxnreg.inc hangs forever (m=256 hang, fixed with a static_assert).
- H100 (other projects' processes present; t us): m=128 rtz(1,8,8,NH2,SS,both issue) 5.54, (1,8,8,2,RS,helpers) 5.57,
  rtws 5.57, rtz(1,8,8,1,SS) 5.73, rtc2 6.11. m=256 best rtz(2,8,6,2,RS,both) 8.83 vs rtws 8.00 / rtw 8.19. On the H100
  both sizes are DRAM-bound (m=256 memory-only loop end ~6.5-7 us = ~1.9 TB/s of 12.6 MB), so it cannot rank them:
  the H200 probe decides.
- **Warm-L2 timings (WARM=1: no flush, GPU kept busy by a sleep kernel) are barely better than cold** (m=128 rtz 5.76,
  m=256 7.62): DRAM is not what limits rtz. Memory-only ablation warm (m=128): x only 3.3, W only 2.5, both 4.1-4.5 us.
- **Cause: copy *issue* is instruction-bound.** mb5.py: the same 128 KB of cp.async in the same address order takes
  1.28 us with a lean loop (~8 instr per LDGSTS) vs 2.56 us with an rtz-like loop (~25 instr per LDGSTS: row / column /
  swizzle / token-bound / 64-bit address math per chunk). rtz issues 96 chunks per thread (m=128): ~3k instructions per
  warp before the first wait. Fix: per-thread constant-stride chunk assignment (NLD multiple of 64 -> each thread
  always gets the same column and swizzle phase), precomputed bases, fully unrolled -> ~1-2 instr per LDGSTS.
- v5 (lean constant-stride copy issue): "issued" 0.5-0.8 us (was 1.8-2.3), but warm memory-only m=256 still ~5.1 us
  loop (x only 2.8, W only 2.8 -> they add: ~64 GB/s per SM for the 256 KB/CTA mix). mb6.py: the 16 KB-row-stride x
  pattern itself is fine (128 KB SH4/8 warm 1.5-1.8 us); per-stage cp.async.mbarrier.arrive.noinc costs ~0.5 us vs one
  commit group (wait_group + plain arrive: same). Local numbers are noisy (other projects share the GPU).
### rtz v6: CL=2 (cluster-pair DSMEM halving the red.add traffic) - exact (m=33..256), but SLOWER on H100
- m=256 (2,8,6,NH2,helpers) CL1 8.22 vs CL2 8.96 (loop end -> rdy 0.5 -> 2.0 us: element-wise st.async of 16 KB per
  CTA + pair skew); m=128 CL1 5.66 vs CL2 5.92. rtws 8.00 / rtw 8.48 / rtc2 6.27 in the same run.
- Exactness of every rtz config: FP64 rel 2.5-2.6e-6, judge check_implementation, bitwise one-hot rows, m = 33, 100,
  128, 200, 256 (partial token tiles via cp.async zero-fill).
- **CORRECTION: the "TMA cap" was a launch artifact.** mb8.py (H100, 128 KB per CTA, warm / cold done us): a kernel
  launched by cudaLaunchKernelEx with a cluster attribute of size 1 ingests shared data ~2x slower than the same kernel
  launched plainly: cp.async SH8 plain 1.28 / 1.54 vs cluster-attr-1 2.30 / 2.56 (cluster 2: 1.54 / 1.79); TMA bulk SH8
  plain 1.54 / 1.79 vs 2.56 / 2.82; SH1 (no sharing) no difference. TMA and cp.async are within ~20% when both are
  launched plainly. (My ing / mix micro-benchmarks used cluster-attr launches.) Likely CTA placement: with a cluster
  attribute consecutive CTAs fill one GPC, so the 8 sharers of a line sit in one GPC (maybe one L2 side); plain
  launches spread them. => placement of data-sharing CTAs matters; rtz v6 launched CL=1 with the attribute too.
- mb7.py: TMA (x-like) + cp.async (W-like) in one CTA do not add bandwidth (A TMA 2.56 + B 1.54 -> 3.58 together);
  TMA multicast pairs help (each SM requests half).
- **CTA order x launch placement is a big lever** (H100 cold t): m=256 rtz(2,8,6,NH2,helpers) tile-fastest + plain
  launch (OPT 129) 7.20 | K-range-fastest + cluster-attr launch (65) 7.97 | tile-fastest + attr (193) 8.61 | K-fastest
  + plain (1) 8.83; rtws 7.68, rtw 8.19 in the same run. m=128: (1,8,8,NH1,consumers) 65: 5.31, 129: 5.54, 1: 5.66;
  rtws 5.38, rtc2 6.05. Hypothesis: CTAs that share lines must sit in different GPCs (plain launches deal consecutive
  CTAs round-robin over GPCs, attribute launches fill a GPC with consecutive CTAs). H200 placement must be probed.
- Epoch protocol: zeroing by the idle consumers of the zeroing CTA (LDR 1) made it worse (m=256 7.81 vs 7.49): their
  __threadfence waits behind the copy traffic for up to 4 us, so the zeroing CTA becomes the straggler. Reverted to
  helper warp 0 (after its issue loop). The epoch still lands ~0.3-0.5 us after the loop end at m=256 (H100).
- **LDR 3 (helpers issue the first NS stages, consumers issue the 2 refills; helper warp 0 then free for the epoch)**:
  m=256 rtz(2,8,6,NH2,LDR3,CL1,RS,tile-fastest plain) **6.82 us vs rtws 7.58 / rtw 8.29** (H100 cold); epoch now lands
  before the loop end (TL: loop 5.38, epoch 5.12, rdy 5.63, end 6.40). STG 7: 7.07. m=128 options all ~5.2-5.3 vs
  rtws 5.34 / rtc2 6.3 (H100 DRAM-bound there: data arrives at ~2.9 TB/s).
- Early zeroing (OPT 256: zeroing CTA's helper warp 0 publishes before its own copies): worse with helper loaders
  (its share of stage 0 goes out a fence later; zeroing CTA kb0 max 2.8 -> 4.9 us).

## Oct 29 (session resumed 00:20 UTC)
- probe_rtz.py (gen_probe.py, 12:47) validated in full mode with run_probe_local.py on a cold build (no ccache):
  prepare 43 s (compile 40 s), all exact, near m pass, kernel_fn router check True, [RZ-END] block 4.3 KB.
  Same-run H100 (t us): m=128 rtz(1,8,8,1,3,1,0,129) 4.96 vs rtc2 5.31 / rtws 5.34; m=256 rtz(2,8,6,2,3,1,0,129)
  6.98 vs rtws 7.74 / rtw 7.78; near m=200 rtz 6.82 vs rtwp 7.49. Log: probe_local_full.log. Reported "probe ready".
- rtz as-is at m=16 / 32 (128-token tiles, zero-filled): H100 4.0-4.6 us vs the small-m kernels ~2.9-4.0 (uncompressed
  8.4 MB W stream; compute-only 2.3 us; epoch late). Not a small-m kernel.
- **A second graph node is expensive** (pdl/pdl.py, H100): zero-kernel + 8 MB-stream kernel 4.35-4.38 us vs the stream
  kernel alone 3.04 (+1.3 us); with programmatic dependent launch (griddepcontrol) 4.35 (8 MB) / 2.08 vs 2.40 (2 MB):
  PDL recovers at most 0.3 us. So output zeroing by a separate node cannot replace the in-kernel epoch protocol or
  the small-m router's cluster reduction (0.57 us).
- CL=2 epilogue diagnosed (ABL 16 stamps): the partner's 16 KB of element-wise st.async (one complete_tx per 16 B)
  takes ~1 us to land (~16 GB/s per SM) plus 0.26 us of cluster wait -> CL=2 is +1.5 us. A bulk smem->DSMEM copy
  (one complete_tx) + an end-of-kernel cluster barrier would be the fix; not pursued (saves at most ~0.3 us of reds).
### Integration (Oct 29)
- make_rtz.py (GEN wrapper, like agent_router3/make_rtx.py): snapshots rtz.cu into **src/rtz.cu** (new file) with
  RTZ_LIST = RTZ_INST, adds @@RTZ_CU@@, rtz_run, the ("rtz", RW, KBC, STG, NH, LDR, CL, ABL, OPT) dispatch in _run and
  the prepare-time packing st["router_pkz"] + st["rtw_sync"][ch]. Every rtz candidate must be in RTZ_INST (OPT bit
  64 is a launch flag, stripped for the instantiation key).
- make_rtz_cands.py <base cands> <out>: adds rtz candidates for router 128 / 256 (placement variants).
- Test build: `cp src/wqxs.cu` aside, then
  `GEN=agent_router4/make_rtz.py RTZ_BASE=make_wqx.py WQX_BASE=make_r8ri.py WQX_SRC=src/wqxs.cu python3
  scratch/make_from_cands.py v101z scratch/agent_router4/v101z_cands.txt` -> sub_v101z.py (= v101 + 6 rtz cands).
  WQX_SRC=src/wqxs.cu keeps the m128b agent's src/wqxs.cu byte-identical (their src/wqx_body.cu changed at 00:39;
  the default make_wqx.py run would have snapshotted it). Validation log: val_v101z.log.
### H200 probe 343e8df89f75485a (Oct 29 00:50; scratch/runs29/probe_rtz.txt) - t = graph - trivial, judge ~ t + 1.15
- m=128: rtz(1,8,8,1,3,1,0,128) 4.48, (..,129) 4.54, (65) 4.77, (1,8,8,1,0,1,0,64) 4.77 | rtc2(64,8,8,64) 4.93, rtws
  5.31 -> -0.45 us. Ablations (A1): memory-only 3.71, x-only mem 2.05, W-only mem 3.10, compute-only 2.85, no-wgmma
  4.32. TL: kb0 1.54, data done 3.33 (0.25 us / k-block = 96 GB/s per SM, DRAM-bound), loop 3.58, **epoch 4.10 (0.5 us
  late: helper warp 0 is a loader and finishes issuing late)**, end 4.61 (reds ~0.5).
- m=256: rtz(2,8,7,2,3,1,0,129) 6.75, (2,8,6,..,128) 6.78, (..,129) 6.82 | rtwp 6.94, rtw 6.98, rtws 7.39 -> -0.2 us.
  Placement: 65 7.17, 193 7.46, 1 7.49 (tile-fastest + plain launch wins on the H200 too). CL=2 8.29.
  Ablations: memory-only 4.42, compute-only 4.70 (!), x-only 2.62, W-only 3.49, no-wgmma 5.34. TL: kb0 2.05, data
  0.37 us / k-block (86 GB/s per SM), loop 5.12, epoch 4.35 (on time), rdy 5.38, end 6.14 (reds 0.76).
- near: m=33 rtz 3.68 vs rtws 4.70 / rtc2 4.83; m=100 4.48 vs 4.90; m=129 6.21 vs rtw 6.46; m=200 6.43 = rtwp 6.43.
- Ingress (H200): cp.async SH8 plain 1.54 vs cluster-attr-1 2.30, TMA SH8 plain 1.54 vs attr 2.56: the launch effect
  holds. SH1 (16 MB distinct) LDG 4.10, cp.async 4.35, TMA 4.61. red tails S16 (graph t): 8 KB/CTA 0.67, 16 KB 1.25,
  32 KB 1.79 (much slower than the H100's 0.13 / 0.54 / 1.92 at the small sizes).
- Verdict: real but modest wins (m=128 -0.45, m=256 -0.2).
- sub_v101z.py validated (val_sub.sh): 9/9, candcheck 0, nearcheck router m=33/100/129/200 pass (log val_v101z.log).
### rts (small-m router, Oct 29): rts.cu / test_rts.py
- rtz structure for m <= T (16 / 32): 128 work CTAs (8 m64 W tiles x 16 K ranges, plain launch, 1 CTA/SM forced by a
  120 KB smem request) + 4 zeroing CTAs (blockIdx >= 128, the idle SMs) that zero + publish the epochs within ~1 us;
  every work CTA has an epoch warp polling from t = 0. SS wgmma m64nTk16, red.add of [m][32] partials (512 KB total
  at m=32). Motivation: the small-m picks reduce inside 16-CTA clusters (0.57 us at m=8) or fall back to rtc2
  (5.21 judge at m=32 when the 13-bit windows reject the judge's weights).
- H100 comparison (t; ctime.py on sub_v101 + test_rts): m=16 rrt 3.42-3.62, rqzc(136) 3.58-3.68, rqzc(8328) 3.52-3.58
  vs rts16 3.71-3.81; m=32 rqzc(2432) 3.84-4.13, rrz 4.19-4.22, rtc2 4.19-4.26 vs rts32 3.68-3.78. Uncompressed rts
  ties / wins on the H100 despite 8.4 vs ~6.7 MB; zeroing CTAs publish at ~3.3-3.6 us under load (1.8 without load:
  cold tick atomic + fence + release + poll round trips), just ahead of the loop end.
- Next: z13-compressed + cluster-free (zck epilogue -> red.add + zeroing CTAs), cover m=8 too.
- rts T = 8 added (m64n8k16; only threads with x rows < T copy x). H100 (t): m=1 rts8 3.46-3.55, m=5 3.62-3.87,
  m=8/16/24/32 ~3.6-3.8 (DRAM-bound on the H100: 8.4 MB uncompressed). All exact (m = 1, 5, 8, 9, 16, 24, 32).
- make_rts.py (GEN wrapper on top of make_rtz.py; src/rts.cu snapshot, rts_run dispatch, shares st["router_pkz"]) and
  make_rts_cands.py. Build: GEN=agent_router4/make_rts.py RTS_BASE=agent_router4/make_rtz.py RTZ_BASE=make_wqx.py
  WQX_BASE=make_r8ri.py WQX_SRC=scratch/agent_m128b/wqx_body_probe2.cu make_from_cands.py v102s (src/wqxs.cu stays
  byte-identical to the v102 snapshot). make_rtz.py now also works on bases without wqx.
- sub_v102s.py validated (9/9, candcheck 0, nearcheck router m=1/5/9/13/24/31): sent as the small-m H200 probe.
- rqz.cu / test_rqz.py: zck's 13-bit register-direct mma.sync path (pack_z13 units, same OPT bits) with the cluster
  sum replaced by an smem WK-sum + red.add.v4 of [8 MT][16 WR] and the rts zeroing CTAs + epoch warp; OPT 32 =
  group-fastest CTA order. Builds without spills (53-144 regs).
### v102s scored run (H200, 1.5498 = v102's level): small-m router tuner (us incl. overhead)
- m=8: rqzc(..,4096) 7.68 picked, rrt 7.8, rts 8.0-8.1; m=16: rrt 7.87 picked, rts 8.1; m=32: **rts(32,8,0,128) 8.03
  picked** vs rqzc(10624) 8.7, rtc2 8.9. Judge router m=8 4.21, m=16 4.60, m=32 4.97 (m=32 did not drop).
- On the judge's weights every rqzc / rrz with the lo-zero-code-only pack (OPT 128 / 136 / 2176 / 2432, rrz 425)
  FAILED the 13-bit window; the split_nz (no zero codes: OPT 0 / 4096) and hi-zero-code (8192) packs passed.
- rqz H100 (t): m=8 zck 3.10, rqz(1,16,4,128,2,1) 3.39, rts 3.55, rqz WR1 4.1-4.2; m=16 zck 3.49, rts 3.68, rqz WR2
  3.78; m=32 rts 3.81, rqz WR2 3.84, zck 3.90. rqz WR1 (256 CTAs): loop ends 2.82 but the epoch lands at 4.1: the
  zeroing CTAs (dispatched last; cold tick atomic + fence + release under the full stream) publish at 4.35.
- Fix: zeroing CTAs first in the grid (blockIdx 0..3) and publish with red.release.add(ready[g], 1) (no epoch
  atomic in the zeroing CTA: ready[g] counts calls, the work CTAs compare with their own tick).
- Fast-publish rqz (zeroing CTAs first + red.release, no epoch atomic): still late. H100 t: m=8 zck 3.10 vs rqz WR2
  3.39 / WR1 3.97; m=16 zck 3.39 vs rqz WR2 3.49 / WR1 3.97-4.03; m=32 rts 3.65, zck 3.87, rqz WR2 3.87, WR1 4.6.
  TL (WR1, 256 work CTAs): loop end 2.56-2.82 but the zeroing CTAs publish at 3.84-4.35 although dispatched first.
- **Root cause: with every load issued at t = 0 the memory queues hold the whole stream (~7 MB), so any store ->
  fence -> signal chain started after t = 0 waits for the queue to drain (the store acks queue behind the data
  responses): the zero-and-publish protocol costs ~the stream time, ~1-1.3 us more than the loop at small m.**
  Clusters (zck: one CTA per tile stores the DSMEM sum) avoid any zeroing, which is why they win at m = 8 / 16 despite
  their 0.35 us placement cost. A red.add design only pays where the loop outlasts the publish (rts at m = 32).
### Task (a), Oct 29 02:00: robust 13-bit router packing (rqzc / rqz1 / zck must not skip on held-out weights)
- v102s judge weights: rqzc with the lo zero code only (OPT 128 / 136 / 2176 / 2432) and rrz 425 failed; HZC (8192)
  and split_nz (no zero-code bits) variants passed -> the judge's router weights contain exact zeros in hi (w == 0).
- Window margins (robust/window_stats.py; z13 = low byte + 4-bit offset of E7 = exponent >> 1 + sign; 16 E7 values =
  32 binades, 15 with the zero code): generate_weights seed 0 plain: hi span 13/16, **lo span 15/15 with LZC (at the
  limit)**, split_nz lo 15/16. Outliers x30 on 1%: hi 15/16, lo 17 (BAD for every lo variant). x1000 on 64 values:
  hi 17 (BAD). 0.1% exact zeros: hi needs HZC or split_nz. 16 values of 1e-12: hi 19 (BAD). lo's exponent relative
  to hi's, delta = e(hi) - e(lo) - 8, stays in [0, 15] in every case (theory [0, 16]: |lo| <= ulp(hi) / 2 and
  |w - hi| >= ulp_fp32(w)), whatever the magnitudes.
- Design "zr" (robust 13/14-bit): hi = low byte + **5-bit** E7 offset (4-bit nibble plane as today + 1 extra bit plane,
  32 values = 64 binades; offset 0 = exact zero) + sign = 14 bits; lo = 7 mantissa bits + **5-bit delta relative to
  hi's exponent** (bit 0 in the low-byte plane, 4 bits in the nibble plane; code 31 = exact zero) + sign = 13 bits.
  27 bits per weight (+3.8% bytes vs z13) and it packs any weights with max/min magnitude < 2^62 (no per-matrix lo
  window at all). Decode: hi +1 bit-plane op; lo ~15 more byte-wise ops per 4 weights (needs hi's exponent bytes,
  which the same lane holds for the same positions). Used only when the fast z13 variants fail.
- Options: (ii) zck m=8/16 latency (cluster placement ~0.35, ramp, DSMEM sum), (iii) r8 unpooler slice m=1.
### (ii) zck m=8/16 latency (Oct 29 02:20-02:40)
- H100 ablations (t, noisy +-0.3 with other jobs on the GPU): zck(1,16,8,4,4096,1,3) full 2.85-3.10; no cluster sum
  (OPT |512) 2.91; no sum + plain launch (|32768) 2.59; + no mma (|1024) 2.53 -> the cluster costs ~0.5 us here too
  (sum ~0.2, placement ~0.3). S=8 / cluster 8 / MINB 2 split_nz zck(1,8,16,4,0,1,2) 2.75-3.23 (not a v102 candidate:
  only its OPT 128 sibling is, which fails the judge's weights); m=16 zck(2,8,16,4,0,1,2) 3.30 vs (2,16,8,4,2048) 3.20.
- Max co-resident clusters on the H100 (launch/maxcl.py, cudaOccupancyMaxActiveClusters), 1 CTA/SM: cs2 66, cs4 30,
  cs6 17, cs7 15, cs8 15, cs12-16 7; 2/SM: cs8 30, cs16 14; 3/SM: cs16 21. So 16 expert groups x S K-ranks never
  tile the SMs at 1 CTA/SM for S >= 4 (needs 16 clusters): zck's 256 CTAs at 3/SM pack ~5-6 GPCs unevenly.
- Empty-kernel launch cost does not depend on cluster size (launch/lc.py): the ~0.3 us is placement (uneven SM load
  under the stream), not launch latency.
