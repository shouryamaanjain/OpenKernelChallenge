# agent_m32 notes (m=32 "decode 32" loads, m=16 next; then o m=128)

## Status (Oct 29 ~02:30 UTC)
- m=32: no shippable win. Three H200 probes ranked two new families against the v98 picks (wq / ol / rd) in-run:
  xq (src/m32_body.cu: big TMA chunks, resident or staged x, mid-loop VE, distributed epilogue) and rd with WR strips
  sharing x through L1. Best cases only tie wq; x traffic is cheap (0.1-0.3 us); xq's epilogue (0.8-1.0 us) and its VE
  path (0.9-2.6 us) are what make it lose. Details per probe below.
- o m=128: og (5.38 t on the H200) is per-SM-ingress bound; plain launch +0.1 us; compressed W can save only ~0.3-0.4
  us.
- Reusable: src/m32_body.cu (xq, exact, cfg (NT, NWG, CL, KQ, GW, WS, XC, XS, XR, ABL[, LA])), src/m32og.cu (og with a
  launch switch), xq_host.py, xqtest.py (local A/B with BASE=1 v98 baselines), probe generators gen_probe*.py (one
  extension per probe; build_probe_ext.py pre-builds without the GPU lock; run_probe_local.py dry-runs; ptxas_check.py
  <probe> <kernel-name-prefix> prints registers / spills), make_xq.py + build_sub.py (xq candidates into a submission
  over the v98 chain, all outputs in this directory; writes src/m32s.cu).

## Where the m=32 time goes (H200 judge numbers from v98, timelines from wqtl1 2b2d2a0cd0f24a51)
t = in-prepare graph time minus trivial graph (judge ~= t + 1.15). Pure-stream floors (probe47): 50 MB 11.17-11.33,
28 MB 6.59-6.72, 12.6 MB 3.26-3.42.

| shape | judge | floor t | wq timeline (us from first CTA start: first W slot / loop end med,max / end med,max) |
|---|---|---|---|
| pooler (CL2 WS12 XS12 KQ4) | 14.64 | 11.2 | 1.70 / 12.83, 13.15 / 13.41, 13.70 |
| unpooler (CL1 WS16 XS8 KQ4) | 14.40 | 11.2 | 1.57 / 13.28, 13.50 / 13.50, 13.73 |
| qkv (CL3 108 CTAs KQ4) | 10.65 | 6.65 | 1.63 / 8.32, 8.77 / 9.12, 9.41 |
| o (ol, uncompressed) | 6.06 | 3.3 (12.6 MB) | - |

Terms (pooler): first W slot lands 1.7 us (pure stream ~1.0), loop streams at ~4.5 TB/s (vs 4.7), epilogue 0.6 us
(KQ smem sum + cluster DSMEM + store); probe45 ablations: W ring alone 12.67 (incl. epilogue), + x 0.87, + compute 0.41.
Escapes: wqe2 no-escape diagnostic pooler -0.7 us, unpooler -0.3, qkv ~0 (records wait at start + in-loop patch).

## Plan (Oct 28 afternoon)
New kernel family xq (src/m32_body.cu, namespace xq): wgmma RS like wq, but
- big TMA chunks (W: GW k-blocks per bulk copy; x: XC k-blocks per 3D TMA box) - probe47: 2-4 big copies in flight
  stream best;
- XR=1: x of the CTA's K range fully resident (loaded at t=0, never reused): unpooler 128-row x K/2 (x 128 KB, half
  the x traffic of wq), o (x 64 KB, all W in flight), pooler/qkv/unpooler at m=16;
  XR=0: stages = W chunk + x chunk on one barrier (pooler / qkv m=32);
- escapes by VE after the loop (no record wait at start, no in-loop patch): mma.sync m16n8k16 corrections into the
  wgmma accumulators (same fragment layout); x values from the resident tiles or staged by a helper warp;
- epilogue as wq (K-phase smem hand-over, owner-distributed cluster exchange, TMA store).

## Log
### Oct 28 12:00-12:48 + Oct 29 00:20- (session restarted at 12:48)
- src/m32_body.cu (namespace xq) + scratch/agent_m32/xq_host.py (xq_pack: chunked stream order [NCH][G][GW WB] +
  VE records [G][NCT][32], word 0 = staging base) + xqtest.py (local exactness + judge-style timing; BASE=1 adds the v98
  picks via base98.py = sub_v98.prepare with CANDS restricted; TL=1 timelines). cfg = (NT, NWG, CL, KQ, GW, WS, XC, XS,
  XR, ABL[, LA]); ABL diagnostics 1 no wgmma, 2 no x, 4 no W, 8 no VE; LA = cluster attribute at CL 1 (placement probe).
- Every xq config tried is bitwise exact on escape-column probe rows (first try). H100 unpooler m=32 (t): v98 wq GS2
  17.57 vs xq 128-row CL2 XR 18.66-18.88, 64-row CL1 stages GW4 WS4 18.4-19.2, GW8 WS2 21.2 (a stage is held until
  its wgmma retires: 2 big stages starve the stream). H100 tails were 0.8-1.3 us (VE + phase-0 sum + DSMEM serial):
  v2 epilogue = VE mid-loop (after a wgmma drain, into acc), K-phase sum distributed (token tile i -> phase i % KQ),
  cluster pushes per tile, owners store bf16 pairs straight to global. Registers 74-75, no spills.
- Probe #1 = scratch/agent_m32/probe_m32.py (gen_probe.py; one extension xq + wq + ol + rd, builds in ~40 s;
  pre-build without the GPU lock: build_probe_ext.py; local dry run: run_probe_local.py, PROBE_FAST=1). In-run
  baselines = exact v98 picks (wq m=32, ol o m=32, rd m=16). Sent to main 00:58 UTC Oct 29.
- Router agent finding (agent_router4/NOTES.md, mb8.py): a cluster-attribute launch (even size 1) ingests shared data
  ~2x slower on H100 than a plain launch (placement: consecutive CTAs fill one GPC); TMA and cp.async are within ~20%
  when launched plainly; TMA x + cp.async W in one CTA do not add bandwidth (per-SM ingress is shared).
- Hypothesis to test with probe #1: m=32 is per-SM-ingress bound (pooler 393 KB W + 256 KB x per SM at ~55-64 GB/s
  per SM ~ 10-12 us). If no-x diagnostics save ~1 us and the 128-row unpooler (x 128 KB/CTA) beats 64-row, next design
  = wide tiles (128 rows) + stream-K over (row group, k-block), plain launch, x resident, fp32 red.add partials + PDL
  conversion kernel (per-SM ingress pooler 649 -> ~496 KB, qkv 433 -> ~285 KB with all 132 SMs).
### Probe #1 (H200 check eff3f94f461b4228, Oct 29 01:05; scratch/runs29/probe_m32.txt): xq loses everywhere
t (graph - gfix) | baseline (v98 pick) | best xq | diagnostics (xq cfg of the main line)
- pooler m=32: wq 13.34 | xq stages GW4 WS4 15.39 (WS5 16.06, WS3 16.99) | no-W 11.20, no-VE 13.54, no-wgmma 14.34, no-x 15.14
- unpooler m=32: wq GS2 13.12 (wq 16x8 13.38) | xq 128-row x-resident CL2 14.59, 64-row stages 14.69 (+cluster attr 14.82)
  | 128-row: no-W 11.20, no-VE 13.70, no-x 14.27; 64-row: no-VE 13.12, no-x 14.50
- qkv m=32: wq 9.02 | xq 11.71 | no-VE 9.12, no-x 11.87
- o m=32: ol 4.70 | xq x-resident 5.89 (KQ2 6.40, stages 6.78) | no-VE 4.96, no-x 5.76
- m=16 (rd v98 picks): unpooler 12.38 vs xq 13.31, pooler 12.35 vs 13.66, qkv 8.10 vs 9.63, o 3.71 (ol 4.32) vs 5.06
Readings: (1) x traffic is cheap via big TMA boxes (no-x saves 0.1-0.3 us): per-SM ingress hypothesis refuted, the
wide-tile + global reduction design is off. (2) xq's consumer path is the limiter (no W at all: 11.2 us for 50 MB-class
shapes; wq compute-only was 7.07 in probe45). (3) VE as built (records side read + helper staging from global + mid-loop
drain) costs 0.9-2.6 us; even without it xq only ties wq. (4) Timelines: xq tails 1.0-1.3 us (H200 globaltimer here is
256 ns granular) and wide loop-end spreads (pooler 12.29..14.34). (5) The size-1 cluster attribute costs xq unpooler
0.13 us (14.82 vs 14.69): placement matters little for this kernel. xq shelved (src/m32_body.cu kept, exact).
- Probe #2 (scratch/agent_m32/probe_m32b.py, gen_probe2.py): rd at m=32 with WR = 2 / 4 strips per CTA sharing x via
  L1 (v98 only had WR = 1 at m=32, 4x the x bytes per W byte); MT=4 ST=1 VE, 92-103 regs, no spills (ST=2 CP=2 spill).
### Probe #2 (H200 check 1242883778884f7a; scratch/runs29/probe_m32b.txt): rd with WR strips at m=32 loses
t: pooler wq 13.38 | rd WR1 (4,1,8,1,16,VE|1059) 15.30, WR2 15.87, WR4 CS2 16.19-16.67, WR2 CS2 18.59;
unpooler wq GS2 13.25 | rd WR4 16.45-16.83, WR2 17.50-17.63; qkv wq 8.93 | rd WR1 CS4 9.86, WR2 16.38;
o ol 4.54 | rd WR2 4.61, WR1 4.64, WR4 5.12-5.76. => x sharing is not rd's m=32 limiter (WR > 1 is worse); only o ties.
- MT=4 rd register notes: ST=1 XJ2 VE builds 92-103 regs, no spills; next-early (+512) 92-110 no spills
  (scratch/agent_m32/probe_m32ne.py, not run); ST=2 (CP or not) at MT=4 hits 128 regs with 224-436 B spills.
- Probe #3 (scratch/agent_m32/probe_m32c.py, gen_probe3.py): xq XR=2 (decoupled stages: W freed after decode by its
  own producer, x after the wgmma by a second producer, count-2 full barrier) vs XR=0, no-VE (8) and no-epilogue (32)
  diagnostics; XR=2 locally exact (pooler / qkv / unpooler m=32 probes bitwise).
- Integration path ready: scratch/agent_m32/make_xq.py (GEN layer over make_r8ri.py = the v98 chain; snapshots
  src/m32s.cu) + build_sub.py <name> <cands> -> scratch/agent_m32/sub_<name>.py (all outputs in this directory).
### Probe #3 (H200 check 1c6dcddd34e44347; scratch/runs29/probe_m32c.txt): m=32 closed for now
t: pooler wq 13.41 | xq no-VE XR0 13.50, XR2 13.73 (WS5 14.05, GW8 14.94, WS3 15.65); no-VE + no-epilogue XR0 12.51 / XR2
12.61; full XR2 16.80. unpooler wq 13.38 | no-VE 13.31 (XR0 = XR2), + no-epilogue 12.54. qkv wq 9.09 | no-VE 9.25-9.31,
+ no-epilogue 8.29. => decoupling W from the wgmma retire buys nothing; xq's epilogue costs 0.8-1.0 us (wq's 0.2-0.6 in
its timelines); a perfect xq (wq-cheap epilogue, free escapes) would beat wq by only ~0.3 us per shape. xq parked.
og always launches with a cluster attribute (numAttrs = 1 even at CL = 1): the router agent's 2x-slower shared-data case,
and og is the extreme one (every CTA reads all 256 KB of x).
### o m=128 (Oct 29 01:40-02:30)
- src/m32og.cu = copy of src/og.cu (namespace ogp, ogp_run(..., LA)) with the launch mode as a runtime switch.
- Probe o1 (H200 b6e1c3e8d31a4df1, scratch/runs29/probe_o1.txt), t: o m=128 og (v98 config, cluster attr) 5.38, plain
  launch 5.47 (WP0 plain 5.41), STG9 5.47-5.63, STG6 5.57, KQ2 5.73, NWG2 5.76, NWG2 KQ2 5.82, lt 5.70; o m=256 lt 7.23,
  og attr 7.33 / plain 7.39, NWG2 7.78. => the size-1 cluster attribute is not og's problem (~0.1 us); more warpgroups
  are slower: og is per-SM-ingress bound (128 KB W + 256 KB x per SM), not tensor / chain bound.
- Probe o2 (scratch/agent_m32/probe_o2.py, not sent): wqx (agent_m128b probe-#2 snapshot, 128-row x K/2 pairs, 224 KB
  ingress per SM) on o: exact but 7.4-9.2 vs og 6.24 on the H100 (no-reduction diag 7.14): 8 k-blocks per CTA cannot
  amortize its start + ~1.5 us epilogue.
- Probe o3 (scratch/agent_m32/probe_o3.py, not sent): og x multicast across CTA pairs (CL 2): exact, H100 7.71-8.38 vs
  CL1 6.69 (m=256 9.47 vs 7.84).
- Sizing: compressed W saves 32 of 384 KB per SM (~0.3-0.4 us); below the 0.7 us bar -> compressed RS o kernel not built.
### Robustness of v102 on held-out weight seeds (Oct 29 ~02:50; scratch/agent_m32/robust.py, robust_v102.{log,json})
- robust.py <sub.py> <seeds>: prepare() with graph capture / timing stubbed (private extension name m32rob_<sub>, so
  the shared "muse_proj_v56" build cache is not thrashed; pre-build with robust_build.py, no GPU lock), records every
  skipped / failed / rejected candidate, then checks every surviving candidate on escape-column probe rows (bitwise;
  router rel 1e-3). ~4 s per seed after the build.
- 12 seeds (5151, 1-11): every non-router candidate (rd / wq / r8 / wqx / rx / ol / og / lt / dg ...) survives and is
  bitwise exact on all seeds. Router: fragile = rqzc with zero codes (OPT & (64 | 128 | 8192)), rqz1 (16, 1), rrz:
  13-bit window misfit (lo = bf16(w - hi) can be arbitrarily small) or "exact zero outside a zero-coded matrix" on
  seeds 8, 10, 11. Zero-free split (split_nz) variants never failed (history: 1 in 60 seeds).
- Judge picks (v102 / v102s): only router m=16 ('rqzc', 2, 16, 8, 4, 136, 1, 3) is fragile (3 / 12 seeds, and it
  failed on v102s's judge weights); its fallbacks tie it in the same judge run (rrt (16,8,2308) 8.16, rqzc 8 / 2048
  8.2 vs 8.19; v102s picked rrt 7.87). Other router picks are the zero-free variants. Fallback cost ~0.
- Escape-record margins (scratch/agent_m32/esc_margin.py, 10 seeds): worst escapes per 16-row block: 16x512 <= 8,
  16x1024 <= 10, 16x2048 <= 15 vs limits rd VE 16 (warps <= 16x1024), wq 32, wqx 32 (16x2048): >= 1.6x margin.

## qb: qkv small-m balance kernel (sidekick, Oct 29 ~02:40-03:45 UTC)
Goal: 132 CTAs instead of rd's 144 (12 doubled SMs end late on the H200): CTA c = main strip c + 1/11 of one of the 12
extra strips, pieces published early as tagged FP32 LL words, one combiner CTA per extra strip. Kernel: src/m32qb3.cu
(final; src/m32qb.cu = the prototype v2 from m32qb_v2_orig.cu, exact but slow); host: qb_host.py qb_pack3 / qb_ll;
tests: qbtest3.py (CFGS="CP:XS:OPT:PU,..."; TL=1 timelines, XESC=n injected escapes, NOCHK / NOTIME / BUILDONLY);
registers: qb3_ptxas.py; probe: gen_probe_qb.py -> probe_qb.py (pre-build: build_probe_qb.py; dry run: run_probe_local.py).
- Exactness: every qb / qb3 config bitwise on one-hot rows at EVERY distinct qkv escape column (2230), m = 1/3/5/8/9/13/16,
  judge-like checks, interleaved graph replays (LL tags reset per call); also with 30 injected large escapes per extra
  strip. Limit shared with rd's VE picks (rd_tiny.py): escapes ~50 binades below the window (2^-60) are not bitwise
  (the VE mma's alignment); rd m=8/16 picks fail the same test, rd m=1 (SWE) passes; real weights are fine.
- H100 lessons (round trips mid-stream cost ~3 us: ~49-73 KB in flight per SM): (1) v2 published after a VE on unit 0
  (record + x round trips, ~4.4 us) and its combiner needed 2 rounds of ~3 us -> combine at/after the loop end, +1.6 us.
  (2) x-before-W (XF) did not help. (3) the escape-record side read (escx) arrived at 6-9 us: never put a scattered
  table read on the publish/combine path. Final design (OPT 24 = 8 | 16): the helper warp streams the CTA's 11-12 extra
  units itself (issued before the first __syncthreads, ahead of the main warps' bursts; x zero-filled past m), corrects
  its piece's escapes with records inline in step-0 slot 15 and x from its staged fragments (VE mma, C = raw piece sum),
  publishes at ~2.8 us; the combiner starts polling after main warp 0's unit PU (two staggered bulk-copy buffers),
  done ~8.2 us vs loop end 9.5. Main warps = rd's balanced 8-unit loop (cp.async CP=2 ring, or 32 RG register-direct).
- H100 t (probe dry run, same code as the H200 probe): m=1 qb3 (2,1,24,2) 10.27 vs rd 10.11 (other runs -0.13 / +0.13:
  a tie; H100 has no doubled-SM penalty, so the balance gain cannot show here); m=8 best +0.58 (engine, not the
  combine: the no-combine diagnostic is +0.67; RG did not help on the H100); m=16 +2.5..3.8 (x ingress: rd's
  4-way cluster split wins; not viable).
- Probe scratch/agent_m32/probe_qb.py (not submitted): qb3 configs vs the v102 rd picks at m=1/8/16, checks, timelines,
  [QB] lines last (~4 KB). Read d = t - rd per m.
