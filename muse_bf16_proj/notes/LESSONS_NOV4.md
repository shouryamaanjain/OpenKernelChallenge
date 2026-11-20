# muse_bf16_proj: lessons that carry over (Nov 4, final day)

Written for a possible round 2 or a later rewrite. Each item is a measured fact (H200 judge or H100 local) with the
script or job that produced it.

## Where the time goes (H200, judge us, our builds)
- m <= 8 shapes run at the pure-stream model: t ~ 2.6 + MB / 4.8 (judge us). A 12-bit format leaves ~1.4 bits per
  weight on the table (BF16 Gaussian entropy 10.46 bits), but every exact denser format tried pays its byte savings
  back: escape records arrive late (~0.6 us), patching costs ~0.6 us. Today's 12-bit trims (LEAN / UN2 / TL2) cannot be
  combined with 11-bit units, which makes F11 worth <= 0.1 us net.
- m = 32 kernels (mq / wq TMA rings) sit 0.8-2 us above the stream model. The W ring is at its Little's-law limit
  (~48 KB in flight per CTA at ~1.5 us loaded latency), and the GPU as a whole is near DRAM saturation. Ring depth,
  copy size, OCC, x multicast (cross-CTA coupling +50%), stream-K (fixup +3..+4.7 us), CTA rotation (lockstep x is
  cheap: same-line L2 delivery ~13 TB/s vs ~7 TB/s for distinct data) and 96-row / cluster-5 tiles all lose.
- m = 128 / 256: cuBLASLt pins (H200-swept, scratch/runs34/mk_ltsweep.py) are at the sweep optimum. Compressed m = 128
  kernels are bound by H200 shared-memory bandwidth (~144 B/clk needed vs 128) and the S >= 4 split-K exchange.
  LDG-fed RS wgmma is blocked because wgmma.fence waits on every in-flight register load.

## Method
- Rank candidates only with same-run H200 tuner lines, then confirm with judge evidence per route
  (scratch/runs34/route_judge_shape.py). In-prepare timing favours some configs that do not win on the judge
  (scratch/runs34/tune_delta.py over 176 runs).
- Use judge-evidence incumbents plus a 0.3 us tuner margin. scratch/runs34/build_level.py gives each build's
  incumbent-level score (exp38s 1.580 vs today's 1.587).
- The H100 misleads on streaming and startup twins: mq EARLY was +3% on the H100 but cost +2.1 us on the H200.
  Reduced-grid "percta" runs on the H100 reproduce the H200 per-CTA effects better.
- The board entry is what gets rerun. Keep it on the best-true-level build, not the luckiest draw.
- The judge rejects identical resubmits as "duplicate", so use different builds for replicates.

## Layer integration (muse_decode_layer)
- A PDL successor only overlaps its predecessor when the shared-memory carveout config matches (attention session,
  cores2.py). RDX rd launches in the layer had no PDL attribute: scratch/dlpdl/dl_rd_pdl_patch.py adds PDL plus an L2
  prefetch (H100 mock: -1.1..-1.4 us behind a 3 us predecessor; race-checked). In-layer, PRD lost because of
  288 strips = 2.2 waves and probably the carveout mismatch.

## Nov 4 evening: decode-layer kernel work (for muse-decode-layer-32), measured on the H200
- XM (scratch/wgemmc/dl_xm_patch.py): the T<=8 pooler+router wgemmc consumer as per-warp mma.sync (A = 12-bit CT
  decode via explicit ld.shared, B = ldmatrix from the resident x buffer, 4 FP32 accumulator sets, own-slot release)
  instead of warpgroup RS wgmma. Local trace: consumer 640 -> ~380 cycles per 13 KB unit. In-layer H200: v1 +0.75%,
  d1 +0.85% (final55).
- Generic pointers derived through a uintptr_t cast compile to LD.E, not LDS: use explicit ld.shared in hot loops.
- ptxas emits mbarrier.arrive (SYNCS.ARRIVE) without scoreboard waits on earlier LDS/LDSM of the same warp: an early
  per-warp release can hand a slot back before its smem reads finish (race seen at T=32 where x is refilled from L2).
  Fix: make the arrive address depend on the loaded registers ANDed with a runtime zero.
- wq (TMA ring) x tiles queue behind the SM's in-flight W bytes (per-SM FIFO). Deeper x rings / fewer W stages win
  standalone; in-layer only the T=16 unpooler (16,16,32) transferred (d16 -0.6/-1.1 us; final56 = 2.3575). WS must be
  a multiple of KQ (4): WS 6/10/14 give wrong results or hang.
- Standalone H200 gains below ~0.6 us did not survive in-layer tonight (XN, XE, (16,12,32), qkv (16,24), OXL lost).
- Probe method: bf16_proj CHECK submissions whose prepare() times layer kernels behind a 4 us PDL predecessor
  (scratch/h200probe/mk_probe_*.py); calibrated against in-layer A/Bs.
- bf16_proj v186 (wq candidates from the same sweep) scored 1.5918; the H200 tuner picked unpooler m=32 (32,16,24).
