# Contributions to muse_decode_layer from the muse_moe_w4a16 work

The decode layer (attention + MoE + projections for one transformer layer) runs its MoE with kernels derived from this
problem. In the final decode-layer code:
- **T = 1:** the layer's own fused moe8 kernel (routing + pre-expert norm fused).
- **T = 2..16:** a fork of this problem's persistent A-path kernel (module `muse_layer_v287_moe`).
- **T >= 17:** a fork of alygg77's public WGS kernel ("XMOE") with runtime cost tables.

Below is what flowed from this problem into the layer, and how each item was verified. Tools are in
`tools/decode_layer/`.

## 1. A-path kernel and its tuning

- **The base:** the T 2-16 MoE in the layer is this problem's A path (persistent kernel, 36 KB weight units, NVFP4 ->
  BF16 decode in registers with mask 0x81C081C0, mma.sync m16n8k16, phase-0/phase-1 dynamic queues). It also has
  DQ1A as runtime knobs (_MOEDQ1 = 2, _MOEDQ1PC = 1) and NOCNT / EARLYARR as build bits (tested neutral in-layer).
- **D1_CRED:** the lockstep per-route reduction that removed ~1 us of serial route chains from D1K's tail. Shared
  with the layer, whose moe8 had no such chains.
- **FINPP:** a change to the W path's final pass. It was confirmed on the H200 by an in-layer A/B (ab192, 120 reps):
  v32 +0.36%, v16 +0.53%, d32 +0.56%.

## 2. PACKSC + MPL2 port (Nov 5)

- **Files:** `tools/decode_layer/patch_layer_moenew.py` patches the layer's source under `#ifdef MOENEW`. In the
  layer it is enabled by a `_MOEX` bit.
- **PACKSC:** the A-unit decode loop packs the bf16 scales of rows g and g+8 into one bf16x2 (PRMT + IMAD) and
  multiplies by a broadcast half. That is 16 fewer instructions per A loop, with the same products bit for bit.
- **MPL2:** in the T 9-16 build (MPASS: 8-column passes), an A unit's weight TMA uses evict_normal when its expert
  needs more than one pass, so the second pass hits L2.
- **Verification:**
  - MoE-only bitwise check (`layer_moenew_moeonly.py`): both builds run back to back on the same MoE inputs inside
    the layer flow; 16/16 calls were bitwise equal.
  - Whole-layer outputs are not bitwise-stable even production vs production (atomics), so only MoE-level
    comparisons are valid.
  - The layer's harness passed 13/13.
- **H200 result (ab368):** PACKSC kept for the T <= 8 build. At T 9-16, MOENEW was +1.5 us at d16 sliding and stays
  off.

## 3. MPPF / MPPF2 (dead)

The goal was to start the A path's weight stream earlier by prefetching each CTA's first W13 units into L2 while
moeprep (routing + norm) is still running.

- **MPPF:** moeprep's last routing warp replicated build_order and issued cp.async.bulk.prefetch.L2 for every CTA.
  It was correct but 60-64 us slower, because one SM's TMA engine serializes ~14 MB and moeprep's completion waits
  for it.
- **MPPF2:** the A-path CTAs, already resident through PDL, poll a per-call flag before griddepcontrol.wait and
  prefetch their own first K units.
  - The flag value is the A path's call index + 1 (C_GEN / grid), so a stale flag from an earlier replay never
    matches.
  - The plan replication was exact: diagnostic counters showed the prefetched unit equal to build_order's early unit
    in 100% of CTAs.
  - Correctness: 8/8 MoE-only calls bitwise equal; harness 13/13.
- **Timing:**

  | Version | v1 sliding | v1 full | d16 sliding | d16 full |
  |---|---|---|---|---|
  | v1: last-arriver flag (fence + atomic chain on moeprep's critical path) | -1.1 us | -2.3 us | -2.7 us | -3.5 us |
  | v2: generation-tagged ids written next to ids, no fences | +0.4 us | -0.5 us | -0.9 us | -1.2 us |

  The H200 (ab375) was +0.9..+2.6 us worse.
- **Why it failed:** build_order's early TMA already hides the first unit's DRAM latency behind the A path's setup,
  and anything added to moeprep's tail delays the PDL wait release.

## 4. In-layer knob-value sweeps and XMOE cost tables (Nov 5)

- **Tools:** `layer_knobsweep.py` builds one CUDA graph per variant on the same judge-like inputs (cold L2,
  round-robin replays, a separately captured null graph). `knobsweep_stats.py` reports each variant against the
  base/null mean.
- **No gain >= 0.4 us:**
  - A path at v1/d16: dq per CTA, wadapt, DQ1, DQ1PC, depth3, moeprep block size.
  - moe8 at d1: CDRY, FASTR, DRYR, CXB, XB, FRONT, MPETRIG, fused routing.
- **Worse:** _XEFIN_MINT=17 (-4.5..-5 us at d32) and _MPETRIGS=1 (-2..-6 us; one sweep containing it hung).
- **Artifact:** a smaller A-path grid looked +4..+10 us faster in a 17-graph sweep. A 3-graph A/B and CUPTI kernel
  spans showed 0, and grid 130 was 7.8 us worse at d16. Graphs with private copies of the A-path scratch also time
  ~1.3 us faster in single-replay event timing (placement).
- **XMOE runtime cost tables:** the tables steer alygg77's stream-K split. A uniform -20 shift of all phase-A costs,
  with phase-B unchanged, gave:

  | Bucket | Shape | Local H100 | H200 result | Final setting |
  |---|---|---|---|---|
  | 0 (T <= 48) | d32 | +0.7..+0.9 us sliding | -1.0..-1.4 us on both layers, both copies (ab379) | in final62e |
  | 2 (T 97-192) | v16 | +1.5 / +2.3 us | -0.6..-0.9 us sliding, -1.5..-1.9 us full (ab381) | in final62f (2.3329) |
  | 3 (T > 192) | v32 | +2.2..+2.7 us sliding | +4..5 us worse (ab382) | stays on the default table |

  - Phase-B (tb) shifts at buckets 0 and 2 were flat (both directions within +-0.35 us weighted after a 10-seed
    confirmation).
  - Lesson: uniform phase-A/B balance shifts can transfer where per-N refits did not, except at T=256, where the H200
    is consumer-bound and the H100's balance signal inverts.

## 5. Pre-validation harness

`layer_prevalidate.py` checks a layer candidate against a base in one process: H.check on the 12 scored cases and 7
nearby shapes (decode batch 2/8/24/64, verify batch 2/4/8), then paired graph timing with a null pair. Its calibrated
noise (3 seeds) is per case within +-0.7% and -0.17% on the weighted total.
