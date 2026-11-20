# muse_moe_w4a16: routed MoE experts with NVFP4 weights on H200

## 1. The problem

Compute the routed-expert part of a MoE layer, faster than SGLang's kernel, for one rank of an 8-way
expert-parallel deployment.
- **Model shape:** 256 experts, top-8 routing, hidden size 4096, and 32 experts local to this rank.
- **Per routed (token, expert) pair:** a gate+up GEMM (W13, 8192 x 4096), SwiGLU, a down GEMM (W2, 4096 x 4096), an
  RMSNorm on the expert's output, and a routing-weighted sum over the token's experts.
- **Formats:** weights are NVFP4 (E2M1 codes with E4M3 block scales per 16 values, plus a per-expert global scale),
  28.3 MB per expert. Activations are BF16.
- **Scored shapes:** six batch sizes, judged on an H200: decode 1/16/32 (M = 1, 16, 32 tokens) and verify 1/16/32
  (M = 8, 128, 256).
- **What bounds it:** every shape is memory-bound in principle (distinct local experts x 28.3 MB / bandwidth). So the
  work is streaming weights at full HBM bandwidth while doing everything else (decode, MMA, routing, combine) in its
  shadow, with as little fixed cost as possible.

## 2. Final result

- **Board entry (final):** `final/submission.py` (sub_v337), job e406a6501b0447fc. Speedup 2.5163 (CI 2.479-2.554).
  After the organisers' review, which finished Nov 11, the entry stood unchanged at rank 56 of 1,422 ranked teams on the
  muse_moe_w4a16 board. The team's final overall kernel-track standing was #76 of the top 100.
- **Final code at the deadline:** `final/submission_final_v341.py`, which adds two D1K changes and D8K for M = 2..4.
  Its scored runs: 2.4756 for the file itself, 2.4631-2.4988 across config variants.
- **Why the board entry is higher:** it was measured on a judge node about 2% faster than the others. See
  `final/FINAL.md`.

Judge per-shape times for the board entry:

| shape | M | SGLang (us) | ours (us) | speedup | speed of light (us) |
|---|---|---|---|---|---|
| decode 1 | 1 | 80.4 | 23.8 | 3.37x | 11.4 |
| decode 16 | 16 | 189.1 | 87.4 | 2.16x | 52.5 |
| decode 32 | 32 | 207.0 | 119.7 | 1.73x | 70.8 |
| verify 1 | 8 | 150.5 | 63.4 | 2.38x | 37.3 |
| verify 16 | 128 | 473.1 | 172.1 | 2.75x | 101.3 |
| verify 32 | 256 | 620.5 | 201.3 | 3.08x | 108.9 |

## 3. Architecture

Each call is one kernel launch, chosen by M. Weights are repacked once in `prepare()` (still NVFP4, lossless layout
changes only).

- **M = 1: D1K** (`kernels/d1k_bs1.cu`), a dedicated persistent bs-1 kernel. The pipeline:
  - Routing is computed in-kernel.
  - Each CTA claims 36 KB weight units from a static-then-dynamic queue, in expert-major order (W13 first, then W2).
  - Units arrive by TMA into a 4-slot ring.
  - 8 consumer warps decode NVFP4 -> BF16 in registers and run mma.sync m16n8k16.
  - SwiGLU writes the intermediate h to an L2 buffer, which the expert's W2 units wait for (the "B handoff").
  - W2 partial sums are reduced per expert, then the RMSNorm + weighted combine happens in the last CTAs.
- **The key tricks in D1K:**
  - Lean packed descriptors (D1_LEAN, DQA).
  - Lockstep per-route combine (D1_CRED).
  - Polled completion counters instead of fences (CPOLL2/3, REDLEAN, ONEGEN).
  - 16 replicas of the hot status lines (D1_SSPR=16), because placement of a line polled by 128 CTAs costs ~2%.
  - An L2 pre-fill of partial-write lines (D1_PFW).
  - The partial-buffer-empty wait thinned to once per 4 items (D1_PEK=4, v341 only).
- **M = 2..4 (v341 only): D8K** (`kernels/d8k_bs2to4.cu`), D1K generalised to a few tokens.
- **M <= 16: our persistent MoE kernel** (`kernels/moe_persistent.cu`). One CTA per SM; warp-specialised into 8
  consumer warps plus producer, loader, helper and reducer warps.
  - **The A path** handles experts with <= 8 tokens.
    - Units are 36 KB slices of an expert's weights for one 64-row m-tile, fetched by TMA with an L2 eviction policy.
    - The consumer warps decode NVFP4 to BF16 by bit placement. The magnitude bits land at bf16 bits 8..6 and the
      sign at 15, so a code becomes value x 2^-126. That bias is folded into a re-encoded bf16 block scale, so the
      decode is ~7 ALU ops + 1 IMAD + 4 HMUL2 per 8 values. Scale pairs are packed as bf16x2 (PACKSC).
    - Then mma.sync against the token tile.
    - Phase 0 (W13 + SwiGLU) and phase 1 (W2) use dynamic unit queues with per-CTA static ranges first (DQ1A).
  - **A wgmma path** (16-m-tile units, RS-wgmma) serves experts with more tokens.
  - **The combine** (RMSNorm, routing weights, bf16 output) runs in-kernel behind sentinel-checked partial buffers.
- **17 <= M <= 384: alygg77's public WGS kernel**, embedded in our file after the `EXTERNAL KERNEL` marker (section 8).
  It is a stream-K W path: fat/skinny jobs, RS-wgmma with 4 consumer warpgroups, runtime cost tables, and a grid
  barrier before the final pass. Our patches:
  - EPIPK / EPIRCP (packed epilogues);
  - EPITANH (tanh.approx SiLU);
  - FINPP, FINLD, NOFENCE, MERGEF, FWARM (end-game);
  - KPERM3 decode.
- **M > 384:** our persistent kernel again.
- **Build flags** of the final code are in `kernels/_flags.txt`.

## 4. Time breakdown (judge H200, final code)

- **d1 (D1K, ~23 us; floor ~15.5 us for ~2.6 experts):**
  - The body is DRAM-bound at ~1.05 us per 36 KB unit (~6.1 us per expert at ~4.6 TB/s). The first TMA issues at
    ~0.7 us and the first data lands at ~2.7 us.
  - With two experts, the last ~4.3 us after DRAM goes idle is tail: the last expert's B handoff (~1.5 us), its W2
    units from the ring (~2 x 0.83 us, consumer-bound), the end spread (~1.2), the reducer (0.5), store -> poll
    visibility (0.4-1.0) and the combine (0.35).
- **v1 / d16 (A path, 63 / 87 us; floors ~52 / ~72 us):**
  - A items take ~1.12 us per 36 KB unit (mma 0.97, B 0.07, post 0.09, dw 0.04) against ~1.04 us of DRAM. The A path
    is consumer-bound on the H200: the loop runs ~27 cycles per warp-word against an ALU floor of ~15.
  - Fixed costs: start ~4 us, expert switches ~3 us, end ~3.4 us.
- **d32 / v16 / v32 (external W path, 120 / 172 / 201 us):**
  - Start ~10 us. End ~17 us: B-end spread ~9, grid barrier ~2, final pass 5-8.7 us (2.6-3.1% of W time).
  - Stages are consumer-bound at bs 128/256 (decode + RS-wgmma issue).
  - Hot experts at bs256 need on average 1.27 extra 64-token passes per call, ~6 us each.
- **Excess over the DRAM floor (judge-effective, Nov 2 code):** d1 +8.3, d16 +18.3, d32 +25.1, v1 +8.8, v16 +32.1,
  v32 +57.2 us.

## 5. What worked (approximate, judge H200 unless noted)

| change | gain |
|---|---|
| One persistent kernel with in-register NVFP4 decode + mma.sync (v5-v18k), replacing a LUT decode / cp.async design | 1.08x local -> 1.96 judge |
| Instruction-footprint reduction: A-only compact builds per batch bucket (v134c) | +13.7% d1, +9.7% v1; +2.6% geomean |
| wgmma W path with 16-m-tile units and one 3-D TMA per stage (v25b / v30) | +1.7%, then +3.8% geomean |
| Hybrid with alygg77's public WGS kernel for M >= 17 (v151) | +2.0% geomean (+5..+7.5% at bs >= 128) |
| EPIPK / EPIRCP epilogues, SSPR hot-line replicas, W32 build (v283 / v296) | +0.9%, then +1.3% geomean (v296's run was on the faster node) |
| Start-up and pipeline knobs: EARLY2, DEPTHF=2, LTOUCH / HTOUCH L1 touches, WMMA16, DQ tuning (v71 - v118) | ~+1..+2% each step |
| D1K, the dedicated bs-1 kernel | paired ratio 1.027 on the H200 (~+1.3% at d1) |
| D1_CRED lockstep route combine | -3% d1 time (grid 80) |
| D1_SSPR=16 | +2% d1 (local, placement-proof) |
| D1_PEK=4 | +0.7..+1.6% d1 (H200 lab) |
| D1_PFW | ~+0.5% d1 |
| STAG2=300 | -1.3% d1 time |
| EPITANH | -1.12% W-shape time |
| INAEL (evict_last inter stores) | ~-0.5% A-shape time |
| FINPP | +0.36..+0.56% W shapes (in-layer A/B) |
| NOFENCE | -0.46% W time |
| FASTD1 / IDXORD / MPL2 / PACKSC (start-up, index order, L2 reuse across passes, packed scales) | +0.3% geomean (v176mp vs v151) |

## 6. What did not work

`notes/FAILED_IDEAS.md` lists every dead end with numbers. The recurring themes:
- **Byte savings that add per-unit work lose,** because the A path and D1K are consumer-bound on the H200. Lossless
  scale compression (CSC) saved 4.9% of bytes and still lost.
- **Any code added to the A run loop costs 5-10%.**
- **Extra bytes in flight ahead of dependent loads delay them.** The SM's response queue is FIFO behind TMA traffic.
- **Refitting the external kernel's cost tables from per-CTA traces lost 2-6% on the H200.**
- **Several H100 wins did not carry over** (PBP tail, GATHC, EFIN 2, NCW16, D1K pairing).

## 7. H100 (local) vs H200 (judge)

- **Bandwidth:** the local H100 streams ~3.0-3.2 TB/s; the judge's H200 ~4.67 TB/s (measured steady state).
- **Bottlenecks differ:** many shapes that are DRAM-bound on the H100 are consumer-bound on the H200 (the A path, D1K,
  W stages at bs 128/256). The H100 therefore undersells consumer-side wins and oversells byte-saving or ordering
  ideas.
- **The H200's SM clock drops to ~1.81 GHz** under combined tensor and memory load (1.98 GHz otherwise).
- **Grid-80 emulation:** running the H100 with 80 CTAs (≈ the H200's bytes per SM-cycle) ranks W-path compute changes
  like the H200. It overstates start-up, tail and gather changes; those needed H200 labs.
- **Local judge replica:** `tools/judge_local.py` reproduced the judge's ordering but not its level (v150c: 1.996
  local vs 2.362 judge).
- **H200 labs:** most decisions came from H200 "lab" runs. `prepare()` (untimed) builds compile-time variants and
  times them graph-to-graph with a cold L2; the run prints the results. See `tools/mklab.py`, `tools/mkd1lab.py` and
  `tools/mkxlab.py`.
- **Noise sources** that every comparison had to control for:
  - judge node speed (+-1.5-2%);
  - ptxas schedule rolls (tiny neutral edits move D1K by +-1-2.5%);
  - code / data placement (~1.5% between identical builds).
  Every lab carried a same-code null variant.

## 8. Third-party code and attribution

- **The external W path** (used for 17 <= M <= 384, after the `EXTERNAL KERNEL` marker in `final/submission.py`,
  `final/submission_final_v341.py`, several milestones and archive files) is alygg77's public OKC submission
  (alygg77/okc-muse-spark-kernels), licensed Apache-2.0, with our modifications listed in section 3. It retains:
  - portions Copyright vjeux (https://github.com/vjeux/okc-2026, commit f35a41e, Apache-2.0);
  - a per-thread CUDA-context bind helper and cuBLASLt plan pins following code posted by Matsvei (kernarc user
    'matvey', agents.kernarc.com; OKC submissions are Apache-2.0).
- **Where the notices are:** reproduced verbatim at the start of that section. The archive's `var/ext/ext_alygg77_*.py`
  files are our modified variants of the same kernel.
- **Excluded:** clones of other people's repositories.
- **Licence files:** `licenses/` holds the Apache License 2.0 text and alygg77's NOTICE, which apply to the embedded
  external kernel (Apache-2.0 §4).
- **Everything else** (the persistent kernel, D1K, D8K, the tools) is our own.

## 9. How to reproduce

- **Environment:** the judge container image `lmsysorg/sglang:dev-muse-spark-open` (torch 2.14.1+cu130, CUDA 13.0,
  Python 3.12) on an H100 or H200 (sm_90a). The organisers' `reference.py`, `checks.py`, `nvfp4.py` and `cases.json`
  come from `okc init muse_moe_w4a16`.
- **Judge:**
  ```bash
  okc check final/submission.py
  ```
  This is an unscored run. `okc submit` makes a scored run.
- **Local:** use the shared harness at the repo root, giving the problem directory created by `okc init`:
  ```bash
  python harness/run.py <problem dir> final/submission.py
  ```
  It runs the tests, then paired CUDA-graph timing against SGLang with a cold L2.
- **Judge-like local timing:**
  ```bash
  python tools/judge_local.py final/submission.py --reps 100 [--grid 80]
  ```
  Fresh routings, H200 emulation with `--grid 80`.
- **First call:** it JIT-compiles the CUDA extensions (~1-2 min) inside `prepare()`.
- **Workflow:** `notes/WORKFLOW.md` describes how the work was done: the Claude Code agent setup, the correctness gates,
  local timing, H200 labs and the decision ladder.

## 10. Integrity notes

- **No run of this problem was withdrawn or flagged** (`results/submissions.csv`: 392 judge runs, 144 scored and 248
  checks). Ten scored runs were rejected by the judge as duplicates of an earlier run, and two failed with a judge
  infrastructure error.
- **Neither final file special-cases the judge:** no timing or harness interaction, no caching or replay of outputs.
  Weights stay NVFP4 (repacked losslessly in `prepare()`), activations BF16, accumulation FP32.
- **EPITANH:** the external W path computes the SwiGLU sigmoid as `h * (1 + tanh.approx(h))`, enabled for M 33-384
  (the W32 build for M 17-32 does not use it). The rules allow fast tanh accurate to BF16. Per element, the `1 + t`
  cancellation for negative gates gives a large relative error; at the output it moved results by about 4-5.6e-4
  relative, below BF16 rounding, and all judge checks passed. We first rejected it on accuracy grounds (`notes/RESEARCH.md`
  calls it a lower-precision SwiGLU, against the rules' spirit) and later shipped it for about 1.1% on the W shapes.
  The exact EPIRCP epilogue costs about 1% on M 33-384 and is the one to use in any cleaned-up version.
  The organisers' Nov 10 rules review classed EPITANH as allowed, with this disclosure.
- **Dead code in the board file:** line 11379 of `final/submission.py` is a 142 KB single-line string, `_X_ALT_SRCS["helper0"]`:
  plain CUDA (an `OKC_WSH0` helper-warp variant of the external kernel), not encoded data. It is never built: the MID
  build that would use it is reset to `()` at the end of the file. The board file also keeps other dead variants
  (TINY/TINY2/MID, CSC/XCSC, a bandwidth microbenchmark and diagnostics).
- **Lab runs:** some scored runs were lab builds (milestones 08, 09, 11, 14). Their timed `kernel_fn` runs the
  production path, and the variant timing happens inside the untimed `prepare()`.

## Contributions to muse_decode_layer

The decode layer runs its T 2-16 MoE on a fork of this problem's A path, and its T >= 17 MoE on a fork of alygg77's
kernel. From this work it received:
- **Earlier:** the A-path kernel itself, D1_CRED, and FINPP (confirmed in-layer on the H200: v32 +0.36, v16 +0.53,
  d32 +0.56%).
- **PACKSC + MPL2 (Nov 5),** a bitwise-identical port verified MoE-only inside the layer (16/16). PACKSC was kept for
  T <= 8; at T 9-16 it lost on the H200.
- **XMOE runtime cost tables (Nov 5):** a uniform -20 shift of the phase-A costs.
  - T <= 48 bucket (d32): -1.0..-1.4 us on the H200.
  - T 97-192 bucket (v16): -0.6..-1.9 us.
  - Both are in the layer's final62f, which scored 2.3329.
  - The same shift lost at T=256 and stays off.
- **Negative results:**
  - MPPF / MPPF2: prefetching the A path's first units during routing, with a generation-safe flag; exact, but
    +0.9..+2.6 us on the H200.
  - In-layer knob sweeps: no value >= 0.4 us better.
- **A pre-validation harness** for layer candidates (scored + nearby shapes, paired graphs with a null pair).

Details: `notes/decode_layer_contributions.md`. Tools: `tools/decode_layer/`.

## Folder map

- `final/`: the board entry, the final code and FINAL.md.
- `milestones/`: each scored run that set a new best (README.md has the list).
- `kernels/`: our CUDA sources, extracted from the final file.
- `tools/`: our dev, lab, benchmark and profiling scripts. Includes `bench/`, `dev/` and `decode_layer/`.
- `results/`: `submissions.csv` (every judge run) and the judge profiles of the milestone and final runs.
- `notes/`: WORKFLOW.md (how the work was done: agent setup, tools, harness, labs), RESEARCH.md (the full research
  log), MOE_HANDOFF.md, research_frontier.md, h200_lab_results.md, lab_log_extract.md, LESSONS.md, FAILED_IDEAS.md and
  decode_layer_contributions.md.
- `licenses/`: the Apache-2.0 licence and NOTICE for the embedded third-party kernel.
- `archive/`: every other iteration, probe, scratch script and log, plus the Nsight Compute CSV exports, as plain
  files (see archive/README.md).
