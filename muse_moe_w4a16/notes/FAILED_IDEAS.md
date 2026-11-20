# Ideas that did not work

Changes that were built, measured and dropped. Numbers are time changes (+ = slower) unless they say "speedup". Where
the result is on the judge's H200 it says so. "Grid 80" means the local H100 run with 80 CTAs, our H200 emulation (see
notes/LESSONS.md, h200-emulation-grid). RESEARCH.md has the details for each.

## Persistent kernel, A path (bs <= 16)

- **Weight and scale compression:**
  - CSC (lossless 4-bit scale nibbles plus exceptions) saved 4.86% of bytes, but the A path is consumer-bound on the
    H200, so the expander work cost more than the bytes saved.
  - The codes themselves are incompressible.
  - CSCL (loader-expanded scales), CSCX (an expander warp), CSC5 and CSCP (STACK 16) were all dead.
- **Restructuring the A loop:**
  - Any code added to the A run loop costs 5-10% (APAIR paired units +3.4..+5.7% grid 80).
  - NCW16 (16 consumer warps): +1.6% on the H200 at E=2.
  - A16S (16 columns per pass for bs <= 32 hot experts): bit-rotted, and lost on the H200.
  - APEK, NPART 8 and ptxas register-usage-level: -0.5..-1.7% at bs8/16. The A loop's schedule is already a good one.
  - NSLOT 5: 0.5-1.35% worse on the H200 (alab21).
- **Start-up:**
  - XFIRST (x slices before weights) and EARLYW: +0.5..+0.9%.
  - AEARLY, APRE (first-unit B prefetch, +1.6..+1.9%), and count-based in-warp variants.
  - Any extra bytes in flight before dependent loads delay them; see sm-response-queue in LESSONS.md.
  - L2-prefetching the first units (EREL / PFL2 / XFAST) cost +9% on the H100 and +12% on the H200.
- **Phase handoff and tail:**
  - FIN2 / FINC (+1.1 / +1.3% H200), FIN1R, CWARM / CWARM2 (dry combine), COMB1P, PFIN (+0.8..+1.7% grid 80).
  - Incremental combine (lab36, +0.7%).
  - PBST (staging x rows) made phase-0 switches slower.
- **Scheduling:**
  - DQ_PER_CTA / DQ1 variants: +-1% noise on the H200.
  - THRESH 8 (A path up to bs 8 only) lost to THRESH 16.
  - W32 (4th weight slot for bs 17-32, ours) was neutral or slightly worse.
  - NMTSH measured 0% in the decode layer, though it had looked like -3.7% in one lab (a per-process artifact).

## D1K (bs 1) and D8K (bs 2-8)

- **Splitting D1K's work:**
  - D1_SUB4 + SUBFIRST (sub-unit barriers): 3.5-5.5% slower.
  - D1_LQ (late-quarter B): x0.957 grid 80 / x0.973 native. The E=2 tail moves but does not shrink.
  - D1_HALFT (half-size final units): timing-only, no gain.
  - D1K 2 CTAs/SM: +28%.
- **Pairing and claims:**
  - D1_PAIR: +12% emulated; the A-path version is dead.
  - Claims ahead (NCLAIM 3): 3-5% worse on the H200 (end-zone reservation).
  - D1_STATIC: +2..+3%.
- **D1K CSC (expander warp):** correct, but +4.5..+5% under grid 80. D1K is consumer-bound on the H200 (NOMMA bound
  -2.4 us at E=2), so byte-saving schemes that add per-unit work lose.
- **Code tweaks:**
  - IMAD.WIDE rotations in the decode: 27% slower.
  - D1_HOIST: neutral.
  - ptxas -O2: neutral.
  - SSPR 32: does not compile (16-replica buffer).
- **D8K at bs 8:** loses to the A path in every configuration (NSLOT / NPART / NRED / NSTATHI / D8_PEK=4, 1.1-3%). It
  wins at bs 2-4 only.

## W path (bs >= 17: our wgmma path, later alygg77's WGS kernel with our patches)

- **Cost tables:** WGS cost-table refits from per-CTA stage sums lost 1.9-6.3% on the H200. A uniform phase-A shift
  of the decode layer's runtime tables did transfer; see the decode-layer section of README.md.
- **Balance and tail:**
  - PBP / PBAW pooled phase-B tail: native -1.4..-2.2%, grid 80 +0.6..+1.3%, and the H200 sided with grid 80.
  - BPERM (phase-B stage order): +0.6..+2%.
  - CTAOF (cold 64-bit divide): neutral.
  - EPI0 epilogue offload: bounded at ~1.3%.
- **Start and transitions:**
  - TRF / XS / EPIPRE / EPISS / FINB16 / OOOB, and a slim external build: all lost on the H200 or locally.
  - XPREP (precomputed routing/gather) saved only ~1 us at d32: the first weight TMA waits on cold i-fetch.
  - WGSDX (phase A without the gather): +30..36% grid 80.
  - GATHC and EFIN 2: won under grid 80, neutral or worse on the H200.
  - XFIRST, XS: +0.1 / +1.0% H200.
- **Registers and pipelines:**
  - SMR (setmaxnreg 112/32; 120 hangs) and deeper wgmma pipelines (any wgmma depth > 1 group makes ptxas serialize
    everything, C7511).
  - A 2-warpgroup WGS was judged not worth it (<= ~1%, multi-day).
- **Unit releases:** XREL (batched phase-A unit releases): +2.2% and spills. XNOREL ceiling ~0 at the kernel end.
- **Final pass:** after the grid barrier it is 2.6-3.1% of W time; FIN2 / FINC / EPISS / FINB16 / PFIN all lost.
- **Ring depth:** W32 deeper ring +0.7..+1.7% grid 80; SHPB shared phase code +0.2..+3.4%; ONESTAGE spills.
- **Others:** GS4MAX (+1.5% emulated), RBN 3, JOBC, PBRT, CSC on the consumer side.
- **FWARM** (dry run of the final pass at the barrier): ~1% on W shapes for this problem, but not applicable in the
  decode layer, whose external finisher does the final pass.

## Whole-kernel ideas

- **SF1 (slice-fused kernel, no W13 -> W2 handoff):** lost to its own y-reduction tail.
- **fused1.py (fused small-batch kernel):** 54 vs 38 us on d1x3.
- **Fat/skinny time-sharing on one SM:** refuted.
- **DSMEM push bypass:** pushes queue behind the receiver's in-flight bytes, same as loads.
- **FP8 activations:** not allowed by the rules (activations stay BF16 where SGLang keeps BF16), so not pursued.
- **L1 prefetch:** prefetch.L1 / cp.async.cg do not fill L1 on sm_90; ld.ca and cp.async.ca do.

## Decode-layer MoE (muse_decode_layer)

- **MPPF:** moeprep L2-prefetches each A-path CTA's first units from one SM. 60-64 us slower: one SM's TMA engine
  serializes ~14 MB.
- **MPPF2:** the A-path CTAs wait for a per-call flag before their PDL wait and prefetch their own first units.
  - Version 1 (last-arriver flag) was -1.1..-3.5 us locally.
  - Version 2 (generation-tagged ids, no fences) was neutral locally.
  - On the H200 it was +0.9..+2.6 us worse.
  - build_order's early TMA already hides the first unit's latency behind the A path's setup.
- **MOENEW at the T 9-16 build (PACKSC + MPL2):** +1.5 us at d16 sliding on the H200, so it is kept for T <= 8 only.
- **Knob values:** A-path knob sweeps found nothing >= 0.4 us. The apparent +4..+10 us from a smaller A-path grid was a
  timing artifact of multi-graph sweeps.
- **Cost tables:** the T=256 cost-table shift lost on the H200 (+4..5 us) although the H100 favoured it.
