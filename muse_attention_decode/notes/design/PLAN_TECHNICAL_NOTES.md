# Technical findings from the daily plan files (Oct 31 - Nov 4)

The daily plan files mixed scheduling with findings. This is the technical part only; everything here is also traceable in
`../RESEARCH.md`.

## H200 behaviour of the full-attention shapes (Oct 31)
- Per-SM loop ends are uniform on the H200 (no GPC effect). decode16/32 full sit at the memory limit (~4.26 TB/s).
- verify16/32 full: attn8q full-chunk CTAs end at ~85 / ~166 us (0.506 / 0.494 us per 64-key tile); memory alone would
  allow ~78 / ~156 us. Fixed chunks (max_pages / (K C)) leave the last CTA of each request underfilled.
- Balanced split-KV as a forked kernel (attn8b, BAL_GAP): correct and balanced, but ~8-9% slower per tile than attn8q on the
  H200 and a ~7 us C=1 epilogue tail (attn8q ~5.6) -> 3.6-6 us worse. Even overhead-free balancing is worth <= ~0.65%
  (H200 ab90: 1.9 / 5.2 us on verify16 / verify32 full). The design that later shipped (BALQ) keeps attn8q's loops intact.
- Local balance potential with equal lengths (H100): d16f -0.4%, d32f -1.6%, v16f -1.8%, v32f -0.9%.
- Judge-noise artefact: d32f's paired-ratio median occasionally reads ~144-148 instead of ~164 us (+1.7% score in one run).

## Codegen lessons
- Keep loop state provably warp-uniform (derive it from blockIdx / params, or broadcast with __shfl_sync(v, 0)); non-uniform
  loop state cost ~17% in the hot loops.
- Any change to attn8q's consumer function body re-allocates its loop (497 -> 519 / 534 SASS instructions, +2.9 us on the
  H200 even with the new path off). A verify-full sort must leave the consumer code byte-identical.
- Compile-time cluster size and fixed launch facts in the latency-bound instances: ~+1% score (p404 / p406 / p409).
- Launch properties (cluster dims, dynamic smem size, parameter size) are not a lever (scratch/lc/launchcost.py).

## Latency chains measured on the H200 (batch-1 shapes)
- decode1 sliding merge 1.1 us (push issue 0.33, owner merge + store 0.52); verify1 sliding (lean8s) merge chain 1.37 us
  (local merge 0.38, push -> rx 0.63); verify1 full tail 3.8 us; decode1 full tail ~1.6 us + startup 1.66 us.
- decode startup to the first tile ~2.8 us (d16s / d32s / d1f alike): length 0.5 | gathers issued 1.8 | first tile 2.8.
- The decode1-sliding merge is not DSMEM-receive-bound (pre-merge gave nothing); ncu shows cold constant-bank (imc) and
  code (no_inst) stalls dominating the kernel start; merge phases ~11% of warp time.
- The verify-full consumer is not the H200 limit (probe36). verify vs decode gap on a fast node (v16f 88.8 vs d16f 79.6 us):
  sort ~2.2 + softmax ~1.7 + tail ~2.6 us + rest.
- Node variance ~3% on the full shapes; same-code official noise ~2% (batch-1 sliding overhead measurement).
- Score leverage per us of judge time: d1s 2.2%, v1s 1.8%, d1f 0.75%, v1f 0.62%, big full shapes <= 0.16%.

## Consumer and kernel facts
- d16s main loop (attn_kernel decode tile, FX): 474 SASS instructions per tile per warp (F2FP 68, LDS 40, IMAD 45, IADD3 38,
  ISETP 37, ...); the decode-sliding tile is compute-bound at one warp per SMSP.
- Every small-shape kernel (lean1s d1s, lean8s v1s, attn8ys v16s / v32s, attn8y v1f) gathers 64-byte half rows (one KV head
  per CTA).
- 4-warpgroup attn8y is register-bound: 640 threads launch at <= 96 registers (61,440 pool).
- attn8y (128-key tiles for v1f): local L2-hot -1.4 us (-12%) but real-DRAM H100 +0.36 us and H200 +0.18 us -> off.
  The L2-hot proxy overstated both attn8y and attn8ys: do not trust it for v1f / v16s / v32s.
- attn8ys: v16s -0.24 us on the H200 (shipped for v16s only), v32s 0.

## Dead on the H200 (do not retry)
- Direct warpgroup red.add epilogue for attn8q (attn8r: +5..8 us), DSMEM atomics, FP8-MMA tile_l1, forcing 1 CTA/SM for d16s.
- Speculative softmax_h (v400), params reorder (v399), first-tile no-rescale (v401), seq_len broadcast (v410), attn8q CC=2
  instance (+2.7 us), lean8s Hkv / Hq constants (+0.25 us), verify1-full split variants.
- Cluster-launch cost changes, BALQ uniform-loop codegen (v489 Q_UNI), v1f HEADF C=1/2, D1F entries-first, lean8w (f16 wgmma
  verify1 sliding: +0.8 us), d32s C=4/5/6, PM3, ST5.
- Register-resident lean8s, attn8g3 FA3-order consumer (G3_OV), WG start offsets, attn8y early release / single fence /
  4-tile prologue, attn8z (128-key one-head kernel for v16f / v32f: 6-30% slower).
- lean8s WP, lean8s FP8 QK (Q8F), lean1s query-first, lean1s TMA values (VT), decode compute-first, attn8ys EP / GP1.
- Every TLB warm-up (start-of-kernel traffic); lean1s page-table prefetch PTB on d1s (+0.23..+0.34 us).
- Decode-full cross-request balance (perfect balance only -0.6 / -1.2 us), PIPE overlap on top of SPEC, lean batched
  decode-sliding beyond batch 2.

## Designs that were sketched but not built
- BAL done right: pair CTAs (C=2) so each takes halves of every segment, keep attn8q's DSMEM pair epilogue, run attn8q's
  original gatherer / consumer loops for non-switch CTAs; per (request, rank) counters expect F_b + 2 S_b arrivals.
- Dynamic tail donation for decode full: owner-front / thief-back claims on one per-CTA counter, claims prefetched two batches
  ahead, thieves' partials red.add at the end (only if the H200 shows a GPC-structured spread; it did not).
- D1S with 8 warps (16 keys per warp, 4-way in-CTA merge; gathers issued by 256 threads): estimated -0.2 us.
