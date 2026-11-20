# Failed and neutral ideas (decode layer)

Ideas that were built and measured but did not make it into the final, grouped by component. "H200" means an in-layer
paired A/B on the judge (two copies of the variant against three identical-code controls, 300 replays); "local" means
the H100 judge replica. Identical-code controls spread 0.6-0.9% per shape, so effects under about 0.3 us are noise.
Details and the exact numbers are in `RESEARCH.md`.

## Cross-cutting lessons

- **Standalone wins rarely transfer in-layer.** On one evening, 10 candidates that each won standalone on the H200
  were A/B-tested in-layer; one transferred. In-layer speed is set by co-residency with the predecessor's tail, the
  successor's pre-wait prefetch and shared DRAM, which standalone probes with a synthetic predecessor miss.
- **H100 results invert on the H200 for consumer-bound kernels.** The H100 is DRAM-bound where the H200 (4.8 TB/s) is
  issue- or consumer-bound: stream-K cost tables, NVFP4 W paths and 6-bit scale packing all ranked differently.
- **In-flight TMA bytes delay everything latency-bound on the same SM.** Loads, fences, polls and atomics queue
  behind an SM's in-flight bulk copies (H200: 48 KB/SM in flight gives 99% of DRAM bandwidth with ~0.5 us flags;
  216 KB/SM gives ~8 us flags). Grid-wide syncs, dynamic work claiming and fused phases inside streaming kernels lost.
- **PDL successors overlap only if they fit beside the predecessor**: registers, shared memory and a matching
  shared-memory carveout configuration. Carveout matching was a real win (QCARVE8, FXS); breaking co-residency
  (bigger rings, more stages) was a frequent loss.
- **L2 prefetch instructions do not stick** (`cp.async.bulk.prefetch.L2`, `prefetch.global.L2`): only real loads
  (one per 32-byte sector, `evict_last`) keep data warm, and those occupy the issuing SM's queue.

## MoE (moe8, T = 1)

| idea | result |
|---|---|
| UPF2: warm the unpooler's 8 MiB in L2 during moe8's routing window | H200 +0.9 us at d1 sliding (both copies) |
| M8BR: z partials via `cp.reduce.async.bulk` (TMA reduce) instead of `red.add.v4` | H200 +0.4..+0.8 us: bulk reduces queue behind the weight stream |
| M8BR2: TMA reduce only for the last unit or last stage | H200 neutral |
| ZD / ZS: reductions straight from the MMA accumulators / pair-merged | H200 neutral |
| No-reduction bound (timing only, wrong results) | -0.7 / -1.0 us: the ceiling for any reduction reshaping |
| NSLOT 2 (72 KB in flight instead of 108 KB) | H200 +1.2 / +1.6 us; NSLOT 4 does not fit in shared memory |
| EU0: producer starts the first TMA before the full tables | H200 neutral |
| M8LF: logits loads before the p TMA | H200 neutral |
| CDRY 3: dry pass on two SM sub-partitions only | H200 neutral |
| moe8 at T = 8 (instead of the T 2-16 A path) | local -5.5% at v1 |
| dynamic unit claiming / dynamic tail | lost: claims queue behind TMA bytes |
| fused unpooler + boundary after moe8 | no gain: the tail is the unpooler's weight load plus one grid sync |
| pre-combining routes before the unpooler | invalid: each expert output is RMS-normalized before the route weights |
| 6-bit NVFP4 block scales (SC6, -2.8% expert bytes) | H200 neutral to negative: the H200 MoE is consumer-bound |

## MoE (T 2-16 A path, XMOE at T >= 17)

| idea | result |
|---|---|
| MPPF / MPPF2: L2-prefetch the first expert units from moeprep / pre-wait in the A path | local +60 us (one SM's TMA issue) / H200 +1.7..+2.6 us |
| MPL2 + packed-scale decode at bucket 16 | H200 +1.5 us at d16 sliding |
| XMOE at T = 16 (instead of the A path) | H200 -3.0% at d16 |
| the A path at T 17-32 (instead of XMOE) | H200 +2.1 us at d32 |
| XMOE cost table for bucket 3 (v32) | H200 +4..+5 us at v32 sliding |
| phase-B cost-table shifts, MoE knob-value re-sweeps | nothing >= 0.5 us |
| our own T > 8 MoE kernel ("moeS") | -23% vs the integrated A path on the H200 |
| an own T >= 16 MoE ("moeh") | shelved at 0.96-0.97 of the A path |

## Attention

| idea | result |
|---|---|
| SPEC (guess seq_len from the page-table width) | removed for integrity (see README); worth at most 0.5 us |
| PKD1F: A7 pre-wait K/V gather at d1 full | H200 +0.5..+0.8 us: competes with the qkv weight stream |
| A7C32: carveout alignment at d32 sliding | H200 noise |
| launch-trigger placement (`_A_LTRIG` 0 / 3, sliding variants) | H200 neutral or worse |
| v16 sliding attention forced to C = 2 | wins only at the scored context length (loses at 20K / 120K): not adopted; H200 +1.5 us anyway |
| G3 batches including 32 (v32 sliding on attn8g3) | local noise |
| lean1s PDL port for d1 sliding | local +1.1..+2.7 us |
| q/k/v-first qkv (attention overlapping the gate rows) | lost: the extra GEMV pays 2-3 us of start-up |

## Dense projections, boundaries, launch chain

| idea | result |
|---|---|
| QCL: T <= 8 qkv as 4-CTA cluster split-K | H200 neutral to +0.7 us |
| OTIER: tiered o-proj unit split beside lean8s | H200 noise edge |
| OFKP: pipelined wgmma waits in the ring o-proj | H200 neutral |
| full OFK o-proj (no split-K) | H200 loses at every T |
| 12-bit compressed o-proj | -0.5..-0.9% |
| pooler L2 warming during attention (real loads / prefetch instructions) | +2.7..+6 us / nothing |
| pooler on raw (pre-norm) data, folding moeprep into the pooler tail | lost (+3 us / -1.35%) |
| no early trigger for the o-proj at full layers | H200 +1.2..+2.0 us |
| fused T <= 8 megakernel (synthetic H200 estimate) | +1-2% at most: dropped |
| knob-value re-sweeps of pre-wait caps, grids and ring selects at every T | nothing >= 0.4 us |
