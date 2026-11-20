# Claude's own phase-1 view (written Nov 18 ~20:05 UTC, BEFORE reading Astra's phase-1 answer)

For phase 2 of the thread: Astra reads this only after it has given its own answer.

## 1. Where the time goes (my model; calibrated on the Nov 17 scored run, rechecked against Nov 18)

| load | first-turn wave | later-turn prefill | decode | what sets it |
|---|---|---|---|---|
| 1 user | 25% | 8% | 60% | decode step ~10.5 ms (8 rows), 62 layers x ~160-180 us latency-bound |
| 4 users | 33% | 14% | 52% | decode batch 3.4, step ~12 ms; later-turn passes ~88 ms each, one request at a time |
| 16 users | 50% | 19% | 30% | wave of 16 x 74K rows; decode batch ~13 |
| 32 users | 60% | 12% | 27% | wave ~70 s (TTFT first p90 72 s); decode batch ~22 |

Score elasticities: wave 0.60, decode 0.49 (fixed cost per step 0.34), later-turn 0.17. Load points: 32 users 0.49,
4 users 0.45, 16 users 0.23, 1 user 0.10 (stock's 1-user speed falls between our 1- and 4-user points).

## 2. Floors as I see them

- **Wave**: energy. All 8 cards sit at the 700 W cap; ~29 PFLOP per GPU at ~1.02 J/TFLOP is ~43 s against ~55-60 s
  today. The gap is (a) time a rank is not on tensor cores: exchanges not hidden behind another part's work,
  memory-bound stages (norms, route sort, gathers), host gaps between passes; (b) rank imbalance of the expert
  stage (slowest / mean 1.23 after lending) with ranks coupled at every exchange; (c) attention over the long
  context in the 16 full-attention layers (~11%, at FA3's speed: I count it as floor). Largest gap in score terms:
  wave, up to ~+13% at the energy floor; nothing I know reaches more than a third of that.
- **Decode step**: latency, not compute. Per layer: four cross-rank collectives (~14 us each), the expert stage on
  the busiest rank (weight streaming: ~4.3 distinct experts x 28 MB each for a 1-request step), QKV, o_proj, router,
  attention, glue. A marginal row is NOT free at low batch: it touches more distinct experts (weights streamed per
  expert), which is why token trees and longer blocks lost. The published megakernel for this model (GB300, batch
  1) goes 12.9 -> 5.9 ms per step with in-kernel cross-GPU polling: that is the visible ceiling (about -40% of the
  step, ~+16% score) and it does not fit 400 KB.
- **Later-turn pass** (753 rows, ~85 ms): experts ~31%, two replicated projections ~20%, all-reduces ~18%, attention
  13%: no single fat piece; floor maybe 35-40 ms.

## 3. My ideas, ranked (what I would say if asked the same question)

Class A:
1. The frozen candidate as is: decode replica rows R = 3-4 (+1.6-1.9%), bit-identical JIT RMSNorm (+0.5%),
   `/generate` fast path (+0.5%), drafter fc whole per rank + lower thresholds (+0.3-0.6%), sync default (+0.15%).
2. Layout by the checks' readings (three 16,384-row parts if Delta >= +0.5%).
3. Nothing else that I trust: every flag has been swept by model or judge; 179 bytes buy nothing I can validate.

Class B (bold):
1. **Two-branch verify: the drafter's chain plus a request-local lookup chain**, rows shared where the chains agree,
   a tree mask in the verify attention, the accepted branch's KV rows kept. Old replay: lookup instead of the draft
   +2.9% tokens per step; a hindsight oracle of the two "+14%" (I have not re-derived what the 14% is relative to).
   Lossless by construction under greedy verification. Cost: extra rows only where the chains diverge, but those
   rows touch more experts. Up to ~+6% score if the 14% is per step overall.
2. **Work nothing reads**: the last layer's attention output and FFN for rows other than each sequence's last, and
   the drafter's context for rows older than its window: ~-3.6% of the wave (+2.2%). Built (two trees), blocked on
   how the rule "no skipped work beyond stock" is read; the user decides.
3. **Fused decode layer** (megakernel direction) within bytes: one persistent kernel per rank already runs the
   experts; pulling QKV, o_proj and the router into it and replacing the four collectives by polled IPC slots.
   Ceiling ~-30% of a step. Too large for the byte budget.
4. **Balance the wave to the mean**: split a hot expert's rows between its owner and a borrower instead of lending
   whole experts (1.23 -> ~1.05): -3..-4% of the wave.
5. **Later-turn passes merged with verify steps** (one forward for both): closed for complexity (graph buckets,
   worker restructure); ceiling ~+3%.

## 4. What I think I am assuming without proof

- That the judge's H200s behave like my H100 at the power cap (never measured there).
- That the three-part layout's gain survives the cap (timeline model says -6.6% of the wave; tonight tests it).
- That the judge reads memory as peak over the run of `nvidia-smi`-like samples (calibrated on three anchors only).
- That acceptance (~4.0) is a property of the drafter + traffic and not of anything in our patch.
- That the 4-user check predicts the 4-user rung of a scored run within ~2% (checks read ~1.9% low).
