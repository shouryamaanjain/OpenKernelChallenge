# Batch 59 job 1: launch layouts scored with model S (and model L)

**Labels:** M = model on recorded routing, E = estimate.

**Setup** (`layouts.py`, log `layouts.log`):
- recorded routing in shard order, 60 passes at 16K / 8K and 40 at 12K / 6K;
- the v2 plan's loans (R), or none, or the launch-aware plan (Lp) with `_LAUNCH_ROWS` = the layout's fill;
- scores: the slowest and the mean rank's expert stage (own call + borrowed call).

**Models:**
- **S:** H100 fit from b58: 77.9 us + 1.275 ns per wcost unit + 16.8 ns per A unit + 41.1 us per active launch + 50.9 us
  at 16K.
- **S H200-like:** the A and launch terms × 0.7 (E).
- **L:** 76.7 us + 180 ns per route + 261 us per launch. It cannot see the sort.

## Slowest rank vs today (layout a, same plan), S H100 / S H200-like / L

**With the v2 plan's loans (R):**

| Layout | 16,384 | 12,288 | 8,192 | 6,144 |
|---|---|---|---|---|
| a today: token order, fill 8,185 | 4,001 us | 2,980 us | 2,186 us | 1,587 us |
| b fill 12,281 (X2) | **-5.0 / -4.3 / -1.4%** | **-1.0 / -1.1 / -6.4%** | **-9.6 / -7.9 / -2.4%** | 0 |
| c1 fill 16,377 | -5.7 / -5.1 / -6.5% | -7.7 / -6.5 / -7.9% | -9.6 / -7.9 / -2.4% | 0 |
| c2 fill 20,473 | -10.7 / -9.2 / -7.3% | -7.7 / -6.5 / -7.9% | -9.6 / -7.9 / -2.4% | 0 |
| d sorted by expert, cut every 8,185 | -8.9 / -7.7 / 0% | -6.2 / -5.4 / 0% | -8.3 / -6.8 / 0% | 0 |
| d2 sorted, cut every 12,281 | -9.7 / -8.4% | -6.7 / -5.7% | -9.6 / -7.9% | 0 |
| a + Lp (b58's plan) | -3.4 / -2.8% | -1.4 / -1.2% | -4.9 / -4.2% | +0.7% |
| **e = b + Lp (fill 12,281)** | **-6.2 / -5.4 / -2.1%** | **-4.9 / -4.1 / -5.4%** | **-9.6 / -8.0 / -2.4%** | +0.1% |
| c1 + Lp | -9.0 / -7.8% | -7.7 / -6.6% | -9.7 / -8.0% | 0 |
| c2 + Lp | -11.0 / -9.5% | -7.8 / -6.6% | -9.7 / -8.0% | 0 |

**Mean rank, same plan:**
- b: -3.2% (16K), -3.3% (12K), -5.0% (8K);
- d: -6.2 / -5.0 / -4.0%;
- c2: -7.9 / -6.3 / -5.0%.

**Without lending** (slowest, S H100):
- b: -4.2 / -4.9 / -5.1 / -7.2%;
- c1: -6.3 / -5.4 / -8.1 / -7.8%;
- c2: -7.0 / -8.4 / -8.3 / -7.8%;
- d: -8.3 / -8.1 / -6.6 / -6.2%.

**Own-call launches with R**, as a histogram over 1 / 2 / 3 launches:
- 16K: a 21 / 281 / 178; b 110 / 370 / 0; c2 480 / 0 / 0.
- 8K: a 275 / 205; b 480 / 0.
- 12K: a 59 / 261; b 197 / 123.

## What it says

**1. X2 (b) pays most at 8K and moderately at 16K.**
- At 8K, every own call becomes one launch: -9.6% (H100), -7.9% (H200-like).
- At 16K, three launches become two: -5.0 / -4.3%. The second launch still holds 4-5K rows and re-streams the experts
  it touches; only the near-empty third launch goes.

**2. X2 moves the trap to 12,288.**
- A balanced rank at T = 12,288 now sits just past the new boundary (12,281): b gives only -1.0% there.
- **The rule:** any fill below the largest post-plan rank load leaves a near-empty launch. Fill = MAXM - 7 is below T
  whenever MAXM = T.
- Hence c1 (MAXM 16,384) at T = 16,384 gives only -5.7% without the plan.

**3. The launch-aware plan still adds where a balanced rank sits just past a boundary.**
- With b: -1.2 points more at 16K and -3.9 points at 12K; nothing at 8K / 6K.
- With c1: -3.3 points at 16K (to -9.0%).
- **The two are complements, not alternatives:** e = b + Lp gives -6.2 / -4.9 / -9.6 / 0%; c1 + Lp gives
  -9.0 / -7.7 / -9.7 / 0%.

**4. Expert-sorted rows (d) at today's fill: -8.9 / -6.2 / -8.3%** (H100), about b + Lp.
- Model S over-predicts the sort's own gain: busiest rank of contiguous 16K windows, x0.920 predicted against x0.936
  measured on Nov 14 (209.7 / 224.1 ns per route).
- So take about 1.5 points off d's numbers.
- d needs every route's z kept until a separate combine: up to 1 GB static by the Nov 14 note. That cost is not in the
  model.

**5. Model L disagrees in size** (-1.4% for b at 16K, -6.4% at 12K), because it charges a flat 261 us per launch
whatever the launch touches. Model S charges by touched experts and passes, which is the physics. L is only a sanity
bound, and blind to the sort.

## How far the model can be trusted beyond 8K-row launches

**Fitted on:**
- 224 samples, all route-row launches of ≤ 8,192 rows, H100;
- within-window rms 2.7%.

**In range:** the per-unit costs (W units by variant, A units). Per-launch expert counts of 300-1,000 routes already
occur in the samples for hot experts. A 12K launch's ~384 routes per expert (P = 3) is inside the data.

**Not in the data:** costs that grow with launch size and sit inside the fitted 41 us per launch.
- Every CTA builds the full pair lists over all rows (warps 1-7).
- X2 would read each row's expert from global memory, three times.
- The token-packing readiness is cut into XBLOCKS = 32 blocks per launch, so blocks get 1.5× coarser at 12K.
- If these add, for example, 5-15 us per 12K launch, b loses 0.1-0.4 points at 16K: small next to its 5%. That is an
  extrapolation (E).

**c1 and c2 are upper bounds.** They need about 8 KB / 16 KB of shared memory that is not there, and the same caveats
grow with them.

**Biggest open question: the launch term itself.**
- The model says a tail launch costs 41 us plus about 13 us per touched A expert.
- The rig step bench (`b58/launch_step_bench.py`) measures exactly that. Its per-point predictions are in
  `step_predict.log`.
- **Correction to b58:** the bench's tail holds the LAST tokens, which touch 3 -> 18 experts over the sweep. Model S
  predicts +80 us at the first point past each boundary, growing to about +300 us. Model L predicts a flat +260.
- The fit printed at the end should give about 106 (16K) / 82 (8K) us per launch if S holds.
- If the measured curve is lower than S's, scale every launch-driven gain above by measured / predicted excess.
  That covers b, c, Lp and most of d.
