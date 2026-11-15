# Batch 58 jobs 2-3: a cost model for one rank's expert stage, and what it buys the lending plan

CPU only. Data: `rig/logs/expert_cost_samples.npy` (224 rank-stages). Every sample's routing is rebuilt from the
bench's seed; the rebuilt routes equal the recorded ones in all 224 samples.

## Answer first

1. **The spread splits into two parts.**
   - A per-window part: sd 3.2-3.6%. It is a factor common to all 8 ranks of a window. Balancing cannot see it.
   - A within-window part: what the plan sees.
2. **The within-window part is partly predictable, by the kernel's launches.**
   - The route-row build re-streams the weights of every expert a launch touches.
   - A call whose rows pass k × 8,185 by a few hundred rows therefore pays a nearly empty extra launch: about 0.26 ms on
     the H100.
   - Fits cross-validated by window: within-window rms 3.55% (routes) -> 2.64-2.74% (schedule / launch models).
   - Not ≤ 2% overall. It is 1.8% at T = 8K, and 2.05% without the 3 noisiest windows. The rest has no routing
     predictor I could find, and it includes the bench's own noise.
3. **The pass sizes sit right on the boundary.**
   - A balanced rank at T = 16,384 holds 16,384 routes, just past 2 × 8,185 = 16,370. At T = 8,192 it holds 8,192,
     past 8,185.
   - wt-g's plan (routes) leaves 36% (16K) / 40% (8K) of the own calls with a nearly empty last launch (median 388 /
     372 rows).
4. **A launch-aware load fixes most of it**, while staying in integers from the same histogram:
   - the load is routes + 1,024 × ceil(routes / 8,185);
   - min-max acceptance;
   - one extra split candidate per expert.
   - Result: slowest rank -3.5% (16K) and -5.6% (8K) on the H100 model; -2.9% / -4.5% H200-like; -1.0% at 12K; ±0 at
     6K.
   - Diff: `plan_launch.diff` (+1.3 KB).
5. **Job 3 (oracle).** Knowing every rank's unexplained part as well adds only 1.2-1.9% more, and that is an upper
   bound. Stop after the launch-aware plan.

## 1. The bench (rig/bench/expert_cost_fit.py) and what it fixes

- **Inputs:** x, w and the 32 experts' weights are the same tensors for every window of a T. So no data value differs
  between windows; only `topk_ids` changes.
- **Ranks:** all 8 ranks of a window time the same packed weights (`local_start = 32 rank`).
- **Timing:**
  - host wall clock around call + synchronize, best of 5, after one warm-up per rank;
  - the ranks of a window run back to back;
  - the next window is read from an mmap between windows;
  - no clock or power logging.
- **Launch count:** the call always issues ceil(8T / 8,185) kernel launches (17 at 16K, 9 at 8K). The extra ones exit
  at once. This is a constant per T, so every fit below has a 16K term.

## 2. The schedule rebuild (`expert_sched_fit.py`, `expert_class_fit.py`)

Per sample and launch, as the kernel does it (`nvfp4_experts.cuh` `build_order` :394-602, `cta_range_body` :303-387,
the host loop in `nvfp4_experts_launch.cuh` :167-185):

**Launches.** The rank's rows are laid out in token order; launch(t) = first_row(t) // 8,185.

**Per launch:**
- experts are ordered heaviest first;
- n ≥ 9 routes takes the W path: P = ceil(n / 128) passes, nv = roundup16(ceil(n / P)) columns, (512 + 256) / wmt(nv)
  units per pass at `wcost(nv)`;
- n < 9 routes takes the A path: 768 A units at CA = 8;
- per phase, the W units are dealt snake-wise over 132 CTAs, and the A units fill up to tau.

**Features:**
- makespan;
- balanced work;
- W units per variant;
- A units;
- W passes;
- packed items;
- tokens;
- active launches.

## 3. Fits

Total rms / within-window rms / sd of the window means:

| Model | In sample | Leave one window out |
|---|---|---|
| a + b routes (+ 16K) | 5.17 / 3.52 / 3.78 | 5.39 / 3.55 / 4.05 |
| routes + launches | 4.70 / 2.96 / 3.65 | |
| model L: routes + ceil(routes / 8,185) launches + 16K | - / 2.79 / - | |
| makespan + launches + 16K | 4.44 / 2.62 / 3.59 | 4.68 / 2.64 / 3.86 |
| **model S:** W work (units × wcost) + A units + launches + 16K | 4.17 / 2.71 / 3.17 | 4.40 / 2.74 / 3.44 |
| free cost per variant (8) + A + launches + 16K | 4.22 / 3.09 / 2.88 | 4.66 / 3.21 / 3.38 (overfits) |

**Model S** (H100): 77.9 us + 1.275 ns per wcost unit + 16.8 ns per A unit + 41.1 us per active launch + 50.9 us at
16K.

**Model L:** 76.7 us + 180.3 ns per route + 261 us per launch + 74.7 us at 16K. That makes K = 1,448 routes per launch.

**Per T:** makespan + launches gives within-window 1.79% at 8K and 3.09% at 16K. Three noisy 16K windows (4, 5, 0)
carry a few single outliers of +15..+18%. Without them, 2.05%.

## 4. The launch step in the raw data (`diag3.log`)

Residual of the routes-only fit, within window, by the rows in the call's last launch:

| Last launch | n | Residual | Excess |
|---|---|---|---|
| 0-500 rows | 10 | +2.5% | +87 us |
| 500-1,500 | 36 | +2.5% | +77 us |
| 1,500-4,000 | 48 | +1.5% | +52 us |
| 4,000-8,200 | 71 | -1.6% | -63 us |
| one launch | 59 | -1.3% | |

**A nearly empty last launch costs about 150 us more than a full one,** relative to the linear line. That line already
absorbs part of the step. The fits put the full step at about 260 us on the H100.

**Physics:** the extra launch streams every expert it touches, up to 32 × 28.3 MB ≈ 0.9 GB. At about 3.35 TB/s that is ≥ 0.27 ms.

**Rig check, before shipping:** `launch_step_bench.py`, about a minute of GPU.
- It trims one rank's routes across 16,370 and 8,185, with T and the other ranks unchanged.
- Expected (corrected in Batch 59, `b59/step_predict.log`): the extra launch holds the last tokens, which touch
  few experts.
  - Model S predicts +80 us at 16,380 rows (3 experts), growing to about +300 us at 16,970 (18 experts).
  - Model L predicts a flat +260 us.
  - The bench's fit should give about 106 / 82 us per launch if model S holds.
- If the measured curve sits well under model S's, the plan gain below shrinks in proportion.
- The helper was checked on the CPU: it hits the targets exactly, with no duplicate ids.

## 5. The per-window effect: common to all ranks, not predictable from routing

**It is a common factor.**
- The means of the 4 lightest and the 4 heaviest ranks of a window correlate +0.89 (16K) / +0.85 (8K).
- Example: window 15 is +3.4..+6.5% on every rank; window 13 is -4..-9%.
- So it is multiplicative and shared, and the plan cannot see it: in production all ranks of a pass run at once.

**It is not explained out of sample.**
- Correlations: with the layer +0.5 (makespan model), +0.32 (model S, which prices the A path freely); with window order
  +0.17..+0.27; lag-1 autocorrelation 0.30 / 0.59 (the 8K series is blocky: + + - - - - - + + + + +).
- Predicting the window mean from the layer, the order, or both (leave one out) gives an sd of 3.20 / 3.36 / 3.33%,
  against 3.17% for predicting nothing.
- A free per-variant cost fit lowers it in sample (2.88%), but not out of sample.

**Most likely GPU state per block of time.**
- x, w and the weights are identical across windows, so data values cannot drive it.
- What remains is GPU state per block of time (clocks or power, the idle gap of the mmap read), plus a small part from
  the expert-size mix.
- It cannot be settled from these samples.
- **Rerun, if it matters:**
  - time each window twice, in shuffled and then reversed order;
  - log the SM clock and power per rank-call (pynvml);
  - if the offset repeats with the window it is routing; if it follows the time slot it is the bench.
- It does not matter for lending.

## 6. The integer form for plan_loans (`plan_launch.diff`, against wt-g)

The function is wt-g's greedy: same limits, same donor and borrower choice, exact moved routes from the
(expert, row % 8) histogram. Changes:
- **The load** of a rank is its own call's routes + `_LAUNCH_ROUTES` × ceil(routes / 8,185), plus what it borrowed
  (moved + the 512 call charge, as today).
  - ceil(routes / 8,185) is exact except within 7 rows past a boundary, where it may count one launch too many.
  - `_LAUNCH_ROUTES = 1024`; any value from 700 to 2,200 gives the same plans within 0.5%.
- **Two splits per expert:** wt-g's even split, and "cut", the smallest split whose exact routes cover the donor's
  last launch (a `bisect` on the cumsum row).
- **Accept** a loan if max(new donor load, new borrower load) < donor load, and take the lowest such maximum. This
  never moves load uphill. Candidates under 512 routes are skipped, not stopping the plan.
- **The kernel module exposes `LAUNCH_FILL_ROWS`** (it was private).

Diff facts:
- ruff 0.15.1 clean;
- applies to wt-g copies;
- equals the simulated plan in 300 of 300 recorded passes (T = 5K-16K);
- +1,280 B;
- `rig/tests/lending_plan_*.py` need updating, because the loans differ by design.

**Host time:** 297 us against wt-g's 241 us median, on this loaded CPU (+23%). The plan was about 88 us on an idle
host.

## 7. Expected slowest-rank gain

Recorded routing in shard order, v2 limits (2 hosts, 4 lent per donor, 8 loans, 512 floor). Every plan is scored with
model S: H100 fit, and an "H200-like" variant with the A and launch terms × 0.7 (E). `plan_launch.log`, 60 / 40 passes:

| T | No lending | R (wt-g) | Lp (diff) | Lp vs R, H100 | Lp vs R, H200-like | Loans per pass, R -> Lp |
|---|---|---|---|---|---|---|
| 16,384 | 5,599 us | 3,995 | 3,856 | **-3.5%** | -2.9% | 5.2 -> 6.6 |
| 12,288 | 4,358 | 2,989 | 2,959 | -1.0% | -1.0% | 4.8 -> 5.3 |
| 8,192 | 2,926 | 2,180 | 2,058 | **-5.6%** | -4.5% | 4.1 -> 5.4 |
| 6,144 | 2,322 | 1,597 | 1,593 | -0.2% | -0.3% | 3.8 -> 3.9 |

**The plans compared** (`plan_sim.log`, 80 passes per T):
- **L0, the min-max rule without the launch term:** only -0.4% / -1.0%. The gain is the launch term.
- **S, the greedy on model S itself, all splits:** -4.3% / -7.4%. Lp gets about 80% of what a perfect model would.

**Own calls with an extra, nearly empty last launch** (3+ launches at 16K, 2+ at 8K):
- R: 230 of 640 (16K) and 255 of 640 (8K);
- L (all splits, K = 1,448): 8 and 2.

**Lp vs R per pass:**
- 16K: p10 +1.4%, worse in 1 of 60 passes (by 0.1%);
- 6K: 4 of 40 passes worse (worst 3.1%), mean ±0. Greedy myopia.

**Per tok/s:** with Batch 52's ratio of about 0.3% tok/s per 1% of slowest expert time, about +0.9..+1.3% on 8K / 16K
passes on the judge (E). Weight that by the pass-size mix.

**Side effects not in the model:**
- about 1.4 more loans per pass, i.e. 28 MB IPC pulls, overlapped but on NVLink;
- more borrowers hosting 2 experts, so more per-row padding (`b54`).

## 8. Job 3: the oracle

The true cost of a rank's own call is taken as model S × (1 + eps). eps is drawn per rank from the samples'
within-window residuals of model S (sd 2.71%). The oracle plan O runs the same greedy on that true cost.

| T | O vs S (true cost) | O vs R |
|---|---|---|
| 16K | +1.9% mean, p90 +4.2% | +5.3% |
| 8K | +1.2% mean, p90 +3.4% | +8.4% |

**This is an upper bound:**
- eps includes the best-of-5 noise;
- it assumes a rank keeps its eps when its routes change.

So with Lp in place, perfect information is worth ≤ 1-2% of the slowest expert stage, about ≤ 0.3-0.6% tok/s. Not worth
online timing feedback. **Stop here.**

## Files (`research/b58/`)
- `expert_sched_fit.py` / `.log` / `.json`: the rebuild and the first fits.
- `expert_class_fit.py` / `.log` / `.json` / `expert_class_features.npz`: per-variant costs and leave-one-window-out
  checks.
- `diag1.py`, `diag2.py`, `diag3.py` / `.log`: rank and window structure, window features, the raw launch step.
- `plan_sim.py` / `.log` / `.json`: R / L(K) / S / O plans scored with model S and the true cost.
- `plan_launch.py` / `.log`, `plan_launch.diff` (+ `pl/` copies): the shippable form and its gain.
- `launch_step_bench.py`: the rig check (GPU, not run).
