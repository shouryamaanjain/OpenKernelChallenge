# Batch 47 job C: the plan grid with a time model

**Files:**
- `time_model.py`: rebuilds the bench's 8 windows, checks the loans, first fits;
- `fit3.py`: the donor-term fit;
- `plan_grid_time.py`: the grid.
- Logs alongside.

## The model
**The windows:** `lending_bench.py` (seed 0, routes_prompt_night1, 16,384 tokens) was re-run on the CPU. wt-g's plan
reproduces all 8 windows' loans exactly.

**T1 (your form; numbers from `lending-bench5.out`):**
- t = 0.195 ms + 207 ns x own routes, plus, for a borrower, 0.29 ms + 239 ns x borrowed routes.
- The least-squares fit on window 0's 16 per-rank times gives the same shape: 0.195 ms + 200 ns; borrower
  0.202 ms + 262 ns per borrowed route.

**T2 (`fit3.py`, grid search on window 0's 16 per-rank times plus the 16 slowest-rank times of all 8 windows):**
- t = 215 ns x own + **60 ns x routes lent away** + borrower (0.05 ms + 300 ns x borrowed).
- The donor term says a donor saves only about 155 ns of a lent route's 215. That matches your "donors' ns per
  remaining route rises 5-13%": the lent expert's weight passes stay with the donor.
- F and the borrowed-route rate are not separable with three borrowers: 0.05 ms + 300 ns and 0.29 ms + 239 ns fit
  about equally.
- 300 ns is at the edge of the search grid.

**Fit quality:**
- 156 us rms per rank and 190 us rms on the slowest rank. Per-rank expert mix explains the rest.
- On the 8 bench windows: measured 40.50 -> 34.40 ms (x0.849), T2 40.11 -> 33.38 (x0.832). The model is about 2%
  optimistic.
- **So differences under about 1% between settings are inside the model's error.**

## The grid
Setup: recorded stream, 5,040 layer-passes of 16,384 rows; 2 loans per donor. The figure is the slowest rank's time
with lending over without (lower is better). Single call = job B's aliasing.

| charge | loans | min_moved | T1 two calls | T2 two calls | loans/layer | T1 single | T2 single |
|---|---|---|---|---|---|---|---|
| **512** | **4** | **512** (current) | 0.774 | 0.800 | 3.84 | 0.746 | 0.791 |
| 1024 | 4 | 256 | 0.766 | 0.799 | 3.86 | 0.746 | 0.795 |
| 1024 | 6 | 256 | 0.761 | **0.797** | 4.42 | 0.741 | 0.793 |
| 1024 | 6 | 512 | 0.762 | **0.797** | 4.06 | 0.742 | 0.794 |
| **1400** | **6** | **256** | **0.756** | 0.799 | 4.21 | 0.743 | 0.797 |
| 1400 | 6 | 512 | 0.758 | 0.800 | 3.89 | 0.745 | 0.798 |
| 1400 | 4 | 256 | 0.761 | 0.801 | 3.78 | 0.747 | 0.798 |
| 2048 | 6 | 256 | **0.756** | 0.805 | 3.94 | 0.751 | 0.805 |
| 2048 | 4 | 512 | 0.761 | 0.807 | 3.44 | 0.755 | 0.806 |
| x | x | 1024 | +0.004..+0.010 over the same row at 256 | | | | |

The full table is in `plan_grid_time.log`, including charges 0 and 256.

**Reading:**
- **6 loans is never worse than 4** in any column (better by 0.001 to 0.013).
- **min_moved 256 ≤ 512 < 1024.**
- **The best charge depends on the donor term.**
  - T1 (no donor term) wants 1400-2048: -2.3% of slowest time against the current setting, about -0.10 ms per
    layer, about -6 ms per 16K pass.
  - T2 wants 1024 and gains under 0.5% against the current setting.
  - **(1400, 6, 256) is the robust pick:** best in T1 and within 0.002 of the best in T2.
- **Measure on the H100:** **(1400, 6, 256)** and **(1024, 6, 256)**, against the current (512, 4, 512) in the same
  run. The bench's per-window spread is larger than the differences.
- **With the single call** the best charge drops to 0-512 (the borrower's fixed cost is gone). The gain over the best
  two-call setting is -0.017 (T1) / -0.008 (T2). See `single_call.md`.
