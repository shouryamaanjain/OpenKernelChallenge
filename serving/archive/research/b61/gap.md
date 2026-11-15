# Batch 61 job 1: where the other half of route rows v2's gain went

**Labels:** M = computed from your logs on the CPU; V = read in source; E = estimate.

**Scripts:** `gap_split.py` / `.log` and `gap_windows.py` / `.log`.
- Each call of `launch_size_bench.py` (the same 8 windows × 8 ranks per T, seed 0, contiguous windows) is rebuilt on
  the CPU and checked against your arrays (T, rank, local rows).
- Model S (b58, H100) is evaluated for the old layout (fill 8,185) and the new one (fill 20,473; grouping rows by
  expert leaves the per-launch counts unchanged).

## Answer first

1. **The per-call pattern matches model S once each window's common offset is removed** (M). Measured ratio minus S's
   ratio, in points:

   | Calls (old -> new launches) | n | Raw | After removing each window's mean |
   |---|---|---|---|
   | 16K, 1 -> 1 | 2 | +7.3 | +1.3 |
   | 16K, 2 -> 1 | 33 | +2.1 | **-0.8** |
   | 16K, 3 -> 1 | 19 | +3.3 | **+0.9** |
   | 16K, 3 -> 2 | 7 | +1.3 | -0.3 |
   | 16K, 4 -> 2 | 3 | +9.0 | +2.9 |
   | 8K, 1 -> 1 | 31 | +2.2 | **-0.4** |
   | 8K, 2 -> 1 | 33 | +3.0 | **+0.3** |

   Inside a window, the one-launch calls and the merged calls differ by what S predicts. At 8K, multi-launch calls gain
   9.6% against the one-launch calls of the same window in every window (-8.0 to -11.7 points), and S says 10.3%.

2. **The missing part is a per-window offset between the two runs:**
   - 16K window means: +2.7, +0.5, +3.4, +0.7, -0.5, +9.4, +4.7, +2.0 points;
   - 8K window means: +1.9, +3.1, -2.5, -1.9, +5.1, +6.8, +5.2, +3.1 points;
   - mean about +2.5, spread about ±3.
   - The old build was timed at 17:58 and wt-j at 18:26, in separate runs.
   - The offset is shared by every call of a window, one-launch calls included, and it varies from window to window.
     That is the same ±3-5% window effect b58 found inside a single run (GPU state per block of time).
   - "One-launch calls are 2-7% slower" is that offset: 8K mean 1.022, window-mean sd 0.033, within-window sd 0.021.
     Window 5 at 16K (+9.4) was also b58's noisiest window.

3. **Part of it may still be systematic.** A uniform +1..2% per-call cost of the new code would look the same in two
   separate runs. The source shows no clear candidate (below). Only an interleaved A/B can split the two.

4. **The heavy 4 -> 2 calls (25.5-26.6K rows, n = 3, windows 4-5) are the only group still short after removing the
   offsets (+2.9 points).** Too few and too noisy to act on. They set the "slowest rank of a window" metric at 16K
   (-2.3%), which is why that metric looks worst.

5. **Lending (your correction):** -3.8% with and without lending. It is two separate runs as well, so the same offset
   applies.

**Run first** (about 4-8 min, no code change). Interleaved processes, each pair in both orders:
- **M1:** wt-j `--maxm 8192` against wt-j `--maxm 20480` (`launch_size_bench.py` already patches MAXM; the scratch stays
  at 20,480 rows, so both sizes run on identical code and scratch). A B A B, 4 × about 1 min. This is the pure
  launch-size gain. A-vs-A gives the run noise.
- **M2:** snap-V4 against wt-j `--maxm 8192`, A B A B. This is the cost of the new code at equal launch size. One-launch
  calls should come out equal. A consistent +1..2% here is real and points at the combine / layout (below).
- **M3:** time window 5's 8,080-row rank (16K; 2,004 -> 2,357 us, +17.6%, for an identical launch) 20 times in each
  build and print every time. b58 found the same call +16% off model S in its own run. If the times are bimodal, look
  at the copy parity (copy 1 now starts 168 MB in) or a stalled poll.

## Candidates for a per-row cost that grows with rows per launch (read in wt-j; ranked by plausible size)

| # | Candidate | What the code shows | Size (E) | 1-minute check |
|---|---|---|---|---|
| 0 | **Not a kernel cost: separate-run offsets** | above | 2-3 points on average | M1 / M2 |
| 1 | **Combine through row lists** (expert-grouped z rows, random 8 KB rows per token, one-token-ahead prefetch) | Per token the same chain as V4: row list (8 ints, two tokens ahead), cp.async of each route's z slice, poll, an 8-warp `bar.sync`, write. Rows are read whole (1 KB per warp), so coalescing is unchanged; only DRAM row locality between a token's 8 rows is lost. It applies to every call, not by launch size. | ≤ 0.5-1% of a call (the combine is about 5-10% of a call: 124 tokens per CTA at 16K) | M2's one-launch calls. Or stamp `gtime()` at combine start / end per CTA into ctrl words under a debug flag |
| 2 | **Token-tile packing in 32 readiness blocks** (2.5× larger at 20K) | One helper warp per CTA packs 1.31M items (311 rounds) at 20K rows. The first W13 units wait for block 0 (about 10 rounds, about 5-10 us against 2-4). Afterwards packing (about 66 routes/us) outruns the W13 consumers (about 10 routes/us) | +3-6 us per launch, about 0.1-0.2% | build with `XBLOCKS` = 80 at 20K (or `pack_rounds_per_block` = 4) and compare |
| 3 | **Mid-call sentinel restore** | Per call the same bytes as before (a launch restores the previous launch's used rows, now `S.off[NEXP]`). It runs after packing on the same helper warp, at one row per poll, about 40-60 us per CTA, inside a 2-4 ms launch. The CTA waits for it only at exit. | about 0 inside large launches; up to about +50 us on a short call that follows | time an 8-token call right after a 16K call against V4 |
| 4 | **W13 -> W2 handoff with 2-3× more units per phase** | W2 of expert e waits for all of e's W13 passes (`ready1` at NMT1 × passes). Heaviest-first snake ordering puts those W13 units at the start of phase 0, so they finish early. One handoff per call instead of 2-4 is a gain, which S counts in its launch term. | no cost found | - |
| 5 | **`cta_range` balance with up to 160 passes per expert** | More units per phase make the relative imbalance smaller | no cost found | - |
| 6 | **L1 / L2 warm-ups** | `touch` prefetches 3 inter rows per first phase-1 expert (fixed). L2 working sets (inter tiles, z) exceed 50 MB at both sizes (67 MB vs 168 MB), and each pass's tile is read from HBM once either way | about 0 | - |
| 7 | **Path changes at `S.cnt >= WMIN`** | Experts below 9 rows in an old launch go to the wide path. S counts that (the A units vanish) | in S | - |

**A deeper reason the 4 -> 2 calls may fall short (E, weak).**
- A 25K-row rank has hot experts with 2-3K rows. In one 20K launch such an expert runs 16-24 passes in a single phase.
- S prices passes linearly. A phase holding one expert's 1,500 W13 units on every CTA is outside its data.
- Check: the M3-style 20-repeat timing of the 26,558-row call (window 4) in both builds.

## What this means for the gain
- **Measured** (mean over windows): -4.9% at 16K and -3.9% at 8K.
- **With the per-window offset removed:** about -7..-8% at 16K and -6.5..-7% at 8K, i.e. close to S once each
  window's run state is shared.
- **The true value lies between those two pairs of numbers.** M1 settles it in about 4 minutes.
- **For the plan / lending results**, measure wt-j with and without lending in interleaved A/B too. Today's -3.8%
  comes from separate runs.
