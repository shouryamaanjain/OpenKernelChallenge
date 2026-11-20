# b113: replica rows 0-4, cost and benefit on the final tree (helper's report, returned as text; saved by the main thread Nov 19)

**R = 4 is the best choice by these measurements (net -16.4 us per layer, -4.8% of a step at 4 users); confidence:
medium.** The rig's server-level slowdown with replica rows is a rig artefact, not an effect of the rows.

## Kernel table (final tree's op, `plan_replicas` and move rule; recorded real routing at 8 ranks x 32 experts)
Per layer, slowest of the 8 ranks. benefit = R0 time minus the time with the moves applied by hand on the R0 path;
cost = real table minus hand-applied moves; net = R0 minus real table. H100: two runs pooled (60 windows with the
table from conversation 0, 40 windows with another seed and the table from conversation 5). H200 net = 0.72 x benefit
- cost. Per step = 60 layers x H200 net.

| load | R | busiest-rank experts | benefit | cost | net H100 (run 1 / run 2) | H200 net | per step | % of step |
|---|---|---|---|---|---|---|---|---|
| 1 (R0 slowest 73.9 us) | 1 | 6.63 | 6.56 | 0.57 | 6.48 / 5.27 | 4.16 | -250 us | -2.3% |
| 1 | 2 | 6.25 | 10.02 | 0.90 | 9.67 / 8.29 | 6.31 | -379 us | -3.5% |
| 1 | 3 | 6.05 | 11.89 | 1.16 | 10.98 / 10.36 | 7.40 | -444 us | -4.1% |
| 1 | 4 | 5.88 | 13.92 | 1.38 | 12.28 / 12.92 | 8.64 | -518 us | -4.8% |
| 4 (R0 140.4 us) | 1 | 12.40 | 15.49 | 0.97 | 15.11 / 13.65 | 10.18 | -611 us | -3.0% of 20.5 ms (-3.9% of 15.5) |
| 4 | 2 | 11.72 | 20.99 | 1.57 | 20.08 / 18.40 | 13.53 | -812 us | -4.0% (-5.2%) |
| 4 | 3 | 11.27 | 24.61 | 2.17 | 22.23 / 22.77 | 15.55 | -933 us | -4.6% (-6.0%) |
| 4 | 4 | 11.02 | 26.45 | 2.62 | 23.89 / 23.75 | 16.42 | -985 us | -4.8% (-6.4%) |
| 16 (R0 212.0 us) | 1 | 19.77 | 13.15 | 2.46 | 12.17 / 8.45 | 7.00 | -420 us | -1.8% |
| 16 | 2 | 19.00 | 20.29 | 3.22 | 18.78 / 14.52 | 11.39 | -684 us | -3.0% |
| 16 | 3 | 18.55 | 24.26 | 3.94 | 21.63 / 18.36 | 13.53 | -812 us | -3.5% |
| 16 | 4 | 18.20 | 26.67 | 4.72 | 23.52 / 19.58 | 14.48 | -869 us | -3.8% |
| 32 (R0 264.0 us) | 1 | 22.97 | 15.00 | 3.15 | 11.64 / 12.15 | 7.64 | -459 us | -1.6% |
| 32 | 2 | 22.17 | 21.17 | 4.07 | 16.44 / 18.10 | 11.17 | -670 us | -2.4% |
| 32 | 3 | 21.63 | 22.12 | 4.93 | 16.39 / 18.37 | 10.99 | -659 us | -2.4% |
| 32 | 4 | 21.12 | 22.47 | 5.61 | 16.79 / 16.98 | 10.57 | -634 us | -2.3% |

R0: busiest-rank experts 7.42 / 13.68 / 21.18 / 24.12; mean-rank times 47.8 / 101.3 / 172.4 / 217.4 us. Experts moved
per step at R = 1..4: 2.1-4.7 at 1 request, 3.4-8.4 at 4, 3.9-9.6 at 16, 3.5-9.3 at 32.
Spread: repeated rounds agree within 0.4 us; window sampling SE of the net 0.9-2.9 us per entry. Paired R4 - R1 (same
windows, H100): +7.7 +- 1.1, +10.1 +- 1.6, +11.1 +- 1.5, +4.8 +- 2.2 us per layer at 1 / 4 / 16 / 32 requests;
R4 - R2: +4.6 +- 1.0, +5.4 +- 1.3, +5.1 +- 1.0, -1.2 +- 1.7 (R = 2 to 4 tie at 32 users).

## Cost of the machinery
- No separate assign step, no extra launch, no per-step host work: the moves run inside the expert kernel (warp 0
  before its early weight loads in the 8- and 32-token builds; every warp after reading the ids in the 128- / 256-token
  build). R = 0 passes `replica_table=None` to the same build.
- Measured: about 0.18 / 0.37 / 1.65 / 2.45 us fixed at 1 / 4 / 16 / 32 requests plus ~0.09-0.10 us per routed table
  entry (the serial `replica_moves` loop).
- One-time host cost: filling the table at each layer's first lending pass: 7.5 / 10.9 / 15.4 / 20.1 ms per layer for
  R = 1..4 = 0.45 / 0.65 / 0.92 / 1.21 s per server, on one request. R4 over R1 adds 0.76 s once, repaid in about
  3,200 decode steps at 1 user or 2,200 at 4. Memory not measured.

## Server-level A/B: the slowdown is a rig artefact
Three alternations plus an eager-loading pilot; R0 / R1 with the log switch / R1 without / R4; soak seeds 3000, 3003.
Every rig server sits at one of three discrete speed levels for its whole life (A: graph capture 12.3 s, decode 375 ms
per forward; B: 22.7 s, 750 ms; C: 33.1 s, 1,125 ms). Levels: R0: B, B, B (pilot A); R1 with the log: B, B, A (pilot
B); R1 without: A, A, C (pilot B); R4: B, B, B. The b110 pair was R1 at C against R0 at B. The level is visible during
graph capture, before the table exists; at the same level R0, R1 and R4 match within ~1%; in nsys traces NCCL kernels
spinning on the time-sliced card take 96% of each rank's time.
Inside those servers' decode graphs (rig: 4 ranks x 32 experts) the expert kernel behaves as the bench predicts:
slowest rank per layer 241.3 / 227.0 / 221.4 us for R = 0 / 1 / 4 (SE 1.6-1.7), mean rank 208.6 / 209.2 / 211.2 us.

## Measured vs inferred
Measured: all H100 numbers, counts, costs, in-server kernel times. Inferred: the 0.72 H200 scale, x 60 layers, that a
layer waits only on its slowest rank's experts, that the judge's routing and table source behave like the recordings
(five table sources change the R = 4 reduction by only 1.48-1.74 experts at 1 request). The judge's one-row night:
predicted -2.3% / -3.0% at 1 / 4 users; its step reading moves ~5% between nights on unchanged code and acceptance
is printed to 0.1, so it cannot resolve this.

## Tools
No existing file edited. `replica_net_bench.py` (adapted from `rig/bench/decode_replica_op.py`: the tree's
`plan_replicas`, the tree's packer, two alternating banks, CUDA event timing, a "hand" variant, the server's exact R0
path), `replica_counts.py`, `net_table.py`, `robust_analysis.py`, `ab_alt.sh`, `ab_chain.sh`, `decode_intervals.py`,
`nsys_pair.sh`, `nsys_kernels.py`, `nsys_slowest.py`, `main.json`, `robust.json`. Logs: `rig/logs/b113-*`.
The old `decode_replica_bench.py` measured benefit only with a greedier rule and overstated the net (-16.3 / -27.0 us
against -12.3 / -16.8 at 1 / 32 requests for R = 4); its 3-6 us assign estimate was high at 1-4 requests.
