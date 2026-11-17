# Decode steps beside another request's prefill on one GPU (helper bench, Nov 17)

Bench: `rig/bench/overlap_decode_bench.py` (H100, snap-PL9p kernels, decode graph on its own stream beside
back-to-back prefill layers of 16,384 rows; five full-matrix runs r1-r5 in this directory, `tables.md`).

Answer: with the current kernels overlap is not worth it: at most +2-3% total work per second over serializing,
and each decode step is 2-10x slower.

- Full grids (A, B = A + high-priority decode stream): decode step 6.4 / 10.5 / 15.5 / 19.0 ms alone
  (1 / 4 / 16 / 32 requests) becomes 62 / 68 / 97 / 113 ms (x5.9-9.7); prefill layer x1.14-1.22; combined
  0.96-1.02 of the solo rates, x1.01-1.02 against the measured serialized control. Stream priority changes
  nothing (a running kernel is not preempted). nsys: once started, decode kernels run near solo speed (expert
  kernel 89 us against 73); the extra ~50 ms is waiting for a prefill kernel to end. The persistent expert
  kernel holds all 132 SMs (its CTAs spin until all have started); cuBLAS GEMMs take every SM too.
- Split grids (C / D 66 + 66 CTAs, E = prefill on 100 SMs incl. cuBLAS carve-out and FA3 sm_margin, decode on
  32): real sharing (decode x2.1-4.5) but each side loses more to the split: combined 0.81-1.02, x0.84-1.08
  against serial, 7 of 36 cells >= x1.02, all at 1-4 requests.
- Solo expert grid sweep (prefill ms per layer / decode step ms at 1, 4, 16, 32 requests): 132 CTAs 4.56 /
  6.38, 10.5, 15.4, 18.9; 100 + 32: 5.31 / 13.8, 25.2, 38.5, 48.3; 66 + 66: 6.48 / 7.96, 13.5, 20.4, 25.2.
  Outputs with 16-116 CTAs are bit-identical to 132.
- The card sits at its 700 W cap 89-98% of busy time (SM clock 1,470-1,570 MHz against 1,830 idle).
- `CUDAGraph.replay()` runs on the stream current at replay time (torch 2.14.1, verified); the JIT expert op
  too. Host cost: 0.18-0.21 ms to issue a prefill layer, 0.006-0.014 ms for a replay.
- Traps: two persistent spin-waiting kernels launched normally can deadlock if both are partially resident
  (grids summing to <= 132 make that impossible); the op's scratch must not be shared by concurrent calls.
- Superseded files (first script version, wrong baselines): `split_*`, `default_132_132.*`, `try1.*`,
  `solo_split_*`.
