# BALQ: balanced verify16/32 full on attn8q (5th balance attempt, Nov 1)

Why: verify full is consumer-bound on the H200; fixed chunks (max_pages / (K C), 128 CTAs) leave each CTA's work at
the longest request's share (10.75K keys for b16 vs a balanced 9.7K over 132 CTAs): est. -8.8 us (v16f), -17 us (v32f),
~2.5% of score before overheads. Decided by probe32's equal-lengths column (H200).

Previous failures (do not repeat): attn8b/v392 forked loop ~20% slower per tile (segment state in the hot loop, spills);
v431 BAL: +14% per tile codegen, ~5 us switch penalty, C=1 epilogue +5 us. attn8q smem is full (~227 KB).

## Assignment (device-side, every CTA computes it from seq_lens; no host branching)
- Tiles per request nt_r = ceil((s_r + 8) / 64); prefix sums over requests (B <= 32: one warp, shuffles).
- 66 clusters (C = 2, 132 CTAs; grid.y = NCL from the host = caps-limited). Cluster ci covers global tiles
  [ci*tpc, min((ci+1)*tpc, T)), tpc = ceil(T / NCL).
- A cluster range holds at most 2 requests when every nt_r >= tpc (else: fall back to the fixed path -- uniform
  branch, all CTAs agree). Segments: optional pre-segment A = tail of r_a, primary P = last request in the range.
- Halves: CTA rank k takes the k-th half of each segment's tiles (so both CTAs of a cluster share segment requests and
  the cluster DSMEM merge works for P).

## Per CTA
- Prologue: Q rows of r_A -> Q8 (as now); Q rows of r_P -> fp8 into the gates area gs (8 KB at C = 2) for the switch;
  new K/V rows of the request whose end lies in this CTA's tiles (only A's second half or a P that ends the request).
- Gatherer: one loop over the CTA's nA + nP tiles; tile -> (request row of the page table, position).
- Consumers: segment loop {qf from Q8 / gs; reset o, R; the unchanged tile loop over own-parity tiles; after A: flush}.
  Flush A: each consumer WG red.adds its 64 rows (o * 2^(R/8 - OFFSET) per row half, l) into gpart[r_A]; then
  red.release on doneA[r_A] (one per CTA after a 512-thread consumer barrier).
- Epilogue for P: as now (push, owner merge, red.add, arrive_last on counter[r_P][rank] with K_P = #clusters whose
  primary is r_P); gates of r_P loaded (cp.async into gs) at the start of the epilogue. The last arriver additionally
  waits (acquire spin) for doneA[r_P] == #flushing CTAs of r_P (2 if some cluster has A = r_P, else 0), then finalizes.

## Counters / buffers
- counter[B][ngrp][C] (arrive_last, self-resetting) + doneA[B] (reset by the finalizer). gpart[B][128][PSTR] as now.
- K_P and the flusher count per request are computable from the same prefix sums by every CTA.

## Risks
- Consumer loop codegen (104 regs): segment loop must not add live registers inside the tile loop.
- Gatherer at 64 regs: the tile -> (row, pos) mapping must stay cheap (precompute two bases).
