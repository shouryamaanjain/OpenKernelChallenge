"""Batch 59 job 3 (iii), CPU arithmetic: decode replica slots, gain per load net of the assign step, and memory.

Inputs (labels: M measured by the coordinator or this batch, S from the judge's logs via earlier batches, E estimated):
  per-distinct-expert cost of a decode expert call: H200 6.4-7.0 us (M), H100 9.06 us (M)
  busiest-rank expert count per layer and verify step, no replicas -> with replicas popular in ONE other
    conversation's first 16,384 prompt tokens (M, rig/analysis/decode_replica_sources.py; b59/replica_slots{2,4}.log)
  60 NVFP4 MoE layers per step; assign step 3-6 us per layer (coordinator's range)
  verify step time on the judge: 1 user 10.9 ms (S, Batch 51), 32 users 26.5-30.6 ms (S, Batch 36 wall rebuild),
    4 / 16 users interpolated (E)
  decode share of GPU time per load (S, Nov 15 scored run time budget): 62% / 42% / 21-24% / 18-21%
Throughput gain per load = decode share x (saved per step / step), as a time fraction -> tok/s 1 / (1 - f) - 1.
"""
LAYERS = 60
C_H200 = (6.4, 7.0)
ASSIGN = (6.0, 3.0)  # pessimistic, optimistic (separate step); see the loop below for the in-kernel 1-2 us
BUSIEST = {1: 7.36, 4: 14.22, 16: 21.18, 32: 23.99}
WITH = {2: {1: 6.34, 4: 12.86, 16: 19.94, 32: 22.81}, 4: {1: 5.78, 4: 11.82, 16: 18.65, 32: 21.59}}
STEP_MS = {1: (10.9, 10.9), 4: (13.5, 15.5), 16: (20.0, 24.0), 32: (26.5, 30.6)}
SHARE = {1: (0.62, 0.62), 4: (0.42, 0.42), 16: (0.21, 0.24), 32: (0.18, 0.21)}
SLOT_GB = 28.3e-3 * LAYERS  # per slot per rank, all layers
KV_GB, KV_TOKENS = 19.68, 3.60e6  # patch-U judge startup (run 724b81b5)
WORKING_SET = 2.75e6  # Batch 56: live working set at 32 users (tokens)

for ASSIGN in ((6.0, 3.0), (2.0, 1.0)):
    print(f"\nassign step {ASSIGN[1]:.0f}-{ASSIGN[0]:.0f} us per layer")
    print(f"{'slots':>5s} {'load':>5s} {'drop':>5s} {'saved/layer us':>15s} {'saved/step ms':>14s} {'% of step':>10s} "
          f"{'tok/s gain':>11s}")
    for slots in (2, 4):
        for b in (1, 4, 16, 32):
            drop = BUSIEST[b] - WITH[slots][b]
            lo = drop * C_H200[0] - ASSIGN[0]
            hi = drop * C_H200[1] - ASSIGN[1]
            ms_lo, ms_hi = LAYERS * lo / 1e3, LAYERS * hi / 1e3
            f_lo = ms_lo / STEP_MS[b][1]
            f_hi = ms_hi / STEP_MS[b][0]
            g_lo = 1 / (1 - SHARE[b][0] * f_lo) - 1
            g_hi = 1 / (1 - SHARE[b][1] * f_hi) - 1
            print(f"{slots:5d} {b:5d} {drop:5.2f} {lo:6.1f} .. {hi:5.1f} {ms_lo:6.2f} .. {ms_hi:4.2f} {100 * f_lo:4.1f}..{100 * f_hi:4.1f}% "
                  f"{100 * g_lo:+5.2f}..{100 * g_hi:+.2f}%")
print("\nbreak-even assign cost per layer (gain 0 at the low expert cost):",
      ", ".join(f"{s} slots: " + "/".join(f"{(BUSIEST[b] - WITH[s][b]) * C_H200[0]:.1f}" for b in (1, 4, 16, 32))
                + " us" for s in (2, 4)))
per_tok = KV_GB / KV_TOKENS
for slots in (1, 2, 4):
    gb = slots * SLOT_GB
    left = KV_TOKENS - gb / per_tok
    print(f"memory: {slots} slot(s) x {LAYERS} layers x 28.3 MB = {gb:.2f} GB per rank = {gb / per_tok / 1e6:.2f}M KV tokens; "
          f"KV pool 3.60M -> {left / 1e6:.2f}M ({left / WORKING_SET:.2f} x the 2.75M working set)")
