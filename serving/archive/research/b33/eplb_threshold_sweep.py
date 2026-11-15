"""Batch 33: the recorder's window balancedness (what --eplb-min-rebalancing-utilization-threshold compares) per check,
and the rebalances a threshold lets through, interval 8 / buffer 8. CPU only."""
import importlib.util
import numpy as np
import torch

spec = importlib.util.spec_from_file_location("sim", "/work/serving/research/b33/eplb_cost_sim.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
torch.set_num_threads(4)
counts = S.chunk_counts(["routes_long_place1", "routes_long_gen1"])
PASS_S, SHARE = 0.69, 0.42
base, ev0 = S.run(counts, 8, 8, 0.0, 0)  # never rebalance (cap 0) but record the window balancedness at each check
print("no rebalancing, window balancedness at each check:", [round(e["balancedness"], 3) for e in ev0])
_, ev1 = S.run(counts, 8, 8, 0.0, 1)
print("after one rebalance at pass 8:             ", [round(e["balancedness"], 3) for e in ev1])
b0 = base.mean()
nb = ((1 - SHARE) + SHARE * base / b0).sum() * PASS_S
for thr in (0.66, 0.68, 0.70, 0.72, 0.74):
    ratios, events = S.run(counts, 8, 8, thr, None)
    comp = ((1 - SHARE) + SHARE * ratios / b0).sum() * PASS_S
    st = [sum(S.stall_s(e, f, pl, bw) for e in events) for f, pl, bw in ((0.05, 0.002, 300e9), (0.08, 0.0035, 180e9), (0.12, 0.006, 100e9))]
    moved = [e["at"] for e in events if e["moved"]]
    print(f"threshold {thr:.2f}: rebalances at passes {moved} | ratio mean {ratios.mean():.3f} | compute {100 * (comp / nb - 1):+5.1f}% | net "
          f"{', '.join(f'{100 * ((comp + s) / nb - 1):+5.1f}' for s in st)}%")
