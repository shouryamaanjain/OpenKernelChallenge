"""Batch 33: extra policies for eplb_cost_sim.py (same stream and cost model). CPU only."""
import importlib.util
import numpy as np
import torch

spec = importlib.util.spec_from_file_location("sim", "/work/serving/research/b33/eplb_cost_sim.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
torch.set_num_threads(4)
counts = S.chunk_counts(["routes_long_place1", "routes_long_gen1"])
PASS_S, SHARE = 0.69, 0.42
base, _ = S.run(counts, 10 ** 9, 8, 1.0, None)
b0 = base.mean()
nb = ((1 - SHARE) + SHARE * base / b0).sum() * PASS_S
for name, it, buf, thr, cap in [("interval 4, at most 1", 4, 4, 1.0, 1), ("interval 4, at most 2", 4, 4, 1.0, 2),
                                ("interval 4, at most 3", 4, 4, 1.0, 3), ("interval 6, at most 2", 6, 6, 1.0, 2),
                                ("interval 8, at most 1", 8, 8, 1.0, 1), ("interval 12, at most 2", 12, 12, 1.0, 2),
                                ("interval 4, buffer 4, threshold 0.80", 4, 4, 0.80, None)]:
    ratios, events = S.run(counts, it, buf, thr, cap)
    comp = ((1 - SHARE) + SHARE * ratios / b0).sum() * PASS_S
    st = [sum(S.stall_s(e, f, pl, bw) for e in events) for f, pl, bw in ((0.05, 0.002, 300e9), (0.08, 0.0035, 180e9), (0.12, 0.006, 100e9))]
    moved = [e for e in events if e["moved"]]
    print(f"{name:40s} ratio mean {ratios.mean():.3f} first 16 {ratios[:16].mean():.3f} rest {ratios[16:].mean():.3f} | rebalances {len(moved)} "
          f"| compute {100 * (comp / nb - 1):+5.1f}% | net {', '.join(f'{100 * ((comp + s) / nb - 1):+5.1f}' for s in st)}% | slots {[e['slots'] for e in moved]}")
print(f"no rebalancer: ratio mean {base.mean():.3f} first 16 {base[:16].mean():.3f} rest {base[16:].mean():.3f}; first wave {nb:.1f} s")
