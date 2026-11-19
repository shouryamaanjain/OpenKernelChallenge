"""b113: K x load table from replica_net_bench.py's json: benefit, cost, net per layer (H100 measured and H200-scaled)
and per decode step (x 60 layers) as % of the judge's step.
    python3 research/b113/net_table.py research/b113/main.json [scale=0.72]
H200 model: benefit (fewer experts streamed) scales with streaming time (x scale); the machinery cost is warp-0 latency
before the first weight load (clock-bound), kept unscaled. Bounds: scale 0.70..0.78.
"""
import json
import sys

import numpy as np

STEP = {1: (10.8, "10.8"), 4: (15.5, "15.5 fwd"), 16: (23.0, "23"), 32: (28.0, "28")}
STEP_EQ4 = 20.5
LAYERS = 60

d = json.load(open(sys.argv[1]))
scale = float(sys.argv[2]) if len(sys.argv) > 2 else 0.72
print(f"H200 scale {scale} on benefit, cost unscaled; {LAYERS} layers per step")
print("load | K | busiest experts | benefit us (H100) | cost us | net us H100 [rounds] | net us H200 | per step us H200 | % of step")
for nreq, r in sorted(d.items(), key=lambda kv: int(kv[0])):
    nreq = int(nreq)
    off = np.mean(np.array(r["slow_rounds"])[:, r["names"].index("off")])
    print(f"B={nreq:2d}: off slowest {off:.1f} us, busiest experts {r['dmax']['0']:.2f}")
    for K, v in r["K"].items():
        ben, cost, net = np.mean(v["benefit"]), np.mean(v["cost"]), np.mean(v["net"])
        net200 = scale * ben - cost
        step_ms, lab = STEP[nreq]
        pct = 100 * LAYERS * net200 / (step_ms * 1e3)
        extra = f", {100 * LAYERS * net200 / (STEP_EQ4 * 1e3):.2f}% of the 20.5 ms step-equiv" if nreq == 4 else ""
        lo = 100 * LAYERS * (0.70 * ben - cost - 2 * v["net_se_windows"] * 0.72) / (step_ms * 1e3)
        hi = 100 * LAYERS * (0.78 * ben - cost + 2 * v["net_se_windows"] * 0.72) / (step_ms * 1e3)
        print(f"   K={K}: busiest {r['dmax'][K]:.2f}, moved {r['moved'][K]:.1f} | benefit {ben:5.2f} | cost {cost:4.2f} "
              f"(fixed never-off {np.mean(v['fixed_mean']):.2f}) | net {net:5.2f} [{min(v['net']):.2f},{max(v['net']):.2f}] "
              f"se_win {v['net_se_windows']:.2f} | H200 net {net200:5.2f} | step -{LAYERS * net200:4.0f} us | "
              f"-{pct:.2f}% of {lab} ms (range {lo:.2f}..{hi:.2f}){extra}")
