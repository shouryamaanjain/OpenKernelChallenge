"""Model: W-path time with homogeneous fat/skinny CTA assignment (each stage costs its in-kernel H200 time, balanced)
vs mixed assignment (every CTA streams at the per-SM cap while its consumer absorbs fat compute in skinny slack)."""
import math, sys, statistics
import torch
sys.path.insert(0, "/work/muse_moe_w4a16")
ref = __import__("reference")
GHZ = 1.81
cons = {k: v + int(sys.argv[1]) for k, v in {1: 1454, 2: 1625, 3: 1745, 4: 1860, 5: 1990, 6: 2120, 7: 2250, 8: 2377}.items()}  # replica cycles + ring protocol
inker = {1: 1.04, 2: 1.18, 3: 1.25, 4: 1.33, 5: 1.42, 6: 1.52, 7: 1.61, 8: 1.70}  # H200 in-kernel us / stage (xlab81)
CAP = 4.62e12  # 132 SMs x 35 GB/s
STB = 36864
for bs in (128, 256):
    hs, ms, meas = [], [], []
    for seed in range(300):
        d = ref.generate_input(bs, "ep8", 20000 + seed, device="cpu")
        ids = d["topk_ids"].long().flatten()
        c = torch.bincount(ids[ids < 32], minlength=32).tolist()
        ne = sum(1 for v in c if v)
        hom_us = 0.0
        con_us = 0.0
        for n in c:
            if not n:
                continue
            left = n
            while left > 0:
                t = min(64, left)
                left -= t
                ntt = (t + 7) // 8
                hom_us += 768 * inker[ntt]
                con_us += 768 * cons[ntt] / (GHZ * 1e3)
        hom = hom_us / 132
        mix = max(con_us / 132, ne * 768 * STB / CAP * 1e6)
        hs.append(hom); ms.append(mix)
    g = [h / m for h, m in zip(hs, ms)]
    print(f"bs{bs}: homogeneous {statistics.mean(hs):.1f} us, mixed {statistics.mean(ms):.1f} us, mean ratio {statistics.mean(g):.3f}, "
          f"p10 {sorted(g)[30]:.3f} p50 {sorted(g)[150]:.3f} p90 {sorted(g)[270]:.3f}")
