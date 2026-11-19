"""b118: latency of the lookup (search + apply) for several window widths and request counts, eager and in a graph,
plus a graph that holds ONLY a trivial kernel (to subtract the replay launch itself)."""
import sys
from statistics import median
import numpy as np, torch
from sglang.kernels.ops.speculative import dflash
SLOTS = 7
def measure(call, n=12, groups=9):
    start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    s = []
    for _ in range(groups):
        start.record()
        for _ in range(n):
            call()
        stop.record(); stop.synchronize()
        s.append(start.elapsed_time(stop) * 1000 / n)
    return median(s)
dummy = torch.zeros(8, device="cuda")
g0 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g0):
    dummy.add_(1)
for _ in range(4): g0.replay()
base = measure(g0.replay)
print(f"empty-ish graph replay: {base:.2f} us")
rng = np.random.default_rng(593)
for width in (16384, 65536, 131072):
    for bs in (1, 4, 16, 32):
        for fill in (width, int(width * 0.62)):          # sequence as long as the window / 62% of it
            pool = torch.empty((bs + 1, width), dtype=torch.int32, device="cuda")
            rows = torch.arange(1, bs + 1, device="cuda")
            positions = rows.new_full((bs, SLOTS + 1), fill - 1)
            best = pool.new_full((bs + 1,), -1)
            out = rows.new_empty((bs, SLOTS))
            greedy = rows.new_ones(bs, dtype=torch.uint8)
            def lookup():
                dflash.substitute_lookup(pool, rows, positions[:, 0], best, out, greedy)
            res = []
            for dist in ("sparse", "zipf", "periodic"):
                if dist == "sparse":
                    rings = rng.integers(100, 32000, size=(bs + 1, width), dtype=np.int32)
                elif dist == "zipf":      # token frequencies like text: the last token recurs often
                    rings = (rng.zipf(1.2, size=(bs + 1, width)) % 5000 + 100).astype(np.int32)
                else:
                    rings = np.tile(np.arange(width, dtype=np.int32) % 4, (bs + 1, 1))
                if dist != "periodic":
                    rings[:, 300:316] = np.arange(16); rings[:, fill - 16:fill] = rings[:, 300:316]
                pool.copy_(torch.from_numpy(rings)); lookup()
                if dist != "periodic":
                    assert (out.cpu().numpy() == rings[1:, 316:316 + SLOTS]).all(), (width, bs, dist)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    lookup()
                for _ in range(4): g.replay()
                res.append(f"{dist} eager {measure(lookup):6.1f} graph {measure(g.replay) - base:6.1f}")
            print(f"W={width:6d} bs={bs:2d} fill={fill:6d}: " + " | ".join(res), flush=True)
