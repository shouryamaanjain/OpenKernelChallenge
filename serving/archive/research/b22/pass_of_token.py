"""prepack_x finds the pass of an expert's t-th route by a linear search (up to P = 64 steps in the 1-slot
build). Closed form: ps = ceil((t + 1) P / cnt) - 1. Exhaustive check against the kernel's split
col0(ps) = ps * cnt / P (floor), for every cnt in 9..8192 with P = ceil(cnt / 128) and every t < cnt."""
import numpy as np

bad = 0
steps = []
for cnt in range(9, 8193):
    P = -(-cnt // 128)
    t = np.arange(cnt)
    # kernel: ps = 0; while ((ps + 1) * cnt / P <= t) ps++
    bounds = (np.arange(1, P + 1) * cnt) // P  # end column of each pass
    ps_loop = np.searchsorted(bounds, t, side="right")
    ps_closed = ((t + 1) * P + cnt - 1) // cnt - 1
    bad += int(np.count_nonzero(ps_loop != ps_closed))
    steps.append(ps_loop.mean())
print("mismatches:", bad, "| mean loop iterations per item at cnt=8192:", steps[-1], "max over cnt:", max(steps))
