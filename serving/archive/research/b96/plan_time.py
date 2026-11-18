"""Host time of lending's plan_loans() on recorded routing (CPU only; run in the container with the tree on
PYTHONPATH)."""
import time
import numpy as np
from sglang.srt.layers.muse_spark import muse_spark_expert_lending as L

routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
U = L._SPLIT_UNITS
print("routes", routes.shape, "split units", U, "max loans", L._MAX_LOANS)
for rows_n in (16384, 10928, 4096):
    times = []; loans = []
    for layer in range(1, min(61, routes.shape[1])):
        ids = np.asarray(routes[:rows_n, layer]).astype(np.int64)
        rows = np.arange(ids.shape[0])[:, None] % U
        counts = np.zeros((256, U), dtype=np.int64)
        np.add.at(counts, (ids, np.broadcast_to(rows, ids.shape)), 1)
        best = 1e9
        for _ in range(5):
            t0 = time.perf_counter(); out = L.plan_loans(counts, num_ranks=8); best = min(best, time.perf_counter() - t0)
        times.append(best); loans.append(len(out))
    times = np.array(times) * 1e3
    print(f"plan_loans, {rows_n} rows, 60 layers: median {np.median(times):.3f} ms, mean {times.mean():.3f}, max {times.max():.3f}; loans per layer {np.mean(loans):.1f}")
