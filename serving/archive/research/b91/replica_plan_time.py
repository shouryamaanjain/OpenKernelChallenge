"""Host time of plan_replicas (replica rows are planned once per layer inside the first lending pass). CPU only."""
import sys, time, types
import numpy as np
sys.path.insert(0, "/work/serving/snap-PL9p/python")
import sglang.srt.layers.muse_spark.muse_spark_expert_replicas as r

rng = np.random.default_rng(0)
# skewed routing: popularity ~ Zipf-like over 256 experts, 8 distinct experts per row
p = 1.0 / (np.arange(256) + 8.0); p /= p.sum()
ids = np.stack([rng.choice(256, size=8, replace=False, p=p) for _ in range(8192)]).astype(np.int64)
for rows in (2, 4):
    ts = []
    for _ in range(5):
        t0 = time.perf_counter(); plan = r.plan_replicas(ids, num_ranks=8, rows=rows, step_rows=8); ts.append(time.perf_counter() - t0)
    print(f"rows {rows}: plan_replicas {1e3 * min(ts):.1f} ms (median {1e3 * sorted(ts)[2]:.1f}), {len(plan)} replicas; x62 layers = {62 * sorted(ts)[2]:.2f} s")
