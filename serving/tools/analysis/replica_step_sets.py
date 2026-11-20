"""Replica tables built from different simulated decode batch-size sets, judged on recorded decode routing (CPU only).

    PYTHONPATH=<tree>/python python /work/serving/rig/analysis/replica_step_sets.py [--layers 12] [--rows 4]
The planner (srt/layers/muse_spark/muse_spark_expert_replicas.py) cuts decode-shaped steps from a prefill pass and
picks replicas greedily. Its batch sizes were (1, 4, 16, 32) = the judge's load levels; the general rule is every
power of two whose step fits a token-build call (1 .. 128 at 8 rows per request). This compares the tables each set
gives: entries that differ, and the busiest rank's routed experts per decode step after the kernel's moves, on the
recorded decode steps (routes_night1.npy), at 1 / 4 / 16 / 32 requests.
"""
import argparse
import time

import numpy as np

from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as K
from sglang.srt.layers.muse_spark import muse_spark_expert_replicas as R

ap = argparse.ArgumentParser()
ap.add_argument("--layers", type=int, default=12)
ap.add_argument("--rows", type=int, default=4)
ap.add_argument("--chunk", type=int, default=0, help="which 16,384-row chunk of the recorded prompts is the first lending pass")
args = ap.parse_args()
prompt = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
decode = np.load("/work/serving/rig/real/analysis/routes_night1.npy", mmap_mode="r")
NR, L = 8, 32
SETS = {"1,4,16,32": (1, 4, 16, 32), "1..32": (1, 2, 4, 8, 16, 32), "1..128": tuple(1 << i for i in range(8))}
EVAL = (1, 4, 16, 32)
orig_steps = R._decode_steps


def steps_for(sizes):
    def f(ids, *, num_experts, step_rows):
        requests = ids.shape[0] // step_rows
        blocks = ids[: requests * step_rows].reshape(requests, -1)
        routed = np.zeros((requests, num_experts), dtype=bool)
        routed[np.arange(requests)[:, None], blocks] = True
        out = []
        for b in sizes:
            n = requests // b
            if n:
                out.append(routed[: n * b].reshape(b, n, -1).any(axis=0).T)
        return out
    return f


layers = np.linspace(1, 60, args.layers).astype(int)
res = {k: np.zeros(len(EVAL)) for k in SETS}
base = np.zeros(len(EVAL))
diff_entries = {k: 0 for k in SETS}
times = {k: 0.0 for k in SETS}
for layer in layers:
    src = np.asarray(prompt[args.chunk * 16384 + 8192 : (args.chunk + 1) * 16384, layer, :]).astype(np.int64)
    dec = np.asarray(decode[:, layer, :]).astype(np.int64)
    ev = steps_for(EVAL)(dec, num_experts=NR * L, step_rows=8)
    tables = {}
    for name, sizes in SETS.items():
        R._decode_steps = steps_for(sizes)
        t0 = time.perf_counter()
        plan = R.plan_replicas(src, num_ranks=NR, rows=args.rows, step_rows=8)
        times[name] += time.perf_counter() - t0
        tables[name] = plan
        table = [(e, h) for e, h, _ in plan]
        for i, routed in enumerate(ev):
            counts = routed.reshape(NR, L, -1).sum(axis=1, dtype=np.int64)
            if name == "1,4,16,32":
                base[i] += counts.max(axis=0).mean()
            res[name][i] += R._apply_moves(routed=routed, counts=counts, table=table).max(axis=0).mean()
    ref = {(e, h) for e, h, _ in tables["1,4,16,32"]}
    for name in SETS:
        diff_entries[name] += len(ref ^ {(e, h) for e, h, _ in tables[name]}) // 2
R._decode_steps = orig_steps
# the module's own rule as shipped (MAX_REPLICA_TOKENS) must equal the "1..128" set at 8 rows
src = np.asarray(prompt[8192:16384, int(layers[0]), :]).astype(np.int64)
same = R.plan_replicas(src, num_ranks=NR, rows=args.rows, step_rows=8) == (
    setattr(R, "_decode_steps", steps_for(SETS["1..128"])) or R.plan_replicas(src, num_ranks=NR, rows=args.rows, step_rows=8))
R._decode_steps = orig_steps
n = len(layers)
print(f"R = {args.rows}, {n} layers, source = rows 8192..16383 of chunk {args.chunk}, judged on {decode.shape[0]} recorded decode rows; MAX_REPLICA_TOKENS {K.MAX_REPLICA_TOKENS}")
print(f"  no replicas:        " + "  ".join(f"{b:>2} req {base[i] / n:6.3f}" for i, b in enumerate(EVAL)))
for name in SETS:
    print(f"  steps {name:>10}:   " + "  ".join(f"{b:>2} req {res[name][i] / n:6.3f}" for i, b in enumerate(EVAL))
          + f"   entries differing from 1,4,16,32: {diff_entries[name] / n:.2f} of {NR * args.rows} per layer; plan {1e3 * times[name] / n:.1f} ms per layer")
print(f"  shipped rule equals the 1..128 set: {same}")
