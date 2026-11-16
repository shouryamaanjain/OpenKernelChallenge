"""b74 planner: host time per layer of plan_replicas with step sets S0 / S1 / S2 (and two Q2 rules), single process.

    docker exec -e CUDA_VISIBLE_DEVICES= -e NUMBA_NUM_THREADS=8 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
        okc-serve bash -c "cd /tmp && nice -n 19 python3 -I /work/serving/research/b74/planner/stepset_timing.py"

Run alone (no other job of ours on the CPU). Builds are interleaved per (conversation, layer, R), the order rotating,
so host noise falls on every config alike. Source: p1last8k of conversations 0, 5, 10, 15, 20, layers 1..60.
S0/S1/S2 = the snap-X10 module with _STEP_REQUESTS patched; ids int64 (as b69) and int32 (topk_ids' dtype).
"""
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, "/work/serving/research/b74/planner")
from stepset_study import GRAPH, NL, NR, S0, S1, S2, load_planner, plan_general  # noqa: E402

A = "/work/serving/rig/real/analysis/"


def main():
    mod = load_planner()
    place = np.load(A + "routes_long_place1.npy", mmap_mode="r")
    bounds = np.load(A + "routes_long_place1.bounds.npy")

    def module(reqs, dtype):
        def f(ids, R):
            mod._STEP_REQUESTS = reqs
            return mod.plan_replicas(ids.astype(dtype, copy=False), num_ranks=NR, rows=R)
        return f

    configs = {
        "S0": module(S0, np.int64),
        "S1": module(S1, np.int64),
        "S2": module(S2, np.int64),
        "S0 int32": module(S0, np.int32),
        "S1 int32": module(S1, np.int32),
        "S1-graph": lambda ids, R: plan_general(ids, num_ranks=NR, rows=R, reqs=S1, mode="graph"),
        "G20-equal": lambda ids, R: plan_general(ids, num_ranks=NR, rows=R, reqs=GRAPH, mode="equal"),
    }
    names = list(configs)
    times = {(n, R): [] for n in names for R in (2, 3, 4)}
    per_conv = {(n, R): [] for n in names for R in (2, 3, 4)}
    # warm-up
    w = np.asarray(place[8192:16384, 1]).astype(np.int64)
    for n in names:
        configs[n](w, 2)
    k = 0
    t00 = time.time()
    for c in (0, 5, 10, 15, 20):
        lo = int(bounds[c])
        src = np.asarray(place[lo + 8192:lo + 16384, 1:61]).astype(np.int64)
        layers = {n: {R: 0.0 for R in (2, 3, 4)} for n in names}
        for li in range(NL):
            ids = np.ascontiguousarray(src[:, li])
            ids32 = ids.astype(np.int32)
            for R in (2, 3, 4):
                order = names[k % len(names):] + names[:k % len(names)]
                k += 1
                for n in order:
                    x = ids32 if "int32" in n else ids
                    t1 = time.perf_counter()
                    configs[n](x, R)
                    dt = time.perf_counter() - t1
                    times[(n, R)].append(dt)
                    layers[n][R] += dt
        for n in names:
            for R in (2, 3, 4):
                per_conv[(n, R)].append(layers[n][R])
        print(f"conv {c} done ({time.time() - t00:.0f}s)", flush=True)
    mod._STEP_REQUESTS = S0
    print("\nms per layer: median / p95 / max (300 layers each); 60-layer total per server: median over 5 "
          "conversations (s); median ratio to S0")
    for R in (2, 3, 4):
        print(f"-- R={R}")
        base = np.median(np.array(times[("S0", R)]))
        for n in names:
            t = np.array(times[(n, R)]) * 1e3
            print(f"{n:10s} {np.median(t):6.1f} / {np.percentile(t, 95):6.1f} / {t.max():6.1f} ms   "
                  f"60 layers {np.median(per_conv[(n, R)]):5.2f} s   x{np.median(t) / 1e3 / base:4.2f}")
    print(f"\ntotal {time.time() - t00:.0f}s")


if __name__ == "__main__":
    main()
