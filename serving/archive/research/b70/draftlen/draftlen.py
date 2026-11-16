"""Batch 70 job 2: what a verify block of k = 4 / 6 / 8 tokens per request does to the busiest rank's distinct experts
per accepted token, without and with replicas (R = 4, table v2), on the night1 decode routes (CPU only).

    docker exec -e CUDA_VISIBLE_DEVICES= -e NUMBA_NUM_THREADS=8 okc-serve bash -c \
        "cd /tmp && nice -n 19 python3 -I /work/serving/research/b70/draftlen/draftlen.py"

Model (E): a step of B requests verifies k consecutive recorded decode rows per request (rows of the generated
continuation stand in for the drafted tokens, as in b68's table study). Tokens per step per request
= 1 + sum_{j=1}^{k-1} q^j with a geometric per-draft acceptance q fitted to the judge's accept length 4.1 at k = 8
(q = 0.795). Expert op per layer = 8 us + 9.06 us x busiest (H100 decode fit), 60 layers. Rules: fixed k, and an ORACLE
per-step k in {4, 6, 8} that minimises expert-op time per token with the step's true routes (an upper bound for any
"new experts activated" rule, which must predict them).
"""
import importlib.util
import sys
import types

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, "/work/serving/research/b68/table")
from table_study import A, NE, NL, NR, busiest_kernel, tab_arrays  # noqa: E402

Q = 0.795
KS = (4, 6, 8)
BS = (1, 4, 16, 32)
S = 3000


def tokens(k):
    return 1 + sum(Q ** j for j in range(1, k))


def load_v2():
    fake = types.SimpleNamespace(NUM_LOCAL_EXPERTS=32, REPLICA_TABLE_INTS=33)
    for name in ("sglang", "sglang.kernels", "sglang.kernels.ops", "sglang.kernels.ops.moe", "sglang.srt",
                 "sglang.srt.runtime_context"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["sglang.kernels.ops.moe"].muse_spark_nvfp4_experts = fake
    sys.modules["sglang.srt.runtime_context"].get_parallel = lambda: None
    spec = importlib.util.spec_from_file_location("v2", "/work/serving/research/b69/table/tree/muse_spark_expert_replicas.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    v2 = load_v2()
    dec = np.asarray(np.load(A + "routes_night1.npy", mmap_mode="r")[:, 1:61]).astype(np.int64)
    place = np.load(A + "routes_long_place1.npy", mmap_mode="r")
    bounds = np.load(A + "routes_long_place1.bounds.npy")
    lo = int(bounds[0])
    src = np.asarray(place[lo + 8192:lo + 16384, 1:61]).astype(np.int64)
    tables = [tab_arrays([(e, h) for e, h, _ in v2.plan_replicas(np.ascontiguousarray(src[:, li]), num_ranks=NR, rows=4)]) for li in range(NL)]
    rng = np.random.default_rng(70)
    print(f"tokens per step per request: " + ", ".join(f"k={k}: {tokens(k):.2f}" for k in KS))
    for B in BS:
        starts = rng.integers(0, dec.shape[0] - 8, size=(S, B))
        res = {}
        for k in KS:
            idx = (starts[:, :, None] + np.arange(k)[None, None, :]).reshape(S, -1)
            rows = np.repeat(np.arange(S), idx.shape[1] * 8)
            for rep in (False, True):
                busy = np.zeros(S)
                for li in range(NL):
                    t = np.zeros((S, NE), np.uint8)
                    t[rows, dec[idx, li].reshape(-1)] = 1
                    d0 = t.reshape(S, NR, 32).sum(2, dtype=np.int32)
                    if rep:
                        te, th = tables[li]
                        busy += busiest_kernel(t, d0, te, th)
                    else:
                        busy += d0.max(1)
                res[(k, rep)] = busy / NL  # per-step mean busiest over layers
        for rep in (False, True):
            line = []
            per_tok_time = {}
            for k in KS:
                b = res[(k, rep)]
                op_us = NL * (8 + 9.06 * b)  # per step
                per_tok_time[k] = op_us / (B * tokens(k))
                line.append(f"k={k}: busiest {b.mean():5.2f}, per token {b.mean() / (B * tokens(k)):5.2f}, "
                            f"expert op {op_us.mean() / 1000:5.2f} ms/step = {per_tok_time[k].mean():6.1f} us/token")
            # oracle per-step k
            stack = np.stack([per_tok_time[k] for k in KS])
            best = stack.min(0)
            pick = np.bincount(stack.argmin(0), minlength=3) / S
            print(f"B={B:2d} {'R=4 v2' if rep else 'none  '} | " + " | ".join(line) +
                  f" | oracle k: {best.mean():6.1f} us/token (k=4/6/8 chosen {pick[0]:.0%}/{pick[1]:.0%}/{pick[2]:.0%})")


if __name__ == "__main__":
    main()
