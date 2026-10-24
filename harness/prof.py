"""Per-kernel breakdown of one implementation on one benchmark case, from CUDA-graph replays
(cold L2 before each), via torch.profiler.

usage: python harness/prof.py <problem_dir> <impl.py> <bench_index> [--reps N]
"""

import argparse
import collections
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from run import Impl, capture, flush_l2, gen, gpu_lock, load_module  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("problem_dir")
    ap.add_argument("impl")
    ap.add_argument("index", type=int)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--test", action="store_true", help="index into tests instead of benchmarks")
    args = ap.parse_args()
    pdir = os.path.abspath(args.problem_dir)
    sys.path.insert(0, pdir)
    ref = load_module(os.path.join(pdir, "reference.py"), "reference")
    cases = json.load(open(os.path.join(pdir, "cases.json")))
    weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda") if hasattr(ref, "generate_weights") else None
    impl = Impl(os.path.abspath(args.impl), "impl", weights)
    case = (cases["tests"] if args.test else cases["benchmarks"])[args.index]
    print("case", case)
    data = gen(ref, case, weights, seed=case.get("seed", 1))
    lock = gpu_lock()
    lock.__enter__()
    g, _ = capture(impl, data)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(args.reps):
            flush_l2()
            g.replay()
        torch.cuda.synchronize()
    tot = collections.OrderedDict()
    cnt = collections.Counter()
    starts = []
    for ev in prof.events():
        if ev.device_type == torch.autograd.DeviceType.CUDA:
            name = ev.name
            if "reduce_kernel" in name and "sum" in name.lower():
                continue
            tot[name] = tot.get(name, 0.0) + ev.device_time_total
            cnt[name] += 1
    total = 0.0
    for name, t in sorted(tot.items(), key=lambda kv: -kv[1]):
        if name.startswith("void at::native::reduce_kernel") or "ReduceOp" in name:
            continue
        per = t / args.reps
        total += per
        print(f"{per:9.2f} us  x{cnt[name] / args.reps:4.1f}  {name[:150]}")
    print(f"sum of kernel time per replay: {total:.1f} us")


if __name__ == "__main__":
    main()
