"""Local stand-in for the okc judge: the problem's tests, then CUDA-graph timing against SGLang's
baseline, paired and with a cold L2 before every replay, scored as the judge scores (median of
paired ratios per shape, weighted sum per load, geometric mean over loads).

usage: python harness/run.py <problem_dir> [submission.py] [--reps N] [--no-tests] [--no-bench]
                             [--only LOAD_SUBSTR] [--sub-only] [--base-only]
"""

import argparse
import contextlib
import fcntl
import importlib.util
import inspect
import json
import math
import os
import statistics
import sys
import time
import traceback

import torch


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class Impl:
    def __init__(self, path, name, weights):
        self.name = name
        self.mod = load_module(path, name)
        self.has_prepare = hasattr(self.mod, "prepare") and weights is not None
        t0 = time.time()
        self.state = self.mod.prepare(weights) if self.has_prepare else None
        torch.cuda.synchronize()
        self.prepare_s = time.time() - t0

    def __call__(self, data):
        if self.has_prepare:
            return self.mod.kernel_fn(data, self.state)
        return self.mod.kernel_fn(data)


def check(ref, data, out, weights):
    raw = ref.collect(data, out) if hasattr(ref, "collect") else out
    n = len(inspect.signature(ref.check_implementation).parameters)
    return ref.check_implementation(data, raw, weights) if n == 3 else ref.check_implementation(data, raw)


def gen(ref, case, weights, seed):
    case = {**case, "seed": case.get("seed", seed)}
    if hasattr(ref, "case_fields") and weights is not None:
        case = {**case, **ref.case_fields(case, weights)}
    return ref.generate_input(**case, device="cuda")


def capture(fn, data):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn(data)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn(data)
    torch.cuda.synchronize()
    return g, out


_FLUSH = None


def flush_l2():
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.ones(64 << 20, dtype=torch.float32, device="cuda")  # 256 MB > 50 MB L2
    _FLUSH.sum()


def graph_fixed_cost(reps=200):
    x = torch.zeros(1, device="cuda")
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        x.add_(1)
    ts = []
    for _ in range(reps):
        flush_l2()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record()
        ts.append((a, b))
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) * 1e3 for a, b in ts)


def time_pair(graphs, reps, fixed):
    """graphs: list of CUDAGraph (one per impl). Returns per-impl lists of µs, order alternating."""
    events = [[] for _ in graphs]
    order = list(range(len(graphs)))
    for r in range(reps):
        seq = order if r % 2 == 0 else order[::-1]
        for i in seq:
            flush_l2()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); graphs[i].replay(); b.record()
            events[i].append((a, b))
    torch.cuda.synchronize()
    return [[max(a.elapsed_time(b) * 1e3 - fixed, 0.05) for a, b in ev] for ev in events]


@contextlib.contextmanager
def gpu_lock(path="/work/.gpu.lock"):
    """Serializes timing (and profiling) across sessions sharing this GPU; tests run unlocked."""
    with open(path, "w") as f:
        t0 = time.time()
        fcntl.flock(f, fcntl.LOCK_EX)
        waited = time.time() - t0
        if waited > 1:
            print(f"(waited {waited:.0f}s for the GPU lock)")
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("problem_dir")
    ap.add_argument("submission", nargs="?")
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--no-tests", action="store_true")
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--only", default=None, help="substring filter on benchmark load or layer")
    ap.add_argument("--sub-only", action="store_true", help="time the submission alone")
    ap.add_argument("--base-only", action="store_true", help="time the baseline alone")
    ap.add_argument("--check-graph", action="store_true", help="also check the graph-replay output")
    args = ap.parse_args()

    pdir = os.path.abspath(args.problem_dir)
    sys.path.insert(0, pdir)
    ref = load_module(os.path.join(pdir, "reference.py"), "reference")
    cases = json.load(open(os.path.join(pdir, "cases.json")))
    torch.manual_seed(0)
    weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda") if hasattr(ref, "generate_weights") else None

    impls = []
    if not args.base_only:
        sub_path = os.path.abspath(args.submission or os.path.join(pdir, "submission.py"))
        sub = Impl(sub_path, "submission", weights)
        print(f"submission prepare: {sub.prepare_s:.1f}s")
        impls.append(sub)
    if not args.sub_only:
        base = Impl(os.path.join(pdir, "baseline.py"), "baseline", weights)
        impls.append(base)

    ok_all = True
    if not args.no_tests and not args.base_only:
        for i, case in enumerate(cases["tests"]):
            data = gen(ref, case, weights, seed=9000 + i)
            try:
                out = impls[0](data)
                torch.cuda.synchronize()
                ok, msg = check(ref, data, out, weights)
            except Exception as e:  # noqa: BLE001
                ok, msg = False, f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
            ok_all &= ok
            print(f"test {'PASS' if ok else 'FAIL'} {case}: {msg}")
            del data
        if not ok_all:
            print("TESTS FAILED")
    if args.no_bench:
        return
    with gpu_lock():
        bench(args, ref, cases, weights, impls, ok_all)


def bench(args, ref, cases, weights, impls, ok_all):
    fixed = graph_fixed_cost()
    print(f"graph fixed cost {fixed:.2f} us (subtracted)")
    rows = []
    for case in cases["benchmarks"]:
        label = " ".join(f"{k}={v}" for k, v in case.items() if k not in ("load", "weight", "seed", "repeats"))
        if args.only and args.only not in case["load"] and args.only not in label:
            continue
        data = gen(ref, case, weights, seed=case["seed"])
        graphs, outs = [], []
        for impl in impls:
            out = impl(data)
            torch.cuda.synchronize()
            if impl.name == "submission":
                ok, msg = check(ref, data, out, weights)
                if not ok:
                    print(f"BENCH CHECK FAIL {label}: {msg}")
                    ok_all = False
            g, gout = capture(impl, data)
            graphs.append(g)
            outs.append(gout)
        times = time_pair(graphs, args.reps, fixed)
        if impls[0].name == "submission" and args.check_graph:
            graphs[0].replay(); torch.cuda.synchronize()
            ok, msg = check(ref, data, outs[0], weights)
            print(f"  graph-output check: {'PASS' if ok else 'FAIL'} {msg}")
        med = [statistics.median(t) for t in times]
        if len(impls) == 2:
            ratios = []
            for k in range(0, args.reps - 1, 2):  # pairs of reps with swapped order
                ratios.append((times[1][k] + times[1][k + 1]) / (times[0][k] + times[0][k + 1]))
            sp = statistics.median(ratios)
            sub_t = med[1] / sp
            rows.append((case, med[1], sub_t, sp))
            print(f"{case['load']:>10s} | {label:70s} | sglang {med[1]:9.1f} us | sub {sub_t:9.1f} us | {sp:6.3f}x")
        else:
            rows.append((case, med[0], med[0], 1.0))
            print(f"{case['load']:>10s} | {label:70s} | {impls[0].name} {med[0]:9.1f} us")
        del graphs, outs, data
        torch.cuda.empty_cache()

    if len(impls) == 2 and rows:
        loads = {}
        for case, base_t, sub_t, _ in rows:
            b, s = loads.setdefault(case["load"], [0.0, 0.0])
            loads[case["load"]] = [b + case["weight"] * base_t, s + case["weight"] * sub_t]
        logs = []
        for load, (b, s) in loads.items():
            print(f"load {load:>12s}: sglang {b:10.1f} us  sub {s:10.1f} us  speedup {b / s:6.3f}x")
            logs.append(math.log(b / s))
        print(f"GEOMEAN SPEEDUP {math.exp(sum(logs) / len(logs)):.4f}x over {len(logs)} loads"
              + ("" if ok_all else "   (CHECK FAILURES)"))
    elif rows:
        loads = {}
        for case, t, _, _ in rows:
            loads[case["load"]] = loads.get(case["load"], 0.0) + case["weight"] * t
        for load, t in loads.items():
            print(f"load {load:>12s}: {t:10.1f} us")


if __name__ == "__main__":
    main()
