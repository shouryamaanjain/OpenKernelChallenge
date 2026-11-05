"""Local replica of the okc judge's timing (H100 instead of H200): every repetition gets FRESH inputs (new routing, x,
weights-of-routing) copied into the captured graphs' input tensors; SGLang's graph and each submission's graph take
turns on the same inputs (order rotated every repetition), each replay after a cold-L2 read, the graph fixed cost
subtracted; a shape's speedup = median of paired ratios (two repetitions at a time, order swapped); load score = the
geomean over the six scored shapes. Several submissions can be timed in the same run (same inputs), which also gives
their paired A/B ratios.

usage: python tools/judge_local.py [--reps 100] [--only bs,bs] [--no-base] [--check-every 10] sub.py [sub2.py ...]
(takes /work/.gpu.lock for the timed part)"""
import argparse, contextlib, fcntl, importlib.util, json, math, os, statistics, sys, time
import torch

PDIR = "/work/muse_moe_w4a16"
sys.path.insert(0, PDIR)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@contextlib.contextmanager
def gpu_lock(path="/work/.gpu.lock"):
    with open(path, "w") as f:
        t0 = time.time()
        fcntl.flock(f, fcntl.LOCK_EX)
        if time.time() - t0 > 1:
            print(f"(waited {time.time() - t0:.0f}s for the GPU lock)", flush=True)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


_FLUSH = None


def flush_l2():
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    _FLUSH.sum()


def fixed_cost(reps=200):
    x = torch.zeros(1, device="cuda")
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        x.add_(1)
    ev = []
    for _ in range(reps):
        flush_l2()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record()
        ev.append((a, b))
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) * 1e3 for a, b in ev)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subs", nargs="+")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--only", default=None, help="comma list of bs values")
    ap.add_argument("--no-base", action="store_true")
    ap.add_argument("--check-every", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=777000)
    ap.add_argument("--extra-bs", default=None, help="comma list of extra (unscored, nearby) batch sizes to time")
    ap.add_argument("--by-experts", action="store_true", help="also print median times grouped by distinct local experts")
    ap.add_argument("--grid", type=int, default=0,
                    help="H200 emulation: launch the submissions' persistent kernels on this many SMs (96 on an H100 gives "
                         "the H200's DRAM bytes per SM-cycle); use with --no-base and compare submissions to each other")
    args = ap.parse_args()

    def set_grid(st, g):  # every "grid" entry of a prepared state (hybrids: own / ext sub-states)
        if isinstance(st, dict):
            for k in list(st.keys()):
                if k == "grid" and isinstance(st[k], int):
                    st[k] = g
                else:
                    set_grid(st[k], g)

    ref = load(os.path.join(PDIR, "reference.py"), "reference")
    cases = json.load(open(os.path.join(PDIR, "cases.json")))["benchmarks"]
    if args.extra_bs:
        cases = cases + [{"bs": int(b), "sharding": "ep8", "load": f"nearby {b}", "weight": 0, "seed": 9000 + int(b)}
                         for b in args.extra_bs.split(",")]
    torch.manual_seed(0)
    weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
    impls = []  # (name, kernel_fn(data))
    if not args.no_base:
        b = load(os.path.join(PDIR, "baseline.py"), "baseline")
        st = b.prepare(weights)
        impls.append(("sglang", lambda d, m=b, s=st: m.kernel_fn(d, s)))
    for i, p in enumerate(args.subs):
        m = load(os.path.abspath(p), f"sub{i}")
        st = m.prepare(weights) if hasattr(m, "prepare") else None
        if args.grid and st is not None:
            set_grid(st, args.grid)
            print(f"{os.path.basename(p)}: grid -> {args.grid}", flush=True)
        impls.append((os.path.basename(p).replace(".py", ""),
                      (lambda d, m=m, s=st: m.kernel_fn(d, s)) if st is not None else (lambda d, m=m: m.kernel_fn(d))))
    torch.cuda.synchronize()
    only = set(int(x) for x in args.only.split(",")) if args.only else None

    with gpu_lock():
        fixed = fixed_cost()
        print(f"graph fixed cost {fixed:.2f} us (subtracted); reps {args.reps}, fresh inputs every repetition", flush=True)
        res = {}  # bs -> name -> list of times
        for ci, case in enumerate(cases):
            if only and case["bs"] not in only:
                continue
            gen_case = {k: v for k, v in case.items() if k not in ("load", "weight", "repeats")}
            data = ref.generate_input(**{**gen_case, "seed": case["seed"]}, device="cuda")
            graphs = []
            for name, fn in impls:
                g, out = capture(fn, data)
                graphs.append((g, out))
            times = [[] for _ in impls]
            nexps = []
            nfail = 0
            for r in range(args.reps):
                fresh = ref.generate_input(**{**gen_case, "seed": args.seed0 + 1000 * ci + r}, device="cuda")
                for k in ("hidden_states", "topk_ids", "topk_weights"):
                    data[k].copy_(fresh[k])
                if args.by_experts:
                    _ids = fresh["topk_ids"]
                    nexps.append(int(torch.unique(_ids[(_ids >= 0) & (_ids < 32)]).numel()))
                torch.cuda.synchronize()
                n = len(impls)
                order = [(r + j) % n for j in range(n)] if r % 2 == 0 else [(r + j) % n for j in range(n)][::-1]
                evs = {}
                for i in order:
                    flush_l2()
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record(); graphs[i][0].replay(); b.record()
                    evs[i] = (a, b)
                torch.cuda.synchronize()
                for i in range(n):
                    a, b = evs[i]
                    times[i].append(max(a.elapsed_time(b) * 1e3 - fixed, 0.05))
                if args.check_every and r % args.check_every == 0:
                    for i, (name, _) in enumerate(impls):
                        if name == "sglang":
                            continue
                        raw = ref.collect(data, graphs[i][1]) if hasattr(ref, "collect") else graphs[i][1]
                        ok, msg = ref.check_implementation(data, raw, weights)
                        if not ok:
                            nfail += 1
                            print(f"  CHECK FAIL {name} bs={case['bs']} rep {r}: {msg}", flush=True)
            res[case["bs"]] = (case, times, nfail)
            line = f"{case['load']:>10s} bs={case['bs']:<4d}"
            for i, (name, _) in enumerate(impls):
                line += f" | {name} {statistics.median(times[i]):7.1f}"
            if not args.no_base:
                for i in range(1, len(impls)):
                    rat = [(times[0][k] + times[0][k + 1]) / (times[i][k] + times[i][k + 1]) for k in range(0, args.reps - 1, 2)]
                    sp = statistics.median(rat)
                    line += f" | {impls[i][0]} {sp:.3f}x ({statistics.median(times[0]) / sp:.1f} us)"
            print(line, flush=True)
            if args.by_experts:
                for ne in sorted(set(nexps)):
                    idx = [k for k, v in enumerate(nexps) if v == ne]
                    if len(idx) < 3:
                        continue
                    parts = [f"{name} {statistics.median(times[i][k] for k in idx):7.1f}" for i, (name, _) in enumerate(impls)]
                    print(f"      {ne} experts ({len(idx):3d} reps): " + " | ".join(parts), flush=True)
        # summary
        print("summary (per-shape speedups and geomean, judge-style):")
        for i in range(1 if not args.no_base else 0, len(impls)):
            logs, parts = [], []
            for bs, (case, times, nf) in res.items():
                if args.no_base:
                    parts.append(f"bs{bs} {statistics.median(times[i]):.1f}us")
                    continue
                rat = [(times[0][k] + times[0][k + 1]) / (times[i][k] + times[i][k + 1]) for k in range(0, args.reps - 1, 2)]
                sp = statistics.median(rat)
                logs.append(math.log(sp))
                parts.append(f"bs{bs} {sp:.3f}")
            gm = f" GEOMEAN {math.exp(sum(logs) / len(logs)):.4f}" if logs else ""
            print(f"  {impls[i][0]:>14s}: " + " ".join(parts) + gm, flush=True)
        if len(impls) - (0 if args.no_base else 1) >= 2:
            s0 = 0 if args.no_base else 1
            for i in range(s0 + 1, len(impls)):
                parts = []
                for bs, (case, times, nf) in res.items():
                    rat = [(times[s0][k] + times[s0][k + 1]) / (times[i][k] + times[i][k + 1]) for k in range(0, args.reps - 1, 2)]
                    parts.append(f"bs{bs} {100 * (1 / statistics.median(rat) - 1):+.2f}%")
                print(f"  A/B {impls[i][0]} vs {impls[s0][0]} (time change): " + " ".join(parts), flush=True)


if __name__ == "__main__":
    main()
