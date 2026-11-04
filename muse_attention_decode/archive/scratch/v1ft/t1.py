# Local judge-style A/B of host-knob configs inside ONE submission module, on one or more scored cases:
#   python t1.py SUB "CASES" REPS 'NAME=VAL;NAME2=VAL' 'NAME=VAL' ...     (config "-" = module defaults; repeat it as a duplicate)
# Every config: correctness check vs the reference on the judge's case data (+ 2 extra seeds), CUDA graph, then interleaved
# cold-L2 replays (order rotated each round). Prints medians and the median paired difference vs config 0.
import sys, os, json, statistics, importlib.util
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_attention_decode")
import torch
from run import capture, gen, load_module, check
pdir = "/work/muse_attention_decode"
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
cis = [int(x) for x in sys.argv[2].split(",")]
reps = int(sys.argv[3])
cfgs = []
for a in sys.argv[4:]:
    kv = [] if a == "-" else [x.split("=", 1) for x in a.split(";")]
    cfgs.append((a, [(k, eval(v)) for k, v in kv]))
defaults = {}
for _, kv in cfgs:
    for k, _v in kv:
        defaults[k] = getattr(m, k)
def setcfg(kv):
    for k, v in defaults.items(): setattr(m, k, v)
    for k, v in kv: setattr(m, k, v)
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for ci in cis:
    case = {k: v for k, v in cases[ci].items() if k not in ("load", "weight", "repeats")}
    data = gen(ref, case, None, seed=case.get("seed", 1))
    gs = []
    for name, kv in cfgs:
        setcfg(kv)
        for sd in (11, 12):
            d2 = gen(ref, case, None, seed=sd)
            o2 = m.kernel_fn(d2); torch.cuda.synchronize()
            ok2, msg2 = check(ref, d2, o2, None)
            if not ok2: print(f"  CHECK FAIL seed {sd} {name}: {msg2}", flush=True)
            del d2, o2
        out = m.kernel_fn(data); torch.cuda.synchronize()
        ok, msg = check(ref, data, out, None)
        if not ok: print(f"  CHECK FAIL {name}: {msg}", flush=True)
        g, gout = capture(m.kernel_fn, data)
        g.replay(); torch.cuda.synchronize()
        ok3, msg3 = check(ref, data, gout, None)
        if not ok3: print(f"  GRAPH CHECK FAIL {name}: {msg3}", flush=True)
        gs.append(g)
    setcfg([])
    n = len(gs)
    ts = [[] for _ in range(n)]
    for r in range(reps):
        order = list(range(n))
        sh = r % n
        order = order[sh:] + order[:sh]
        if r & 1: order = order[::-1]
        ev = []
        for i in order:
            flush.sum()
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record()
            ev.append((i, a, b))
        torch.cuda.synchronize()
        for i, a, b in ev: ts[i].append(a.elapsed_time(b) * 1e3)
    med = [statistics.median(t) for t in ts]
    line = f"case {ci:2d} {cases[ci]['load']:>9s} {case['layer']:7s}:"
    for k, (name, _) in enumerate(cfgs):
        dif = statistics.median([ts[k][r] - ts[0][r] for r in range(reps)])
        line += f" | {name[:28]} {med[k]:7.2f} ({dif:+.2f})"
    print(line, flush=True)
    del gs, data; torch.cuda.empty_cache()
