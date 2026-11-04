# Nearby-shape speedups vs SGLang (judge-style: cold-L2 graph replays, paired ratios):
#   python nearby_perf.py SUBMISSION [REPS]
# Each scored case under a few overrides (batch / ctx / spread), to spot shapes that fall onto a slow path.
import sys, os, json, statistics
sys.path.insert(0, "/work/harness")
sys.path.insert(0, "/work/muse_attention_decode")
import torch
from run import Impl, capture, gen, gpu_lock, graph_fixed_cost, load_module, time_pair, check  # noqa: E402

pdir = "/work/muse_attention_decode"
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
sub = Impl(os.path.abspath(sys.argv[1]), "submission", None)
base = Impl(os.path.join(pdir, "baseline.py"), "baseline", None)
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 20
over = [
    (0, {"ctx": 40000}), (0, {"ctx": 120000}), (6, {"ctx": 40000}), (1, {"ctx": 120000}), (7, {"ctx": 120000}),
    (1, {"ctx": 40000}), (7, {"ctx": 40000}),
    (2, {"batch": 8}), (2, {"batch": 24}), (4, {"batch": 48}), (8, {"batch": 8}), (8, {"batch": 24}), (10, {"batch": 48}),
    (3, {"batch": 8}), (3, {"batch": 24}), (5, {"batch": 48}), (9, {"batch": 8}), (9, {"batch": 24}), (11, {"batch": 48}),
    (3, {"ctx": 120000}), (9, {"ctx": 120000}), (2, {"batch": 4}), (9, {"batch": 4}), (3, {"batch": 2}),
]
with gpu_lock():
    fixed = graph_fixed_cost()
    for ci, ov in over:
        case = {k: v for k, v in cases[ci].items() if k not in ("load", "weight", "repeats")}
        case.update(ov)
        label = " ".join(f"{k}={v}" for k, v in case.items() if k != "seed")
        try:
            data = gen(ref, case, None, seed=case.get("seed", 1))
            gs = []
            okmsg = ""
            for impl in (sub, base):
                o = impl(data); torch.cuda.synchronize()
                if impl is sub:
                    ok, msg = check(ref, data, o, None)
                    okmsg = ("check ok" if ok else "CHECK FAIL " + str(msg)[:80])
                g, _ = capture(impl, data)
                gs.append(g)
            t = time_pair(gs, reps, fixed)
            ratios = [(t[1][k] + t[1][k + 1]) / (t[0][k] + t[0][k + 1]) for k in range(0, reps - 1, 2)]
            sp = statistics.median(ratios)
            sg = statistics.median(t[1])
            print(f"{ci:2d} {label:95s} sglang {sg:8.2f} us  ours {sg / sp:8.2f} us  {sp:6.3f}x  {okmsg}", flush=True)
            del gs, data
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            print(f"{ci:2d} {label:95s} ERROR {type(e).__name__}: {str(e)[:200]}", flush=True)
