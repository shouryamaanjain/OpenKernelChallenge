"""MoE-only A/B under H200 per-SM emulation: prepare once, MoE grids (sibling st["mgrid"], external st["xmoe"]["grid"])
set to G (default 92), then per variant (module-global knob overrides) a per-kernel CUPTI timeline of the graph replay
(cold L2) for the chosen cases; prints each kernel's median duration and the span.
usage: python dev/kprof_emu.py layer.py IDX[,IDX] 'NAME=VAL;NAME=VAL' 'NAME=VAL' ... [--grid G] [--reps N]"""
import sys, os, json, statistics, tempfile, importlib.util
import torch
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer")
from run import Impl, gen, load_module, capture, flush_l2, gpu_lock  # noqa
args = sys.argv[1:]
grid = int(args[args.index("--grid") + 1]) if "--grid" in args else 92
reps = int(args[args.index("--reps") + 1]) if "--reps" in args else 10
args = [a for i, a in enumerate(args) if a not in ("--grid", "--reps") and (i == 0 or args[i - 1] not in ("--grid", "--reps"))]
pdir = "/work/muse_decode_layer"
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
impl = Impl(os.path.abspath(args[0]), "x", weights)
L, st = impl.mod, impl.state
idxs = [int(i) for i in args[1].split(",")]
variants = args[2:] or [""]
st["mgrid"] = grid
if "xmoe" in st:
    st["xmoe"]["grid"] = grid
with gpu_lock():
    for ci in idxs:
        case = cases[ci]
        data = gen(ref, case, weights, seed=case.get("seed", 1))
        for v in variants:
            saved = {}
            for kv in [x for x in v.split(";") if x]:
                k, val = kv.split("=")
                saved[k] = getattr(L, k)
                setattr(L, k, type(saved[k])(eval(val)))
            g, _ = capture(impl, data)
            for _ in range(3):
                flush_l2(); g.replay()
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                for _ in range(reps):
                    flush_l2(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
            fn = tempfile.mktemp(suffix=".json"); prof.export_chrome_trace(fn)
            ev = sorted([e for e in json.load(open(fn))["traceEvents"] if e.get("cat") == "kernel"], key=lambda e: e["ts"]); os.remove(fn)
            groups, cur = [], []
            for e in ev:
                if "reduce_kernel" in e["name"]:
                    if cur: groups.append(cur)
                    cur = []
                else:
                    cur.append(e)
            if cur: groups.append(cur)
            n = statistics.mode([len(x) for x in groups]); groups = [x for x in groups if len(x) == n]
            span = statistics.median(x[-1]["ts"] + x[-1]["dur"] - x[0]["ts"] for x in groups)
            parts = []
            for k in range(n):
                nm = groups[0][k]["name"].split("(")[0][-28:]
                parts.append(f"{nm.strip()}:{statistics.median(x[k]['dur'] for x in groups):.1f}")
            print(f"== case {ci} {case.get('load')} {case.get('layer')} grid {grid} [{v or 'default'}]: span {span:.1f} | " + " | ".join(parts), flush=True)
            for k, val in saved.items():
                setattr(L, k, val)
            del g
