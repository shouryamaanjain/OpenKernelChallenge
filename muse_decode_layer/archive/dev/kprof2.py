"""Per-kernel timeline of a layer file's CUDA-graph replay (cold L2, judge-like routing), via torch.profiler (CUPTI).
usage: python dev/kprof.py layer.py IDX[,IDX...] [reps]   (IDX = cases.json benchmark index; lock taken after prepare)
Prints, per case, each kernel in replay order: start offset from the first kernel (median), duration (median), name."""
import sys, os, json, statistics, tempfile
import torch
PDIR = os.environ.get("KP_PDIR", "/work/muse_decode_layer")
sys.path.insert(0, "/work/harness"); sys.path.insert(0, PDIR)
from run import Impl, gen, load_module, capture, flush_l2, gpu_lock  # noqa
pdir = PDIR
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS) if hasattr(ref, "generate_weights") else None
impl = Impl(os.path.abspath(sys.argv[1]), "x", weights)
idxs = [int(i) for i in sys.argv[2].split(",")]
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 12
with gpu_lock():
    for ci in idxs:
        case = cases[ci]
        data = gen(ref, case, weights, seed=case.get("seed", 1))
        g, _ = capture(impl, data)
        for _ in range(3):
            flush_l2(); g.replay()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(reps):
                flush_l2()
                torch.cuda.synchronize()
                g.replay()
                torch.cuda.synchronize()
        fn = tempfile.mktemp(suffix=".json")
        prof.export_chrome_trace(fn)
        ev = [e for e in json.load(open(fn))["traceEvents"] if e.get("cat") == "kernel"]
        os.remove(fn)
        ev.sort(key=lambda e: e["ts"])
        groups, cur = [], []
        for e in ev:   # the L2 flush is a reduce kernel; it starts each replay group
            if "reduce_kernel" in e["name"] or "flush" in e["name"].lower():
                if cur: groups.append(cur)
                cur = []
                continue
            cur.append(e)
        if cur: groups.append(cur)
        n = statistics.mode([len(gp) for gp in groups])
        groups = [gp for gp in groups if len(gp) == n]
        tot = [gp[-1]["ts"] + gp[-1]["dur"] - gp[0]["ts"] for gp in groups]
        print(f"== case {ci} {case.get('load')} {case.get('layer')}: {len(groups)} replays, {n} kernels, span median {statistics.median(tot):.1f} us", flush=True)
        for k in range(n):
            st = statistics.median(gp[k]["ts"] - gp[0]["ts"] for gp in groups)
            du = statistics.median(gp[k]["dur"] for gp in groups)
            nm = groups[0][k]["name"]
            nm = nm.split("(")[0][-60:]
            print(f"   {k:2d} start {st:7.1f}  dur {du:6.1f}  end {st + du:7.1f}  {nm}", flush=True)
