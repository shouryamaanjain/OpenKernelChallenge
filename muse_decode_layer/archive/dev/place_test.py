"""Does the moe kernel's speed depend on where its weights live? One impl, several copies of mw1/mw2 at different
physical placements, whole-layer graphs per copy, timed alternately (harness method).
usage: python place_test.py <impl.py> <bench_index> [--reps N] [--copies N]"""
import argparse, json, os, sys, statistics as stt
import torch
sys.path.insert(0, "/work/harness")
from run import Impl, gen, load_module, capture, time_pair, graph_fixed_cost, gpu_lock  # noqa
ap = argparse.ArgumentParser()
ap.add_argument("impl"); ap.add_argument("index", type=int); ap.add_argument("--reps", type=int, default=30)
ap.add_argument("--copies", type=int, default=3)
args = ap.parse_args()
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
impl = Impl(os.path.abspath(args.impl), "impl", weights)
st0 = impl.state
sts = [st0]
pads = []
for c in range(1, args.copies):
    pads.append(torch.empty((c * 37 + 5) << 20, dtype=torch.uint8, device="cuda"))   # shift the placement
    s = dict(st0)
    for k in os.environ.get("PLACE_KEYS", "mw1,mw2").split(","):
        s[k] = st0[k].clone()
    sts.append(s)
for i, s in enumerate(sts):
    print(f"copy {i}: " + " ".join(f"{k}@{s[k].data_ptr() % (1 << 30):#x}" for k in os.environ.get("PLACE_KEYS", "mw1,mw2").split(",")))
case = cases[args.index]
data = gen(ref, case, weights, seed=case.get("seed", 1))
fns = [(lambda d, s=s: impl.mod.kernel_fn(d, s)) for s in sts]
with gpu_lock():
    fixed = graph_fixed_cost()
    graphs = [capture(f, data)[0] for f in fns]
    for rnd in range(3):
        ts = time_pair(graphs, args.reps, fixed)
        meds = [stt.median(t) for t in ts]
        print(f"round {rnd}: " + "  ".join(f"copy{i} {m:7.1f}" for i, m in enumerate(meds)), flush=True)
