# A/B of one implementation under different environment settings (separate module instances per setting)
import os, sys, json, statistics as st, importlib
sys.path.insert(0, "/work/harness")
from run import Impl, gen, load_module, capture, time_pair, graph_fixed_cost, gpu_lock  # noqa
import torch
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
path = sys.argv[1]; envs = sys.argv[2].split(";"); idxs = [int(x) for x in sys.argv[3].split(",")]; reps = int(sys.argv[4])
impls = []
for i, e in enumerate(envs):
    for kv in e.split(","):
        if kv: k, v = kv.split("="); os.environ[k] = v
    impls.append(Impl(path, f"envimpl{i}", weights))
with gpu_lock():
    fixed = graph_fixed_cost()
    for ci in idxs:
        data = gen(ref, cases[ci], weights, seed=cases[ci].get("seed", 1))
        graphs = [capture(im, data)[0] for im in impls]
        ts = time_pair(graphs, reps, fixed)
        print(ci, cases[ci]["load"], cases[ci]["layer"], " ".join(f"{st.median(t):7.1f}" for t in ts), flush=True)
