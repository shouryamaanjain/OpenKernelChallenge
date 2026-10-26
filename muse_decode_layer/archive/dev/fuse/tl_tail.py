import json, os, sys, torch
sys.path.insert(0, "/work/harness")
from run import Impl, capture, flush_l2, gen, load_module, gpu_lock  # noqa
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
cases = json.load(open(os.path.join(pdir, "cases.json")))
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
impl = Impl(os.path.abspath(sys.argv[1]), "impl", weights)
lock = gpu_lock(); lock.__enter__()
case = cases["benchmarks"][int(sys.argv[2])]
data = gen(ref, case, weights, seed=case.get("seed", 1))
g, _ = capture(impl, data)
for _ in range(3): g.replay()
torch.cuda.synchronize()
mod = impl.mod._moe_mod()
flush_l2(); g.replay(); torch.cuda.synchronize()
t = mod.get_trace().cpu().view(132, 128).double()
t0 = t[:, 0].min()
r = lambda k: ((t[:, k] - t0) / 1000.0)
names = {0: "start", 2: "first_stage", 3: "first_w2", 5: "consumer_done", 6: "combine_done", 100: "B1_arrive", 101: "B1_pass",
         102: "rows_ready", 103: "B2_arrive", 104: "B2_pass", 105: "tail_end", 7: "end"}
for k, n in names.items():
    ok = t[:, k] > 0
    if ok.sum() == 0: continue
    c = r(k)[ok]
    print(f"  {n:14s} min {c.min():7.2f} med {c.median():7.2f} max {c.max():7.2f} (n={int(ok.sum())})")
