import json, os, sys, statistics
import torch
sys.path.insert(0, "/work/harness")
from run import Impl, capture, flush_l2, gen, load_module, gpu_lock  # noqa
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
_g = ref.generate_weights
ref.generate_weights = lambda seed, device="cuda", router_seed=None: _g(seed, device=device, router_seed=7566792160692502263)
cases = json.load(open(os.path.join(pdir, "cases.json")))
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
impl = Impl(os.path.abspath(sys.argv[1]), "impl", weights)
lock = gpu_lock(); lock.__enter__()
for ci in [int(x) for x in sys.argv[2].split(",")]:
    case = cases["benchmarks"][ci]
    data = gen(ref, case, weights, seed=case.get("seed", 1))
    g, _ = capture(impl, data)
    for _ in range(3): g.replay()
    torch.cuda.synchronize()
    mod = impl.mod._moe_mod()
    flush_l2(); g.replay(); torch.cuda.synchronize()
    t = mod.get_trace().cpu().view(132, 128).double()
    t2 = mod.get_trace2().cpu().view(132, 64).double()
    t0 = t[:, 0].min()
    def med(col):
        return statistics.median(((col - t0) / 1000).tolist())
    print("case", ci, "entry", round(med(t[:, 0]), 2), "ls_loaded", round(med(t2[:, 0]), 2), "routed(pre-sync)", round(med(t2[:, 2]), 2),
          "post-sync", round(med(t2[:, 3]), 2), "counted", round(med(t2[:, 4]), 2), "order_built", round(med(t2[:, 5]), 2),
          "sched(TRACE1)", round(med(t[:, 1]), 2), "first_stage", round(med(t[:, 2]), 2))
