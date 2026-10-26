# MoE startup with cold vs warm instruction cache: replay after an L2 flush, then replay again (code warm in L2)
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
mod = impl.mod._moe_mod()
for ci in [int(x) for x in sys.argv[2].split(",")]:
    case = cases["benchmarks"][ci]
    data = gen(ref, case, weights, seed=case.get("seed", 1))
    g, _ = capture(impl, data)
    for _ in range(3): g.replay()
    torch.cuda.synchronize()
    out = {}
    for mode in ("cold", "warm", "cold", "warm"):
        if mode == "cold": flush_l2()
        g.replay(); torch.cuda.synchronize()
        t = mod.get_trace().cpu().view(132, 128).double()
        t0 = t[:, 0].min()
        r = lambda k: ((t[:, k] - t0) / 1000.0)
        out.setdefault(mode, []).append((r(1).median().item(), r(2).median().item(), r(7).max().item()))
    for mode, v in out.items():
        print(f"case {ci} {mode}: sched_built " + " ".join(f"{a:.1f}" for a, _, _ in v) + " | first_stage " + " ".join(f"{b:.1f}" for _, b, _ in v) + " | end " + " ".join(f"{c:.1f}" for _, _, c in v))
