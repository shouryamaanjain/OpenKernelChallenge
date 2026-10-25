"""Per-item completion stamps (MOE_TRACE slots 10 + item, consumer warp 0) for a few CTAs: unit durations."""
import json, os, sys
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
    t0 = t[:, 0].min()
    print("case", ci, case["load"], case["layer"])
    import statistics
    allds = []
    for cta in (0, 1, 50, 100, 131):
        it = [(t[cta, 10 + k] - t0).item() / 1000 for k in range(90) if t[cta, 10 + k] > 0]
        it.sort()
        ds = [round(b - a, 2) for a, b in zip(it, it[1:])]
        allds += ds
        print(f"  cta {cta}: {len(it)} items, first {it[0] if it else 0:.2f} last {it[-1] if it else 0:.2f}  diffs {ds[:24]}")
    if allds: print("  median unit gap", statistics.median(allds))
