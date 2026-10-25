"""MOE_TRACE build: item completion stamps (slots 10 + k) of the slowest / median / fastest CTAs by consumer_done."""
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
    t0 = t[:, 0].min()
    cd = ((t[:, 5] - t0) / 1000).tolist()
    order = sorted(range(132), key=lambda c: -cd[c])
    print("case", ci, case["load"], case["layer"], "consumer_done max/med/min", round(max(cd), 1), round(statistics.median(cd), 1), round(min(cd), 1))
    for c in order[:5] + [order[66], order[-1]]:
        it = sorted((t[c, 10 + k] - t0).item() / 1000 for k in range(90) if t[c, 10 + k] > 0)
        ds = [round(b - a, 1) for a, b in zip([0] + it, it)]
        big = [(i, d) for i, d in enumerate(ds) if d > 5]
        print(f"  cta {c:3d} done {cd[c]:6.1f}: {len(it)} items; long gaps (idx, us) {big[:8]}; first {round(it[0], 1) if it else 0}")
        if os.environ.get("ALL") and c == order[0]:
            print("    stamps:", [round(x, 1) for x in it])
            t2 = mod.get_trace2().cpu().view(132, 64)
            kinds = [int(t2[c, j].item()) for j in range(len(it))]
            print("    items (kind, e, mt):", [((k >> 24) & 0xff, (k >> 16) & 0xff, (k >> 4) & 0xfff) for k in kinds])
