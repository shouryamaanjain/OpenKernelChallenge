"""Router score error of a submission vs the reference (T > 32 cases): our h (bf16) and logits (pr hi + lo) vs ref_front."""
import json, os, sys, torch
sys.path.insert(0, "/work/harness")
from run import Impl, gen, load_module  # noqa
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
impl = Impl(os.path.abspath(sys.argv[1]), "impl", weights)
for ci in [int(x) for x in sys.argv[2].split(",")]:
    case = cases[ci]
    for seed in range(int(os.environ.get("NSEEDS", "3"))):
        data = gen(ref, case, weights, seed=case.get("seed", 1) + 1000 * seed)
        out = impl(data); torch.cuda.synchronize()
        h = impl.mod._DBG["h"].float(); pr = impl.mod._DBG["pr"]
        lg = (pr[:, 4096:4352] + pr[:, 4352:4608]).double()
        fr = ref.ref_front(data, weights)
        lr = fr["h"].double() @ weights["router"].double().T
        sc = torch.sigmoid(lg * ref.ROUTER_MULTIPLIER).float() + weights["router_bias"].float()
        rs = fr["biased"]
        herr = ((h - fr["h"]).norm(dim=1) / fr["h"].norm(dim=1))
        serr = (sc - rs).abs()
        # margin analysis: reference top-8 local experts with margin > 0.03 that we would drop (our top-8 by sc)
        ref_top = rs.topk(9, dim=-1)
        ninth = ref_top.values[:, 8:9]
        ours = sc.topk(8, dim=-1).indices
        print(f"case {ci} seed {seed}: h rel err mean {herr.mean():.2e} max {herr.max():.2e}; logit err max {(lg - lr).abs().max():.3f} "
              f"(|logit| mean {lr.abs().mean():.2f}); score err mean {serr.mean():.2e} p99.9 {serr.flatten().kthvalue(int(serr.numel()*0.999)).values:.2e} max {serr.max():.2e}", flush=True)
