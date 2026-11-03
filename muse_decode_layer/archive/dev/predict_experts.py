"""How well does the pre-attention stream predict the local expert set? (judge-like router seed)"""
import sys, os, json, torch
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer")
from run import load_module  # noqa
pdir = "/work/muse_decode_layer"
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
ns = int(sys.argv[1]) if len(sys.argv) > 1 else 4
a1, b1 = ref.residual_coefficients(w["attn_residual_gate"])
print("alpha1 mean %.3f beta1 mean %.3f" % (a1.mean(), b1.mean()))
def local_sets(h, ls):
    ids = ref.route(h, w)[1].topk(ref.TOP_K, dim=-1).indices
    loc = ids[(ids >= ls) & (ids < ls + 32)] - ls
    cnt = torch.bincount(loc.flatten(), minlength=32)
    return cnt
with torch.no_grad():
    for c in cases:
        if c["layer"] != "sliding": continue
        out = []
        for j in range(ns):
            seed = c["seed"] + 1000 * j
            kw = {k: v for k, v in c.items() if k not in ("load", "weight", "repeats", "seed")}
            d = ref.generate_input(**kw, seed=seed)
            fr = ref.ref_front(d, w)
            h = fr["h"]
            ids = ref.route(h, w)[1].topk(ref.TOP_K, dim=-1).indices
            ls = 32 * int(torch.bincount((ids // 32).flatten(), minlength=8).argmax())
            act = local_sets(h, ls)
            # predictor 1: pre-attention stream only (alpha1 * stream, the attention term dropped)
            s1 = a1 * d["stream"].float()
            hp = ref._rms(s1) * (1.0 + w["pre_ffn_norm"].float())
            pr = local_sets(hp, ls)
            # predictor 2: per-expert prior (mean over tokens of biased scores): rank experts in the range
            E = int((act > 0).sum())
            A = set((act > 0).nonzero().flatten().tolist())
            P = set((pr > 0).nonzero().flatten().tolist())
            # route-weighted coverage: fraction of active experts' bytes predicted
            hit = len(A & P); waste = len(P - A)
            # top-K by predicted count, K = |P|
            out.append(f"E={E} P={len(P)} hit={hit} waste={waste}")
        print(f"{c['load']:10s} " + " | ".join(out), flush=True)
