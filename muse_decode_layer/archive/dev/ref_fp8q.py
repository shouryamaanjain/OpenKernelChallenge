"""How much of our router-score error comes from FP8 queries? Reference h / scores with bf16 vs FP8 queries."""
import json, os, sys, torch
sys.path.insert(0, "/work/harness")
from run import gen, load_module  # noqa
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
for ci in (9, 11, 0, 4):
    data = gen(ref, cases[ci], weights, seed=cases[ci]["seed"])
    a = ref.ref_front(data, weights, torch.bfloat16)
    b = ref.ref_front(data, weights, torch.float8_e4m3fn)
    herr = ((b["h"] - a["h"]).norm(dim=1) / a["h"].norm(dim=1))
    serr = (b["biased"] - a["biased"]).abs()
    print(f"case {ci}: h rel diff mean {herr.mean():.2e} max {herr.max():.2e}; score diff mean {serr.mean():.2e} max {serr.max():.2e}")
