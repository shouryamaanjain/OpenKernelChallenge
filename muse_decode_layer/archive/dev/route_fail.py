"""Failure rate of the reference's checks (incl. routing) over many fresh inputs per case (judge-like routing seed)."""
import json, os, sys, collections, torch
sys.path.insert(0, "/work/harness")
from run import Impl, gen, load_module, check  # noqa
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
impl = Impl(os.path.abspath(sys.argv[1]), "impl", weights)
N = int(sys.argv[3]) if len(sys.argv) > 3 else 30
for ci in [int(x) for x in sys.argv[2].split(",")]:
    fails = collections.Counter()
    for k in range(N):
        case = dict(cases[ci]); case["seed"] = 100000 + 7919 * k + ci
        data = gen(ref, case, weights, seed=case["seed"])
        out = impl(data); torch.cuda.synchronize()
        ok, msg = check(ref, data, out, weights)
        if not ok:
            fails[msg.split(":")[0][:40]] += 1
            print(f"  case {ci} sample {k} FAIL: {msg[:160]}", flush=True)
    print(f"case {ci} ({cases[ci]['load']} {cases[ci]['layer']}): {sum(fails.values())}/{N} failed {dict(fails)}", flush=True)
