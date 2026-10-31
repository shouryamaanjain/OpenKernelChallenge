import sys, os, json, statistics
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer")
import torch
from run import Impl, gen, load_module, capture, flush_l2, gpu_lock  # noqa
pdir = "/work/muse_decode_layer"
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
impl = Impl(os.path.abspath(sys.argv[1]), "x", weights)
ext = impl.mod._load()
with gpu_lock():
    for ci in [int(x) for x in sys.argv[2].split(",")]:
        case = cases[ci]
        data = gen(ref, case, weights, seed=case.get("seed", 1))
        g, _ = capture(impl, data)
        rows = []
        for r in range(15):
            flush_l2(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
            t = ext.bnd4_stamps().tolist()
            if r >= 3: rows.append([(t[i] - t[1]) / 1000.0 for i in (2, 3, 4, 5)])
        med = [statistics.median(x[i] for x in rows) for i in range(4)]
        print(f"case {ci} {case.get('load')} {case.get('layer')}: after wait -> combine {med[0]:.2f} | pre-exchange {med[1]:.2f} | exchange done {med[2]:.2f} | end {med[3]:.2f} us", flush=True)
