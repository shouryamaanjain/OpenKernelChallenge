"""A7 phase stamps in-layer (H100): per-CTA DBG slots, medians over CTAs relative to the median PDL-wait return (slot 15)."""
import sys, os, json, statistics, torch
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer")
from run import Impl, gen, load_module, capture, flush_l2, gpu_lock  # noqa
pdir = "/work/muse_decode_layer"
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
impl = Impl(os.path.abspath(sys.argv[1]), "x", weights)
L = impl.mod
names = {0: "entry", 15: "wait", 1: "s1", 8: "s8", 9: "s9", 10: "q", 11: "newkv", 2: "loop0", 12: "tile0", 13: "tile0c", 3: "loopend", 4: "merge", 14: "m14", 6: "m6", 5: "end"}
for ci in [int(i) for i in sys.argv[2].split(",")]:
    case = cases[ci]
    data = gen(ref, case, weights, seed=case.get("seed", 1))
    g, _ = capture(impl, data)
    buf = L._A7DBG[0]
    res = []
    with gpu_lock():
        for r in range(8):
            buf.zero_()
            flush_l2(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
            a = buf.view(-1, 16).cpu()
            used = a[:, 15] > 0
            a = a[used].double()
            w = a[:, 15].median()
            row = {}
            for k in names:
                col = a[:, k]
                col = col[col > 0]
                if col.numel():
                    row[k] = (float((col - w).median()) / 1e3, float((col - w).max()) / 1e3)
            res.append((int(used.sum()), row))
    n = res[-1][0]
    out = []
    for k in [0, 15, 1, 8, 9, 10, 11, 2, 12, 13, 3, 4, 14, 6, 5]:
        vals = [r[1][k] for r in res[2:] if k in r[1]]
        if vals:
            out.append(f"{names[k]} {statistics.median(v[0] for v in vals):.2f}/{statistics.median(v[1] for v in vals):.2f}")
    print(f"case {ci} {case['load']} {case['layer']} CTAs={n}: " + " | ".join(out), flush=True)
