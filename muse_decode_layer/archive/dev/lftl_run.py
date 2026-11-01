"""lfin phase stamps in-layer (H100): per-CTA globaltimer at entry / after the PDL wait / posg loaded / ybuf rows in /
reduction done / stored; medians over CTAs and replays, relative to each replay's median wait-return."""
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
for ci in [int(i) for i in sys.argv[2].split(",")]:
    case = cases[ci]
    data = gen(ref, case, weights, seed=case.get("seed", 1))
    g, _ = capture(impl, data)
    T = case["batch"] * case.get("q_len", 1)
    xe = None
    for k, v in L._X__EXTS.items():
        xe = v
    buf = torch.zeros(4096 * 8, dtype=torch.int64, device="cuda")
    res = []
    with gpu_lock():
        for r in range(8):
            flush_l2(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
            xe.okc_lftl(buf)
            a = buf.view(4096, 8)[:T].cpu().double()
            w = a[:, 1].median()
            res.append([float((a[:, j] - w).median()) / 1e3 for j in (0, 1, 2, 3, 4, 5)] + [float((a[:, 5] - w).max()) / 1e3])
    med = [statistics.median(x[j] for x in res[2:]) for j in range(7)]
    print(f"case {ci} {case['load']} {case['layer']} T={T}: entry {med[0]:.2f} wait 0 posg {med[2]:.2f} ybuf {med[3]:.2f} red {med[4]:.2f} end {med[5]:.2f} (max {med[6]:.2f}) us", flush=True)
