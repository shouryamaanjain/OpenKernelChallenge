import os, sys, json
sys.path.insert(0, "/work/harness")
from run import Impl, capture, flush_l2, gen, gpu_lock, load_module  # noqa
import torch
pdir = "/work/muse_decode_layer"; sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
_g = ref.generate_weights
ref.generate_weights = lambda seed, device="cuda", router_seed=None: _g(seed, device=device, router_seed=7566792160692502263)
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
impl = Impl(os.path.abspath(sys.argv[1]), "impl", weights)
M = impl.mod
buf = torch.zeros(65536 * 4, dtype=torch.int64)
for idx in (8, 10):
    case = cases[idx]; data = gen(ref, case, weights, seed=case.get("seed", 1)); T = case["batch"] * case.get("q_len", 1)
    with gpu_lock():
        g, _ = capture(impl, data)
        for _ in range(3): g.replay()
        torch.cuda.synchronize(); M._load().mn_events(buf)
        res = []
        for r in range(5):
            flush_l2(); g.replay(); torch.cuda.synchronize(); M._load().mn_events(buf)
            v = buf.view(65536, 4); n = int((v[:, 0] > 0).sum()); rows = v[:n].tolist()
            mp = [(a, b, c) for a, b, k, c in rows if k == 3]
            t0 = min(a for a, b, c in mp)
            rms = sorted((b - t0) / 1e3 for a, b, c in mp if c < T); rt = sorted((b - t0) / 1e3 for a, b, c in mp if c >= T)
            res.append((rms[len(rms) // 2], rms[-1], rt[len(rt) // 2], rt[-1], len(rt)))
    print(case["load"], case["layer"], "moeprep exits from first entry (median of 5 reps): RMS CTAs med/max %.2f/%.2f | routing CTAs med/max %.2f/%.2f (n %d)" % tuple(sorted(x[i] for x in res)[2] if i < 4 else res[0][4] for i in range(5)))
