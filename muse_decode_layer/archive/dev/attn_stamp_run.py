"""In-layer per-CTA attention stamps (entry / PDL-wait return / end) of the q_len-1 attn_kernel for scored shapes.
python attn_stamp_run.py layer_with_stamps.py idx[,idx...]  (benchmark indices: 0 d1s, 2 d16s, 4 d32s)"""
import os, sys, json, statistics
sys.path.insert(0, "/work/harness")
from run import Impl, capture, flush_l2, gen, gpu_lock, load_module  # noqa
import torch
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
_g = ref.generate_weights
ref.generate_weights = lambda seed, device="cuda", router_seed=None: _g(seed, device=device, router_seed=7566792160692502263)
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
impl = Impl(os.path.abspath(sys.argv[1]), "impl", weights)
am = impl.mod._attn_mod()
buf = torch.zeros(8192 * 4, dtype=torch.int64)
for idx in [int(x) for x in sys.argv[2].split(",")]:
    case = cases[idx]
    data = gen(ref, case, weights, seed=case.get("seed", 1))
    with gpu_lock():
        g, _ = capture(impl, data)
        for _ in range(3): g.replay()
        torch.cuda.synchronize()
        am.attn_stamps(buf)
        rows = []
        for r in range(5):
            flush_l2(); g.replay(); torch.cuda.synchronize()
            am.attn_stamps(buf)
            v = buf.view(8192, 4)
            ok = v[:, 0] > 0
            e, w, en = v[ok, 0].double(), v[ok, 1].double(), v[ok, 3].double()
            t0 = e.min()
            rows.append(((e - t0) / 1e3, (w - t0) / 1e3, (en - t0) / 1e3))
    e, w, en = rows[-1]
    n = e.numel()
    q = lambda t, f: float(t.sort().values[min(n - 1, int(f * n))])
    wait_med = q(w, 0.5)
    late = int((e > wait_med - 0.3).sum())
    print(f"{case['load']} {case['layer']}: {n} CTAs | entry med {q(e, .5):.2f} p90 {q(e, .9):.2f} max {q(e, 1):.2f} | "
          f"wait-return min {q(w, 0):.2f} med {wait_med:.2f} max {q(w, 1):.2f} | CTAs entering after the wait {late} | "
          f"end med {q(en, .5):.2f} max {q(en, 1):.2f} | post-wait (end max - wait med) {q(en, 1) - wait_med:.2f} us", flush=True)
