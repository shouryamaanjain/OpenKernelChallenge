"""q_len-1 attention phase stamps (dev/ph/build_atph.py build) in the layer: per case and knob config, quantiles over
CTAs of each phase (us after the qkv GEMV's last CTA exit), median of PH_REP cold-L2 replays.
usage: atph_run.py build.py idx[,idx] 'cfg;cfg'   (cfg: K=v&K=v, values eval'd)"""
import os, sys, json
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
M = impl.mod
buf = torch.zeros(65536 * 4, dtype=torch.int64)
ph = torch.zeros(4096 * 8, dtype=torch.int64)
NREP = int(os.environ.get("PH_REP", "5"))
NM = ["entry", "wait", "loop start", "loop end", "merge start", "merge done", "arrived", "exit (finalizers)"]


def ev(mod, p):
    fn = getattr(mod, p + "_events", None)
    if fn is None:
        return []
    fn(buf)
    v = buf.view(65536, 4)
    n = int((v[:, 0] > 0).sum())
    return [tuple(int(x) for x in v[i].tolist()) for i in range(n)]


q = lambda v, f: v[min(len(v) - 1, int(f * len(v)))]
defaults = {}
for cfg in (sys.argv[3].split(";") if len(sys.argv) > 3 else [""]):
    for k, v in defaults.items():
        setattr(M, k, v)
    for kv in [x for x in cfg.split("&") if x.strip()]:
        k, v = kv.split("=", 1); k = k.strip()
        if k not in defaults:
            defaults[k] = getattr(M, k)
        setattr(M, k, eval(v))
    for idx in [int(x) for x in sys.argv[2].split(",")]:
        case = cases[idx]
        data = gen(ref, case, weights, seed=case.get("seed", 1))
        acc = {}
        with gpu_lock():
            g, _ = capture(impl, data)
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize()
            for r in range(NREP + 1):
                flush_l2(); g.replay(); torch.cuda.synchronize()
                qk = ev(M._uk_mod(), "uk") + (ev(M._proj_mod(), "pj") if hasattr(M, "_proj_mod") else [])
                for p_ in ("at", "mn"):
                    ev(M._attn_mod() if p_ == "at" else M._load(), p_)
                M._attn_mod().at_ph(ph)
                if r == 0 or not qk:
                    continue
                pred = max(e[1] for e in qk)
                P = ph.view(4096, 8)
                ok = (P[:, 0] > pred - 3_000_000) & (P[:, 0] < pred + 3_000_000)
                for k in range(8):
                    vals = sorted(float(x - pred) / 1e3 for x in P[ok][:, k].tolist() if x > pred - 3_000_000)
                    if vals:
                        acc.setdefault(k, []).append((len(vals), q(vals, 0), q(vals, .5), q(vals, .9), q(vals, 1)))
        print(f"== [{cfg or 'defaults'}] {case['load']} {case['layer']}: attention phases, us after the qkv's last CTA exit", flush=True)
        for k in sorted(acc):
            lst = acc[k]
            med = [sorted(x[i] for x in lst)[len(lst) // 2] for i in range(5)]
            print(f"  {NM[k]:18s} n {int(med[0]):4d} | min {med[1]:7.2f} med {med[2]:7.2f} p90 {med[3]:7.2f} max {med[4]:7.2f}", flush=True)
