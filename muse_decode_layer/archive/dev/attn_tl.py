"""Per-CTA timeline of the q_len-1 attention kernel inside the layer (trace build), last of N cold-L2 graph replays.
usage: python attn_tl.py <trace_build.py> <bench_index> [--reps N]"""
import argparse, json, os, sys
import torch
sys.path.insert(0, "/work/harness")
from run import Impl, capture, flush_l2, gen, gpu_lock, load_module  # noqa
ap = argparse.ArgumentParser()
ap.add_argument("impl"); ap.add_argument("index", type=int); ap.add_argument("--reps", type=int, default=5)
args = ap.parse_args()
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
cases = json.load(open(os.path.join(pdir, "cases.json")))
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
impl = Impl(os.path.abspath(args.impl), "impl", weights)
case = cases["benchmarks"][args.index]
print("case", case)
data = gen(ref, case, weights, seed=case.get("seed", 1))
names = ["entry", "issued", "waited", "staged", "prepped", "loopend", "merged", "end"]
with gpu_lock():
    g, _ = capture(impl, data)
    acc = []
    for r in range(args.reps):
        flush_l2(); g.replay(); torch.cuda.synchronize()
        tr = impl.mod._attn_mod().attn_trace().view(-1, 8)
        n = int((tr[:, 0] > 0).sum().item())
        acc.append(tr[:n].clone())
for tr in acc[-2:]:
    t0 = tr[:, 0].min().item()
    print(f"ctas {tr.shape[0]}")
    for j, nm in enumerate(names):
        v = sorted(((tr[:, j] - t0).float() / 1000).tolist())
        print(f"   {nm:8s} min {v[0]:6.2f}  med {v[len(v)//2]:6.2f}  max {v[-1]:6.2f} us")
