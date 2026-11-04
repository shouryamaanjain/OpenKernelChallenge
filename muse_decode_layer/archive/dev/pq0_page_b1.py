"""PQ0 robustness at verify B = 1 (q_len 8; _A_PQ0_B1) with dist 'outliers' / 'soft' / normal (judge checks), many seeds.
usage: python dev/pq0_outlier.py layer.py N"""
import sys, os, importlib.util, traceback
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
N = int(sys.argv[2])
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
st = L.prepare(w)
cases = []
for ctx in (3000, 80000):
    for layer in ("sliding", "full"):
        for dist in ("outliers", "normal", "soft"):
            cases.append({"batch": 1, "ctx": ctx, "layer": layer, "q_len": 8, "dist": dist})   # default page 64 -> attn_mod path
for c in cases:
    npass, worst = 0, 0.0
    for i in range(N):
        try:
            data = H.gen(ref, {**c, "seed": 5100 + 31 * i}, w, 5100 + 31 * i)
            out = L.kernel_fn(data, st); torch.cuda.synchronize()
            ok, msg = H.check(ref, data, out, w)
            npass += ok
            import re as _re
            for e_, b_ in _re.findall(r"error ([0-9.e+-]+) \(worst row [0-9.e+-]+\) \[bound ([0-9.e+-]+)\]", msg): worst = max(worst, float(e_) / float(b_))
            if not ok:
                print(f"FAIL {c} seed {5100 + 31 * i}: {msg[:300]}", flush=True)
        except Exception as e:
            print(f"ERROR {c} {type(e).__name__}: {e}", flush=True)
    print(f"PQ0OUT {c}: {npass}/{N} worst {worst:.3f}", flush=True)
