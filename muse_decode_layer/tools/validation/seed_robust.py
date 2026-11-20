"""Held-out-weights robustness: prepare() + a few correctness cases under other weight seeds (same generator).
usage: python dev/seed_robust.py layer.py SEED[,SEED...]   (no timing; LT search off recommended: MUSE_LT_SEARCH=0)"""
import sys, os, json, importlib.util, traceback
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
cases = json.load(open("/work/muse_decode_layer/cases.json"))
picks = [c for c in cases["tests"] if c.get("batch") in (1, 33, 5, 16, 4)][:6] + [{k: v for k, v in b.items() if k not in ("load", "weight", "repeats")} for b in cases["benchmarks"][8:12:2]]
for seed in [int(x) for x in sys.argv[2].split(",")]:
    try:
        w = ref.generate_weights(seed, device="cuda")
        st = L.prepare(w)
        for i, case in enumerate(picks):
            data = H.gen(ref, case, w, seed=777 + i)
            out = L.kernel_fn(data, st)
            torch.cuda.synchronize()
            ok, msg = H.check(ref, data, out, w)
            print(f"seed {seed} {'PASS' if ok else 'FAIL'} {case}: {msg[:120]}", flush=True)
        del st, w
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"seed {seed} ERROR {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}", flush=True)
