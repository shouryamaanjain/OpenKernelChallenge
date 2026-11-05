"""Held-out weight seeds focused on the OFK ring range (T 9-32) for final60g."""
import sys, importlib.util, traceback
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
picks = []
for b in (9, 12, 16, 17, 20, 24):
    for lay in ("sliding", "full"):
        picks.append({"batch": b, "ctx": 20000, "layer": lay, "page": 1, "spread": "agentic", "dist": "soft"})
picks.append({"batch": 2, "ctx": 9000, "layer": "sliding", "q_len": 8, "page": 1})
picks.append({"batch": 3, "ctx": 9000, "layer": "full", "q_len": 8, "page": 1})
bad = 0; n = 0
for seed in [int(x) for x in sys.argv[2].split(",")]:
    try:
        w = ref.generate_weights(seed, device="cuda")
        st = L.prepare(w)
        for i, case in enumerate(picks):
            data = H.gen(ref, case, w, seed=4242 + i)
            out = L.kernel_fn(data, st)
            torch.cuda.synchronize()
            ok, msg = H.check(ref, data, out, w)
            g, outg = H.capture(lambda d: L.kernel_fn(d, st), data)
            g.replay(); torch.cuda.synchronize()
            ok2, msg2 = H.check(ref, data, outg, w)
            n += 1; bad += int(not (ok and ok2))
            if not (ok and ok2): print(f"seed {seed} FAIL {case}: eager {msg[:100]} | graph {msg2[:100]}", flush=True)
        del st, w; torch.cuda.empty_cache()
        print(f"seed {seed} done", flush=True)
    except Exception as e:
        bad += 1; print(f"seed {seed} ERROR {type(e).__name__}: {e}\n{traceback.format_exc()[-1200:]}", flush=True)
print(f"RING-SEEDS runs {n} bad {bad}", flush=True)
