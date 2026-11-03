"""Correctness stress of the scored verify shapes with many fresh input seeds (the judge checks every timed call).
usage: python dev/pq0_stress.py layer.py N [shapes=v16s,v16f,v32s,v32f] [seed0]   (knobs via MUSE_* env, e.g. MUSE_A_PQ0_MINB=16)
Prints per-shape pass counts, the worst update / attention errors vs bound, and every failure message."""
import sys, os, json, importlib.util, traceback, re
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
N = int(sys.argv[2])
want = (sys.argv[3] if len(sys.argv) > 3 else "v16s,v16f,v32s,v32f").split(",")
seed0 = int(sys.argv[4]) if len(sys.argv) > 4 else 9100
cases = json.load(open("/work/muse_decode_layer/cases.json"))
names = {("decode 1", "sliding"): "d1s", ("decode 1", "full"): "d1f", ("decode 16", "sliding"): "d16s", ("decode 16", "full"): "d16f",
         ("decode 32", "sliding"): "d32s", ("decode 32", "full"): "d32f", ("verify 1", "sliding"): "v1s", ("verify 1", "full"): "v1f",
         ("verify 16", "sliding"): "v16s", ("verify 16", "full"): "v16f", ("verify 32", "sliding"): "v32s", ("verify 32", "full"): "v32f"}
RS = os.environ.get("RS", "7566792160692502263")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=(int(RS) if RS else None))
st = L.prepare(w)
for b in cases["benchmarks"]:
    nm = names[(b["load"], b["layer"])]
    if nm not in want:
        continue
    case = {k: v for k, v in b.items() if k not in ("load", "weight", "repeats", "seed")}
    npass, worst = 0, 0.0
    for i in range(N):
        try:
            data = H.gen(ref, case, w, seed=seed0 + 97 * i + b["seed"])
            out = L.kernel_fn(data, st)
            torch.cuda.synchronize()
            ok, msg = H.check(ref, data, out, w)
            m = re.findall(r"error ([0-9.e+-]+) \(worst row [0-9.e+-]+\) \[bound ([0-9.e+-]+)\]", msg)
            for e_, b_ in m:
                worst = max(worst, float(e_) / float(b_))
            if ok:
                npass += 1
            else:
                print(f"FAIL {nm} seed {seed0 + 97 * i + b['seed']}: {msg[:400]}", flush=True)
            del data, out
        except Exception as e:
            print(f"ERROR {nm} {type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}", flush=True)
    print(f"STRESS {nm}: {npass}/{N} pass, worst error/bound {worst:.3f}", flush=True)
