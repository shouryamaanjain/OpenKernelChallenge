"""M8BR race stress: for N fresh d1 inputs, run kernel_fn with _M8BR 0 / 1 / 1 on the same data and compare outputs
(a zst race would drop or duplicate whole 64-float partial blocks -> gross differences), plus the judge's check on each.
usage: python dev/m8br_stress.py layer.py N [shapes=d1s,d1f]"""
import sys, os, json, importlib.util, re
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
N = int(sys.argv[2])
want = (sys.argv[3] if len(sys.argv) > 3 else "d1s,d1f").split(",")
cases = json.load(open("/work/muse_decode_layer/cases.json"))
names = {("decode 1", "sliding"): "d1s", ("decode 1", "full"): "d1f"}
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
st = L.prepare(w)


def flat(o):
    if isinstance(o, torch.Tensor):
        return [o]
    if isinstance(o, dict):
        return [t for k in sorted(o) for t in flat(o[k])]
    if isinstance(o, (list, tuple)):
        return [t for x in o for t in flat(x)]
    return []


def rd(a, b):
    return max(((x.float() - y.float()).abs().max() / y.float().abs().max().clamp_min(1e-30)).item() for x, y in zip(a, b))


for b in cases["benchmarks"]:
    nm = names.get((b["load"], b["layer"]))
    if nm not in want:
        continue
    case = {k: v for k, v in b.items() if k not in ("load", "weight", "repeats", "seed")}
    worst01, worst11, fails = 0.0, 0.0, 0
    for i in range(N):
        data = H.gen(ref, case, w, seed=5000 + 97 * i + b["seed"])
        L._M8BR = 0
        o0 = [t.clone() for t in flat(L.kernel_fn(data, st))]
        L._M8BR = int(os.environ.get('BRV', '1'))
        out1 = L.kernel_fn(data, st); torch.cuda.synchronize()
        ok, msg = H.check(ref, data, out1, w)
        o1 = [t.clone() for t in flat(out1)]
        o2 = [t.clone() for t in flat(L.kernel_fn(data, st))]
        torch.cuda.synchronize()
        worst01 = max(worst01, rd(o1, o0)); worst11 = max(worst11, rd(o2, o1))
        if not ok:
            fails += 1
            print(f"FAIL {nm} {i}: {msg[:300]}", flush=True)
        del data, out1
    L._M8BR = 0
    print(f"M8BR STRESS {nm}: {N - fails}/{N} judge pass; max rel diff BR vs red {worst01:.3e}, BR vs BR {worst11:.3e}", flush=True)
