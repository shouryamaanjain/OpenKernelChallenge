"""exactness: layer outputs of knob variants on the same input, vs a repeat of the base (run-to-run noise)."""
import sys, json, importlib.util
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
knob, val = sys.argv[2], int(sys.argv[3])
sel = [tuple(x.split(":")) for x in sys.argv[4].split(",")]
st = L.prepare(w)
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
for c in cases:
    if (c["load"], c["layer"]) not in sel: continue
    cc = {k: v for k, v in c.items() if k not in ("load", "weight", "repeats")}
    data = H.gen(ref, cc, w, c["seed"])
    outs = []
    for v in (0, 0, val):
        setattr(L, knob, v)
        o = L.kernel_fn(data, st); torch.cuda.synchronize()
        outs.append([t.clone() for t in o])
    setattr(L, knob, 0)
    d = lambda a, b: max(float((x.float() - y.float()).abs().max()) for x, y in zip(a, b))
    print(f"{c['load']} {c['layer']}: base-vs-base max diff {d(outs[0], outs[1]):.3e}  base-vs-{knob}={val} {d(outs[0], outs[2]):.3e}", flush=True)
