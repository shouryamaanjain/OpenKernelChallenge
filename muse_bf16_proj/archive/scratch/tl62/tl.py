"""Judge-like timeline: capture the layer graph per scored case, replay with an L2 flush before each replay
inside an NVTX range; run under nsys (--cuda-graph-trace=node) and parse with parse.py.
usage: python tl.py LAYER 'load:layer,...' REPS"""
import os, sys, json, importlib.util
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
sel = [tuple(x.split(":")) for x in sys.argv[2].split(",")]
reps = int(sys.argv[3])
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
st = L.prepare(w)
torch.cuda.synchronize()
for c in cases:
    if (c["load"], c["layer"]) not in sel:
        continue
    cc = {k: v for k, v in c.items() if k not in ("load", "weight", "repeats")}
    data = H.gen(ref, cc, w, c["seed"])
    g, out = H.capture(lambda d: L.kernel_fn(d, st), data)
    g.replay(); torch.cuda.synchronize()
    ok, msg = H.check(ref, data, out, w)
    print("check", c["load"], c["layer"], ok, flush=True)
    for _ in range(5):
        H.flush_l2(); g.replay()
    torch.cuda.synchronize()
    tag = f"{c['load'].replace(' ', '')}_{c['layer']}"
    torch.cuda.nvtx.range_push("TL_" + tag)
    for r in range(reps):
        H.flush_l2()
        torch.cuda.nvtx.range_push(f"R{r}")
        g.replay()
        torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for r in range(reps):
        H.flush_l2(); a.record(); g.replay(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3)
    ts.sort(); print("event-timed", tag, "median %.1f us" % ts[len(ts) // 2], flush=True)
