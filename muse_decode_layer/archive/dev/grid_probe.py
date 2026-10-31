"""Which grid sizes do the layer's kernels launch with (cuBLAS nvjet GEMMs in particular)? Profiles one eager call per
shape with torch.profiler and prints kernel name / grid / block / duration from the chrome trace.
usage (container): flock /work/.gpu.lock python dev/grid_probe.py layer.py v16s,v32s"""
import os, sys, json, importlib.util, tempfile
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401 (judge-like router seed)
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
st = L.prepare(w)
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
want = sys.argv[2].split(",")
from torch.profiler import profile, ProfilerActivity
for c in cases:
    tag = {"decode 1": "d1", "decode 16": "d16", "decode 32": "d32", "verify 1": "v1", "verify 16": "v16", "verify 32": "v32"}[c["load"]] + c["layer"][0]
    if tag not in want:
        continue
    cc = {k: v for k, v in c.items() if k not in ("load", "weight", "repeats")}
    data = H.gen(ref, cc, w, c["seed"])
    for _ in range(2):
        L.kernel_fn(data, st)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        L.kernel_fn(data, st)
        torch.cuda.synchronize()
    fn = tempfile.mktemp(suffix=".json")
    prof.export_chrome_trace(fn)
    ev = json.load(open(fn))["traceEvents"]
    ks = [e for e in ev if e.get("cat") == "kernel"]
    ks.sort(key=lambda e: e["ts"])
    t0 = ks[0]["ts"] if ks else 0
    print(f"== {tag}")
    for e in ks:
        a = e.get("args", {})
        print(f"  {e['ts'] - t0:8.1f} +{e['dur']:7.1f} us  grid {str(a.get('grid')):16s} block {str(a.get('block')):14s} smem {a.get('shared memory', '?'):>6} regs {a.get('registers per thread', '?'):>4}  {e['name'][:90]}")
