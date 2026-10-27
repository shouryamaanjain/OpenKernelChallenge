"""early-routing check: flag protocol state per call + judge-style graph-replay timing with _MOEER 0 / 1.
python er_check.py layer.py"""
import sys, statistics, importlib.util, fcntl
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
fixed = H.graph_fixed_cost()
import os
ERS = [int(x) for x in os.environ.get("ERS", "0,1").split(",")]
for bs, ql, layer in ((16, 1, "sliding"), (32, 1, "sliding"), (16, 8, "sliding"), (32, 8, "sliding")):
    case = {"batch": bs, "ctx": 80000, "layer": layer, "page": 1, "dist": "soft", "q_len": ql, "spread": "agentic"}
    data = H.gen(ref, case, w, 12345)
    for k in range(2):
        g0 = int(st["mctrl"][512].item()); L.kernel_fn(data, st); torch.cuda.synchronize()
        print(f"bs {bs} q{ql}: gen before {g0}, flag {int(st['mrflag'][0].item())}, count {int(st['mrflag'][1].item())}, gen after {int(st['mctrl'][512].item())}", flush=True)
    gs = []
    for er in ERS:
        L._MOEER = er
        g, o = H.capture(lambda d: L.kernel_fn(d, st), data)
        gs.append(g)
    L._MOEER = 1
    t = H.time_pair(gs, 20, fixed)
    print(f"bs {bs} q{ql} {layer}: " + "  ".join(f"MOEER {e} {statistics.median(t[i]):7.1f}" for i, e in enumerate(ERS)), flush=True)
    continue
    a, b = statistics.median(t[0]), statistics.median(t[1])
    print(f"bs {bs} q{ql} {layer}: MOEER 0 {a:7.1f} us  MOEER 1 {b:7.1f} us  ratio {b / a:.4f}", flush=True)
