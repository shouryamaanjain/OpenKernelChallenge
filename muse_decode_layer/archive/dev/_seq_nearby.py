"""Sequence of nearby shapes on one prepared layer, eager kernel_fn first (blocking launches find the faulting kernel),
then graph capture + replay; optional SGLang baseline prepare/capture in between (as dev/nearby.py).
usage: python dev/_seq_nearby.py layer.py 'bs:layer:q,...' [with_baseline 0/1]"""
import os, sys, importlib.util, traceback
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
withb = len(sys.argv) > 3 and sys.argv[3] == "1"
st = L.prepare(w)
if withb:
    B = H.load_module("/work/muse_decode_layer/baseline.py", "baseline")
    sb = B.prepare(w)
for sh in sys.argv[2].split(","):
    bs, layer, ql = sh.split(":")
    case = {"batch": int(bs), "ctx": 80000, "layer": layer, "page": 1, "dist": "soft", "q_len": int(ql)}
    if int(bs) > 1:
        case["spread"] = "agentic"
    data = H.gen(ref, case, w, 12345)
    o = L.kernel_fn(data, st); torch.cuda.synchronize()
    print(sh, "eager", H.check(ref, data, o, w)[0], flush=True)
    g1, o1 = H.capture(lambda d: L.kernel_fn(d, st), data)
    if withb:
        g2, o2 = H.capture(lambda d: B.kernel_fn(d, sb), data)
    g1.replay(); torch.cuda.synchronize()
    print(sh, "graph", H.check(ref, data, o1, w)[0], flush=True)
