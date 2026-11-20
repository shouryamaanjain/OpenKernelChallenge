"""q_len robustness: shapes with q_len not in {1, 8} (generic attention fallback), eager + one CUDA-graph replay.
python dev/qlen_sweep.py layer.py"""
import os, sys, importlib.util, fcntl
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
st = L.prepare(w)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
shapes = [(1, 2, "sliding", 4000, 1), (1, 4, "full", 6000, 1), (3, 4, "sliding", 5000, 1), (5, 2, "full", 3000, 1),
          (16, 4, "sliding", 20000, 1), (32, 4, "full", 20000, 1), (2, 3, "sliding", 2047, 1), (4, 4, "full", 7000, 64),
          (2, 16, "sliding", 3000, 1), (8, 2, "full", 80000, 1)]
bad = 0
for i, (B, Lq, layer, ctx, page) in enumerate(shapes):
    case = {"batch": B, "ctx": ctx, "layer": layer, "q_len": Lq, "page": page, "spread": "agentic", "dist": "soft"}
    tag = f"[{i:2d}] B={B:2d} L={Lq:2d} {layer:7s} ctx={ctx:6d} page={page}"
    try:
        data = H.gen(ref, {**case, "seed": 777 + i}, w, 777 + i)
        out = L.kernel_fn(data, st); torch.cuda.synchronize()
        r = H.check(ref, data, out, w)
        bad += not r[0]
        print(tag, "ok " if r[0] else "BAD " + str(r)[:200], flush=True)
    except Exception as e:
        bad += 1
        print(tag, "ERROR", type(e).__name__, str(e)[:200], flush=True)
# graph capture + replay on fresh inputs (judge-style)
case = {"batch": 4, "ctx": 6000, "layer": "sliding", "q_len": 4, "page": 1, "spread": "agentic", "dist": "soft"}
try:
    d0 = H.gen(ref, {**case, "seed": 901}, w, 901)
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            L.kernel_fn(d0, st)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        o = L.kernel_fn(d0, st)
    d1 = H.gen(ref, {**case, "seed": 902}, w, 902)
    for k_, v_ in d1.items():
        if torch.is_tensor(v_):
            d0[k_].copy_(v_)
    g.replay(); torch.cuda.synchronize()
    r = H.check(ref, d0, o, w)
    bad += not r[0]
    print("graph replay q_len 4:", "ok" if r[0] else "BAD " + str(r)[:200], flush=True)
except Exception as e:
    bad += 1
    print("graph replay ERROR", type(e).__name__, str(e)[:200], flush=True)
print("QLEN DONE bad", bad)
