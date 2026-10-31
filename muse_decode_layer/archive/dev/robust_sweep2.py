"""Robustness sweep (nearby shapes): batch x q_len x layer over many batch sizes, short contexts (+ a few long), judge-like
router; correctness vs the reference. Stops at the first error that leaves the CUDA context broken.
python dev/robust_sweep.py layer.py [start_index]"""
import os, sys, importlib.util, fcntl
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
st = L.prepare(w)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)   # after prepare / compiles
shapes = []
for B in (2, 3, 5, 8, 11, 12, 13, 14, 17, 18, 20, 22, 24, 25, 28, 33, 36, 40):
    for Lq in (8, 1):
        for layer in ("full", "sliding"):
            shapes.append((B, Lq, layer, 4000))
for B in (48, 64):
    for layer in ("full", "sliding"):
        shapes.append((B, 1, layer, 4000))
shapes += [(24, 8, "full", 80000), (24, 8, "sliding", 80000), (13, 8, "full", 80000), (40, 8, "full", 30000), (8, 8, "full", 80000)]
if os.environ.get("SWEEP_SHAPES"):
    shapes = [tuple(int(v) if v.isdigit() else v for v in t.split(":")) for t in os.environ["SWEEP_SHAPES"].split(",")]
bad = 0
for i, (B, Lq, layer, ctx) in enumerate(shapes):
    if i < start:
        continue
    case = {"batch": B, "ctx": ctx, "layer": layer, "q_len": Lq, "page": 1, "spread": "agentic", "dist": "soft"}
    tag = f"[{i:3d}] B={B:2d} L={Lq} {layer:7s} ctx={ctx:6d} T={B * Lq:4d}"
    try:
        data = H.gen(ref, {**case, "seed": 4321 + i}, w, 4321 + i)
        out = L.kernel_fn(data, st); torch.cuda.synchronize()
        r = H.check(ref, data, out, w)
        bad += not r[0]
        print(tag, "ok " if r[0] else "BAD " + str(r)[:160], flush=True)
    except Exception as e:
        bad += 1
        print(tag, "ERROR", type(e).__name__, str(e)[:140], flush=True)
        try:
            torch.zeros(1, device="cuda").add_(1); torch.cuda.synchronize()
        except Exception:
            print("CONTEXT BROKEN at", i, flush=True)
            break
print("SWEEP DONE bad", bad, flush=True)
