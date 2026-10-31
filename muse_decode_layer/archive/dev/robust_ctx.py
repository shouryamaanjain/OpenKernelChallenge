"""Robustness over contexts near the scored 80K: B in (1, 4, 16, 32) x q_len (1, 8) x layer x ctx (16000, 120000)."""
import os, sys, importlib.util, fcntl
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
st = L.prepare(w)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)   # after prepare / compiles
bad = 0
for ctx in (16000, 120000):
    for B in (1, 4, 16, 32):
        if ctx == 120000 and B == 32:
            continue
        for Lq in (1, 8):
            for layer in ("sliding", "full"):
                case = {"batch": B, "ctx": ctx, "layer": layer, "q_len": Lq, "page": 1, "spread": "agentic", "dist": "soft"}
                tag = f"B={B:2d} L={Lq} {layer:7s} ctx={ctx:6d}"
                try:
                    data = H.gen(ref, {**case, "seed": 555 + B + Lq}, w, 555 + B + Lq)
                    out = L.kernel_fn(data, st); torch.cuda.synchronize()
                    r = H.check(ref, data, out, w)
                    bad += not r[0]
                    print(tag, "ok" if r[0] else "BAD " + str(r[1])[:150], flush=True)
                except Exception as e:
                    bad += 1
                    print(tag, "ERROR", type(e).__name__, str(e)[:120], flush=True)
                del data
                torch.cuda.empty_cache()
print("CTX DONE bad", bad, flush=True)
