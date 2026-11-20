"""Correctness sweep for MoE W-path changes on shapes outside the scored set (more token counts per expert):
batch x q_len over T = 9 .. 320, short contexts, several seeds, judge-like router; eager + one graph replay.
python dev/wstep8_stress.py layer.py [seeds]"""
import os, sys, importlib.util, fcntl
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
nseed = int(sys.argv[2]) if len(sys.argv) > 2 else 3
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
cases = [(9, 1), (20, 1), (40, 1), (9, 8), (12, 8), (20, 8), (24, 8), (33, 8), (40, 8)]
bad = 0
for B, Lq in cases:
    for layer in ("sliding", "full"):
        for k in range(nseed):
            case = {"batch": B, "ctx": 4000, "layer": layer, "q_len": Lq, "page": 1, "spread": "agentic", "dist": "soft"}
            data = H.gen(ref, {**case, "seed": 1000 + 97 * k + B}, w, 1000 + 97 * k + B)
            out = L.kernel_fn(data, st); torch.cuda.synchronize()
            r1 = H.check(ref, data, out, w)
            g, outg = H.capture(lambda d: L.kernel_fn(d, st), data)
            g.replay(); torch.cuda.synchronize()
            r2 = H.check(ref, data, outg, w)
            ids = out[2]; ls = int(data["local_start"].item())
            loc = (ids.long() - ls) % 256; loc = loc[loc < 32]
            cnt = sorted([c for c in torch.bincount(loc, minlength=32).tolist() if c], reverse=True)
            ok = bool(r1[0]) and bool(r2[0])
            bad += not ok
            print(f"T={B * Lq:4d} B={B:2d} L={Lq} {layer:7s} seed {k} {'ok ' if ok else 'BAD'} top {cnt[:6]}" + ("" if ok else f" | {str(r1)[:160]} | {str(r2)[:160]}"), flush=True)
print("STRESS DONE bad", bad, flush=True)
