"""Isolate the q_len 1 full ctx 4000 failures: replay sweep inputs (seed 4321 + index) under forced attention splits."""
import os, sys, importlib.util, fcntl
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
for idx, B in ((10, 5), (14, 8), (42, 20), (6, 3)):
    case = {"batch": B, "ctx": 4000, "layer": "full", "q_len": 1, "page": 1, "spread": "agentic", "dist": "soft"}
    data = H.gen(ref, {**case, "seed": 4321 + idx}, w, 4321 + idx)
    lens = data["seq_lens"].tolist(); mp = data["page_table"].shape[1]
    for spl in (None, (1, 16), (2, 8), (4, 4), (1, 8), (8, 2), (1, 2)):
        L._A_SPLIT = spl
        try:
            out = L.kernel_fn(data, st); torch.cuda.synchronize()
            r = H.check(ref, data, out, w)
            print(f"B={B} idx={idx} split={spl} lens min/max {min(lens)}/{max(lens)} max_pages {mp}: {r[0]} {str(r[1])[:90]}", flush=True)
        except Exception as e:
            print(f"B={B} split={spl}: ERROR {type(e).__name__} {str(e)[:100]}", flush=True)
            break
    L._A_SPLIT = None
