"""Whole-layer replay: cold (judge-style 256 MB flush before each replay) vs warm (the previous replay ran right before,
no flush) vs code-only-ish warm (flush with a buffer read, then a SECOND replay whose weights were evicted by the flush
but whose instructions came back in the first replay... not separable from data, see notes). Prints medians per case.
usage: python warmcold.py layer.py [cases]   cases: d1s,d1f,v1s,v1f,d16s,d32s (default d1s,v1s)"""
import os, sys, math, importlib.util, fcntl, statistics
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import reference as ref

spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
cases = (sys.argv[2] if len(sys.argv) > 2 else "d1s,v1s").split(",")
dev = "cuda"
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
shapes = {"d1s": (1, 1, "sliding"), "d1f": (1, 1, "full"), "v1s": (1, 8, "sliding"), "v1f": (1, 8, "full"),
          "d16s": (16, 1, "sliding"), "d32s": (32, 1, "sliding")}
for cs in cases:
    B, Lq, layer = shapes[cs]
    case = {"batch": B, "ctx": 80000, "layer": layer, "q_len": Lq, "page": 1, "dist": "soft", "seed": 1234,
            "spread": "agentic" if B > 1 else "fixed"}
    data = ref.generate_input(**{**case, "local_start": 0})
    ids = L.kernel_fn(data, st)[2]
    torch.cuda.synchronize()
    pairs = torch.bincount((ids.long() // 32).flatten(), minlength=8)
    data["local_start"].fill_(32 * int(pairs.argmax().item()))
    s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_):
        for _ in range(2):
            L.kernel_fn(data, st)
    torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        L.kernel_fn(data, st)
    torch.cuda.synchronize()
    res = {"cold": [], "warm": []}
    for r in range(int(os.environ.get("REPS", "40"))):
        for mode in ("cold", "warm"):
            if mode == "cold":
                flush.sum()
            else:
                g.replay()   # the previous replay right before: code + small data warm, most weights evicted anyway
            torch.cuda.synchronize()
            a_, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a_.record(); g.replay(); b_.record(); torch.cuda.synchronize()
            res[mode].append(a_.elapsed_time(b_) * 1e3)
    c, wv = statistics.median(res["cold"]), statistics.median(res["warm"])
    print(f"{cs}: cold {c:.1f} us  warm {wv:.1f} us  (warm - cold {wv - c:+.1f})", flush=True)
    del g, data
    torch.cuda.empty_cache()
