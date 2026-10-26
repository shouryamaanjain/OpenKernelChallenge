"""wgemmg (gate GEMV + last-CTA gating) vs wgemmc on the gate rows, standalone, cold L2, graph replays."""
import sys, os, statistics, fcntl, importlib.util
import torch
path = sys.argv[1]
spec = importlib.util.spec_from_file_location("lay", path); lay = importlib.util.module_from_spec(spec); spec.loader.exec_module(lay)
ext = lay._load()
dev = "cuda"
sys.path.insert(0, "/work/muse_decode_layer")
import reference as ref
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev)
gate_c = lay._ct_compress(w["qkv_gate"][1280:].contiguous())
qa_c = lay._ct_compress(w["qkv_gate"][:1280].contiguous())
full_c = lay._ct_compress(w["qkv_gate"].contiguous())
flush = torch.empty(64 << 20, dtype=torch.float32, device=dev).fill_(1)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
nz = torch.zeros(0, device=dev)
def timeit(fn, reps=30):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    ts = []
    for _ in range(reps):
        flush.sum()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000)
    return statistics.median(ts)
for T in (1, 16, 32):
    x = torch.randn(T, 8192, device=dev).to(torch.bfloat16)
    acc = torch.zeros(T, 1024, device=dev); attn = torch.randn(T, 1024, device=dev).to(torch.bfloat16)
    og = torch.empty(T, 1024, device=dev, dtype=torch.bfloat16); cnt = torch.zeros(4, device=dev, dtype=torch.int32)
    o1 = torch.zeros(T, 1024, device=dev); o2 = torch.zeros(T, 1280, device=dev); o3 = torch.zeros(T, 2304, device=dev)
    tg = {G: timeit(lambda: ext.wgemmg(*gate_c, x, acc, attn, og, cnt, G)) for G in (132, 124, 68)}
    tc = timeit(lambda: ext.wgemmc(*gate_c, x, o1, o1, 1024, 1024, 1, nz, 0))
    ta = timeit(lambda: ext.wgemmc(*qa_c, x, o2, o2, 1280, 1280, 1, nz, 0))
    tf = timeit(lambda: ext.wgemmc(*full_c, x, o3, o3, 2304, 2304, 1, nz, 0))
    # correctness of the gating: og = attn * sigmoid(x @ Wg^T)
    acc.zero_(); cnt.zero_(); ext.wgemmg(*gate_c, x, acc, attn, og, cnt, 132); torch.cuda.synchronize()
    g = x.float() @ w["qkv_gate"][1280:].float().t()
    refo = (attn.float() * torch.sigmoid(g))
    err = ((og.float() - refo).norm() / refo.norm()).item()
    print(f"T={T:2d}: wgemmg " + " ".join(f"G{G} {t:5.1f}" for G, t in tg.items()) + f" | wgemmc gate {tc:5.1f} qkv_a {ta:5.1f} full {tf:5.1f} us | og rel err {err:.2e}", flush=True)
