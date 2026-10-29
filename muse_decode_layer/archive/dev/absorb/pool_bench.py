"""Standalone pooler (wgemmc pr_c) timing vs T (local H100, cold L2, graph replays). usage: pool_bench.py layer.py"""
import os, sys, statistics, importlib.util
sys.path.insert(0, "/work/harness")
from run import gpu_lock, load_module  # noqa
import torch
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
W = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", os.path.abspath(sys.argv[1]))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
lock = gpu_lock(); lock.__enter__()
st = M.prepare(W)
ext = M._load()
dev = "cuda"
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
z = torch.zeros(4, device=dev)
for T in (1, 8, 16, 32):
    h = torch.randn((T, 8192), device=dev).to(torch.bfloat16)
    p = torch.zeros((T, 4096), device=dev); lg = torch.zeros((T, 256), device=dev)
    for pss in ((1, 0, 3) if T <= 8 else (0, 3)):
        fn = lambda: ext.wgemmc(*st["pr_c"], h, p, lg, 4096 + 512, 4096, 256, z, 8 | (pss << 16))
        fn(); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        ts = []
        for r in range(15):
            flush.sum()
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1000)
        print(f"pooler T={T:2d} ssel={pss}: {statistics.median(ts):6.1f} us (min {min(ts):.1f})", flush=True)
lock.__exit__(None, None, None)
