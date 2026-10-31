"""moeprep (T > 32 path) in isolation: graph replays with a preceding producer copy (p rows in L2), cold L2 otherwise.
usage: python dev/mb/moeprep_bench.py layer.py"""
import os, sys, importlib.util, fcntl, statistics
import torch
sys.path.insert(0, "/work/muse_decode_layer")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
ext = L._load()
dev = "cuda"
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
for T in (128, 256):
    ldp = 4096 + 512
    src = torch.randn((T, ldp), device=dev)
    pr = torch.empty_like(src)
    bias = torch.randn(256, device=dev) * 0.1
    gain = torch.rand(4096, device=dev) + 0.5
    pn = torch.empty((T, 4096), device=dev, dtype=torch.bfloat16)
    ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
    wts = torch.empty((T, 8), device=dev, dtype=torch.float32)
    h = torch.empty((T, 8192), device=dev, dtype=torch.bfloat16)
    nozi = torch.zeros(4, device=dev, dtype=torch.int32)
    def run():
        pr.copy_(src)
        ext.moeprep(pr, ldp, pr[:, 4096:], ldp, 256, bias, gain, pn, ids, wts, T, 1, h, 4, nozi, 0)
    def copy_only():
        pr.copy_(src)
    res = {}
    for nm, f in (("copy", copy_only), ("copy+moeprep", run)):
        f(); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            f()
        ts = []
        for _ in range(100):
            flush.sum()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1e3)
        res[nm] = statistics.median(ts)
    print(f"T={T}: " + "  ".join(f"{k} {v:.2f}" for k, v in res.items()) + f"  -> moeprep {res['copy+moeprep'] - res['copy']:.2f} us", flush=True)
