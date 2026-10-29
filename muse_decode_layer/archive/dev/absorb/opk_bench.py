"""Standalone timing (local H100, cold L2, graph replays) of opk vs the old pooler (wgemmc pr_c) and o-proj (wgemm).
usage: python opk_bench.py layer.py [T]"""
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
T = int(sys.argv[2]) if len(sys.argv) > 2 else 1
lock = gpu_lock(); lock.__enter__()
st = M.prepare(W)
ext = M._load()
dev = "cuda"
s = torch.randn((T, 8192), device=dev)
og = torch.randn((T, 1024), device=dev).to(torch.bfloat16)
h = torch.randn((T, 8192), device=dev).to(torch.bfloat16)
X = M.GEMV_MAX_T
acc = st["abs_acc"]
a = acc[:T * 8192].view(T, 8192); ps = acc[X * 8192:X * 8192 + T * 4352].view(T, 4352); pa = acc[X * 8192 + X * 4352:X * 8192 + X * 4352 + T * 4352].view(T, 4352)
p = torch.zeros((T, 4096), device=dev); lg = torch.zeros((T, 256), device=dev); ao = torch.zeros((T, 8192), device=dev)
z = torch.zeros(4, device=dev)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
cases = {
    "pooler wgemmc": lambda: ext.wgemmc(*st["pr_c"], h, p, lg, 4096 + 512, 4096, 256, z, 8),
    "o-proj wgemm": lambda: ext.wgemm(st["o_t"], og, ao, ao, 8192, 8192, 1, z, 10 | (116 << 24)),
    "opk g116": lambda: ext.opk(*st["pr_c"], *st["oa_c"], s, st["gA"], st["absB1"], og, ps, pa, a, 116 | (100 << 8)),
    "opk g132": lambda: ext.opk(*st["pr_c"], *st["oa_c"], s, st["gA"], st["absB1"], og, ps, pa, a, 132 | (100 << 8)),
    "opk g132 Ofirst": lambda: ext.opk(*st["pr_c"], *st["oa_c"], s, st["gA"], st["absB1"], og, ps, pa, a, 132 | (100 << 8) | (8 << 24)),
    "opk g132 Ofirst nox": lambda: ext.opk(*st["pr_c"], *st["oa_c"], s, st["gA"], st["absB1"], og, ps, pa, a, 132 | (100 << 8) | (12 << 24)),
    "opk g132 noO": lambda: ext.opk(*st["pr_c"], *st["oa_c"], s, st["gA"], st["absB1"], og, ps, pa, a, 132 | (100 << 8) | (1 << 24)),
    "opk g132 noO nodec": lambda: ext.opk(*st["pr_c"], *st["oa_c"], s, st["gA"], st["absB1"], og, ps, pa, a, 132 | (100 << 8) | (3 << 24)),
    "opk g132 noO nodec nox": lambda: ext.opk(*st["pr_c"], *st["oa_c"], s, st["gA"], st["absB1"], og, ps, pa, a, 132 | (100 << 8) | (7 << 24)),
}
for name, fn in cases.items():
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
    print(f"{name:16s} T={T}: {statistics.median(ts):7.1f} us (min {min(ts):.1f})", flush=True)
lock.__exit__(None, None, None)
