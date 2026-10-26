"""time moe8c alone (old vs new source) at T = 1 and 8"""
import sys, fcntl, statistics, re
sys.path.insert(0, "/work/muse_decode_layer/dev")
import torch
from torch.utils.cpp_extension import load_inline
srcs = {}
for name, f in (("new", "moe8_src.py"), ("v4", "moe8_src_v4.py")):
    m = open(f).read()
    src = re.search(r'\nMOE8_SRC = r"""(.*?)"""\n', m, re.S).group(1)
    cpp = re.search(r'\nMOE8_CPP = """(.*?)"""\n', m, re.S).group(1)
    srcs[name] = load_inline("m8c_" + name, cpp_sources=cpp, cuda_sources=src, functions=["moe8_run", "moe8c_run"],
                             extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
dev = "cuda"
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
for T in (1, 8):
    ids = torch.stack([torch.randperm(256)[:8] for _ in range(T)]).to(torch.int32)
    ids[:, 0] = 3; ids[:, 1] = 17
    ids = ids.to(dev)
    ls = torch.tensor([0], dtype=torch.int32, device=dev)
    wts = torch.rand((T, 8), device=dev)
    postw = torch.rand(4096, device=dev)
    gs2 = torch.rand(32, device=dev)
    out = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)
    E0 = torch.empty(0, device=dev)
    for name, m in srcs.items():
        z = torch.zeros((256, 4096), dtype=torch.float32, device=dev)
        def fn():
            z[: T * 8].normal_()   # refill (the combine re-zeroes local rows)
            if name == "v4":
                m.moe8c_run(z, ids, ls, wts, postw, out, E0, E0, gs2)
            else:
                m.moe8c_run(z, ids, ls, wts, postw, out, E0, E0, gs2)
        g = torch.cuda.CUDAGraph()
        fn(); torch.cuda.synchronize()
        with torch.cuda.graph(g):
            fn()
        ts = []
        for i in range(30):
            flush.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) * 1e3)
        print(f"T={T} {name}: {statistics.median(ts):.1f} us (incl. normal_ fill)", flush=True)
