import os, sys, hashlib, statistics
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
import torch
from torch.utils.cpp_extension import load_inline
SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lbench.cu")).read()
mod = load_inline("lb_" + hashlib.md5(SRC.encode()).hexdigest()[:10],
                  "void launch(torch::Tensor p, torch::Tensor out, int64_t blocks, int64_t threads, int64_t smem, int64_t cluster, int64_t carve, int64_t touch);",
                  cuda_sources=SRC, functions=["launch"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def flush(): FL.sum()
def capture(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tgraph(gs, reps=300):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            flush()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
x = torch.zeros(1, device="cuda")
gfix = capture(lambda: x.add_(1))
MB = int(os.environ.get("MB", "12"))
p = torch.randint(0, 1 << 30, (MB << 18,), dtype=torch.int32, device="cuda").view(torch.uint8)
out = torch.zeros(16, dtype=torch.uint8, device="cuda")
cfgs = [  # (blocks, threads, smem, cluster, carve, touch)
    (132, 512, 0, 1, -1, 0), (132, 512, 48 << 10, 1, -1, 0), (132, 512, 100 << 10, 1, -1, 0), (132, 512, 160 << 10, 1, -1, 0),
    (132, 512, 200 << 10, 1, -1, 0), (132, 512, 227 << 10, 1, -1, 0), (132, 512, 227 << 10, 1, 100, 0),
    (132, 512, 0, 1, 100, 0), (132, 512, 200 << 10, 2, -1, 0), (132, 512, 200 << 10, 4, -1, 0), (132, 512, 0, 2, -1, 0),
    (264, 256, 0, 1, -1, 0), (528, 128, 0, 1, -1, 0), (132, 512, 200 << 10, 1, -1, 1),
]
gs = []
for c in cfgs:
    gs.append(capture(lambda c=c: mod.launch(p, out, *c)))
for rnd in range(2):
    t = tgraph([gfix] + gs)
    print(f"round {rnd}: fixed {t[0]:.2f} us  (MB={MB})")
    for c, ti in zip(cfgs, t[1:]):
        print(f"  blocks {c[0]:4d} thr {c[1]:4d} smem {c[2] >> 10:4d}K cluster {c[3]} carve {c[4]:4d} touch {c[5]}: {ti - t[0]:6.2f} us")
