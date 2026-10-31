import os, torch, statistics
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
from torch.utils.cpp_extension import load_inline
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "x64.cu")).read()
m = load_inline("x64_b1", cpp_sources="void x64_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t ctas, int64_t steps, int64_t wb, int64_t xb, int64_t ns);",
                cuda_sources=src, functions=["x64_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
fl = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
W = torch.randint(0, 255, (128 * 400 * 1024,), dtype=torch.uint8, device="cuda")
X = torch.randint(0, 255, (1 << 20,), dtype=torch.uint8, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=40):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            fl.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device="cuda"); gfix = graph(lambda: z.add_(1))
# unpooler m=128 at R = 64, S = 1: per CTA W 64 x 4096 x 1.5 = 384 KB, x 128 x 4096 x 2 = 1 MB; 2 k-blocks per step
cfgs = [("W only (12 KB/step)", 32, 12288, 0, 4), ("x only (32 KB/step)", 32, 0, 32768, 4), ("W + x NS 4", 32, 12288, 32768, 4),
        ("W + x NS 3", 32, 12288, 32768, 3), ("W + x 1 kb/step NS 8", 64, 6144, 16384, 8), ("R128 S2 now: W 24K + x 32K NS 3", 16, 24576, 32768, 3)]
outs, gs = [], []
for name, steps, wb, xb, ns in cfgs:
    o = torch.zeros(128, dtype=torch.int64, device="cuda"); outs.append(o)
    gs.append(graph(lambda steps=steps, wb=wb, xb=xb, ns=ns, o=o: m.x64_run(W, X, o, 128, steps, wb, xb, ns)))
t = tg(gs + [gfix])
for (name, steps, wb, xb, ns), ti in zip(cfgs, t[:-1]):
    tot = 128 * steps * (wb + xb)
    print(f"{name:34s}: t {ti - t[-1]:6.2f} us | {tot / 1e6:6.1f} MB -> {tot / (ti - t[-1]) / 1e6:5.2f} TB/s L2->SM (W {128 * steps * wb / 1e6:.0f} MB DRAM)", flush=True)
