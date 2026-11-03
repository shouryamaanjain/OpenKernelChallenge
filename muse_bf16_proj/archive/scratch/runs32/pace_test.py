# pace probe A/B (H100): static stream vs progress-paced stream (pace_probe.cu), judge-style timing (256 MB read flush
# before every graph replay, minus a 1-kernel graph) + per-CTA loop-end spread from one flushed eager run per config.
#   python scratch/runs32/pace_test.py
import os, statistics, torch
from torch.utils.cpp_extension import load_inline
D = "/work/muse_bf16_proj/scratch/runs32"
ext = load_inline("pace_probe3", cpp_sources="int64_t pace_run(torch::Tensor w, torch::Tensor out, torch::Tensor prog, torch::Tensor ctl, torch::Tensor tl, int64_t ctas, int64_t nw, int64_t mode, int64_t alu, int64_t ku, int64_t pe, int64_t th, int64_t sl);",
                  cuda_sources=open(f"{D}/pace_probe.cu").read(), functions=["pace_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
CTAS, NW, KU = int(os.environ.get("CTAS", 128)), int(os.environ.get("NW", 16)), int(os.environ.get("KU", 16))
w = torch.randint(0, 255, (KU * CTAS * NW * 1536,), dtype=torch.uint8, device="cuda")
out = torch.zeros(CTAS * 32, dtype=torch.int32, device="cuda")
prog = torch.zeros(CTAS * 8, dtype=torch.int32, device="cuda")
ctl = torch.zeros(2, dtype=torch.int32, device="cuda")
tl = torch.zeros(CTAS * 4, dtype=torch.int64, device="cuda")
fl = torch.ones(64 << 20, device="cuda")
print(f"{w.numel() / 1e6:.1f} MB, {CTAS} CTAs x {NW} warps x {KU} units", flush=True)
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize()
    return g
def timeit(gs, reps=101):
    ev = [[] for _ in gs]
    for r in range(reps):
        order = range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))
        for i in order:
            fl.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record()
            ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device="cuda")
gz = graph(lambda: z.add_(1))
CFGS = [(0, 0, 0, 0), (1, 2000, 100, 100), (2, 2000, 100, 100), (2, 2000, 1, 300), (2, 2000, 2, 300), (2, 1000, 1, 200)]
fns = [(c, (lambda c=c: ext.pace_run(w, out, prog, ctl, tl, CTAS, NW, c[0], 10, KU, c[1], c[2], c[3]))) for c in CFGS]
gs = [graph(f) for _, f in fns]
fx = timeit([gz])[0]
ts = timeit(gs)
for (c, f), t in zip(fns, ts):
    sp = []
    for _ in range(9):
        fl.sum(); torch.cuda.synchronize(); f(); torch.cuda.synchronize()
        v = tl.view(CTAS, 4).double()
        t0 = v[:, 0].min()
        le = (v[:, 1] - t0) / 1e3
        sp.append((le.max() - le.median()).item())
    print(f"mode {c[0]} pe {c[1]:5d} th {c[2]} sl {c[3]:4d}: {t - fx:6.2f} us | loop-end max-med {statistics.median(sp):.2f} us", flush=True)
