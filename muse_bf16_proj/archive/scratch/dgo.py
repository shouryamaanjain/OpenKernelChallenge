# dg (dense SS-wgmma, uncompressed BF16 W, all stages issued up front) for o at m = 16 / 32 vs cuBLAS and wq
import os, sys, statistics, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
pre = '#define DG_EXTRA DGL(64, 64, 1, 12) DGL(64, 64, 1, 8) DGL(64, 64, 2, 8) DGL(64, 128, 1, 6)\n'
src = open('/work/muse_bf16_proj/src/dg.cu').read()
src = src.replace("  DGL(128, 136, 4, 4) DGL(128, 136, 2, 4)", "  DG_EXTRA DGL(128, 136, 4, 4) DGL(128, 136, 2, 4)", 1)
ext = load_inline("dgo1", cpp_sources="void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg);",
                  cuda_sources=pre + src, functions=["dg_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=31):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
w = W["o"].contiguous(); N, K = w.shape
keep = []
for m in (16, 32):
    x = ref.generate_input(m, "o", seed=5)["x"]
    refo = x.double() @ w.double().t()
    gs, names = [], []
    for cfg in [(64, 64, 1, 12), (64, 64, 1, 8), (64, 64, 2, 8), (64, 128, 1, 6)]:
        o = torch.empty((m, N), dtype=torch.bfloat16, device='cuda'); keep.append(o)
        f = lambda o=o, cfg=cfg: ext.dg_run(w, x, o, cfg[0], cfg[1], cfg[2], cfg[3], nodbg)
        f(); torch.cuda.synchronize()
        err = float((o.double() - refo).norm() / refo.norm())
        names.append(f"dg{cfg} err {err:.1e}"); gs.append(graph(f))
    ob = torch.empty((m, N), dtype=torch.bfloat16, device='cuda'); keep.append(ob)
    gs.append(graph(lambda: torch.mm(x, w.t(), out=ob))); names.append("cublas")
    with open('/work/.gpu.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        ts = tg(gs + [gfix])
    print(f"o m={m}: " + " | ".join(f"{n} {t - ts[-1]:.2f}" for n, t in zip(names, ts[:-1])), flush=True)
