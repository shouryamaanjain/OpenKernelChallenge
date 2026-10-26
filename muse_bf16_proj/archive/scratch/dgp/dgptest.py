# dg (dense SS-wgmma) with row-major W vs packed W tiles: correctness + cold-L2 graph timing
import os, sys, statistics, torch, fcntl
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
e = load_inline("dgp_t1", cpp_sources="void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg);",
                cuda_sources=open('/work/muse_bf16_proj/src/dg.cu').read(), functions=["dg_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"])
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
keep = []
for spec in sys.argv[1:]:
    layer, m, *cfgs = spec.split(':'); m = int(m)
    w = W[layer].contiguous(); n, K = w.shape
    x = ref.generate_input(m, layer, seed=7)["x"]
    refo = x.double() @ w.double().t()
    gs, names = [], []
    for cfg in cfgs:
        MT, NC, CL, STG = [int(v) for v in cfg.split(',')]
        nt = (n + NC - 1) // NC
        wp = torch.zeros((nt * NC, K), dtype=torch.bfloat16, device='cuda'); wp[:n] = w
        pk = wp.view(nt, NC, K // 64, 64).permute(0, 2, 1, 3).contiguous().view(-1, 64)
        keep += [pk]
        for tag, wt in (("", w), ("P", pk)):
            o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep.append(o)
            f = lambda o=o, wt=wt: e.dg_run(wt, x, o, MT, NC, CL, STG, nodbg)
            f(); torch.cuda.synchronize()
            err = float((o.double() - refo).norm() / refo.norm())
            names.append(f"dg{tag}{(MT, NC, CL, STG)} err={err:.1e}"); gs.append(graph(f))
    ob = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep.append(ob)
    gs.append(graph(lambda: torch.mm(x, w.t(), out=ob))); names.append("cublas")
    with open('/work/.gpu.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        res = [tg(gs + [gfix]) for _ in range(3)]
    med = [statistics.median(r[i] - r[-1] for r in res) for i in range(len(names))]
    print(f"{layer} m={m}: " + " | ".join(f"{nm} {t:.2f}" for nm, t in zip(names, med)), flush=True)
