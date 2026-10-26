# rtc (router, swap-AB wgmma, cluster-16 owner reduction) vs rtw vs cuBLAS: correctness + cold-L2 graph timing (H100)
import os, sys, statistics, torch, fcntl
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
fl = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
ec = load_inline("rtc_t2", cpp_sources="void rtc_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t STG, int64_t CS);\nint64_t rtc_maxclusters(int64_t NT, int64_t STG, int64_t CS);",
                 cuda_sources=open('/work/muse_bf16_proj/src/rtc.cu').read(), functions=["rtc_run", "rtc_maxclusters"], extra_cuda_cflags=fl, extra_ldflags=["-lcuda"])
ew = load_inline("rtw_t2", cpp_sources="void rtw_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);",
                 cuda_sources=open('/work/muse_bf16_proj/src/rtw.cu').read(), functions=["rtw_run"], extra_cuda_cflags=fl, extra_ldflags=["-lcuda"])
W = ref.generate_weights(ref.WEIGHTS_SEED)["router"].contiguous()
hi = W.to(torch.bfloat16); lo = (W - hi.float()).to(torch.bfloat16)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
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
tick = torch.zeros(4096, dtype=torch.int32, device='cuda'); ready = torch.zeros(4096, dtype=torch.int32, device='cuda')
keep = []
for spec in sys.argv[1:]:
    m, *cfgs = spec.split(':'); m = int(m)
    x = ref.generate_input(m, "router", seed=7)["x"]
    refo = x.double() @ W.double().t()
    gs, names = [], []
    for cfg in cfgs:
        kind, *v = cfg.split(','); v = [int(a) for a in v]
        o = torch.empty((m, 256), dtype=torch.float32, device='cuda'); keep.append(o)
        if kind == 'c':
            f = lambda o=o, v=v: ec.rtc_run(hi, lo, x, o, v[0], v[1], v[2]); nm = f"rtc{tuple(v)} maxcl={ec.rtc_maxclusters(v[0], v[1], v[2])}"
        elif kind == 'p':   # packed hi/lo: [256 / NC][128 kb][2][NC][64]
            NC = v[1]
            pkd = torch.stack([hi.view(256 // NC, NC, 128, 64).permute(0, 2, 1, 3), lo.view(256 // NC, NC, 128, 64).permute(0, 2, 1, 3)], dim=2).contiguous().view(-1, 64)
            keep.append(pkd); empty = torch.empty(0, dtype=torch.bfloat16, device='cuda')
            f = lambda o=o, v=v, pkd=pkd, empty=empty: ew.rtw_run(pkd, empty, x, o, tick, ready, v[0], v[1], v[2], v[3]); nm = f"rtwP{tuple(v)}"
        else:
            f = lambda o=o, v=v: ew.rtw_run(hi, lo, x, o, tick, ready, v[0], v[1], v[2], v[3]); nm = f"rtw{tuple(v)}"
        f(); torch.cuda.synchronize(); f(); torch.cuda.synchronize()
        err = float((o.double() - refo).norm() / refo.norm())
        names.append(f"{nm} err={err:.1e}"); gs.append(graph(f))
    ob = torch.empty((m, 256), dtype=torch.float32, device='cuda'); keep.append(ob)
    gs.append(graph(lambda: torch.mm(x.float(), W.t(), out=ob))); names.append("cublas_fp32")
    with open('/work/.gpu.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        res = [tg(gs + [gfix]) for _ in range(3)]
    med = [statistics.median(r[i] - r[-1] for r in res) for i in range(len(names))]
    print(f"router m={m}: " + " | ".join(f"{nm} {t:.2f}" for nm, t in zip(names, med)), flush=True)
