import os, sys, statistics, torch, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ext = load_inline("rtwt", cpp_sources="void rtw_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);",
                  cuda_sources=open('/work/muse_bf16_proj/src/rtw.cu').read(), functions=["rtw_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
r = W["router"].contiguous()
hi = r.to(torch.bfloat16).contiguous(); lo = (r - hi.float()).to(torch.bfloat16).contiguous()
hit, lot = hi.t().contiguous(), lo.t().contiguous()
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tgraphs(gs, reps=30):
    ev = [[] for _ in gs]
    for rr in range(reps):
        for i in (range(len(gs)) if rr % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
CF = [(64, 32, 8, 8), (128, 32, 8, 6), (128, 32, 16, 6), (128, 32, 4, 6), (128, 32, 8, 8), (256, 32, 8, 4), (256, 32, 16, 4), (256, 32, 4, 5), (192, 32, 8, 5), (128, 48, 8, 6), (128, 64, 8, 4)]
bufs = {}
def run(cfg, x, out):
    if cfg not in bufs: bufs[cfg] = (torch.zeros(4096, dtype=torch.int32, device='cuda'), torch.zeros(1024, dtype=torch.int32, device='cuda'))
    tk, rd = bufs[cfg]
    ext.rtw_run(hi, lo, x, out, tk, rd, *cfg)
# correctness incl. odd m and repeated calls with changing m (epochs)
bad = 0
for cfg in CF:
    for m in (33, 100, 130, 256, 128):
        if m > 256: continue
        data = ref.generate_input(m, "router", seed=11 + m)
        x = data["x"]; out = torch.full((m, 256), float('nan'), device='cuda')
        try:
            run(cfg, x, out); torch.cuda.synchronize()
        except Exception as e:
            print("ERR", cfg, m, str(e)[:120]); bad += 1; break
        ok, msg = ref.check_implementation(data, out, W)
        if not ok: print("FAIL", cfg, m, msg); bad += 1
print("correctness", "PASS" if not bad else f"{bad} bad", flush=True)
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
for m in (128, 256):
    x = torch.randn((m, 8192), device='cuda').to(torch.bfloat16)
    names, gs, keep = [], [], []
    o = torch.empty((m, 256), device='cuda'); keep.append(o)
    def c2(o=o, x=x):
        torch.mm(x, hit, out_dtype=torch.float32, out=o); o.add_(torch.mm(x, lot, out_dtype=torch.float32))
    names.append("cublas2"); gs.append(graph(c2))
    for cfg in CF:
        o = torch.empty((m, 256), device='cuda'); keep.append(o)
        names.append(str(cfg)); gs.append(graph(lambda o=o, x=x, cfg=cfg: run(cfg, x, o)))
    ts = tgraphs(gs + [gfix])
    print(f"m={m}: " + " | ".join(f"{n} {t - ts[-1]:.2f}" for n, t in zip(names, ts[:-1])), flush=True)
