# dgc with MT = 64 at m = 16 / 32 (and odd m): judge checks + timing vs the v24 kernels for those shapes and cuBLAS
import os, sys, statistics, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
exec(open('/work/muse_bf16_proj/scratch/dgck.py').read().split("W = ref.generate_weights")[0].split("ext = load_inline")[0])
ext = load_inline("dgc64", cpp_sources="void dgc_run(torch::Tensor wc, torch::Tensor esc, torch::Tensor x, torch::Tensor out, int64_t base, int64_t MT, int64_t NC, int64_t CL, int64_t STG, int64_t SD, torch::Tensor dbg);",
                  cuda_sources=open('/work/muse_bf16_proj/src/dgc.cu').read(), functions=["dgc_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
MAXE = 256
exec(open("/work/muse_bf16_proj/scratch/dgck.py").read().split("MAXE = 256")[1].split("W = ref.generate_weights")[0], globals())
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
def tm(gs, reps=30):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
CF = {"pooler": [(64, 136, 4, 8, 2), (64, 144, 4, 8, 2)], "unpooler": [(64, 136, 2, 8, 2)], "qkv_gate": [(64, 80, 4, 10, 2)], "o": [(64, 136, 2, 8, 2), (64, 136, 1, 8, 2)]}
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
for layer, cfgs in CF.items():
    wl = W[layer].contiguous()
    built = {cfg: compress_dgc(wl, cfg[1], cfg[2]) for cfg in cfgs}
    for m in (9, 16, 32, 33, 64):
        data = ref.generate_input(m, layer, seed=51 + m)
        x = data['x']; n = data['config']['n']
        fns, names = [], []
        for cfg in cfgs:
            units, esc, base = built[cfg]
            o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
            f = (lambda o=o, cfg=cfg, units=units, esc=esc, base=base: ext.dgc_run(units, esc, x, o, base, *cfg, nodbg))
            o.fill_(float('nan')); f(); torch.cuda.synchronize()
            ok, msg = ref.check_implementation(data, o, W)
            if not ok: print('  FAIL', layer, m, cfg, msg)
            fns.append(f); names.append(f"dgc{cfg}" + ("" if ok else "!!"))
        if m in (16, 32):
            fns.append(lambda: torch.mm(x, wl.t())); names.append("cublas")
            ts = tm([graph(f) for f in fns] + [gfix])
            print(f"{layer:9s} m={m}: " + " | ".join(f"{nm} {t - ts[-1]:.2f}" for nm, t in zip(names, ts[:-1])), flush=True)
