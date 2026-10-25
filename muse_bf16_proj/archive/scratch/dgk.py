# dg (cluster K-split wgmma GEMM, bf16 weights) vs cuBLAS at m = 128 / 256 (and odd m for correctness), cold L2 graph timing
import os, sys, statistics, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ext = load_inline("dgk", cpp_sources="void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg);",
                  cuda_sources=open('/work/muse_bf16_proj/src/dg.cu').read(), functions=["dg_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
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
CF = {
    ("pooler", 128): [(128, 144, 4, 4), (128, 144, 4, 6)],
    ("pooler", 256): [],
    ("unpooler", 128): [(128, 136, 2, 4), (128, 136, 2, 5), (128, 136, 2, 6)],
    ("unpooler", 256): [],
    ("qkv_gate", 128): [(128, 80, 4, 5), (128, 80, 4, 8)],
    ("qkv_gate", 256): [],
    ("o", 128): [(128, 136, 2, 4), (128, 136, 2, 6), (128, 136, 1, 6)],
    ("o", 256): [],
}
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda'); dbg = torch.zeros(8192, dtype=torch.int64, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
sel = sys.argv[1].split(',') if len(sys.argv) > 1 and sys.argv[1] else None
for (layer, m), cfgs in CF.items():
    if sel and layer not in sel: continue
    data = ref.generate_input(m, layer, seed=31 + m)
    x = data['x']; n = data['config']['n']; wl = W[layer][:n].contiguous()
    fns, names = [], []
    for cfg in cfgs:
        o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
        f = (lambda o=o, cfg=cfg: ext.dg_run(wl, x, o, *cfg, nodbg))
        ok = True; msg = ''
        try:
            for rep in range(2):
                o.fill_(float('nan')); f(); torch.cuda.synchronize()
                okr, msg = ref.check_implementation(data, o, W); ok = ok and okr
        except Exception as e:
            print('  ERR', layer, m, cfg, str(e)[:200]); continue
        if not ok: print('  FAIL', layer, m, cfg, msg)
        fns.append(f); names.append(f"dg{cfg}" + ("" if ok else "!!"))
    fns.append(lambda: torch.mm(x, wl.t())); names.append("cublas")
    ts = tm([graph(f) for f in fns] + [gfix])
    print(f"{layer:9s} m={m}: " + " | ".join(f"{nm} {t - ts[-1]:.2f}" for nm, t in zip(names, ts[:-1])), flush=True)
# odd m correctness (tests: m 130 unpooler, m 33 o...)
for layer, m, cfg in (("unpooler", 130, (256, 136, 2, 3)), ("pooler", 100, (128, 136, 4, 4)), ("qkv_gate", 100, (128, 80, 4, 5))):
    data = ref.generate_input(m, layer, seed=7)
    x = data['x']; n = data['config']['n']; wl = W[layer][:n].contiguous()
    o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
    ext.dg_run(wl, x, o, *cfg, nodbg); torch.cuda.synchronize()
    print('odd m', layer, m, cfg, ref.check_implementation(data, o, W))

# timelines
for layer, m, cfg, tch in (("o", 128, (128, 136, 2, 4), 0), ("o", 128, (128, 136, 2, 4), 2), ("o", 128, (128, 136, 2, 4), 4)):
    data = ref.generate_input(m, layer, seed=7)
    x = data['x']; n = data['config']['n']; wl = W[layer][:n].contiguous()
    o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
    G = ((n + cfg[1] - 1) // cfg[1]) * cfg[2]
    runs = []
    for rep in range(7):
        dbg.zero_(); dbg[4095] = tch
        FL.sum(); torch.cuda.synchronize()
        ext.dg_run(wl, x, o, *cfg, dbg); torch.cuda.synchronize()
        d = dbg.view(-1, 8)[:G, :7].cpu().double(); d = (d - d[:, 0].min()) / 1e3; runs.append(d)
    d = torch.stack(runs).median(dim=0).values
    ck = dbg[2048:2048 + G * 8].view(G, 8).cpu().double()
    dk = (ck[:, 1:] - ck[:, :-1]).median(dim=0).values
    print("   clocks per epilogue phase (median over CTAs): named_sync %.0f | part stores %.0f | syncthreads %.0f | cluster wait %.0f | copies+recv %.0f | sum+store %.0f | final cluster sync %.0f" % tuple(float(v) for v in dk))
    print(f"timeline {layer} m={m} {cfg} touch={tch} G={G}: " + " | ".join(f"{nm} {float(d[:, k].min()):.2f}/{float(d[:, k].median()):.2f}/{float(d[:, k].max()):.2f}" for k, nm in enumerate(["start", "first", "loopend", "parted", "end", "recvd", "stored"])))
