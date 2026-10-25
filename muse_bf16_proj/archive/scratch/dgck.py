# dgc (compressed-weight cluster K-split wgmma GEMM) vs dg (bf16) vs cuBLAS at m = 128: judge checks + cold-L2 graph timing
import os, sys, statistics, fcntl, math, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ext = load_inline("dgck" + os.environ.get("NOFENCE", ""), cpp_sources="""void dgc_run(torch::Tensor wc, torch::Tensor esc, torch::Tensor x, torch::Tensor out, int64_t base, int64_t MT, int64_t NC, int64_t CL, int64_t STG, int64_t SD, torch::Tensor dbg);
void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg);""",
                  cuda_sources=open('/work/muse_bf16_proj/src/dgc.cu').read() + open('/work/muse_bf16_proj/src/dg.cu').read().split('#include <stdint.h>', 1)[1].replace('namespace dg {\n#define DEV __device__ __forceinline__', 'namespace dg {'),
                  functions=["dgc_run", "dg_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + (["-DDGC_NOFENCE"] if os.environ.get("NOFENCE") else []), verbose=False)
MAXE = 256

def compress_dgc(w, NC, CL):
    N, K = w.shape
    KB = K // 64; KS = KB // CL; nt = (N + NC - 1) // NC; Np = nt * NC
    u = (w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF)
    u = torch.cat([u, torch.zeros((Np - N, K), dtype=torch.int32, device=w.device)])
    hb, lb = u >> 8, u & 0xFF
    e7, sign = hb & 0x7F, hb >> 7
    cnt = torch.bincount(e7[:N].flatten(), minlength=128).cpu()
    base = int(torch.stack([cnt[b:b + 8].sum() for b in range(121)]).argmax())
    e3 = e7 - base
    ok = (e3 >= 0) & (e3 <= 7)
    code = torch.where(ok, (sign << 3) | e3.clamp(0, 7), sign << 3)
    lbt = lb.view(nt, NC, KB, 8, 8).permute(0, 2, 3, 1, 4).contiguous().view(nt, KB, NC * 64)
    c5 = code.view(nt, NC, KB, 8, 8)
    cb = (c5[..., :4] | (c5[..., 4:] << 4)).permute(0, 2, 3, 1, 4).contiguous().view(nt, KB, NC * 32)
    units = torch.cat([lbt, cb], dim=2).to(torch.uint8).contiguous()
    # escapes (real rows only)
    idx = (~ok[:N]).nonzero()
    r, k = idx[:, 0], idx[:, 1]
    t, n, kb, kk = r // NC, r % NC, k // 64, k % 64
    rk, s = kb // KS, kb % KS
    cta = (t * CL + rk).cpu()
    lo = ((s << 24) | (n << 8) | kk).cpu().to(torch.int64)
    hi = u[r, k].cpu().to(torch.int64)
    rec = lo | (hi << 32)
    order = torch.argsort(cta * (1 << 40) + lo)
    cta, rec = cta[order], rec[order]
    counts = torch.bincount(cta, minlength=nt * CL)
    assert int(counts.max()) < MAXE, f"too many escapes in one CTA: {int(counts.max())}"
    start = torch.zeros(nt * CL + 1, dtype=torch.int64); start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[cta]
    tab = torch.full((nt * CL, MAXE), 255 << 24, dtype=torch.int64)
    tab[cta, pos] = rec
    return units, tab.to(w.device), base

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
    ("pooler", 128): [(128, 144, 4, 4, 2), (128, 144, 4, 6, 2)],
    ("unpooler", 128): [(128, 136, 2, 4, 2), (128, 136, 2, 6, 2)],
    ("qkv_gate", 128): [(128, 80, 4, 5, 2), (128, 80, 4, 8, 2)],
    ("o", 128): [(128, 136, 2, 6, 2), (128, 136, 1, 6, 2)],
}
DG = {"pooler": (128, 144, 4, 4), "unpooler": (128, 136, 2, 4), "qkv_gate": (128, 80, 4, 5), "o": (128, 136, 2, 4)}
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
sel = sys.argv[1].split(',') if len(sys.argv) > 1 and sys.argv[1] else None
for (layer, m), cfgs in CF.items():
    if sel and layer not in sel: continue
    data = ref.generate_input(m, layer, seed=41 + m)
    x = data['x']; n = data['config']['n']; wl = W[layer][:n].contiguous()
    fns, names = [], []
    for cfg in cfgs:
        units, esc, base = compress_dgc(wl, cfg[1], cfg[2])
        o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
        f = (lambda o=o, cfg=cfg, units=units, esc=esc, base=base: ext.dgc_run(units, esc, x, o, base, *cfg, nodbg))
        ok = True; msg = ''
        try:
            for rep in range(2):
                o.fill_(float('nan')); f(); torch.cuda.synchronize()
                okr, msg = ref.check_implementation(data, o, W); ok = ok and okr
            # exactness on a probe-only input: one-hot rows must reproduce weight columns exactly
            xp = torch.zeros_like(x); cols = torch.randint(0, x.shape[1], (m,)); xp[torch.arange(m), cols] = 1.0
            o2 = torch.empty_like(o); ext.dgc_run(units, esc, xp, o2, base, *cfg, nodbg); torch.cuda.synchronize()
            exact = torch.equal(o2, wl[:, cols.cuda()].t().contiguous())
        except Exception as e:
            print('  ERR', layer, m, cfg, str(e)[:300]); continue
        if not ok or not exact: print('  FAIL', layer, m, cfg, msg, 'exact', exact)
        fns.append(f); names.append(f"dgc{cfg}" + ("" if ok and exact else "!!"))
    o3 = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
    fns.append(lambda: ext.dg_run(wl, x, o3, *DG[layer], nodbg)); names.append(f"dg{DG[layer]}")
    fns.append(lambda: torch.mm(x, wl.t())); names.append("cublas")
    ts = tm([graph(f) for f in fns] + [gfix])
    print(f"{layer:9s} m={m}: " + " | ".join(f"{nm} {t - ts[-1]:.2f}" for nm, t in zip(names, ts[:-1])), flush=True)

dbg = torch.zeros(8192, dtype=torch.int64, device='cuda')
for layer, cfg in (("pooler", (128, 144, 4, 6, 2)), ("unpooler", (128, 136, 2, 6, 2))):
    data = ref.generate_input(128, layer, seed=5); x = data['x']; n = data['config']['n']; wl = W[layer][:n].contiguous()
    units, esc, base = compress_dgc(wl, cfg[1], cfg[2])
    o = torch.empty((128, n), dtype=torch.bfloat16, device='cuda')
    G = ((n + cfg[1] - 1) // cfg[1]) * cfg[2]
    FL.sum(); torch.cuda.synchronize()
    dbg.zero_(); ext.dgc_run(units, esc, x, o, base, *cfg, dbg); torch.cuda.synchronize()
    d = dbg[:G * 8].view(G, 8).cpu().double(); d2 = dbg[2048:2048 + G * 8].view(G, 8).cpu().double()
    print(layer, cfg, "consumer thread: mma+wait %.0f | barA %.0f | decode %.0f | barB %.0f | total %.0f" % tuple(float(d[:, k].median()) for k in range(5)))
    print(layer, cfg, "decoder thread : mma+wait %.0f | barA %.0f | decode %.0f | barB %.0f" % tuple(float(d2[:, k].median()) for k in range(4)))
