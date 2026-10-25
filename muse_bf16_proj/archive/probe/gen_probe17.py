# probe17 (check only): dg (cluster K-split wgmma GEMM, bf16 weights) and dgc (12-bit weights decoded to smem) vs cuBLAS
# at m = 128 on the judge GPU, with per-CTA timelines for dg. kernel_fn is plain cuBLAS.
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
dg = open(root + 'src/dg.cu').read()
src = dg
out = '''# okc: problem=muse_bf16_proj
"""Probe 17 (check only): dg / dgc vs cuBLAS at m = 128; kernel_fn is cuBLAS."""
import os, time, statistics
from typing import TypedDict
import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    pooler: torch.Tensor
    unpooler: torch.Tensor
    router: torch.Tensor


class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str


class Inputs(TypedDict):
    x: torch.Tensor
    config: Config


CUDA_SRC = r"""@@SRC@@"""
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
    assert int(counts.max()) < MAXE
    start = torch.zeros(nt * CL + 1, dtype=torch.int64); start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[cta]
    tab = torch.full((nt * CL, MAXE), 255 << 24, dtype=torch.int64)
    tab[cta, pos] = rec
    return units, tab.to(w.device), base


def _graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


_FL = None


def _time(graphs, reps=25):
    global _FL
    if _FL is None:
        _FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    ev = [[] for _ in graphs]
    for r in range(reps):
        order = range(len(graphs)) if r % 2 == 0 else reversed(range(len(graphs)))
        for i in order:
            _FL.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); graphs[i].replay(); b.record()
            ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]


def prepare(weights: Weights):
    t0 = time.time()
    dev = weights["qkv_gate"].device
    print("GPU", torch.cuda.get_device_name(dev), flush=True)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    ext = load_inline("probe17", cpp_sources="""void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg);""",
                      cuda_sources=CUDA_SRC, functions=["dg_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    print(f"compiled {time.time() - t0:.0f}s", flush=True)
    nodbg = torch.zeros(0, dtype=torch.int64, device=dev)
    dbg = torch.zeros(8192, dtype=torch.int64, device=dev)
    x0 = torch.zeros(1, device=dev)
    gfix = _graph(lambda: x0.add_(1))
    CASES = [("pooler", 128, [(128, 136, 4, 4), (128, 144, 4, 4), (128, 136, 4, 5), (128, 144, 4, 6), (128, 144, 2, 4)]),
             ("unpooler", 128, [(128, 136, 2, 4), (128, 136, 2, 5), (128, 136, 2, 6)]),
             ("qkv_gate", 128, [(128, 80, 4, 5), (128, 80, 4, 8)]),
             ("o", 128, [(128, 136, 2, 4), (128, 136, 2, 6), (128, 136, 1, 6)]),
             ("qkv_gate", 32, [(64, 80, 4, 8), (64, 80, 4, 12)]),
             ("qkv_gate", 16, [(64, 80, 4, 8), (64, 80, 4, 12)]),
             ("pooler", 32, [(64, 136, 4, 6), (64, 144, 4, 6)]),
             ("unpooler", 32, [(64, 136, 2, 6)]),
             ("o", 32, [(64, 136, 2, 6), (64, 136, 1, 8)])]
    for name, m, cfgs in CASES:
        wl = weights[name].contiguous()
        N, K = wl.shape
        x = torch.randn((m, K), device=dev).to(torch.bfloat16)
        ref = x.double() @ wl.double().t()
        fns, names = [], []
        for cfg in cfgs:
            o_ = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
            f = (lambda o_=o_, cfg=cfg: ext.dg_run(wl, x, o_, *cfg, nodbg))
            try:
                f(); torch.cuda.synchronize()
                err = float((o_.double() - ref).norm() / ref.norm())
            except Exception as e:
                print(f"  {name} dg{cfg} failed {str(e)[:80]}", flush=True); continue
            fns.append(f); names.append(f"dg{cfg}" + ("" if err < 5e-3 else f"!!{err:.1e}"))
        fns.append(lambda: torch.mm(x, wl.t())); names.append("cublas")
        ts = _time([_graph(f) for f in fns] + [gfix])
        print(f"m={m} {name:8s} | " + " | ".join(f"{nm} {t - ts[-1]:.2f}" for nm, t in zip(names, ts[:-1])), flush=True)
        if m == 128:
            cfg = cfgs[0]
            o_ = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
            G = ((N + cfg[1] - 1) // cfg[1]) * cfg[2]
            runs = []
            for rep in range(7):
                _FL.sum(); torch.cuda.synchronize()
                dbg.zero_(); ext.dg_run(wl, x, o_, *cfg, dbg); torch.cuda.synchronize()
                d = dbg[:G * 8].view(G, 8)[:, :7].cpu().double(); d = (d - d[:, 0].min()) / 1e3; runs.append(d)
            d = torch.stack(runs).median(dim=0).values
            print(f"   timeline dg{cfg}: " + " | ".join(f"{nm} {float(d[:, k].min()):.2f}/{float(d[:, k].median()):.2f}/{float(d[:, k].max()):.2f}"
                                                 for k, nm in enumerate(["start", "first", "loopend", "parted", "end", "recvd", "stored"])), flush=True)
    print(f"probe done {time.time() - t0:.0f}s", flush=True)
    st = {name: w.contiguous() for name, w in weights.items()}
    r = weights["router"]; hi = r.to(torch.bfloat16); lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous(); st["router_lo_t"] = lo.t().contiguous()
    return st


def kernel_fn(data: Inputs, st) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, n = cfg["layer"], cfg["n"]
    if layer == "router":
        acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
        return acc
    return x @ st[layer][:n].T
'''
out = out.replace('@@SRC@@', src)
open(root + 'probe/probe17.py', 'w').write(out)
print('ok', len(out))
