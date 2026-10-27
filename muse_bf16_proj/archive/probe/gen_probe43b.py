# probe43 (check run): stream-probe overhead breakdown on the judge GPU. kernel_fn is plain torch (passes the tests).
# usage: python3 probe/gen_probe43.py  -> probe/probe43.py
import sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
sys.path.insert(0, root + 'scratch/ovh')
from sp_cfgs import CFGS, sp_list, RCFGS, rp_lists
cu = "#define SP_LIST(X) " + sp_list() + "\n" + rp_lists() + open(root + 'probe/sp_kernels.cu').read()
src = r'''# okc: problem=muse_bf16_proj
"""probe43b: stream-probe overhead breakdown on the judge GPU (kernel_fn: plain torch matmuls)."""
import os
import statistics
import time
from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]

class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str

class Inputs(TypedDict):
    x: torch.Tensor
    config: Config


SP_CUDA = r"""@@CU@@"""
CFGS = @@CFGS@@
RCFGS = @@RCFGS@@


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


_OUT = []
import atexit as _ae
_ae.register(lambda: print("\n".join(["[P43-END]"] + _OUT), flush=True))


def _p(line):
    _OUT.append(line)
    print(line, flush=True)


def _probe(dev):
    t0 = time.time()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    ext = load_inline("sp_probe43b", cpp_sources="void sp_run(torch::Tensor w, torch::Tensor rec, torch::Tensor out, int64_t U, int64_t MODE, int64_t NW, int64_t ctas, int64_t CL);\nvoid rp_run(torch::Tensor w, torch::Tensor out, int64_t kind, int64_t A, int64_t B, int64_t C, int64_t ctas, int64_t nper, int64_t so);",
                      cuda_sources=SP_CUDA, functions=["sp_run", "rp_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    print("SP GPU", torch.cuda.get_device_name(dev), f"compiled {time.time() - t0:.0f}s", flush=True)
    FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    def tg(gs, reps=31):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    z = torch.zeros(1, device=dev); gfix = _graph(lambda: z.add_(1))
    W = torch.zeros(64 << 20, dtype=torch.uint8, device=dev)
    rec = torch.zeros(1 << 16, dtype=torch.int32, device=dev)
    out = torch.zeros(1 << 16, dtype=torch.int32, device=dev)
    gs = [_graph(lambda c=c: ext.sp_run(W, rec, out, c[3], c[4], c[2], c[1], c[5])) for c in CFGS]
    gr = [_graph(lambda c=c: ext.rp_run(W, out, c[1], c[2], c[3], c[4], c[5], c[6], c[7])) for c in RCFGS]
    for rnd in range(2):
        ts = tg(gs + [gfix])
        for c, t in zip(CFGS, ts[:-1]):
            nb = c[1] * c[2] * c[3] * 512
            _p(f"SP{rnd} {c[0]:4s} ctas={c[1]:5d} NW={c[2]:2d} U={c[3]:2d} mode={c[4]:2d} CL={c[5]} t={t - ts[-1]:6.2f} eff={nb / (t - ts[-1]) / 1e6:5.2f}")
        _p(f"SP{rnd} gfix {ts[-1]:.2f}")
        tr = tg(gr + [gfix])
        for c, t in zip(RCFGS, tr[:-1]):
            nb = c[5] * c[6] * (c[2] if c[1] == 0 else c[3] * 512)
            _p(f"RP{rnd} {c[0]:4s} {'tma' if c[1] == 0 else 'ldg'} A={c[2]} B={c[3]} C={c[4]} ctas={c[5]} nper={c[6]} so={c[7]} MB={nb/1e6:.2f} t={t - tr[-1]:.2f} eff={nb / (t - tr[-1]) / 1e6:.2f}")
    print(f"SP done {time.time() - t0:.0f}s", flush=True)


def prepare(weights: Weights):
    dev = weights["qkv_gate"].device
    st = {k: v.contiguous() for k, v in weights.items() if k != "router"}
    r = weights["router"]
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    try:
        _probe(dev)
    except Exception as e:
        print("SP failed", str(e)[:300], flush=True)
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
src = src.replace('@@CU@@', cu).replace('@@CFGS@@', repr(CFGS)).replace('@@RCFGS@@', repr(RCFGS))
open(root + 'probe/probe43b.py', 'w').write(src)
print('wrote probe/probe43b.py', len(src))
