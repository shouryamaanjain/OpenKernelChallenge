root = '/home/ubuntu/okc-work/muse_bf16_proj/'
wgsrc = open(root + 'src/wg.cu').read()
wgpy = open(root + 'src/wgpy.py').read()
out = f'''# okc: problem=muse_bf16_proj
"""Probe run 12 (check only): wgmma kernel (register-decoded 12-bit weights, TMA x tiles) vs cuBLAS at m = 33..256
on the judge GPU. kernel_fn is the plain cuBLAS computation (correct, unoptimized)."""

import os
import statistics
import time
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


WG_SRC = r"""{wgsrc}"""

{wgpy}

_FL = None


def _flush():
    global _FL
    if _FL is None:
        _FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    _FL.sum()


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


def _time(graphs, reps=25):
    ev = [[] for _ in graphs]
    for r in range(reps):
        order = range(len(graphs)) if r % 2 == 0 else reversed(range(len(graphs)))
        for i in order:
            _flush()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); graphs[i].replay(); b.record()
            ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]


def prepare(weights: Weights):
    t0 = time.time()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    dev = weights["qkv_gate"].device
    print("GPU", torch.cuda.get_device_name(dev), flush=True)
    ext = load_inline("probe12_wg", cpp_sources="void wg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t KB, int64_t S, int64_t base, int64_t baseb, int64_t NT, int64_t NWG, int64_t router, int64_t abl, torch::Tensor dbg, int64_t SQa);",
                      cuda_sources=WG_SRC, functions=["wg_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    print(f"compiled {{time.time() - t0:.0f}}s", flush=True)
    x0 = torch.zeros(1, device=dev)
    gfix = _graph(lambda: x0.add_(1))
    ws = torch.zeros(8192 * 256, dtype=torch.float32, device=dev)
    cnt = torch.zeros(4096, dtype=torch.int32, device=dev)
    nodbg = torch.zeros(0, dtype=torch.int64, device=dev)
    cfgs = {{"pooler": [(1, 2), (2, 4)], "unpooler": [(1, 1), (2, 2)], "qkv_gate": [(1, 4), (2, 4), (1, 2)], "o": [(1, 1), (2, 2)]}}
    for name in ["pooler", "unpooler", "qkv_gate", "o"]:
        comp = compress_nat(weights[name])
        S, KB, K, N = comp["S"], comp["KB"], comp["K"], comp["N"]
        built = {{c: (wg_units(comp["units"], c[0]), plan_wg(S, KB, c[0], c[1], comp["rows"], comp["cols"], comp["hb"]).to(dev)) for c in cfgs[name]}}
        for m in (33, 64, 128, 256):
            xin = torch.randn(m, K, device=dev).to(torch.bfloat16)
            o_ = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
            wl = weights[name]
            nt = 64 if m <= 64 else (128 if m <= 128 else 256)
            fns, names = [], []
            for (nwg, spl), (un, esc) in built.items():
                if nt == 256 and nwg == 2:
                    continue
                fns.append(lambda un=un, esc=esc, nwg=nwg, spl=spl: ext.wg_run(un, xin, o_, esc, ws, cnt, KB, spl, comp["base"], comp["base"], nt, nwg, 0, 0, nodbg, 2))
                names.append(f"w{{nwg}}s{{spl}}")
            ref = xin.double() @ wl.double().t()
            for nm, f in zip(names, fns):
                f(); torch.cuda.synchronize()
                err = float((o_.double() - ref).norm() / ref.norm())
                if err > 5e-3:
                    print(f"  !! {{name}} m={{m}} {{nm}} err {{err:.2e}}", flush=True)
            fns.append(lambda: torch.mm(xin, wl.t())); names.append("cublas")
            ts = _time([_graph(f) for f in fns] + [gfix])
            print(f"m={{m}} {{name:8s}} | " + " | ".join(f"{{n_}} {{t - ts[-1]:.2f}}" for n_, t in zip(names, ts[:-1])), flush=True)
    print(f"probe done {{time.time() - t0:.0f}}s", flush=True)
    st2 = {{name: w.contiguous() for name, w in weights.items()}}
    r = weights["router"]
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st2["router_hi_t"] = hi.t().contiguous()
    st2["router_lo_t"] = lo.t().contiguous()
    return st2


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
open(root + 'probe/probe12.py', 'w').write(out)
print('ok', len(out))
