root = '/home/ubuntu/okc-work/muse_bf16_proj/'
t = open(root + 'sub_v16.py').read()
cu = t[t.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""'):]
cu = cu[:cu.index('"""')]
cpp = t[t.index('CPP_SRC = """') + len('CPP_SRC = """'):]
cpp = cpp[:cpp.index('"""')]
py = t[t.index("# ----------------------------------------------------------------------------------------------\n# Compression"):t.index("LAYER_NAMES = ")]
out = f'''# okc: problem=muse_bf16_proj
"""Probe run 11 (check only): sk14 (LDG batches) vs sk15 (cp.async ring) per layer at m = 1, 8 and the rt14 FP32
router, on the judge GPU. kernel_fn is the plain cuBLAS computation (correct, unoptimized)."""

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


CUDA_SRC = r"""{cu}"""
CPP_SRC = """{cpp}"""

{py}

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


def _time(graphs, reps=30):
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
    ext = load_inline("probe11_ext", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["sk14_run", "rt14_run", "sk15_run", "mk_run", "sk16_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    print(f"compiled {{time.time() - t0:.0f}}s", flush=True)
    x0 = torch.zeros(1, device=dev)
    gfix = _graph(lambda: x0.add_(1))
    dbg = torch.zeros(0, dtype=torch.int64, device=dev)
    cfg = {{"qkv_gate": (72, 4), "o": (128, 4), "pooler": (128, 4), "unpooler": (64, 4)}}
    # sk16 (MT, SPC, R) candidates per m bucket
    c16 = {{8: [(8, 1, 4), (8, 2, 4), (8, 2, 3), (8, 4, 4)], 16: [(16, 1, 3), (16, 2, 4), (16, 2, 3), (16, 4, 4)], 32: [(32, 1, 2), (32, 2, 3), (32, 4, 4)]}}
    for name in ["pooler", "qkv_gate", "o", "unpooler"]:
        comp = compress_bf16(weights[name])
        S, KB, K, N = comp["S"], comp["KB"], comp["K"], comp["N"]
        Ssk, Nsk = (64, 1024) if name == "unpooler" else (S, N)
        keep = comp["rows"] < Ssk * 16
        rows, cols, hb = comp["rows"][keep], comp["cols"][keep], comp["hb"][keep]
        lane, elem = perm_lane_elem(rows, cols)
        uidx = (rows // 16) * KB + cols // 64
        Gl, U = cfg[name]
        spc = Ssk // Gl
        esc = skinny_plan(Ssk * KB, KB, Gl, 0, uidx, lane, elem, hb, 0, comp["lb"][keep]).to(dev)
        e15 = torch.zeros((Gl * 16, 32, 4), dtype=torch.int32, device=dev)
        e15[:, :, 0] = esc.view(Gl * 16, 2, 32)[:, 0, :]
        e15[:, :, 1] = esc.view(Gl * 16, 2, 32)[:, 1, :]
        e16 = {{}}
        for m in (1, 8, 16, 32):
            Sl = Ssk if m <= 8 else S
            for (mt, spc_, R) in c16[8 if m <= 8 else m]:
                if (Sl // spc_) > 132 * (1 if spc_ > 0 else 1) and (Sl // spc_) > 132:
                    continue
                if (spc_, Sl) not in e16:
                    e16[(spc_, Sl)] = sk16_plan(Sl, KB, spc_, comp["rows"], comp["cols"], comp["hb"], comp["lb"]).to(dev)
        for m in (1, 8, 16, 32):
            xin = torch.randn(m, K, device=dev).to(torch.bfloat16)
            Nl = Nsk if m <= 8 else N
            Sl = Ssk if m <= 8 else S
            o_ = torch.empty((m, Nl), dtype=torch.bfloat16, device=dev)
            wl = weights[name][:Nl]
            cfgs = []
            if m <= 8:
                cfgs.append(("sk15R4", lambda: ext.sk15_run(comp["units"], xin, o_, e15, KB, spc, comp["base"], comp["base"], Gl, 4, spc, 0, 0)))
            for (mt, spc_, R) in c16[8 if m <= 8 else m]:
                if (spc_, Sl) not in e16:
                    continue
                cfgs.append((f"sk16s{{spc_}}R{{R}}", lambda mt=mt, spc_=spc_, R=R: ext.sk16_run(comp["units"], xin, o_, e16[(spc_, Sl)], KB, comp["base"], comp["base"], mt, spc_, R, 0)))
            cfgs.append(("cublas", lambda: torch.mm(xin, wl.t())))
            ref = xin.double() @ wl.double().t()
            for nm, f in cfgs[:-1]:
                f(); torch.cuda.synchronize()
                err = float((o_.double() - ref).norm() / ref.norm())
                if err > 5e-3:
                    print(f"  !! {{name}} m={{m}} {{nm}} err {{err:.2e}}", flush=True)
            gs = [_graph(f) for _, f in cfgs] + [gfix]
            ts = _time(gs)
            print(f"m={{m}} {{name:8s}} | " + " | ".join(f"{{n_}} {{t - ts[-1]:.2f}}" for (n_, _), t in zip(cfgs, ts[:-1])), flush=True)
    r = weights["router"].contiguous()
    print(f"probe done {{time.time() - t0:.0f}}s", flush=True)
    st2 = {{name: w.contiguous() for name, w in weights.items()}}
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
open(root + 'probe/probe11.py', 'w').write(out)
print('ok', len(out))
