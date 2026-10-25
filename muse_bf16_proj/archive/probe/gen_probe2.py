import re
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
def cuda_of(path):
    s = open(path).read()
    c = s[s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""'):]
    return c[:c.index('"""')]
v8 = cuda_of(root + 'sub_v8.py').replace("  S6_LAUNCH(2) S6_LAUNCH(3) S6_LAUNCH(4)", "  S6_LAUNCH(2)")
v8 = v8.replace("void skinny6(", "void skinny6_v8(")
v9 = cuda_of(root + 'sub_v9.py').replace("  S6_LAUNCH(2) S6_LAUNCH(3) S6_LAUNCH(4) S6_LAUNCH(6)", "  S6_LAUNCH(2) S6_LAUNCH(3) S6_LAUNCH(4)")
v9 = v9.replace("void skinny6(", "void skinny6_v9(")
bk = open(root + 'probe/buildk.cu').read()
src9 = open(root + 'sub_v9.py').read()
py = src9[src9.index("# ----------------------------------------------------------------------------------------------\n# Compression"):src9.index("def prepare(")]
sig = """(torch::Tensor w, torch::Tensor w2, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
             torch::Tensor nparts, torch::Tensor esc, int64_t emax, torch::Tensor dbg, int64_t N, int64_t base,
             int64_t base2, int64_t S, int64_t scheme, int64_t G, int64_t U);"""
out = f'''# okc: problem=muse_bf16_proj
"""Probe run 2 (check only): build-up kernels vs v8/v9 on the judge GPU, timed inside prepare().
kernel_fn is the plain cuBLAS computation (correct, unoptimized)."""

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


V8_SRC = r"""{v8}"""
V9_SRC = r"""{v9}"""
BK_SRC = r"""{bk}"""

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


def _time(graphs, reps=40):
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
    dev = weights["qkv_gate"].device
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    print("GPU", torch.cuda.get_device_name(dev), flush=True)
    sig = """{sig}"""
    e8 = load_inline("probe2_v8", cpp_sources="void skinny6_v8" + sig, cuda_sources=V8_SRC, functions=["skinny6_v8"],
                     extra_cuda_cflags=["-O3", "-arch=sm_90a"])
    e9 = load_inline("probe2_v9", cpp_sources="void skinny6_v9" + sig, cuda_sources=V9_SRC, functions=["skinny6_v9"],
                     extra_cuda_cflags=["-O3", "-arch=sm_90a"])
    ebk = load_inline("probe2_bk", cpp_sources="void build_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor sink, int64_t S, int64_t KB, int64_t base, int64_t step, int64_t U, int64_t batch);",
                      cuda_sources=BK_SRC, functions=["build_run"], extra_cuda_cflags=["-O3", "-arch=sm_90a"])
    print(f"compiled {{time.time() - t0:.0f}}s", flush=True)
    st = {{"G": G, "plans": {{}}, "comp": {{}}}}
    for name in ["o", "pooler", "qkv_gate"]:
        st["comp"][name] = [compress_bf16(weights[name])]
    st["ws"] = torch.zeros(512 * 32 * 16, dtype=torch.float32, device=dev)
    st["cnt"] = torch.zeros(512, dtype=torch.int32, device=dev)
    empty = torch.zeros(0, dtype=torch.uint8, device=dev)
    dbg = torch.zeros(0, dtype=torch.int64, device=dev)
    sink = torch.zeros(4, dtype=torch.int32, device=dev)
    x0 = torch.zeros(1, device=dev)
    gfix = _graph(lambda: x0.add_(1))
    for name in ["o", "pooler", "qkv_gate"]:
        comp = st["comp"][name][0]
        S, KB, K, N = comp["S"], comp["KB"], comp["K"], comp["N"]
        plan_dp = make_plan(st, name, S, False)
        plan_sp = make_plan(st, name, S, True)
        xin = torch.randn(1, K, device=dev).to(torch.bfloat16)
        o_ = torch.empty((1, N), dtype=torch.bfloat16, device=dev)
        cfgs = []
        for step, U, batch in [(0, 2, 0), (0, 4, 0), (0, 2, 1), (0, 4, 1), (2, 2, 0), (2, 4, 0), (2, 2, 1), (2, 4, 1),
                               (4, 2, 0), (4, 3, 0), (4, 4, 0), (4, 2, 1), (4, 4, 1)]:
            cfgs.append((f"b{{step}}u{{U}}{{'B' if batch else 'R'}}", lambda step=step, U=U, batch=batch: ebk.build_run(
                comp["units"], xin, o_, sink, S, KB, comp["base"], step, U, batch)))
        for pl, nm in [(plan_dp, "dp"), (plan_sp, "sp")]:
            cfgs.append((f"v8{{nm}}U2", lambda pl=pl: e8.skinny6_v8(comp["units"], empty, xin, o_, st["ws"], st["cnt"], pl["nparts"], pl["esc"], pl["emax"], dbg, N, comp["base"], 0, pl["S"], pl["scheme"], G, 2)))
            for U in (2, 3, 4):
                cfgs.append((f"v9{{nm}}U{{U}}", lambda pl=pl, U=U: e9.skinny6_v9(comp["units"], empty, xin, o_, st["ws"], st["cnt"], pl["nparts"], pl["esc"], pl["emax"], dbg, N, comp["base"], 0, pl["S"], pl["scheme"], G, U)))
        wt = weights[name]
        cfgs.append(("cublas", lambda: torch.mm(xin, wt.t())))
        gs = [_graph(f) for _, f in cfgs] + [gfix]
        ts = _time(gs)
        fixed = ts[-1]
        res = [(n, t - fixed) for (n, _), t in zip(cfgs, ts[:-1])]
        for i in range(0, len(res), 7):
            print(f"{{name}} m=1 | " + " | ".join(f"{{n}} {{t:.2f}}" for n, t in res[i:i + 7]), flush=True)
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
open(root + 'probe/probe2.py', 'w').write(out)
print('ok', len(out))
