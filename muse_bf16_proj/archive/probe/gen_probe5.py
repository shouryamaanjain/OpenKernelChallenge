root = '/home/ubuntu/okc-work/muse_bf16_proj/'
def cuda_of(path, var='CUDA_SRC'):
    s = open(path).read()
    c = s[s.index(var + ' = r"""') + len(var + ' = r"""'):]
    return c[:c.index('"""')]
v10 = open(root + 'sub_v10.py').read()
cu10 = cuda_of(root + 'sub_v10.py')
py = v10[v10.index("# ----------------------------------------------------------------------------------------------\n# Compression"):v10.index("def prepare(")]
cpp = v10[v10.index('CPP_SRC = """'):v10.index('_ext = None')]
bk = open(root + 'probe/buildk2.cu').read()
VARIANTS = ["PROBE_U2,NOESC", "PROBE_U2,NOESC,MAXSEG2"]
_UNUSED = ["PROBE_U2", "PROBE_U2,NODYN", "PROBE_U2,STRIDED", "PROBE_U2,NOESC", "PROBE_U2,ONECHAIN",
            "PROBE_U2,NODYN,STRIDED", "PROBE_U2,NODYN,STRIDED,NOESC,ONECHAIN"]
out = f'''# okc: problem=muse_bf16_proj
"""Probe run 5 (check only): bisect the v10 skinny kernel against the minimal build kernel on the judge GPU.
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


{cpp}
CUDA_SRC = r"""{cu10}"""
BK_SRC = r"""{bk}"""
VARIANTS = {VARIANTS!r}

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
    exts = []
    for i, v in enumerate(VARIANTS):
        fl = [f for f in v.split(",") if f]
        exts.append(load_inline(f"probe5_v{{i}}", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["skinny10", "router10"],
                                extra_cuda_cflags=["-O3", "-arch=sm_90a"] + [f"-D{{f}}" for f in fl]))
    ebk = load_inline("probe5_bk", cpp_sources="void build_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor sink, int64_t S, int64_t KB, int64_t base, int64_t step, int64_t U, int64_t batch);",
                      cuda_sources=BK_SRC, functions=["build_run"], extra_cuda_cflags=["-O3", "-arch=sm_90a"])
    print(f"compiled {{time.time() - t0:.0f}}s", flush=True)
    st = {{"G": G, "plans": {{}}, "comp": {{}}}}
    st["ws"] = torch.zeros(512 * 32 * 16, dtype=torch.float32, device=dev)
    st["cnt"] = torch.zeros(512, dtype=torch.int32, device=dev)
    sink = torch.zeros(4, dtype=torch.int32, device=dev)
    x0 = torch.zeros(1, device=dev)
    gfix = _graph(lambda: x0.add_(1))
    for name in ["pooler", "o"]:
        st["comp"][name] = comp = compress_bf16(weights[name])
        S, KB, K, N = comp["S"], comp["KB"], comp["K"], comp["N"]
        for m in (1,):
            xin = torch.randn(m, K, device=dev).to(torch.bfloat16)
            o_ = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
            cfgs = []
            if m == 1:
                for U in (2, 4):
                    cfgs.append((f"buildF_u{{U}}", lambda U=U: ebk.build_run(comp["units"], xin, o_, sink, S, KB, comp["base"], 4, U, 1)))
                    for pk in (16, 32):
                        cfgs.append((f"buildF_u{{U}}_pad{{pk}}K", lambda U=U, pk=pk: ebk.build_run(comp["units"], xin, o_, sink, S, KB, comp["base"], 4 + 100 * pk, U, 1)))
                cfgs.append(("stream_u4", lambda: ebk.build_run(comp["units"], xin, o_, sink, S, KB, comp["base"], 0, 4, 1)))
                cfgs.append(("stream_u4_pad32K", lambda: ebk.build_run(comp["units"], xin, o_, sink, S, KB, comp["base"], 0 + 100 * 32, 4, 1)))
            for U in (2, 4):
                plan = make_plan(st, name, S, SCHEMES[name], U)
                for i, v in enumerate(VARIANTS):
                    if U == 4 or ("MAXSEG2" in v and name != "pooler"):
                        continue
                    nm = "v10" + "".join("+" + f.lower() for f in v.split(",")[1:]) + f"_U{{U}}"
                    cfgs.append((nm, lambda e=exts[i], plan=plan: e.skinny10(comp["units"], xin, o_, st["ws"], st["cnt"], plan["nparts"], plan["esc"], plan["emax"], plan["sesc_off"], plan["sesc"], N, comp["base"], plan["S"], plan["scheme"], plan["G"], plan["U"])))
            cfgs.append(("cublas", lambda: torch.mm(xin, weights[name].t())))
            gs = [_graph(f) for _, f in cfgs] + [gfix]
            ts = _time(gs)
            res = [(n_, t - ts[-1]) for (n_, _), t in zip(cfgs, ts[:-1])]
            for i in range(0, len(res), 5):
                print(f"m={{m}} {{name}} | " + " | ".join(f"{{n_}} {{t:.2f}}" for n_, t in res[i:i + 5]), flush=True)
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
open(root + 'probe/probe5.py', 'w').write(out)
print('ok', len(out))
