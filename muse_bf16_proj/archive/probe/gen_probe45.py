# probe45 (check run): wq on the judge GPU with a minimal base (kernel_fn = plain torch): m=32 ablations, x-tile L2
# prefetch (xpf), deeper W rings, and m=128 routes with / without xpf. Per-CTA timelines via the wq dbg stamps.
# usage: python3 probe/gen_probe45.py "spec,spec,..." "WQ_LIST entries" ["WQ_ABL_LIST entries"]
# spec = layer:m:NT:NWG:CL:WS:XS[:ABL[:DP[:KQ[:SO[:XPF]]]]]
import ast, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
tmpl = open(root + 'src/sub59_tmpl.py').read()
tree = ast.parse(tmpl)
fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
helpers = "\n\n".join(ast.get_source_segment(tmpl, fns[k]) for k in ['_d9', '_knat', 'compress_nat', 'nat_lane_elem', 'wq_stream', 'wg_units', 'plan_wq'])
SPECS = sys.argv[1].split(',')
wq_src = '#define WQ_LIST(X) ' + sys.argv[2] + '\n'
if len(sys.argv) > 3 and sys.argv[3]:
    wq_src += '#define WQ_ABL_LIST(X) ' + sys.argv[3] + '\n'
wq_src += open(root + 'src/wq.cu').read()
src = r'''# okc: problem=muse_bf16_proj
"""probe45: wq on the judge GPU (kernel_fn: plain torch matmuls)."""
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


WQ_CUDA = r"""@@WQ@@"""
SPECS = @@SPECS@@
_KNAT = None

@@HELPERS@@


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


def _probe(dev, weights):
    t0 = time.time()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    ext = load_inline("wq_probe45", cpp_sources="void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl);",
                      cuda_sources=WQ_CUDA, functions=["wq_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT", "-DWQ_ABL"], extra_ldflags=["-lcuda"])
    print("P45 GPU", torch.cuda.get_device_name(dev), f"compiled {time.time() - t0:.0f}s", flush=True)
    FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    def tg(gs, reps=21):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    z = torch.zeros(1, device=dev); gfix = _graph(lambda: z.add_(1))
    nodbg = torch.zeros(0, dtype=torch.int64, device=dev)
    dbg = torch.zeros(8 * 4096, dtype=torch.int64, device=dev)
    keep, cache, lines = [], {}, []
    for spec_ in SPECS:
        if time.time() - t0 > 240:
            print("P45 budget exhausted", flush=True); break
        pr = spec_.split(':')
        layer, m, NT, NWG, CL, WS, XS = pr[0], int(pr[1]), int(pr[2]), int(pr[3]), int(pr[4]), int(pr[5]), int(pr[6])
        abl = int(pr[7]) if len(pr) > 7 else 0
        dp = int(pr[8]) if len(pr) > 8 else 2
        kq = int(pr[9]) if len(pr) > 9 else 1
        so = int(pr[10]) if len(pr) > 10 else 0
        xpf = int(pr[11]) if len(pr) > 11 else 0
        w = weights[layer].contiguous()
        n, K = w.shape
        if layer not in cache:
            cache[layer] = compress_nat(w)
        cn = cache[layer]
        S, KB = cn["S"], cn["KB"]
        uk = (layer, NWG, CL, so)
        if uk not in cache:
            un = wg_units(cn["units"], NWG)
            cache[uk] = wq_stream(un, KB, CL) if so else un
        un = cache[uk]
        esc = plan_wq(S, KB, NWG, CL, cn["rows"], cn["cols"], cn["hb"], kq).to(dev)
        x = torch.randn((m, K), device=dev).to(torch.bfloat16)
        x[::8] = 0; x[::8, 3] = 2.0
        o = torch.empty((m, n), dtype=torch.bfloat16, device=dev); keep += [o, esc, x]
        code = abl | ((dp % 20) << 16) | (kq << 20) | (so << 24) | (((dp // 20) % 2) << 25) | (((dp // 40) % 2) << 26) | ((dp // 80) << 27) | (xpf << 28)
        f = (lambda d, un=un, x=x, o=o, esc=esc, NT=NT, NWG=NWG, CL=CL, WS=WS, XS=XS, code=code, KB=KB, cn=cn:
             ext.wq_run(un, x, o, esc, KB, cn["base"], NT, NWG, CL, WS, XS, d, code))
        try:
            f(nodbg); torch.cuda.synchronize()
        except Exception as e:
            print("P45", spec_, "failed", str(e)[:100], flush=True); continue
        refo = x.double() @ w.double().t()
        err = float((o.double() - refo).norm() / refo.norm())
        prb = float((o[::8].double() - refo[::8]).abs().max())
        G = (n // (64 * NWG)) * CL * ((m + NT - 1) // NT)
        runs = []
        for rep in range(5):
            dbg.zero_(); FL.sum(); torch.cuda.synchronize()
            f(dbg); torch.cuda.synchronize()
            d = dbg.view(-1, 8)[:G, :8].cpu().double(); d = (d - d[:, 0].min()) / 1e3; runs.append(d)
        d = torch.stack(runs).median(dim=0).values
        ob = torch.empty((m, n), dtype=torch.bfloat16, device=dev); keep.append(ob)
        ts = tg([_graph(lambda f=f: f(nodbg)), _graph(lambda x=x, w=w, ob=ob: torch.mm(x, w.t(), out=ob)), gfix])
        def col(k):
            v = d[:, k]; v = v[(v > -1e3) & (v < 1e3)]
            if v.numel() == 0: return "-"
            return f"{float(v.min()):.2f}/{float(v.median()):.2f}/{float(v.max()):.2f}"
        ln = f"P45 {spec_} G={G} err={err:.1e} probe={prb:.0e} t={ts[0] - ts[2]:.2f} cublas={ts[1] - ts[2]:.2f} | start {col(0)} | first {col(1)} | loopend {col(2)} | end {col(4)}"
        lines.append(ln)
        print(ln, flush=True)
    print("P45 summary", flush=True)
    for ln in lines:
        print(ln.split(" | ")[0], flush=True)
    print(f"P45 done {time.time() - t0:.0f}s", flush=True)


def prepare(weights: Weights):
    dev = weights["qkv_gate"].device
    st = {k: v.contiguous() for k, v in weights.items() if k != "router"}
    r = weights["router"]
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    try:
        _probe(dev, weights)
    except Exception as e:
        print("P45 failed", str(e)[:300], flush=True)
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
src = src.replace('@@WQ@@', wq_src).replace('@@SPECS@@', repr(SPECS)).replace('@@HELPERS@@', helpers)
open(root + 'probe/probe45.py', 'w').write(src)
print('wrote probe/probe45.py', len(src), len(SPECS), 'specs')
