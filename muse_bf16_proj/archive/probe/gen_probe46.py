# probe46 (check run): rd small-m kernels on the judge GPU with ablations (code bits 24-27: no mma, no decode, no x
# loads, no escapes) next to the full kernels: graph times + per-CTA timelines, to see what the H200 time is made of.
# kernel_fn is plain torch (passes the tests).
# usage: python3 probe/gen_probe46.py -> probe/probe46.py
import ast
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
tmpl = open(root + 'src/sub70_tmpl.py').read()
tree = ast.parse(tmpl)
fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
helpers = "\n\n".join(ast.get_source_segment(tmpl, fns[k]) for k in ['_d9', 'compress_bf16', 'decode_units', 'perm_lane_elem', '_records', 'plan_rd'])
CONFIGS = [('qkv_gate', 1, (1, 1, 16, 1, 101)), ('qkv_gate', 1, (1, 1, 16, 1, 16777317)), ('qkv_gate', 1, (1, 1, 16, 1, 50331749)), ('qkv_gate', 1, (1, 1, 16, 1, 67108965)), ('qkv_gate', 1, (1, 1, 16, 1, 134217829)), ('qkv_gate', 1, (1, 1, 16, 1, 251658341)), ('qkv_gate', 1, (1, 2, 16, 1, 1127)), ('qkv_gate', 1, (1, 2, 16, 1, 251659367)), ('qkv_gate', 16, (2, 1, 4, 4, 50275)), ('qkv_gate', 16, (2, 1, 4, 4, 16827491)), ('qkv_gate', 16, (2, 1, 4, 4, 67159139)), ('qkv_gate', 16, (2, 1, 4, 4, 251708515)), ('o', 1, (1, 2, 8, 1, 2149)), ('o', 1, (1, 2, 8, 1, 251660389)), ('o', 16, (2, 1, 4, 1, 1123)), ('o', 16, (2, 1, 4, 1, 16778339)), ('o', 16, (2, 1, 4, 1, 67109987)), ('o', 16, (2, 1, 4, 1, 251659363)), ('pooler', 16, (2, 2, 8, 1, 49)), ('pooler', 16, (2, 2, 8, 1, 251658289)), ('unpooler', 16, (2, 2, 4, 1, 49)), ('unpooler', 16, (2, 2, 4, 1, 251658289))]
xl = " ".join(f"RDX({c[0]}, {c[1]}, {c[2]}, {c[3]}, {128 if l != 'o' and not (l == 'unpooler') else 0}, {c[4]})" for l, m, c in CONFIGS)
# kuc = KB / (CS WK) (code bit 32); qkv/pooler K = 8192 (KB 128), o K = 1024 (KB 16), unpooler K = 4096 (KB 64)
def kuc(layer, c):
    KB = {"qkv_gate": 128, "pooler": 128, "o": 16, "unpooler": 64}[layer]
    return KB // (c[3] * c[2]) if (c[4] >> 5) & 1 else 0
xl = " ".join(f"RDX({c[0]}, {c[1]}, {c[2]}, {c[3]}, {kuc(l, c)}, {c[4]})" for l, m, c in CONFIGS)
cu = "#define RD_XLIST " + xl + "\n" + open(root + 'src/rd.cu').read()
src = r'''# okc: problem=muse_bf16_proj
"""probe46: rd small-m kernels with ablations on the judge GPU (kernel_fn: plain torch matmuls)."""
import collections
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


RD_CUDA = r"""@@CU@@"""
CONFIGS = @@CONFIGS@@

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
    ext = load_inline("rd_probe46", cpp_sources="void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);\ntorch::Tensor rd_tl_get(int64_t n);",
                      cuda_sources=RD_CUDA, functions=["rd_run", "rd_tl_get"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_ER4", "-DD9_LAYOUT", "-DRD_TL"])
    print("AB GPU", torch.cuda.get_device_name(dev), f"compiled {time.time() - t0:.0f}s", flush=True)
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
    cache, keep = {}, []
    lines = []
    for layer, m, (MT, ST, WK, CS, D9) in CONFIGS:
        w = weights[layer]
        if layer == "unpooler" and m <= 8:
            w = w[:1024]
        n, k = w.shape
        if (layer, n) not in cache:
            cache[(layer, n)] = compress_bf16(w.contiguous())
        comp = cache[(layer, n)]
        S, KB = n // 16, comp["KB"]
        rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
        WR = 1 << ((D9 >> 11) & 3)
        KU = KB // CS // WK
        esc = plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR)[:, :, 0].contiguous().to(dev)
        ust = comp["units"][:S].view(S // WR, WR, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous()
        x = torch.randn((m, k), device=dev).to(torch.bfloat16)
        o = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        keep += [esc, ust, x, o]
        f = (lambda ust=ust, x=x, o=o, esc=esc, KB=KB, comp=comp, MT=MT, ST=ST, WK=WK, CS=CS, D9=D9:
             ext.rd_run(ust, x, o, esc, KB, comp["base"], MT, ST, WK, CS, 1, D9))
        f(); torch.cuda.synchronize()
        err = float((o.double() - x.double() @ w.double().t()).norm() / (x.double() @ w.double().t()).norm())
        G = (S // WR) * CS
        runs = []
        for rep in range(9):
            FL.sum(); torch.cuda.synchronize()
            f(); torch.cuda.synchronize()
            t = ext.rd_tl_get(G).view(G, 8).double()
            sm = t[:, 5].long()
            d = (t[:, :5] - t[:, 0].min()) / 1e3
            runs.append(d)
        d = torch.stack(runs).median(dim=0).values
        cnt = collections.Counter(sm.tolist())
        per = torch.tensor([cnt[int(s)] for s in sm])
        ts = tg([_graph(f), gfix])
        lines.append(f"AB {layer} m={m} rd{(MT, ST, WK, CS, D9)} G={G} t={ts[0] - ts[1]:.2f} err={err:.1e} SMs={len(cnt)} hist={dict(collections.Counter(cnt.values()))}")
        for c in sorted(set(per.tolist())):
            sel = per == c
            def q(kk):
                v = d[sel, kk]
                return f"{float(v.min()):.2f}/{float(v.median()):.2f}/{float(v.max()):.2f}"
            lines.append(f"AB   {c}/SM n={int(sel.sum())} start {q(0)} first {q(1)} loop {q(2)} red {q(3)} end {q(4)}")
        print(lines[-1], flush=True)
    for ln in lines:
        print(ln, flush=True)
    print(f"AB done {time.time() - t0:.0f}s", flush=True)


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
        print("AB failed", str(e)[:300], flush=True)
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
src = src.replace('@@CU@@', cu).replace('@@CONFIGS@@', repr(CONFIGS)).replace('@@HELPERS@@', helpers)
open(root + 'probe/probe46.py', 'w').write(src)
print('wrote probe/probe46.py', len(src), len(CONFIGS), 'configs')
