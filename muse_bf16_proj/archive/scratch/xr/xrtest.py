# xr A/B harness (H100): builds xr (x as the wgmma A operand from global memory) next to a copy of the deployed dg in
# one extension, checks xr against an FP32 reference, and times both judge-style (256 MB read flush before every graph
# replay, minus a 1-kernel graph) and warm (no flush: W L2-resident -> the non-DRAM limits).
#   python scratch/xr/xrtest.py [shape ...]     shapes: qkv pooler unpooler o
import os, sys, statistics, torch
from torch.utils.cpp_extension import load_inline
D = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "/work/muse_bf16_proj/scratch/xr"
XR_LIST = os.environ.get("XR_LIST", "XRL(80, 4, 12, 2) XRL(80, 4, 16, 2) XRL(64, 2, 12, 2) XRL(64, 1, 12, 2)")
src = ("#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cuda_bf16.h>\n#include <cuda.h>\n"
       "#include <cudaTypedefs.h>\n#include <stdint.h>\n"
       + open(f"{D}/xr_helpers.inc").read() + open(f"{D}/xr_kern.inc").read()
       + f"#define XR_LIST {XR_LIST}\n" + open(f"{D}/xr_host.inc").read() + "\n" + open(f"{D}/dg_copy.inc").read())
cpp = ("void xr_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NC, int64_t CL, int64_t STG, int64_t B, torch::Tensor dbg);\n"
       "void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg);\n")
ext = load_inline(os.environ.get("XR_MOD", "xrtest1"), cpp_sources=cpp, cuda_sources=src, functions=["xr_run", "dg_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas=-v"] if os.environ.get("XR_V") else
                  ["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=bool(os.environ.get("XR_V")))

def perm64():
    p = []
    for l in range(64):
        s, r = l // 16, l % 16
        c, q = (r & 7) >> 1, (r & 1) + 2 * (r >> 3)
        p.append(32 * (s >> 1) + 8 * c + 4 * (s & 1) + q)
    assert sorted(p) == list(range(64))
    return torch.tensor(p)

def xr_pack(W):
    N, K = W.shape
    return W.view(N, K // 64, 64)[:, :, perm64().to(W.device)].reshape(N, K).contiguous()

SHAPES = {"qkv": (2304, 8192, [("xr", 80, 4, 12, 2), ("xr", 80, 4, 16, 2), ("dg", 128, 80, 4, 1107), ("dg", 128, 80, 4, 107)]),
          "pooler": (4096, 8192, [("xr", 64, 2, 12, 2), ("dg", 128, 64, 2, 108)]),
          "unpooler": (8192, 4096, [("xr", 64, 1, 12, 2), ("dg", 128, 64, 1, 8)]),
          "o": (8192, 1024, [("xr", 64, 1, 12, 2), ("dg", 128, 64, 1, 8)])}
nodbg = torch.empty(0, dtype=torch.int64, device="cuda")
fl = torch.ones(64 << 20, device="cuda")

def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize()
    return g

def timeit(gs, reps=101, flush=True):
    ev = [[] for _ in gs]
    for r in range(reps):
        order = range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))
        for i in order:
            if flush: fl.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record()
            ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]

z = torch.zeros(1, device="cuda")
gz = graph(lambda: z.add_(1))
sel = sys.argv[1:] or list(SHAPES)
torch.manual_seed(0)
for name in sel:
    N, K, cands = SHAPES[name]
    m = int(os.environ.get("XR_M", "128"))
    W = (torch.randn(N, K, device="cuda") / K ** 0.5).to(torch.bfloat16)
    Wp = W if os.environ.get("XR_NOPERM", "0") == "1" else xr_pack(W)
    x = torch.randn(m, K, device="cuda").to(torch.bfloat16)
    ref = (x.double() @ W.double().t())
    runs, outs = [], []
    for c in cands:
        o = torch.empty(m, N, device="cuda", dtype=torch.bfloat16)
        if c[0] == "xr":
            f = (lambda c=c, o=o: ext.xr_run(Wp, x, o, c[1], c[2], c[3], c[4], nodbg))
        else:
            f = (lambda c=c, o=o: ext.dg_run(W, x, o, c[1], c[2], c[3], c[4], nodbg))
        try:
            f(); torch.cuda.synchronize()
        except Exception as e:
            print(f"{name} {c}: FAILED {str(e)[:200]}", flush=True); continue
        err = ((o.double() - ref).norm() / ref.norm()).item()
        runs.append((c, f)); outs.append(o)
        print(f"{name} m={m} {c}: rel L2 err {err:.2e}", flush=True)
    gs = [graph(f) for _, f in runs]
    fx = timeit([gz])[0]
    cold = timeit(gs)
    warm = timeit(gs, flush=False)
    fxw = timeit([gz], flush=False)[0]
    for (c, _), tc, tw in zip(runs, cold, warm):
        print(f"{name} m={m} {str(c):28s} cold {tc - fx:6.2f} us | warm {tw - fxw:6.2f} us", flush=True)
