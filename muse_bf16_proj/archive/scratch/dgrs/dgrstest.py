# dgrstest: dg (dense SS-wgmma) vs dg-RS (x fragments by ldmatrix, wgmma A from registers) for qkv m=128; exactness
# and judge-style graph timing (L2 flush, minus a 1-kernel graph). mode bit 1 = compute-only (no copies, garbage data).
import sys, os, statistics, hashlib
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
import torch
from torch.utils.cpp_extension import load_inline
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = open(os.path.join(HERE, "dg_rs.cu")).read()
CPP = "void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg, int64_t mode);"
mod = load_inline("dgrs2_" + hashlib.md5(SRC.encode()).hexdigest()[:10], CPP, cuda_sources=SRC, functions=["dg_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"], extra_ldflags=["-lcuda"], verbose=False)
FLUSH = torch.ones(64 << 20, dtype=torch.float32, device="cuda")

def graph_of(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g

def time_graphs(gs, reps=80):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FLUSH.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]

N, K = {"qkv_gate": (2304, 8192), "pooler": (4096, 8192), "o": (8192, 1024), "unpooler": (8192, 4096)}[sys.argv[1] if len(sys.argv) > 1 else "qkv_gate"]
m = int(sys.argv[2]) if len(sys.argv) > 2 else 128
cfgs = [tuple(int(v) for v in c.split(",")) for c in sys.argv[3:]] or [(128, 80, 4, 107, 0), (128, 80, 4, 107, 1)]
torch.manual_seed(0)
W = (torch.randn(N, K, device="cuda") / K ** 0.5).to(torch.bfloat16)
x = torch.randn(m, K, device="cuda").to(torch.bfloat16)
ref = (x.double() @ W.double().T)
nodbg = torch.zeros(0, dtype=torch.int64, device="cuda")
gs, names, keep = [], [], []
o_lt = torch.empty(m, N, device="cuda", dtype=torch.bfloat16)
gs.append(graph_of(lambda: torch.mm(x, W.T, out=o_lt))); names.append("cublas")
for cf in cfgs:
    MT, NC, CL, STG, mode = cf
    out = torch.zeros(m, N, device="cuda", dtype=torch.bfloat16)
    fn = lambda out=out, MT=MT, NC=NC, CL=CL, STG=STG, mode=mode: mod.dg_run(W, x, out, MT, NC, CL, STG, nodbg, mode)
    fn(); torch.cuda.synchronize()
    err = ((out.double() - ref).norm() / ref.norm()).item()
    ref32 = (x.float() @ W.float().T).to(torch.bfloat16).float()
    nbad = int(((out.float() - ref32).abs() > 2 ** -6 * ref32.abs() + 1e-6).sum())
    print(f"  {cf}: relL2 {err:.2e}, off by > 1/64 rel vs fp32 ref: {nbad} / {out.numel()}" + ("  (diag)" if mode & 2 else ""))
    gs.append(graph_of(fn)); names.append(str(cf)); keep.append(out)
xz = torch.zeros(1, device="cuda"); gf = graph_of(lambda: xz.add_(1))
fx = time_graphs([gf], 200)[0]
ts = time_graphs(gs, int(os.environ.get("REPS", "80")))
print(f"{N}x{K} m={m} fixed {fx:.2f} us")
for nm, t in zip(names, ts): print(f"  {nm:28s} t = {t - fx:6.2f} us")
