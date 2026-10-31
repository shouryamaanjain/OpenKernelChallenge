# mqxtest: build scratch/mq/mqx.cu, check exactness against torch, time judge-style (graph replays after a 256 MB
# L2 flush minus a 1-kernel graph) vs cuBLAS. Usage: python mqxtest.py layer m S,NS,ABL ...
import sys, os, statistics, hashlib
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
import torch
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mqhost import mqx_prepare
HERE = os.path.dirname(os.path.abspath(__file__))
cfgs = [tuple(int(v) for v in c.split(",")) for c in sys.argv[3:]]
_inst = [tuple(int(v) for v in c.split(",")) for c in os.environ["MQX_INST"].split()] if os.environ.get("MQX_INST") else cfgs
SRC = "#define MQX_LIST(X) " + " ".join("X(%d, %d, %d)" % c for c in sorted(set(_inst))) + "\n" + open(os.path.join(HERE, "mqx.cu")).read()
CPP = "void mqx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t KB, int64_t base, int64_t S, int64_t NS, int64_t abl, torch::Tensor esc, torch::Tensor dbg);"
mod = load_inline("mqx_" + hashlib.md5(SRC.encode()).hexdigest()[:10], CPP, cuda_sources=SRC, functions=["mqx_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", "-Xptxas", "-v"],
                  extra_ldflags=["-lcuda"], verbose=bool(os.environ.get("VERBOSE")))
if os.environ.get("MQX_BUILD_ONLY"):
    print("built"); sys.exit(0)
SHAPES = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096)}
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

layer, m = sys.argv[1], int(sys.argv[2])
N, K = SHAPES[layer]
torch.manual_seed(0)
W = (torch.randn(N, K, device="cuda") / K ** 0.5).to(torch.bfloat16)
x = torch.randn(m, K, device="cuda").to(torch.bfloat16)
ref = x.double() @ W.double().T
ref32 = (x.float() @ W.float().T).to(torch.bfloat16).float()
o_lt = torch.empty(m, N, device="cuda", dtype=torch.bfloat16)
gs, names, keep = [graph_of(lambda: torch.mm(x, W.T, out=o_lt))], ["cublas"], []
preps = {}
for cf in cfgs:
    S, NS, abl = cf
    if S not in preps:
        pr = mqx_prepare(W, S)
        assert pr is not None, "too many escapes per warp"
        preps[S] = (pr["w"].cuda(), pr["base"], pr["rec"].cuda(), pr["KB"])
    wst, base, rec, KB = preps[S]
    out = torch.zeros(m, N, device="cuda", dtype=torch.bfloat16)
    esc = rec if abl & 256 else torch.zeros(0, dtype=torch.int32, device="cuda")
    G = (N // 128) * S
    dbg = torch.zeros(G * 16 * 4 if abl & (64 | 512) else 0, dtype=torch.int64, device="cuda")
    fn = lambda out=out, S=S, NS=NS, abl=abl, esc=esc, wst=wst, base=base, KB=KB, dbg=dbg: mod.mqx_run(wst, x, out, KB, base, S, NS, abl, esc, dbg)
    fn(); torch.cuda.synchronize()
    if abl & 512:
        FLUSH.sum(); fn(); torch.cuda.synchronize()
        d = dbg.view(G, 16, 4).double().cpu()
        tot = d.sum(dim=2)
        print(f"  CLK {cf}: per warp (median over warps/CTAs) wait-full {d[:, :, 0].median().item():.0f} | lds+decode {d[:, :, 1].median().item():.0f} |"
              f" hgmma issue {d[:, :, 2].median().item():.0f} | depbar {d[:, :, 3].median().item():.0f} | total {tot.median().item():.0f} clk"
              f" over {(p := (N // 128) and 0) or ''}~{(1 + 0)} CTA loop")
    if abl & 64:
        FLUSH.sum(); fn(); torch.cuda.synchronize()
        d = dbg.view(G, 16, 4).double().cpu()
        ts = d[:, 0, 3]; off = (ts - ts.min()) / 1e3
        first = d[:, :, 0].min(dim=1).values / 1e3 + off
        loop = d[:, :, 1].max(dim=1).values / 1e3 + off
        end = d[:, :, 2].max(dim=1).values / 1e3 + off
        q = lambda v: "/".join(f"{v.quantile(z).item():.2f}" for z in (0.0, 0.5, 0.9, 1.0))
        print(f"  TL {cf}: start {q(off)} | first {q(first)} | loop end {q(loop)} | end {q(end)}")
        if abl & 128:
            e = dbg.view(G, 16, 4)[:, 4:6, :].reshape(G, 8).double().cpu() / 1e3
            names = ["loop end (w0)", "phase sum staged", "cluster phase 2", "sends issued", "received", "end (w0)"]
            for i, nm in enumerate(names):
                print(f"     {nm:18s} {q(e[:, i] + off)}")
    err = ((out.double() - ref).norm() / ref.norm()).item()
    nbad = int(((out.float() - ref32).abs() > 2 ** -6 * ref32.abs() + 1e-6).sum())
    exact = (out.float() == ref32).float().mean().item()
    print(f"  {cf}: relL2 {err:.2e} | off by > 1/64 vs fp32 ref: {nbad} / {out.numel()} | bit-equal to fp32->bf16 ref: {exact * 100:.2f}%")
    gs.append(graph_of(fn)); names.append(str(cf)); keep.append((out, fn))
xz = torch.zeros(1, device="cuda"); fx = time_graphs([graph_of(lambda: xz.add_(1))], 200)[0]
ts = time_graphs(gs, int(os.environ.get("REPS", "80")))
print(f"{layer} m={m} N={N} K={K} fixed {fx:.2f} us")
for nm, tt in zip(names, ts): print(f"  {nm:20s} t = {tt - fx:6.2f} us")
