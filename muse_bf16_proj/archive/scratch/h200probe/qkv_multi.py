import sys, os, time, torch
P = open('/work/muse_bf16_proj/scratch/h200probe/probe_unp3.py').read()
g = {}
exec(compile(P, 'probe_unp3', 'exec'), g)
from torch.utils.cpp_extension import load_inline
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
uk = load_inline("h2p_uk_v4", cpp_sources=g["_H2P_UK_CPP"], cuda_sources=g["_H2P_UK_SRC"], functions=["wq_run", "h2p_pred"],
                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
ns = {"torch": torch, "os": os}
exec(g["_H2P_PY"], ns)
dev = torch.device("cuda"); gen = torch.Generator(device=dev).manual_seed(99)
N, K, T = 2304, 8192, 32
NC = int(os.environ.get("NC", "3"))
Wq = [(torch.randn((N, K), generator=gen, device=dev) / 90.5).to(torch.bfloat16) for _ in range(NC)]
qkp = []
for W in Wq:
    comp = ns["_uk_compress_bf16"](W); cn = ns["_uk_compress_nat"](W)
    S, KB = comp["S"], comp["KB"]
    qkp.append((ns["_uk_wq_stream"](ns["_uk_wg_units"](cn["units"], 1), KB, 3), ns["_uk_plan_wq"](S, KB, 1, 3, comp["rows"], comp["cols"], comp["hb"], 4).to(dev), KB, comp["base"]))
x = torch.randn((T, K), generator=gen, device=dev).to(torch.bfloat16); xs = x.clone()
ob = torch.empty((T, N), device=dev, dtype=torch.bfloat16)
dbg = torch.zeros(0, dtype=torch.int64, device=dev)
CF = [tuple(int(v) for v in c.split(",")) for c in os.environ.get("CFS", "16,16 12,24 12,32 16,24 14,28").split()]
def mk(ws_, xs_):
    def f(c):
        uk.h2p_pred(xs, x, 4.0)
        un, esc, KB_, b_ = qkp[c]
        uk.wq_run(un, x, ob, esc, KB_, b_, 32, 1, 3, ws_, xs_, dbg, (1 << 16) | (4 << 20) | (1 << 24))
    return f
fs = [mk(*c) for c in CF]
for f in fs:
    for c in range(NC): f(c)
torch.cuda.synchronize(); print("eager ok", flush=True)
gs = []
for f in fs:
    gr = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for c in range(NC): f(c)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    with torch.cuda.graph(gr):
        for r in range(12): f(r % NC)
    gs.append(gr)
torch.cuda.synchronize(); print("captured", flush=True)
for rnd in range(7):
    for i, gr in enumerate(gs):
        for _ in range(8): gr.replay()
        torch.cuda.synchronize()
print("multi replay ok", flush=True)
