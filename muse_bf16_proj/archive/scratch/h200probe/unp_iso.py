# isolate: time one qkv wq config (CL 3) under graph replay with the PDL predecessor; report crash per config
import sys, os, time, torch
sys.argv = [sys.argv[0]]
P = open('/work/muse_bf16_proj/scratch/h200probe/probe_unp3.py').read()
g = {}
exec(compile(P, 'probe_unp3', 'exec'), g)
from torch.utils.cpp_extension import load_inline
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
uk = load_inline("h2p_uk_v4", cpp_sources=g["_H2P_UK_CPP"], cuda_sources=g["_H2P_UK_SRC"], functions=["wq_run", "h2p_pred"],
                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
ns = {"torch": torch, "os": os}
exec(g["_H2P_PY"], ns)
dev = torch.device("cuda")
gen = torch.Generator(device=dev).manual_seed(99)
nt_, ws_, xs_ = (int(v) for v in os.environ["QCFG"].split(","))
pred = float(os.environ.get("PRED", "4"))
N, K, T = 8192, 4096, 16
W = (torch.randn((N, K), generator=gen, device=dev) / 64.0).to(torch.bfloat16)
comp = ns["_uk_compress_bf16"](W); cn = ns["_uk_compress_nat"](W)
S, KB = comp["S"], comp["KB"]
un = ns["_uk_wq_stream"](ns["_uk_wg_units"](cn["units"], 1), KB, 1)
esc = ns["_uk_plan_wq"](S, KB, 1, 1, comp["rows"], comp["cols"], comp["hb"], 4).to(dev)
x = torch.randn((T, K), generator=gen, device=dev).to(torch.bfloat16); xs = x.clone()
ob = torch.empty((T, N), device=dev, dtype=torch.bfloat16)
dbg = torch.zeros(0, dtype=torch.int64, device=dev)
def call():
    if pred > 0: uk.h2p_pred(xs, x, pred)
    uk.wq_run(un, x, ob, esc, KB, comp["base"], nt_, 1, 1, ws_, xs_, dbg, (1 << 16) | (4 << 20) | (1 << 24))
for i in range(200):
    call()
torch.cuda.synchronize(); print("eager 200 ok", flush=True)
gr = torch.cuda.CUDAGraph()
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): call()
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
with torch.cuda.graph(gr):
    for r in range(12): call()
for i in range(100): gr.replay()
torch.cuda.synchronize(); print("graph 1200 ok", flush=True)
ref = x.float() @ W.float().t()
print("relerr", ((ob.float() - ref).norm() / ref.norm()).item(), flush=True)
