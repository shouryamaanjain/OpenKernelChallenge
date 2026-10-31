# clock64 phase durations of the S > 1 mq epilogue (mq_v13c.cu); per CTA: max over warps of each cumulative stamp
import os, sys, hashlib, torch
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mqhost import compress_bf16, mq_records8
HERE = os.path.dirname(os.path.abspath(__file__))
cfg = tuple(int(v) for v in sys.argv[3].split(","))
SRC = "#define MQ_LIST(X) X(%s)\n" % ",".join(map(str, cfg)) + open(os.path.join(HERE, "mq_v13c.cu")).read()
CPP = "void mq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t KB, int64_t base, int64_t MT, int64_t NRG, int64_t P, int64_t Q, int64_t NS, int64_t ILV, int64_t abl, int64_t S, torch::Tensor dbg, torch::Tensor esc, torch::Tensor nesc);"
mod = load_inline("mqc_" + hashlib.md5(SRC.encode()).hexdigest()[:10], CPP, cuda_sources=SRC, functions=["mq_run"],
                  extra_cuda_cflags=["-O3", "-arch=sm_90a", "-lineinfo", "-DD9_LAYOUT"], extra_ldflags=["-lcuda"], verbose=False)
layer, m = sys.argv[1], int(sys.argv[2])
N, K = {"qkv_gate": (2304, 8192), "pooler": (4096, 8192), "unpooler": (8192, 4096), "o": (8192, 1024)}[layer]
torch.manual_seed(0)
W = (torch.randn(N, K, device="cuda") / K ** 0.5).to(torch.bfloat16)
x = torch.randn(m, K, device="cuda").to(torch.bfloat16)
c = compress_bf16(W.cpu())
MT, NRG, P, Q, NS, ILV, abl, S = cfg
KB = K // 64
G, NSL = N // (NRG * 32), KB // Q
u = c["units"].view(G, NRG, 2, NSL, Q, 1536)
wst = (u.permute(3, 0, 4, 1, 2, 5) if ILV else u.permute(0, 3, 4, 1, 2, 5)).contiguous().view(-1).cuda()
out = torch.zeros(m, N, device="cuda", dtype=torch.bfloat16)
C = NRG * P
dbg = torch.zeros(G * S * (C + 1) * 16, dtype=torch.int64, device="cuda")
el = mq_records8(N, K, c["base"], c["rows"], c["cols"], c["hb"], NRG, P, S, Q).cuda()
en = torch.zeros(0, dtype=torch.int32, device="cuda")
flush = torch.ones(64 << 20, device="cuda")
for it in range(3):
    flush.sum(); torch.cuda.synchronize()
    mod.mq_run(wst, x, out, KB, c["base"], MT, NRG, P, Q, NS, ILV, abl, S, dbg, el, en)
    torch.cuda.synchronize()
d = dbg.view(G * S, C + 1, 16)[:, :C, 1:9].double().cpu()   # cumulative cycles since each warp's loop end
dm = d.max(dim=1).values   # per CTA: latest warp per stamp
names = ["bar1", "tiles+bar2", "cl_wait", "phase sums+sends", "bar3", "rcv wait", "owner sums+stores", "-"]
prev = torch.zeros(dm.shape[0], dtype=torch.float64)
for i, nm in enumerate(names):
    step = dm[:, i] - prev
    print(f"  {nm:16s} step med {step.median().item():7.0f} p90 {step.quantile(0.9).item():7.0f} clk | cum med {dm[:, i].median().item():7.0f}")
    prev = dm[:, i]
