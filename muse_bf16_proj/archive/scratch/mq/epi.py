# epilogue stage cycles of an mq config (ABL 128 build): per CTA max over warps of each stamp
import sys, os, torch
sys.path.insert(0, os.path.dirname(__file__))
os.environ["MQ_SRC"] = "mq_v9e.cu"
import mqtest as T
from mqhost import compress_bf16, mq_records8
layer, m = sys.argv[1], int(sys.argv[2])
cf = tuple(int(v) for v in sys.argv[3].split(","))
N, K = T.SHAPES[layer]
torch.manual_seed(0)
W = (torch.randn(N, K, device="cuda") / K ** 0.5).to(torch.bfloat16)
x = torch.randn(m, K, device="cuda").to(torch.bfloat16)
c = compress_bf16(W.cpu())
MT, NRG, P, Q, NS, ILV, abl, S = cf
KB = K // 64; G, C = N // (NRG * 32), NRG * P
wst = T.pack(c["units"], N, KB, NRG, Q, ILV).cuda()
out = torch.zeros(m, N, device="cuda", dtype=torch.bfloat16)
el = mq_records8(N, K, c["base"], c["rows"], c["cols"], c["hb"], NRG, P, S, Q).cuda()
en = torch.zeros(0, dtype=torch.int32, device="cuda")
dbg = torch.zeros(G * C * 8, dtype=torch.int64, device="cuda")
for rep in range(4):
    T.flush(); T.mod.mq_run(wst, x, out, KB, c["base"], MT, NRG, P, Q, NS, ILV, abl, S, dbg, el, en); torch.cuda.synchronize()
d = dbg.view(G, C, 8).double().cpu()
names = ["mma drain", "bar1+red STS", "bar2 wait", "sum+OST", "bar3 wait", "store"]
for i in range(1, 7):
    st = (d[:, :, i] - d[:, :, i - 1]).max(dim=1).values
    print(f"{names[i-1]:10s} cycles per CTA (max over warps): median {st.median().item():.0f}  p90 {st.quantile(0.9).item():.0f}")
tot = d[:, :, 6].max(dim=1).values
print(f"total epilogue (loop end of each warp -> end): median {tot.median().item():.0f} cycles")
