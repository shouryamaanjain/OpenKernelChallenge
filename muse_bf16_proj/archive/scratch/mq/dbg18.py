import sys, os, torch
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MQ_SRC", "mq_v12.cu")
os.environ["MQ_LIST_DEF"] = "X(4,1,8,2,8,1,512,1) X(4,1,8,4,4,1,512,1)"
import mqtest as T
from mqhost import compress_bf16, mq18_perm, mq18_pack
m = 32; N, K = 2304, 8192
torch.manual_seed(0)
W = (torch.randn(N, K, device="cuda") / K ** 0.5).to(torch.bfloat16)
x = torch.randn(m, K, device="cuda").to(torch.bfloat16)
perm = mq18_perm(N)
c = compress_bf16(W[perm.cuda()].cpu())
KB = K // 64
ref = x.double() @ W.double().T
for cf in [(4,1,8,2,8,1,512,1), (4,1,8,4,4,1,512,1)]:
    wst = mq18_pack(c["units"], N, KB, cf[3], cf[5]).cuda()
    out = torch.zeros(m, N, device="cuda", dtype=torch.bfloat16)
    e0 = torch.zeros(0, dtype=torch.int32, device="cuda"); dbg = torch.zeros(0, dtype=torch.int64, device="cuda")
    T.mod.mq_run(wst, x, out, KB, c["base"], *cf, dbg, e0, e0); torch.cuda.synchronize()
    err = (out.double() - ref).abs() / ref.abs().mean()
    e = err.view(m, 128, 18).mean(dim=(0, 1))
    print(cf, "mean rel err by row-in-CTA:", [f"{v:.2e}" for v in e.tolist()])
    print("   by CTA (first 12):", [f"{v:.1e}" for v in err.view(m, 128, 18).mean(dim=(0, 2))[:12].tolist()])
