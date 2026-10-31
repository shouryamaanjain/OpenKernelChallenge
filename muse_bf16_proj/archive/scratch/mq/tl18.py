import sys, os, torch
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MQ_SRC", "mq_v12.cu")
os.environ["MQ_LIST_DEF"] = "X(4,1,8,2,8,1,512,1) X(4,1,8,2,8,1,520,1) X(4,1,8,2,8,1,514,1) X(4,1,8,2,8,1,513,1) X(4,1,8,2,8,1,522,1) X(4,1,8,4,4,1,512,1) X(4,1,8,4,4,1,520,1) X(4,1,8,4,4,1,514,1)"
import mqtest as T
from mqhost import compress_bf16, mq18_perm, mq18_pack, mq18_records
m = 32; N, K = 2304, 8192
torch.manual_seed(0)
W = (torch.randn(N, K, device="cuda") / K ** 0.5).to(torch.bfloat16)
x = torch.randn(m, K, device="cuda").to(torch.bfloat16)
perm = mq18_perm(N); c = compress_bf16(W[perm.cuda()].cpu()); KB = K // 64
gs, names, keep = [], [], []
for cf in [(4,1,8,2,8,1,512,1), (4,1,8,2,8,1,520,1), (4,1,8,2,8,1,514,1), (4,1,8,2,8,1,513,1), (4,1,8,2,8,1,522,1), (4,1,8,4,4,1,512,1), (4,1,8,4,4,1,520,1), (4,1,8,4,4,1,514,1)]:
    wst = mq18_pack(c["units"], N, KB, cf[3], cf[5]).cuda()
    out = torch.zeros(m, N, device="cuda", dtype=torch.bfloat16)
    el = mq18_records(N, K, c["base"], c["rows"], c["cols"], c["hb"], cf[2]).cuda() if cf[6] & 256 else torch.zeros(0, dtype=torch.int32, device="cuda")
    en = torch.zeros(0, dtype=torch.int32, device="cuda")
    G, C = 128, cf[2]
    dbg = torch.zeros(G * (C + 1) * 4 if cf[6] & 64 else 0, dtype=torch.int64, device="cuda")
    fn = (lambda wst=wst, out=out, el=el, dbg=dbg, cf=cf: T.mod.mq_run(wst, x, out, KB, c["base"], *cf, dbg, el, en))
    fn(); torch.cuda.synchronize()
    if cf[6] & 64:
        T.flush(); fn(); torch.cuda.synchronize()
        d = dbg.view(G, C + 1, 4).double().cpu()
        t0 = d[:, 0, 3].min(); off = (d[:, 0, 3] - t0) / 1e3
        f = lambda v: "/".join(f"{v.quantile(z).item():.2f}" for z in (0.0, 0.5, 0.9, 1.0))
        print(cf, "first", f(d[:, :C, 0].min(1).values / 1e3 + off), "| prod", f(d[:, C, 0] / 1e3 + off), "| loop", f(d[:, :C, 1].max(1).values / 1e3 + off), "| end", f(d[:, :C, 2].max(1).values / 1e3 + off))
    else:
        gs.append(T.graph_of(fn)); names.append(str(cf)); keep.append((wst, out, el, fn))
fx = T.fixed_cost(); ts = T.time_graphs(gs, 60)
for nm, tt in zip(names, ts): print(f"  {nm:28s} t = {tt - fx:6.2f} us")
