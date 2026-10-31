# mq18 (mq v12 MINI) test: qkv_gate [2304, 8192] on 128 CTAs of 18 rows; exactness + judge-style timing vs cuBLAS
import sys, os, torch
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MQ_SRC", "mq_v12.cu")
import mqtest as T
from mqhost import compress_bf16, mq18_perm, mq18_pack, mq18_records
m = int(sys.argv[1]) if len(sys.argv) > 1 else 32
cfgs = [tuple(int(v) for v in c.split(",")) for c in sys.argv[2:]]
N, K = 2304, 8192
torch.manual_seed(0)
W = (torch.randn(N, K, device="cuda") / K ** 0.5).to(torch.bfloat16)
x = torch.randn(m, K, device="cuda").to(torch.bfloat16)
perm = mq18_perm(N)
c = compress_bf16(W[perm.cuda()].cpu())
KB = K // 64
ref = x.double() @ W.double().T
gs, names, keep = [T.graph_of(lambda: torch.mm(x, W.T, out=torch.empty(m, N, device="cuda", dtype=torch.bfloat16)))], ["cublas"], []
for cf in cfgs:
    MT, NRG, P, Q, NS, ILV, abl, S = cf
    wst = mq18_pack(c["units"], N, KB, Q, ILV).cuda()
    out = torch.zeros(m, N, device="cuda", dtype=torch.bfloat16)
    rec = mq18_records(N, K, c["base"], c["rows"], c["cols"], c["hb"], P)
    if rec is None: print(cf, "too many escapes"); continue
    el, en = rec.cuda(), torch.zeros(0, dtype=torch.int32, device="cuda")
    dbg = torch.zeros(0, dtype=torch.int64, device="cuda")
    fn = (lambda wst=wst, out=out, el=el, cf=cf: T.mod.mq_run(wst, x, out, KB, c["base"], cf[0], cf[1], cf[2], cf[3], cf[4], cf[5], cf[6], cf[7], dbg, el, en))
    fn(); torch.cuda.synchronize()
    rowerr = ((out.double() - ref).norm(dim=1) / ref.norm(dim=1)).max().item()
    print(f"  {cf}: worst row rel L2 {rowerr:.2e}")
    gs.append(T.graph_of(fn)); names.append(str(cf)); keep.append((wst, out, el, fn))
fx = T.fixed_cost()
ts = T.time_graphs(gs, 80)
print(f"qkv m={m} escapes={len(c['rows'])} fixed={fx:.2f}")
for nm, tt in zip(names, ts): print(f"  {nm:28s} t = {tt - fx:6.2f} us")
