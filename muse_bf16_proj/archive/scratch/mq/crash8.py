# repeat one mq config eagerly at full speed to see whether / how often it faults
import sys, os, torch
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("MQ_SRC", "mq_v9.cu")
import mqtest as T
from mqhost import compress_bf16, mq_records8
layer, m = sys.argv[1], int(sys.argv[2])
cf = tuple(int(v) for v in sys.argv[3].split(","))
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 200
N, K = T.SHAPES[layer]
torch.manual_seed(0)
W = (torch.randn(N, K, device="cuda") / K ** 0.5).to(torch.bfloat16)
x = torch.randn(m, K, device="cuda").to(torch.bfloat16)
c = compress_bf16(W.cpu())
MT, NRG, P, Q, NS, ILV, abl, S = cf
KB = K // 64
wst = T.pack(c["units"], N, KB, NRG, Q, ILV).cuda()
out = torch.zeros(m, N, device="cuda", dtype=torch.bfloat16)
el = mq_records8(N, K, c["base"], c["rows"], c["cols"], c["hb"], NRG, P, S, Q).cuda() if abl & 256 else torch.zeros(0, dtype=torch.int32, device="cuda")
en = torch.zeros(0, dtype=torch.int32, device="cuda"); dbg = torch.zeros(0, dtype=torch.int64, device="cuda")
for i in range(reps):
    T.mod.mq_run(wst, x, out, KB, c["base"], MT, NRG, P, Q, NS, ILV, abl, S, dbg, el, en)
    if i % 20 == 0: T.flush()
torch.cuda.synchronize()
print(cf, "ok", reps)
