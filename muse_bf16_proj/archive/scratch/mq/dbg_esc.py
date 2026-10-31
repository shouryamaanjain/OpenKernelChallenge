import sys, os, torch
sys.path.insert(0, os.path.dirname(__file__))
os.environ["MQ_SRC"] = "mq_v11.cu"
os.environ["MQ_LIST_DEF"] = "X(4,1,4,2,4,1,256,1)"
import mqtest as T
from mqhost import compress_bf16, mq_records8
N, K, m = 4096, 8192, 32
torch.manual_seed(0)
W = (torch.randn(N, K, device="cuda") / K ** 0.5).to(torch.bfloat16)
x = torch.randn(m, K, device="cuda").to(torch.bfloat16)
c = compress_bf16(W.cpu())
MT, NRG, P, Q, NS, ILV, abl, S = 4, 1, 4, 2, 4, 1, 256, 1
KB = K // 64
wst = T.pack(c["units"], N, KB, NRG, Q, ILV).cuda()
out = torch.zeros(m, N, device="cuda", dtype=torch.bfloat16)
rec = mq_records8(N, K, c["base"], c["rows"], c["cols"], c["hb"], NRG, P, S, Q)
cnt = (rec != -1).sum(dim=1)
print("records per warp: max", int(cnt.max()), "n warps with >= 30:", int((cnt >= 30).sum()))
el = rec.cuda(); en = torch.zeros(0, dtype=torch.int32, device="cuda"); dbg = torch.zeros(0, dtype=torch.int64, device="cuda")
T.mod.mq_run(wst, x, out, KB, c["base"], MT, NRG, P, Q, NS, ILV, abl, S, dbg, el, en); torch.cuda.synchronize()
ref = (x.float() @ W.float().T)
bad = ((out.float() - ref).abs() > 2 ** -6 * ref.abs() + 1e-6).nonzero()
print("bad (tok, row):", bad.tolist()[:5])
for tok, row in bad.tolist()[:2]:
    sel = c["rows"] == row
    print(" row", row, "escapes at cols", c["cols"][sel].tolist(), "warp", (row // 32) * P, "+ph", [(int(cc) // 64) % P for cc in c["cols"][sel]])
    w_ = (row // 32) * P + torch.tensor([(int(cc) // 64) % P for cc in c["cols"][sel]])
    for wi in set(w_.tolist()):
        r_ = rec[wi]; r_ = r_[r_ != -1]
        print("  warp", wi, "n rec", len(r_), "its", sorted(set(((r_.long() & 0xFFFFFFFF) >> 24).tolist()))[:40])
print("out", float(out[2, 2974]), "ref", float(ref[2, 2974]))
r_ = rec[369]; r_ = (r_[r_ != -1].long() & 0xFFFFFFFF)
for v in r_.tolist():
    print(f"  rec it {v >> 24} idx {(v >> 16) & 31} (st {((v >> 16) & 31) >> 3} r {(((v >> 16) & 31) >> 2) & 1} q {(v >> 16) & 3}) half {(v >> 13) & 1} lane {(v >> 8) & 31} hb {v & 0xFF:#x}")
sel = (c["rows"] == 2974)
print(" escape hb", c["hb"][sel].tolist(), "lb", c["lb"][sel].tolist(), "true w", float(W[2974, 6216]), "x", float(x[2, 6216]))
row, col = 2974, 6216
rin = row % 32; r = rin // 16; row16 = rin % 16; g8 = row16 & 7; hi = row16 >> 3
kk = col % 64; t = kk // 16; b = kk % 16; st = b // 4; bb = b % 4; q = hi + 2 * (bb >> 1); half = bb & 1
print(" expected: it", (col // 64) // 4, "st", st, "r", r, "q", q, "half", half, "lane", g8 * 4 + t)
