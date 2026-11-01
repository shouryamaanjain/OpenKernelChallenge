"""Microbenchmark: muse_bf16_proj's rd on the pooler rows (4096 x 8192, 12-bit, BF16 out) at T = 16 vs the layer's fused
wgemmc pooler + router (4608 rows, fp32 out); cold-L2 CUDA-graph replays. python dev/mb/rd_pool.py layer.py [T]"""
import importlib.util, sys, fcntl, statistics, torch
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
T = int(sys.argv[2]) if len(sys.argv) > 2 else 16
import reference as ref
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
st = L.prepare(w)
src = L.UK_SRC.replace("#define RD_XLIST RDKC(2, 2, 4, 1, 2, 16)", "#define RD_XLIST RDKC(2, 2, 8, 1, 2, 16) RDKC(2, 2, 4, 1, 2, 16)")
assert src != L.UK_SRC
uk = load_inline("mb_rdpool_uk", cpp_sources=L.UK_CPP, cuda_sources=src, functions=["rd_run", "wq_run", "uk_set_carve"],
                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
pw = w["pooler"].contiguous()
comp = L._uk_compress_bf16(pw)
S, KB = comp["S"], comp["KB"]
rows, cols, hb, lb = (comp[k].cpu() for k in ("rows", "cols", "hb", "lb"))
WK, CS, WR = 8, 1, 1
KU = KB // CS // WK
units = comp["units"][:S].view(S // WR, WR, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous()
pr = L._uk_plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR)[:, :, 0]
print("escape records/warp max", int((pr != -1).sum(1).max()))
esc = pr[:, :16].contiguous().cuda()
x = torch.randn(T, 8192, device="cuda").to(torch.bfloat16)
out = torch.empty(T, 4096, device="cuda", dtype=torch.bfloat16)
uk.rd_run(units, x, out, esc, KB, comp["base"], 2, 2, WK, CS, 1, 49)
torch.cuda.synchronize()
refo = (x.float() @ pw.float().t())
print("rd rel err", float((out.float() - refo).norm() / refo.norm()))
ext = L._load()
NZ = L._NOZERO[0] if L._NOZERO[0] is not None else torch.empty(0, device="cuda", dtype=torch.float32)
p = torch.zeros(T, 4096, device="cuda"); logits = torch.zeros(T, 512, device="cuda")
def wg():
    ext.wgemmc(*st["pr_c"], x, p, logits, 4096 + 512, 4096, 256, NZ, L._PREW | (L._pc_field(T) << 8), st["nozi"])
def rdf():
    uk.rd_run(units, x, out, esc, KB, comp["base"], 2, 2, WK, CS, 1, 49)
flush = torch.ones(64 << 20, device="cuda")
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
res = {}
for name, f in (("wgemmc4608", wg), ("rd4096", rdf)):
    s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_):
        f(); f()
    torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        f()
    ts = []
    for r in range(40):
        flush.mul_(1.0001)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000)
    res[name] = statistics.median(ts)
print(f"T={T}: " + " | ".join(f"{k} {v:.2f} us" for k, v in res.items()) + f" | rd x 4608/4096 = {res['rd4096'] * 4608 / 4096:.2f}")
