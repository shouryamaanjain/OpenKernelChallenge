"""pgb (dev/g270/pg2.py: GEMM fused with the bnd5 residual boundary) vs the layer's path (pinned cuBLASLt GEMM + bnd5):
correctness against a torch reference of bnd5's math (b = bf16(x W^T) [* gb]) over several calls (moment-buffer parity),
then judge-style timing (CUDA-graph replays, 256 MB read flush, alternating, median, GPU lock).
usage: python pgbtest.py LAYER.py which T [reps]    which: o (first boundary) | unp (second boundary, gb = g_postffn)
env: LB, BUD (smem budget KB), CARVE (percent, -1 driver), WD=1 (watchdog build)"""
import os, sys, statistics, fcntl, importlib.util
sys.path.insert(0, "/work/muse_decode_layer/dev/g270")
import torch
from torch.utils.cpp_extension import load_inline
import pg2

LAY, which, T = sys.argv[1], sys.argv[2], int(sys.argv[3])
REPS = int(sys.argv[4]) if len(sys.argv) > 4 else 20
LB = int(os.environ.get("LB", "2" if T == 128 else "1"))
BUD = int(os.environ.get("BUD", "227")) * 1024
CARVE = int(os.environ.get("CARVE", "-1"))
ST = pg2.stages_bnd(T, 64, BUD)
c = ("bnd", T, 64, ST, LB)
src, cpp, fns = pg2.make_src([c])
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
TRACE = bool(os.environ.get("TRACE"))
flags = (["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"] + (["-DPG_WATCHDOG"] if os.environ.get("WD") else [])
         + (["-DPG_TRACE"] if TRACE else []))
m = load_inline("pgbt_" + pg2.cfg_name(c) + ("_wd" if os.environ.get("WD") else "") + ("_tr" if TRACE else ""),
                cpp_sources=cpp + ("\nvoid pg_trace(torch::Tensor o);" if TRACE else ""), cuda_sources=src,
                functions=fns + (["pg_trace"] if TRACE else []), extra_cuda_cflags=flags, verbose=False)
m.pg_set_carve(CARVE)
fn = getattr(m, pg2.cfg_name(c))
spec = importlib.util.spec_from_file_location("lay", LAY)
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
ext = L._load()
dev = "cuda"
K = 1024 if which == "o" else 4096
g = torch.Generator(device=dev).manual_seed(3)
w = (torch.randn((8192, K), generator=g, device=dev) * 0.02).to(torch.bfloat16)
wT = w.t().contiguous()
x = torch.randn((T, K), generator=g, device=dev).to(torch.bfloat16)
s = torch.randn((T, 8192), generator=g, device=dev) * 3.0
gate = torch.randn((8192,), generator=g, device=dev) * 0.3
alpha, beta = L._residual_coefficients(gate)
gnext = 1.0 + 0.1 * torch.randn((8192,), generator=g, device=dev)
gb = (1.0 + 0.1 * torch.randn((8192,), generator=g, device=dev)) if which == "unp" else torch.empty(0, device=dev)
eps_b, eps_s = 1e-8, 1e-5


def ref():
    b = (x.float() @ w.float().t()).to(torch.bfloat16).float()
    if which == "unp":
        b = b * gb
    rb = torch.rsqrt(b.pow(2).mean(-1, keepdim=True) + eps_b)
    so = alpha * s + beta * b * rb
    h = (so * torch.rsqrt(so.pow(2).mean(-1, keepdim=True) + eps_s) * gnext).to(torch.bfloat16)
    return so, h


so_r, h_r = ref()
mom = torch.zeros(2 * 16 * 256 * 4, dtype=torch.float32, device=dev)
bcnt = torch.zeros(1, dtype=torch.int32, device=dev)
zb = torch.zeros(4096, dtype=torch.float32, device=dev)
so = torch.empty((T, 8192), dtype=torch.float32, device=dev)
h = torch.empty((T, 8192), dtype=torch.bfloat16, device=dev)
f_pgb = lambda: fn(x, w, s, alpha, beta, gnext, gb, so, h, mom, bcnt, zb, eps_b, eps_s, 0)
for it in range(3):
    so.zero_(); h.zero_(); zb.fill_(1.0)
    r = f_pgb(); torch.cuda.synchronize()
    assert r == 0, r
    e1 = ((so - so_r).norm() / so_r.norm()).item(); e2 = ((h.float() - h_r.float()).norm() / h_r.float().norm()).item()
    print(f"pgb {pg2.cfg_name(c)} call {it}: s_out err {e1:.2e}  h err {e2:.2e}  zb cleared {bool((zb == 0).all())}  mom other half clean "
          f"{bool((mom[:2 * 16 * T * 4].view(2, -1)[(it + 1) % 2] == 0).all())}", flush=True)
# the layer's path: pinned config + bnd5
nm = "o" if which == "o" else "unp"
Lc, cfg = L._LT_CANDS[(nm, T)][0]
ct = torch.tensor(list(cfg) + [0], dtype=torch.int64)
lt_ws = torch.empty(32 << 20, dtype=torch.uint8, device=dev)
bo = torch.empty((T, 8192), dtype=torch.bfloat16, device=dev)
so2 = torch.empty_like(so); h2 = torch.empty_like(h)


def f_lay():
    ext.lts_run(x, wT if Lc & 1 else w, bo, ct, lt_ws, Lc)
    if which == "o":
        ext.bnd5(bo, bo, 0, s, alpha, beta, gnext, so2, h2, eps_b, eps_s, zb[:0], 1 | 2)
    else:
        ext.bnd5(bo, gb, 1, s, alpha, beta, gnext, so2, h2, eps_b, eps_s, zb, 2)


f_lay(); torch.cuda.synchronize()
e1 = ((so2 - so_r).norm() / so_r.norm()).item(); e2 = ((h2.float() - h_r.float()).norm() / h_r.float().norm()).item()
print(f"layer path (pin {Lc}:{cfg[1]} + bnd5): s_out err {e1:.2e}  h err {e2:.2e}", flush=True)
graphs = []
for lab, f in (("pin+bnd5", f_lay), ("pgb", f_pgb)):
    s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_):
        f(); f()
    torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        f()
    graphs.append((lab, gr))
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
lk = open("/work/.gpu.lock", "w")
fcntl.flock(lk, fcntl.LOCK_EX)
ts = {lab: [] for lab, _ in graphs}
for r in range(REPS):
    for lab, gr in (graphs if r % 2 == 0 else graphs[::-1]):
        flush.sum()
        a_, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a_.record(); gr.replay(); b_.record(); ts[lab].append((a_, b_))
torch.cuda.synchronize()
fcntl.flock(lk, fcntl.LOCK_UN)
med = {lab: statistics.median(a_.elapsed_time(b_) for a_, b_ in v) * 1e3 for lab, v in ts.items()}
print(f"== {which} T={T} {pg2.cfg_name(c)} carve {CARVE}: " + "  ".join(f"{k} {v:.1f} us" for k, v in med.items()), flush=True)
if TRACE:   # per-CTA timeline of one more cold replay of pgb
    flush.sum(); torch.cuda.synchronize()
    graphs[1][1].replay(); torch.cuda.synchronize()
    tr = torch.zeros(1024 * 8, dtype=torch.int64)
    m.pg_trace(tr)
    v = tr[: 128 * 8].view(128, 8).tolist()
    t0 = min(row[0] for row in v)
    for i, e in enumerate(["entry", "pro-issued", "first-data", "loop-end", "pre-barrier", "barrier-done", "end", "msum-done"]):
        xs = sorted((row[i] - t0) / 1000.0 for row in v)
        print(f"  {e:12s} min {xs[0]:6.2f}  med {xs[len(xs) // 2]:6.2f}  p90 {xs[int(len(xs) * .9)]:6.2f}  max {xs[-1]:6.2f}", flush=True)
e1 = ((so - so_r).norm() / so_r.norm()).item()
print(f"after replays: pgb s_out err {e1:.2e}", flush=True)
