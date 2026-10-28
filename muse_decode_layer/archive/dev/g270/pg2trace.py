"""Per-CTA globaltimer timeline of pg (built with -DPG_TRACE), cold L2 (256 MB flush), graph replays.
usage: python pg2trace.py gemm T NW S MC RED [reps]
Prints min / median / max over CTAs (us from the earliest CTA entry) of: entry, prologue TMAs issued, first stage landed,
mainloop end, partial stored, tile counter complete, end."""
import os, sys, statistics, fcntl
sys.path.insert(0, "/work/muse_decode_layer/dev/g270")
import torch
from torch.utils.cpp_extension import load_inline
import pg2 as pg

nm, T, NW, S, MC, RED = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
REPS = int(sys.argv[7]) if len(sys.argv) > 7 else 7
SHAPES = {"qkv": (2304, 8192), "o": (8192, 1024), "unp": (8192, 4096), "pr": (4608, 8192)}
N, K = SHAPES[nm]
out = "f32" if nm == "pr" else "bf16"
LB = int(os.environ.get("LB", "1"))
ST = int(os.environ.get("ST", "0")) or pg.stages(T, NW, RED, int(os.environ.get("BUD", "227")) * 1024)
c = (T, NW, ST, MC, RED, LB, out)
src, cpp, fns = pg.make_src([c])
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
m = load_inline("pgtr_" + pg.cfg_name(c) + os.environ.get("TAG", ""), cpp_sources=cpp + "\nvoid pg_trace(torch::Tensor o);", cuda_sources=src,
                functions=fns + ["pg_trace"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20", "-DPG_TRACE", "-DPG_WATCHDOG"]
                + os.environ.get("PGFLAGS", "").split(), verbose=False)
dev = "cuda"
g = torch.Generator(device=dev).manual_seed(1)
w = (torch.randn((N, K), generator=g, device=dev) * 0.02).to(torch.bfloat16)
x = torch.randn((T, K), generator=g, device=dev).to(torch.bfloat16)
o = torch.empty((T, N), dtype=torch.float32 if out == "f32" else torch.bfloat16, device=dev)
ws = torch.zeros(64 << 20, dtype=torch.float32, device=dev)
cnt = torch.zeros(N // NW, dtype=torch.int32, device=dev)
f = getattr(m, pg.cfg_name(c))
pdl = int(os.environ.get("PDL", "0"))
assert f(x, w, o, ws, cnt, S, pdl) == 0
torch.cuda.synchronize()
ref = torch.mm(x.float(), w.float().t())
print("err", ((o.float() - ref).norm() / ref.norm()).item())
gr = torch.cuda.CUDAGraph()
with torch.cuda.graph(gr):
    f(x, w, o, ws, cnt, S, pdl)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
tr = torch.zeros(1024 * 8, dtype=torch.int64)
lk = open("/work/.gpu.lock", "w")
grid = (N // NW) * S
EV = ["entry", "pro-issued", "first-data", "loop-end", "partial-st", "cnt-done", "end"]
acc = {e: [] for e in EV}
evs = []
for r in range(REPS):
    fcntl.flock(lk, fcntl.LOCK_EX)
    flush.sum(); torch.cuda.synchronize()
    a_, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a_.record(); gr.replay(); b_.record(); torch.cuda.synchronize()
    fcntl.flock(lk, fcntl.LOCK_UN)
    evs.append(a_.elapsed_time(b_) * 1e3)
    m.pg_trace(tr)
    v = tr[: grid * 8].view(grid, 8).tolist()
    t0 = min(row[0] for row in v)
    for row in v:
        for i, e in enumerate(EV):
            if e in ("partial-st", "cnt-done") and S == 1:
                continue
            acc[e].append((row[i] - t0) / 1000.0)


def q(vals, f):
    vals = sorted(vals)
    return vals[min(len(vals) - 1, int(len(vals) * f))] if vals else float("nan")


print(f"== pg2 {nm} T={T} NW={NW} S={S} MC={MC} RED={RED} LB={LB} ST={ST} grid {grid}: event {statistics.median(evs):.1f} us (median of {REPS} cold replays)")
for e in EV:
    if acc[e]:
        print(f"  {e:11s} min {q(acc[e], 0):6.2f}  med {q(acc[e], .5):6.2f}  p90 {q(acc[e], .9):6.2f}  max {q(acc[e], 1):6.2f}")
