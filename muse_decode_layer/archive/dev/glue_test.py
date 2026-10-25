"""Why is the T=256 pooler+router GEMM ~9 us slower in the layer than standalone? Mini graphs (cold L2 each replay):
  A: pr GEMM alone;  B: boundary1 -> pr;  C: o-proj -> boundary1 -> pr;  D: o -> boundary1 -> flush-like dirty write -> pr
Per-kernel durations from the profiler (median over replays)."""
import sys, os, statistics, importlib.util, torch
sys.path.insert(0, '/work/muse_decode_layer')
import reference as ref
path = sys.argv[1]; T = int(sys.argv[2]) if len(sys.argv) > 2 else 256
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
spec = importlib.util.spec_from_file_location('subx', path); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
st = sub.prepare(w)
ext = sub._load()
import fcntl
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
dev = 'cuda'
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
og = torch.randn(T, 1024, device=dev).to(torch.bfloat16)
s = torch.randn(T, 8192, device=dev)
a = torch.empty(T, 8192, device=dev); s1 = torch.empty(T, 8192, device=dev); h = torch.empty(T, 8192, device=dev, dtype=torch.bfloat16)
pr = torch.empty(T, 4096 + 512, device=dev)
junk = torch.empty(24 << 20, dtype=torch.uint8, device=dev)
def gemm_o(): sub._gemm(st, "o", og, a)
def b1(): ext.boundary1(a, s, st["a1"], st["b1"], st["g_preffn"], s1, h)
def gemm_pr(): sub._gemm(st, "pr", h, pr)
def dirty(): junk.fill_(1)
variants = {"A pr": [gemm_pr], "B b1+pr": [b1, gemm_pr], "C o+b1+pr": [gemm_o, b1, gemm_pr], "D o+b1+dirty24MB+pr": [gemm_o, b1, dirty, gemm_pr]}
from torch.profiler import ProfilerActivity, profile
for name, fns in variants.items():
    for f in fns: f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in fns: f()
    for _ in range(3): g.replay()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(15):
            flush.sum(); g.replay()
        torch.cuda.synchronize()
    evs = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA and "reduce" not in e.name]
    by = {}
    for e in evs: by.setdefault(e.name[:40], []).append(e.time_range.end - e.time_range.start)
    print(name, {k: round(statistics.median(v), 1) for k, v in by.items()}, flush=True)
