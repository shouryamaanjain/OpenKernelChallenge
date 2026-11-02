"""Feasibility: T=1 qkv on rd -- full 2304 rows (current LEAN VE config) vs the q/k/v rows only (1280) with split-K clusters
(WK, CS) = (16, 1) / (8, 2) / (4, 4), and the gate rows (1024). Graph replays after an L2 flush.
usage: python dev/mb/rd_qa.py layer.py"""
import os, sys, importlib.util, statistics, fcntl
import torch
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import reference as ref
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
VE = 1 << 23
LEAN = 1 << 53
CFGS = [(16, 1), (8, 2), (4, 4)]
src = L.UK_SRC
old = src[src.index("#define RD_XLIST"):src.index("\n", src.index("#define RD_XLIST"))]
xl = " ".join(f"RDX(1, 1, {wk}, {cs}, 8, {229 | VE})" for wk, cs in CFGS[1:])
src = src.replace(old, old + " " + xl)
mod = load_inline("rd_qa_mb", cpp_sources=L.UK_CPP, cuda_sources=src, functions=["rd_run", "uk_set_carve"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
print("compiled", flush=True)
dev = "cuda"
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev)
qkv = w["qkv_gate"].contiguous()


def prep(wm, WK, CS):
    comp = L._uk_compress_bf16(wm.contiguous())
    S, KB = comp["S"], comp["KB"]
    rows, cols, hb, lb = (comp[k].cpu() for k in ("rows", "cols", "hb", "lb"))
    KU = KB // CS // WK
    units = comp["units"][:S].view(S, 1, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous()
    esc = L._uk_plan_rd_ve(S, KB, WK, CS, rows, cols, hb, lb, 1).to(dev)
    return units, esc, KB, comp["base"]


flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
xsrc = torch.randn((1, 8192), device=dev).to(torch.bfloat16)
x = torch.empty_like(xsrc)
cases = [("full16x1", qkv, 16, 1, 229 | VE | LEAN), ("qa16x1", qkv[:1280], 16, 1, 229 | VE | LEAN),
         ("qa8x2", qkv[:1280], 8, 2, 229 | VE), ("qa4x4", qkv[:1280], 4, 4, 229 | VE), ("g16x1", qkv[1280:], 16, 1, 229 | VE | LEAN),
         ("g8x2", qkv[1280:], 8, 2, 229 | VE)]
cases = [c for c in cases if c[0] == os.environ.get("CASE", c[0])]
graphs, errs = {}, {}
for name, wm, WK, CS, code in cases:
    units, esc, KB, base = prep(wm, WK, CS)
    out = torch.empty((1, wm.shape[0]), device=dev, dtype=torch.bfloat16)
    def run(units=units, esc=esc, KB=KB, base=base, out=out, WK=WK, CS=CS, code=code):
        x.copy_(xsrc)
        mod.rd_run(units, x, out, esc, KB, base, 1, 1, WK, CS, 1, code)
    print("run", name, flush=True); run(); torch.cuda.synchronize()
    r = (x.float() @ wm.float().t())
    errs[name] = ((out.float() - r).norm() / r.norm()).item()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run()
    graphs[name] = g
for k, g in graphs.items():
    g.replay(); torch.cuda.synchronize(); print("replay ok", k, flush=True)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
ts = {k: [] for k in graphs}
for rr in range(10):
    for k, g in graphs.items():
        for _ in range(12):
            flush.sum()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
            ts[k].append(e0.elapsed_time(e1) * 1e3)
for k in graphs:
    print(f"{k:10s} {statistics.median(ts[k]):7.2f} us  err {errs[k]:.2e}", flush=True)
