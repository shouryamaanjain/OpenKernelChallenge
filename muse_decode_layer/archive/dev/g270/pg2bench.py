"""Judge-style microbenchmark of pg2 (dev/g270/pg2.py) against the layer's pinned cuBLASLt configs: CUDA-graph replays,
256 MB read flush before each, interleaved, median of REPS (default 20), GPU lock held while timing. Correctness vs
fp32 torch (rel. Frobenius error < 1e-2, plus a second call to catch stale counter / workspace state).
usage: python pg2bench.py LAYER.py [gemms] [Ts]     env: REPS, ONLY (comma list of 'NW/S/MC/RED' to keep), PDL=1"""
import os, sys, statistics, fcntl, importlib.util, threading
sys.path.insert(0, "/work/muse_decode_layer/dev/g270")
import torch
from torch.utils.cpp_extension import load_inline
import pg2 as pg

LAY = sys.argv[1]
GEMMS = (sys.argv[2] if len(sys.argv) > 2 else "qkv,o,unp,pr").split(",")
TS = [int(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "128,256").split(",")]
REPS = int(os.environ.get("REPS", "20"))
PDL = int(os.environ.get("PDL", "0"))
ONLY = os.environ.get("ONLY")
dev = "cuda"
spec = importlib.util.spec_from_file_location("lay", LAY)
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
SHAPES = {"qkv": (L.QKV_N, 8192), "o": (8192, 1024), "unp": (8192, 4096), "pr": (4096 + 512, 8192)}
ODT = {"qkv": torch.bfloat16, "o": torch.bfloat16, "unp": torch.bfloat16, "pr": torch.float32}
# (NW, S) candidates per (gemm, T)
CANDS = {   # (NW, S, MC, RED, LB, smem budget KB)
    ("qkv", 128): [(72, 4, 1, 1, 1, 227), (72, 4, 1, 1, 2, 128), (144, 8, 1, 1, 2, 128)],
    ("o", 128): [(64, 1, 1, 0, 1, 227), (64, 1, 1, 0, 2, 128), (64, 1, 1, 0, 2, 100), (128, 2, 1, 2, 2, 160)],
    ("unp", 128): [(64, 1, 1, 0, 1, 227), (64, 1, 1, 0, 2, 128)],
    ("pr", 128): [(72, 2, 1, 1, 1, 227), (72, 2, 1, 1, 2, 128)],
    ("qkv", 256): [(72, 4, 1, 1, 1, 227), (72, 4, 1, 1, 2, 160)],
    ("o", 256): [(64, 1, 1, 0, 1, 227), (64, 1, 1, 0, 2, 160)],
    ("unp", 256): [(64, 1, 1, 0, 1, 227), (64, 1, 1, 0, 2, 160)],
    ("pr", 256): [(72, 2, 1, 1, 1, 227), (72, 2, 1, 1, 2, 160)],
}


want = []
for nm in GEMMS:
    for T in TS:
        for NW, S, MC, RED, LB, BUD in CANDS[(nm, T)]:
            if ONLY and f"{NW}/{S}/{MC}/{RED}/{LB}/{BUD}" not in ONLY.split(","):
                continue
            c = (T, NW, pg.stages(T, NW, RED, BUD * 1024), MC, RED, LB, "f32" if ODT[nm] == torch.float32 else "bf16")
            if c not in want:
                want.append(c)
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
FLAGS = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20", "-Xptxas", "-v"]
mods = {}


def build(c):
    src, cpp, fns = pg.make_src([c])
    try:
        mods[c] = load_inline(pg.cfg_name(c), cpp_sources=cpp, cuda_sources=src, functions=fns, extra_cuda_cflags=FLAGS, verbose=False)
    except Exception as e:
        print("BUILD FAILED", c, str(e)[-1500:], flush=True)


ths = [threading.Thread(target=build, args=(c,)) for c in want]
for t in ths: t.start()
for t in ths: t.join()
print("built", [pg.cfg_name(c) for c in mods], flush=True)
ext = L._load()
lt_ws = torch.empty(32 << 20, dtype=torch.uint8, device=dev)
ws = torch.zeros(64 << 20, dtype=torch.float32, device=dev)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
lk = open("/work/.gpu.lock", "w")
for nm in GEMMS:
    N, K = SHAPES[nm]
    g = torch.Generator(device=dev).manual_seed(1)
    w = (torch.randn((N, K), generator=g, device=dev) * 0.02).to(torch.bfloat16)
    wT = w.t().contiguous()
    for T in TS:
        x = torch.randn((T, K), generator=g, device=dev).to(torch.bfloat16)
        ref = torch.mm(x.float(), w.float().t())
        cands = []
        for L_, cfg in L._LT_CANDS.get((nm, T), [])[:3]:
            ct = torch.tensor(list(cfg) + [0], dtype=torch.int64)
            o = torch.empty((T, N), dtype=ODT[nm], device=dev)
            f = (lambda L_=L_, ct=ct, o=o: ext.lts_run(x, wT if L_ & 1 else w, o, ct, lt_ws, L_))
            try:
                if f() != 0: continue
            except Exception:
                continue
            cands.append((f"lt{L_}:{cfg[1]}/{cfg[8]}", f, o))
        for NW, S, MC, RED, LB, BUD in CANDS[(nm, T)]:
            c = (T, NW, pg.stages(T, NW, RED, BUD * 1024), MC, RED, LB, "f32" if ODT[nm] == torch.float32 else "bf16")
            if c not in mods:
                continue
            m = getattr(mods[c], pg.cfg_name(c))
            o = torch.empty((T, N), dtype=ODT[nm], device=dev)
            cnt = torch.zeros(N // NW, dtype=torch.int32, device=dev)
            f = (lambda m=m, o=o, cnt=cnt, S=S: m(x, w, o, ws, cnt, S, PDL))
            r = f()
            if r != 0:
                print(f"  {nm} T={T} pg{NW}/{S}/{MC}/{RED}/LB{LB}: launch {r}", flush=True)
                continue
            cands.append((f"pg{NW}/{S}/{MC}/{RED}/LB{LB} st{c[2]}", f, o))
        torch.cuda.synchronize()
        graphs = []
        for lab, f, o in cands:
            bad = False
            for it in range(2):
                o.zero_(); f(); torch.cuda.synchronize()
                err = ((o.float() - ref).norm() / ref.norm()).item()
                if not err < 1e-2:
                    print(f"  {nm} T={T} {lab}: BAD err {err:.2e} (call {it})", flush=True)
                    bad = True
                    break
            if bad:
                continue
            gr = torch.cuda.CUDAGraph()
            s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_):
                f(); f()
            torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
            with torch.cuda.graph(gr):
                f()
            graphs.append((lab, gr, err, o))
        fcntl.flock(lk, fcntl.LOCK_EX)
        ts = {lab: [] for lab, _, _, _ in graphs}
        eg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(eg):
            pass
        base = []
        for r in range(REPS):
            order = graphs if r % 2 == 0 else list(reversed(graphs))
            for lab, gr, _, _ in order:
                flush.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gr.replay(); b.record()
                ts[lab].append((a, b))
            flush.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); eg.replay(); b.record(); base.append((a, b))
        torch.cuda.synchronize()
        fcntl.flock(lk, fcntl.LOCK_UN)
        for lab, gr, err, o in graphs:   # graph replays must still be correct
            e2 = ((o.float() - ref).norm() / ref.norm()).item()
            if not e2 < 1e-2:
                print(f"  {nm} T={T} {lab}: BAD after replays err {e2:.2e}", flush=True)
        b0 = statistics.median(a.elapsed_time(b) for a, b in base) * 1e3
        med = {lab: statistics.median(a.elapsed_time(b) for a, b in v) * 1e3 for lab, v in ts.items()}
        best_lt = min([v for k, v in med.items() if k.startswith("lt")] or [1e9])
        print(f"== {nm} T={T} N={N} K={K} (empty graph {b0:.1f} us; times include it)", flush=True)
        for lab, v in sorted(med.items(), key=lambda kv: kv[1]):
            print(f"  {lab:20s} {v:7.1f} us  vs best pin {best_lt / v:5.3f}x", flush=True)
        del graphs
