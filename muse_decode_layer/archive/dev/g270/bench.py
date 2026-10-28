"""Judge-style microbenchmark of the T > 32 projection GEMMs: the layer's pinned cuBLASLt configs (lts_run), cuBLAS
default (torch.mm), and CUTLASS sm90 configs (dev/g270/cg.py). CUDA-graph replays, 256 MB read flush before each,
interleaved, median of REPS (default 20), GPU lock held while timing. Correctness vs fp32 torch.
usage: python bench.py LAYER.py [gemms] [Ts]   e.g. python bench.py sub_v216s.py qkv,o,unp,pr 128,256
env: CFGS (comma list of config names, default all), REPS, MODES (stream-K modes, e.g. 'h,s2,s3,s4,k,d')"""
import os, sys, statistics, fcntl, importlib.util, threading
sys.path.insert(0, "/work/muse_decode_layer/dev/g270")
import torch
from torch.utils.cpp_extension import load_inline
import cg

LAY = sys.argv[1]
GEMMS = (sys.argv[2] if len(sys.argv) > 2 else "qkv,o,unp,pr").split(",")
TS = [int(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "128,256").split(",")]
REPS = int(os.environ.get("REPS", "20"))
dev = "cuda"
spec = importlib.util.spec_from_file_location("lay", LAY)
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
SHAPES = {"qkv": (L.QKV_N, 8192), "o": (8192, 1024), "unp": (8192, 4096), "pr": (4096 + 512, 8192)}
ODT = {"qkv": torch.bfloat16, "o": torch.bfloat16, "unp": torch.bfloat16, "pr": torch.float32}
# (name, TM, TN, TK, CM, CN, kind, sched, swap, out)
ALL = [
    ("s_c128x128x64", 128, 128, 64, 1, 1, 0, 1, 1, "bf16"),
    ("s_c128x128x64c2", 128, 128, 64, 2, 1, 0, 1, 1, "bf16"),
    ("s_p64x128x64", 64, 128, 64, 1, 1, 1, 0, 1, "bf16"),
    ("s_p64x128x128", 64, 128, 128, 1, 1, 1, 0, 1, "bf16"),
    ("s_p64x64x128", 64, 64, 128, 1, 1, 1, 0, 1, "bf16"),
    ("s_c128x64x128", 128, 64, 128, 1, 1, 0, 1, 1, "bf16"),
    ("s_c128x128x128", 128, 128, 128, 1, 1, 0, 1, 1, "bf16"),
    ("s_c128x256x64", 128, 256, 64, 1, 1, 0, 1, 1, "bf16"),
    ("s_p64x256x64", 64, 256, 64, 1, 1, 1, 0, 1, "bf16"),
    ("n_c128x128x64", 128, 128, 64, 1, 1, 0, 1, 0, "bf16"),
    ("n_c128x256x64", 128, 256, 64, 1, 1, 0, 1, 0, "bf16"),
    ("s_c128x128x64f", 128, 128, 64, 1, 1, 0, 1, 1, "f32"),
    ("s_p64x128x64f", 64, 128, 64, 1, 1, 1, 0, 1, "f32"),
    ("s_c128x256x64f", 128, 256, 64, 1, 1, 0, 1, 1, "f32"),
    ("n_c128x128x64f", 128, 128, 64, 1, 1, 0, 1, 0, "f32"),
]
sel = os.environ.get("CFGS")
CFGS = [c for c in ALL if (sel is None or c[0] in sel.split(","))]
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
FLAGS = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20", "--expt-relaxed-constexpr", "-DCUTLASS_ENABLE_GDC_FOR_SM90",
         "-I" + cg.INC, "-I" + cg.INC.replace("/include", "/tools/util/include"), "-diag-suppress", "177,20012,20013,20014,20015,3189"]
# one module per config, compiled in parallel threads
mods = {}
def build(c):
    src, cpp, fns = cg.make_src([c])
    try:
        mods[c[0]] = load_inline("g270_" + c[0], cpp_sources=cpp, cuda_sources=src, functions=fns, extra_cuda_cflags=FLAGS, verbose=False)
    except Exception as e:
        print("BUILD FAILED", c[0], str(e)[-300:], flush=True)
ths = [threading.Thread(target=build, args=(c,)) for c in CFGS]
for t in ths: t.start()
for t in ths: t.join()
print("built", sorted(mods), flush=True)
ext = L._load()
lt_ws = torch.empty(32 << 20, dtype=torch.uint8, device=dev)
ws = torch.zeros(256 << 20, dtype=torch.uint8, device=dev)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
lk = open("/work/.gpu.lock", "w")
MODES = os.environ.get("MODES", "h,s2,s3,s4,k").split(",")
MCODE = {"h": (1, 0), "s2": (2, 1), "s3": (3, 1), "s4": (4, 1), "s6": (6, 1), "s8": (8, 1), "k": (1, 2), "d": (1, 3),
         "hn": (1, 8), "n2": (2, 9), "n3": (3, 9), "n4": (4, 9), "n6": (6, 9), "kn": (1, 10)}
for nm in GEMMS:
    N, K = SHAPES[nm]
    g = torch.Generator(device=dev).manual_seed(1)
    w = (torch.randn((N, K), generator=g, device=dev) * 0.02).to(torch.bfloat16)
    wT = w.t().contiguous()
    for T in TS:
        x = torch.randn((T, K), generator=g, device=dev).to(torch.bfloat16)
        ref = torch.mm(x.float(), w.float().t())
        cands = []   # (label, fn)
        def mk_torch(o):
            return lambda: torch.mm(x, w.t(), out_dtype=torch.float32, out=o) if o.dtype == torch.float32 else torch.mm(x, w.t(), out=o)
        o = torch.empty((T, N), dtype=ODT[nm], device=dev); cands.append(("cublas", mk_torch(o), o))
        for L_, cfg in L._LT_CANDS.get((nm, T), []):
            ct = torch.tensor(list(cfg) + [0], dtype=torch.int64)
            o = torch.empty((T, N), dtype=ODT[nm], device=dev)
            f = (lambda L_=L_, ct=ct, o=o: ext.lts_run(x, wT if L_ & 1 else w, o, ct, lt_ws, L_))
            try:
                if f() != 0: continue
            except Exception:
                continue
            cands.append((f"lt{L_}:{cfg[1]}/{cfg[8]}", f, o))
        for c in CFGS:
            if (c[9] == "f32") != (ODT[nm] == torch.float32) or c[0] not in mods:
                continue
            m = getattr(mods[c[0]], c[0])
            for md in (MODES if c[7] == 1 else ["h"]):
                sp, mo = MCODE[md]
                o = torch.empty((T, N), dtype=ODT[nm], device=dev)
                f = (lambda m=m, o=o, sp=sp, mo=mo: m(x, w, o, ws, sp, mo, 0, 0))
                need = m(x, w, o, ws, sp, mo, 0, 1)
                if need < 0 or need > ws.numel():
                    continue
                r = f()
                if r != 0:
                    continue
                cands.append((f"{c[0]}:{md}", f, o))
        torch.cuda.synchronize()
        res = []
        graphs = []
        for lab, f, o in cands:
            o.zero_(); f(); torch.cuda.synchronize()
            err = ((o.float() - ref).norm() / ref.norm()).item()
            if not err < 1e-2:
                print(f"  {nm} T={T} {lab}: BAD err {err:.2e}", flush=True)
                continue
            gr = torch.cuda.CUDAGraph()
            s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_):
                f(); f()
            torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
            with torch.cuda.graph(gr):
                f()
            graphs.append((lab, gr, err))
        fcntl.flock(lk, fcntl.LOCK_EX)
        ts = {lab: [] for lab, _, _ in graphs}
        # empty-graph baseline (graph launch overhead)
        eg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(eg):
            pass
        base = []
        for r in range(REPS):
            order = graphs if r % 2 == 0 else list(reversed(graphs))
            for lab, gr, _ in order:
                flush.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gr.replay(); b.record()
                ts[lab].append((a, b))
            flush.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); eg.replay(); b.record(); base.append((a, b))
        torch.cuda.synchronize()
        fcntl.flock(lk, fcntl.LOCK_UN)
        b0 = statistics.median(a.elapsed_time(b) for a, b in base) * 1e3
        med = {lab: statistics.median(a.elapsed_time(b) for a, b in v) * 1e3 for lab, v in ts.items()}
        best_lt = min([v for k, v in med.items() if k.startswith("lt")] or [med["cublas"]])
        print(f"== {nm} T={T} N={N} K={K} (empty graph {b0:.1f} us; times include it)", flush=True)
        for lab, v in sorted(med.items(), key=lambda kv: kv[1])[:14]:
            print(f"  {lab:28s} {v:7.1f} us  vs best pin {best_lt / v:5.3f}x", flush=True)
        del graphs
