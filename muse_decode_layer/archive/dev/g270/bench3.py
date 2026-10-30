"""pg2 with wide x-multicast clusters (MC 4 / 8 / 16) and narrow N tiles vs the layer's pinned cuBLASLt GEMMs, judge-style
(CUDA-graph replays, 256 MB flush before each, interleaved, median of REPS; GPU lock held while timing). N may be padded
so the tile count fits one wave of co-resident clusters; correctness is checked on the real columns.
usage (container): python dev/g270/bench3.py LAYER.py [gemms] [Ts]     env: REPS (default 15), CFG (filter substring)"""
import os, sys, statistics, fcntl, importlib.util
sys.path.insert(0, "/work/muse_decode_layer/dev/g270")
sys.path.insert(0, "/work/muse_decode_layer")
import torch
from torch.utils.cpp_extension import load_inline
import pg2

LAY = sys.argv[1]
GEMMS = (sys.argv[2] if len(sys.argv) > 2 else "pr,unp,o,qkv").split(",")
TS = [int(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "128,256").split(",")]
REPS = int(os.environ.get("REPS", "15"))
FILT = os.environ.get("CFG", "")
dev = "cuda"
spec = importlib.util.spec_from_file_location("lay", LAY)
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
SHAPES = {"qkv": (L.QKV_N, 8192), "o": (8192, 1024), "unp": (8192, 4096), "pr": (4096 + 512, 8192)}
ODT = {"qkv": torch.bfloat16, "o": torch.bfloat16, "unp": torch.bfloat16, "pr": torch.float32}
# per gemm: (NW, MC, Npad) candidates; Npad = padded N (multiple of NW), tiles = Npad / NW must be a multiple of MC
CANDS = {
    "pr": [(40, 8, 4640), (40, 4, 4640), (48, 8, 4608), (64, 8, 4608), (72, 8, 4608), (32, 8, 4608), (40, 16, 4800)],
    "unp": [(64, 4, 8192), (64, 8, 8192), (72, 8, 8208), (128, 8, 8192), (80, 8, 8320), (64, 16, 8192)],
    "o": [(64, 4, 8192), (64, 8, 8192), (72, 8, 8208), (128, 8, 8192), (64, 16, 8192)],
    "qkv": [(24, 8, 2304), (24, 4, 2304), (32, 8, 2304), (48, 8, 2304), (40, 8, 2320), (24, 16, 2304)],
}
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
cfgs = []
for nm in GEMMS:
    for T in TS:
        for NW, MC, Np in CANDS[nm]:
            if FILT and FILT not in f"{nm}_{T}_{NW}_{MC}":
                continue
            out = "f32" if ODT[nm] == torch.float32 else "bf16"
            ST = pg2.stages(T, NW, 0)
            cfgs.append((T, NW, min(ST, 8), MC, 0, 1, out))
cfgs = sorted(set(cfgs))
src, cpp, fns = pg2.make_src(cfgs)
# non-portable cluster sizes (MC 16): allow them before the first launch
src = src.replace("  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(tiles * S);",
                  "  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); if (MC > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); attr = true; }\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(tiles * S);")
flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DPG_WATCHDOG"]
print(f"building {len(cfgs)} configs", flush=True)
m = load_inline("pg3_bench", cpp_sources=cpp, cuda_sources=src, functions=fns, extra_cuda_cflags=flags, verbose=False)
ext = L._load()
lt_ws = torch.empty(32 << 20, dtype=torch.uint8, device=dev)
ws = torch.zeros(64 << 20, dtype=torch.uint8, device=dev)
cnt = torch.zeros(4096, dtype=torch.int32, device=dev)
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
        def mk_torch(o):
            return lambda: torch.mm(x, w.t(), out_dtype=torch.float32, out=o) if o.dtype == torch.float32 else torch.mm(x, w.t(), out=o)
        o = torch.empty((T, N), dtype=ODT[nm], device=dev); cands.append(("cublas", mk_torch(o), o, N))
        for L_, cfg in L._LT_CANDS.get((nm, T), []):
            ct = torch.tensor(list(cfg) + [0], dtype=torch.int64)
            o = torch.empty((T, N), dtype=ODT[nm], device=dev)
            f = (lambda L_=L_, ct=ct, o=o: ext.lts_run(x, wT if L_ & 1 else w, o, ct, lt_ws, L_))
            try:
                if f() != 0: continue
            except Exception:
                continue
            cands.append((f"lt{L_}", f, o, N))
        for NW, MC, Np in CANDS[nm]:
            if FILT and FILT not in f"{nm}_{T}_{NW}_{MC}":
                continue
            out = "f32" if ODT[nm] == torch.float32 else "bf16"
            c = (T, NW, min(pg2.stages(T, NW, 0), 8), MC, 0, 1, out)
            fn = getattr(m, pg2.cfg_name(c))
            wp = w if Np == N else torch.cat([w, torch.zeros((Np - N, K), dtype=torch.bfloat16, device=dev)])
            o = torch.empty((T, Np), dtype=ODT[nm], device=dev)
            f = (lambda fn=fn, wp=wp, o=o: fn(x, wp, o, ws, cnt, 1, 0))
            r = f(); torch.cuda.synchronize()
            if r != 0:
                print(f"  {nm} T={T} NW{NW} MC{MC} Np{Np}: launch error {r}", flush=True); continue
            cands.append((f"pg NW{NW} MC{MC} tiles{Np // NW} st{c[2]}", f, o, N))
        torch.cuda.synchronize()
        graphs = []
        for lab, f, o, n_ in cands:
            o.zero_(); f(); torch.cuda.synchronize()
            err = ((o[:, :n_].float() - ref).norm() / ref.norm()).item()
            if not err < 1e-2:
                print(f"  {nm} T={T} {lab}: BAD err {err:.2e}", flush=True); continue
            gr = torch.cuda.CUDAGraph()
            s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_):
                f(); f()
            torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
            with torch.cuda.graph(gr):
                f()
            graphs.append((lab, gr))
        fcntl.flock(lk, fcntl.LOCK_EX)
        ts = {lab: [] for lab, _ in graphs}
        for r in range(REPS):
            for lab, gr in (graphs if r % 2 == 0 else list(reversed(graphs))):
                flush.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gr.replay(); b.record(); ts[lab].append((a, b))
        torch.cuda.synchronize()
        fcntl.flock(lk, fcntl.LOCK_UN)
        med = {lab: statistics.median(a.elapsed_time(b) for a, b in v) * 1e3 for lab, v in ts.items()}
        best_lt = min([v for k, v in med.items() if k.startswith("lt")] or [med["cublas"]])
        macs = 2 * T * N * K
        print(f"== {nm} T={T} N={N} K={K}: FLOP floor {macs / 989e12 * 1e6:.1f} us, byte floor H100 {N * K * 2 / 3.35e12 * 1e6:.1f} us (H200 {N * K * 2 / 4.55e12 * 1e6:.1f}); best pin {best_lt:.1f}", flush=True)
        for lab, v in sorted(med.items(), key=lambda kv: kv[1]):
            print(f"  {lab:34s} {v:7.1f} us  {best_lt / v:5.3f}x pin", flush=True)
