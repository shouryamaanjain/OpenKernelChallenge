"""run each pinned cuBLASLt config (T > 32) once, for ncu: python ncu_pins.py LAYER.py"""
import sys, importlib.util, torch
sys.path.insert(0, "/work/muse_decode_layer")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
dev = "cuda"
ext = L._load()
ws = torch.empty(32 << 20, dtype=torch.uint8, device=dev)
SH = {"qkv": (L.QKV_N, 8192), "o": (8192, 1024), "unp": (8192, 4096), "pr": (4608, 8192)}
torch.cuda.synchronize()
for (nm, T), cands in sorted(L._LT_CANDS.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    if T <= 32:
        continue
    N, K = SH[nm]
    w = torch.randn((N, K), device=dev).to(torch.bfloat16); wT = w.t().contiguous()
    x = torch.randn((T, K), device=dev).to(torch.bfloat16)
    o = torch.empty((T, N), dtype=L._LT_ODT[nm], device=dev)
    lay, cfg = cands[0]
    ct = torch.tensor(list(cfg) + [0], dtype=torch.int64)
    torch.cuda.synchronize()
    print(f"RUN {nm} T={T}", flush=True)
    ext.lts_run(x, wT if lay & 1 else w, o, ct, ws, lay)
    torch.cuda.synchronize()
