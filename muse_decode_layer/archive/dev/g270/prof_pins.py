"""kernel names / grid / block of the layer's pinned cuBLASLt configs (torch profiler)"""
import sys, importlib.util, torch
sys.path.insert(0, "/work/muse_decode_layer")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
dev = "cuda"
ext = L._load()
ws = torch.empty(32 << 20, dtype=torch.uint8, device=dev)
SH = {"qkv": (L.QKV_N, 8192), "o": (8192, 1024), "unp": (8192, 4096), "pr": (4608, 8192)}
for (nm, T), cands in L._LT_CANDS.items():
    N, K = SH[nm]
    w = torch.randn((N, K), device=dev).to(torch.bfloat16); wT = w.t().contiguous()
    x = torch.randn((T, K), device=dev).to(torch.bfloat16)
    o = torch.empty((T, N), dtype=L._LT_ODT[nm], device=dev)
    lay, cfg = cands[0]
    ct = torch.tensor(list(cfg) + [0], dtype=torch.int64)
    f = lambda: ext.lts_run(x, wT if lay & 1 else w, o, ct, ws, lay)
    f(); torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as prof:
        f(); torch.cuda.synchronize()
    evs = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    for e in evs:
        print(f"{nm} T={T} lay {lay} cfg {cfg}: {e.name[:150]}  {e.device_time:.1f} us", flush=True)
