"""Isolated pooler (wgemmc, 12-bit tiles) kernel time vs T, cold L2: python pool_iso.py sub.py [T list] (env knobs MUSE_*)"""
import os, sys, importlib.util, statistics
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
spec = importlib.util.spec_from_file_location("pm", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
Ts = [int(t) for t in (sys.argv[2] if len(sys.argv) > 2 else "1,8,16,32").split(",")]
dev = "cuda"
ext = m._load()
torch.manual_seed(0)
w = (torch.randn(4608, 8192, device=dev) / 90.5).to(torch.bfloat16)
pr_c = m._ct_compress(w)
nozi = torch.empty(0, device=dev, dtype=torch.int32)
noz = torch.empty(0, device=dev, dtype=torch.float32)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
fsum = torch.zeros((), dtype=torch.float32, device=dev)
from torch.profiler import profile, ProfilerActivity
def prew_for(T):
    return ((m._PREW_E if (m._BND4_ET and T <= m._BND4_ETT) else m._PREW) | (m._pc_field(T) << 8)
            | ((m._PSS if T <= 8 else (((m._PSS16 >> 2) & 3) if T <= 16 else (m._PSS16 & 3))) << 16)
            | ((m._WCMS if T > 8 else 0) << 20) | (m._XFIRST_C << 22))
import fcntl
with open("/work/.gpu.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    big = torch.empty(56600000 // 4, dtype=torch.float32, device=dev).fill_(1.0)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for r in range(30):
            fsum.copy_(flush.sum()); big.sum()
        torch.cuda.synchronize()
    sd = sorted(e.device_time for e in prof.events() if e.device_type.name == "CUDA" and "reduce" in e.name.lower())
    print(f"calibration: 56.6 MB sum median {statistics.median(sd):.2f} us ({57.2e-3 / (statistics.median(sd) * 1e-6) * 1e-3:.2f} TB/s)", flush=True)
    for T in Ts:
        h = (torch.randn(T, 8192, device=dev)).to(torch.bfloat16)
        p = torch.zeros(T, 4096, device=dev); lg = torch.zeros(T, 256, device=dev)
        pw = int(os.environ.get("PREW_OVR", "-1"))
        prew = prew_for(T) if pw < 0 else pw
        for _ in range(3):
            ext.wgemmc(*pr_c, h, p, lg, 4608, 4096, 256, noz, prew, nozi)
        torch.cuda.synchronize()
        wf = w.float(); ref = torch.cat([h.float() @ wf[:4096].t(), h.float() @ (wf[4096:4352] + wf[4352:]).t()], 1)
        p.zero_(); lg.zero_()
        ext.wgemmc(*pr_c, h, p, lg, 4608, 4096, 256, noz, prew, nozi); torch.cuda.synchronize()
        err = ((torch.cat([p, lg], 1) - ref).norm() / ref.norm()).item()
        durs = []
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for r in range(60):
                fsum.copy_(flush.sum()); p.zero_(); lg.zero_()
                ext.wgemmc(*pr_c, h, p, lg, 4608, 4096, 256, noz, prew, nozi)
            torch.cuda.synchronize()
        for e in prof.events():
            if e.device_type.name == "CUDA" and "wgemmc" in e.name:
                durs.append(e.device_time if hasattr(e, "device_time") else e.cuda_time)
        durs = durs[5:]
        print(f"T {T:3d} prew {prew:#x}: wgemmc median {statistics.median(durs):7.2f} us  min {min(durs):7.2f}  p90 {sorted(durs)[int(0.9*len(durs))]:7.2f}  "
              f"n {len(durs)}  err {err:.2e}  ({57.2e-3 / (statistics.median(durs) * 1e-6) * 1e-3:.2f} TB/s)", flush=True)
