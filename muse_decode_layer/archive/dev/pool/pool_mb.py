"""Pooler (wgemmc) standalone timing vs T: python pool_mb.py sub.py [T,...]  (cold L2 per replay, CUPTI kernel durations)
env POOL_PREW_OR (int, OR-ed into prew), POOL_REPS"""
import os, sys, importlib.util, statistics
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import reference as ref
from torch.profiler import profile, ProfilerActivity
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
spec = importlib.util.spec_from_file_location("pmb", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
import fcntl
lk = open("/work/.gpu.lock", "w")
fcntl.flock(lk, fcntl.LOCK_EX)
st = m.prepare(w)
ext = m._load() if hasattr(m, "_load") else m.ext
Ts = [int(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else "1,8,16,32".split(","))]
REPS = int(os.environ.get("POOL_REPS", "40"))
OR = int(os.environ.get("POOL_PREW_OR", "0"))
dev = "cuda"
flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
for T in Ts:
    h = (torch.randn(T, 8192, device=dev) * 0.5).to(torch.bfloat16)
    p = torch.zeros(T, m.D_EXPERT, device=dev)
    lg = torch.zeros(T, m.N_EXPERTS, device=dev)
    prew = (m._PREW_E if (m._BND4_ET and T <= 8) else m._PREW) | (m._pc_field(T) << 8) | ((m._PSS if T <= 8 else (((m._PSS16 >> 2) & 3) if T <= 16 else (m._PSS16 & 3))) << 16) | ((m._WCMS if T > 8 else 0) << 20) | (m._XFIRST_C << 22)
    prew |= OR
    def run():
        ext.wgemmc(*st["pr_c"], h, p, lg, m.D_EXPERT + 2 * m.N_EXPERTS, m.D_EXPERT, m.N_EXPERTS, (m._NOZERO[0] if m._NOZERO[0] is not None else torch.empty(0, device=dev)), prew, st["nozi"])
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            flush.fill_(1.0); run()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        flush.fill_(1.0)
        run()
    torch.cuda.synchronize()
    for _ in range(5): g.replay()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(REPS): g.replay()
        torch.cuda.synchronize()
    durs = [e.device_time for e in prof.events() if e.device_type.name == "CUDA" and "wgemmc" in e.name]
    gaps = []
    ev = sorted([e for e in prof.events() if e.device_type.name == "CUDA"], key=lambda e: e.time_range.start)
    for a, b in zip(ev, ev[1:]):
        if "wgemmc" in b.name and "wgemmc" not in a.name:
            gaps.append(b.time_range.end - a.time_range.end)
    print(f"T {T:3d} prew {prew:#x}: wgemmc dur p50 {statistics.median(durs):6.2f} us (n {len(durs)}), flush-end -> end p50 {statistics.median(gaps):6.2f}", flush=True)
