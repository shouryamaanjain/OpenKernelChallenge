import torch, statistics
from torch.profiler import profile, ProfilerActivity
torch.manual_seed(0)
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for (n, k, m) in [(4096, 8192, 256), (8192, 4096, 256), (2304, 8192, 256), (4096, 8192, 128)]:
    w = (torch.randn(n, k, device="cuda") / k ** 0.5).to(torch.bfloat16)
    x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
    o = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    for _ in range(3): torch.mm(x, w.t(), out=o)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(20):
            FL.sum(); torch.mm(x, w.t(), out=o)
        torch.cuda.synchronize()
    ev = [e for e in prof.events() if e.device_type.name == "CUDA" and "reduce" not in e.name.lower() and "sum" not in e.name.lower()]
    names = {}
    for e in ev: names.setdefault(e.name, []).append(e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total)
    for nm, ts in names.items():
        print(f"n={n} k={k} m={m}: {nm[:90]} x{len(ts)} median {statistics.median(ts):.2f} us  (2nk m / t = {2 * n * k * m / statistics.median(ts) / 1e6:.0f} TFLOP/s)")
