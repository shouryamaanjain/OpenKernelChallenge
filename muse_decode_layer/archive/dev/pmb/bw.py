import torch, statistics, fcntl
from torch.profiler import profile, ProfilerActivity
dev = "cuda"
with open("/work/.gpu.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    for mb in (56.6, 256, 1024):
        big = torch.empty(int(mb * 1e6) // 4, dtype=torch.float32, device=dev).fill_(1.0)
        flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
        for _ in range(3): big.sum()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for r in range(20):
                flush.fill_(float(r)); big.sum()
            torch.cuda.synchronize()
        sd = sorted(e.device_time for e in prof.events() if e.device_type.name == "CUDA" and "reduce" in e.name.lower())
        print(f"{mb} MB sum: median {statistics.median(sd):.2f} us -> {mb * 1e-3 / (statistics.median(sd) * 1e-6) * 1e-3:.2f} TB/s", flush=True)
        del big
