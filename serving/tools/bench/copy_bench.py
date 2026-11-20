import time, torch
torch.cuda.init()
def bench(rows, width, n=40):
    src = torch.randn(rows, width, device="cuda").to(torch.bfloat16)
    dst = torch.empty_like(src)
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); dst.copy_(src); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    ts.sort()
    mb = src.numel() * 2 / 1e6
    print(f"copy_ [{rows}, {width}] bf16 = {mb:.0f} MB: min {ts[0]*1e3:.3f} ms, median {ts[len(ts)//2]*1e3:.3f} ms ({mb/ts[0]/1e3:.0f} GB/s at min)")
    return src
bench(16384, 4096); bench(2048, 8192); bench(2048, 4096)
a = torch.randn(8, 2048, 4096, device="cuda").to(torch.bfloat16); o = torch.empty(2048, 4096, device="cuda", dtype=torch.bfloat16); ts = []
for _ in range(40):
    torch.cuda.synchronize(); t = time.perf_counter(); torch.sum(a, dim=0, out=o); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
print(f"torch.sum over [8, 2048, 4096] bf16: min {min(ts)*1e3:.3f} ms, median {sorted(ts)[20]*1e3:.3f} ms")
