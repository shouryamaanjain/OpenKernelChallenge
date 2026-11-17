"""What does a full cache drop cost? torch.cuda.empty_cache() (cudaFree) of N blocks and the cudaMalloc of the same
blocks afterwards, as a trim at a pass's start would cause. Sizes: a mix like a pass's large blocks."""
import time, torch
torch.cuda.init()
x = torch.empty(1, device="cuda")
sizes_mb = [512, 256, 256, 128, 128, 128, 64, 64, 64, 64, 32, 32, 32, 32, 16, 16, 16, 16, 8, 8]   # 1.87 GiB, 20 blocks
def cycle():
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    blocks = [torch.empty(s << 20, dtype=torch.uint8, device="cuda") for s in sizes_mb]
    torch.cuda.synchronize(); t1 = time.perf_counter()
    for b in blocks:
        b[::4096] = 1          # touch
    torch.cuda.synchronize(); t2 = time.perf_counter()
    del blocks
    torch.cuda.synchronize(); t3 = time.perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(); t4 = time.perf_counter()
    return t1 - t0, t2 - t1, t4 - t3
res = [cycle() for _ in range(8)][2:]
gib = sum(sizes_mb) / 1024
m = lambda i: 1e3 * sorted(r[i] for r in res)[len(res) // 2]
print(f"{len(sizes_mb)} blocks, {gib:.2f} GiB: cudaMalloc {m(0):.1f} ms ({m(0) / gib:.1f} ms/GiB), first touch {m(1):.1f} ms, empty_cache {m(2):.1f} ms ({m(2) / gib:.1f} ms/GiB)")
# cached reuse for comparison
blocks = [torch.empty(s << 20, dtype=torch.uint8, device="cuda") for s in sizes_mb]; del blocks
torch.cuda.synchronize(); t0 = time.perf_counter()
blocks = [torch.empty(s << 20, dtype=torch.uint8, device="cuda") for s in sizes_mb]
torch.cuda.synchronize(); print(f"same blocks from the cache: {1e3 * (time.perf_counter() - t0):.2f} ms")
