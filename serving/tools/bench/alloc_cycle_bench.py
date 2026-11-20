"""Cost of bounding torch's CUDA cache at pass boundaries: allocate a pass-like set of large blocks, free them, and
either keep the cache (reuse) or torch.cuda.empty_cache() (cudaFree + cudaMalloc next time). Per cycle, ms."""
import time, torch
torch.cuda.init()
shapes = [(16384, 8192)] * 12 + [(16384, 4096)] * 12 + [(32768, 40960)] + [(32768, 8192)] * 2 + [(2048, 8192)] * 40 + [(2048, 40960)] * 2
def cycle(flush):
    torch.cuda.synchronize(); t = time.perf_counter()
    xs = [torch.empty(s, dtype=torch.bfloat16, device="cuda") for s in shapes]
    del xs
    if flush:
        torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) * 1e3
gib = sum(a * b * 2 for a, b in shapes) / 2**30
cycle(False)
keep = sorted(cycle(False) for _ in range(10)); flush = sorted(cycle(True) for _ in range(10))
print(f"{len(shapes)} blocks, {gib:.1f} GiB per cycle: cache kept {keep[5]:.2f} ms per cycle, emptied every cycle {flush[5]:.2f} ms (min {flush[0]:.2f}, max {flush[-1]:.2f})")
