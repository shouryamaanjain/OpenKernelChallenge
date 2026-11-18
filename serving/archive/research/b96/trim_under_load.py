"""What does torch.cuda.empty_cache() cost while kernels are queued? (H100, alone on the card.)
A worker thread keeps a stream busy with back-to-back BF16 GEMMs (each ~D ms, Q of them queued ahead);
the main thread holds a cache of C GiB in blocks of B GiB and times: empty_cache(), then re-allocating the blocks.
Compared with the same on an idle GPU. If cudaFree waits for queued work, the trim's stall grows with the queue."""
import sys, threading, time
import torch

G = 2**30
def cache(total_gib, block_gib):
    blocks = [torch.empty(int(block_gib * G), dtype=torch.uint8, device="cuda") for _ in range(int(total_gib / block_gib))]
    del blocks  # cached, not returned to the driver

def measure(total_gib, block_gib, busy, depth=8, m=16384):
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    stop = threading.Event(); issued = [0]
    a = torch.randn(m, 8192, device="cuda", dtype=torch.bfloat16); w = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(m, 8192, device="cuda", dtype=torch.bfloat16)
    s = torch.cuda.Stream()
    def work():
        with torch.cuda.stream(s):
            while not stop.is_set():
                for _ in range(depth):
                    torch.mm(a, w, out=out)
                issued[0] += depth
                s.synchronize()
    t = None
    if busy:
        t = threading.Thread(target=work); t.start(); time.sleep(0.3)
    res = []
    for _ in range(6):
        cache(total_gib, block_gib)
        if busy: time.sleep(0.004)  # land somewhere inside a queue of GEMMs
        t0 = time.perf_counter(); torch.cuda.empty_cache(); t1 = time.perf_counter()
        blocks = [torch.empty(int(block_gib * G), dtype=torch.uint8, device="cuda") for _ in range(int(total_gib / block_gib))]
        t2 = time.perf_counter(); del blocks
        res.append((1e3 * (t1 - t0), 1e3 * (t2 - t1)))
    stop.set()
    if t: t.join()
    torch.cuda.synchronize()
    res.sort()
    return res[len(res) // 2], res[-1]

if __name__ == "__main__":
    torch.zeros(1, device="cuda")
    # one GEMM's duration, for scale
    a = torch.randn(16384, 8192, device="cuda", dtype=torch.bfloat16); w = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    torch.mm(a, w); torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(10): torch.mm(a, w)
    torch.cuda.synchronize(); print(f"one 16,384 x 8,192 x 8,192 BF16 GEMM: {100 * (time.perf_counter() - t0):.2f} ms"); del a, w
    for total, block in ((2, 1), (5, 1), (5, 0.25), (8, 1)):
        for busy in (False, True):
            med, worst = measure(total, block, busy)
            print(f"cache {total} GiB in {block} GiB blocks, GPU {'busy (8 GEMMs queued)' if busy else 'idle':22s}: empty_cache {med[0]:6.2f} ms (worst {worst[0]:6.2f}); "
                  f"re-allocating it {med[1]:6.2f} ms (worst {worst[1]:6.2f})")
