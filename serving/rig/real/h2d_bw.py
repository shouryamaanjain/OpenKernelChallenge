"""Pinned host -> GPU copy bandwidth for the sizes the pager uses (rig diagnostic)."""
import time

import torch

src = torch.empty(1 << 30, dtype=torch.uint8, pin_memory=True)
src.fill_(1)
dst = torch.empty(1 << 30, dtype=torch.uint8, device="cuda")
for size_mb in (1, 8, 16, 64, 256, 1024):
    n = size_mb << 20
    reps = max(4, (4 << 30) // n)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(reps):
        off = (i * n) % (1 << 30) if n < (1 << 30) else 0
        off = min(off, (1 << 30) - n)
        dst[off : off + n].copy_(src[off : off + n], non_blocking=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"H2D {size_mb:5d} MiB x{reps}: {reps * n / dt / 1e9:.1f} GB/s")
t0 = time.perf_counter()
for _ in range(4):
    src.copy_(dst, non_blocking=True)
torch.cuda.synchronize()
print(f"D2H 1024 MiB: {4 * (1 << 30) / (time.perf_counter() - t0) / 1e9:.1f} GB/s")
