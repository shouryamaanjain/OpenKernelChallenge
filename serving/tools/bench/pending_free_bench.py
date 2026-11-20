#!/usr/bin/env python3
"""Does a block that was used on a second stream stay unusable after its free while that stream is busy, and do
memory_stats' active - allocated bytes show it? (rig-only, Nov 17: the mechanism behind the SP passes' memory on the
judge, where the host runs layers ahead of the GPU and NCCL records every collective tensor on its own stream.)"""
import time

import torch

G = 2**30
side = torch.cuda.Stream()
work = torch.randn(8192, 8192, device="cuda")


def pending():
    st = torch.cuda.memory_stats()
    return (st["active_bytes.all.current"] - st["allocated_bytes.all.current"]) / G


def busy(stream, n):
    with torch.cuda.stream(stream):
        for _ in range(n):
            work @ work


for record in (False, True):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_reserved()
    busy(side, 60)  # the side stream is behind for a while
    t0 = time.perf_counter()
    for layer in range(12):
        x = torch.empty(G // 2, dtype=torch.uint8, device="cuda")
        if record:
            x.record_stream(side)
        del x
    host = time.perf_counter() - t0
    print(f"record_stream={record}: after 12 alloc/free rounds of 0.5 GiB in {1e3 * host:.1f} ms: reserved +{(torch.cuda.memory_reserved() - base) / G:.2f} GiB, pending free {pending():.2f} GiB")
    torch.cuda.synchronize()
    y = torch.empty(1024, device="cuda")  # a malloc processes the completed events
    print(f"   after the side stream caught up: pending free {pending():.2f} GiB, reserved +{(torch.cuda.memory_reserved() - base) / G:.2f} GiB (cached, reusable)")
