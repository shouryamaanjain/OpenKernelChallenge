#!/usr/bin/env python3
"""Does torch's per-process memory cap reclaim cached blocks (instead of failing) once CUDA graphs exist?
(rig-only, Nov 17.) Static blocks, a captured graph, then a cap of static + 3 GiB and blocks of growing sizes, each
freed before the next: without a cap every size misses the cache and reserved grows."""
import time

import torch

G = 2**30
static = torch.empty(2 * G, dtype=torch.uint8, device="cuda")
x = torch.randn(1024, 1024, device="cuda")
y = x @ x
torch.cuda.synchronize()
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    y = x @ x
graph.replay()
torch.cuda.synchronize()


def growth(label):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_reserved()
    start = time.perf_counter()
    for i in range(40):
        size = int((0.5 + 0.05 * i) * G)
        a = torch.empty(size, dtype=torch.uint8, device="cuda")
        b = torch.empty(size // 3, dtype=torch.uint8, device="cuda")
        del a, b
    took = time.perf_counter() - start
    print(f"{label}: reserved +{(torch.cuda.memory_reserved() - base) / G:.2f} GiB, peak +{(torch.cuda.max_memory_reserved() - base) / G:.2f} GiB, {1e3 * took / 40:.2f} ms per round")
    return base


growth("no cap")
base = growth("no cap again (cache warm)")
torch.cuda.empty_cache()
total = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction((torch.cuda.memory_reserved() + 3.5 * G) / total)
growth("cap = static + 3.5 GiB")
growth("cap again")
try:
    big = torch.empty(4 * G, dtype=torch.uint8, device="cuda")
    print("4 GiB under a 3.5 GiB allowance: allocated?!")
except torch.OutOfMemoryError as error:
    print("live above the cap:", type(error).__name__, str(error)[:160])
graph.replay()
print("graph replays after the reclaims:", bool(torch.isfinite(y).all()))
# The cap follows the level of live memory when it is set again.
torch.cuda.set_per_process_memory_fraction(1.0)
growth("cap lifted")
