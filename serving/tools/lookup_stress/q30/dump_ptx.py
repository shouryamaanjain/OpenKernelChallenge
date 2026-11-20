"""Dump the PTX of _apply_lookup for the tree on PYTHONPATH and show the order of: first global loads, bar.sync, the -1 stores."""
import sys, re
import numpy as np, torch
from sglang.kernels.ops.speculative import dflash
bs, SLOTS, W = 4, 7, dflash.W
pool = torch.zeros((bs + 1, W), dtype=torch.int32, device="cuda")
pool[:] = torch.arange(W, device="cuda", dtype=torch.int32) % 4
rows = torch.arange(1, bs + 1, device="cuda")
positions = rows.new_full((bs, SLOTS + 1), W - 1)
two = "--two" in sys.argv
best = pool.new_full((2, bs + 1), -1) if two else pool.new_full((bs + 1,), -1)
out = torch.randint(40000, 50000, (bs, SLOTS), device="cuda")
greedy = rows.new_ones(bs, dtype=torch.uint8)
scores = torch.randn(bs, SLOTS, 16, 16, device="cuda")
dflash.substitute_lookup(pool, rows, positions[:, 0], best, out, greedy, scores)
torch.cuda.synchronize()
k = dflash._apply_lookup
caches = getattr(k, "device_caches", None)
found = 0
for dev, tup in (caches.items() if caches else []):
    for part in (tup if isinstance(tup, (tuple, list)) else [tup]):
        if isinstance(part, dict):
            for key, ck in part.items():
                asm = getattr(ck, "asm", None)
                if asm and "ptx" in asm:
                    found += 1
                    ptx = asm["ptx"]
                    lines = ptx.split("\n")
                    ev = []
                    for i, l in enumerate(lines):
                        s = l.strip()
                        if re.match(r"(ld\.global|st\.global|bar\.sync|atom)", s) or s.startswith("ret"):
                            ev.append((i, s[:70]))
                    print(f"compiled variant {found}: {len(lines)} PTX lines; num_warps metadata {getattr(ck, 'metadata', None) and getattr(ck.metadata, 'num_warps', None)}")
                    for i, s in ev[:14]:
                        print(f"   line {i}: {s}")
                    open(f"/tmp/apply_{found}.ptx", "w").write(ptx)
print("variants found:", found)
