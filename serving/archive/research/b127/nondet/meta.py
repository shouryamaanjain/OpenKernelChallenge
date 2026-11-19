"""print compiled-kernel metadata + dump asm for the lookup kernels.  python3 meta.py OUTDIR"""
import sys, os, json
import numpy as np, torch
from sglang.kernels.ops.speculative import dflash
outdir = sys.argv[1]; os.makedirs(outdir, exist_ok=True)
bs = 4; SLOTS = 7; width = dflash.W
pool = torch.zeros((bs + 1, width), dtype=torch.int32, device="cuda")
pool.copy_(torch.arange(width, dtype=torch.int32, device="cuda") % 4)
rows = torch.arange(1, bs + 1, device="cuda")
positions = rows.new_full((bs, SLOTS + 1), width - 1)
best = pool.new_full((2, bs + 1), -1)
out = rows.new_zeros((bs, SLOTS)); greedy = rows.new_ones(bs, dtype=torch.uint8)
scores = torch.randn(bs, SLOTS, 16, 16, device="cuda")
variants = {"armed": dict(fork_max=0.0), "union": {}}
if "fork_agree" in dflash.substitute_lookup.__code__.co_varnames:
    variants = {"armed": dict(fork_max=0.0, fork_agree=0.0, fork_split=0.0), "union": dict(fork_agree=dflash.FORK_MAX, fork_split=dflash.FORK_MAX), "consensus": {}}
for n, kw in variants.items():
    dflash.substitute_lookup(pool, rows, positions[:, 0], best, out, greedy, scores, **kw)
torch.cuda.synchronize()
for fname in ("_lookup_tile", "_apply_lookup"):
    fn = getattr(dflash, fname)
    for dev, caches in fn.device_caches.items():
        kc = caches[0]
        for i, (k, kern) in enumerate(kc.items()):
            md = kern.metadata
            d = md._asdict() if hasattr(md, "_asdict") else dict(md.__dict__)
            print(fname, i, {x: d.get(x) for x in ("name", "num_warps", "num_stages", "shared", "launch_pdl", "launch_cooperative_grid", "num_ctas", "cluster_dims")})
            print("   key:", str(k)[:600])
            for ext in ("ttir", "ttgir", "llir", "ptx"):
                if ext in kern.asm:
                    open(f"{outdir}/{fname}.{i}.{ext}", "w").write(kern.asm[ext])
            if "cubin" in kern.asm:
                open(f"{outdir}/{fname}.{i}.cubin", "wb").write(kern.asm["cubin"])
            open(f"{outdir}/{fname}.{i}.key", "w").write(str(k))
