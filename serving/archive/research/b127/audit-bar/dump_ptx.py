"""audit-bar: compile the lookup kernels of a tree (default + identity configs) and dump TTGIR/PTX/SASS of
_apply_lookup, then report barrier positions relative to the loads/stores of best/second/out.
  python3 dump_ptx.py TAG DFLASH_PY OUTDIR"""
import importlib.util
import os
import re
import sys

import numpy as np
import torch

tag, path, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(outdir, exist_ok=True)
spec = importlib.util.spec_from_file_location("dflash_" + tag, path)
M = importlib.util.module_from_spec(spec)
sys.modules["dflash_" + tag] = M
spec.loader.exec_module(M)

W, SLOTS, K = M.W, 7, 16
two = "FORK_AGREE" in dir(M)
for bs in (1, 32):
    pool = torch.full((bs + 1, W), -1, dtype=torch.int32, device="cuda")
    pool[:, :W] = torch.arange(W, device="cuda", dtype=torch.int32) % 4
    rows = torch.arange(1, bs + 1, device="cuda")
    anchors = rows.new_full((bs, SLOTS + 1), W - 1)[:, 0]
    best = pool.new_full((2, bs + 1) if two else (bs + 1,), -1)
    out = rows.new_zeros((bs, SLOTS))
    greedy = torch.ones(bs, dtype=torch.uint8, device="cuda")
    scores = torch.randn(bs, SLOTS, K, K, device="cuda")
    M.substitute_lookup(pool, rows, anchors, best, out, greedy, scores)
    if two:
        M.substitute_lookup(pool, rows, anchors, best, out, greedy, scores,
                            fork_agree=M.FORK_MAX, fork_split=M.FORK_MAX)
torch.cuda.synchronize()

fn = M._apply_lookup
kernels = []
for dev, entry in fn.device_caches.items():
    cache = entry[0]
    for key, ck in cache.items():
        kernels.append(ck)
print(f"{tag}: {len(kernels)} compiled _apply_lookup variants")
for n, ck in enumerate(kernels):
    asm = ck.asm
    for kind in ("ttgir", "ptx", "sass"):
        if kind in asm:
            with open(os.path.join(outdir, f"apply_{n}.{kind}"), "w") as f:
                f.write(asm[kind] if isinstance(asm[kind], str) else asm[kind].decode())
    ptx = asm["ptx"]
    lines = ptx.splitlines()
    ev = []
    for i, ln in enumerate(lines):
        s = ln.strip()
        if re.search(r"\bbar\.sync|barrier\.sync|bar\.warp|barrier\.cta", s):
            ev.append((i, "BAR", s))
        elif re.search(r"\b(ld|st|atom|red)\.(global|shared|shared::cta)", s) or re.search(r"\b(ld|st)\.(global|shared)", s):
            ev.append((i, "MEM", s))
        elif s.startswith("ret") or s.startswith("exit") or "@%p" in s and ("bra" in s):
            ev.append((i, "CTL", s))
    meta = ck.metadata
    nw = getattr(meta, "num_warps", None)
    shared = getattr(meta, "shared", None)
    consts = None
    try:
        consts = {k: v for k, v in ck.src.constants.items()} if hasattr(ck, "src") else None
    except Exception:
        pass
    with open(os.path.join(outdir, f"apply_{n}.events"), "w") as f:
        f.write(f"num_warps={nw} shared={shared} constants={consts}\n")
        for i, k, s in ev:
            f.write(f"{i:5d} {k} {s}\n")
    nbar = sum(1 for e in ev if e[1] == "BAR")
    print(f"  variant {n}: num_warps={nw} shared={shared} bar.sync count={nbar} ptx lines={len(lines)}")
