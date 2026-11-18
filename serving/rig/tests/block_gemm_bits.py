"""Does a BF16 GEMM computed per block of rows give the bits of one GEMM over all rows (cuBLAS through torch)?
The pulled qkv gather runs torch.mm per rank's rows where the all-gathered form runs F.linear over all of them.
Rig-only; takes the GPU lock, so it runs between a queue's servers.
  python block_gemm_bits.py [--n 4608]      (n = the qkv slice's output width: 4,608 at 4 ranks of 128 heads, 2,304 at 8)
"""
import argparse
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/work/serving/rig/bench")
from moe_bench import hold_gpu_lock  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=4608)
ap.add_argument("--tf32", action="store_true", help="the server's setting for Muse: torch.set_float32_matmul_precision('high')")
args = ap.parse_args()
hold_gpu_lock()
if args.tf32:
    torch.set_float32_matmul_precision("high")
torch.manual_seed(0)
dev = "cuda"
W = (torch.randn(args.n, 8192, device=dev) * 0.02).to(torch.bfloat16)
cases = [(1100, 4), (1300, 4), (1500, 4), (1024, 4), (2048, 4), (3616, 4), (4096, 8), (5120, 8), (6144, 8), (8192, 4), (8192, 8), (16384, 4), (16384, 8)]
bad = 0
for total, parts in cases:
    X = torch.randn(total, 8192, device=dev).to(torch.bfloat16)
    full = F.linear(X, W)
    rows = total // parts
    out = torch.empty((parts, rows, args.n), dtype=torch.bfloat16, device=dev)
    for i in range(parts):
        torch.mm(X[i * rows : (i + 1) * rows], W.t(), out=out[i])
    blocks = out.view(-1, args.n)
    differing = int((full[: rows * parts] != blocks).any(dim=1).sum())
    rel = float((full[: rows * parts].float() - blocks.float()).norm() / full.float().norm())
    bad += differing > 0
    print(f"rows {total:6d} in {parts} blocks of {rows:5d}, n {args.n}: rows with different bits {differing:6d}, rel L2 {rel:.2e}", flush=True)
    del X, full, out, blocks
print(f"RESULT (tf32 {args.tf32}): {len(cases) - bad} of {len(cases)} cases bit-identical")
