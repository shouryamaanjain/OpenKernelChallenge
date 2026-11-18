"""Which rows of the first aux slice differ between two launches' dumps, and how they are laid out."""
import sys
import torch

a = torch.load(sys.argv[1]).double()
b = torch.load(sys.argv[2]).double()
w = a.shape[1] // 5
x, y = a[:, :w], b[:, :w]
per_row = (x - y).norm(dim=-1) / y.norm(dim=-1).clamp(min=1e-30)
bad = (per_row > float(sys.argv[3]) if len(sys.argv) > 3 else per_row > 0.05).nonzero().flatten()
print(f"rows {a.shape[0]}, bad {bad.numel()}; quantiles of per-row error: " + " ".join(f"{float(torch.quantile(per_row, q)):.1e}" for q in (0.5, 0.9, 0.97, 0.99, 0.999)))
print("first 40 bad rows:", bad[:40].tolist())
print("last 10 bad rows:", bad[-10:].tolist())
for m in (8, 4, 16, 64, 128, 2048):
    hist = torch.bincount(bad % m, minlength=m)
    print(f"bad rows mod {m}: " + (str(hist.tolist()) if m <= 16 else f"nonzero residues {int((hist > 0).sum())} of {m}, max {int(hist.max())}"))
print("by shard of 2048:", torch.bincount(bad // 2048, minlength=4).tolist())
# errors of the bad rows
print("errors of the first 20 bad rows:", [round(float(v), 3) for v in per_row[bad[:20]]])
mid = ((per_row > 0.005) & (per_row <= 0.05)).sum()
print(f"rows with error in (0.005, 0.05]: {int(mid)}; rows <= 1e-6: {int((per_row <= 1e-6).sum())}")
