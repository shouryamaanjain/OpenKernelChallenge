"""Bad rows of the first aux slice in GATHERED order (block-cyclic layout, 4 ranks, 2 parts at 8,192 rows)."""
import sys
import torch

a = torch.load(sys.argv[1]).double()
b = torch.load(sys.argv[2]).double()
T = a.shape[0]
w = a.shape[1] // 5
per_row = (a[:, :w] - b[:, :w]).norm(dim=-1) / b[:, :w].norm(dim=-1).clamp(min=1e-30)
t = torch.arange(T)
P, R = 2, 4
part = T // P
sl = part // R
g = ((t % part) // sl) * (T // R) + (t // part) * sl + (t % sl)
order = torch.argsort(g)
err_g = per_row[order]  # error by gathered row
bad = (err_g > 0.05).nonzero().flatten()
mid = ((err_g > 0.002) & (err_g <= 0.05)).nonzero().flatten()
same = (err_g <= 1e-6).nonzero().flatten()
print(f"bad {bad.numel()}: gathered range [{int(bad.min())}, {int(bad.max())}]; mod 8 {torch.bincount(bad % 8, minlength=8).tolist()}; per 1024 block {torch.bincount(bad // 1024, minlength=8).tolist()}")
print(f"rounding-level rows {mid.numel()}: mod 8 {torch.bincount(mid % 8, minlength=8).tolist()}; per 1024 block {torch.bincount(mid // 1024, minlength=8).tolist()}")
print(f"identical rows {same.numel()}: mod 8 {torch.bincount(same % 8, minlength=8).tolist()}; per 1024 block {torch.bincount(same // 1024, minlength=8).tolist()}")
print("first 30 bad gathered rows:", bad[:30].tolist())
# error magnitudes of bad rows: distinct levels?
vals = err_g[bad]
print("bad-row error levels (hist 0.05 steps):", torch.histc(vals.float(), bins=12, min=0.05, max=0.65).int().tolist())
