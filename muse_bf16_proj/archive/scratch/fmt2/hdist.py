# Distribution of the BF16 half-exponent h = e >> 1 for Gaussian weights (std 1/sqrt(K)), and block-adaptive window fits.
import torch, math, sys
torch.manual_seed(1)
for name, (n, k) in {"pooler": (4096, 8192), "o": (8192, 1024), "unpooler": (8192, 4096)}.items():
    w = (torch.randn(n, k, device="cuda") / math.sqrt(k)).to(torch.bfloat16)
    u = w.view(torch.int16).to(torch.int32) & 0xFFFF
    e = (u >> 7) & 0xFF
    h = e >> 1
    nz = e > 0
    hs = h[nz]
    vals, cnt = torch.unique(hs, return_counts=True)
    p = cnt.double() / cnt.sum()
    order = torch.argsort(p, descending=True)
    H = -(p * torch.log2(p)).sum().item()
    print(f"{name}: h entropy {H:.3f} bits; top h:", [(int(vals[i]), round(float(p[i]), 5)) for i in order[:9]])
    hmax = int(vals.max())
    # 12-bit window: 8 values [hmax-7, hmax]; 11-bit fixed: 4 values best placed
    for wsz in (4, 8):
        best = max(((hs >= b) & (hs < b + wsz)).double().mean().item() for b in range(hmax - 12, hmax + 1))
        print(f"  fixed window {wsz}: coverage {best:.5f}")
    # block-adaptive: per block of B consecutive weights along k, does max h - min h <= 3 ?
    for B in (8, 16, 32):
        hb = h.view(n, k // B, B).float()
        hb = torch.where(nz.view(n, k // B, B), hb, torch.full_like(hb, float('nan')))
        mx = torch.nan_to_num(hb, nan=-1e9).amax(-1)
        mn = torch.nan_to_num(hb, nan=1e9).amin(-1)
        spread = mx - mn
        f2 = (spread <= 3).double().mean().item()
        f1 = (spread <= 1).double().mean().item()
        fit_top = ((mn >= hmax - 3)).double().mean().item()   # fits the global top 2-bit window
        print(f"  block {B}: spread<=3 {f2:.4f}, spread<=1 {f1:.4f}, fits global top-4 window {fit_top:.4f};"
              f" bits (2/3-bit, 1-bit flag) {8 + 1 + 2 * f2 + 3 * (1 - f2) + 1 / B:.3f}; with adaptive base (+2 bits/blk) {8 + 1 + 2 * f2 + 3 * (1 - f2) + 3 / B:.3f}")
    del w, u, e, h
