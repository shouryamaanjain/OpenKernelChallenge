import math, torch
torch.manual_seed(0)
H = 8192
w = 0.045 * torch.randn(256, H)
mean = torch.randn(H)
align = 0.07 * torch.randn(256, 1)
rows = w + align * mean[None, :] / math.sqrt(H)
hi = rows.to(torch.bfloat16); lo = (rows - hi.float()).to(torch.bfloat16)
def stats(M, name):
    u = M.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e7 = (u >> 8) & 0x7F
    cnt = torch.bincount(e7.flatten(), minlength=128)
    win = torch.stack([cnt[b:b + 8].sum() for b in range(121)])
    base = int(win.argmax())
    esc = ((e7 < base) | (e7 > base + 7))
    # rd plan granularity: 16-row strip x (KB / 8 warps) k-range = 16 rows x 1024 cols
    pw = esc.view(M.shape[0] // 16, 16, 8, 1024).sum((1, 3))
    print(name, "base", base, "escapes", int(esc.sum()), "frac %.2e" % float(esc.float().mean()), "max per warp", int(pw.max()))
    print("   counts around base", [(i, int(cnt[i])) for i in range(max(0, base - 3), min(128, base + 11))])
stats(hi, "hi")
stats((lo.float() * 256).to(torch.bfloat16), "lo*256")
stats(torch.cat([hi, (lo.float() * 256).to(torch.bfloat16)]), "hi+lo*256")
stats(lo, "lo")
