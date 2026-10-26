# host side of src/r8.cu: 8-row-strip units (two k-blocks per unit) and per-warp escape records
import torch


def compress_r8(w, d9):
    """w [N, K] bf16 -> units uint8 [N/8, K/128, 1536] (r8 layout), base, escapes (rows, cols, high byte)."""
    N, K = w.shape
    S8, KH = N // 8, K // 128
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hb = u >> 8
    lb = u & 0xFF
    e7 = hb & 0x7F
    sign = hb >> 7
    cnt = torch.bincount(e7.flatten(), minlength=128).cpu()
    win = torch.stack([cnt[b:b + 8].sum() for b in range(121)])
    base = int(win.argmax())
    e3 = e7 - base
    ok = (e3 >= 0) & (e3 <= 7)
    code = torch.where(ok, (sign << 3) | e3.clamp(0, 7), sign << 3)
    lb6 = lb.view(S8, 8, KH, 2, 4, 16)          # [strip, g, unit, half (k-block of the pair), c, 16 k]
    c6 = code.view(S8, 8, KH, 2, 4, 16)
    p0 = lb6[:, :, :, 0].permute(0, 2, 1, 3, 4)  # [strip, unit, g, c, 16]
    p1 = lb6[:, :, :, 1].permute(0, 2, 1, 3, 4)
    p2 = (c6[:, :, :, 0] | (c6[:, :, :, 1] << 4)).permute(0, 2, 1, 3, 4)
    units = torch.stack([p0, p1, p2], dim=2).contiguous().to(torch.uint8).view(S8, KH, 1536)
    idx = (~ok).nonzero()
    rows, cols = idx[:, 0].long(), idx[:, 1].long()
    ehb = hb[rows, cols].long()
    return dict(units=d9(units), base=base, rows=rows, cols=cols, hb=ehb, S8=S8, KH=KH)


def plan_r8(S8, KH, NW, rows, cols, hb, ESR=16):
    """Escape records [S8 * NW, ESR] int32: n | lane << 8 | elem << 13 | hb << 18 sorted by n (n = unit of the warp)."""
    KU = KH // NW
    rows, cols, hb = rows.cpu().long(), cols.cpu().long(), hb.cpu().long()
    strip, g = rows // 8, rows % 8
    kb = cols // 64
    unit, h = kb // 2, kb % 2
    kk = cols % 64
    c, i = kk // 16, kk % 16
    s, j = i // 4, i % 4
    q = 4 * s + h + 2 * (j >= 2).long()
    e = 2 * q + (j % 2)
    lane = g * 4 + c
    warp, n = unit // KU, unit % KU
    rec = n | (lane << 8) | (e << 13) | (hb << 18)
    gid = strip * NW + warp
    order = torch.argsort(gid * 4096 + n)
    rec, gid = rec[order], gid[order]
    G = S8 * NW
    counts = torch.bincount(gid, minlength=G)
    assert int(counts.max()) <= ESR, f"r8: too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.full((G, ESR), 0xFFFFFFFF, dtype=torch.int64)
    tab[gid, pos] = rec
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()
