# 11-bit weight units for rd (code bit 21, F11): per 1024-weight unit (16 rows x 64 k, perm layout as the 12-bit units)
# [low bytes rows g: 512][low bytes rows g + 8: 512][code words A0, A1 per lane: 256][code word B per lane: 128] = 1408 B.
# Code = sign + 2-bit offset of exp >> 1 from base b (window b..b+3, ~98.6% of N(0, 1/K) weights); escapes (exponent
# outside the window) are stored as offset 0 and fixed in the kernel by xor-ing b ^ e7 into the staged high byte.
# Records: 16 bits, lane | j << 5 | q << 7 | t << 10 (q = 2 st + h: staged word, j: byte, e7 = b - 59 + t), in per-warp
# blocks [16 count bytes (one per unit n)][records in unit order], rs bytes per warp (multiple of 16).
import torch


def compress11(w: torch.Tensor, shift=False):
    """w [N, K] bf16 -> dict(units [S, KB, 1408] uint8, base, rows, cols, e7 of the escapes)."""
    N, K = w.shape
    assert N % 16 == 0 and K % 64 == 0
    S, KB = N // 16, K // 64
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hb, lb = u >> 8, u & 0xFF
    e7, sign = hb & 0x7F, hb >> 7
    if shift:   # shifted pairing: s = (e8 + 1) >> 1 = e7 + exp0 (exp0 = top bit of the low byte)
        e7 = e7 + (lb >> 7)
    cnt = torch.bincount(e7.flatten(), minlength=129).cpu()
    b = int(max(range(125), key=lambda i: int(cnt[i:i + 4].sum())))
    off = e7 - b
    ok = (off >= 0) & (off <= 3)
    assert int(e7.max()) <= b + 4, "F11: an exponent above the escape range"
    code = torch.where(ok, off, torch.zeros_like(off))
    def lanes(t):   # [N, K] -> (h, S, KB, 32 lanes, 4 st, 4 j)
        t5 = t.view(S, 16, KB, 4, 16)
        return torch.stack([t5[:, 0:8], t5[:, 8:16]]).permute(0, 1, 3, 2, 4, 5).reshape(2, S, KB, 32, 4, 4).long()
    C, Sg = lanes(code), lanes(sign)
    j = torch.arange(4, device=w.device)
    def word(st, extra):
        v = (C[0, :, :, :, st] << (8 * j)) | (Sg[0, :, :, :, st] << (8 * j + 7)) | (C[1, :, :, :, st] << (8 * j + 3)) \
            | (Sg[1, :, :, :, st] << ((8 * j + 10) % 32)) | extra
        return v.sum(-1)   # disjoint bits: sum == or
    cA0 = word(0, C[0, :, :, :, 3] << (8 * j + 5))
    cA1 = word(1, C[1, :, :, :, 3] << (8 * j + 5))
    cB = word(2, (Sg[0, :, :, :, 3] << (8 * j + 5)) | (Sg[1, :, :, :, 3] << (8 * j + 6)))
    def bytes_le(v):   # [..., 32] int64 words -> [..., 32, 4] bytes
        return torch.stack([(v >> (8 * i)) & 0xFF for i in range(4)], -1)
    lb5 = lb.view(S, 16, KB, 4, 16)
    p0 = lb5[:, 0:8].permute(0, 2, 1, 3, 4).reshape(S, KB, 512)
    p1 = lb5[:, 8:16].permute(0, 2, 1, 3, 4).reshape(S, KB, 512)
    pa = torch.stack([bytes_le(cA0), bytes_le(cA1)], 3).reshape(S, KB, 256)
    pb = bytes_le(cB).reshape(S, KB, 128)
    units = torch.cat([p0, p1, pa, pb], -1).to(torch.uint8).contiguous()
    idx = (~ok).nonzero()
    rows, cols = idx[:, 0].long(), idx[:, 1].long()
    return dict(units=units, base=b, rows=rows.cpu(), cols=cols.cpu(), e7=e7[rows, cols].long().cpu(), N=N, K=K, S=S, KB=KB, shift=shift)


def esc_rec(rows, cols, e7, b):
    """escape -> 16-bit record (lane | j << 5 | q << 7 | t << 10)."""
    r16, c64 = rows % 16, cols % 64
    h, g = r16 // 8, r16 % 8
    c4, b16 = c64 // 16, c64 % 16
    st, jj = b16 // 4, b16 % 4
    lane = g * 4 + c4
    q = 2 * st + h
    t = e7 - b + 59
    assert bool(((t >= 0) & (t <= 63)).all())
    return lane | (jj << 5) | (q << 7) | (t << 10)


def plan_rd11(S, KB, WK, CS, WR, rows, cols, e7, b):
    """per-warp record blocks for rd (warp ((sg CS + rank) WK + wk) WR + wr, units n = 0..KU-1): ([G, rs] uint8, rs)."""
    KU = KB // (CS * WK)
    assert KU * CS * WK == KB and KU <= 16 and S % WR == 0
    G = S * CS * WK
    strip, kb = rows // 16, cols // 64
    KBc = KB // CS
    rank, loc = kb // KBc, kb % KBc
    wk, n = loc // KU, loc % KU
    gw = ((strip // WR * CS + rank) * WK + wk) * WR + strip % WR
    rec = esc_rec(rows, cols, e7, b)
    key = gw * 16 + n
    order = torch.argsort(key, stable=True)
    key, rec, gw = key[order], rec[order], gw[order]
    counts = torch.bincount(key, minlength=G * 16).view(G, 16)
    assert int(counts.max()) <= 255
    tot = counts.sum(1)
    rs = (16 + 2 * int(tot.max()) + 15) // 16 * 16
    start = torch.zeros(G + 1, dtype=torch.long)
    start[1:] = torch.cumsum(tot, 0)
    pos = torch.arange(rec.numel()) - start[gw]
    blk = torch.zeros((G, rs // 2), dtype=torch.int32)
    blk[gw, 8 + pos] = rec.int()
    out = torch.zeros((G, rs), dtype=torch.uint8)
    out.view(G, rs // 2, 2)[:, :, 0] = (blk & 0xFF).to(torch.uint8)
    out.view(G, rs // 2, 2)[:, :, 1] = (blk >> 8).to(torch.uint8)
    out[:, :16] = counts.to(torch.uint8)
    return out, rs


def rd11_stream(units, S, KB, WK, CS, WR):
    KU = KB // (CS * WK)
    return units[:S].view(S // WR, WR, CS, WK, KU, 1408).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1408).contiguous()


def emulate(c11):
    """Python model of the kernel decode (bit ops + escape xor) -> bf16 [N, K]: checks the packing."""
    S, KB, b = c11["S"], c11["KB"], c11["base"]
    u = c11["units"].long().view(S, KB, 1408)
    def w32(t):  # [..., 4n bytes] -> [..., n] words
        t = t.view(*t.shape[:-1], -1, 4)
        return t[..., 0] | (t[..., 1] << 8) | (t[..., 2] << 16) | (t[..., 3] << 24)
    A = w32(u[:, :, 1024:1280]).view(S, KB, 32, 2)
    cA0, cA1, cB = A[..., 0], A[..., 1], w32(u[:, :, 1280:1408])
    M = 0xFFFFFFFF
    rotr = lambda x, k: ((x >> k) | (x << (32 - k))) & M
    rotl = lambda x, k: ((x << k) | (x >> (32 - k))) & M
    b4 = b * 0x01010101
    h = [(cA0 & 0x83838383) + b4, (rotr(cA0, 3) & 0x83838383) + b4, (cA1 & 0x83838383) + b4, (rotr(cA1, 3) & 0x83838383) + b4,
         (cB & 0x83838383) + b4, (rotr(cB, 3) & 0x83838383) + b4,
         ((rotr(cA0, 5) & 0x03030303) + b4) | (rotl(cB, 2) & 0x80808080), ((rotr(cA1, 5) & 0x03030303) + b4) | (rotl(cB, 1) & 0x80808080)]
    H = torch.stack(h, -1)                     # [S, KB, 32 lanes, 8 q]
    Hb = torch.stack([(H >> (8 * i)) & 0xFF for i in range(4)], -1)   # [S, KB, 32, 8 q, 4 j]
    # escapes
    rec = esc_rec(c11["rows"], c11["cols"], c11["e7"], b)
    lane, jj, q, t = rec & 31, (rec >> 5) & 3, (rec >> 7) & 7, rec >> 10
    sidx, kidx = c11["rows"] // 16, c11["cols"] // 64
    Hb = Hb.cpu()
    Hb[sidx, kidx, lane, q, jj] ^= (b ^ (b - 59 + t)) & 0x7F
    # [S, KB, lane, q = 2 st + h, j] -> rows / cols
    Hb = Hb.view(S, KB, 8, 4, 4, 2, 4)          # lane = g * 4 + c4; q = st * 2 + h
    hbN = Hb.permute(0, 5, 2, 1, 3, 4, 6).reshape(S * 16, KB * 64)   # (S, h, g, KB, c4, st, j)
    lbt = u[:, :, :1024].view(S, KB, 2, 8, 4, 16).permute(0, 2, 3, 1, 4, 5).reshape(S * 16, KB * 64).cpu()
    if c11.get("shift"):
        hbN = hbN - (lbt >> 7)
    v = (hbN << 8) | lbt
    return v.to(torch.int32).to(torch.int16).view(torch.bfloat16)


def compress11_full(w: torch.Tensor):
    """compress11 + the escapes' sign and low byte (for the deferred F11D records)."""
    c = compress11(w)
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    r, k = c["rows"].to(w.device), c["cols"].to(w.device)
    c["sign"] = ((u[r, k] >> 15) & 1).long().cpu()
    c["lb"] = (u[r, k] & 0xFF).long().cpu()
    return c


def plan_rd11d(S, KB, WK, CS, WR, c11):
    """F11D per-warp blocks: [8 count bytes (group g = rows g, g + 8 of the warp's strip)][8 pad][32-bit records grouped
    by g: h | k << 1 | t << 14 | sign << 20 | low << 21] (k within the warp's k range), rs bytes each (multiple of 16)."""
    rows, cols, e7, b = c11["rows"], c11["cols"], c11["e7"], c11["base"]
    KU = KB // (CS * WK)
    assert KU * CS * WK == KB and S % WR == 0
    G = S * CS * WK
    strip, kb = rows // 16, cols // 64
    KBc = KB // CS
    rank, loc = kb // KBc, kb % KBc
    wk = loc // KU
    gw = ((strip // WR * CS + rank) * WK + wk) * WR + strip % WR
    r16 = rows % 16
    g, h = r16 % 8, r16 // 8
    k = cols - (rank * KBc + wk * KU) * 64
    assert int(k.max()) < 8192
    rec = h | (k << 1) | (e7 << 14) | (c11["sign"] << 21) | (c11["lb"] << 22)
    key = gw * 8 + g
    order = torch.argsort(key, stable=True)
    key, rec, gw = key[order], rec[order], gw[order]
    counts = torch.bincount(key, minlength=G * 8).view(G, 8)
    assert int(counts.max()) <= 255, "F11D: more than 255 escapes in a row pair of a warp"
    tot = counts.sum(1)
    rs = (16 + 4 * int(tot.max()) + 15) // 16 * 16
    start = torch.zeros(G + 1, dtype=torch.long)
    start[1:] = torch.cumsum(tot, 0)
    pos = torch.arange(rec.numel()) - start[gw]
    blk = torch.zeros((G, rs // 4), dtype=torch.int64)
    blk[gw, 4 + pos] = rec
    blk = torch.where(blk >= 2**31, blk - 2**32, blk).to(torch.int32)
    out = blk.view(torch.uint8).view(G, rs).clone()
    out[:, :8] = counts.to(torch.uint8)
    return out, rs


def rd11_stream_rec(units, S, KB, WK, CS, WR, blk):
    """F11R stream: step 0 = [G][1408 + rs] (unit 0, then the warp's record block), then [KU - 1][G][1408]."""
    u = rd11_stream(units, S, KB, WK, CS, WR)
    G = u.shape[1]
    first = torch.cat([u[0], blk.to(u.device)], 1).flatten()
    return torch.cat([first, u[1:].flatten()])


def eh_units(sub, comp):
    """12-bit EH units: [S, KB, 1552] = the d9 unit + a 16-byte escape header (u16 count, then <= 7 u16 records
    lane | elem << 5 | d << 10, e7 = base + 8 - d)."""
    S, KB, b = comp["S"], comp["KB"], comp["base"]
    rows, cols, hb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu()
    lane, elem = sub.perm_lane_elem(rows, cols)
    d = b + 8 - (hb & 0x7F)
    assert bool(((d >= 0) & (d <= 63)).all()), "EH: escape exponent out of range"
    rec = lane | (elem << 5) | (d << 10)
    uid = (rows // 16) * KB + cols // 64
    order = torch.argsort(uid, stable=True)
    uid, rec = uid[order], rec[order]
    cnt = torch.bincount(uid, minlength=S * KB)
    assert int(cnt.max()) <= 7, f"EH: {int(cnt.max())} escapes in a unit"
    start = torch.zeros(S * KB + 1, dtype=torch.long)
    start[1:] = torch.cumsum(cnt, 0)
    pos = torch.arange(rec.numel()) - start[uid]
    hdr = torch.zeros((S * KB, 8), dtype=torch.int32)
    hdr[:, 0] = cnt.int()
    hdr[uid, 1 + pos] = rec.int()
    h8 = torch.stack([hdr & 0xFF, (hdr >> 8) & 0xFF], -1).to(torch.uint8).view(S, KB, 16)
    return torch.cat([comp["units"].cpu().view(S, KB, 1536), h8], -1).contiguous()


def fx_stream(comp, ust, S, KB, WK, CS, WR):
    """FX stream from the rd 12-bit stream ust [KU][G][1536]: step 0 = [G][1536 + hs] (unit 0, then the warp's escape
    header: u32 count, u32 records row | k << 4 | hb << 14 | low << 22, k within the warp's k range), then
    [KU - 1][G][1536]. Returns (flat uint8 buffer, hs)."""
    rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
    KU = KB // (CS * WK)
    G = S * CS * WK
    keep = rows < S * 16
    rows, cols, hb, lb = rows[keep], cols[keep], hb[keep], lb[keep]
    strip, kb = rows // 16, cols // 64
    KBc = KB // CS
    rank, loc = kb // KBc, kb % KBc
    wk = loc // KU
    gw = ((strip // WR * CS + rank) * WK + wk) * WR + strip % WR
    k = cols - (rank * KBc + wk * KU) * 64
    assert k.numel() == 0 or int(k.max()) < 1024
    rec = (rows % 16) | (k << 4) | (hb << 14) | (lb << 22)
    order = torch.argsort(gw, stable=True)
    gw, rec = gw[order], rec[order]
    cnt = torch.bincount(gw, minlength=G)
    C = int(cnt.max()) if cnt.numel() else 0
    assert C <= 31, f"FX: {C} escapes in a warp"
    hs = (4 + 4 * max(C, 1) + 15) // 16 * 16
    start = torch.zeros(G + 1, dtype=torch.long)
    start[1:] = torch.cumsum(cnt, 0)
    pos = torch.arange(rec.numel()) - start[gw]
    hdr = torch.zeros((G, hs // 4), dtype=torch.int64)
    hdr[:, 0] = cnt
    hdr[gw, 1 + pos] = rec
    hdr = torch.where(hdr >= 2**31, hdr - 2**32, hdr).to(torch.int32).view(torch.uint8).view(G, hs)
    first = torch.cat([ust[0].cpu(), hdr], 1).flatten()
    return torch.cat([first, ust[1:].cpu().flatten()]).contiguous(), hs


def plan_rd_ve(S, KB, WK, CS, rows, cols, hb, lb, WR=1, ESR=16):
    """VE escape records for rd (code bit 23): per (CTA, warp) as plan_rd, record = row % 16 | k << 4 | hb << 14 |
    low << 22 with k within the warp's k range; [G * NW, ESR] int32, -1 sentinels."""
    keep = rows < S * 16
    rows, cols, hb, lb = rows[keep], cols[keep], hb[keep], lb[keep]
    strip, kb = rows // 16, cols // 64
    kb0s = torch.tensor([(r * KB) // CS for r in range(CS + 1)])
    rank = torch.bucketize(kb, kb0s[1:], right=True)
    kb0 = kb0s[rank]
    KBc = kb0s[rank + 1] - kb0
    loc = kb - kb0
    w = torch.zeros_like(loc)
    for q in range(1, WK):
        w += (loc >= (q * KBc) // WK).long()
    n = loc - (w * KBc) // WK
    G, NW = (S // WR) * CS, WK * WR
    gid = ((strip // WR) * CS + rank) * NW + w * WR + strip % WR
    kloc = n * 64 + cols % 64
    assert kloc.numel() == 0 or int(kloc.max()) < 1024
    rec = (rows % 16) | (kloc << 4) | (hb.long() << 14) | (lb.long() << 22)
    order = torch.argsort(gid, stable=True)
    gid, rec = gid[order], rec[order]
    cnt = torch.bincount(gid, minlength=G * NW)
    assert cnt.numel() == G * NW and int(cnt.max()) <= ESR, f"VE: {int(cnt.max())} escapes in a warp"
    start = torch.zeros(G * NW + 1, dtype=torch.long)
    start[1:] = torch.cumsum(cnt, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.full((G * NW, ESR), -1, dtype=torch.int64)
    tab[gid, pos] = rec
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()
