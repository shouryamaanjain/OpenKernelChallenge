import torch

def _d9(units):
    """d9 code layout (all kernels build with -DD9_LAYOUT): in code byte j of a 32-bit word, offset(row g) bits 0-2,
    sign(row g + 8 of byte j - 1) bit 3, offset(row g + 8) bits 4-6, sign(row g) bit 7 (see HG2 in the kernels)."""
    u = units.clone()
    shp = u.shape
    v = u.view(-1, 1536)
    c = v[:, 1024:].contiguous().view(-1, 4).to(torch.int32)
    e0, s0, e8, s8 = c & 7, (c >> 3) & 1, (c >> 4) & 7, (c >> 7) & 1
    n_ = e0 | (torch.roll(s8, shifts=1, dims=1) << 3) | (e8 << 4) | (s0 << 7)
    v[:, 1024:] = n_.to(torch.uint8).view(-1, 512)
    return u.view(shp)


# host side of src/r8.cu: 8-row-strip units (two k-blocks per unit) and per-warp escape records



def compress_bf16(w: torch.Tensor):
    """w [N, K] bf16 -> units uint8 [S, KB, 1536] (perm layout), base, escapes (rows, cols, high byte, low byte)."""
    N, K = w.shape
    assert N % 16 == 0 and K % 64 == 0
    S, KB = N // 16, K // 64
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
    lb5 = lb.view(S, 16, KB, 4, 16)
    c5 = code.view(S, 16, KB, 4, 16)
    p0 = lb5[:, 0:8].permute(0, 2, 1, 3, 4)
    p1 = lb5[:, 8:16].permute(0, 2, 1, 3, 4)
    p2 = (c5[:, 0:8] | (c5[:, 8:16] << 4)).permute(0, 2, 1, 3, 4)
    units = torch.stack([p0, p1, p2], dim=2).contiguous().to(torch.uint8).view(S, KB, 1536)
    idx = (~ok).nonzero()
    rows, cols = idx[:, 0].long(), idx[:, 1].long()
    ehb = hb[rows, cols].long()
    elb = lb[rows, cols].long()
    dec = decode_units(units, base, N, K).view(torch.int16).to(torch.int32) & 0xFFFF
    dec[rows, cols] = (ehb.to(torch.int32) << 8) | lb[rows, cols]
    assert torch.equal(dec, u), "compression is not lossless"
    return dict(units=_d9(units), base=base, rows=rows, cols=cols, hb=ehb, lb=elb, N=N, K=K, S=S, KB=KB)



def decode_units(units, base, N, K):
    S, KB = N // 16, K // 64
    t = units.view(S, KB, 3, 8, 4, 16).to(torch.int32)
    lbg, lbg8, cw = t[:, :, 0], t[:, :, 1], t[:, :, 2]
    cg, cg8 = cw & 15, cw >> 4

    def hb(code):
        return ((code >> 3) << 7) | ((code & 7) + base)

    vg = (hb(cg) << 8) | lbg
    vg8 = (hb(cg8) << 8) | lbg8
    v = torch.stack([vg, vg8], dim=2)
    v = v.permute(0, 2, 3, 1, 4, 5).reshape(N, K)
    return v.to(torch.int16).view(torch.bfloat16)





def mq_pack(units, N, KB, NRG, Q, ILV):
    """units [N/16, KB, 1536] -> mq stream: slot = Q k-blocks x NRG row groups x 2 strips (ILV: [NSL][G][...])."""
    G, NSL = N // (NRG * 32), KB // Q
    u = units.view(G, NRG, 2, NSL, Q, 1536)
    u = u.permute(3, 0, 4, 1, 2, 5) if ILV else u.permute(0, 3, 4, 1, 2, 5)
    return u.contiguous().view(-1)


def mq_records(c, NRG, P, MAXR=32):
    """Escape records per consumer warp (cta, g, ph), one per lane slot, sorted by iteration; 0xFFFFFFFF pads.
    rec = it << 24 | strip << 23 | lane << 18 | st << 16 | q << 14 | half << 13 | high byte.
    Returns int32 [G * NRG * P, MAXR] or None when a warp has more than MAXR escapes."""
    N, K = c["N"], c["K"]
    R = NRG * 32
    G = N // R
    rows, cols, hb = c["rows"].long(), c["cols"].long(), c["hb"].long()
    cta, rin = rows // R, rows % R
    g, r, row16 = rin // 32, (rin % 32) // 16, rin % 16
    g8, hi = row16 & 7, row16 >> 3
    kb, kk = cols // 64, cols % 64
    ph, it = kb % P, kb // P
    t, b = kk // 16, kk % 16
    st, bb = b // 4, b % 4
    q = hi + 2 * (bb >> 1)
    half = bb & 1
    lane = g8 * 4 + t
    assert int(it.max()) < 255 if len(it) else True
    rec = (it << 24) | (r << 23) | (lane << 18) | (st << 16) | (q << 14) | (half << 13) | (hb & 0xFF)
    wid = (cta * NRG + g) * P + ph
    out = torch.full((G * NRG * P, MAXR), -1, dtype=torch.int64)
    order = torch.argsort(wid * (1 << 32) + rec)
    wid_s, rec_s = wid[order], rec[order]
    cnt = torch.bincount(wid_s, minlength=G * NRG * P)
    if len(cnt) and int(cnt.max()) > MAXR:
        return None
    start = torch.cumsum(cnt, 0) - cnt
    pos = torch.arange(len(wid_s)) - start[wid_s]
    out[wid_s, pos] = rec_s
    out = torch.where(out < 0, torch.full_like(out, 0xFFFFFFFF), out)
    return (((out & 0xFFFFFFFF) + 2 ** 31) % 2 ** 32 - 2 ** 31).to(torch.int32)


def mq_escapes(c, NRG, S=1, Q=1):
    """Per-CTA escape list for the mq side warp: int32 [G S, MAXE, 2] = (row_local << 16 | k, delta FP32 bits),
    delta = true - decoded (decoded high byte = sign | base, the code of an escape), and counts [G S].
    CTA = row block * S + K rank (rank r: k-blocks [Q (r NSQ / S), Q ((r + 1) NSQ / S)), NSQ = KB / Q)."""
    N, K, base = c["N"], c["K"], c["base"]
    R = NRG * 32
    G = N // R
    KB = K // 64
    NSQ = KB // Q
    rows, cols = c["rows"].long(), c["cols"].long()
    hb, lb = c["hb"].long(), c["lb"].long()
    kbb = torch.tensor([Q * ((r * NSQ) // S) for r in range(S + 1)])
    rank = torch.bucketize(cols // 64, kbb[1:], right=True)
    cta, rl = (rows // R) * S + rank, rows % R
    G = G * S
    true16 = (hb << 8) | lb
    dec16 = ((((hb >> 7) & 1) << 7) | base) << 8 | lb
    tv = true16.to(torch.int32).to(torch.int16).view(torch.bfloat16).float()
    dv = dec16.to(torch.int32).to(torch.int16).view(torch.bfloat16).float()
    delta = (tv - dv)
    cnt = torch.bincount(cta, minlength=G)
    MAXE = max(8, int(cnt.max()) if len(cnt) else 8)
    MAXE = (MAXE + 7) // 8 * 8
    out = torch.zeros(G, MAXE, 2, dtype=torch.int32)
    order = torch.argsort(cta * (1 << 40) + cols * (1 << 16) + rl)   # by k within a CTA (the side warp walks the ring)
    cta_s = cta[order]
    start = torch.cumsum(cnt, 0) - cnt
    pos = torch.arange(len(cta_s)) - start[cta_s]
    out[cta_s, pos, 0] = ((rl[order] << 16) | cols[order]).to(torch.int32)
    out[cta_s, pos, 1] = delta[order].view(torch.int32)
    return out, cnt.to(torch.int32)


def mq_records8(N, K, base, rows, cols, hb, NRG, P, S=1, Q=1, MAXR=32):
    """mq v8 escape records per consumer warp: int32 [G S, NRG P, MAXR] (0xFFFFFFFF pads), sorted by iteration;
    rec = it << 24 | idx << 16 | half << 13 | lane << 8 | high byte, idx = (st * 2 + strip) * 4 + reg.
    Returns None when a warp has more than MAXR escapes."""
    R = NRG * 32
    KB = K // 64
    NSQ = KB // Q
    G = N // R
    rows, cols, hb = rows.long(), cols.long(), hb.long()
    kbb = torch.tensor([Q * ((r * NSQ) // S) for r in range(S + 1)])
    kb = cols // 64
    rank = torch.bucketize(kb, kbb[1:], right=True)
    kbl = kb - kbb[rank]
    ph, it = kbl % P, kbl // P
    rin = rows % R
    g, r, row16 = rin // 32, (rin % 32) // 16, rin % 16
    g8, hi = row16 & 7, row16 >> 3
    kk = cols % 64
    t, b = kk // 16, kk % 16
    st, bb = b // 4, b % 4
    q = hi + 2 * (bb >> 1)
    half = bb & 1
    lane = g8 * 4 + t
    idx = (st * 2 + r) * 4 + q
    rec = (it << 24) | (idx << 16) | (half << 13) | (lane << 8) | (hb & 0xFF)
    wid = ((rows // R) * S + rank) * (NRG * P) + g * P + ph
    NW = G * S * NRG * P
    out = torch.full((NW, MAXR), 0xFFFFFFFF, dtype=torch.int64)
    if len(wid):
        order = torch.argsort(wid * (1 << 32) + rec)
        wid_s, rec_s = wid[order], rec[order]
        cnt = torch.bincount(wid_s, minlength=NW)
        if int(cnt.max()) > MAXR:
            return None
        start = torch.cumsum(cnt, 0) - cnt
        pos = torch.arange(len(wid_s)) - start[wid_s]
        out[wid_s, pos] = rec_s
    return (((out & 0xFFFFFFFF) + 2 ** 31) % 2 ** 32 - 2 ** 31).to(torch.int32)


# ---- mq18: 18-row CTAs for qkv (N = 2304 = 128 x 18): strip (16 rows) + mini (2 rows) per CTA ----
def mq18_perm(N):
    """row order of the compressed matrix W': [128 CTA strips x 16 rows][16 virtual strips x 16 rows] where virtual strip
    v holds the mini rows of CTAs 8v .. 8v + 7: CTA c (g = c % 8) -> virtual rows g (row 18c + 16) and g + 8 (18c + 17)."""
    G = N // 18
    assert G * 18 == N and G % 8 == 0
    perm = []
    for c in range(G):
        perm += list(range(18 * c, 18 * c + 16))
    for v in range(G // 8):
        vr = [0] * 16
        for g in range(8):
            c = 8 * v + g
            vr[g] = 18 * c + 16
            vr[g + 8] = 18 * c + 17
        perm += vr
    return torch.tensor(perm)


def mq18_pack(units, N, KB, Q, ILV):
    """units of W' [N / 16, KB, 1536] -> stream [slot][CTA][Q][1536 strip + 192 mini] (ILV) or [CTA][slot][Q][1728]."""
    G = N // 18
    NSL = KB // Q
    strips = units[:G]                                    # [G, KB, 1536]
    vs = units[G:].view(G // 8, KB, 3, 8, 64)             # [v, KB, plane, g, 4 lanes x 16 B]
    mini = vs.permute(0, 3, 1, 2, 4).reshape(G, KB, 192)  # CTA c = 8 v + g: its g's 4 lanes of each plane
    blk = torch.cat([strips, mini], dim=2).view(G, NSL, Q, 1728)
    blk = blk.permute(1, 0, 2, 3) if ILV else blk
    return blk.contiguous().view(-1)


def mq18_records(N, K, base, rows_p, cols, hb, P, MAXR=32):
    """escape records of W' (rows_p = row indices in W') per consumer warp (CTA, ph) like mq_records8 with strip index
    r = 0 (strip) / 1 (mini; virtual row g8 = 0, hi = 0 / 1)."""
    G = N // 18
    rows_p, cols, hb = rows_p.long(), cols.long(), hb.long()
    is_mini = rows_p >= 16 * G
    cta_s = rows_p // 16
    vrow = rows_p - 16 * G
    cta_m = (vrow // 16) * 8 + (vrow % 16) % 8
    cta = torch.where(is_mini, cta_m, cta_s)
    row16 = torch.where(is_mini, ((vrow % 16) >= 8).long() * 8, rows_p % 16)   # mini rows -> virtual rows 0 / 8
    r = is_mini.long()
    g8, hi = row16 & 7, row16 >> 3
    kb = cols // 64
    ph, it = kb % P, kb // P
    kk = cols % 64
    t, b = kk // 16, kk % 16
    st, bb = b // 4, b % 4
    q = hi + 2 * (bb >> 1)
    half = bb & 1
    lane = g8 * 4 + t
    idx = (st * 2 + r) * 4 + q
    rec = (it << 24) | (idx << 16) | (half << 13) | (lane << 8) | (hb & 0xFF)
    wid = cta * P + ph
    NW = G * P
    out = torch.full((NW, MAXR), 0xFFFFFFFF, dtype=torch.int64)
    if len(wid):
        order = torch.argsort(wid * (1 << 32) + rec)
        wid_s, rec_s = wid[order], rec[order]
        cnt = torch.bincount(wid_s, minlength=NW)
        if int(cnt.max()) > MAXR:
            return None
        start = torch.cumsum(cnt, 0) - cnt
        pos = torch.arange(len(wid_s)) - start[wid_s]
        out[wid_s, pos] = rec_s
    return (((out & 0xFFFFFFFF) + 2 ** 31) % 2 ** 32 - 2 ** 31).to(torch.int32)


# ---- mqx: RS-wgmma m=128 kernel (128-row CTAs, 4 consumer WGs = 2 row halves x 2 K phases, S-rank cluster K split) ----
def mqx_kperm(K):
    """column permutation (within each 64-k block) that makes the d9 unit of lane (g8, t), code word st, byte b hold
    natural k = 16 st + 8 (b >> 1) + 2 t + (b & 1) (the wgmma A fragment order): Wp[:, i] = W[:, perm[i]]."""
    perm = torch.empty(K, dtype=torch.long)
    for kb in range(K // 64):
        for t in range(4):
            for st in range(4):
                for b in range(4):
                    perm[kb * 64 + 16 * t + 4 * st + b] = kb * 64 + 16 * st + 8 * (b >> 1) + 2 * t + (b & 1)
    return perm


def mqx_prepare(W, S, MAXR=32):
    """W [N, K] bf16 (N % 128 == 0) -> dict(w=stream [tile][kb][8 strips][1536] uint8, base, rec=int32 [tiles S, 16, MAXR])
    or None when a consumer warp would need more than MAXR escape records."""
    N, K = W.shape
    KB = K // 64
    perm = mqx_kperm(K)
    c = compress_bf16(W[:, perm.to(W.device)].contiguous().cpu())
    units = c["units"]                                   # [N / 16, KB, 1536] (d9 layout, natural-k after the permutation)
    T = N // 128
    stream = units.view(T, 8, KB, 1536).permute(0, 2, 1, 3).contiguous().view(-1)
    rows, cols, hb = c["rows"].long(), c["cols"].long(), c["hb"].long()
    kbb = torch.tensor([(r * KB) // S for r in range(S + 1)])
    kb = cols // 64
    rank = torch.bucketize(kb, kbb[1:], right=True)
    kbl = kb - kbb[rank]
    ph, it = kbl % 2, kbl // 2
    tile, rin = rows // 128, rows % 128
    strip, row16 = rin // 16, rin % 16
    h, w = strip // 4, strip % 4
    g8, hi = row16 & 7, row16 >> 3
    kk = cols % 64
    t, b = kk // 16, kk % 16
    st, bb = b // 4, b % 4
    q = hi + 2 * (bb >> 1)
    half = bb & 1
    lane = g8 * 4 + t
    idx = st * 4 + q
    rec = (it << 24) | (idx << 16) | (half << 13) | (lane << 8) | (hb & 0xFF)
    wid = (tile * S + rank) * 16 + (h * 2 + ph) * 4 + w
    NW = T * S * 16
    out = torch.full((NW, MAXR), 0xFFFFFFFF, dtype=torch.int64)
    if len(wid):
        order = torch.argsort(wid * (1 << 32) + rec)
        wid_s, rec_s = wid[order], rec[order]
        cnt = torch.bincount(wid_s, minlength=NW)
        if int(cnt.max()) > MAXR:
            return None
        start = torch.cumsum(cnt, 0) - cnt
        pos = torch.arange(len(wid_s)) - start[wid_s]
        out[wid_s, pos] = rec_s
    recs = (((out & 0xFFFFFFFF) + 2 ** 31) % 2 ** 32 - 2 ** 31).to(torch.int32)
    return dict(w=stream, base=c["base"], rec=recs, KB=KB, N=N, K=K)
