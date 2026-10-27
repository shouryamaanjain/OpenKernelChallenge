# Host side of src/sab.cu: 12-bit units in stream order for the swap-AB layout + per-warp escape records.
import torch


def _d9(units):
    """d9 code layout (as sub_v82._d9): in code byte j of a 32-bit word, offset(plane 0) bits 0-2, sign(plane 1 of
    byte j - 1) bit 3, offset(plane 1) bits 4-6, sign(plane 0) bit 7."""
    u = units.clone()
    shp = u.shape
    v = u.view(-1, 1536)
    c = v[:, 1024:].contiguous().view(-1, 4).to(torch.int32)
    e0, s0, e8, s8 = c & 7, (c >> 3) & 1, (c >> 4) & 7, (c >> 7) & 1
    n_ = e0 | (torch.roll(s8, shifts=1, dims=1) << 3) | (e8 << 4) | (s0 << 7)
    v[:, 1024:] = n_.to(torch.uint8).view(-1, 512)
    return u.view(shp)


def sab_chunks(K, WK, S, uneven):
    """32-k groups of every (rank, ks): c0 [S, WK], kg [S, WK] (first group, count), and per group cq: rank, ks, q."""
    Q = K // 32
    c0 = torch.zeros(S, WK, dtype=torch.long)
    kg = torch.zeros(S, WK, dtype=torch.long)
    for r in range(S):
        if uneven:
            a, b = (r * Q) // S, ((r + 1) * Q) // S
            for k_ in range(WK):
                c0[r, k_] = a + (k_ * (b - a)) // WK
                kg[r, k_] = a + ((k_ + 1) * (b - a)) // WK - c0[r, k_]
        else:
            for k_ in range(WK):
                c0[r, k_] = r * (Q // S) + k_ * (Q // (S * WK))
                kg[r, k_] = Q // (S * WK)
    rank_of = torch.zeros(Q, dtype=torch.long)
    ks_of = torch.zeros(Q, dtype=torch.long)
    q_of = torch.zeros(Q, dtype=torch.long)
    for r in range(S):
        for k_ in range(WK):
            a, n_ = int(c0[r, k_]), int(kg[r, k_])
            rank_of[a:a + n_] = r
            ks_of[a:a + n_] = k_
            q_of[a:a + n_] = torch.arange(n_)
    return c0, kg, rank_of, ks_of, q_of


def sab_geom(N, K, R, WK, RG, S, uneven=False):
    rows_cta = RG * 8 * R
    assert N % rows_cta == 0 and K % 32 == 0 and (uneven or K % (S * WK * 32) == 0), (N, K, R, WK, RG, S)
    NW = RG * WK
    Q = K // 32
    KG = ((Q + S - 1) // S + WK - 1) // WK if uneven else K // (S * WK * 32)
    return dict(rows_cta=rows_cta, NW=NW, KG=KG, KU=KG * (R // 4), kgmin=(Q // S) // WK if uneven else KG,
                ncta=(N // rows_cta) * S, G=(N // rows_cta) * S * NW)


def sab_pack(w, R, WK, RG, S, ESR=32, desc=False, xrot=False, uneven=False, ein=False):
    """w [N, K] bf16 (cuda) -> dict(units uint8 [KU * G, 1536] (stream order), base, esc int32 [G, ESR] (desc:
    [G, ESR, 2]), nesc_max)."""
    N, K = w.shape
    gm = sab_geom(N, K, R, WK, RG, S, uneven)
    NW, KU, G, rows_cta = gm["NW"], gm["KU"], gm["G"], gm["rows_cta"]
    assert not (xrot and uneven)
    dev = w.device
    c0t, kgt, rank_of, ks_of, q_of = sab_chunks(K, WK, S, uneven)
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
    # byte grid [KU, G, plane 2, lane 32, word 4, byte 4] -> (row, k)
    n = torch.arange(KU, device=dev).view(KU, 1, 1, 1, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1, 1, 1, 1)
    p = torch.arange(2, device=dev).view(1, 1, 2, 1, 1, 1)
    lane = torch.arange(32, device=dev).view(1, 1, 1, 32, 1, 1)
    wd = torch.arange(4, device=dev).view(1, 1, 1, 1, 4, 1)
    j = torch.arange(4, device=dev).view(1, 1, 1, 1, 1, 4)
    cta, warp = gw // NW, gw % NW
    ks, rg = warp // RG, warp % RG
    rb, rank = cta // S, cta % S
    row0 = rb * rows_cta + rg * 8 * R
    c0g = c0t.to(dev)[rank, ks]                      # first 32-k group of the warp
    kgg = kgt.to(dev)[rank, ks]                      # its group count
    g, c = lane // 4, lane % 4
    KG = gm["KG"]
    if R == 4:
        strip, s, q = wd, p, n
    else:
        strip, s, q = wd + 4 * p, n % 2, n // 2
    if xrot:   # step (n // UPG) of the warp works on k group (step + rb) % KG
        q = (q + rb) % KG
    row = row0 + 8 * strip + g
    k = 32 * (c0g + torch.minimum(q, kgg - 1)) + 8 * c + 4 * s + j   # (uneven: steps past kg are never loaded)
    flat = (row * K + k).expand(KU, G, 2, 32, 4, 4).reshape(-1)
    LB = lb.flatten()[flat].view(KU, G, 2, 512)
    CD = code.flatten()[flat].view(KU, G, 2, 512)
    del flat
    cpl = (CD[:, :, 0] | (CD[:, :, 1] << 4)).view(KU, G, 1, 512)
    units = torch.cat([LB, cpl], dim=2).to(torch.uint8).view(KU * G, 1536)
    units = _d9(units).contiguous()
    # escapes -> (warp gw, unit n, lane, element e); element e = 2 (4 wd + p + 2 (j >> 1)) + (j & 1)
    idx = (~ok).nonzero()
    rows_e, cols_e = idx[:, 0].long(), idx[:, 1].long()
    ehb = hb[rows_e, cols_e].long()
    elb = lb[rows_e, cols_e].long()
    rbE, rr = rows_e // rows_cta, rows_e % rows_cta
    rgE, stE, gE = rr // (8 * R), (rr % (8 * R)) // 8, rr % 8
    cq = cols_e // 32
    rankE, ksE, qE, wi = rank_of.to(dev)[cq], ks_of.to(dev)[cq], q_of.to(dev)[cq], cols_e % 32
    cE, sE, jE = wi // 8, (wi % 8) // 4, wi % 4
    if xrot:   # k group -> step
        qE = (qE - rbE) % KG
    if R == 4:
        wdE, pE, nE = stE, sE, qE
    else:
        wdE, pE, nE = stE % 4, stE // 4, 2 * qE + sE
    laneE = 4 * gE + cE
    eE = 2 * (4 * wdE + pE + 2 * (jE >> 1)) + (jE & 1)
    gwE = (rbE * S + rankE) * NW + ksE * RG + rgE
    assert nE.numel() == 0 or int(nE.max()) < 255
    if desc:   # group q | strip << 8 | row in strip << 11 | k offset in the group << 14; hb | lb << 8
        rec = qE | (stE << 8) | (gE << 11) | (wi << 14)
        rec1 = ehb | (elb << 8)
        order = torch.argsort(gwE * 4096 + qE)
        rec1 = rec1[order].cpu()
    else:
        rec = nE | (laneE << 8) | (eE << 13) | (ehb << 18)
        order = torch.argsort(gwE * 4096 + nE)
    rec, gwE = rec[order].cpu(), gwE[order].cpu()
    counts = torch.bincount(gwE, minlength=G)
    nmax = int(counts.max()) if counts.numel() else 0
    assert nmax <= ESR, f"sab: too many escapes for one warp: {nmax} > {ESR}"
    start = torch.zeros(G + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[gwE]
    if desc:
        tab = torch.zeros((G, ESR, 2), dtype=torch.int64)
        tab[:, :, 0] = 0xFFFFFFFF
        tab[gwE, pos, 0] = rec
        tab[gwE, pos, 1] = rec1
    else:
        tab = torch.full((G, ESR), 0xFFFFFFFF, dtype=torch.int64)
        tab[gwE, pos] = rec
    esc = torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous().to(dev)
    if ein:   # step 0 = [G][UPG 1536 + records], steps >= 1 = [G][UPG][1536]
        assert ESR == 32
        UPG = R // 4
        KG = gm["KG"]
        U = units.view(KG, UPG, G, 1536).permute(0, 2, 1, 3).reshape(KG, G, UPG * 1536)
        RBy = esc.view(G, -1).view(torch.uint8)
        blk0 = torch.cat([U[0], RBy], dim=1).reshape(-1)
        units = torch.cat([blk0, U[1:].reshape(-1)]).contiguous()
        esc = esc[:1].contiguous()   # unused by the kernel
    return dict(units=units, base=base, esc=esc, nesc_max=nmax, nesc=int(rec.numel()), **gm)


def sab_pack_dyn(w, R, WK, RG, S):
    """kdyn units: stream [Q][CTAs][RG][UPG][1552]: the 1536 B unit (same byte layout as sab) + a 16 B escape header
    (count, then up to 5 records lane | elem << 5 | hb << 10, 3 bytes each). Q = K / (32 S) k groups per row group."""
    N, K = w.shape
    rows_cta = RG * 8 * R
    assert N % rows_cta == 0 and K % 32 == 0
    UPG = R // 4
    Qt = K // 32
    c0r = torch.tensor([(r * Qt) // S for r in range(S + 1)])
    Q = int((c0r[1:] - c0r[:-1]).max())
    NCTA = (N // rows_cta) * S
    dev = w.device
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
    # grid [Q, NCTA, RG, UPG, plane 2, lane 32, word 4, byte 4]
    j = torch.arange(Q, device=dev).view(Q, 1, 1, 1, 1, 1, 1, 1)
    cta = torch.arange(NCTA, device=dev).view(1, NCTA, 1, 1, 1, 1, 1, 1)
    rg = torch.arange(RG, device=dev).view(1, 1, RG, 1, 1, 1, 1, 1)
    uu = torch.arange(UPG, device=dev).view(1, 1, 1, UPG, 1, 1, 1, 1)
    p = torch.arange(2, device=dev).view(1, 1, 1, 1, 2, 1, 1, 1)
    lane = torch.arange(32, device=dev).view(1, 1, 1, 1, 1, 32, 1, 1)
    wd = torch.arange(4, device=dev).view(1, 1, 1, 1, 1, 1, 4, 1)
    jb = torch.arange(4, device=dev).view(1, 1, 1, 1, 1, 1, 1, 4)
    rb, rank = cta // S, cta % S
    g, c = lane // 4, lane % 4
    if R == 4:
        strip, s = wd, p
    else:
        strip, s = wd + 4 * p, uu
    row = rb * rows_cta + rg * 8 * R + 8 * strip + g
    c0g = c0r.to(dev)[rank]
    nrg = (c0r[1:] - c0r[:-1]).to(dev)[rank]
    k = 32 * (c0g + torch.minimum(j, nrg - 1)) + 8 * c + 4 * s + jb   # (groups past a rank's share: never loaded)
    shp = (Q, NCTA, RG, UPG, 2, 32, 4, 4)
    flat = (row * K + k).expand(*shp).reshape(-1)
    LB = lb.flatten()[flat].view(Q * NCTA * RG * UPG, 2, 512)
    CD = code.flatten()[flat].view(Q * NCTA * RG * UPG, 2, 512)
    del flat
    cpl = (CD[:, 0] | (CD[:, 1] << 4)).view(-1, 1, 512)
    units = _d9(torch.cat([LB, cpl], dim=1).to(torch.uint8).view(-1, 1536))
    NU = units.shape[0]
    # escapes -> unit id, lane, element
    idx = (~ok).nonzero()
    rows_e, cols_e = idx[:, 0].long(), idx[:, 1].long()
    ehb = hb[rows_e, cols_e].long()
    rbE, rr = rows_e // rows_cta, rows_e % rows_cta
    rgE, stE, gE = rr // (8 * R), (rr % (8 * R)) // 8, rr % 8
    cq = cols_e // 32
    rankE = torch.bucketize(cq, c0r[1:].to(dev), right=True)
    jE, wi = cq - c0r.to(dev)[rankE], cols_e % 32
    cE, sE, jbE = wi // 8, (wi % 8) // 4, wi % 4
    if R == 4:
        wdE, pE, uE = stE, sE, torch.zeros_like(sE)
    else:
        wdE, pE, uE = stE % 4, stE // 4, sE
    ctaE = rbE * S + rankE
    unitE = ((jE * NCTA + ctaE) * RG + rgE) * UPG + uE
    laneE = 4 * gE + cE
    eE = 2 * (4 * wdE + pE + 2 * (jbE >> 1)) + (jbE & 1)
    rec = laneE | (eE << 5) | (ehb << 10)
    order = torch.argsort(unitE)
    unitE, rec = unitE[order].cpu(), rec[order].cpu()
    counts = torch.bincount(unitE, minlength=NU)
    nmax = int(counts.max()) if counts.numel() else 0
    assert nmax <= 5, f"sab dyn: {nmax} escapes in one unit (header holds 5)"
    start = torch.zeros(NU + 1, dtype=torch.long)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[unitE]
    hdr = torch.zeros(NU, 16, dtype=torch.uint8)
    hdr[:, 0] = counts.to(torch.uint8)
    for b_ in range(3):
        hdr[unitE, 1 + 3 * pos + b_] = ((rec >> (8 * b_)) & 0xFF).to(torch.uint8)
    blk = torch.cat([units.cpu(), hdr], dim=1).contiguous().to(dev)   # [NU][1552], NU in stream order
    return dict(units=blk.view(-1), base=base, esc=torch.zeros(1, dtype=torch.int32, device=dev), nesc=int(rec.numel()),
                nesc_max=nmax, ncta=NCTA, NW=RG * WK, KG=Q, Q=Q)
