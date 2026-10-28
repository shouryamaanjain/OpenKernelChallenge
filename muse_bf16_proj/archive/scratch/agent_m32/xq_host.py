# host side of src/m32_body.cu (xq): W stream in chunk order + VE escape records.
import torch


def xq_pack(cn, w, NWG, CL, KQ, GW):
    """cn = compress_nat(w) (natural-k 12-bit units, d9 code layout). Returns dict(stream, esc, vek, G, NCH).
    stream: [NCH][G][GW * WB] uint8, chunk ch of CTA g = (rg, kp) = k-blocks kb0 + ch GW .. (padded, stream order);
    esc:    [G][NCT][32] int32, word 0 = staging base of the warp (records of lower warps of the CTA), words 1..31 the
            warp's VE records row % 16 | kloc << 4 | hb << 14 | lb << 22 (kloc = (j // KQ) 64 + k % 64, j = CTA-local
            k-block, j % KQ = the warp's phase), -1 = none;
    vek:    [G][128] int32: global column k of staging row r (XR 0 helper), -1 = none."""
    S, KB = cn['S'], cn['KB']
    NCW = 4 * NWG
    RG = S // NCW
    G = RG * CL
    NCT = NCW * KQ
    units = cn['units']
    dev = units.device
    un = units.view(RG, NCW, KB, 1536).permute(0, 2, 1, 3).contiguous()          # [RG, KB, NCW, 1536]
    WB = NCW * 1536
    WCH = GW * WB
    starts = [(r * KB) // CL for r in range(CL + 1)]
    NCH = max(-(-(starts[r + 1] - starts[r]) // GW) for r in range(CL))
    st = torch.zeros((NCH, G, WCH), dtype=torch.uint8, device=dev)
    for kp in range(CL):
        a0, a1 = starts[kp], starts[kp + 1]
        for ch in range(-(-(a1 - a0) // GW)):
            a = a0 + ch * GW
            b = min(a + GW, a1)
            st[ch, kp::CL, :(b - a) * WB] = un[:, a:b].reshape(RG, -1)
    rows, cols, hb = cn['rows'].long(), cn['cols'].long(), cn['hb'].long()
    u16 = w.contiguous().view(torch.int16)
    lb = (u16[rows.to(w.device), cols.to(w.device)].to(torch.int32) & 0xFF).long().cpu()
    rows, cols, hb = rows.cpu(), cols.cpu(), hb.cpu()
    strip = rows // 16
    rgi, wrow = strip // NCW, strip % NCW
    kb = cols // 64
    st_t = torch.tensor(starts, dtype=torch.int64)
    kpi = torch.searchsorted(st_t, kb, right=True) - 1
    j = kb - st_t[kpi]
    q = j % KQ
    kloc = (j // KQ) * 64 + cols % 64
    assert kloc.numel() == 0 or int(kloc.max()) < 1024, "xq: phase k range above 1024"
    gid = rgi * CL + kpi
    cw = q * NCW + wrow
    rec = (rows % 16) | (kloc << 4) | (hb << 14) | (lb << 22)
    key = gid * NCT + cw
    order = torch.argsort(key * (1 << 20) + kloc, stable=True)
    key, rec, colk = key[order], rec[order], cols[order]
    cnt = torch.bincount(key, minlength=G * NCT)
    if int(cnt.max()) > 31:
        raise ValueError(f"xq: {int(cnt.max())} escapes in one warp (max 31)")
    start = torch.zeros(G * NCT + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(cnt, 0)
    pos = torch.arange(key.numel()) - start[key]
    tab = torch.full((G * NCT, 32), -1, dtype=torch.int64)
    tab[key, 1 + pos] = rec
    cntw = cnt.view(G, NCT)
    if int(cntw.sum(1).max()) > 128:
        raise ValueError(f"xq: {int(cntw.sum(1).max())} escapes in one CTA (max 128)")
    basew = torch.cumsum(cntw, 1) - cntw
    tab[:, 0] = basew.flatten()
    vek = torch.full((G, 128), -1, dtype=torch.int64)
    srow = basew.flatten()[key] + pos
    vek[key // NCT, srow] = colk
    esc = torch.where(tab >= 2 ** 31, tab - 2 ** 32, tab).to(torch.int32).contiguous().to(dev)
    return dict(stream=st, esc=esc, vek=vek.to(torch.int32).to(dev), G=G, NCH=NCH,
                max_warp=int(cnt.max()), max_cta=int(cntw.sum(1).max()))
