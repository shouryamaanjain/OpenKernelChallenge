# host side of src/fl.cu: chunk-order streams with inline VE escape records (from compress_bf16's d9 units / escape lists)
import torch


def fl_layout(S, KB, NW, SPC, UPS):
    """S strips, KB k-blocks -> (WPS warps per strip, NC chunks per CTA, G CTAs)"""
    assert NW % SPC == 0 and S % SPC == 0, "fl: NW % SPC, S % SPC"
    WPS = NW // SPC
    assert KB % WPS == 0, "fl: KB % WPS"
    NC = KB // WPS
    assert NC % UPS == 0 and NC <= 16, "fl: NC % UPS, NC <= 16"
    return WPS, NC, S // SPC


def fl_plan(comp, NW, SPC, UPS, ESR=12, KL=0):
    """VE escape records [G * NW, ESR] int32: row % 16 | kl << 4 | hb << 14 | low << 22, kl = c 64 + k % 64 (c = chunk of the
    escape's unit), -1 = no record. Raises AssertionError if a warp has more than ESR escapes. KL 0: warp kq of a strip
    takes k-blocks c WPS + kq (interleaved), KL 1: k-blocks kq NC + c (blocked)."""
    rows, cols, hb, lb = (comp[k].cpu().long() for k in ("rows", "cols", "hb", "lb"))
    S, KB = comp["S"], comp["KB"]
    WPS, NC, G = fl_layout(S, KB, NW, SPC, UPS)
    strip = rows // 16
    cta, sw = strip // SPC, strip % SPC
    kb = cols // 64
    kq, c = (kb // NC, kb % NC) if KL else (kb % WPS, kb // WPS)
    kl = c * 64 + cols % 64
    rec = (rows % 16) | (kl << 4) | (hb << 14) | (lb << 22)
    gid = cta * NW + sw * WPS + kq
    order = torch.argsort(gid, stable=True)
    gid, rec = gid[order], rec[order]
    cnt = torch.bincount(gid, minlength=G * NW)
    assert cnt.numel() == G * NW and (cnt.numel() == 0 or int(cnt.max()) <= ESR), f"fl: more than {ESR} escapes in a warp ({int(cnt.max())})"
    start = torch.zeros(G * NW + 1, dtype=torch.long)
    start[1:] = torch.cumsum(cnt, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.full((G * NW, ESR), -1, dtype=torch.int64)
    tab[gid, pos] = rec
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


def fl_stream(comp, NW, SPC, UPS, ESR=12, SO=0, KL=0):
    """compress_bf16 dict (d9 units [S, KB, 1536] + escapes) -> fl stream (flat uint8). CTA b, chunk c, warp w = sw WPS + kq
    holds unit (strip b SPC + sw, k-block c WPS + kq, KL 1: kq NC + c); stage s = chunks [s UPS, (s + 1) UPS). Per CTA: [records NW ESR 4 B]
    [stage 0] .. [stage NS - 1]; SO: [G][records + stage 0], then [NS - 1][G][stage]."""
    units = comp["units"]
    S, KB = comp["S"], comp["KB"]
    WPS, NC, G = fl_layout(S, KB, NW, SPC, UPS)
    NS, SB = NC // UPS, UPS * NW * 1536
    if KL:
        u = units.view(G, SPC, WPS, NC, 1536).permute(0, 3, 1, 2, 4).reshape(G, NS, SB)   # [G][NC][SPC][WPS] -> stages
    else:
        u = units.view(G, SPC, NC, WPS, 1536).permute(0, 2, 1, 3, 4).reshape(G, NS, SB)
    rec = fl_plan(comp, NW, SPC, UPS, ESR, KL).view(torch.uint8).view(G, NW * ESR * 4).to(u.device)
    if SO:
        return torch.cat([torch.cat([rec, u[:, 0]], dim=1).flatten(), u[:, 1:].permute(1, 0, 2).flatten()]).contiguous()
    return torch.cat([rec, u.reshape(G, NS * SB)], dim=1).contiguous().view(-1)


def fl_cfg(NW, SPC, UPS, R, XM, ESR=12, SO=0, OB=1, PC=0, KL=0):
    """fl_run's packed configuration word"""
    return NW | (SPC << 8) | (UPS << 16) | (R << 24) | (XM << 32) | (ESR << 40) | (SO << 48) | (OB << 52) | (PC << 56) | (KL << 60)
