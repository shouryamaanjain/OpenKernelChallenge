

def _ofkc_pack(w):
    """OFKC layout from the layer's 12-bit CT tiles: CTA b = (row block b // 2, row half b % 2) gets, per k-chunk, the 6144-byte
    half of the tile's data (row groups 4h..4h+3) + the 16-byte header (the base); escapes regrouped per CTA as
    (row within the CTA's 64, k, true value bits, stand-in value bits)."""
    N, K = w.shape
    tiles, eo, es = _ct_compress(w)
    RB, KC = N // 128, K // 64
    t = tiles.view(RB, KC, CT_GSTRIDE)
    hdr = t[:, :, CT_DATA:CT_DATA + 16]
    halves = [torch.cat([t[:, :, h * 6144:(h + 1) * 6144], hdr], 2) for h in (0, 1)]
    wc = torch.stack(halves, 1).reshape(RB * 2, KC, 6160).contiguous()
    n = int(eo[-1].item())
    if n:
        e = es[:n]
        cta = (e[:, 0] // 64).long()
        order = torch.argsort(cta, stable=True)
        e, cta = e[order], cta[order]
        ec = torch.stack([e[:, 0] % 64, e[:, 1], e[:, 2], e[:, 3]], 1).to(torch.int32).contiguous()
        cnt = torch.bincount(cta, minlength=RB * 2)
    else:
        ec = torch.zeros(1, 4, dtype=torch.int32, device=w.device)
        cnt = torch.zeros(RB * 2, dtype=torch.int64, device=w.device)
    eoff = torch.cat([torch.zeros(1, dtype=torch.int64, device=w.device), torch.cumsum(cnt, 0)]).to(torch.int32).contiguous()
    return wc, eoff, ec
