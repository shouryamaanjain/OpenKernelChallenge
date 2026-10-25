"""12-bit lossless BF16 tiles for the compressed wgemm (dev copy; the submission embeds the same code).

Tile = 128 rows x 64 k of W [N, K] (wgemm unit order: row block major, k chunk minor). Each consumer warp w (8) owns
rows 16 w .. 16 w + 15 (warpgroup w >> 2 x 64 + (w & 3) x 16); lane (g = lane >> 2, t = lane & 3) holds, per k-step s
(16 k), the wgmma A fragment: reg j (0..3), half h: row 16 w + g + 8 (j & 1), k = 16 s + 2 t + 8 (j >> 1) + h.
Per value: low byte (exp bit 0 + mantissa) verbatim, and a 4-bit code (sign << 3 | exp[7:1] - base) with a per-tile
base. Values whose exp[7:1] falls outside [base, base + 7] are escapes: code (sign << 3), and a patch record with
the true high byte (at most 16 per tile).
Layout (bytes): [warp 8][chunk 3][lane 32][16]: chunk 0 = low bytes of k-steps 0, 1 (order s, j, h), chunk 1 = k-steps
2, 3, chunk 2 = code words of k-steps 0..3 (byte b: low nibble = code(j = b >> 1, h = b & 1), high nibble =
code(j = 2 + (b >> 1), h = b & 1)); then a 128-byte header: base, nrec, 0, 0, 16 records
(warp | lane << 3 | j << 8 | s << 10 | h << 12 | true high byte << 16)."""
import torch

CT_DATA = 12288
CT_BYTES = CT_DATA + 128
CT_MAXREC = 16


def _lane_index(dev):
    w = torch.arange(8, device=dev).view(8, 1, 1, 1, 1)
    lane = torch.arange(32, device=dev).view(1, 32, 1, 1, 1)
    s = torch.arange(4, device=dev).view(1, 1, 4, 1, 1)
    j = torch.arange(4, device=dev).view(1, 1, 1, 4, 1)
    h = torch.arange(2, device=dev).view(1, 1, 1, 1, 2)
    g, t = lane // 4, lane % 4
    row = 16 * w + g + 8 * (j % 2) + 0 * s + 0 * h
    col = 16 * s + 2 * t + 8 * (j // 2) + h + 0 * w
    return row.expand(8, 32, 4, 4, 2), col.expand(8, 32, 4, 4, 2)


def compress(w):
    """W [N, K] bf16 -> uint8 [N/128 * K/64, CT_BYTES]; raises if a tile needs more than CT_MAXREC patches."""
    N, K = w.shape
    assert N % 128 == 0 and K % 64 == 0
    dev = w.device
    RB, KC = N // 128, K // 64
    nt = RB * KC
    u = (w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF).view(RB, 128, KC, 64).permute(0, 2, 1, 3).reshape(nt, 128, 64)
    hb, lb = u >> 8, u & 0xFF
    e7, sg = hb & 0x7F, hb >> 7
    hist = torch.zeros(nt, 136, device=dev, dtype=torch.int32)
    hist.scatter_add_(1, e7.view(nt, -1).long(), torch.ones_like(e7.view(nt, -1)))
    csum = torch.cat([torch.zeros(nt, 1, device=dev, dtype=torch.int32), hist.cumsum(1)], 1)
    win = csum[:, 8:129] - csum[:, 0:121]                      # window [b, b + 8) for b in 0..120
    base = win.argmax(1).to(torch.int32)                       # [nt]
    off = e7 - base.view(nt, 1, 1)
    ok = (off >= 0) & (off <= 7)
    code = (sg << 3) | torch.where(ok, off, torch.zeros_like(off))
    row, col = _lane_index(dev)
    lbt = lb[:, row, col]                                      # [nt, 8, 32, 4, 4, 2]
    cdt = code[:, row, col]
    okt = ok[:, row, col]
    hbt = hb[:, row, col]
    low = lbt.reshape(nt, 8, 32, 32)                           # (s, j, h) order: 32 bytes per lane
    cw = (cdt[:, :, :, :, 0:2, :] | (cdt[:, :, :, :, 2:4, :] << 4)).reshape(nt, 8, 32, 16)
    data = torch.stack([low[..., :16], low[..., 16:], cw], dim=2)   # [nt, 8 w, 3 chunk, 32 lane, 16]
    data = data.to(torch.uint8).reshape(nt, CT_DATA)
    # patches
    bad = (~okt).nonzero()                                     # [m, 6]: n, w, lane, s, j, h
    tile = bad[:, 0]
    cnt = torch.bincount(tile, minlength=nt)
    if bad.shape[0] and int(cnt.max()) > CT_MAXREC:
        raise ValueError(f"tile needs {int(cnt.max())} patches")
    rec = torch.full((nt, CT_MAXREC), 0, device=dev, dtype=torch.int64)
    if bad.shape[0]:
        order = torch.argsort(tile, stable=True)
        bad, tile = bad[order], tile[order]
        first = torch.cumsum(cnt, 0) - cnt
        pos = torch.arange(bad.shape[0], device=dev) - first[tile]
        n_, w_, l_, s_, j_, h_ = bad.unbind(1)
        val = w_ | (l_ << 3) | (j_ << 8) | (s_ << 10) | (h_ << 12) | (hbt[n_, w_, l_, s_, j_, h_].long() << 16)
        rec[tile, pos] = val
    hdr = torch.zeros(nt, 32, device=dev, dtype=torch.int64)
    hdr[:, 0] = base.long()
    hdr[:, 1] = cnt.long()
    hdr[:, 4:4 + CT_MAXREC] = rec
    hdr = hdr.to(torch.int32).view(torch.uint8).view(nt, 128)
    out = torch.cat([data, hdr], 1).contiguous()
    assert torch.equal(decompress(out, N, K), w.contiguous().view(torch.int16)), "12-bit tiles are not lossless"
    return out


def decompress(ct, N, K):
    """Reference decoder (torch): uint8 [nt, CT_BYTES] -> int16 view of W [N, K]."""
    dev = ct.device
    RB, KC = N // 128, K // 64
    nt = RB * KC
    data = ct[:, :CT_DATA].reshape(nt, 8, 3, 32, 16).to(torch.int32)
    hdr = ct[:, CT_DATA:].contiguous().view(torch.int32).view(nt, 32)
    base, nrec = hdr[:, 0], hdr[:, 1]
    low = torch.cat([data[:, :, 0], data[:, :, 1]], dim=-1).reshape(nt, 8, 32, 4, 4, 2)
    cw = data[:, :, 2].reshape(nt, 8, 32, 4, 2, 2)              # [s][b>>1 = j][b&1 = h] bytes
    c_lo, c_hi = cw & 15, cw >> 4
    code = torch.cat([c_lo, c_hi], dim=4)                       # j = 0, 1 from low nibbles, 2, 3 from high
    hb = ((code >> 3) << 7) | ((code & 7) + base.view(nt, 1, 1, 1, 1, 1))
    for r in range(CT_MAXREC):
        rec = hdr[:, 4 + r]
        has = r < nrec
        if not bool(has.any()):
            break
        n = has.nonzero().view(-1)
        rv = rec[n]
        w_, l_, j_, s_, h_ = rv & 7, (rv >> 3) & 31, (rv >> 8) & 3, (rv >> 10) & 3, (rv >> 12) & 1
        hb[n, w_, l_, s_, j_, h_] = (rv >> 16) & 0xFF
    val = (hb << 8) | low
    row, col = _lane_index(dev)
    out = torch.zeros(nt, 128, 64, device=dev, dtype=torch.int32)
    out[:, row, col] = val
    out = out.view(RB, KC, 128, 64).permute(0, 2, 1, 3).reshape(N, K)
    return out.to(torch.int16)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "/work/muse_decode_layer")
    import reference as ref
    w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
    router = w["router"].float()
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    for name, m in {"qkv": w["qkv_gate"], "o": w["o"], "pr": torch.cat([w["pooler"], hi, lo], 0), "unpooler": w["unpooler"]}.items():
        ct = compress(m)
        hdr = ct[:, CT_DATA:].contiguous().view(torch.int32).view(-1, 32)
        print(name, tuple(m.shape), "tiles", ct.shape[0], "max patches", int(hdr[:, 1].max()), "bytes", ct.numel(), f"({ct.numel() / (m.numel() * 2):.3f}x)")
