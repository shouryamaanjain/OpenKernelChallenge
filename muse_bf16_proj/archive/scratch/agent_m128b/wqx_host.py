# host side of src/wqx_body.cu (agent_m128b): escape records with a "same k-block successor" flag.
# Units / stream order / K boundaries come from scratch/agent_m128/wqg_host.py (wqg_stream, wqg_starts).
import torch


def _nat_lane_elem(rows, cols):
    g = rows & 7
    p = (rows >> 3) & 1
    kk = cols & 63
    s = kk >> 4
    rem = kk & 15
    hi8 = rem >> 3
    low = rem & 7
    c = low >> 1
    h = low & 1
    return g * 4 + c, s * 8 + (p + 2 * hi8) * 2 + h


def plan_wqx(S_strips, KB, starts, rows, cols, hb, NCW=8, UB=1):
    """Linked escape records [RG * S * NCW warps, 40] int32 for wqx (one warp = one 16-row strip over all k-blocks of its
    K rank). Words 0..31: the warp's records sorted by local k-block n:
      n | same << 8 | elem << 13 | hb << 18 | next << 26
    (same = the lane's next record is in the same group of UB k-blocks (n // UB equal); next = index of the lane's next
    record, 63 = none); words 32..39:
    each lane's first record index (byte table, 255 = none); words 40..41: 64-bit mask of local k-blocks with any
    escape in this warp (warp-uniform test in the kernel); words 42..43 padding (176 B per warp)."""
    rows, cols, hb = rows.cpu().long(), cols.cpu().long(), hb.cpu().long()
    S = len(starts) - 1
    strip, kb = rows // 16, cols // 64
    rg, w = strip // NCW, strip % NCW
    st = torch.tensor(starts, dtype=torch.int64)
    ks = torch.searchsorted(st, kb, right=True) - 1
    n = kb - st[ks]
    lane, elem = _nat_lane_elem(rows, cols)
    lane, elem = lane.long(), elem.long()
    G = (S_strips // NCW) * S
    gid = (rg * S + ks) * NCW + w
    order = torch.argsort(gid * (1 << 20) + n * 32 + lane)
    gid, n, lane, elem, hb = gid[order], n[order], lane[order], elem[order], hb[order]
    counts = torch.bincount(gid, minlength=G * NCW)
    assert int(counts.max()) <= 32, f"wqx: too many escapes for one warp: {int(counts.max())}"
    assert gid.numel() == 0 or int(n.max()) < 64, "wqx: local k-block index must be < 64 (escape mask)"
    start = torch.zeros(G * NCW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    o2 = torch.argsort((gid * 32 + lane) * 64 + pos)
    same_l = (gid[o2][1:] == gid[o2][:-1]) & (lane[o2][1:] == lane[o2][:-1])
    nxt_sorted = torch.full_like(pos, 63)
    nxt_sorted[:-1] = torch.where(same_l, pos[o2][1:], torch.full_like(pos[o2][1:], 63))
    samek_sorted = torch.zeros_like(pos)
    samek_sorted[:-1] = (same_l & (n[o2][1:] // UB == n[o2][:-1] // UB)).long()
    nxt = torch.full_like(pos, 63)
    samek = torch.zeros_like(pos)
    nxt[o2] = nxt_sorted
    samek[o2] = samek_sorted
    rec = n | (samek << 8) | (elem << 13) | (hb << 18) | (nxt << 26)
    tab = torch.full((G * NCW, 32), 0xFFFFFFFF, dtype=torch.int64)
    tab[gid, pos] = rec
    firstpos = torch.full((G * NCW * 32,), 255, dtype=torch.int64).scatter_reduce(0, gid * 32 + lane, pos, reduce="amin")
    fb = firstpos.view(G * NCW, 8, 4)
    fw = fb[:, :, 0] | (fb[:, :, 1] << 8) | (fb[:, :, 2] << 16) | (fb[:, :, 3] << 24)
    km = torch.zeros(G * NCW, dtype=torch.int64)
    for g_, n_ in zip(gid.tolist(), n.tolist()):
        km[g_] |= (1 << n_)
    lo = km & 0xFFFFFFFF
    hi = (km >> 32) & 0xFFFFFFFF
    out = torch.cat([tab, fw, lo[:, None], hi[:, None], torch.zeros((G * NCW, 2), dtype=torch.int64)], dim=1)
    return torch.where(out >= 2**31, out - 2**32, out).to(torch.int32).contiguous()
