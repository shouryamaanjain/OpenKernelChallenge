# host side of src/wqg_body.cu (agent_m128): K-rank boundaries, stream-order packing and linked escape records for an
# arbitrary (possibly uneven) K split. Units come from compress_nat (sub_v91) -> wg_units(units, 2).
import torch


def wqg_starts(KB, S, CL=2, skew=0):
    """K rank boundaries [S + 1]: equal split, then `skew` k-blocks moved (one at a time, round robin) from the writer
    ranks to the owner ranks (ranks 0, 1 for cluster pairs, rank 0 for CL = 1), so writers finish their loops early."""
    cnt = [((r + 1) * KB) // S - (r * KB) // S for r in range(S)]
    owners = [0, 1] if CL == 2 else [0]
    writers = [r for r in range(S) if r not in owners]
    for i in range(skew * len(owners) if writers else 0):
        o = owners[i % len(owners)]
        w = max(writers, key=lambda r: (cnt[r], -r))
        if cnt[w] <= 2:
            break
        cnt[o] += 1
        cnt[w] -= 1
    st = [0]
    for c in cnt:
        st.append(st[-1] + c)
    assert st[-1] == KB
    return st


def wqg_stream(un, starts, GW=1):
    """wg_units [RG, KB, 8, 1536] -> stream order [KBmax, RG * S, 8 * 1536]: step j holds k-block starts[ks] + j of every
    (row tile, K rank), so the whole grid reads one contiguous span per step. GW > 1 (chunked W): [KBmax / GW][RG * S]
    [GW][WB], a CTA's GW consecutive k-blocks contiguous (one bulk copy); KBmax is padded to a multiple of GW (zeros)."""
    RG, KB = un.shape[0], un.shape[1]
    S = len(starts) - 1
    WB = un.shape[2] * un.shape[3]
    u3 = un.reshape(RG, KB, WB)
    KBm = max(starts[r + 1] - starts[r] for r in range(S))
    KBm = (KBm + GW - 1) // GW * GW
    st_ = torch.zeros((KBm, RG * S, WB), dtype=un.dtype, device=un.device)
    for kp in range(S):
        kb0, kb1 = starts[kp], starts[kp + 1]
        st_[:kb1 - kb0, kp::S] = u3[:, kb0:kb1].permute(1, 0, 2)
    if GW > 1:
        st_ = st_.view(KBm // GW, GW, RG * S, WB).permute(0, 2, 1, 3)
    return st_.contiguous()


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


def plan_wqg(S_strips, KB, starts, rows, cols, hb, KQ=2, NWG=2):
    """Linked escape records [RG * S * KQ * 8 warps, 40] int32 for wqg (plan_wq with explicit K-rank boundaries):
    words 0..31 the warp's records sorted by local k-block n (n | lane << 8 | elem << 13 | hb << 18 | next << 26,
    next = index of the same lane's next record, 63 = none), words 32..39 each lane's first record index (255 = none).
    The warp of a record is (phase n % KQ) * 8 + strip within the row tile."""
    rows, cols, hb = rows.cpu().long(), cols.cpu().long(), hb.cpu().long()
    S = len(starts) - 1
    NCW = 4 * NWG
    strip, kb = rows // 16, cols // 64
    rg, w = strip // NCW, strip % NCW
    st = torch.tensor(starts, dtype=torch.int64)
    ks = torch.searchsorted(st, kb, right=True) - 1
    n = kb - st[ks]
    lane, elem = _nat_lane_elem(rows, cols)
    lane, elem = lane.long(), elem.long()
    G = (S_strips // NCW) * S * KQ
    gid = ((rg * S + ks) * KQ + n % KQ) * NCW + w
    order = torch.argsort(gid * (1 << 20) + n * 32 + lane)
    gid, n, lane, elem, hb = gid[order], n[order], lane[order], elem[order], hb[order]
    counts = torch.bincount(gid, minlength=G * NCW)
    assert int(counts.max()) <= 32, f"wqg: too many escapes for one warp: {int(counts.max())}"
    assert gid.numel() == 0 or int(n.max()) < 255
    start = torch.zeros(G * NCW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    o2 = torch.argsort((gid * 32 + lane) * 64 + pos)
    nxt = torch.full_like(pos, 63)
    same = (gid[o2][1:] == gid[o2][:-1]) & (lane[o2][1:] == lane[o2][:-1])
    nxt_sorted = torch.full_like(pos, 63)
    nxt_sorted[:-1] = torch.where(same, pos[o2][1:], torch.full_like(pos[o2][1:], 63))
    nxt[o2] = nxt_sorted
    rec = n | (lane << 8) | (elem << 13) | (hb << 18) | (nxt << 26)
    tab = torch.full((G * NCW, 32), 0xFFFFFFFF, dtype=torch.int64)
    tab[gid, pos] = rec
    firstpos = torch.full((G * NCW * 32,), 255, dtype=torch.int64).scatter_reduce(0, gid * 32 + lane, pos, reduce="amin")
    fb = firstpos.view(G * NCW, 8, 4)
    fw = fb[:, :, 0] | (fb[:, :, 1] << 8) | (fb[:, :, 2] << 16) | (fb[:, :, 3] << 24)
    out = torch.cat([tab, fw], dim=1)
    return torch.where(out >= 2**31, out - 2**32, out).to(torch.int32).contiguous()


def nwr(S, CL=2):
    """writer units per piece (pairs 1.., plus the single for odd S; CL = 1: ranks 1..)"""
    return (S // 2 - 1 + (S & 1)) if CL == 2 else S - 1
