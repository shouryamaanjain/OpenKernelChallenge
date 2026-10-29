# host side of src/wqy_body.cu (agent_m256). Copies (Oct 28) of scratch/agent_m128/wqg_host.py (wqg_starts, wqg_stream)
# and scratch/agent_m128b/wqx_host.py (plan_wqx: escape records with a same-k-block successor flag + warp masks), so
# that later edits there cannot change this kernel's data layout. Units come from compress_nat (sub_v91) -> wg_units(units, 2).
import torch


def wqy_starts(KB, S, skew=0):
    """K rank boundaries [S + 1] for wqy: equal split into S ranks (each an even k-block count), optional skew moves
    k-blocks from the later ranks to the earlier ones (pairs: none for now)."""
    assert skew == 0, "wqy: skew not supported yet"
    st = [(r * KB) // S for r in range(S + 1)]
    for r in range(S):
        assert (st[r + 1] - st[r]) % 2 == 0, f"wqy: rank {r} has an odd k-block count"
    return st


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


# ---------------------------------------------------------------------------------------------------------------------
# wqy rank orders (main range + tail range per K rank), stream order and escape records for arbitrary per-rank orders

def wqy_ranks(KB, S, tail=0):
    """Per K rank (main start, main count, tail start, tail count). tail = d > 0 (AT, S = 2): rank 0 main [0, KB/2 - d),
    rank 1 main [KB/2 + d, KB), both tail [KB/2 - d, KB/2 + d) (m64n128 on the own token half)."""
    if tail == 0:
        st = wqy_starts(KB, S)
        return [(st[r], st[r + 1] - st[r], 0, 0) for r in range(S)]
    assert S == 2 and KB % 2 == 0
    h = KB // 2
    d = tail
    assert (h - d) % 2 == 0 and d % 1 == 0 and 2 * d % 2 == 0 and h - d >= 2
    return [(0, h - d, h - d, 2 * d), (h + d, h - d, h - d, 2 * d)]


def rank_orders(ranks):
    return [list(range(a, a + n)) + list(range(c, c + m)) for (a, n, c, m) in ranks]


def wqy_stream(un, ranks):
    """wg_units [RG, KB, 8, 1536] -> stream order [KBmax, RG * S, 8 * 1536]: step j holds k-block order_r[j] of every
    (row tile, rank r), so the whole grid reads one contiguous span per step."""
    RG, KB = un.shape[0], un.shape[1]
    S = len(ranks)
    WB = un.shape[2] * un.shape[3]
    u3 = un.reshape(RG, KB, WB)
    orders = rank_orders(ranks)
    KBm = max(len(o) for o in orders)
    st_ = torch.zeros((KBm, RG * S, WB), dtype=un.dtype, device=un.device)
    for r, o in enumerate(orders):
        idx = torch.tensor(o, dtype=torch.long, device=un.device)
        st_[:len(o), r::S] = u3[:, idx].permute(1, 0, 2)
    return st_.contiguous()


def plan_wqy(S_strips, KB, ranks, rows, cols, hb, NCW=8):
    """Escape records [RG * S * NCW warps, 44] int32 (plan_wqx layout) for per-rank k-block orders: a k-block in the
    order of several ranks (AT tail) gets a record in each, with the rank-local index n."""
    rows, cols, hb = rows.cpu().long(), cols.cpu().long(), hb.cpu().long()
    S = len(ranks)
    orders = rank_orders(ranks)
    strip, kb = rows // 16, cols // 64
    rg, w = strip // NCW, strip % NCW
    lane, elem = _nat_lane_elem(rows, cols)
    lane, elem = lane.long(), elem.long()
    G = (S_strips // NCW) * S
    gl, nl, ll, el, hl = [], [], [], [], []
    for r, o in enumerate(orders):
        loc = torch.full((KB,), -1, dtype=torch.long)
        loc[torch.tensor(o, dtype=torch.long)] = torch.arange(len(o))
        n = loc[kb]
        sel = n >= 0
        gl.append((rg[sel] * S + r) * NCW + w[sel]); nl.append(n[sel]); ll.append(lane[sel]); el.append(elem[sel]); hl.append(hb[sel])
    gid, n, lane, elem, hb = torch.cat(gl), torch.cat(nl), torch.cat(ll), torch.cat(el), torch.cat(hl)
    order = torch.argsort(gid * (1 << 20) + n * 32 + lane)
    gid, n, lane, elem, hb = gid[order], n[order], lane[order], elem[order], hb[order]
    counts = torch.bincount(gid, minlength=G * NCW)
    assert int(counts.max()) <= 32, f"wqy: too many escapes for one warp: {int(counts.max())}"
    assert gid.numel() == 0 or int(n.max()) < 64, "wqy: local k-block index must be < 64 (escape mask)"
    start = torch.zeros(G * NCW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    o2 = torch.argsort((gid * 32 + lane) * 64 + pos)
    same_l = (gid[o2][1:] == gid[o2][:-1]) & (lane[o2][1:] == lane[o2][:-1])
    nxt_sorted = torch.full_like(pos, 63)
    nxt_sorted[:-1] = torch.where(same_l, pos[o2][1:], torch.full_like(pos[o2][1:], 63))
    samek_sorted = torch.zeros_like(pos)
    samek_sorted[:-1] = (same_l & (n[o2][1:] == n[o2][:-1])).long()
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
    if gid.numel():
        bits = torch.zeros((G * NCW, 64), dtype=torch.bool)
        bits[gid, n] = True
        km = (bits.long() << torch.arange(64)).sum(dim=1)
    lo = km & 0xFFFFFFFF
    hi = (km >> 32) & 0xFFFFFFFF
    out = torch.cat([tab, fw, lo[:, None], hi[:, None], torch.zeros((G * NCW, 2), dtype=torch.int64)], dim=1)
    return torch.where(out >= 2**31, out - 2**32, out).to(torch.int32).contiguous()


def wqy_orders(KB, S, RT, tail=0, rot=1):
    """ranks (wqy_ranks) + per (row tile, rank) k-block orders: the main range rotated by ((rt % rot) nm) // rot
    (matches the kernel's ROT offset), then the tail range."""
    ranks = wqy_ranks(KB, S, tail)
    out = []
    for rt in range(RT):
        row = []
        for (a, n, c, m) in ranks:
            off = ((rt % rot) * n) // rot if rot > 1 else 0
            row.append([a + (j + off) % n for j in range(n)] + list(range(c, c + m)))
        out.append(row)
    return ranks, out


def wqy_stream2(un, orders):
    """wg_units [RG, KB, 8, 1536] -> stream order [KBmax, RG * S, 8 * 1536] for per-(row tile, rank) orders."""
    RG, KB = un.shape[0], un.shape[1]
    S = len(orders[0])
    WB = un.shape[2] * un.shape[3]
    u3 = un.reshape(RG, KB, WB)
    KBm = max(len(o) for row in orders for o in row)
    st_ = torch.zeros((KBm, RG * S, WB), dtype=un.dtype, device=un.device)
    for rt in range(RG):
        for r in range(S):
            o = orders[rt][r]
            st_[:len(o), rt * S + r] = u3[rt, torch.tensor(o, dtype=torch.long, device=un.device)]
    return st_.contiguous()


def plan_wqy2(S_strips, KB, orders, rows, cols, hb, NCW=8):
    """plan_wqy for per-(row tile, rank) orders: [RG * S * NCW warps, 44] int32."""
    rows, cols, hb = rows.cpu().long(), cols.cpu().long(), hb.cpu().long()
    RG = len(orders)
    S = len(orders[0])
    LOC = torch.full((RG, S, KB), -1, dtype=torch.long)
    for rt in range(RG):
        for r in range(S):
            o = torch.tensor(orders[rt][r], dtype=torch.long)
            LOC[rt, r, o] = torch.arange(len(o))
    strip, kb = rows // 16, cols // 64
    rg, w = strip // NCW, strip % NCW
    lane, elem = _nat_lane_elem(rows, cols)
    lane, elem = lane.long(), elem.long()
    G = (S_strips // NCW) * S
    gl, nl, ll, el, hl = [], [], [], [], []
    for r in range(S):
        n = LOC[rg, r, kb]
        sel = n >= 0
        gl.append((rg[sel] * S + r) * NCW + w[sel]); nl.append(n[sel]); ll.append(lane[sel]); el.append(elem[sel]); hl.append(hb[sel])
    gid, n, lane, elem, hb = torch.cat(gl), torch.cat(nl), torch.cat(ll), torch.cat(el), torch.cat(hl)
    return _records(G * NCW, gid, n, lane, elem, hb)


def _records(NW, gid, n, lane, elem, hb):
    order = torch.argsort(gid * (1 << 20) + n * 32 + lane)
    gid, n, lane, elem, hb = gid[order], n[order], lane[order], elem[order], hb[order]
    counts = torch.bincount(gid, minlength=NW)
    assert int(counts.max()) <= 32, f"wqy: too many escapes for one warp: {int(counts.max())}"
    assert gid.numel() == 0 or int(n.max()) < 64, "wqy: local k-block index must be < 64 (escape mask)"
    start = torch.zeros(NW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    o2 = torch.argsort((gid * 32 + lane) * 64 + pos)
    same_l = (gid[o2][1:] == gid[o2][:-1]) & (lane[o2][1:] == lane[o2][:-1])
    nxt_sorted = torch.full_like(pos, 63)
    nxt_sorted[:-1] = torch.where(same_l, pos[o2][1:], torch.full_like(pos[o2][1:], 63))
    samek_sorted = torch.zeros_like(pos)
    samek_sorted[:-1] = (same_l & (n[o2][1:] == n[o2][:-1])).long()
    nxt = torch.full_like(pos, 63)
    samek = torch.zeros_like(pos)
    nxt[o2] = nxt_sorted
    samek[o2] = samek_sorted
    rec = n | (samek << 8) | (elem << 13) | (hb << 18) | (nxt << 26)
    tab = torch.full((NW, 32), 0xFFFFFFFF, dtype=torch.int64)
    tab[gid, pos] = rec
    firstpos = torch.full((NW * 32,), 255, dtype=torch.int64).scatter_reduce(0, gid * 32 + lane, pos, reduce="amin")
    fb = firstpos.view(NW, 8, 4)
    fw = fb[:, :, 0] | (fb[:, :, 1] << 8) | (fb[:, :, 2] << 16) | (fb[:, :, 3] << 24)
    km = torch.zeros(NW, dtype=torch.int64)
    if gid.numel():
        bits = torch.zeros((NW, 64), dtype=torch.bool)
        bits[gid, n] = True
        km = (bits.long() << torch.arange(64)).sum(dim=1)
    lo = km & 0xFFFFFFFF
    hi = (km >> 32) & 0xFFFFFFFF
    out = torch.cat([tab, fw, lo[:, None], hi[:, None], torch.zeros((NW, 2), dtype=torch.int64)], dim=1)
    return torch.where(out >= 2**31, out - 2**32, out).to(torch.int32).contiguous()


def wqq_orders(KB, S, RT):
    """wqq: S contiguous K ranks per row tile (counts as even as possible, the larger ones last; odd counts allowed):
    ranks [(start, count, 0, 0)] and per (row tile, rank) orders (no rotation)."""
    cnt = [((r + 1) * KB) // S - (r * KB) // S for r in range(S)]
    st = [0]
    for c in cnt:
        st.append(st[-1] + c)
    ranks = [(st[r], cnt[r], 0, 0) for r in range(S)]
    orders = [[list(range(st[r], st[r] + cnt[r])) for r in range(S)] for _ in range(RT)]
    return ranks, orders
