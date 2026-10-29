# host side of src/m32qb.cu (qb): stream order [KU + 1][G][16][1536] (step 0 = each warp's extra unit, steps 1.. its main
# units) + VE records [G][16][32] (words 0..15 main strip, 16..23 extra unit).
import torch


def qb_pack(comp, G=132, P=11):
    """comp = compress_bf16(w) (perm units, d9). Returns dict(stream, esc, G, P, NE, max_main, max_extra)."""
    units = comp["units"]
    S, KB = comp["S"], comp["KB"]
    NE = S - G
    assert NE * P == G and KB % 16 == 0, "qb: G = (S - G) P and KB % 16 == 0"
    KU = KB // 16
    dev = units.device
    st = torch.zeros((KU + 1, G, 16, 1536), dtype=torch.uint8, device=dev)
    st[1:] = units[:G].view(G, 16, KU, 1536).permute(2, 0, 1, 3)
    kp = [(p * KB) // P for p in range(P + 1)]
    for c in range(G):
        e, p = G + c // P, c % P
        n = kp[p + 1] - kp[p]
        assert n <= 16, "qb: a piece has more k-blocks than warps"
        st[0, c, :n] = units[e, kp[p]:kp[p + 1]]
    rows, cols = comp["rows"].cpu().long(), comp["cols"].cpu().long()
    hb, lb = comp["hb"].cpu().long(), comp["lb"].cpu().long()
    strip, kb = rows // 16, cols // 64
    ismain = strip < G
    # main: CTA = strip, warp = kb // KU, kloc = col - warp KU 64, slots 0..15
    cm, wm = strip[ismain], kb[ismain] // KU
    klm = cols[ismain] - wm * KU * 64
    # extra: piece p with kp[p] <= kb < kp[p + 1], CTA (e - G) P + p, warp kb - kp[p], kloc = col % 64, slots 16..23
    kpt = torch.tensor(kp, dtype=torch.int64)
    kbx = kb[~ismain]
    px = torch.searchsorted(kpt, kbx, right=True) - 1
    cx = (strip[~ismain] - G) * P + px
    wx = kbx - kpt[px]
    klx = cols[~ismain] % 64
    tab = torch.full((G * 16, 32), -1, dtype=torch.int64)
    maxes = []
    for (cc, ww, kl, rr, h_, l_, base, cap) in ((cm, wm, klm, rows[ismain], hb[ismain], lb[ismain], 0, 16),
                                                (cx, wx, klx, rows[~ismain], hb[~ismain], lb[~ismain], 16, 8)):
        gid = cc * 16 + ww
        rec = (rr % 16) | (kl << 4) | (h_ << 14) | (l_ << 22)
        order = torch.argsort(gid, stable=True)
        gid, rec = gid[order], rec[order]
        cnt = torch.bincount(gid, minlength=G * 16)
        mx = int(cnt.max()) if cnt.numel() else 0
        if mx > cap:
            raise ValueError(f"qb: {mx} escapes in one warp (cap {cap})")
        maxes.append(mx)
        start = torch.zeros(G * 16 + 1, dtype=torch.int64)
        start[1:] = torch.cumsum(cnt, 0)
        pos = torch.arange(gid.numel()) - start[gid]
        tab[gid, base + pos] = rec
    esc = torch.where(tab >= 2 ** 31, tab - 2 ** 32, tab).to(torch.int32).contiguous().to(dev)
    return dict(stream=st.contiguous(), esc=esc, G=G, P=P, NE=NE, max_main=maxes[0], max_extra=maxes[1])


def qb_ll(G=132, P=11, MT=2, device="cuda"):
    """LL exchange buffer for the extra pieces: [NE P][MT][32][4] 8-byte words (zeroed once; tags reset by the kernel)."""
    NE = G // P
    return torch.zeros(NE * P * MT * 32 * 4, dtype=torch.int64, device=device)


def _slot_table(gid, words, ngroups, cap, fill):
    """records grouped by gid into [ngroups][cap] slots (in order); words = list of int64 tensors (one table each)."""
    order = torch.argsort(gid, stable=True)
    gid = gid[order]
    cnt = torch.bincount(gid, minlength=ngroups)
    mx = int(cnt.max()) if gid.numel() else 0
    if mx > cap:
        raise ValueError(f"qb3: {mx} escape records in one group (cap {cap})")
    start = torch.zeros(ngroups + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(cnt, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    tabs = []
    for wd, f in zip(words, fill):
        t = torch.full((ngroups, cap), f, dtype=torch.int64)
        t[gid, pos] = wd[order]
        tabs.append(t)
    return tabs, mx


def qb_pack3(comp, G=132, P=11):
    """v3 (src/m32qb3.cu): stream as qb_pack ([KU + 1][G][16][1536], step 0 = each warp's extra unit); esc [G][16][16]
    main-strip records (row % 16 | k << 4 | hb << 14 | lb << 22, k within the warp's k range); escx:
    extra-strip records per strip, at most 64 (escx [NE][2][64]: word 0 row % 16 | k << 4 with k within K, -1 = none;
    word 1 hb | lb << 8)."""
    units = comp["units"]
    S, KB = comp["S"], comp["KB"]
    NE = S - G
    assert NE * P == G and KB % 16 == 0 and comp["K"] <= 8192, "qb3: G = (S - G) P, KB % 16 == 0, K <= 8192"
    KU = KB // 16
    dev = units.device
    st = torch.zeros((KU + 1, G, 16, 1536), dtype=torch.uint8, device=dev)
    st[1:] = units[:G].view(G, 16, KU, 1536).permute(2, 0, 1, 3)
    kp = [(p * KB) // P for p in range(P + 1)]
    for c in range(G):
        e, p = G + c // P, c % P
        n = kp[p + 1] - kp[p]
        assert n <= 16, "qb3: a piece has more k-blocks than warps"
        st[0, c, :n] = units[e, kp[p]:kp[p + 1]]
    rows, cols = comp["rows"].cpu().long(), comp["cols"].cpu().long()
    hb, lb = comp["hb"].cpu().long(), comp["lb"].cpu().long()
    strip, kb = rows // 16, cols // 64
    ism = strip < G
    wm = kb[ism] // KU
    rec = (rows[ism] % 16) | ((cols[ism] - wm * KU * 64) << 4) | (hb[ism] << 14) | (lb[ism] << 22)
    (tab,), mx_main = _slot_table(strip[ism] * 16 + wm, [rec], G * 16, 16, [-1])
    ex = ~ism
    (t0, t1), mx_x = _slot_table(strip[ex] - G, [(rows[ex] % 16) | (cols[ex] << 4), hb[ex] | (lb[ex] << 8)], NE, 64, [-1, 0])
    esc = torch.where(tab >= 2 ** 31, tab - 2 ** 32, tab).to(torch.int32).contiguous().to(dev)
    escx = torch.stack([t0, t1], dim=1).to(torch.int32).contiguous().to(dev)
    # HX (option 16): each piece's records (row % 16 | k << 4 | hb << 14 | lb << 22, k within the piece, at most 32) in
    # slot 15 of its CTA's step-0 area (unused: np <= 15), loaded by the helper with its units
    assert max(kp[q + 1] - kp[q] for q in range(P)) <= 15, "qb3 HX: slot 15 must be free"
    kpt = torch.tensor(kp, dtype=torch.int64)
    kbx = kb[ex]
    px = torch.searchsorted(kpt, kbx, right=True) - 1
    recp = (rows[ex] % 16) | ((cols[ex] - kpt[px] * 64) << 4) | (hb[ex] << 14) | (lb[ex] << 22)
    (tp,), mx_p = _slot_table((strip[ex] - G) * P + px, [recp], G, 32, [-1])
    tp = torch.where(tp >= 2 ** 31, tp - 2 ** 32, tp).to(torch.int32).contiguous()
    st[0, :, 15, :128] = tp.view(torch.uint8).view(G, 128).to(dev)
    return dict(stream=st.contiguous(), esc=esc, escx=escx, G=G, P=P, NE=NE, max_main=mx_main, max_extra=mx_x, max_piece=mx_p)
