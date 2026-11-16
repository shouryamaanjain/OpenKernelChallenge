"""CPU port of wt-m replica_moves / local_slot (nvfp4_experts.cuh:279-353) with PTX shift clamping,
compared with the reference of rig/tests/experts_replica_check.py (reference + build-time assumptions)."""
import numpy as np
NEXP, RMAX, MAXR, L, G = 32, 4, 8, 32, 256
M32, M64 = (1 << 32) - 1, (1 << 64) - 1
def shl(x, n, w): return 0 if n >= w or n < 0 else (x << n) & ((1 << w) - 1)
def shr(x, n, w): return 0 if n >= w or n < 0 else x >> n
def ffs(x): return (x & -x).bit_length()  # 1-based, 0 if none
def kernel_moves(ids, ents, nent, rank):
    ids = [int(i) for i in np.asarray(ids).reshape(-1)]
    lent = alias = 0; ha = NEXP * 0x01010101; hg = [1 << 30] * RMAX
    if nent > 0:
        counts = 0; own = 0; masks = []
        for r in range(MAXR):
            m = 0
            for i in ids:
                u = i & M32
                if u // NEXP == r: m |= shl(1, u % NEXP, 32)
            masks.append(m); counts |= shl(bin(m).count('1'), 8 * r, 64)
            if r == rank: own = m
        todo = [lane for lane in range(32) if lane < nent and (shr(masks[(ents[lane] & 255) // NEXP], (ents[lane] & 255) % NEXP, 32) & 1)]
        for lane in todo:
            en = ents[lane]; eg = en & 255; host = (en >> 8) & 255; owner = eg // NEXP
            if (shr(counts, 8 * host, 64) & 255) + 1 < (shr(counts, 8 * owner, 64) & 255):
                counts = (counts + shl(1, 8 * host, 64) - shl(1, 8 * owner, 64)) & M64
                if owner == rank: lent |= 1 << (eg % NEXP)
                if host == rank:
                    k = (en >> 16) - NEXP
                    a = ffs(((~own) & M32 | lent) & ~alias & M32) - 1
                    alias |= shl(1, a, 32)
                    ha = ((ha & ~shl(255, 8 * k, 32) & M32) | shl(a & M32, 8 * k, 32)) & M32
                    if 0 <= k < 32 and k < RMAX: hg[k] = eg
    hab = [(ha >> (8 * k)) & 255 for k in range(RMAX)]
    return lent, alias, hab, hg
def kernel_slot(i, lent, hab, hg, rank):
    le = i - rank * NEXP
    if 0 <= le < NEXP: return NEXP if (lent >> le) & 1 else le
    for k in range(RMAX):
        if i == hg[k]: return hab[k]
    return NEXP
def who_kernel(ids, ents, nent):
    """per routed expert: set of (rank, slot) computing it"""
    out = {}
    for r in range(MAXR):
        lent, alias, hab, hg = kernel_moves(ids, ents, nent, r)
        for i in set(int(x) for x in np.asarray(ids).reshape(-1)):
            s = kernel_slot(i, lent, hab, hg, r)
            if s < NEXP: out.setdefault(i, set()).add((r, s))
    return out
def reference(ids_np, table):
    touched = np.zeros(G, dtype=bool)
    touched[ids_np[(ids_np >= 0) & (ids_np < G)]] = True
    own = touched.reshape(MAXR, L); d = own.sum(1)
    moved, alias, lent = {}, [dict() for _ in range(MAXR)], [set() for _ in range(MAXR)]
    for e, h in table:
        o = e // L
        if touched[e] and d[h] + 1 < d[o]:
            d[o] -= 1; d[h] += 1; moved[e] = h; lent[o].add(e % L)
            taken = set(alias[h].values())
            alias[h][e] = min(s for s in range(L) if (not own[h, s] or s in lent[h]) and s not in taken)
    return moved, alias
def who_reference(ids_np, table):
    moved, alias = reference(ids_np, table)
    out = {}
    for i in set(int(x) for x in ids_np.reshape(-1)):
        if not (0 <= i < G): continue
        if i in moved: out[i] = {(moved[i], alias[moved[i]][i])}
        else: out[i] = {(i // L, i % L)}
    return out

# --- current wt-m (8c42ef2a): wide build path: provisional local_slot on the table's hosted ids, then the count loop
def wide_slots(ids, ents, nent, rank):
    """final S.eid value for every distinct id on rank `rank` (wide build, nvfp4_experts.cuh:2083-2094, 2169-2229)"""
    # warp 0: S.hg[k] = max id of entries (lane < nent) hosted here with row NEXP + k, else NO_ID
    hg = []
    for k in range(RMAX):
        c = [ents[l] & 255 for l in range(32) if l < nent and ((ents[l] >> 8) & 255) == rank and (ents[l] >> 16) == NEXP + k]
        hg.append(max(c) if c else 1 << 30)
    lent, alias, hab, mvhg = kernel_moves(ids, ents, nent, rank)   # same replica_moves on the same routed masks
    out = {}
    for i in set(int(x) for x in np.asarray(ids).reshape(-1)):
        le = i - rank * NEXP
        slot = le if 0 <= le < NEXP else NEXP          # hosted.lent = 0 in the wide build
        for k in range(RMAX):
            if i == hg[k]: slot = NEXP + 1 + k
        if nent > 0:
            if slot < NEXP: slot = NEXP if (lent >> slot) & 1 else slot
            elif slot > NEXP: slot = hab[slot - NEXP - 1]
            else: slot = NEXP
        out[i] = slot
    return out
def who_wide(ids, ents, nent):
    out = {}
    for r in range(MAXR):
        for i, s in wide_slots(ids, ents, nent, r).items():
            if s < NEXP: out.setdefault(i, set()).add((r, s))
    return out
