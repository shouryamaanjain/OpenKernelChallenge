# host side of src/wqk2.cu: escape records of the K-phase warps (warp h * 4 + w of a 64-row CTA = strip w x the local
# k-blocks n of the chunks with parity h, (n // 2) % 2 == h); plan_wqx on virtual strips (lane / element depend only on
# rows % 16, cols % 64). ev: mask words 40 / 41 re-indexed in patch-call order (bit (n // 4) * 2 + n % 2).
import sys, torch
sys.path.insert(0, "/work/muse_bf16_proj/scratch/agent_m128b")
from wqx_host import plan_wqx


def plan_wqk2(S_strips, KB, starts, rows, cols, hb, ev=True):
    rows, cols = rows.cpu().long(), cols.cpu().long()
    st = torch.tensor(starts, dtype=torch.int64)
    kb = cols // 64
    ks = torch.searchsorted(st, kb, right=True) - 1
    n = kb - st[ks]
    ph = (n // 2) % 2
    strip = rows // 16
    vstrip = (strip // 4) * 8 + ph * 4 + strip % 4
    out = plan_wqx(S_strips * 2, KB, starts, vstrip * 16 + rows % 16, cols, hb, NCW=8)
    if ev:
        G = out.shape[0]
        lo = out[:, 40].long() & 0xFFFFFFFF
        hi = out[:, 41].long() & 0xFFFFFFFF
        km = lo | (hi << 32)
        nm = torch.zeros(G, dtype=torch.int64)
        for nn in range(64):
            bit = (km >> nn) & 1
            nm |= bit << ((nn // 4) * 2 + nn % 2)
        out[:, 40] = torch.where(nm & 0xFFFFFFFF >= 2**31, (nm & 0xFFFFFFFF) - 2**32, nm & 0xFFFFFFFF).to(torch.int32)
        out[:, 41] = 0
    return out.contiguous()


def plan_wqkl(S_strips, KB, starts, rows, cols, hb, ev=True):
    """src/wqkl.cu: K-phase warps of 64-row CTAs (warp h * 4 + w = strip w x local k-blocks n with n % 2 == h);
    ev: mask words in patch-call order (bit n // 2)."""
    rows, cols = rows.cpu().long(), cols.cpu().long()
    st = torch.tensor(starts, dtype=torch.int64)
    kb = cols // 64
    ks = torch.searchsorted(st, kb, right=True) - 1
    n = kb - st[ks]
    ph = n % 2
    strip = rows // 16
    vstrip = (strip // 4) * 8 + ph * 4 + strip % 4
    out = plan_wqx(S_strips * 2, KB, starts, vstrip * 16 + rows % 16, cols, hb, NCW=8)
    if ev:
        lo = out[:, 40].long() & 0xFFFFFFFF
        hi = out[:, 41].long() & 0xFFFFFFFF
        km = lo | (hi << 32)
        nm = torch.zeros(out.shape[0], dtype=torch.int64)
        for nn in range(64):
            nm |= ((km >> nn) & 1) << (nn // 2)
        out[:, 40] = torch.where(nm >= 2**31, nm - 2**32, nm).to(torch.int32)
        out[:, 41] = 0
    return out.contiguous()
