# 13-bit lossless packing of the router's BF16 hi / lo pair for rrz.cu (see the format description there).
import torch
from common import perm_lane_elem


def z13_split(w):
    """SGLang's split hi = bf16(w), lo = bf16(w - hi); where lo is exactly 0 (w representable in BF16) the pair is
    re-split exactly as hi' = hi with its magnitude one ulp smaller, lo' = hi - hi' (a power of two), so hi' + lo' = w
    still holds exactly (zero is outside the 13-bit exponent window). Returns hi, lo, count of re-split weights."""
    w = w.contiguous().float()
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    z = (lo.float() == 0) & (hi.float() != 0)
    n = int(z.sum())
    if n:
        hb = hi.view(torch.int16)
        hp = torch.where(z, hb - 1, hb).view(torch.bfloat16)          # magnitude one ulp smaller (sign-magnitude)
        lp = torch.where(z, (hi.float() - hp.float()).to(torch.bfloat16), lo)
        assert torch.equal(hp.float()[z] + lp.float()[z], hi.float()[z]), "re-split not exact"
        assert torch.equal((lp.float() - (hi.float() - hp.float()))[z], torch.zeros(n, device=w.device)), "lo' not exact"
        hi, lo = hp, lp
    return hi, lo, n


def _lanes(t):
    """BF16 [N, K] -> int32 bits [N/16, K/64, 32 lanes, 32 A elements] (perm layout, as bf16_units)."""
    N, K = t.shape
    rr = torch.arange(N).repeat_interleave(K)
    cc = torch.arange(K).repeat(N)
    ln, el = perm_lane_elem(rr, cc)
    u = torch.zeros(N // 16, K // 64, 32, 32, dtype=torch.int32)
    u[rr // 16, cc // 64, ln, el] = t.contiguous().view(torch.int16).cpu().flatten().int() & 0xFFFF
    return u


def _planes(u, zero_code):
    """zero_code: nibble 0 = exact +-0 (low byte 0), nibbles 1..15 = exponent >> 1 - base; else 0..15 = E - base."""
    E = (u >> 8) & 0x7F
    nzm = (u & 0x7FFF) != 0
    if not zero_code and not bool(nzm.all()):
        raise ValueError("z13: exact zero outside a zero-coded matrix")
    En = E[nzm]
    base = int(En.max()) - 15
    if int(En.min()) < base + (1 if zero_code else 0):
        raise ValueError(f"z13: exponent range [{int(En.min())}, {int(En.max())}] wider than the window")
    L = (u & 0xFF).to(torch.uint8)                                   # [.., 32]
    S = ((u >> 15) & 1).long()
    nib = torch.where(nzm, E - base, torch.zeros_like(E)).long()
    li = (8 * torch.arange(4).view(4, 1) + torch.arange(4).view(1, 4)).flatten()   # byte 4k + b
    Nb = (nib[..., li] | (nib[..., li + 4] << 4)).to(torch.uint8)    # [.., 16]
    ii = torch.arange(8).view(8, 1)
    bb = torch.arange(4).view(1, 4)
    G = (S[..., (4 * ii + bb).flatten()] << (8 * bb + ii).flatten()).sum(-1)   # bit 8b + i = sign of element 4i + b
    G = torch.where(G >= 2 ** 31, G - 2 ** 32, G).to(torch.int32)
    return L, Nb, G, base


def pack_z13(hi, lo, CS, WK, WR=1, lo_zero_code=True):
    """-> (units uint8 [16 / WR, CS, WK, WR] x [NU * 1664] on hi's device, base_hi, base_lo) for rrz_run(.., WR)."""
    KU = 128 // CS // WK
    NU = 2 * KU
    parts = [_planes(_lanes(hi), False), _planes(_lanes(lo), lo_zero_code)]
    L = torch.stack([p[0] for p in parts], dim=2)      # [16, 128, 2, 32, 32]
    Nb = torch.stack([p[1] for p in parts], dim=2)     # [16, 128, 2, 32, 16]
    G = torch.stack([p[2] for p in parts], dim=2)      # [16, 128, 2, 32]
    L = L.view(16, CS, WK, KU, 2, 32, 2, 16).permute(0, 1, 2, 3, 4, 6, 5, 7)            # .., plane, lane, 16
    Nb = Nb.view(16, CS, WK, KU, 2, 1, 32, 16)
    units = torch.cat([L, Nb], dim=5).reshape(16 * CS * WK, NU * 1536)
    sg = G.view(16, CS, WK, KU, 2, 32).permute(0, 1, 2, 5, 3, 4).reshape(16 * CS * WK, 32 * NU).contiguous()
    blk = torch.cat([units, sg.view(torch.uint8)], dim=1)
    blk = blk.view(16 // WR, WR, CS, WK, NU * 1664).permute(0, 2, 3, 1, 4).reshape(16 * CS * WK, NU * 1664).contiguous()
    return blk.to(hi.device), parts[0][3], parts[1][3]
