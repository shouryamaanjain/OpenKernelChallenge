# agent_router2: host-side packing for src/rq.cu (pure torch; no compilation). The probe inlines this file.
import torch


def perm_lane_elem(rows, cols):
    """(row, col) -> (lane, element 0..31 of the lane's 16 A registers) for the perm layout (as sub_v82)."""
    g = rows & 7
    p = (rows >> 3) & 1
    c4 = (cols & 63) >> 4
    b = cols & 15
    lane = g * 4 + c4
    s, bb = b >> 2, b & 3
    r = p + 2 * (bb >> 1)
    e = s * 8 + r * 2 + (bb & 1)
    return lane, e


# ---------------------------------------------------------------------------------------------------------------------
# f32k: W FP32 [256, 8192] -> [256 / RPC][RPC][U][NW][32][4] (lane (w, l) covers k = (32 w + l) KL + 4 u + e)
def pack_f32(w, NW, RPC):
    KL = 8192 // (32 * NW)
    U = KL // 4
    return w.contiguous().view(256 // RPC, RPC, NW, 32, U, 4).permute(0, 1, 4, 2, 3, 5).contiguous()


# ---------------------------------------------------------------------------------------------------------------------
# 13-bit fields of a BF16 matrix: low byte, nibble (exponent >> 1 minus base; zero_code: nibble 0 = exact +-0), sign
def _fields(t, zero_code):
    u = t.contiguous().view(torch.int16).int() & 0xFFFF
    E = (u >> 8) & 0x7F
    nz = (u & 0x7FFF) != 0
    if not zero_code and not bool(nz.all()):
        raise ValueError("13-bit: exact zero in a matrix without the zero code")
    En = E[nz]
    base = int(En.max()) - 15
    if int(En.min()) < base + (1 if zero_code else 0):
        raise ValueError(f"13-bit: exponent range [{int(En.min())}, {int(En.max())}] wider than the window")
    nib = torch.where(nz, E - base, torch.zeros_like(E))
    return u & 0xFF, nib, (u >> 15) & 1, base


def pack_z1(hi, lo, NW, hzc=False):
    """z1k layout: per row [L hi planes][L lo planes][nibble planes][sign words] (see src/rq.cu). Returns (uint8 [256,
    26624] on hi's device, base_hi, base_lo)."""
    KL = 8192 // (32 * NW)
    assert KL in (16, 32)
    NL, NLN = KL // 16, NW * 32
    Lh, Nh, Sh, bh = _fields(hi, hzc)
    Ll, Nl, Sl, bl = _fields(lo, True)

    def lpl(L):   # [256, 8192] -> [256, NL, NLN, 16] bytes
        return L.view(256, NLN, NL, 16).permute(0, 2, 1, 3)

    def nbytes(N):   # -> [256, NLN, KL / 2] bytes: word r byte b = nib(8r + b) | nib(8r + 4 + b) << 4
        N = N.view(256, NLN, KL // 8, 2, 4)
        return (N[..., 0, :] | (N[..., 1, :] << 4)).reshape(256, NLN, KL // 2)

    def sword(S, off):   # bit 8b + q + off = sign of weight 4q + b of the lane's run
        S = S.view(256, NLN, KL // 4, 4).long()
        q = torch.arange(KL // 4, device=S.device).view(1, 1, -1, 1)
        b = torch.arange(4, device=S.device).view(1, 1, 1, -1)
        return (S << (8 * b + q + off)).sum(dim=(2, 3))   # [256, NLN] int64

    parts = [lpl(Lh).reshape(256, -1), lpl(Ll).reshape(256, -1)]
    if NL == 1:
        parts.append(torch.cat([nbytes(Nh), nbytes(Nl)], dim=2).reshape(256, -1))
        sw = sword(Sh, 0) | sword(Sl, 4)
        sbytes = torch.stack([(sw >> (8 * i)) & 0xFF for i in range(4)], dim=2).reshape(256, -1)
    else:
        parts += [nbytes(Nh).reshape(256, -1), nbytes(Nl).reshape(256, -1)]
        sh, sl = sword(Sh, 0), sword(Sl, 0)
        sbytes = torch.stack([(s_ >> (8 * i)) & 0xFF for s_ in (sh, sl) for i in range(4)], dim=2).view(256, NLN, 2, 4)
        sbytes = sbytes.reshape(256, -1)
    blk = torch.cat([p_.to(torch.int32) for p_ in parts] + [sbytes.to(torch.int32)], dim=1).to(torch.uint8)
    assert blk.shape[1] == 26624, blk.shape
    return blk.contiguous(), bh, bl


def unpack_z1(blk, NW, bh, bl, hzc=False):
    """Emulates z1k's decode (same bit operations) -> (hi u16 bits, lo u16 bits) [256, 8192] int32, for the lossless check."""
    KL = 8192 // (32 * NW)
    NL, NLN, PL = KL // 16, NW * 32, NW * 32 * 16
    b = blk.to(torch.int64)
    outs = []
    for h in range(2):
        L = b[:, h * NL * PL:(h + 1) * NL * PL].view(256, NL, NLN, 16).permute(0, 2, 1, 3).reshape(256, NLN, KL)
        if NL == 1:
            nbp = b[:, 2 * PL:3 * PL].view(256, NLN, 16)[:, :, 8 * h:8 * h + 8]
            sw = b[:, 3 * PL:].view(256, NLN, 4)
            sw = sw[..., 0] | (sw[..., 1] << 8) | (sw[..., 2] << 16) | (sw[..., 3] << 24)
            off = 4 * h
        else:
            nbp = b[:, (4 + h) * PL:(5 + h) * PL].view(256, NLN, 16)
            sw = b[:, 6 * PL:].view(256, NLN, 2, 4)[:, :, h]
            sw = sw[..., 0] | (sw[..., 1] << 8) | (sw[..., 2] << 16) | (sw[..., 3] << 24)
            off = 0
        j = torch.arange(KL, device=b.device)
        q, bb = j // 4, j % 4
        r, s = q // 2, q % 2
        nib = (nbp[:, :, 4 * r + bb] >> (4 * s)) & 0xF               # [256, NLN, KL]
        sg = (sw.unsqueeze(-1) >> (8 * bb + q + off)) & 1
        base = bh if h == 0 else bl
        zc = (h == 1) or hzc
        hb = torch.where((nib == 0) & torch.tensor(zc, device=b.device), torch.zeros_like(nib), nib + base) | (sg << 7)
        outs.append(((hb << 8) | L).reshape(256, 8192).int())
    return outs


def pack_zs(hi, lo, CS, WK, hzc=False):
    """zsk units: CTA (strip of 8 rows, rank) -> warp wk -> its KU k-blocks kb = (rank WK + wk) KU + j; per k-block a
    1536 B unit [L hi | L lo | nibbles] (32 lanes x 16 B each; lane 4g + c = row g, k in [64 kb + 16 c, + 16)), then the
    warp's [32 lanes][KU] sign words. Returns (uint8 [32 CS WK, KU 1664], base_hi, base_lo)."""
    KU = 128 // CS // WK
    Lh, Nh, Sh, bh = _fields(hi, hzc)
    Ll, Nl, Sl, bl = _fields(lo, True)

    def lanes(t):   # [256, 8192] -> [32 strips, 128 kb, 32 lanes, 16]
        return t.view(32, 8, 128, 4, 16).permute(0, 2, 1, 3, 4).reshape(32, 128, 32, 16)

    def nbytes(N):   # [32, 128, 32, 16] -> [.., 8] bytes: word r byte b = nib(8r + b) | nib(8r + 4 + b) << 4
        N = N.view(32, 128, 32, 2, 2, 4)
        return (N[..., 0, :] | (N[..., 1, :] << 4)).reshape(32, 128, 32, 8)

    def sword(S, off):
        S = S.view(32, 128, 32, 4, 4).long()
        q = torch.arange(4, device=S.device).view(1, 1, 1, -1, 1)
        b = torch.arange(4, device=S.device).view(1, 1, 1, 1, -1)
        return (S << (8 * b + q + off)).sum(dim=(3, 4))   # [32, 128, 32]
    Lh, Ll, Nh, Nl, Sh, Sl = lanes(Lh), lanes(Ll), lanes(Nh), lanes(Nl), lanes(Sh), lanes(Sl)
    unit = torch.stack([Lh, Ll, torch.cat([nbytes(Nh), nbytes(Nl)], dim=3)], dim=2)          # [32, 128, 3, 32, 16]
    sw = sword(Sh, 0) | sword(Sl, 4)                                                         # [32, 128, 32]
    unit = unit.view(32, CS, WK, KU, 1536).to(torch.int32)
    sw = sw.view(32, CS, WK, KU, 32).permute(0, 1, 2, 4, 3)                                  # [.., lane, KU]
    sbytes = torch.stack([(sw >> (8 * i)) & 0xFF for i in range(4)], dim=-1).reshape(32, CS, WK, KU * 128)
    blk = torch.cat([unit.reshape(32, CS, WK, KU * 1536), sbytes.to(torch.int32)], dim=3).to(torch.uint8)
    return blk.reshape(32 * CS * WK, KU * 1664).contiguous(), bh, bl


def pack_zs4(hi, lo, CS, WK, hzc=False):
    """zs4k units: CTA (strip of 4 rows, rank) -> warp wk -> its KU k-blocks kb = (rank WK + wk) KU + j. Lane 16 h + 4 r + c
    = plane h (0 hi, 1 lo) of strip row r, k in [64 kb + 16 c, + 16). Warp block: KU L planes [32 lanes x 16 B], KU / 2
    nibble planes [32 lanes x (8 B of k-block 2j, 8 B of 2j + 1)], then [32 lanes][KU / 2] sign words (k-block 2j at bits
    8b + q, 2j + 1 at 8b + 4 + q, of value 4q + b). Returns (uint8 [64 CS WK, KU 832], base_hi, base_lo)."""
    KU = 128 // CS // WK
    assert KU in (2, 4, 8)
    Lh, Nh, Sh, bh = _fields(hi, hzc)
    Ll, Nl, Sl, bl = _fields(lo, True)

    def lanes(th, tl):   # 2 x [256, 8192] -> [64 strips, 128 kb, 32 lanes (16 h + 4 r + c), 16]
        t = torch.stack([th, tl], dim=0).view(2, 64, 4, 128, 4, 16)
        return t.permute(1, 3, 0, 2, 4, 5).reshape(64, 128, 32, 16)
    L, Nn, Sg = lanes(Lh, Ll), lanes(Nh, Nl), lanes(Sh, Sl)
    Nv = Nn.view(64, 128, 32, 2, 2, 4)
    nb8 = (Nv[..., 0, :] | (Nv[..., 1, :] << 4)).reshape(64, 128, 32, 8)
    Sv = Sg.view(64, 128, 32, 4, 4).long()
    q = torch.arange(4, device=Sv.device).view(1, 1, 1, -1, 1)
    b = torch.arange(4, device=Sv.device).view(1, 1, 1, 1, -1)
    sw = (Sv << (8 * b + q)).sum(dim=(3, 4))                                                     # [64, 128, 32]
    L = L.view(64, CS, WK, KU, 32, 16).to(torch.int32)
    nb8 = nb8.view(64, CS, WK, KU // 2, 2, 32, 8).permute(0, 1, 2, 3, 5, 4, 6).reshape(64, CS, WK, KU // 2, 32, 16)
    sw = sw.view(64, CS, WK, KU // 2, 2, 32)
    swp = (sw[..., 0, :] | (sw[..., 1, :] << 4)).permute(0, 1, 2, 4, 3)                         # [.., lane, KU / 2]
    sbytes = torch.stack([(swp >> (8 * i)) & 0xFF for i in range(4)], dim=-1).reshape(64, CS, WK, 32 * (KU // 2) * 4)
    blk = torch.cat([L.reshape(64, CS, WK, -1), nb8.to(torch.int32).reshape(64, CS, WK, -1), sbytes.to(torch.int32)],
                    dim=3).to(torch.uint8)
    assert blk.shape[3] == KU * 832
    return blk.reshape(64 * CS * WK, KU * 832).contiguous(), bh, bl


# ---------------------------------------------------------------------------------------------------------------------
# zck / rrz units (copy of sub_v82 pack_z13): [16 / WR, CS, WK, WR] x [NU * 1664]
def _z13_lanes(t):
    N, K = t.shape
    rr = torch.arange(N).repeat_interleave(K)
    cc = torch.arange(K).repeat(N)
    ln, el = perm_lane_elem(rr, cc)
    u = torch.zeros(N // 16, K // 64, 32, 32, dtype=torch.int32)
    u[rr // 16, cc // 64, ln, el] = t.contiguous().view(torch.int16).cpu().flatten().int() & 0xFFFF
    return u


def _z13_planes(u, zero_code):
    E = (u >> 8) & 0x7F
    nzm = (u & 0x7FFF) != 0
    if not zero_code and not bool(nzm.all()):
        raise ValueError("z13: exact zero outside a zero-coded matrix")
    En = E[nzm]
    base = int(En.max()) - 15
    if int(En.min()) < base + (1 if zero_code else 0):
        raise ValueError("z13: exponent range wider than the window")
    L = (u & 0xFF).to(torch.uint8)
    S = ((u >> 15) & 1).long()
    nib = torch.where(nzm, E - base, torch.zeros_like(E)).long()
    li = (8 * torch.arange(4).view(4, 1) + torch.arange(4).view(1, 4)).flatten()
    Nb = (nib[..., li] | (nib[..., li + 4] << 4)).to(torch.uint8)
    ii = torch.arange(8).view(8, 1)
    bb = torch.arange(4).view(1, 4)
    G = (S[..., (4 * ii + bb).flatten()] << (8 * bb + ii).flatten()).sum(-1)
    G = torch.where(G >= 2 ** 31, G - 2 ** 32, G).to(torch.int32)
    return L, Nb, G, base


_Z13 = {}


def pack_z13(hi, lo, CS, WK, WR=1, lo_zero_code=True):
    key = (hi.data_ptr(), lo.data_ptr(), lo_zero_code)
    if key not in _Z13:
        _Z13[key] = [_z13_planes(_z13_lanes(hi), False), _z13_planes(_z13_lanes(lo), lo_zero_code)]
    parts = _Z13[key]
    KU = 128 // CS // WK
    NU = 2 * KU
    L = torch.stack([p[0] for p in parts], dim=2)
    Nb = torch.stack([p[1] for p in parts], dim=2)
    G = torch.stack([p[2] for p in parts], dim=2)
    L = L.view(16, CS, WK, KU, 2, 32, 2, 16).permute(0, 1, 2, 3, 4, 6, 5, 7)
    Nb = Nb.view(16, CS, WK, KU, 2, 1, 32, 16)
    units = torch.cat([L, Nb], dim=5).reshape(16 * CS * WK, NU * 1536)
    sg = G.view(16, CS, WK, KU, 2, 32).permute(0, 1, 2, 5, 3, 4).reshape(16 * CS * WK, 32 * NU).contiguous()
    blk = torch.cat([units, sg.view(torch.uint8)], dim=1)
    blk = blk.view(16 // WR, WR, CS, WK, NU * 1664).permute(0, 2, 3, 1, 4).reshape(16 * CS * WK, NU * 1664).contiguous()
    return blk.to(hi.device), parts[0][3], parts[1][3]


# ---------------------------------------------------------------------------------------------------------------------
# reference kernels' packing (for side-by-side timing): rrt plane-major BF16 units, rtc2 packed tiles
def bf16_units(wb):
    N, K = wb.shape
    rr_ = torch.arange(N).repeat_interleave(K)
    cc_ = torch.arange(K).repeat(N)
    ln_, el_ = perm_lane_elem(rr_, cc_)
    u = torch.zeros(N // 16, K // 64, 32, 32, dtype=torch.int16)
    u[rr_ // 16, cc_ // 64, ln_, el_] = wb.contiguous().view(torch.int16).cpu().flatten()
    return u.view(torch.uint8).view(N // 16, K // 64, 2048)


def rrt_units(hi, lo, CS, WK):
    KU = 128 // CS // WK
    b = torch.stack([bf16_units(hi), bf16_units(lo)], dim=2).reshape(16, 256, 2048)
    return b.view(16, CS, WK, 2 * KU, 32, 4, 16).permute(0, 1, 2, 3, 5, 4, 6).reshape(16 * CS * WK, 2 * KU, 2048).contiguous().to(hi.device)


def rtc2_pack(hi, lo):
    return torch.stack([hi.view(4, 64, 128, 64).permute(0, 2, 1, 3), lo.view(4, 64, 128, 64).permute(0, 2, 1, 3)], dim=2).contiguous().view(-1, 64)
