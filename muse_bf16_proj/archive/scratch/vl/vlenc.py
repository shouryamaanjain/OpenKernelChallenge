# VL weight format (variable-length exponent codes), host side.
# A BF16 weight = sign | h (7-bit half exponent e7..e1) | low byte (e0 + 7 mantissa bits). The low bytes and signs are
# stored raw (fixed planes, register-direct loads as rd); h is coded per 4-tuple (the 4 weights of one A-fragment
# quarter: lane l, k16 step st, row g / g + 8) with a length-limited prefix code (max 12 bits, decoded by a 4096-entry
# table), offsets o = h - HB in [0, 7]; tuples outside the common set: escape codeword + 4 x 7 raw bits of h.
#
# Unit (strip s of 16 rows, k-block kb of 64), lane l (g = l >> 2, cc = l & 3), tuple t = 2 st + hh (row g + 8 hh),
# weight j of tuple t: row 16 s + g + 8 hh, k = 64 kb + 16 cc + 4 st + j (rd's perm layout).
# Fixed unit (1152 B): [lane l: 16 B low bytes of row g (st 0..3, byte j)] [lane l: 16 B of row g + 8] [lane l: 4 B signs,
# bit 8 j + t]. Stream order as rd: unit n of global warp gw at (n G + gw) * 1152.
# E stream of warp (strip s, warp w): lane l's codes for its units n = 0..KU-1, tuples t = 0..7, MSB-first in 32-bit words;
# lane l's word i at word (i * 32 + l) of the warp's sub-region (Ww rows). CTA region (EB bytes, same for all CTAs):
# WK header words (word offset of warp w's sub-region from the region start), then the sub-regions.
# LUT entry (32 bits): bits 28-31 code length (1..12), bit 27 escape flag, bits 0-2 / 8-10 / 16-18 / 24-26 offsets o0..o3.
import torch, heapq

HB = 48        # common tuples: every h in [48, 63]; the table holds h - 48 in the low nibble of each byte
LMAX = 13


def package_merge(freqs, L):
    n = len(freqs)
    if n == 1: return [1]
    idx = sorted(range(n), key=lambda i: freqs[i])
    leaves = [(freqs[i], (i,)) for i in idx]
    cur = list(leaves)
    for _ in range(L - 1):
        pk = [(cur[j][0] + cur[j + 1][0], cur[j][1] + cur[j + 1][1]) for j in range(0, len(cur) - 1, 2)]
        cur = sorted(leaves + pk, key=lambda x: x[0])
    lens = [0] * n
    for f, syms in cur[:2 * n - 2]:
        for s in syms: lens[s] += 1
    return lens


def canonical(lens):
    """canonical prefix codes (MSB-first values) for the given lengths"""
    order = sorted(range(len(lens)), key=lambda i: (lens[i], i))
    codes = [0] * len(lens)
    code, prev = 0, lens[order[0]]
    for k, i in enumerate(order):
        if k: code = (code + 1) << (lens[i] - prev)
        codes[i] = code; prev = lens[i]
    return codes


def tuples_of(w):
    """w [N, K] bf16 -> (h [N/16, K/64, 32 lanes, 8 tuples, 4], low bytes same shape, signs same shape) as int64"""
    N, K = w.shape
    u = w.contiguous().view(torch.int16).long() & 0xFFFF
    # perm layout (as rd): lane (g, cc), k16 step st, weight j: k = 64 kb + 16 cc + 4 st + j, row 16 s + g + 8 hh
    u = u.view(N // 16, 2, 8, K // 64, 4, 4, 4)          # s, hh, g, kb, cc, st, j
    u = u.permute(0, 3, 2, 4, 5, 1, 6).reshape(N // 16, K // 64, 32, 8, 4)
    return (u >> 8) & 0x7F, u & 0xFF, (u >> 15) & 1


NT = 1 << 16


def tuple_ids(h):
    o = h - HB
    bad = ((o < 0) | (o > 15)).any(-1)
    oc = o.clamp(0, 15)
    tid = ((oc[..., 0] * 16 + oc[..., 1]) * 16 + oc[..., 2]) * 16 + oc[..., 3]
    return torch.where(bad, torch.full_like(tid, NT), tid), bad


def build_code(w, ncommon=1600):
    h = tuples_of(w)[0]
    tid, _ = tuple_ids(h)
    tc = torch.bincount(tid.flatten(), minlength=NT + 1).double().cpu()
    cand = [i for i in torch.argsort(tc[:NT], descending=True).tolist() if tc[i] > 0][:ncommon]
    rare_f = float(tc.sum() - tc[cand].sum())
    freqs = [float(tc[i]) for i in cand] + [max(rare_f, 0.5)]
    lens = package_merge(freqs, LMAX)
    codes = canonical(lens)
    clen = torch.zeros(NT + 1, dtype=torch.long); cval = torch.zeros(NT + 1, dtype=torch.long)
    common = torch.zeros(NT + 1, dtype=torch.bool)
    for i, t in enumerate(cand):
        clen[t] = lens[i]; cval[t] = codes[i]; common[t] = True
    esc_len, esc_code = lens[-1], codes[-1]
    lut = torch.zeros(1 << LMAX, dtype=torch.long)
    for i, t in enumerate(cand):
        L = lens[i]; lo = codes[i] << (LMAX - L); hi = (codes[i] + 1) << (LMAX - L)
        o4 = [(t >> 12) & 15, (t >> 8) & 15, (t >> 4) & 15, t & 15]
        lut[lo:hi] = (L << 28) | o4[0] | (o4[1] << 8) | (o4[2] << 16) | (o4[3] << 24)
    lo = esc_code << (LMAX - esc_len); hi = (esc_code + 1) << (LMAX - esc_len)
    lut[lo:hi] = (esc_len << 28) | (1 << 20)
    bits = float((tc[:NT] * clen[:NT].double()).sum()) + float(tc[~common].sum()) * (esc_len + 28)
    return dict(clen=clen, cval=cval, common=common, esc_len=esc_len, esc_code=esc_code, lut=lut,
                ebits_per_weight=bits / (4 * float(tc.sum())), p_rare=float(tc[~common].sum() / tc.sum()))


def encode(w, WK, code=None):
    """-> dict(units uint8 [KU, G, 1152] (stream order), eregion uint8 [CTAs, EB], lut int32 [4096], EB, stats)"""
    N, K = w.shape
    S, KB = N // 16, K // 64
    assert KB % WK == 0
    KU = KB // WK
    if code is None: code = build_code(w)
    h, lb, sg = tuples_of(w)                                  # [S, KB, 32, 8, 4]
    dev = h.device
    # fixed planes
    lbg = lb[:, :, :, 0::2, :].reshape(S, KB, 32, 16)          # tuples t = 2 st (row g): st-major, 4 bytes each
    lbg8 = lb[:, :, :, 1::2, :].reshape(S, KB, 32, 16)
    sw = (sg << (torch.arange(4, device=dev).view(1, 1, 1, 1, 4) * 8 + torch.arange(8, device=dev).view(1, 1, 1, 8, 1))).sum((-1, -2))
    fixed = torch.cat([lbg.reshape(S, KB, 512), lbg8.reshape(S, KB, 512),
                       torch.stack([(sw >> (8 * b)) & 0xFF for b in range(4)], -1).reshape(S, KB, 128)], -1)   # [S, KB, 1152]
    # stream order: unit n of warp gw = s * WK + w (kb = w KU + n) at (n G + gw)
    fx = fixed.view(S, WK, KU, 1152).permute(2, 0, 1, 3).reshape(KU, S * WK, 1152)
    units = fx.to(torch.uint8).contiguous()
    # E codes per tuple: [S, KB, 32, 8]
    tid, _ = tuple_ids(h)
    cl, cv, cm = code['clen'].to(dev), code['cval'].to(dev), code['common'].to(dev)
    com = cm[tid]
    raw = (h[..., 0] << 21) | (h[..., 1] << 14) | (h[..., 2] << 7) | h[..., 3]
    L1 = torch.where(com, cl[tid], torch.full_like(tid, code['esc_len']))
    V1 = torch.where(com, cv[tid], torch.full_like(tid, code['esc_code']))
    L2 = torch.where(com, torch.zeros_like(tid), torch.full_like(tid, 28))
    V2 = torch.where(com, torch.zeros_like(tid), raw)
    # per lane stream: order (s, w, lane) then (n, t, code1/2)
    def lane_major(x):   # [S, KB, 32, 8] -> [S, WK, 32, KU * 8]
        return x.view(S, WK, KU, 32, 8).permute(0, 1, 3, 2, 4).reshape(S, WK, 32, KU * 8)
    Ls = torch.stack([lane_major(L1), lane_major(L2)], -1).reshape(S, WK, 32, KU * 16)
    Vs = torch.stack([lane_major(V1), lane_major(V2)], -1).reshape(S, WK, 32, KU * 16)
    off = torch.cumsum(Ls, -1) - Ls                            # bit offset of each code
    tot = Ls.sum(-1)                                           # [S, WK, 32]
    nw = (tot + 31) // 32
    Ww = nw.amax(-1)                                           # rows per warp (look-ahead reads run into the next warp / the end pad)
    WWmax = int(Ww.max())
    # pack: word array [S, WK, 32, WWmax]
    words = torch.zeros(S, WK, 32, WWmax + 3, dtype=torch.long, device=dev)
    sh = 64 - Ls - (off & 31)                                  # place code in 64-bit field at bit (off & 31) from the top
    v64 = torch.where(Ls > 0, Vs << sh.clamp(min=0), torch.zeros_like(Vs))
    wi = off >> 5
    words.scatter_add_(-1, wi, (v64 >> 32) & 0xFFFFFFFF)
    words.scatter_add_(-1, wi + 1, v64 & 0xFFFFFFFF)
    words = words[..., :WWmax]
    # CTA region: header WK words, then warp sub-regions [Ww][32]
    hdr_words = (WK + 31) // 32 * 32                           # keep the sub-regions 128-B aligned
    sizes = Ww * 32                                            # words per sub-region [S, WK]
    offs = torch.cumsum(sizes, -1) - sizes + hdr_words         # [S, WK]
    region_words = (offs[:, -1] + sizes[:, -1])                # [S]
    EBw = int(region_words.max()) + 2 * 32                     # + 2 rows: the last warp's look-ahead
    EBw = (EBw + 3) // 4 * 4
    reg = torch.zeros(S, EBw, dtype=torch.long, device=dev)
    reg[:, :WK] = offs
    # scatter sub-regions: element (s, w, l, i) -> reg[s, offs[s,w] + i*32 + l] for i < Ww[s,w]
    i_ar = torch.arange(WWmax, device=dev).view(1, 1, 1, WWmax)
    l_ar = torch.arange(32, device=dev).view(1, 1, 32, 1)
    dst = offs.view(S, WK, 1, 1) + i_ar * 32 + l_ar
    valid = i_ar < Ww.view(S, WK, 1, 1)
    dst = torch.where(valid, dst, torch.zeros_like(dst))
    reg.scatter_add_(1, dst.reshape(S, -1), torch.where(valid, words, torch.zeros_like(words)).reshape(S, -1))
    reg32 = reg.to(torch.int64)
    reg32 = torch.where(reg32 >= 2 ** 31, reg32 - 2 ** 32, reg32).to(torch.int32).contiguous()
    lut = code['lut'].clone()
    lut32 = torch.where(lut >= 2 ** 31, lut - 2 ** 32, lut).to(torch.int32).to(dev)
    nbytes = units.numel() + reg32.numel() * 4
    return dict(units=units, eregion=reg32, lut=lut32, EB=EBw * 4, KU=KU, WK=WK, code=code,
                bits_per_weight=8.0 * nbytes / (N * K), ebits=float(tot.sum()) / (N * K))


def decode_ref(enc, N, K):
    """bit-exact reference decode (torch, vectorized per lane) -> w bf16 [N, K]"""
    units, reg, lut = enc['units'], enc['eregion'], enc['lut'].long() & 0xFFFFFFFF
    WK, KU = enc['WK'], enc['KU']
    S, KB = N // 16, K // 64
    dev = units.device
    fx = units.long().view(KU, S, WK, 1152).permute(1, 2, 0, 3).reshape(S, KB, 1152)
    lbg = fx[..., :512].view(S, KB, 32, 4, 4); lbg8 = fx[..., 512:1024].view(S, KB, 32, 4, 4)
    sgw = fx[..., 1024:].view(S, KB, 32, 4)
    sw = sgw[..., 0] | (sgw[..., 1] << 8) | (sgw[..., 2] << 16) | (sgw[..., 3] << 24)       # [S, KB, 32]
    lb = torch.stack([lbg, lbg8], 4).reshape(S, KB, 32, 8, 4)                                   # t = 2 st + hh
    t_ar = torch.arange(8, device=dev).view(1, 1, 1, 8, 1); j_ar = torch.arange(4, device=dev).view(1, 1, 1, 1, 4)
    sg = (sw.view(S, KB, 32, 1, 1) >> (8 * j_ar + t_ar)) & 1
    # E decode: per lane sequential over KU * 8 tuples (vectorized over all lanes)
    R = reg.long() & 0xFFFFFFFF
    offs = R[:, :WK]                                            # [S, WK]
    l_ar = torch.arange(32, device=dev).view(1, 1, 32)
    bp = torch.zeros(S, WK, 32, dtype=torch.long, device=dev)
    def word(i):   # lane word i -> [S, WK, 32]
        idx = offs.view(S, WK, 1) + i * 32 + l_ar
        return torch.gather(R, 1, idx.view(S, -1)).view(S, WK, 32)
    def peek(nbits):
        wi = bp >> 5; sh = bp & 31
        w0, w1, w2 = word(wi), word(wi + 1), word(wi + 2)
        v = (w0 << 64) | (w1 << 32) | w2                            # python ints overflow-safe? use two-step
        return v
    hs = torch.zeros(S, WK, 32, KU * 8, 4, dtype=torch.long, device=dev)
    for q in range(KU * 8):
        wi = bp >> 5; sh = bp & 31
        w0, w1, w2 = word(wi), word(wi + 1), word(wi + 2)
        top64 = (((w0 << 32) | w1) << sh) & 0xFFFFFFFFFFFFFFFF
        top64 = top64 | ((w2 << sh) >> 32)
        idx = (top64 >> (64 - LMAX)) & ((1 << LMAX) - 1)
        ent = lut[idx]
        L = ent >> 28
        esc = (ent >> 20) & 1
        o4 = torch.stack([ent & 15, (ent >> 8) & 15, (ent >> 16) & 15, (ent >> 24) & 15], -1)
        hcom = o4 + HB
        rawv = (top64 >> (64 - L - 28)).view(S, WK, 32) & ((1 << 28) - 1)
        hraw = torch.stack([(rawv >> 21) & 0x7F, (rawv >> 14) & 0x7F, (rawv >> 7) & 0x7F, rawv & 0x7F], -1)
        hs[..., q, :] = torch.where(esc.bool().unsqueeze(-1), hraw, hcom)
        bp = bp + L + 28 * esc
    # hs [S, WK, 32, KU*8, 4] -> [S, KB, 32, 8, 4]
    h = hs.view(S, WK, 32, KU, 8, 4).permute(0, 1, 3, 2, 4, 5).reshape(S, KB, 32, 8, 4)
    u = (sg << 15) | (h << 8) | lb                                 # [S, KB, 32, 8, 4] ; t = 2 st + hh, j
    # invert tuples_of: [s, kb, g, cc, st, hh, j] -> [s, hh, g, kb, cc, st, j]
    u = u.view(S, KB, 8, 4, 4, 2, 4).permute(0, 5, 2, 1, 3, 4, 6).reshape(N, K)
    u = torch.where(u >= 2 ** 15, u - 2 ** 16, u)
    return u.to(torch.int16).view(torch.bfloat16)


if __name__ == "__main__":
    import math, sys, time
    torch.manual_seed(0)
    for name, (n, k, wk) in {"pooler": (4096, 8192, 16), "o": (8192, 1024, 4), "qkv": (2304, 8192, 16)}.items():
        w = (torch.randn(n, k, device='cuda') / math.sqrt(k)).to(torch.bfloat16)
        t0 = time.time()
        enc = encode(w, wk)
        t1 = time.time()
        wd = decode_ref(enc, n, k)
        ok = torch.equal(wd.view(torch.int16), w.view(torch.int16))
        print(f"{name}: {enc['bits_per_weight']:.3f} bits/weight (E {enc['ebits']:.3f}, code {enc['code']['ebits_per_weight']:.3f},"
              f" p_rare {enc['code']['p_rare']:.4%}), EB {enc['EB']} B/CTA, lossless {ok}, encode {t1 - t0:.1f}s")
