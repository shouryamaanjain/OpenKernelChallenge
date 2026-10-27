# v74 = v72 + 11-bit rd candidates (rd code bit 21, F11: sign + 2-bit exp>>1 window + low byte, 1408-byte units;
# ~1.3% escapes fixed through per-warp xor planes from a per-warp record block). Candidate ("rd", MT, ST, WK, CS, code)
# with code bit 21 set uses the layer's 11-bit units (built and checked lossless in prepare) instead of the 12-bit ones.
# usage: python3 scratch/make_v74.py <out_tmpl> <cands_file>; then python3 src/mk2.py <out_tmpl> sub_v74.py
import subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
subprocess.run(['python3', root + 'scratch/make_v72.py', out, cands], check=True, cwd=root)
s = open(root + out).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:90]
    s = s.replace(old, new)

F11_PY = '''

# 11-bit units for rd (code bit 21): per 1024-weight unit [low bytes rows g: 512][rows g + 8: 512][code words A0, A1 per
# lane: 256][code word B per lane: 128]; code = sign + 2-bit offset of exp >> 1 from base b (window b .. b + 3);
# escapes stored as offset 0, fixed in the kernel by xor-ing b ^ e7 into the decoded high byte (per-warp records)
def compress11(w: torch.Tensor, shift=False):
    N, K = w.shape
    assert N % 16 == 0 and K % 64 == 0
    S, KB = N // 16, K // 64
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hb, lb = u >> 8, u & 0xFF
    e7, sign = hb & 0x7F, hb >> 7
    if shift:   # shifted pairing: s = (e8 + 1) >> 1 = e7 + exp0 (exp0 = top bit of the low byte)
        e7 = e7 + (lb >> 7)
    cnt = torch.bincount(e7.flatten(), minlength=129).cpu()
    b = int(max(range(125), key=lambda i: int(cnt[i:i + 4].sum())))
    off = e7 - b
    ok = (off >= 0) & (off <= 3)
    assert int(e7.max()) <= b + 4, "F11: exponent range"
    code = torch.where(ok, off, torch.zeros_like(off))
    def lanes(t):
        t5 = t.view(S, 16, KB, 4, 16)
        return torch.stack([t5[:, 0:8], t5[:, 8:16]]).permute(0, 1, 3, 2, 4, 5).reshape(2, S, KB, 32, 4, 4).long()
    C, Sg = lanes(code), lanes(sign)
    j = torch.arange(4, device=w.device)
    def word(st_, extra):
        v = (C[0, :, :, :, st_] << (8 * j)) | (Sg[0, :, :, :, st_] << (8 * j + 7)) | (C[1, :, :, :, st_] << (8 * j + 3)) \\
            | (Sg[1, :, :, :, st_] << ((8 * j + 10) % 32)) | extra
        return v.sum(-1)
    cA0 = word(0, C[0, :, :, :, 3] << (8 * j + 5))
    cA1 = word(1, C[1, :, :, :, 3] << (8 * j + 5))
    cB = word(2, (Sg[0, :, :, :, 3] << (8 * j + 5)) | (Sg[1, :, :, :, 3] << (8 * j + 6)))
    def bytes_le(v):
        return torch.stack([(v >> (8 * i)) & 0xFF for i in range(4)], -1)
    lb5 = lb.view(S, 16, KB, 4, 16)
    p0 = lb5[:, 0:8].permute(0, 2, 1, 3, 4).reshape(S, KB, 512)
    p1 = lb5[:, 8:16].permute(0, 2, 1, 3, 4).reshape(S, KB, 512)
    pa = torch.stack([bytes_le(cA0), bytes_le(cA1)], 3).reshape(S, KB, 256)
    pb = bytes_le(cB).reshape(S, KB, 128)
    units = torch.cat([p0, p1, pa, pb], -1).to(torch.uint8).contiguous()
    idx = (~ok).nonzero()
    rows, cols = idx[:, 0].long(), idx[:, 1].long()
    c11 = dict(units=units, base=b, rows=rows.cpu(), cols=cols.cpu(), e7=e7[rows, cols].long().cpu(), N=N, K=K, S=S, KB=KB, shift=shift)
    assert torch.equal(_decode11(c11).view(torch.int16), w.contiguous().view(torch.int16)), "F11: not lossless"
    return c11


def _esc_rec11(rows, cols, e7, b):
    r16, c64 = rows % 16, cols % 64
    h, g = r16 // 8, r16 % 8
    c4, b16 = c64 // 16, c64 % 16
    st_, jj = b16 // 4, b16 % 4
    t = e7 - b + 59
    assert bool(((t >= 0) & (t <= 63)).all())
    return (g * 4 + c4) | (jj << 5) | ((2 * st_ + h) << 7) | (t << 10)


def _decode11(c11):
    """the kernel's decode (bit ops + escape xor) on the GPU -> bf16 [N, K] (lossless check)."""
    S, KB, b = c11["S"], c11["KB"], c11["base"]
    u = c11["units"].long().view(S, KB, 1408)
    def w32(t):
        t = t.view(*t.shape[:-1], -1, 4)
        return t[..., 0] | (t[..., 1] << 8) | (t[..., 2] << 16) | (t[..., 3] << 24)
    A = w32(u[:, :, 1024:1280]).view(S, KB, 32, 2)
    cA0, cA1, cB = A[..., 0], A[..., 1], w32(u[:, :, 1280:1408])
    M = 0xFFFFFFFF
    rotr = lambda x, k: ((x >> k) | (x << (32 - k))) & M
    rotl = lambda x, k: ((x << k) | (x >> (32 - k))) & M
    b4 = b * 0x01010101
    h = [(cA0 & 0x83838383) + b4, (rotr(cA0, 3) & 0x83838383) + b4, (cA1 & 0x83838383) + b4, (rotr(cA1, 3) & 0x83838383) + b4,
         (cB & 0x83838383) + b4, (rotr(cB, 3) & 0x83838383) + b4,
         ((rotr(cA0, 5) & 0x03030303) + b4) | (rotl(cB, 2) & 0x80808080), ((rotr(cA1, 5) & 0x03030303) + b4) | (rotl(cB, 1) & 0x80808080)]
    H = torch.stack(h, -1)
    Hb = torch.stack([(H >> (8 * i)) & 0xFF for i in range(4)], -1)
    rec = _esc_rec11(c11["rows"], c11["cols"], c11["e7"], b).to(Hb.device)
    lane, jj, q, t = rec & 31, (rec >> 5) & 3, (rec >> 7) & 7, rec >> 10
    sidx, kidx = (c11["rows"] // 16).to(Hb.device), (c11["cols"] // 64).to(Hb.device)
    Hb[sidx, kidx, lane, q, jj] ^= (b ^ (b - 59 + t)) & 0x7F
    Hb = Hb.view(S, KB, 8, 4, 4, 2, 4)
    hbN = Hb.permute(0, 5, 2, 1, 3, 4, 6).reshape(S * 16, KB * 64)
    lbt = u[:, :, :1024].view(S, KB, 2, 8, 4, 16).permute(0, 2, 3, 1, 4, 5).reshape(S * 16, KB * 64)
    if c11.get("shift"):   # shifted pairing: the decoded byte is sign | s, exp0 is subtracted
        hbN = hbN - (lbt >> 7)
    return ((hbN << 8) | lbt).to(torch.int32).to(torch.int16).view(torch.bfloat16)


def plan_rd11(S, KB, WK, CS, WR, c11):
    """per-warp record blocks (warp ((sg CS + rank) WK + wk) WR + wr): [G, rs] uint8 = 16 count bytes (one per unit),
    then the u16 records in unit order; rs multiple of 16."""
    rows, cols, e7, b = c11["rows"], c11["cols"], c11["e7"], c11["base"]
    keep = rows < S * 16
    rows, cols, e7 = rows[keep], cols[keep], e7[keep]
    KU = KB // (CS * WK)
    assert KU * CS * WK == KB and KU <= 16 and S % WR == 0
    G = S * CS * WK
    strip, kb = rows // 16, cols // 64
    KBc = KB // CS
    rank, loc = kb // KBc, kb % KBc
    wk, n = loc // KU, loc % KU
    gw = ((strip // WR * CS + rank) * WK + wk) * WR + strip % WR
    rec = _esc_rec11(rows, cols, e7, b)
    key = gw * 16 + n
    order = torch.argsort(key, stable=True)
    key, rec, gw = key[order], rec[order], gw[order]
    counts = torch.bincount(key, minlength=G * 16).view(G, 16)
    assert int(counts.max()) <= 255
    tot = counts.sum(1)
    rs = (16 + 2 * int(tot.max()) + 15) // 16 * 16
    start = torch.zeros(G + 1, dtype=torch.long)
    start[1:] = torch.cumsum(tot, 0)
    pos = torch.arange(rec.numel()) - start[gw]
    blk = torch.zeros((G, rs // 2), dtype=torch.int32)
    blk[gw, 8 + pos] = rec.int()
    out = torch.zeros((G, rs), dtype=torch.uint8)
    out.view(G, rs // 2, 2)[:, :, 0] = (blk & 0xFF).to(torch.uint8)
    out.view(G, rs // 2, 2)[:, :, 1] = (blk >> 8).to(torch.uint8)
    out[:, :16] = counts.to(torch.uint8)
    return out, rs

'''
rep('\ndef plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR=1):', F11_PY + '\ndef plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR=1):')
# dispatch: F11 candidates use the 11-bit units / record blocks; rs travels in bits 8+ of base
rep('''    elif ch[0] == "rd":
        d9 = ch[5] if len(ch) > 5 else 0
        wr = 1 << ((d9 >> 11) & 3)
        ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "")], x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], 1, d9)''',
'''    elif ch[0] == "rd":
        d9 = ch[5] if len(ch) > 5 else 0
        wr = 1 << ((d9 >> 11) & 3)
        if (d9 >> 21) & 1:   # 11-bit units (F11; code bit 30: shifted pairing)
            blk, rs = esc
            sx = "s" if (d9 >> 30) & 1 else ""
            ext.rd_run(st[f"{layer}_rdu11{sx}_{ch[3]}_{ch[4]}_{wr}"], x, out, blk, KB, st[layer + "_base11" + sx] | (rs << 8), ch[1], ch[2], ch[3], ch[4], 1, d9)
            return
        ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "")], x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], 1, d9)''')
rep('''                  elif ch[0] in ("rd", "rx"):
                      WK_, CS_ = ch[3], ch[4]''', '''                  elif ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 21) & 1:   # 11-bit units (F11)
                      assert not sliced
                      WK_, CS_ = ch[3], ch[4]
                      WR_ = 1 << ((ch[5] >> 11) & 3)
                      KU_ = KB // CS_ // WK_
                      sh_ = bool((ch[5] >> 30) & 1)   # F11S: shifted exponent pairing
                      ck_ = name + ("_c11s" if sh_ else "_c11")
                      if ck_ not in st:
                          st[ck_] = compress11(w, shift=sh_)
                          st[name + ("_base11s" if sh_ else "_base11")] = st[ck_]["base"]
                      c11_ = st[ck_]
                      uk = f"{name}_rdu11{'s' if sh_ else ''}_{WK_}_{CS_}_{WR_}"
                      if uk not in st:
                          st[uk] = c11_["units"].view(S // WR_, WR_, CS_, WK_, KU_, 1408).permute(4, 0, 2, 3, 1, 5).reshape(KU_, S * CS_ * WK_, 1408).contiguous()
                      blk_, rs_ = plan_rd11(S, KB, WK_, CS_, WR_, c11_)
                      st["plans"][key] = (blk_.to(dev), rs_)
                  elif ch[0] in ("rd", "rx"):
                      WK_, CS_ = ch[3], ch[4]''')
s = s.replace('Dense projections with losslessly compressed weights (v72)', 'Dense projections with losslessly compressed weights (v74)')
open(root + out, 'w').write(s)
print("v74: F11 rd candidates")
