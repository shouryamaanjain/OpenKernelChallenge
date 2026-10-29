import torch
def d9_units(w, WK):
    N, K = w.shape; S, KB = N // 16, K // 64; KU = KB // WK
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hb, lb = u >> 8, u & 0xFF
    e7, sign = hb & 0x7F, hb >> 7
    cnt = torch.bincount(e7.flatten(), minlength=128).cpu()
    base = int(torch.stack([cnt[b:b + 8].sum() for b in range(121)]).argmax())
    e3 = (e7 - base).clamp(0, 7)
    code = (sign << 3) | e3
    lb5 = lb.view(S, 16, KB, 4, 16); c5 = code.view(S, 16, KB, 4, 16)
    p0 = lb5[:, 0:8].permute(0, 2, 1, 3, 4); p1 = lb5[:, 8:16].permute(0, 2, 1, 3, 4)
    p2 = (c5[:, 0:8] | (c5[:, 8:16] << 4)).permute(0, 2, 1, 3, 4)
    units = torch.stack([p0, p1, p2], dim=2).contiguous().to(torch.uint8).view(S, KB, 1536)
    v = units.view(-1, 1536)
    c = v[:, 1024:].contiguous().view(-1, 4).to(torch.int32)
    e0, s0, e8, s8 = c & 7, (c >> 3) & 1, (c >> 4) & 7, (c >> 7) & 1
    v[:, 1024:] = (e0 | (torch.roll(s8, shifts=1, dims=1) << 3) | (e8 << 4) | (s0 << 7)).to(torch.uint8).view(-1, 512)
    st = units.view(S, WK, KU, 1536).permute(2, 0, 1, 3).contiguous()
    base4 = base * 0x01010101
    return st, base4

