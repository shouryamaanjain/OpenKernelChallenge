# D9 code layout from the standard 12-bit units: per code byte j of a 32-bit word (4 consecutive k):
# old byte = e0 | s0 << 3 | e8 << 4 | s8 << 7 (row g low nibble, row g + 8 high nibble)
# new byte = e0 | s8[(j - 1) % 4] << 3 | e8 << 4 | s0 << 7
import torch
def units_d9(units):
    u = units.clone()
    shp = u.shape
    v = u.view(-1, 1536)
    c = v[:, 1024:].contiguous().view(-1, 4).to(torch.int32)   # [words, 4 bytes]
    e0, s0, e8, s8 = c & 7, (c >> 3) & 1, (c >> 4) & 7, (c >> 7) & 1
    s8r = torch.roll(s8, shifts=1, dims=1)                    # byte j gets s8 of byte j - 1
    n = e0 | (s8r << 3) | (e8 << 4) | (s0 << 7)
    v[:, 1024:] = n.to(torch.uint8).view(-1, 512)
    return u.view(shp)
