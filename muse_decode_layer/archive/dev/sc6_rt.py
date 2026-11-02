import torch, re, sys
src = open("sub_v403.py").read()
ns = {"torch": torch, "LOCAL_EXPERTS": 32}
for name in ("_sc6_v", "_sc6_gran", "_sc6_quad"):
    m = re.search(r"^def " + name + r"\(.*?(?=^def |\Z)", src, re.S | re.M)
    exec(m.group(0), ns)
g = torch.Generator().manual_seed(1)
N = 4000
# random GRANs: codes random, scale bytes in {0} U [192, 255]
x = torch.randint(0, 256, (N, 1152), generator=g, dtype=torch.int32).to(torch.uint8)
sb = torch.randint(192, 256, (N, 128), generator=g, dtype=torch.int32)
sb[torch.rand((N, 128), generator=g) < 0.05] = 0
x[:, 1024:] = sb.to(torch.uint8)
p = ns["_sc6_gran"](x)
assert p.shape[-1] == 1120 and torch.equal(p[:, :1024], x[:, :1024])
def u32(t, off):  # little-endian word at byte offset off (per row)
    t = t.long()
    return t[:, off] | (t[:, off + 1] << 8) | (t[:, off + 2] << 16) | (t[:, off + 3] << 24)
def rotl(w, n):
    n = n & 31
    return ((w << n) | (w >> (32 - n))) & 0xFFFFFFFF if n else w
bad = 0
for lane in range(32):
    wl = u32(p, 1024 + (lane >> 1) * 4); wh = u32(p, 1088 + (lane >> 2) * 4)
    t = ((wl >> ((lane & 1) * 4)) & 0x0F0F0F0F) | (rotl(wh, 4 - 2 * (lane & 3)) & 0x30303030)
    orig = u32(x, 1024 + lane * 4)
    for i in range(4):
        v = (t >> (8 * i)) & 0xFF; b = (orig >> (8 * i)) & 0xFF
        exp = torch.where(b == 0, torch.zeros_like(b), b - 192)
        bad += int((v != exp).sum())
print("gran mismatches", bad)
# quads
xq = torch.randint(0, 256, (N, 576), generator=g, dtype=torch.int32).to(torch.uint8)
sq = torch.randint(192, 256, (N, 64), generator=g, dtype=torch.int32); sq[torch.rand((N, 64), generator=g) < 0.05] = 0
xq[:, 512:] = sq.to(torch.uint8)
pq = ns["_sc6_quad"](xq)
assert pq.shape[-1] == 560 and torch.equal(pq[:, :512], xq[:, :512])
badq = 0
for lane in range(32):
    wl = u32(pq, 512 + (lane >> 2) * 4); wh = u32(pq, 544 + (lane >> 3) * 4)
    t = ((wl >> (((lane >> 1) & 1) * 16 + (lane & 1) * 4)) & 0x0F0F) | (rotl(wh, 4 - 16 * ((lane >> 2) & 1) - 2 * (lane & 3)) & 0x3030)
    o = xq[:, 512 + 2 * lane].long() | (xq[:, 513 + 2 * lane].long() << 8)
    for i in range(2):
        v = (t >> (8 * i)) & 0xFF; b = (o >> (8 * i)) & 0xFF
        exp = torch.where(b == 0, torch.zeros_like(b), b - 192)
        badq += int((v != exp).sum())
print("quad mismatches", badq)
# scale2 equivalence: old(b) == new(v) for b >= 192
for b in range(192, 256):
    old = (b * 0x00100010 + 0x70007000) & 0xFFFFFFFF
    new = ((b - 192) * 0x00100010 + 0x7C007C00) & 0xFFFFFFFF
    assert old == new, b
print("scale2 ok")
