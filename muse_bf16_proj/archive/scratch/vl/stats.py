# Entropy of the BF16 weight fields (Gaussian std 1/sqrt(K), as reference.py) and of 4-tuples of half-exponent classes.
import torch, math, collections, sys
torch.manual_seed(0)
def ent(cnt):
    p = cnt.double() / cnt.sum(); p = p[p > 0]
    return float(-(p * p.log2()).sum())
for name, (n, k) in {"pooler": (4096, 8192), "qkv": (2304, 8192), "o": (8192, 1024), "unpooler": (8192, 4096)}.items():
    w = (torch.randn(n, k, device='cuda') / math.sqrt(k)).to(torch.bfloat16)
    u = w.view(torch.int16).int() & 0xFFFF
    exp = (u >> 7) & 0xFF
    he = (u >> 8) & 0x7F          # half exponent e7..e1
    e_cnt = torch.bincount(exp.flatten(), minlength=256)
    he_cnt = torch.bincount(he.flatten(), minlength=128)
    top = torch.argsort(he_cnt, descending=True)
    cum = he_cnt[top].cumsum(0).double() / he_cnt.sum()
    print(f"{name}: H(exp) {ent(e_cnt):.3f}  H(half-exp) {ent(he_cnt):.3f}  top half-exp classes {top[:9].tolist()} cum {[round(float(c),5) for c in cum[:9]]}")
    # class map: top-7 -> 0..6, rest -> 7 (ESC)
    cls = torch.full((128,), 7, dtype=torch.long, device='cuda'); cls[top[:7]] = torch.arange(7, device='cuda')
    c = cls[he.flatten().long()]
    t = c.view(-1, 4); tid = t[:, 0] * 512 + t[:, 1] * 64 + t[:, 2] * 8 + t[:, 3]
    tc = torch.bincount(tid, minlength=4096)
    H4 = ent(tc)
    nz = int((tc > 0).sum())
    print(f"   4-tuple entropy {H4:.3f} bits ({H4/4:.3f}/weight), distinct tuples {nz}; ESC rate {float((c==7).double().mean()):.2e}")
