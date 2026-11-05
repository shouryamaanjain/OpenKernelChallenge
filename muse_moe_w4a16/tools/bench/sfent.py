import torch, math, sys
sys.path.insert(0, '/work/muse_moe_w4a16')
from nvfp4 import random_weights
g = torch.Generator(device='cpu').manual_seed(5252)
p, sf, gs = random_weights(8192, 4096, generator=g, device='cpu', leading=(2,))
b = sf.view(torch.uint8).flatten().long()
h = torch.bincount(b, minlength=256).double()
pr = h / h.sum()
H = -(pr[pr > 0] * pr[pr > 0].log2()).sum().item()
print('distinct', int((h > 0).sum()), 'entropy bits', round(H, 3), 'min', b.min().item(), 'max', b.max().item())
nz = (h > 0).nonzero().flatten().tolist()
for v in nz: print(v, int(h[v]), end='; ')
print()
# fixed-length windows
for w in (16, 32):
    best = max(range(256 - w), key=lambda s: h[s:s + w].sum().item())
    print('window', w, 'start', best, 'coverage', (h[best:best + w].sum() / h.sum()).item())
c = p.flatten().long()
hc = torch.bincount(c, minlength=256).double(); pc = hc / hc.sum()
print('code byte entropy', -(pc * pc.log2()).sum().item())
