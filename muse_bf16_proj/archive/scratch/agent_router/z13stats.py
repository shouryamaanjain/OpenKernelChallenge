import sys
from common import *
for seed in (None, 1, 2):
    W, w, hi, lo = weights(seed)
    for nm, t in (('hi', hi), ('lo', lo)):
        u = t.view(torch.int16).int() & 0xFFFF
        E = (u >> 8) & 0x7F
        nz = (u & 0x7FFF) != 0
        Enz = E[nz]
        print(f'seed {seed} {nm}: zeros {int((~nz).sum())}, E range [{int(Enz.min())}, {int(Enz.max())}], hist low tail', torch.bincount(Enz.flatten() - int(Enz.min()))[:6].tolist(), 'top', torch.bincount(Enz.flatten())[-3:].tolist(), flush=True)
