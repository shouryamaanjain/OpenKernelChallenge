import sys; sys.path.insert(0, "/tmp/b9")
import fixes
from simalloc import *
orig = fixes.transform
def tr(ev, mode, scale=2.0):
    base, _, extra = mode.partition("+")
    out = orig(ev, base, scale)
    if extra == "r768": out = [(a, k, 1024*M if s == 768*M else s, st) for a, k, s, st in out]
    if extra == "r1536": out = [(a, k, 2048*M if s in (768*M, 1024*M) else s, st) for a, k, s, st in out]
    return out
fixes.transform = tr
d, rank = sys.argv[1], int(sys.argv[2]); ch = load(d, rank)
for only in (True, False):
    for mode in ("base", "swap", "swap+r768", "base+r768"):
        A = fixes.run(ch, mode, only)
        print(f"{d.split('/')[-1]} r{rank} {'first' if only else 'all  '}: {mode:10s} live {A.lpeak/G:5.2f} reserved {A.peak/G:5.2f} gap {(A.peak-A.lpeak)/G:4.2f}")
