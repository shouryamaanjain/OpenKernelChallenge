import sys; sys.path.insert(0, "/tmp/b9")
import fixes, simalloc
from simalloc import *
PRIV = set()
orig_alloc = simalloc.Alloc.alloc
def alloc(self, size, key):
    if size in PRIV: key = key + ("priv",)
    return orig_alloc(self, size, key)
simalloc.Alloc.alloc = alloc
d, rank = sys.argv[1], int(sys.argv[2]); ch = load(d, rank)
for only in (True, False):
    for mode, priv in (("swap", ()), ("swap", (1024*M,)), ("base", (1024*M,)), ("swap", (2048*M,)), ("swap", (768*M,))):
        PRIV.clear(); PRIV.update(priv)
        A = fixes.run(ch, mode, only)
        print(f"{d.split('/')[-1]} r{rank} {'first' if only else 'all  '}: {mode}+priv{[p//M for p in priv]} live {A.lpeak/G:5.2f} reserved {A.peak/G:5.2f}")
