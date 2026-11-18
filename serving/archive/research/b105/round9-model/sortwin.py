import sys; sys.path.insert(0, "/tmp/b9")
import fixes
from simalloc import *
orig = fixes.transform
def tr(ev, mode, scale=2.0):
    if mode != "sortwin": return orig(ev, mode, scale)
    S = lambda s: int(s*scale) if s >= 262144 else s
    out = []; run = []
    def flush():
        big = sorted([e for e in run if e[2] >= 16*M], key=lambda e: -e[2]); small = [e for e in run if e[2] < 16*M]
        out.extend(small + big) if False else out.extend(big + small); run.clear()
    for e in ev:
        if e[0] == "alloc": run.append((e[0], e[1], S(e[2]), e[3]))
        elif e[0] == "free_requested": flush(); out.append((e[0], e[1], S(e[2]), e[3]))
    flush(); return out
fixes.transform = tr
for t in ("mq11D", "mq9D"):
    for r in (1, 2):
        ch = load("rig/alloc/" + t, r)
        for only in (True, False):
            res = []
            for mode in ("base", "swap", "sortwin"):
                A = fixes.run(ch, mode, only); res.append(f"{mode} {A.peak/G:5.2f}")
            print(t, r, "first" if only else "all  ", " | ".join(res))
