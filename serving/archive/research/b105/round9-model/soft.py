import sys; sys.path.insert(0, "/tmp/b9")
import fixes
from simalloc import *
def empty_cache(A):
    for sg, sz in list(A.segs.items()):
        bl = [(o, b) for (s, o), b in A.blocks.items() if s == sg]
        if len(bl) == 1 and bl[0][1][1]:
            o, b = bl[0]; A.free[b[2]].remove((b[0], sg, o)); del A.blocks[(sg, o)]; del A.segs[sg]; A.res -= sz
def run(chunks, mode, budget, reps=3):
    A = Alloc(); hs = {}; trims = 0; units = []
    for i, c in enumerate(chunks):
        if c[0] == "pass": units.append((list(c[4]), list(chunks[i+1][4]) if i+1 < len(chunks) and chunks[i+1][0] == "gap" else []))
    for r in range(reps):
        for pev, gev in units:
            bound = A.live + budget
            if A.res > bound: empty_cache(A); trims += 1; bound = max(bound, A.res + budget//8)
            for ev in (pev, gev):
                for a, addr, size, st in fixes.transform(ev, mode):
                    if a == "alloc":
                        hs[(r, addr)] = A.alloc(size, (st,))
                        if size >= 16*M and A.res > bound:
                            empty_cache(A); trims += 1; bound = max(bound, A.res + budget//8)
                    elif a == "free_requested" and (r, addr) in hs: A.release(hs.pop((r, addr)))
    return A, trims
d, rank = sys.argv[1], int(sys.argv[2]); ch = load(d, rank)
for soft in (10.5, 9.0, 8.25, 7.5):
    for mode in ("base", "swap"):
        A, t = run(ch, mode, int(soft*G))
        print(f"{d.split('/')[-1]} r{rank} soft:{soft} {mode:5s}: peak reserved {A.peak/G:5.2f} trims {t}")
