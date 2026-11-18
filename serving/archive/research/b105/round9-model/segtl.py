import sys; sys.path.insert(0, "/tmp/b9")
from simalloc import *
d, rank = sys.argv[1], int(sys.argv[2]); ch = load(d, rank)
c = [x for x in ch if x[0] == "pass"][0]
A = Alloc(); hs = {}; info = {}
orig = A.alloc
for i, (action, addr, size, stream, _p) in enumerate(c[4]):
    if action == "alloc":
        s2 = int(size*2) if size >= 262144 else size
        n0 = A.nseg; hs[addr] = A.alloc(s2, (stream,)); info[hs[addr]] = (i, s2)
        if A.nseg > n0 and s2 >= 16*M:
            frees = sorted([b[0] for k, b in A.blocks.items() if b[1] and b[0] >= 16*M], reverse=True)[:4]
            print(f"ev {i:5d} new seg {A.segs[A.nseg-1]/M:7.0f} MiB for req {s2/M:7.1f}; live {A.live/G:5.2f} res {A.res/G:5.2f}; largest free blocks MiB {[round(f/M) for f in frees]}")
    elif action == "free_requested" and addr in hs:
        A.release(hs.pop(addr))
# segments at end with their blocks
print("final segments:")
for sg, sz in A.segs.items():
    bl = sorted((o, b[0], b[1]) for (s, o), b in A.blocks.items() if s == sg)
    if sz >= 64*M: print(f" seg {sg} {sz/M:.0f} MiB: " + " ".join(f"{'.' if fr else '#'}{b/M:.0f}" for o, b, fr in bl))
