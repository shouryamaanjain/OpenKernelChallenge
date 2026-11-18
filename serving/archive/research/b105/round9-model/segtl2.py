import sys; sys.path.insert(0, "/tmp/b9")
from fixes import transform
from simalloc import *
d, rank, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]; ch = load(d, rank)
c = [x for x in ch if x[0] == "pass"][0]
A = Alloc(); hs = {}
for i, (a, addr, size, st) in enumerate(transform(c[4], mode)):
    if a == "alloc":
        n0 = A.nseg; hs[addr] = A.alloc(size, (st,))
        if A.nseg > n0 and size >= 200*M:
            frees = sorted([b[0] for k, b in A.blocks.items() if b[1] and b[0] >= 16*M], reverse=True)[:4]
            print(f"ev {i:5d} new seg {A.segs[A.nseg-1]/M:7.0f} for req {size/M:7.1f}; live {A.live/G:5.2f} res {A.res/G:5.2f}; free MiB {[round(f/M) for f in frees]}")
    elif a == "free_requested" and addr in hs: A.release(hs.pop(addr))
print("res", A.peak/G)
