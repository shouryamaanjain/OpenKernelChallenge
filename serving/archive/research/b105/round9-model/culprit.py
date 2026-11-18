import sys; sys.path.insert(0, "/tmp/b9")
from simalloc import *
d, rank = sys.argv[1], int(sys.argv[2]); ch = load(d, rank)
c = [x for x in ch if x[0] == "pass"][0]; ev = c[4]
# free event index per addr after each alloc
A = Alloc(); hs = {}; meta = {}
freeat = {}
pending = {}
for i, (a, addr, size, st, _p) in enumerate(ev):
    if a == "alloc": pending[addr] = i
    elif a == "free_requested" and addr in pending: freeat[pending.pop(addr)] = i
ex = {}; liveex = 0; mx = 0
for i, (a, addr, size, st, _p) in enumerate(ev):
    if a == "alloc":
        s2 = int(size*2) if size >= 262144 else size
        n0 = A.nseg; h = A.alloc(s2, (st,)); hs[addr] = h; meta[h] = (i, s2, freeat.get(i, -1))
        if s2 not in (2048*M, 1024*M): ex[addr] = s2; liveex += s2; mx = max(mx, liveex)
        if A.nseg > n0 and s2 >= 1024*M and i > 1000:
            for sg in range(A.nseg):
                if A.segs[sg] == 2048*M:
                    occ = [(o//M, meta.get((sg, o))) for (s, o), b in A.blocks.items() if s == sg and not b[1]]
                    print(f"ev {i}: seg {sg} occupants (offset MiB, (alloc ev, size MiB, free ev)):", [(o, (m[0], round(m[1]/M), m[2])) for o, m in occ if m])
    elif a == "free_requested" and addr in hs:
        A.release(hs.pop(addr))
        if addr in ex: liveex -= ex.pop(addr)
print("max live excluding the 2048/1024 pair: %.2f GiB" % (mx / G))
