import sys; sys.path.insert(0, "/tmp/b9")
from simalloc import *
def transform(ev, mode, scale=2.0):
    """Return list of (action, key, size, stream) after the fix; key unique per allocation."""
    out = []; ev = list(ev); n = len(ev)
    S = lambda s: int(s*scale) if s >= 262144 else s
    if mode in ("swap", "merge", "swapall"):
        i = 0; alias = {}
        while i < n:
            a = ev[i]
            if a[0] == "alloc" and S(a[2]) == 1024*M:
                j = next((k for k in range(i+1, min(n, i+6)) if ev[k][0] == "alloc" and S(ev[k][2]) == 2048*M), None)
                if j is not None:
                    b = ev[j]
                    if mode == "swap":
                        out.append(("alloc", b[1], S(b[2]), b[3])); out += [("x",) + tuple(e[1:2]) if False else e for e in []]
                        out += [(e[0], e[1], S(e[2]), e[3]) for e in ev[i+1:j]]
                        out.append(("alloc", a[1], S(a[2]), a[3])); i = j + 1; continue
                    if mode == "merge":
                        out.append(("alloc", a[1], 3072*M, a[3])); out += [(e[0], e[1], S(e[2]), e[3]) for e in ev[i+1:j]]
                        alias[b[1]] = a[1]; i = j + 1; continue
            if mode == "merge" and a[0] == "free_requested":
                if a[1] in alias.values() and a[1] not in alias:  # the 1024's free: defer to the 2048's
                    i += 1; continue
                if a[1] in alias: out.append(("free_requested", alias.pop(a[1]), 0, a[3])); i += 1; continue
            out.append((a[0], a[1], S(a[2]), a[3])); i += 1
        return out
    return [(e[0], e[1], S(e[2]), e[3]) for e in ev]
def run(chunks, mode, only_first):
    A = Alloc(); hs = {}; held = {}
    units = []
    for i, c in enumerate(chunks):
        if c[0] != "pass": continue
        units.append((list(c[4]), list(chunks[i+1][4]) if i+1 < len(chunks) and chunks[i+1][0] == "gap" else []))
        if only_first: break
    for pev, gev in units:
        for part, ev in (("pass", pev), ("gap", gev)):
            if part == "gap" and mode == "holdpass":
                for k in list(held): A.release(held.pop(k))
            for a, addr, size, st in transform(ev, mode):
                if a == "alloc":
                    if mode in ("holdpass", "holdall") and size in (1024*M, 2048*M):
                        if size not in held: held[size] = A.alloc(size, (st,))
                        hs[addr] = None; continue
                    hs[addr] = A.alloc(size, (st,))
                elif a == "free_requested" and addr in hs:
                    h = hs.pop(addr)
                    if h is not None: A.release(h)
    return A
if __name__ == "__main__":
    d, rank = sys.argv[1], int(sys.argv[2]); ch = load(d, rank)
    for only in (True, False):
        for mode in ("base", "swap", "merge", "holdpass", "holdall"):
            A = run(ch, mode, only)
            print(f"{d.split('/')[-1]} r{rank} {'first pass' if only else 'all 13 passes, recorded order, no trims'}: {mode:9s} live peak {A.lpeak/G:5.2f} reserved {A.peak/G:5.2f} gap {(A.peak-A.lpeak)/G:4.2f}")
