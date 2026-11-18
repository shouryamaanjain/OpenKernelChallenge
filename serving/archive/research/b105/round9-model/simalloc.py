"""CPU model of torch's caching allocator (large-pool best fit, split, coalesce; no release) on a rig recording."""
import bisect, collections, glob, pickle, sys
M = 2**20; G = 2**30
def load(d, rank):
    p = sorted(glob.glob(d + "/alloc-*.pkl"))[rank]; ch = []
    with open(p, "rb") as f:
        while True:
            try: ch.append(pickle.load(f))
            except EOFError: break
    return ch
class Alloc:
    def __init__(s): s.free = collections.defaultdict(list); s.segs = {}; s.blocks = {}; s.res = 0; s.peak = 0; s.nseg = 0; s.live = 0; s.lpeak = 0
    # block: (seg, off) -> [size, free, stream, pool]
    def _fl(s, key): return s.free[key]
    def alloc(s, size, key):
        if size <= M: size = (size + 511)//512*512; seg_sz = 2*M; key = key + ("small",)
        else:
            size = (size + 511)//512*512; seg_sz = 20*M if size < 10*M else (size + 2*M - 1)//(2*M)*(2*M)
        fl = s._fl(key); i = bisect.bisect_left(fl, (size, -1, -1))
        if i < len(fl):
            bsz, seg, off = fl.pop(i); rem = bsz - size
            if rem > (M if "small" not in key else 512):
                s.blocks[(seg, off)] = [size, False, key]; s.blocks[(seg, off + size)] = [rem, True, key]; bisect.insort(fl, (rem, seg, off + size))
            else: s.blocks[(seg, off)] = [bsz, False, key]; size = bsz
        else:
            seg = s.nseg; s.nseg += 1; s.segs[seg] = seg_sz; s.res += seg_sz; s.peak = max(s.peak, s.res); off = 0
            s.blocks[(seg, 0)] = [size, False, key]
            if seg_sz - size > 0: s.blocks[(seg, size)] = [seg_sz - size, True, key]; bisect.insort(fl, (seg_sz - size, seg, size))
            elif seg_sz < size: raise SystemExit("bad")
        s.live += s.blocks[(seg, off)][0]; s.lpeak = max(s.lpeak, s.live)
        return (seg, off)
    def release(s, h):
        b = s.blocks[h]; seg, off = h; key = b[2]; fl = s._fl(key); b[1] = True; s.live -= b[0]
        # merge with next
        nxt = (seg, off + b[0])
        if nxt in s.blocks and s.blocks[nxt][1]:
            nb = s.blocks.pop(nxt); fl.remove((nb[0], seg, nxt[1])); b[0] += nb[0]
        # merge with prev
        prev = [k for k in (s.prevmap(seg, off),) if k]
        if prev:
            pk = prev[0]; pb = s.blocks[pk]
            if pb[1]:
                fl.remove((pb[0], seg, pk[1])); pb[0] += b[0]; del s.blocks[h]; b = pb; h = pk
        bisect.insort(fl, (b[0], seg, h[1]))
    def prevmap(s, seg, off):
        # linear scan over blocks of the segment (segments are few)
        best = None
        for (sg, o), b in s.blocks.items():
            if sg == seg and o < off and o + b[0] == off: return (sg, o)
        return None
def run(chunks, variant, only_first=False, scale=2.0):
    A = Alloc(); hs = {}; persist = {}
    units = []
    for i, c in enumerate(chunks):
        if c[0] != "pass": continue
        ev = list(c[4]) + (list(chunks[i+1][4]) if i+1 < len(chunks) and chunks[i+1][0] == "gap" else [])
        units.append((c[1], ev))
        if only_first: break
    for rows, ev in units:
        for action, addr, size, stream, _p in ev:
            if action == "alloc":
                s2 = int(size*scale) if size >= 262144 else size
                key = (stream,)
                if variant.get("pool_ge") and s2 >= variant["pool_ge"]*M: key = (stream, "priv")
                if variant.get("round_mid") and 200*M <= s2 < 2000*M and round(s2/M) not in (256, 768, 1024):
                    g = variant["round_mid"]*M; s2 = (s2 + g - 1)//g*g
                hs[addr] = A.alloc(s2, key)
            elif action == "free_requested" and addr in hs:
                A.release(hs.pop(addr))
    return A
if __name__ == "__main__":
    d, rank = sys.argv[1], int(sys.argv[2]); ch = load(d, rank)
    vs = {"base": {}, "priv>=1024": {"pool_ge": 1000}, "priv>=768": {"pool_ge": 700}, "priv>=240": {"pool_ge": 230},
          "round128": {"round_mid": 128}, "priv>=1024+round128": {"pool_ge": 1000, "round_mid": 128}}
    for only in (True, False):
        for name, v in vs.items():
            A = run(ch, v, only_first=only)
            print(f"{d.split('/')[-1]} r{rank} {'first pass' if only else 'all passes'} {name:22s} live peak {A.lpeak/G:5.2f} reserved peak {A.peak/G:5.2f} gap {(A.peak-A.lpeak)/G:4.2f} segs {A.nseg}")
