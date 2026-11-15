# shared-memory wavefront counter: width in bytes per lane; quarter-warp phases for 16 B, half-warp for 8 B
def wavefronts(addrs, width):
    lanes=[(l,a) for l,a in enumerate(addrs) if a is not None]
    phase = {16:8, 8:16}.get(width,32)
    total=0
    for p0 in range(0,32,phase):
        words={}
        for l,a in lanes:
            if p0<=l<p0+phase:
                for w in range(max(1,width//4)):
                    word=(a//4)+w
                    words.setdefault(word%32,set()).add(word)
        total+=max((len(s) for s in words.values()),default=0)
    return total
def ideal(n_active,width):
    return max(1,-(-n_active*max(width,4)//128))
