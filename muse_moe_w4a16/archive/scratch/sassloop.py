import re, sys, collections
L=open(sys.argv[1]).read().splitlines()
pat=sys.argv[2]; lo_line=int(sys.argv[3]); hi_line=int(sys.argv[4])
ins=[]
for i,l in enumerate(L):
    m=re.match(r'\s*/\*([0-9a-f]+)\*/\s+(@!?U?P[T\d]+\s+)?([A-Z][A-Za-z0-9_.]*)(.*)',l)
    if m: ins.append((i+1,int(m.group(1),16),m.group(3),m.group(4)))
idx=[k for k,(i,a,o,r) in enumerate(ins) if o.startswith(pat) and lo_line<=i<=hi_line]
print('n', len(idx), 'addr', hex(ins[idx[0]][1]), '..', hex(ins[idx[-1]][1]))
lo,hi=max(0,idx[0]-400), min(len(ins),idx[-1]+200)
loops=[]
for k in range(lo,hi):
    i,a,o,r=ins[k]
    if o.startswith('BRA'):
        m=re.search(r'0x([0-9a-f]+)',r)
        if m and int(m.group(1),16)<a: loops.append((int(m.group(1),16),a,i))
for t,a,i in loops: print('back-edge', hex(a), '->', hex(t), 'span', (a-t)//16, 'instr', 'line', i)
# the innermost loop containing the most HGMMAs
best=None
for t,a,i in loops:
    n=sum(1 for k in idx if t<=ins[k][1]<=a)
    if n and (best is None or (a-t) < best[1]-best[0]): best=(t,a,n)
if best:
    t,a,n=best
    body=[o for (i,ad,o,r) in ins if t<=ad<=a]
    c=collections.Counter(o.split('.')[0] for o in body)
    print('innermost loop', hex(t), hex(a), 'instr', len(body), 'hgmma/hmma', n)
    print(sorted(c.items(), key=lambda x:-x[1])[:30])
