import math, itertools
# exact-ish exponent distribution of bf16(N(0, 1/K)) via the normal CDF over binades (RNE rounding ignored at edges)
K=8192; s=1/math.sqrt(K)
def Phi(x): return 0.5*(1+math.erf(x/math.sqrt(2)))
P={}
for e in range(80,135):
    lo=2.0**(e-127); hi=2.0**(e-126)
    p=2*(Phi(hi/s)-Phi(lo/s))
    if p>0: P[e]=p
tot=sum(P.values()); P={k:v/tot for k,v in P.items()}
H=-sum(p*math.log2(p) for p in P.values())
print("H(e)=%.4f"%H)
Hh={}
for e,p in P.items(): Hh[e>>1]=Hh.get(e>>1,0)+p
print("H(h)=%.4f"%(-sum(p*math.log2(p) for p in Hh.values())))
def cover(dist,G,Bs):
    items=sorted(dist.items(),key=lambda kv:-kv[1])[:24]
    probs=[p for _,p in items]
    # enumerate G-tuples from the top-24 symbols, keep the best
    import heapq
    tup=[1.0]
    for g in range(G):
        tup=sorted((a*b for a in tup for b in probs),reverse=True)[:1<<14]
    out=[]
    for B in Bs:
        n=(1<<B)-1
        out.append((B, B/G, 1-sum(tup[:n])))
    return out
for G,Bs in [(1,[2,3,4]),(2,[5,6,7]),(3,[7,8,9]),(4,[9,10,11,12])]:
    for B,bpe,esc in cover(P,G,Bs):
        print(f"e  G={G} B={B} bits/exp={bpe:.3f} tuple-escape={esc:.5f} per-weight~{esc/G:.5f} total bits={1+7+bpe:.3f}")
for G,Bs in [(1,[1,2,3]),(2,[3,4,5]),(3,[4,5,6]),(4,[6,7,8])]:
    for B,bpe,esc in cover(Hh,G,Bs):
        print(f"h  G={G} B={B} bits/h={bpe:.3f} tuple-escape={esc:.5f} total bits={9+bpe:.3f}")
