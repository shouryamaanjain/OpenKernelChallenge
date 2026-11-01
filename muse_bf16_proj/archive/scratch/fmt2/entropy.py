import torch, math
torch.manual_seed(0)
K=8192
w=(torch.randn(4096*2048)/math.sqrt(K)).to(torch.bfloat16)
u=w.view(torch.int16).to(torch.int32)&0xFFFF
e=(u>>7)&0xFF
m=u&0x7F
s=u>>15
def H(t):
    vals,c=torch.unique(t,return_counts=True)
    p=c.double()/c.sum()
    return float(-(p*torch.log2(p)).sum())
print("H(exp)",H(e),"H(mant)",H(m),"H(sign)",H(s),"H(exp,mant)",H(e*128+m),"H(full)",H(u))
vals,c=torch.unique(e,return_counts=True)
p=c.double()/c.sum()
for v,pp in zip(vals.tolist(),p.tolist()):
    if pp>1e-7: print(v,f"{pp:.7f}")
ps=sorted(zip(vals.tolist(),p.tolist()))
for wdt in [2,3,4,6,7,8,15,16]:
    bb=0
    for i in range(len(ps)):
        cov=sum(pp for v,pp in ps if ps[i][0]<=v<ps[i][0]+wdt)
        bb=max(bb,cov)
    print("window",wdt,"esc frac",1-bb)
