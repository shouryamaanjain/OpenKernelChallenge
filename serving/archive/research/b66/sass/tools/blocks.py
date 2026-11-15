import sys,re,collections; sys.path.insert(0,'/home/ubuntu/okc-work/serving/research/b65/sass/tools')
from sass import *
def moe(path):
    if path.endswith('.moe.sass'): return parse(path)
    out=path.replace('.sass','.moe.sass'); on=False; L=[]
    for l in open(path):
        if 'Function :' in l: on='moe_kernel' in l
        if on: L.append(l)
    open(out,'w').write(''.join(L)); return parse(out)
def combine_range(ins):
    dealloc=[i['addr'] for i in ins if i['op'].startswith('USETMAXREG.DEALLOC')][0]
    cl=[(t,e) for (t,e,p) in loops(ins) if e<dealloc and any(i['op'].startswith('HGMMA') for i in rng(ins,t,e))]
    return max(e for t,e in cl)+0x10, dealloc
def blocks(ins,a,b):
    reg=rng(ins,a,b); starts={a}
    for i in reg:
        t=target(i)
        if i['op'].startswith(('BRA','EXIT','RET','BRX','CALL')) and not i['op'].startswith('BRA.DIV'):
            starts.add(i['addr']+0x10)
        if i['op'].startswith('BRA') and t is not None and a<=t<=b: starts.add(t)
    starts=sorted(s for s in starts if a<=s<=b)
    bl=[]
    for k,s in enumerate(starts):
        e=starts[k+1]-0x10 if k+1<len(starts) else b
        body=rng(ins,s,e)
        if body: bl.append((s,e,body))
    return bl
KEY=['LDS','STS','LDG','STG','LDGSTS','LDGDEPBAR','DEPBAR','SHFL','VOTE','BAR','MUFU','IMAD.WIDE','S2R','NANOSLEEP','F2FP','FLO','LDC','LDL']
def summ(body):
    c=collections.Counter()
    for i in body:
        op=i['op']
        if op.startswith('LDS') and i['pred']=='@!PT': continue
        for k in sorted(KEY,key=len,reverse=True):
            if op.startswith(k) and not (k=='LDS' and op.startswith('LDSM')):
                c[k]+=1; break
    return c
if __name__=='__main__':
    ins=moe(sys.argv[1]); a,b=combine_range(ins)
    for s,e,body in blocks(ins,a,b):
        last=body[-1]; br=last['text'] if last['op'].startswith(('BRA','EXIT')) else ''
        c=summ(body)
        print(f'{s:06x}-{e:06x} n={len(body):3d} '+' '.join(f'{k}={v}' for k,v in c.items())+(f'   [{br}]' if br else ''))
