import sys,re,collections; sys.path.insert(0,'/home/ubuntu/okc-work/serving/research/b66/sass/tools')
from sass import *
SM=re.compile(r'^(LDS|STS|LDSM|STSM|ATOMS|LDGSTS|HGMMA|UTMALDG|UBLKCP|SYNCS|LDL|STL|REDS)')
def smem_ops(body):
    c=collections.Counter()
    for i in body:
        op=i['op']
        if i['pred']=='@!PT': continue
        if SM.match(op):
            key=op
            key=re.sub(r'\.(E|BYPASS|CONSTANT|STRONG\.\w+|64x\d+x16|F32\.BF16)','',key)
            c[key]+=1
    return c
def hot_loops(ins):
    out=[]
    for (t,e,p) in loops(ins):
        body=rng(ins,t,e)
        ops=[i['op'] for i in body]
        has=lambda k: any(o.startswith(k) for o in ops)
        n=len(body)
        if n>2500: continue
        tag=None
        if has('HGMMA'): tag='W stage (HGMMA)'
        elif has('HMMA') and has('LDSM'): tag='W stage nv16 (HMMA+LDSM)'
        elif has('HMMA') and has('LDG'): tag='A run (load_b+stage_mma)'
        elif has('HMMA'): tag='A stage_mma'
        elif has('MUFU') and has('STS') and has('F2FP'): tag='epilogue_w13c'
        elif has('F2FP') and has('STG') and not has('MUFU') and not has('SHFL'): tag='epilogue_wc'
        elif has('UTMALDG'): tag='producer'
        elif has('UBLKCP') or (has('LDGSTS') and not has('SHFL')): tag='loader/touch'
        elif has('NANOSLEEP') and has('STG'): tag='helper'
        elif has('LDS.128') and has('STG.E.128') and n<40: tag='W13 tile copy-out'
        elif has('ATOMG') and has('F2FP'): tag='reducer(+A epilogue)'
        elif has('STG.E.128') and has('LDG.E.128') and n<300: tag='pack_item'
        if tag: out.append((tag,t,e,n,smem_ops(body)))
    return out
if __name__=='__main__':
    for p in sys.argv[1:]:
        ins=parse(p)
        print('==',p,len(ins))
        for tag,t,e,n,c in hot_loops(ins):
            print(f'  {tag:28s} {t:06x}-{e:06x} n={n:4d} '+' '.join(f'{k}={v}' for k,v in sorted(c.items())))
