import sys,re,collections; sys.path.insert(0,'/home/ubuntu/okc-work/serving/research/b64/sass/tools')
from sass import *
def ext(p,o):
    txt=open(p).read().split('\n'); out=[];on=False
    for l in txt:
        if 'Function :' in l: on='moe_kernel' in l
        if on: out.append(l)
    open(o,'w').write('\n'.join(out))
def combine_loops(ins):
    dealloc=[i['addr'] for i in ins if i['op'].startswith('USETMAXREG.DEALLOC')][0]
    cl=[(t,e) for (t,e,p) in loops(ins) if e<dealloc and any(i['op'].startswith('HGMMA') for i in rng(ins,t,e))]
    cend=max(e for t,e in cl)
    out=[]
    for (t,e,p) in loops(ins):
        if cend<t<dealloc:
            body=rng(ins,t,e); cc=collections.Counter(cls(i['op']) for i in body)
            out.append((t,e,len(body),' '.join(f'{k}={cc[k]}' for k in ['LDL','SHFL','VOTE','IMAD.WIDE','LDS','LDG','LDGSTS','FLO'] if cc[k])))
    return cend,dealloc,out
if __name__=='__main__':
    for f in sys.argv[1:]:
        if f.endswith('.sass') and not f.endswith('.moe.sass') and '/build/' in f:
            ext(f,f.replace('.sass','.moe.sass')); f=f.replace('.sass','.moe.sass')
        ins=parse(f); c,d,out=combine_loops(ins)
        print('==',f,'total',len(ins),'combine region',len(rng(ins,c+0x10,d-0x10)))
        for o in out[:6]: print('   ',hex(o[0]),o[2],o[3])
