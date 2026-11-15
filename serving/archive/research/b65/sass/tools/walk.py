import sys,collections; sys.path.insert(0,'/home/ubuntu/okc-work/serving/research/b65/sass/tools')
from blocks import *
def token_loop(ins):
    a,b=combine_range(ins)
    # per-token loop: back edge from the block holding STG.E.128
    cands=[(t,e) for (t,e,p) in loops(ins) if a<=t and e<=b and any(i['op'].startswith('STG') for i in rng(ins,t,e)) and any(i['op'].startswith('BAR.SYNC') for i in rng(ins,t,e))]
    return min(cands,key=lambda x:x[1]-x[0])
def classify(ins):
    t0,t1=token_loop(ins)
    bl=blocks(ins,t0,t1)
    # cold: ranges skipped by a forward conditional branch whose skipped range holds NANOSLEEP (retry path)
    cold=set()
    for s,e,body in bl:
        last=body[-1]
        if last['op'].startswith('BRA') and last['pred']:
            tg=target(last)
            if tg and tg>last['addr']:
                rngi=rng(ins,last['addr']+0x10,tg-0x10)
                if any(i['op'].startswith('NANOSLEEP') for i in rngi) and len(rngi)<120:
                    for i in rngi: cold.add(i['addr'])
    dep=[i['addr'] for i in rng(ins,t0,t1) if i['op'].startswith('DEPBAR')][0]
    bar=[i['addr'] for i in rng(ins,t0,t1) if i['op'].startswith('BAR.SYNC')][0]
    inner=[(t,e) for (t,e,p) in loops(ins) if t0<=t and e<t1 and (t,e)!=(t0,t1)]
    return t0,t1,bl,cold,dep,bar,inner
def walk(path,k,knext=None):
    if knext is None: knext=k
    ins=moe(path); t0,t1,bl,cold,dep,bar,inner=classify(ins)
    # loops (not retry): multiplicity
    def mult(addr,seg):
        for (t,e) in inner:
            if t<=addr<=e:
                body=rng(ins,t,e)
                if any(i['op'].startswith('NANOSLEEP') for i in body) and not any(i['op'].startswith('SHFL.BFLY') for i in body): return 0
                if any(i['op'].startswith('LDGSTS') for i in body) and seg=='a': return knext
                # route loop: peeled if same segment has route work outside this loop
                outside=[i for i in seg_instrs[seg] if not (t<=i['addr']<=e) and i['addr'] not in cold]
                peeled=(sum(i['op'].startswith('SHFL.BFLY') for i in outside)>=5) if seg=='b' else (sum(i['op'].startswith('FFMA') for i in outside)>=16)
                return max(k-(1 if peeled else 0),0)
        return 1
    seg_instrs={'a':rng(ins,t0,dep),'b':rng(ins,dep+0x10,bar-0x10),'c':[],'d':[]}
    barblk=[b for b in bl if b[0]<=bar<=b[1]][0]
    seg_instrs['b']=rng(ins,dep+0x10,barblk[0]-0x10)
    seg_instrs['c']=barblk[2]; seg_instrs['d']=rng(ins,barblk[1]+0x10,t1)
    # dep block: include rest of the DEPBAR block in a
    depblk=[b for b in bl if b[0]<=dep<=b[1]][0]
    seg_instrs['a']=rng(ins,t0,depblk[1]); seg_instrs['b']=rng(ins,depblk[1]+0x10,barblk[0]-0x10)
    res={}
    for seg,L in seg_instrs.items():
        c=collections.Counter(); n=0
        for i in L:
            if i['addr'] in cold: continue
            m=mult(i['addr'],seg) if seg in 'abd' else 1
            if m==0: continue
            n+=m
            op=i['op']
            if op.startswith('LDS') and i['pred']=='@!PT': c['dummyLDS']+=m; continue
            for kk in sorted(KEY+['F2FP','FFMA','FMUL','FADD'],key=len,reverse=True):
                if op.startswith(kk) and not (kk=='LDS' and op.startswith('LDSM')):
                    c[kk]+=m; break
        res[seg]=(n,c)
    return res
if __name__=='__main__':
    for p in sys.argv[1:]:
        for k in (1,2):
            r=walk(p,k)
            tot=sum(v[0] for v in r.values())
            print(f'{p.split("/")[-1]:22s} k={k} total={tot:4d} '+'  '.join(f'{s}={r[s][0]}' for s in 'abcd'))
            for s in 'abcd':
                print('      ',s,' '.join(f'{x}={y}' for x,y in sorted(r[s][1].items())))
