import sys,collections; sys.path.insert(0,'/home/ubuntu/okc-work/serving/research/b67/sass/tools')
from sass import *
from symb import Ev
def shape(e):
    if not isinstance(e,tuple) or not e: return e
    k=e[0]
    if k=='in': return ('L','in')
    if k=='ld': return ('L','ld',e[2])
    if k in('fmul','fadd'): return (k,e[1],tuple(sorted((shape(x) for x in e[2]),key=repr)))
    if k=='ffma': return (k,e[1],tuple(sorted((shape(x) for x in e[2]),key=repr)),shape(e[3]))
    return tuple(shape(x) for x in e)
def run(ins,seq):
    E=Ev()
    for a,b in seq:
        for i in rng(ins,a,b): E.step(i)
    return [(op.split('.')[0], shape(v)) for op,v in E.sinks]
def topw_norm(e):
    # coef = topw * rsqrt(...): topw is a carried register (old) or a shared-memory load (new): one leaf kind
    if not isinstance(e,tuple) or not e: return e
    if e[0]=='fmul':
        ops=list(e[2])
        if any(isinstance(o,tuple) and o and o[0]=='MUFU.RSQ' for o in ops):
            ops=[('L','topw') if (isinstance(o,tuple) and o and o[0]=='L') else topw_norm(o) for o in ops]
            return ('fmul',e[1],tuple(sorted(ops,key=repr)))
    return tuple(topw_norm(x) for x in e)
import sys as _s
_s.path.insert(0,'/home/ubuntu/okc-work/serving/research/b67/sass/tools')
from blocks import combine_range, blocks
def auto_path(ins,k):
    a,b=combine_range(ins); bl=blocks(ins,a,b)
    ops=lambda body,p: any(i['op'].startswith(p) for i in body)
    # pass-1 body: block with 5 SHFL.BFLY and an STS, ending in a backward branch (the route loop)
    B=[x for x in bl if sum(i['op'].startswith('SHFL.BFLY') for i in x[2])==5 and ops(x[2],'STS')][0]
    tgt=target(B[2][-1]); H=[x for x in bl if x[0]==tgt][0]          # loop head (sentinel check)
    after=[x for x in bl if x[0]>B[1]]
    BAR=[x for x in after if ops(x[2],'BAR.SYNC')][0]
    C=[x for x in after if x[0]>BAR[1] and ops(x[2],'MUFU.RSQ')][0]
    P2=[x for x in after if x[0]>C[1] and ops(x[2],'SHFL.IDX') and sum(i['op'].startswith('FFMA') for i in x[2])>=16][0]
    Z=[x for x in after if C[1]<x[0]<P2[0]]
    ST=[x for x in after if x[0]>P2[1] and ops(x[2],'STG')][0]
    seq=[(H[0],H[1]),(B[0],B[1])]*k+[(BAR[0],BAR[1]),(C[0],C[1])]+[(x[0],x[1]) for x in Z]+[(P2[0],P2[1])]*k+[(ST[0],ST[1])]
    return seq
def compare(pa,pb,ks=range(1,9)):
    A=parse(pa); B_=parse(pb); out=[]
    for k in ks:
        sa=[(o,topw_norm(v)) for o,v in run(A,auto_path(A,k))]; sb=[(o,topw_norm(v)) for o,v in run(B_,auto_path(B_,k))]
        out.append((k,len(sa),collections.Counter(map(repr,sa))==collections.Counter(map(repr,sb))))
    return out
