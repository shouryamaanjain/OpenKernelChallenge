# Symbolic evaluation of a straight-line SASS region: FP dataflow of every stored value, leaves renamed canonically.
import re,sys,collections
sys.path.insert(0,'/home/ubuntu/okc-work/serving/research/b66/sass/tools')
from sass import *
def regs(args): return [a.strip() for a in args.split(',')]
class Ev:
    def __init__(s): s.R={}; s.n=0; s.sinks=[]
    def leaf(s,r):
        if r=='RZ': return ('h2',0,0)
        m=re.match(r'^-?(0x[0-9a-f]+|[0-9.eE+-]+)$',r)
        if m: return ('c',r)
        r=r.replace('.reuse','')
        neg=r.startswith('-'); r2=r.lstrip('-|').rstrip('|')
        v=s.R.get(r2) or ('in',r2)
        return ('neg',v) if neg else v
    def F(s,v):  # as float
        if v[0]=='h2':
            if v[2]==0 and v[1]!=0: return ('up',v[1])
            if v==('h2',0,0): return ('c','0')
            return ('bits',v)
        return v
    def lo(s,v):
        if v[0]=='h2': return v[2]
        if v[0]=='c': return ('clo',v[1])
        return ('lo',v)
    def hi(s,v):
        if v[0]=='h2': return v[1]
        if v[0]=='c': return ('chi',v[1])
        return ('hi',v)
    def step(s,i):
        op=i['op']; a=regs(i['args']) if i['args'] else []
        base=op.split('.')[0]
        if i['pred'] and i['pred']!='@PT': pass
        d=a[0] if a else None
        L=lambda k: s.leaf(a[k])
        if base in('FMUL','FADD','FFMA','MUFU','FSETP','FSEL','FMNMX'):
            flags=op
            if base=='FMUL': v=('fmul',flags,tuple(sorted([s.F(L(1)),s.F(L(2))],key=repr)))
            elif base=='FADD': v=('fadd',flags,tuple(sorted([s.F(L(1)),s.F(L(2))],key=repr)))
            elif base=='FFMA': v=('ffma',flags,tuple(sorted([s.F(L(1)),s.F(L(2))],key=repr)),s.F(L(3)))
            elif base=='MUFU': v=(op,s.F(L(1)))
            else: v=(op,tuple(s.F(L(k)) for k in range(1,len(a))))
            if base=='FSETP': return
            s.R[d]=v; return
        if op.startswith('F2F.BF16.F32'): s.R[d]=('h2',0,('bf16',s.F(L(1)))); return
        if op.startswith('F2FP.BF16.F32.PACK_AB'):
            A=L(1); B=L(2)
            s.R[d]=('h2', 0 if A==('h2',0,0) else ('bf16',s.F(A)), ('bf16',s.F(B))); return
        if op.startswith('IMAD.U32') and a[2]=='0x10000' and a[3]=='RZ': s.R[d]=('h2',s.lo(L(1)),0); return
        if op.startswith('SHF.L.U32') and a[2]=='0x10': s.R[d]=('h2',s.lo(L(1)),0); return
        if op.startswith('LOP3.LUT') and a[2]=='0xffff0000' and a[3]=='RZ' and a[4]=='0xc0': s.R[d]=('h2',s.hi(L(1)),0); return
        if op.startswith('PRMT'):
            x=L(1); sel=a[2]; y=L(3)
            H={'0x7632':(s.hi(y),s.hi(x)),'0x5410':(s.lo(y),s.lo(x)),'0x7610':(s.hi(y),s.lo(x)),'0x3276':(s.hi(x),s.hi(y)),'0x1054':(s.lo(x),s.lo(y)),'0x3210':(s.hi(x),s.lo(x)),'0x7654':(s.hi(y),s.lo(y))}
            if sel in H: s.R[d]=('h2',H[sel][0],H[sel][1])
            else: s.R[d]=('prmt',sel,x,y)
            return
        if op.startswith(('IMAD.MOV','MOV')): s.R[d]=L(len(a)-1); return
        if op.startswith('CS2R') and len(a)>1 and a[1]=='SRZ':
            k=int(d[1:]); s.R[d]=('h2',0,0)
            if '.32' not in op: s.R[f'R{k+1}']=('h2',0,0)
            return
        if op.startswith(('LDS','LDG','LDC','LDSM')) and not op.startswith(('LDGSTS','LDGDEPBAR')) and d and re.match(r'^R\d+$',d):
            s.n+=1
            if '.128' in op or '.64' in op:
                k=int(d[1:]); w=4 if '.128' in op else 2
                for t in range(w): s.R[f'R{k+t}']=('ld',s.n,t)
            else: s.R[d]=('ld',s.n,0)
            return
        if op.startswith('SHFL'):
            s.R[d if d!='PT' else a[1]]=('shfl',op,s.F(L(2)) if a[0]=='PT' else s.F(L(1)))
            if a[0]=='PT': s.R[a[1]]=('shfl',op,s.F(L(2)))
            return
        if op.startswith(('STS','STG','ST.','STL')):
            w=L(len(a)-1)
            if '.U16' in op: s.sinks.append((op,('st16',s.lo(w))))
            else: s.sinks.append((op,('st',s.F(w))))
            return
        if d and re.match(r'^U?R\d+$',d): s.R[d]=('op',op)
def canon(e,m=None):
    if m is None: m={}
    if isinstance(e,tuple):
        if e and e[0]=='in':
            if e[1] not in m: m[e[1]]=f'x{len(m)}'
            return ('in',m[e[1]])
        if e and e[0]=='ld': 
            key=('ld',e[1])
            if key not in m: m[key]=f'L{len(m)}'
            return ('ld',m[key],e[2])
        return tuple(canon(x,m) for x in e)
    return e
def depth_str(e):
    return repr(e)
def sinks(ins,a,b):
    E=Ev()
    for i in rng(ins,a,b): E.step(i)
    return [ (op,canon(v)) for op,v in E.sinks]
