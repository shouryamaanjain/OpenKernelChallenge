# Parse nvdisasm -g output; per kernel: loops (back edges), smem/local ops and 64-bit address math inside each loop,
# with the source line of every instruction.
import re,sys,collections
FN=re.compile(r'^\.text\.(\S+):')
LN=re.compile(r'//## File "(.*?)", line (\d+)')
INS=re.compile(r'^\s+/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;\s*$')
LBL=re.compile(r'^(\.L_x_\d+):')
def parse(path):
    ks=collections.OrderedDict(); cur=None; line=None; labels={}
    for l in open(path):
        m=FN.match(l)
        if m: cur=m.group(1); ks[cur]=[]; labels[cur]={}; pending=[]; continue
        if cur is None: continue
        m=LN.search(l)
        if m: line=(m.group(1).split('/')[-1],int(m.group(2))); continue
        m=LBL.match(l)
        if m: pending.append(m.group(1)); continue
        m=INS.match(l)
        if m:
            a=int(m.group(1),16); body=m.group(2)
            for p in pending: labels[cur][p]=a
            pending=[]
            pred=''
            if body.startswith('@'): pred,body=body.split(None,1)
            op=body.split()[0]; args=body[len(op):].strip()
            ks[cur].append(dict(addr=a,pred=pred,op=op,args=args,line=line))
    return ks,labels
def loops(ins,lab):
    out=[]
    for i in ins:
        if i['op'].startswith('BRA'):
            m=re.search(r'\(?(\.L_x_\d+)\)?',i['args'])
            t=lab.get(m.group(1)) if m else None
            if t is not None and t<=i['addr']: out.append((t,i['addr']))
    return sorted(set(out))
SMEM=('LDS','STS','LDSM','STSM','LDGSTS','ATOMS','LDL','STL','LD.','ST.')
W64=('IMAD.WIDE','LEA.HI.X','IADD3.X','SHF.L.U64','IADD.64','IMAD.HI','LOP3.LUT.64')
def rng(ins,a,b): return [i for i in ins if a<=i['addr']<=b]
if __name__=='__main__':
    path=sys.argv[1]; want=sys.argv[2] if len(sys.argv)>2 else ''
    ks,labs=parse(path)
    for k,ins in ks.items():
        if want and want not in k: continue
        print(f'=== {k}  ninstr={len(ins)}')
        for (t,e) in loops(ins,labs[k]):
            body=rng(ins,t,e)
            lines=sorted(set(i['line'][1] for i in body if i['line']))
            sm=[i for i in body if i['op'].split('.')[0] in ('LDS','STS','LDSM','STSM','LDGSTS','ATOMS','LDL','STL') ]
            w=[i for i in body if any(i['op'].startswith(x) for x in W64)]
            print(f'  loop {t:05x}-{e:05x} n={len(body)} src {lines[0] if lines else "?"}-{lines[-1] if lines else "?"} smem={len(sm)} w64={len(w)}')
            c=collections.Counter((i['op'],i['line'][1] if i['line'] else 0) for i in sm)
            for (op,ln),n in sorted(c.items(),key=lambda x:x[0][1]): print(f'      {op:28s} L{ln:<5d} x{n}')
            c=collections.Counter((i['op'],i['line'][1] if i['line'] else 0) for i in w)
            for (op,ln),n in sorted(c.items(),key=lambda x:x[0][1]): print(f'      w64 {op:24s} L{ln:<5d} x{n}')
