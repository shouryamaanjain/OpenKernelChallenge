import re,sys,collections
LINE=re.compile(r'^\s+/\*([0-9a-f]{4,})\*/\s+(.*?);?\s*/\*')
def parse(path):
    ins=[]
    for l in open(path):
        m=LINE.match(l)
        if not m: continue
        addr=int(m.group(1),16); body=m.group(2).strip().rstrip(';').strip()
        pred=''
        if body.startswith('@'):
            pred,body=body.split(None,1)
        parts=body.split(None,1)
        op=parts[0]; args=parts[1] if len(parts)>1 else ''
        ins.append(dict(addr=addr,pred=pred,op=op,args=args,text=(pred+' '+body).strip()))
    return ins
def cls(op):
    base=op.split('.')[0]
    if op.startswith('IMAD.WIDE'): return 'IMAD.WIDE'
    if op.startswith('IMAD.HI'): return 'IMAD.HI'
    if op.startswith('IMAD.MOV'): return 'IMAD.MOV'
    if op.startswith('IMAD.SHL'): return 'IMAD.SHL'
    if op.startswith('IMAD.IADD'): return 'IMAD.IADD'
    return base
if __name__=='__main__':
    for p in sys.argv[1:]:
        ins=parse(p)
        c=collections.Counter(cls(i['op']) for i in ins)
        print(p,len(ins))
        for k,v in sorted(c.items(),key=lambda x:-x[1]): print(f'  {k:12s}{v}')

BR=re.compile(r'(?:BRA|BRX|CALL\.REL\.NOINC|BSSY|BREAK)\b.*?(0x[0-9a-f]+)')
def target(i):
    if i['op'].startswith('BRA') or i['op'].startswith('BSSY') or i['op'].startswith('CALL'):
        m=re.search(r'(0x[0-9a-f]+)\s*$',i['args'].strip())
        if m: return int(m.group(1),16)
        m=re.search(r'`?\(?\.?L?_?x?_?(\d+)\)?', '')
    return None
def loops(ins):
    out=[]
    for i in ins:
        if i['op'].startswith('BRA'):
            t=target(i)
            if t is not None and t<=i['addr']:
                out.append((t,i['addr'],i['pred']))
    return out
def rng(ins,a,b):
    return [i for i in ins if a<=i['addr']<=b]

import difflib
def norm(i):
    # opcode + modifiers + immediates-ish, registers stripped
    a=re.sub(r'\bU?R\d+\b','R',i['args']); a=re.sub(r'\bU?P\d\b','P',a)
    return (('@' if i['pred'] else '')+i['op']+' '+a).strip()
def diffrange(A,B,ctx=0,out=None,opsonly=False):
    sa=[i['op'] if opsonly else norm(i) for i in A]; sb=[i['op'] if opsonly else norm(i) for i in B]
    sm=difflib.SequenceMatcher(None,sa,sb,autojunk=False)
    res=[]
    for tag,i1,i2,j1,j2 in sm.get_opcodes():
        if tag=='equal': continue
        res.append((tag,[A[k] for k in range(i1,i2)],[B[k] for k in range(j1,j2)]))
    return sm.ratio(),res
def show(res,f=sys.stdout,maxn=40):
    for tag,a,b in res:
        print(f'--- {tag} old{len(a)} new{len(b)}',file=f)
        for x in a[:maxn]: print(f'   - {x["addr"]:06x} {x["text"]}',file=f)
        for x in b[:maxn]: print(f'   + {x["addr"]:06x} {x["text"]}',file=f)
