import sys,re,collections; sys.path.insert(0,'/home/ubuntu/okc-work/serving/research/b66/jit/tools')
from lwalk import parse
def region(path,kern,a,b,show=('LDS','STS','LDSM','STSM','LDGSTS','LDL','STL','ATOMS'),w64=True,allops=False):
    ks,labs=parse(path)
    k=[x for x in ks if kern in x][0]; ins=[i for i in ks[k] if a<=i['addr']<=b]
    c=collections.Counter(i['op'].split('.')[0] for i in ins)
    print(f'--- {kern} {a:05x}-{b:05x} n={len(ins)}  '+' '.join(f'{o}={n}' for o,n in c.most_common(18)))
    for i in ins:
        base=i['op'].split('.')[0]
        is64=any(i['op'].startswith(x) for x in ('IMAD.WIDE','LEA.HI.X','IADD3.X','SHF.L.U64','IMAD.HI'))
        if allops or base in show or (w64 and is64):
            print(f"   {i['addr']:05x} L{i['line'][1] if i['line'] else 0:<5d} {i['pred']:5s} {i['op']} {i['args']}")
if __name__=='__main__':
    region(sys.argv[1],sys.argv[2],int(sys.argv[3],16),int(sys.argv[4],16),allops=len(sys.argv)>5)
