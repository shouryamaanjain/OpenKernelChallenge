# variant builder: python3 tools/mk.py <name> <fix,...>   (applies fixes in order to src_wtj copy)
import sys,os,shutil
name=sys.argv[1]; fixes=sys.argv[2].split(',') if len(sys.argv)>2 and sys.argv[2] else []
B='/home/ubuntu/okc-work/serving/research/b65/sass'
d=f'{B}/src_{name}'; os.makedirs(d,exist_ok=True)
for fn in os.listdir(f'{B}/src_wtj'): shutil.copy(f'{B}/src_wtj/{fn}',d)
p=f'{d}/nvfp4_experts.cuh'; s=open(p).read()
def rep(old,new,cnt=1):
    global s
    n=s.count(old)
    assert n==cnt,(old[:80],n)
    s=s.replace(old,new)
for fx in fixes:
    exec(open(f'{B}/tools/fix_{fx}.py').read())
open(p,'w').write(s)
open(f'{B}/build/{name}.cu','w').write(open(f'{B}/build/template.cu').read().replace('@SRC@',d.replace('/home/ubuntu/okc-work','/work')))
