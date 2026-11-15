# run inside container: lists muse_spark builds (non-experts) with muse source sha + cflags
import json,os,glob,re,sys
R='/root/.cache/sglang/jit/sm90a'
out=[]
for m in sorted(glob.glob(R+'/sgl_kernel_jit_muse_spark_*')):
    if 'nvfp4_experts' in m: continue
    for d in sorted(glob.glob(m+'/build-*/deps-*')):
        try: deps=json.load(open(d+'/sgl_deps.json'))
        except Exception as e: deps=[]
        srcs=[(p,h) for (k,p,h) in deps if 'muse_spark' in p]
        bn=open(d+'/build.ninja').read() if os.path.exists(d+'/build.ninja') else ''
        cf=re.search(r'^cudaflags = (.*)$',bn,re.M)
        cf=cf.group(1) if cf else ''
        cf=' '.join(x for x in cf.split() if not x.startswith('-I') )
        cu=open(d+'/cuda.cu').read() if os.path.exists(d+'/cuda.cu') else ''
        inc=re.findall(r'#include "(.*?)"',cu)
        wr=re.findall(r'EXPORT_TYPED_FUNC\((\w+), \((.*?)\)\);',cu)
        so=glob.glob(d+'/*.so')
        mt=os.path.getmtime(so[0]) if so else 0
        out.append(dict(dir=d,srcs=srcs,cflags=cf,inc=inc,wr=wr,so=so[0] if so else None,mtime=mt))
json.dump(out,sys.stdout,indent=1)
