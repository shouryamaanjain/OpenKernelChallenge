import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
from theirs_port import *
from rdl import *
from variants import THEIRS, RD_VARIANTS
HERE = os.path.dirname(os.path.abspath(__file__))
what = sys.argv[1]
t0 = time.time()
if what == 'theirs':
    srcs = {f: open(os.path.join(HERE, 'theirs', f)).read() for f in os.listdir(os.path.join(HERE, 'theirs')) if f.endswith('.cu')}
    fam, ol = {}, []
    for k, vs in THEIRS.items():
        for v in vs:
            if v['fam'] == 'olayer': ol.append(v['inst'])
            else: fam.setdefault(v['fam'], []).append(v['inst'])
    ext = p40_build_theirs(srcs, fam, ol, 'smc_theirs')
else:
    insts = []
    for k, vs in RD_VARIANTS.items():
        for n, i in vs:
            if i not in insts: insts.append(i)
    ext = p40r_build(open('/work/muse_bf16_proj/src/rd.cu').read(), insts, 'smc_rd')
print(what, 'built in', round(time.time() - t0), 's')
