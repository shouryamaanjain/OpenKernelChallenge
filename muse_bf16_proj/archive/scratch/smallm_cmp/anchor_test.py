import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
from anchors import *
t0 = time.time()
ext = p40a_build(open('/work/muse_bf16_proj/src/sk15.cu').read(), open('/work/muse_bf16_proj/src/mk.cu').read(), 'smc_anchor', with_mk=False)
print('anchors built in', round(time.time() - t0), 's')
