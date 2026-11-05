"""Compile a submission's CUDA_SRC standalone with given flags and print ptxas warnings / register use of moe_kernel.
usage: python tools/ptxwarn.py sub.py [-DFLAG ...]"""
import re, sys, subprocess, os
s = open(sys.argv[1]).read()
src = re.search(r'CUDA_SRC = r"""(.*?)"""', s, re.S).group(1)
fl = re.search(r'BASE_FLAGS = (\[.*?\])', s).group(1)
flags = eval(fl) + sys.argv[2:]
d = '/tmp/ptxwarn'; os.makedirs(d, exist_ok=True)
open(f'{d}/k.cu', 'w').write(src)
import torch.utils.cpp_extension as ce
inc = ' '.join('-I' + p for p in ce.include_paths(device_type='cuda')) if 'device_type' in ce.include_paths.__code__.co_varnames else ' '.join('-I' + p for p in ce.include_paths(cuda=True))
import sysconfig
cmd = f"nvcc -std=c++20 -gencode=arch=compute_90a,code=sm_90a -O3 --use_fast_math -Xptxas=-v -c {d}/k.cu -o {d}/k.o {inc} -I{sysconfig.get_paths()['include']} " + ' '.join(flags)
r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
for line in (r.stdout + r.stderr).splitlines():
    if 'C75' in line or 'moe_kernel' in line or ('registers' in line) or 'spill' in line or 'error' in line.lower():
        print(line[:300])
