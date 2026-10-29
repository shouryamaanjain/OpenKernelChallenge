# compile a probe's CUDA source with ptxas warnings visible: python ptxas_check.py <probe.py>
import importlib.util, sys, os, subprocess, tempfile
spec = importlib.util.spec_from_file_location('probe', sys.argv[1]); P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
d = tempfile.mkdtemp(dir='/tmp')
src = '#include <torch/types.h>\n' + P.CUDA_SRC
open(d + '/k.cu', 'w').write(src)
import torch.utils.cpp_extension as ce
inc = ' '.join('-I' + p for p in ce.include_paths(device_type='cuda'))
cmd = (f"nvcc -c {d}/k.cu -o {d}/k.o -O3 -gencode=arch=compute_90a,code=sm_90a -DD9_LAYOUT -DRD_NO_LEGACY -DRD_ER4 -DRD_ESR=16 "
       f"-std=c++20 --expt-relaxed-constexpr -Xptxas=-v {inc} -I/usr/include/python3.12 -D_GLIBCXX_USE_CXX11_ABI=1")
r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
out = r.stdout + r.stderr
import re
cur = None
for line in out.splitlines():
    m = re.search(r"Compiling entry function '(\S+)'", line)
    if m: cur = m.group(1)
    if (sys.argv[2] if len(sys.argv) > 2 else 'xq') in (cur or '') and ('warning' in line.lower() or 'registers' in line or 'spill' in line):
        print(cur[:60], '|', line.strip()[:200])
print("rc", r.returncode)
if r.returncode: print(out[-3000:])
