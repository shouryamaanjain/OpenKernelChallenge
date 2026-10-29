# register / spill check for src/m32qb3.cu: python qb3_ptxas.py ["X(MT, CP, XS, KU, ABL) ..."]  (container, no GPU needed)
import subprocess, sys, tempfile, re
import torch.utils.cpp_extension as ce
cfgs = sys.argv[1] if len(sys.argv) > 1 else "X(1, 2, 1, 8, 0) X(1, 2, 2, 8, 0) X(1, 3, 1, 8, 0) X(1, 3, 2, 8, 0) X(2, 2, 1, 8, 0) X(2, 3, 1, 8, 0) X(1, 2, 2, 8, 1)"
d = tempfile.mkdtemp(dir='/tmp')
src = "#define QB3_LIST(X) " + cfgs + "\n" + open('/work/muse_bf16_proj/src/m32qb3.cu').read()
open(d + '/k.cu', 'w').write(src)
inc = ' '.join('-I' + p for p in ce.include_paths(device_type='cuda'))
cmd = f"nvcc -c {d}/k.cu -o {d}/k.o -O3 -gencode=arch=compute_90a,code=sm_90a -std=c++20 --expt-relaxed-constexpr -Xptxas=-v {inc} -I/usr/include/python3.12"
r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
out = r.stdout + r.stderr
cur = None
for line in out.splitlines():
    m = re.search(r"Compiling entry function '(\S+)'", line)
    if m: cur = m.group(1)
    if cur and 'qb34kern' in cur and ('registers' in line or 'spill' in line):
        mm = re.search(r"kernILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E", cur)
        print("MT,CP,XS,KU,ABL=" + ",".join(mm.groups()) if mm else cur[:40], '|', line.strip()[:120])
    if 'error' in line: print(line[:300])
print("rc", r.returncode)
