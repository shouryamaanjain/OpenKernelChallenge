import importlib.util, subprocess, tempfile, os, re, sys, collections
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d = tempfile.mkdtemp(); src = os.path.join(d, 'k.cu'); open(src, 'w').write(m._X_CUDA_SRC)
inc = subprocess.run(['python3', '-c', "import torch.utils.cpp_extension as c; print(' '.join('-I'+p for p in c.include_paths()))"], capture_output=True, text=True).stdout.split()
base = list(m._X_MAIN_DEFINES) + ['-DOKC_PRMTSC=1', '-DOKC_DQ7=1', '-DOKC_NS=3', '-DOKC_NSF=3']
cub = os.path.join(d, 'k.cubin')
subprocess.run(['nvcc', '-O3', '-lineinfo', '-gencode=arch=compute_90a,code=sm_90a', '-cubin', '-o', cub, src, '-std=c++20',
                '-I' + __import__('sysconfig').get_paths()['include']] + inc + base + (sys.argv[2].split() if len(sys.argv) > 2 else []), capture_output=True, text=True)
sass = subprocess.run(['nvdisasm', '-g', '-c', cub], capture_output=True, text=True).stdout
fn = None; line = None; hits = collections.Counter()
srcl = m._X_CUDA_SRC.splitlines()
for l in sass.splitlines():
    mm = re.search(r'\.text\.(\S+):', l)
    if mm: fn = mm.group(1)
    ml = re.search(r'//## File ".*", line (\d+)', l)
    if ml: line = int(ml.group(1))
    if fn and 'moe_fusedILb1' in fn:
        mo = re.search(r'\b(MEMBAR\S*|CCTL\S*|FENCE\S*|ERRBAR|LDG\.E\.\S*STRONG\.GPU\S*|RED\.E\.\S*|ATOM\S*)', l)
        if mo: hits[(mo.group(1), line)] += 1
for (op, ln), c in sorted(hits.items(), key=lambda x: (x[0][1] or 0)):
    print(f"{op:32s} line {ln} x{c}: {(srcl[ln-1].strip()[:90] if ln else '')}")
