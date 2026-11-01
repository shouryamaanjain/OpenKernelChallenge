import importlib.util, subprocess, tempfile, os, re, sys, collections
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
b = int(sys.argv[2]) if len(sys.argv) > 2 else 32
d = tempfile.mkdtemp(); src = os.path.join(d, 'k.cu'); open(src, 'w').write(m.CUDA_SRC)
inc = subprocess.run(['python3', '-c', "import torch.utils.cpp_extension as c; print(' '.join('-I'+p for p in c.include_paths()))"], capture_output=True, text=True).stdout.split()
flags = m.BASE_FLAGS + m._bucket_flags(b) + m.EXTRA_FLAGS
cub = os.path.join(d, 'k.cubin')
r = subprocess.run(['nvcc', '-O3', '-lineinfo', '--use_fast_math', '-gencode=arch=compute_90a,code=sm_90a', '-cubin', '-o', cub, src, '-std=c++20',
                '-I' + __import__('sysconfig').get_paths()['include']] + inc + flags, capture_output=True, text=True)
if r.returncode: print(r.stderr[-2000:]); sys.exit(1)
sass = subprocess.run(['nvdisasm', '-g', '-c', cub], capture_output=True, text=True).stdout
fn = None; line = None; hits = collections.Counter()
srcl = m.CUDA_SRC.splitlines()
for l in sass.splitlines():
    mm = re.search(r'\.text\.(\S+):', l)
    if mm: fn = mm.group(1)
    ml = re.search(r'//## File ".*", line (\d+)', l)
    if ml: line = int(ml.group(1))
    if fn:
        mo = re.search(r'\b(MEMBAR\S*|ERRBAR|CCTL\.IVALL)', l)
        if mo: hits[(mo.group(1), line)] += 1
for (op, ln), c in sorted(hits.items(), key=lambda x: (x[0][1] or 0)):
    print(f"{op:20s} line {ln} x{c}: {(srcl[ln-1].strip()[:100] if ln else '')}")
