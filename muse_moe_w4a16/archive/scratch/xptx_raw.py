import importlib.util, subprocess, tempfile, os, re, sys
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d = tempfile.mkdtemp(); src = os.path.join(d, 'k.cu'); open(src, 'w').write(m._X_CUDA_SRC)
inc = subprocess.run(['python3', '-c', "import torch.utils.cpp_extension as c; print(' '.join('-I'+p for p in c.include_paths()))"], capture_output=True, text=True).stdout.split()
base = list(m._X_MAIN_DEFINES) + ['-DOKC_PRMTSC=1', '-DOKC_DQ7=1', '-DOKC_NS=3', '-DOKC_NSF=3']
cub = os.path.join(d, 'k.cubin')
r = subprocess.run(['nvcc', '-O3', '-gencode=arch=compute_90a,code=sm_90a', '-cubin', '-o', cub, src, '-std=c++20',
                    '-I' + __import__('sysconfig').get_paths()['include'], '-Xptxas', '-v'] + inc + base + sys.argv[2].split(), capture_output=True, text=True)
for l in r.stderr.splitlines():
    if 'okc' in l or 'spill' in l or 'C75' in l or 'Used' in l: print(l.strip()[:200])
