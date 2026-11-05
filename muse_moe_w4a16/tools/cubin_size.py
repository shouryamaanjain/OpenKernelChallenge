"""Compile a submission's CUDA source to a cubin with given flag sets (parallel) and print SASS instruction counts.
usage: python tools/cubin_size.py sub.py 'tag=-DFLAG -DFLAG2' ...   (BASE_FLAGS are added)"""
import importlib.util, subprocess, tempfile, os, sysconfig, re, sys, concurrent.futures as cf
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d = tempfile.mkdtemp(); src = os.path.join(d, 'k.cu'); open(src, 'w').write(m.CUDA_SRC)
inc = subprocess.run(['python3', '-c', "import torch.utils.cpp_extension as c; print(' '.join('-I'+p for p in c.include_paths()))"], capture_output=True, text=True).stdout.split()
V = dict(a.split('=', 1) for a in sys.argv[2:])
def build(kv):
    k, v = kv
    cub = os.path.join(d, k + '.cubin')
    r = subprocess.run(['nvcc', '-O3', '-gencode=arch=compute_90a,code=sm_90a', '--use_fast_math', '-cubin', '-o', cub, src, '-I' + sysconfig.get_paths()['include'], '-std=c++20', '-Xptxas', '-warn-spills'] + inc + m.BASE_FLAGS + v.split(), capture_output=True, text=True)
    if r.returncode: return k, 'FAIL ' + ' '.join(l for l in r.stderr.splitlines() if 'error' in l.lower())[:300]
    sass = subprocess.run(['cuobjdump', '-sass', cub], capture_output=True, text=True).stdout
    spill = [l for l in r.stderr.splitlines() if 'spill' in l.lower()]
    return k, f"{len(re.findall(r'^\s+/\*[0-9a-f]{4,}\*/', sass, re.M))} instr" + (' | ' + ' '.join(spill)[:200] if spill else '')
with cf.ThreadPoolExecutor(6) as ex:
    for k, n in ex.map(build, V.items()): print(k, n, flush=True)
