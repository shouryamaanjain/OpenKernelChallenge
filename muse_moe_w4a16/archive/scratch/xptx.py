"""ptxas report for a hybrid file's external MAIN build: python scratch/xptx.py sub.py 'tag=-DX=1 -DY=2' ...
prints registers, spills, C75xx warnings, HGMMA count and DEPBAR patterns per variant"""
import importlib.util, subprocess, tempfile, os, re, sys, collections, concurrent.futures as cf
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d = tempfile.mkdtemp(); src = os.path.join(d, 'k.cu'); open(src, 'w').write(m._X_CUDA_SRC)
inc = subprocess.run(['python3', '-c', "import torch.utils.cpp_extension as c; print(' '.join('-I'+p for p in c.include_paths()))"], capture_output=True, text=True).stdout.split()
base = list(m._X_MAIN_DEFINES) + ['-DOKC_PRMTSC=1', '-DOKC_DQ7=1', '-DOKC_NS=3', '-DOKC_NSF=3']
V = dict(a.split('=', 1) for a in sys.argv[2:]) or {'base': ''}
def build(kv):
    k, v = kv
    cub = os.path.join(d, k + '.cubin')
    r = subprocess.run(['nvcc', '-O3', '-gencode=arch=compute_90a,code=sm_90a', '-cubin', '-o', cub, src, '-std=c++20', '-I' + __import__('sysconfig').get_paths()['include'],
                        '-Xptxas', '-v'] + inc + base + v.split(), capture_output=True, text=True)
    if r.returncode:
        return k, 'FAIL ' + ' '.join(l for l in r.stderr.splitlines() if 'error' in l.lower())[:600]
    err = r.stderr
    out = []
    for mm in re.finditer(r"Compiling entry function '(\w+)'.*?Used (\d+) registers", err, re.S):
        if 'moe_fused' in mm.group(1):
            out.append(f"{'big' if 'ILb1' in mm.group(1) else 'small'} REG {mm.group(2)}")
    sp = sorted(set(re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", err)))
    warns = sorted(set(re.findall(r"(C75\d\d)", err)))
    stack = sorted(set(re.findall(r"(\d+) bytes stack frame", err)))
    sass = subprocess.run(['cuobjdump', '-sass', cub], capture_output=True, text=True).stdout
    dep = collections.Counter(re.findall(r'WARPGROUP\.DEPBAR[^;]*', sass))
    nh = len(re.findall(r'\bHGMMA\b', sass))
    smr = len(re.findall(r'\bUSETMAXREG\b|SETMAXREG', sass))
    return k, f"{' | '.join(out)} | spills {sp} | stack {stack} | warn {warns} | HGMMA {nh} | DEPBAR {dict(dep)} | setmaxreg {smr}"
with cf.ThreadPoolExecutor(6) as ex:
    for k, n in ex.map(build, V.items()): print(k, n, flush=True)
