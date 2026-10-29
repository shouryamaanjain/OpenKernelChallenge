# ptxas resource usage of a built module's kernels: rebuild its extension with -Xptxas -v (same flags as _get_ext)
# and print registers / spills for every instantiation whose demangled name contains the filter.
# usage (container): python scratch/regs2/ptxv.py <module.py> [filter]
import importlib.util, os, re, subprocess, sys, io, contextlib
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
flt = sys.argv[2] if len(sys.argv) > 2 else 'rd::'
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
fns = re.findall(r'm\.def\("(\w+)"', M.CPP_SRC) or None
src = M.CUDA_SRC
import tempfile
bd = tempfile.mkdtemp(prefix='ptxv_')
log = os.path.join(bd, 'build.log')
r = subprocess.run([sys.executable, '-c', f'''
import sys, os
sys.path.insert(0, "/work/muse_bf16_proj")
import importlib.util
spec = importlib.util.spec_from_file_location("m", "{sys.argv[1]}"); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
import re
src = open("{M.__file__}").read()
fl = re.search(r"extra_cuda_cflags=(\\[[^\\]]*\\])", src).group(1)
flags = eval(fl) + ["-Xptxas", "-v"]
funcs = eval(re.search(r"functions=(\\[[^\\]]*\\])", src).group(1))
load_inline("ptxv_mod", cpp_sources=M.CPP_SRC, cuda_sources=M.CUDA_SRC, functions=funcs, extra_cuda_cflags=flags,
            extra_ldflags=["-lcublasLt", "-lcuda"], verbose=True, build_directory="{bd}")
'''], capture_output=True, text=True)
out = r.stdout + r.stderr
lines = out.splitlines()
cur = None
for i, l in enumerate(lines):
    m = re.search(r"Compiling entry function '([^']+)'", l)
    if m: cur = m.group(1)
    if cur and 'Used' in l:
        dem = subprocess.run(['cu++filt', cur], capture_output=True, text=True).stdout.strip()
        if flt in dem:
            sp = next((lines[j] for j in range(i - 1, max(i - 4, 0), -1) if 'spill' in lines[j]), '')
            print(dem[:120], '|', re.sub(r'.*Used', 'Used', l.strip())[:60], '|', re.sub(r'.*ptxas info\s*:\s*', '', sp.strip())[:70])
if r.returncode: print(out[-2000:])
