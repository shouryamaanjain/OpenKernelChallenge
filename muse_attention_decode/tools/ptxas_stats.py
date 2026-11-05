# Compile a submission's CUDA source with -Xptxas -v and print per-kernel register/spill stats (no GPU work).
import sys, re, subprocess, tempfile, os, importlib.util
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec)
src = open(sys.argv[1]).read()
cu = src[src.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""'):]
cu = cu[:cu.index('"""')]
d = tempfile.mkdtemp()
open(os.path.join(d, "k.cu"), "w").write(cu)
import torch.utils.cpp_extension as ce
inc = ce.include_paths(device_type="cuda") if "device_type" in ce.include_paths.__code__.co_varnames else ce.include_paths(cuda=True)
import sysconfig
args = ["nvcc", "-O3", "-gencode=arch=compute_90a,code=sm_90a", "-cubin", "-o", os.path.join(d, "k.cubin"), "-Xptxas", "-v",
        "-std=c++20", "-I" + sysconfig.get_paths()["include"]] + ["-I" + i for i in inc] + [os.path.join(d, "k.cu")]
r = subprocess.run(args, capture_output=True, text=True)
pat = sys.argv[2] if len(sys.argv) > 2 else ""
lines = (r.stdout + r.stderr).splitlines()
cur = None
for l in lines:
    m = re.search(r"Compiling entry function '([^']+)'", l)
    if m: cur = m.group(1)
    if cur and pat in cur and ("registers" in l or "spill" in l):
        print(cur[:70], "|", l.strip()[:120])
if r.returncode: print("RC", r.returncode, (r.stderr or "")[-800:])
