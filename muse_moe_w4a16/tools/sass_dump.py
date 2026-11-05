"""Compile a submission's CUDA source to a cubin and dump SASS: python tools/sass_dump.py sub.py out.sass [flags]"""
import sys, importlib.util, subprocess, os, tempfile
path, out = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("m", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d = tempfile.mkdtemp()
src = os.path.join(d, "k.cu")
open(src, "w").write(m.CUDA_SRC)
inc = subprocess.run(["python", "-c", "import torch.utils.cpp_extension as c; print(' '.join('-I'+p for p in c.include_paths()))"], capture_output=True, text=True).stdout.split()
pyinc = subprocess.run(["python", "-c", "import sysconfig; print(sysconfig.get_paths()['include'])"], capture_output=True, text=True).stdout.strip()
cmd = ["nvcc", "-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-cubin", "-o", os.path.join(d, "k.cubin"), src,
       "-I" + pyinc, "-D_GLIBCXX_USE_CXX11_ABI=1", "-std=c++20"] + inc + sys.argv[3:]
r = subprocess.run(cmd, capture_output=True, text=True)
if r.returncode: print("\n".join(l for l in r.stderr.splitlines() if "error" in l.lower())[:3000]); sys.exit(1)
sass = subprocess.run(["cuobjdump", "-sass", os.path.join(d, "k.cubin")], capture_output=True, text=True).stdout
open(out, "w").write(sass)
print("wrote", out, len(sass.splitlines()), "lines")
