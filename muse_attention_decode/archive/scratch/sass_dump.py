# Compile a submission's CUDA source to a cubin and dump SASS of kernels matching a pattern.
import sys, re, subprocess, tempfile, os
src = open(sys.argv[1]).read()
cu = src[src.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""'):]
cu = cu[:cu.index('"""')]
d = tempfile.mkdtemp()
open(os.path.join(d, "k.cu"), "w").write(cu)
import torch.utils.cpp_extension as ce, sysconfig
inc = ce.include_paths(device_type="cuda") if "device_type" in ce.include_paths.__code__.co_varnames else ce.include_paths(cuda=True)
args = ["nvcc", "-O3", "-gencode=arch=compute_90a,code=sm_90a", "-cubin", "-o", os.path.join(d, "k.cubin"),
        "-std=c++20", "-I" + sysconfig.get_paths()["include"]] + ["-I" + i for i in inc] + [os.path.join(d, "k.cu")]
r = subprocess.run(args, capture_output=True, text=True)
if r.returncode: print("\n".join(l for l in r.stderr.splitlines() if "error" in l)[:4000]); sys.exit(1)
out = subprocess.run(["cuobjdump", "-sass", os.path.join(d, "k.cubin")], capture_output=True, text=True).stdout
open(sys.argv[3] if len(sys.argv) > 3 else "/tmp/sass.txt", "w").write(out)
print("cubin", os.path.join(d, "k.cubin"), "sass lines", out.count("\n"))
