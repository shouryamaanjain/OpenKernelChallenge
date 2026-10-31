"""Print SMEM_BYTES / sizeof(Sched) / layout offsets of a submission's A-path build (compile-time, via an error trick).
usage: python scratch/smemsize.py sub.py "-DFLAG ..." """
import re, subprocess, sys, tempfile, os
src = open(sys.argv[1]).read()
i = src.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""'); j = src.index('"""', i)
cu = src[i:j]
flags = sys.argv[2].split() if len(sys.argv) > 2 else []
probe = "\ntemplate <int A, int B, int C, int D, int E, int F> struct ShowSmem;\nShowSmem<SMEM_BYTES, (int)sizeof(Sched), RING_OFF, PART_OFF, BST_OFF, BAR_OFF> show_smem_probe;\n"
d = tempfile.mkdtemp()
p = os.path.join(d, "k.cu")
open(p, "w").write("#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <torch/extension.h>\n" + cu + probe)
import torch.utils.cpp_extension as ce
inc = " ".join("-I" + x for x in ce.include_paths(device_type="cuda"))
import sysconfig
cmd = f"nvcc -std=c++20 -I{sysconfig.get_paths()['include']} -arch=sm_90a -c {p} -o {d}/k.o {inc} -I{os.path.dirname(ce.__file__)} " + " ".join(flags)
r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
m = re.search(r"ShowSmem<(\d+), (\d+), (\d+), (\d+), (\d+), (\d+)>", r.stderr)
print(sys.argv[2] if len(sys.argv) > 2 else "", "->", ("SMEM %s Sched %s RING %s PART %s BST %s BAR %s" % m.groups()) if m else r.stderr[-2000:])
