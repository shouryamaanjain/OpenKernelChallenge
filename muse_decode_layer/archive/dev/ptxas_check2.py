"""nvcc -Xptxas -v on a submission's CUDA_SRC; print wgmma serialization notes and register/spill lines for kernels
matching a name pattern. usage: ptxas_check2.py <sub.py> <pattern>"""
import re, subprocess, sys
s = open(sys.argv[1]).read()
pat = sys.argv[2]
cuda = re.search(r'\nCUDA_SRC = r"""(.*?)"""', s, re.S).group(1)
path = "/work/muse_decode_layer/dev/ptx/check2.cu"
open(path, "w").write(cuda)
r = subprocess.run(["/usr/local/cuda/bin/nvcc", "-isystem", "/opt/sglang/lib/python3.12/site-packages/torch/include",
                    "-isystem", "/opt/sglang/lib/python3.12/site-packages/torch/include/torch/csrc/api/include",
                    "-isystem", "/usr/include/python3.12", "--expt-relaxed-constexpr", "-O3",
                    "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20", "-c", path, "-o", "/work/muse_decode_layer/dev/ptx/check2.o", "-Xptxas", "-v"],
                   capture_output=True, text=True)
lines = r.stderr.splitlines()
for k, l in enumerate(lines):
    if pat in l and ("C75" in l or "warning" in l.lower()):
        print("WARN", l[:300])
    if "Compiling entry function" in l and pat in l:
        print(l.strip()[:150])
        for l2 in lines[k + 1:k + 4]:
            if "registers" in l2 or "spill" in l2 or "stack" in l2: print("   ", l2.strip()[:150])
print("errors:", [l for l in lines if "error" in l][:5])
