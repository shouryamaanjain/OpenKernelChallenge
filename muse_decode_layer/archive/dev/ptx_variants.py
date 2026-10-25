"""Compile-only experiments: extract CUDA_SRC from a submission, apply text variants, run nvcc -Xptxas -v,
report wgmma serialization messages for the given kernels."""
import re, subprocess, sys, os
src_py = sys.argv[1]
out = sys.argv[2]
s = open(src_py).read()
cuda = re.search(r'\nCUDA_SRC = r"""(.*?)"""', s, re.S).group(1)
variants = {}
exec(open(sys.argv[3]).read())   # defines variants: name -> function(cuda) -> cuda
for name, fn in variants.items():
    c = fn(cuda)
    path = f"{out}/{name}.cu"
    open(path, "w").write(c)
    r = subprocess.run(["/usr/local/cuda/bin/nvcc", "-isystem", "/opt/sglang/lib/python3.12/site-packages/torch/include",
                        "-isystem", "/opt/sglang/lib/python3.12/site-packages/torch/include/torch/csrc/api/include",
                        "-isystem", "/usr/include/python3.12", "--expt-relaxed-constexpr", "-O3",
                        "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20", "-c", path, "-o", f"{out}/{name}.o", "-Xptxas", "-v"],
                       capture_output=True, text=True)
    msgs = [l for l in r.stderr.splitlines() if "C75" in l and "moeL" in l]
    regs = []
    lines = r.stderr.splitlines()
    for k, l in enumerate(lines):
        if "Compiling entry function '_Z11moeL" in l:
            for l2 in lines[k:k+5]:
                if "registers" in l2: regs.append(l2.strip()[:120])
    errs = [l for l in r.stderr.splitlines() if "error" in l][:3]
    print(name, "| serialized:" , len(msgs), "|", [m.split("due to")[1][:60] for m in msgs][:1], "|", regs, errs)
