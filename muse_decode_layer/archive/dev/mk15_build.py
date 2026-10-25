# compile the megakernel source standalone and report registers / spills
import os, sys, subprocess, tempfile
sys.path.insert(0, "/work/muse_decode_layer/dev")
import importlib, mk15_src as mk_src
importlib.reload(mk_src)
src = mk_src.MK15_SRC
d = tempfile.mkdtemp()
open(f"{d}/k.cu", "w").write(src)
inc = "-isystem /opt/sglang/lib/python3.12/site-packages/torch/include -isystem /opt/sglang/lib/python3.12/site-packages/torch/include/torch/csrc/api/include -isystem /usr/local/cuda/include -isystem /usr/include/python3.12"
flags = "-D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr -O3 -gencode=arch=compute_90a,code=sm_90a -std=c++20 -Xptxas -v"
r = subprocess.run(f"nvcc {inc} {flags} -c {d}/k.cu -o {d}/k.o", shell=True, capture_output=True, text=True)
for l in (r.stdout + r.stderr).split("\n"):
    if "error" in l or "spill" in l or "Used" in l or "Compiling" in l:
        print(l)
