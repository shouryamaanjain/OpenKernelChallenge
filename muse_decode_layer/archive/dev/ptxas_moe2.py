import re, subprocess, sys
s = open(sys.argv[1]).read()
cuda = re.search(r'\nMOE_SRC = r"""(.*?)"""\n', s, re.S).group(1)
path = "/work/muse_decode_layer/dev/ptx/moe2.cu"
open(path, "w").write(cuda)
r = subprocess.run(["/usr/local/cuda/bin/nvcc", "-isystem", "/opt/sglang/lib/python3.12/site-packages/torch/include",
                    "-isystem", "/opt/sglang/lib/python3.12/site-packages/torch/include/torch/csrc/api/include",
                    "-isystem", "/usr/include/python3.12", "--expt-relaxed-constexpr", "-O3", "--use_fast_math",
                    "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20", "-c", path, "-o", "/work/muse_decode_layer/dev/ptx/moe2.o", "-Xptxas", "-v"],
                   capture_output=True, text=True)
for l in r.stderr.splitlines():
    if any(k in l for k in ("registers", "spill", "stack", "C75", "Compiling entry", "Function properties")):
        print(l.strip()[:200])
