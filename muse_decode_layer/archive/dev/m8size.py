"""Compile a layer file's MOE8_SRC (M8_FIXED build, plus extra flags) under a scratch name and print moe8_kernel's
SASS instruction count. usage: python m8size.py layer.py tag [extra nvcc flags...]"""
import sys, os, re, subprocess, glob, importlib.util
sys.path.insert(0, "/work/muse_decode_layer")
src = open(sys.argv[1]).read()
tag = sys.argv[2]
extra = sys.argv[3:]
ns = {}
i = src.index('MOE8_SRC = r"""'); j = src.index('"""', i + 15)
m8src = src[i + len('MOE8_SRC = r"""'):j]
k = src.index('MOE8_CPP = '); k2 = src.index('\n\n', k)
exec(src[k:k2], ns)
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
from torch.utils.cpp_extension import load_inline
name = "m8size_" + tag
load_inline(name, cpp_sources=ns["MOE8_CPP"], cuda_sources=m8src, functions=["moe8_run"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DM8_FIXED"] + extra, verbose=False)
d = glob.glob(f"/root/.cache/torch_extensions/*/{name}/*.so")[0]
out = subprocess.run(["cuobjdump", "-sass", d], capture_output=True, text=True).stdout
cur, cnt = None, {}
for line in out.split("\n"):
    mm = re.match(r"\s+Function : (\S+)", line)
    if mm:
        cur = mm.group(1); cnt[cur] = 0; continue
    if cur and re.match(r"\s+/\*[0-9a-f]{4,}\*/\s+\S", line):
        cnt[cur] += 1
for f, v in cnt.items():
    if "moe8_kernel" in f:
        print(tag, "moe8_kernel", v)
