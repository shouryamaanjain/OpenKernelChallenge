"""SASS instructions per kernel and per source line of one of a layer file's CUDA sources (nvdisasm line info).
usage: python srcmap.py layer.py VAR kernel_substring [top] [extra flags...]
VAR: CUDA_SRC (main), ATTN_SRC, MOE8_SRC, MOE_SRC, UK_SRC; flags as the layer compiles that module (pass them)."""
import sys, os, re, subprocess, tempfile, collections
src = open(sys.argv[1]).read()
var, kfilt = sys.argv[2], sys.argv[3]
top = int(sys.argv[4]) if len(sys.argv) > 4 else 40
extra = sys.argv[5:]
m = re.search(r'^' + var + r'\s*=\s*r?"""', src, re.M)
j = src.index('"""', m.end())
code = src[m.end():j]
d = tempfile.mkdtemp()
cu = os.path.join(d, "k.cu"); open(cu, "w").write(code)
inc = subprocess.run(["python3", "-c", "import torch.utils.cpp_extension as c; print(' '.join('-I'+p for p in c.include_paths()))"], capture_output=True, text=True).stdout.split()
pyinc = subprocess.run(["python3", "-c", "import sysconfig; print(sysconfig.get_paths()['include'])"], capture_output=True, text=True).stdout.strip()
cub = os.path.join(d, "k.cubin")
r = subprocess.run(["nvcc", "-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", "-cubin", "-o", cub, cu, "-I" + pyinc,
                    "-D_GLIBCXX_USE_CXX11_ABI=1", "-std=c++20"] + inc + extra, capture_output=True, text=True)
if r.returncode:
    print(r.stderr[-3000:]); sys.exit(1)
dis = subprocess.run(["nvdisasm", "--print-line-info", "-c", cub], capture_output=True, text=True).stdout.splitlines()
lines = code.split("\n")
per_k = collections.Counter()
cnt = collections.Counter()
cur_k, cur_line = None, 0
for l in dis:
    mm = re.search(r'^\s*\.text\.(\S+):', l)
    if mm:
        cur_k = subprocess.run(["c++filt", mm.group(1)], capture_output=True, text=True).stdout.strip()
        continue
    mm = re.search(r'line (\d+)', l)
    if mm and 'k.cu' in l:
        cur_line = int(mm.group(1)); continue
    if cur_k and re.match(r'\s+/\*[0-9a-f]{4,}\*/\s+\S', l):
        per_k[cur_k] += 1
        if kfilt in cur_k:
            cnt[cur_line] += 1
for k, v in sorted(per_k.items(), key=lambda x: -x[1]):
    if kfilt in k:
        print(f"{v:6d}  {k[:140]}")
print("lines of the matching kernels (top):")
for ln, c in cnt.most_common(top):
    print(f"{c:5d}  L{ln:5d}  {lines[ln - 1].strip()[:120] if 0 < ln <= len(lines) else '?'}")
