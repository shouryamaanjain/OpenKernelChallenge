"""SASS instructions per source line range of a layer file's MOE8_SRC (M8_FIXED build + extra flags), via nvdisasm
line info. Prints the top source lines and per-region totals (regions: blocks between lines starting with '  //' or
'// ' at column <= 2 and lambda / function heads).
usage: python m8map.py layer.py [extra flags...]"""
import sys, os, re, subprocess, tempfile, collections
src = open(sys.argv[1]).read()
extra = sys.argv[2:]
i = src.index('MOE8_SRC = r"""'); j = src.index('"""', i + 15)
m8src = src[i + len('MOE8_SRC = r"""'):j]
d = tempfile.mkdtemp()
cu = os.path.join(d, "k.cu"); open(cu, "w").write(m8src)
inc = subprocess.run(["python3", "-c", "import torch.utils.cpp_extension as c; print(' '.join('-I'+p for p in c.include_paths()))"], capture_output=True, text=True).stdout.split()
pyinc = subprocess.run(["python3", "-c", "import sysconfig; print(sysconfig.get_paths()['include'])"], capture_output=True, text=True).stdout.strip()
cub = os.path.join(d, "k.cubin")
r = subprocess.run(["nvcc", "-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", "-cubin", "-o", cub, cu, "-I" + pyinc,
                    "-D_GLIBCXX_USE_CXX11_ABI=1", "-std=c++20", "-DM8_FIXED"] + inc + extra, capture_output=True, text=True)
if r.returncode:
    print(r.stderr[-3000:]); sys.exit(1)
dis = subprocess.run(["nvdisasm", "--print-line-info", "-c", cub], capture_output=True, text=True).stdout.splitlines()
lines = m8src.split("\n")
cnt = collections.Counter()
cur_fn = None
cur_line = 0
infn = False
for l in dis:
    mm = re.search(r'\.text\.(\S+):', l)
    if mm:
        infn = "moe8_kernel" in mm.group(1)
        continue
    mm = re.search(r'line (\d+)', l)
    if mm and 'k.cu' in l:
        cur_line = int(mm.group(1))
        continue
    if infn and re.match(r'\s+/\*[0-9a-f]{4,}\*/\s+\S', l):
        cnt[cur_line] += 1
tot = sum(cnt.values())
print("moe8_kernel total", tot)
for ln, c in cnt.most_common(45):
    print(f"{c:5d}  L{ln:5d}  {lines[ln - 1].strip()[:120] if 0 < ln <= len(lines) else '?'}")
