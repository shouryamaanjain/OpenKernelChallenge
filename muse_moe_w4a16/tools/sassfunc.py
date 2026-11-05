"""Per-source-function SASS instruction counts of a submission build (nvdisasm line info).
usage: python tools/sassfunc.py sub.py 'flags' [top]"""
import sys, importlib.util, subprocess, os, tempfile, re, collections
path, flags = sys.argv[1], sys.argv[2].split()
top = int(sys.argv[3]) if len(sys.argv) > 3 else 40
spec = importlib.util.spec_from_file_location("m", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d = tempfile.mkdtemp()
src = os.path.join(d, "k.cu"); open(src, "w").write(m.CUDA_SRC)
inc = subprocess.run(["python3", "-c", "import torch.utils.cpp_extension as c; print(' '.join('-I'+p for p in c.include_paths()))"], capture_output=True, text=True).stdout.split()
pyinc = subprocess.run(["python3", "-c", "import sysconfig; print(sysconfig.get_paths()['include'])"], capture_output=True, text=True).stdout.strip()
cub = os.path.join(d, "k.cubin")
r = subprocess.run(["nvcc", "-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo", "-cubin", "-o", cub, src,
                    "-I" + pyinc, "-D_GLIBCXX_USE_CXX11_ABI=1", "-std=c++20"] + inc + m.BASE_FLAGS + flags, capture_output=True, text=True)
if r.returncode: print(r.stderr[-2000:]); sys.exit(1)
dis = subprocess.run(["nvdisasm", "--print-line-info", "-c", cub], capture_output=True, text=True).stdout.splitlines()
lines = open(src).read().splitlines()
# function of a source line: nearest preceding definition line
defs = []
for i, l in enumerate(lines):
    mm = re.match(r'^(?:template <[^>]*>\s*)?(?:__device__|__global__)[^(]*?\b(\w+)\s*\(', l)
    if mm: defs.append((i + 1, mm.group(1)))
import bisect
dl = [a for a, _ in defs]
def fn(ln):
    k = bisect.bisect_right(dl, ln) - 1
    return defs[k][1] if k >= 0 else '?'
cnt = collections.Counter(); cur = '?'; first = {}
n = 0
for l in dis:
    mm = re.search(r'line (\d+)', l)
    if mm and 'k.cu' in l:
        cur = fn(int(mm.group(1)))
    if re.match(r'\s+/\*[0-9a-f]{4,}\*/', l):
        cnt[cur] += 1; n += 1
        first.setdefault(cur, n)
print(f"total {n} instructions ({n * 16 // 1024} KB)")
for f, c in cnt.most_common(top):
    print(f"{c:6d} {c * 16 / 1024:6.1f} KB  first@{first[f]:6d}  {f}")
