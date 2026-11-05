"""Address ranges (runs) of every source function in a submission build's SASS (nvdisasm line info), merged when gaps
are small. usage: python tools/fnranges.py sub.py 'flags' [min_bytes]"""
import sys, importlib.util, subprocess, os, tempfile, re, bisect
path, flags = sys.argv[1], sys.argv[2].split()
minb = int(sys.argv[3]) if len(sys.argv) > 3 else 512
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
defs = []
for i, l in enumerate(lines):
    mm = re.match(r'^(?:template <[^>]*>\s*)?(?:__device__|__global__)[^(]*?\b(\w+)\s*\(', l)
    if mm: defs.append((i + 1, mm.group(1)))
dl = [a for a, _ in defs]
def fn(ln):
    k = bisect.bisect_right(dl, ln) - 1
    return defs[k][1] if k >= 0 else '?'
cur = '?'; runs = []
for l in dis:
    mm = re.search(r'line (\d+)', l)
    if mm and 'k.cu' in l:
        cur = fn(int(mm.group(1)))
    mm = re.match(r'\s+/\*([0-9a-f]{4,})\*/', l)
    if mm:
        a = int(mm.group(1), 16)
        if runs and runs[-1][2] == cur and a - runs[-1][1] <= 0x200:
            runs[-1][1] = a
        else:
            runs.append([a, a, cur])
tot = max(r_[1] for r_ in runs) + 16
print(f"total {tot} B ({tot / 1024:.1f} KB)")
for a, b, f in runs:
    if b + 16 - a >= minb:
        print(f"{a:#08x}-{b + 16:#08x} {(b + 16 - a) / 1024:6.1f} KB  mod128K {a % 131072 / 1024:6.1f}-{(b + 16) % 131072 / 1024:6.1f}  {f}")
