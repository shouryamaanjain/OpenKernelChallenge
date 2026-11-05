"""SASS of one source function (all inlined copies), with line numbers: python tools/sassrange.py sub.py 'flags' func [max]"""
import sys, importlib.util, subprocess, os, tempfile, re, bisect, collections
path, flags, func = sys.argv[1], sys.argv[2].split(), sys.argv[3]
mx = int(sys.argv[4]) if len(sys.argv) > 4 else 400
spec = importlib.util.spec_from_file_location("m", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d = tempfile.mkdtemp(); src = os.path.join(d, "k.cu"); open(src, "w").write(m.CUDA_SRC)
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
cur, curl = '?', 0
bylines = collections.Counter(); ops = collections.Counter(); n = 0
for l in dis:
    mm = re.search(r'line (\d+)', l)
    if mm and 'k.cu' in l:
        curl = int(mm.group(1)); k = bisect.bisect_right(dl, curl) - 1; cur = defs[k][1] if k >= 0 else '?'
    mi = re.match(r'\s+/\*[0-9a-f]{4,}\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)', l)
    if mi and cur == func:
        bylines[curl] += 1; ops[mi.group(2).split('.')[0]] += 1; n += 1
print(f"{func}: {n} instructions; top ops: " + ", ".join(f"{o} {c}" for o, c in ops.most_common(14)))
for ln, c in sorted(bylines.items()):
    if c >= 6: print(f"  line {ln:5d}: {c:4d}  {lines[ln-1].strip()[:110]}")
