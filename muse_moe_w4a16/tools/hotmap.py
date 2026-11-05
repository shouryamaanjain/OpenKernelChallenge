"""Where the hot loops sit: address clusters of key SASS opcodes (HMMA = A loop / WMMA16, HGMMA = wgmma W loops,
UTMALDG / UBLKCP = TMA issue (producer / loader), SYNCS = mbarrier ops, BAR = named barriers) in a build.
usage: python tools/hotmap.py sub.py 'flags'"""
import sys, importlib.util, subprocess, os, tempfile, re, collections
path, flags = sys.argv[1], sys.argv[2].split()
spec = importlib.util.spec_from_file_location("m", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d = tempfile.mkdtemp()
src = os.path.join(d, "k.cu"); open(src, "w").write(m.CUDA_SRC)
inc = subprocess.run(["python3", "-c", "import torch.utils.cpp_extension as c; print(' '.join('-I'+p for p in c.include_paths()))"], capture_output=True, text=True).stdout.split()
pyinc = subprocess.run(["python3", "-c", "import sysconfig; print(sysconfig.get_paths()['include'])"], capture_output=True, text=True).stdout.strip()
cub = os.path.join(d, "k.cubin")
r = subprocess.run(["nvcc", "-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-cubin", "-o", cub, src,
                    "-I" + pyinc, "-D_GLIBCXX_USE_CXX11_ABI=1", "-std=c++20"] + inc + m.BASE_FLAGS + flags, capture_output=True, text=True)
if r.returncode: print(r.stderr[-2000:]); sys.exit(1)
sass = subprocess.run(["cuobjdump", "-sass", cub], capture_output=True, text=True).stdout.splitlines()
ops = collections.defaultdict(list)
n = 0
for l in sass:
    mm = re.match(r'\s+/\*([0-9a-f]{4,})\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)', l)
    if not mm: continue
    a = int(mm.group(1), 16); op = mm.group(2).split('.')[0]; n += 1
    for k in ("HMMA", "HGMMA", "UTMALDG", "UBLKCP", "SYNCS", "BAR", "LDSM", "STS", "RED", "ATOMS", "NANOSLEEP"):
        if op == k: ops[k].append(a)
print(f"{n} instructions, {n * 16 / 1024:.1f} KB")
for k, v in ops.items():
    # cluster addresses with gaps < 1 KB
    cl = []
    for a in sorted(v):
        if cl and a - cl[-1][1] < 1024: cl[-1][1] = a; cl[-1][2] += 1
        else: cl.append([a, a, 1])
    print(k, " ".join(f"{c[0] / 1024:.1f}-{c[1] / 1024:.1f}K({c[2]})" for c in cl))
