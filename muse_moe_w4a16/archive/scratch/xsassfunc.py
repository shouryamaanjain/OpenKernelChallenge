"""Per-source-function SASS byte counts of a hybrid file's external MAIN build (nvdisasm line info).
usage: python scratch/xsassfunc.py sub.py [top]"""
import sys, importlib.util, subprocess, re, os, tempfile, collections, bisect, glob
spec = importlib.util.spec_from_file_location("m", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
top = int(sys.argv[2]) if len(sys.argv) > 2 else 40
sfx = ("-DOKC_PRMTSC=1",)
d = tuple(m._X__main_defines(sfx)) + sfx
ext = m._X__ext(d)
so = ext.__file__
tmp = tempfile.mkdtemp()
subprocess.run(["cuobjdump", "-xelf", "all", so], cwd=tmp, capture_output=True)
cubs = glob.glob(os.path.join(tmp, "*.cubin"))
src_lines = m._X_CUDA_SRC.splitlines()
defs = []
for i, l in enumerate(src_lines):
    mm = re.match(r'^(?:template <[^>]*>\s*)?(?:static\s+)?(?:__device__|__global__)[^(]*?\b(\w+)\s*\(', l)
    if mm: defs.append((i + 1, mm.group(1)))
dl = [a for a, _ in defs]
def fn(ln):
    k = bisect.bisect_right(dl, ln) - 1
    return defs[k][1] if k >= 0 else '?'
for cub in cubs:
    dis = subprocess.run(["nvdisasm", "--print-line-info", "-c", cub], capture_output=True, text=True).stdout.splitlines()
    cnt = collections.Counter(); cur = '?'; n = 0; kern = collections.Counter(); curk = '?'
    for l in dis:
        mk = re.match(r'^\s*\.text\.(\S+):', l)
        if mk: curk = mk.group(1)[:60]
        mm = re.search(r'line (\d+)', l)
        if mm: cur = fn(int(mm.group(1)))
        if re.match(r'^\s+/\*[0-9a-f]{4,}\*/', l):
            cnt[cur] += 1; n += 1; kern[curk] += 1
    print(f"{os.path.basename(cub)}: {n} instr = {n*16/1024:.0f} KB")
    for k, v in kern.most_common(8): print(f"   kernel {k}: {v} instr ({v*16/1024:.0f} KB)")
    for f, c in cnt.most_common(top): print(f"   {f:40s} {c:7d} instr {c*16/1024:6.1f} KB")
