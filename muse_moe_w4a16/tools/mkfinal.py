"""Final-candidate builder (Nov 4): v296 + the per-E D1K rule (NSTAT 2 at E <= 2, 9 at E >= 3; tools/patch_d1rt.py)
plus any of the H200-tested options:
  endx=N       D1K end zone (D1_ENDX = N; with endxhi=M the zone for E >= 3 is M)
  first        D1K first unit as per-warp pieces (tools/patch_d1first.py, D1_FIRSTSPLIT=1)
  dfw          A path: no in-flight cap in A-only phases (BASE_FLAGS DEPTHF_W)
usage: python tools/mkfinal.py out.py [endx=3] [endxhi=4] [first] [dfw]"""
import os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = sys.argv[1]
opts = dict(a.split("=", 1) if "=" in a else (a, "1") for a in sys.argv[2:])
tmp1, tmp2 = out + ".t1.py", out + ".t2.py"
subprocess.run(["python3", os.path.join(ROOT, "tools", "mkcombo.py"), os.path.join(ROOT, "sub_v296.py"), tmp1, "D:-DD1_NSTAT=2"],
               check=True, capture_output=True)
subprocess.run(["python3", os.path.join(ROOT, "tools", "patch_d1rt.py"), tmp1, tmp2], check=True, capture_output=True)
src_in = tmp2
if "first" in opts:
    subprocess.run(["python3", os.path.join(ROOT, "tools", "patch_d1first.py"), tmp2, tmp1], check=True, capture_output=True)
    src_in = tmp1
s = open(src_in).read()
flags = ["'-DD1_RTE=2'", "'-DD1_NSTATHI=9'"]
if "endx" in opts:
    flags.append(f"'-DD1_ENDX={int(opts['endx'])}'")
if "endxhi" in opts:
    flags.append(f"'-DD1_ENDXHI={int(opts['endxhi'])}'")
if "first" in opts:
    flags.append("'-DD1_FIRSTSPLIT=1'")
old = "'-DD1_SSPR=16', '-DD1_NSTAT=2']"
assert s.count(old) == 1, s.count(old)
s = s.replace(old, "'-DD1_SSPR=16', '-DD1_NSTAT=2', " + ", ".join(flags) + "]")
if "dfw" in opts:
    b = '"-DDEPTHF=2",'
    assert s.count(b) == 1, s.count(b)
    s = s.replace(b, '"-DDEPTHF=2", "-DDEPTHF_W",')
compile(s, out, "exec")
open(out, "w").write(s)
for f in (tmp1, tmp2):
    if os.path.exists(f):
        os.remove(f)
print("wrote", out, "| options", opts)
