"""SASS instruction count, STACK and local ops of a hybrid file's external MAIN build with extra defines.
usage: python scratch/xsize.py sub.py 'tag=-DA=1,-DB=2' ..."""
import sys, importlib.util, subprocess, re
spec = importlib.util.spec_from_file_location("m", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
sfx = ("-DOKC_PRMTSC=1",)
for arg in sys.argv[2:] or ["base="]:
    tag, extra = arg.split("=", 1)
    d = tuple(m._X__main_defines(sfx)) + sfx + tuple(f for f in extra.split(",") if f)
    ext = m._X__ext(d)
    so = ext.__file__
    ru = subprocess.run(["cuobjdump", "-res-usage", so], capture_output=True, text=True).stdout
    st = sorted(set(re.findall(r"STACK:(\d+)", ru)))
    regs = sorted(set(re.findall(r"REG:(\d+)", ru)))
    sass = subprocess.run(["cuobjdump", "-sass", so], capture_output=True, text=True).stdout
    nl = len(re.findall(r"\b(STL|LDL)\b", sass))
    # per kernel instruction counts
    kern = {}
    cur = None
    for l in sass.splitlines():
        mk = re.match(r"\s+Function : (\S+)", l)
        if mk: cur = mk.group(1); kern[cur] = 0; continue
        if cur and re.match(r"^\s+/\*[0-9a-f]{4,}\*/", l): kern[cur] += 1
    ks = " ".join(f"{k[-30:]}:{v}({v*16//1024}KB)" for k, v in kern.items())
    print(f"[{tag}] REG {regs} STACK {st} local-ops {nl} | {ks}", flush=True)
