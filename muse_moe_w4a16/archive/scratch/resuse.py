"""res-usage (REG / STACK / local ops) of a hybrid file's external MAIN build with extra defines"""
import sys, importlib.util, subprocess, re
spec = importlib.util.spec_from_file_location("m", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
sfx = ("-DOKC_PRMTSC=1",)
for extra in sys.argv[2:] or [""]:
    d = tuple(m._X__main_defines(sfx)) + sfx + tuple(f for f in extra.split(",") if f)
    ext = m._X__ext(d)
    so = ext.__file__
    ru = subprocess.run(["cuobjdump", "-res-usage", so], capture_output=True, text=True).stdout
    st = sorted(set(re.findall(r"STACK:(\d+)", ru)))
    sass = subprocess.run(["cuobjdump", "-sass", so], capture_output=True, text=True).stdout
    nl = len(re.findall(r"\b(STL|LDL)\b", sass))
    print(f"{sys.argv[1]} [{extra}] STACK {st} local-ops {nl} ({so.split('/')[-1]})", flush=True)
