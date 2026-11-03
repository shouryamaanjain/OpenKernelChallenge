"""where are a hybrid's external MAIN build's local-memory ops (STL/LDL) in the SASS (nearest preceding labels)"""
import sys, importlib.util, subprocess, re
spec = importlib.util.spec_from_file_location("m", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
sfx = ("-DOKC_PRMTSC=1",)
d = tuple(m._X__main_defines(sfx)) + sfx
ext = m._X__ext(d)
sass = subprocess.run(["cuobjdump", "-sass", ext.__file__], capture_output=True, text=True).stdout.splitlines()
func = None
hits = []
for i, l in enumerate(sass):
    if "Function :" in l: func = l.strip()
    if re.search(r"\b(STL|LDL)\b", l):
        hits.append((i, func, l.strip()[:110]))
print(len(hits))
for h in hits[:60]: print(h[0], h[2])
