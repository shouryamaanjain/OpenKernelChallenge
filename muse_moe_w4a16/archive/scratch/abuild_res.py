"""compile a hybrid file's A-only buckets (8, 32) and print REG / STACK / local ops of each A kernel"""
import sys, importlib.util, subprocess, re
spec = importlib.util.spec_from_file_location("m", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
for M in (8, 16):
    mod = m._module(M)
    so = mod.__file__
    ru = subprocess.run(["cuobjdump", "-res-usage", so], capture_output=True, text=True).stdout
    for line in ru.splitlines():
        if "REG:" in line and ("moe_kernel" in ru):
            pass
    regs = re.findall(r"Function ([^\s:]+):\s*\n\s*REG:(\d+) STACK:(\d+)", ru)
    sass = subprocess.run(["cuobjdump", "-sass", so], capture_output=True, text=True).stdout
    nl = len(re.findall(r"\b(STL|LDL)\b", sass))
    ninstr = len(re.findall(r"/\*[0-9a-f]{4,5}\*/", sass))
    print(f"M={M} {so.split('/')[-1]}: {[(f[:30], r, s) for f, r, s in regs]} local-ops {nl} sass-instr {ninstr}", flush=True)
