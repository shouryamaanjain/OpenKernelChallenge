import sys, subprocess
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer")
from run import load_module
L = load_module(sys.argv[1], "lay")
v = L._X__ext(L._X_MAIN_DEFINES + ("-DOKC_PRMTSC=1",))
out = subprocess.run(["cuobjdump", "-res-usage", v.__file__], capture_output=True, text=True).stdout.split("\n")
for i, l in enumerate(out):
    if "lfin" in l: print(out[i + 1].strip()[:120])
