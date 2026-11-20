import sys, subprocess, re
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer")
from run import load_module
L = load_module(sys.argv[1], "lay")
m = L._uk_mod()
out = subprocess.run(["cuobjdump", "-res-usage", m.__file__], capture_output=True, text=True).stdout
lines = out.split("\n")
for i, l in enumerate(lines):
    if "rd4kern" in l and ("ILi2ELi2ELi4ELi2E" in l or "ILi2ELi2ELi8ELi1E" in l or "ILi2ELi2ELi4ELi1E" in l):
        print(l.strip()[:160]); print("   ", lines[i + 1].strip()[:200])
