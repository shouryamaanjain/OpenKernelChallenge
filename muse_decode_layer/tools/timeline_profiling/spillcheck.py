"""Register / stack / local-memory (spill) usage of the layer's own CUDA modules: python3 dev/spillcheck.py layer.py"""
import sys, subprocess, re
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer")
from run import load_module
L = load_module(sys.argv[1], "lay")
mods = []
for fn in ("_load", "_moe8_mod", "_px_mod"):
    if hasattr(L, fn):
        try:
            m = getattr(L, fn)() if fn != "_moe8_mod" else L._moe8_mod(L._m8_fixed_ok() and 2 or False)
            mods.append((fn, m))
        except Exception as e:
            print(fn, "failed", str(e)[:100])
for fn, m in mods:
    out = subprocess.run(["cuobjdump", "-res-usage", m.__file__], capture_output=True, text=True).stdout.split("\n")
    for i, l in enumerate(out):
        if l.strip().startswith("Function"):
            name = l.strip()[9:]
            res = out[i + 1].strip() if i + 1 < len(out) else ""
            if any(k in name for k in ("wgemmc", "wgemm_k", "bnd4", "bnd7", "moe8", "moeprep", "lfin", "boundary", "rd4", "lean")):
                regs = re.search(r"REG:(\d+)", res); stack = re.search(r"STACK:(\d+)", res); local = re.search(r"LOCAL:(\d+)", res)
                print(f"{fn:10s} REG {regs.group(1) if regs else '?':>4s} STACK {stack.group(1) if stack else '?':>4s} LOCAL {local.group(1) if local else '?':>4s}  {name[:110]}")
