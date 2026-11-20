"""Build the UK / moe (b8, b16) / moe8 / main modules of two layer files and diff their SASS (function bodies only)."""
import sys, os, re, subprocess, glob, torch
sys.path.insert(0, "/work/harness")
from run import load_module  # noqa
res = {}
for tag, path in (("A", sys.argv[1]), ("B", sys.argv[2])):
    L = load_module(path, "lay" + tag)
    mods = {"main": L._load(), "uk": L._uk_mod(), "moe8": L._moe8_mod(), "moe8f": L._moe8_mod(L._M8FIXV), "moe0": L._moe_mod(), "moe8b": L._moe_mod(8), "moe16": L._moe_mod(16)}
    for k, m in mods.items():
        so = m.__file__
        out = subprocess.run(["cuobjdump", "-sass", so], capture_output=True, text=True).stdout
        out = "\n".join(re.sub(r"/\*[0-9a-f]{4,}\*/", "", l).strip() for l in out.split("\n") if l.strip() and not l.strip().startswith("//") and "Function" not in l and ".text" not in l)
        res.setdefault(k, {})[tag] = out
for k, v in res.items():
    a, b = v["A"], v["B"]
    print(k, "IDENTICAL" if a == b else f"DIFF ({len(a)} vs {len(b)} chars)")
