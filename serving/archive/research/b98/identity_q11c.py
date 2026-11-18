#!/usr/bin/env python3
"""PL9q11c against PL9q11 (patch 4af32372, snap-PL9q11): which files differ, and are the differences exactly
gather_cap.py's edits? Python ASTs compared with docstrings removed (comments are not in the AST).
    identity_q11c.py SNAP_PL9Q11 CANDIDATE"""
import ast
import filecmp
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gather_cap  # noqa: E402
from identity_check import code  # noqa: E402

a_root, b_root = (f"{p.rstrip('/')}/python/sglang" for p in sys.argv[1:3])
diff = []
for d, _, fs in os.walk(a_root):
    if "__pycache__" in d:
        continue
    for f in fs:
        if f.endswith((".pyc", ".so")):
            continue
        rel = os.path.relpath(os.path.join(d, f), a_root)
        if not filecmp.cmp(f"{a_root}/{rel}", f"{b_root}/{rel}", shallow=False):
            diff.append(rel)
print("files that differ from PL9q11:", diff)
ok = sorted(diff) == ["srt/models/dflash.py", "srt/models/muse_spark.py"]
for rel, edits in (("srt/models/dflash.py", gather_cap.DFLASH), ("srt/models/muse_spark.py", gather_cap.MUSE)):
    a, b = open(f"{a_root}/{rel}").read(), open(f"{b_root}/{rel}").read()
    exact = gather_cap.apply(a, edits) == b
    same_code = code(a) == code(b)
    print(f"{rel}: PL9q11 + gather_cap.py's edits == candidate byte for byte: {exact}; code (AST) unchanged: {same_code}")
    ok &= exact
    if rel.endswith("muse_spark.py"):
        ok &= same_code
# the one code change: the gatherer's max_tokens
a = open(f"{a_root}/srt/models/dflash.py").read()
b = open(f"{b_root}/srt/models/dflash.py").read()
only = gather_cap.apply(a, gather_cap.DFLASH[:1])
print("dflash.py code differs only by the gatherer construction (AST of PL9q11 + that edit == candidate's):", code(only) == code(b))
ok &= code(only) == code(b)
print("ALL CHECKS PASS:", ok)
sys.exit(0 if ok else 1)
