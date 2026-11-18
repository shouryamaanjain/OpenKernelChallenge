#!/usr/bin/env python3
"""PL9q11d against PL9q11c (patch d1c54d58, snap-PL9q11c): the files that differ must be dflash.py (exactly
q11d_edits.py's edits) and, if the bound moved, layernorm_sp.py (code equal except _PASS_BYTES_PER_ROW, prose otherwise).
    identity_q11d.py SNAP_PL9Q11C CANDIDATE BOUND_KIB"""
import filecmp
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q11d_edits  # noqa: E402
from identity_check import code  # noqa: E402

a_root, b_root = (f"{p.rstrip('/')}/python/sglang" for p in sys.argv[1:3])
kib = int(sys.argv[3])
diff = []
for d, _, fs in os.walk(a_root):
    if "__pycache__" in d:
        continue
    for f in fs:
        if not f.endswith((".pyc", ".so")):
            rel = os.path.relpath(os.path.join(d, f), a_root)
            if not filecmp.cmp(f"{a_root}/{rel}", f"{b_root}/{rel}", shallow=False):
                diff.append(rel)
print("files that differ from PL9q11c:", sorted(diff))
ok = set(diff) <= {"srt/models/dflash.py", "srt/layers/layernorm_sp.py"} and "srt/models/dflash.py" in diff
a, b = (open(f"{r}/srt/models/dflash.py").read() for r in (a_root, b_root))
exact = q11d_edits.apply(a) == b
print("dflash.py == PL9q11c's + q11d_edits.py's four edits, byte for byte:", exact)
ok &= exact
if "srt/layers/layernorm_sp.py" in diff:
    a, b = (open(f"{r}/srt/layers/layernorm_sp.py").read() for r in (a_root, b_root))
    new = f"_PASS_BYTES_PER_ROW = {kib} * 1024\n"
    n = b.count(new)
    old = [ln for ln in a.splitlines(True) if ln.startswith("_PASS_BYTES_PER_ROW = ")]
    same = n == 1 and len(old) == 1 and code(b.replace(new, old[0])) == code(a)
    print(f"layernorm_sp.py: code == PL9q11c's except the bound ({old[0].strip()} -> {new.strip()}), prose otherwise: {same}")
    ok &= same
print("ALL CHECKS PASS:", ok)
sys.exit(0 if ok else 1)
